"""
st2_retrieval_generation.py - Stage 2: retrieval (Variants A-D) and report generation.

FIX LOG (rerun, October 2026). Every change is marked "# FIX Rn" at the line. Line numbers
refer to the as-run file (keep a copy as st2_retrieval_generation_asrun.py; the Step 2
retrieval check reads that copy).
  FIX R1  Facility labeller reads the condition's title (voorschrift ID) as well as its text,
          treats "Kooksfabriek 1 en 2" as shared and recognises AV.1xx (as-run l.82-105, 119).
          Two conditions name their plant only in the title, so Variant D let them through in
          40 of 74 March events. Same rule as pilot_model_comparison.chunk_scope (Step 2).
          --asrun-labeller keeps the old rule, for a before/after run of Variant D.
  FIX R2  API key read from ~/Desktop/Files/API.txt (outside the project), in main() only, so
          importing this module (st2_models.py, tests) needs no key (as-run l.47).
  FIX R3  Outputs go to Generation_v2/st2_rerun/ (or --output-dir), never Generation_Output,
          which holds the as-run results (as-run l.35).
  FIX R4  call_llm returns the text plus the served model, finish reason, token use
          (prompt / completion / reasoning) and seconds; API errors are retried 3 times
          (as-run l.278-288 returned only content.strip(); a None reply crashed).
  FIX R5  Failures are recorded, not written into the report: an API error, an empty reply or
          a reply cut off at max_tokens gives failed=True and an empty llm_report
          (as-run l.684-687 stored "[GENERATION FAILED: ...]" as the report; empty replies
          were stored as reports, e.g. GPT-5-nano's 27).
  FIX R6  check_citations rewritten: cited IDs are matched against the event's retrieved IDs;
          it counts other-plant citations, IDs not retrieved, and IDs not in the corpus at all.
          As run (l.199-243) it only searched for IDs that exist, so "fabricated" was empty by
          construction and the 0% hallucination rate was guaranteed.
  FIX R7  Checkpoint after every event and resume on restart; a finished variant with the
          same settings is skipped (--fresh redoes it). As run, a crash lost the whole run.
  FIX R8  Period prompt (as-run l.333-381): failed events left out and counted; "Permits
          cited" renamed "Permits retrieved" (it lists the retrieved IDs); item 3 ranks by
          aq_severity_z (the field the model sees; aq_composite_z is an alias it never sees);
          item 4 must begin with Yes / No / Inconclusive. Identical to the SRQ3 ablation's
          period prompt (st3_ablation_v2.py, FIX 5) for the baseline.
  FIX R9  run_meta_<period>.json per variant: settings, labeller, served models, token totals,
          failures, input and code hashes.
  FIX R10 --retrieval-only: retrieval and prompts only, no API calls, for checking contexts
          before spending money.
  FIX R11 Period prompt: "Offshore events" relabelled "Events with no postcode in the plume path".
          Stage 1 FIX K6 redefined offshore_flag: no postcode (any, not only reporting ones) in
          the event's plume cone within the puff's reach, i.e. over the sea OR unpopulated land.
          The count is unchanged in kind; only the label had to follow the definition.
  FIX R12 Token and cost log: every API call is appended to <output dir>/cost_log.csv (cost_tracker.py;
          prices in prices.json, USD per million tokens, list-price equivalent). A running total is
          logged every 10 events and after the period call, and run_meta gets a "cost" entry.
          cost_report.py turns the logs and run_meta files into one table. Needs cost_tracker.py next
          to this file; without it the run works as before, just without the log.
Unchanged on purpose: the event prompt, SYSTEM_ROLE, HALLUCINATION_GUARD, retrieval, models,
LLM_MAX_TOKENS = 7000 and temperature 0 for gpt-5.1.
"""
import os
import argparse
import hashlib   # FIX R7, R9
import time      # FIX R4
import sys
import re
import json
import logging
import traceback
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
from collections import Counter

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("run_generation.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# CONFIG


PERMITS_PATH       = "./Data/env_permits.txt"
EVENTS_PARQUET     = "./Processed/aggregated_events.parquet"
PARAGRAPHS_PARQUET = "./Processed/event_paragraphs.parquet"
BASE_OUTPUT_DIR    = "./Generation_v2/st2_rerun"   # FIX R3 (as run: "./Generation_Output")
ASRUN_OUTPUT_DIR   = "./Generation_Output"          # FIX R3: never written to

DATE_FROM = "2025-03-01" # Period you wish LLM to investigate
DATE_TO   = "2025-03-31"
CHIMNEY   = None           # "KGF1", "KGF2", or None for both

# Embedder per variant group
EMBED_MODEL_BASE  = "intfloat/multilingual-e5-base"   # Variant A
EMBED_MODEL_LARGE = "intfloat/multilingual-e5-large"  # Variants B and C

# Generator LLM
LLM_BASE_URL   = "https://llmproxy.uva.nl/v1"
LLM_KEY_FILE   = "~/Desktop/Files/API.txt"   # FIX R2: outside the project; read in main() (as run: ./Data/API.txt at import)
LLM_MODEL      = "gpt-5.1" 
LLM_MAX_TOKENS = 7000 # Amount is approximated, testing shows that it's supposed to run with no missing generations or failures
LLM_TEMPERATURE = 0   # as run (call_llm); recorded in run_meta (FIX R9)
LLM_ATTEMPTS    = 3   # FIX R4: retries on API errors only
USE_ASRUN_LABELLER = False   # FIX R1: True only with --asrun-labeller (before/after run)

INCLUDE_REVOKED = False

# Cross-encoder model for Variant C
CROSS_ENCODER_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATE_POOL = 16   # 2 * TOP_K

# Variants: (name, top_k, retrieval_mode, embed_model)
VARIANTS = [
    ("VariantA", 3, "dense",                 EMBED_MODEL_BASE),
    ("VariantB", 8, "hybrid",                EMBED_MODEL_LARGE),
    ("VariantC", 8, "hybrid_rerank",         EMBED_MODEL_LARGE),
    ("VariantD", 8, "hybrid_rerank_chimney", EMBED_MODEL_LARGE),
]

# SENSOR DISCLAIMER
# Documented here for thesis data limitations section.
# NOT passed to the LLM — used for documentation purposes only.

SENSOR_DISCLAIMER = (
    "Note: the compounds cited in OD NZKG enforcement proceedings against "
    "KGF1/KGF2 (PAKs, benzeen, benzo(a)pyreen, and heavy metals at battery "
    "chimneys EL.107/EL.216) are not measured by the available sensor network. "
    "Elevated readings in tracked chemicals indicate a plume event physically "
    "consistent with KGF operations but do not constitute measurement of the "
    "compounds subject to active permit enforcement. Stack emission permit limits "
    "are source limits measured at the chimney and cannot be directly compared "
    "to ambient sensor readings at 1-4 km distance."
)

# PERMIT PARSING

def classify_chimney_scope_asrun(content: str) -> str:
    """
    AS-RUN labeller, kept unchanged for --asrun-labeller (FIX R1). Reads the text only.
    Classify a permit chunk as KGF1-specific, KGF2-specific, or shared.

    Matches both EL/AV emission point codes and Dutch facility name references.
    Chunks referencing both facilities (e.g. 'Kooksfabriek 1 en 2') resolve
    to 'shared'. Chunks with neither code nor name resolve to 'shared'.

    References:
      - OD NZKG omgevingsvergunning 2007-00001 emission point register
      - Tata Steel IJmuiden facility layout documents
    """
    KGF1_CODE = re.compile(r'\bEL\.?\s*1\d{2}\b', re.IGNORECASE)
    KGF2_CODE = re.compile(r'\b(?:EL\.?\s*|AV\.?\s*)2\d{2}\b', re.IGNORECASE)
    KGF1_NAME = re.compile(r'\bkooks(?:gas)?fabriek\s*1\b', re.IGNORECASE)
    KGF2_NAME = re.compile(r'\bkooks(?:gas)?fabriek\s*2\b', re.IGNORECASE)

    has_kgf1 = bool(KGF1_CODE.search(content)) or bool(KGF1_NAME.search(content))
    has_kgf2 = bool(KGF2_CODE.search(content)) or bool(KGF2_NAME.search(content))

    if has_kgf1 and not has_kgf2:
        return "KGF1"
    if has_kgf2 and not has_kgf1:
        return "KGF2"
    return "shared"


# FIX R1: the labeller used from now on. Differences from the as-run rule above:
#   - reads the title (voorschrift ID) as well as the text: "1.2.13.H Deuremissies
#     Kooksfabriek 2" names its plant only in the title;
#   - "Kooksfabriek 1 en 2" (also "&", ",", "/") is shared - as run it matched KGF1;
#   - AV.1xx counts for KGF1 (as run only EL.1xx did; AV.2xx already counted for KGF2).
# Identical to pilot_model_comparison.chunk_scope, the rule tested in the Step 2 check.
_KGF1_CODE = re.compile(r"\b(?:EL|AV)\.?\s*1\d{2}\b", re.IGNORECASE)
_KGF2_CODE = re.compile(r"\b(?:EL|AV)\.?\s*2\d{2}\b", re.IGNORECASE)
_KGF1_NAME = re.compile(r"\bkooks(?:gas)?fabriek\s*1\b", re.IGNORECASE)
_KGF2_NAME = re.compile(r"\bkooks(?:gas)?fabriek\s*2\b", re.IGNORECASE)
_BOTH_NAME = re.compile(r"\bkooks(?:gas)?fabriek\s*1\s*(?:en|&|,|/)\s*2\b", re.IGNORECASE)


def classify_chimney_scope(content: str, voorschrift_id: str = "") -> str:
    """FIX R1: KGF1-specific, KGF2-specific or shared, from the title and the text."""
    text = f"{voorschrift_id} {content}"
    if _BOTH_NAME.search(text):
        return "shared"
    has_kgf1 = bool(_KGF1_CODE.search(text) or _KGF1_NAME.search(text))
    has_kgf2 = bool(_KGF2_CODE.search(text) or _KGF2_NAME.search(text))
    if has_kgf1 and not has_kgf2:
        return "KGF1"
    if has_kgf2 and not has_kgf1:
        return "KGF2"
    return "shared"


@dataclass
class PermitChunk:
    voorschrift_id: str
    content: str
    theme: str
    status: str
    datum_status: str
    embed_text:    str = field(init=False)
    chimney_scope: str = field(init=False)   # "KGF1" | "KGF2" | "shared"

    def __post_init__(self):
        self.embed_text    = f"passage: [{self.voorschrift_id}] {self.content}"
        # FIX R1: title + text (as run: classify_chimney_scope(self.content))
        self.chimney_scope = (classify_chimney_scope_asrun(self.content) if USE_ASRUN_LABELLER
                              else classify_chimney_scope(self.content, self.voorschrift_id))


def parse_permit_chunks(permit_path: str, include_revoked: Optional[bool] = None) -> List[PermitChunk]:
    # FIX R6: include_revoked=True lets the citation check know revoked IDs exist (default as run)
    include_revoked = INCLUDE_REVOKED if include_revoked is None else include_revoked
    with open(permit_path, encoding="utf-8") as f:
        raw = f.read()

    FIELD_TRIGGERS = {
        "Inhoud":             "content",
        "Milieuthema tata":   "theme",
        "Werkeenheid tata":   "skip",
        "Status voorschrift": "status",
        "Datum status":       "datum",
    }

    chunks = []
    for raw_chunk in [c.strip() for c in raw.split("Voorschriftnummer") if c.strip()]:
        lines = [l.strip() for l in raw_chunk.splitlines() if l.strip()]
        if not lines:
            continue

        current_id      = lines[0]
        current_content = []
        current_theme   = ""
        current_status  = ""
        current_datum   = ""
        reading_field   = None

        for line in lines[1:]:
            if line in FIELD_TRIGGERS:
                reading_field = FIELD_TRIGGERS[line]
                continue
            if reading_field == "content":
                current_content.append(line)
            elif reading_field == "theme":
                current_theme = line
                reading_field = None
            elif reading_field == "status":
                current_status = line
                reading_field = None
            elif reading_field == "datum":
                current_datum = line
                reading_field = None

        if not current_id or not current_content:
            continue
        if not include_revoked and "Ingetrokken" in current_status:   # FIX R6 (as run: INCLUDE_REVOKED)
            continue

        chunks.append(PermitChunk(
            voorschrift_id=current_id.strip(),
            content=" ".join(current_content).strip(),
            theme=current_theme.strip(),
            status=current_status.strip(),
            datum_status=current_datum.strip(),
        ))

    return chunks

# CITATION VALIDITY

# FIX R6: rule-based citation check (replaces as-run _normalise_id / build_corpus_ids /
# extract_cited_ids / check_citations, l.182-243). Matching rules as in
# pilot_model_comparison.py (short_id, cited_ids, unsupported_ids), plus one fix: a
# report's "0.4.13.H.c" is the retrieved "Voorschrift 0.4.13.H, onder c", not an invention.

def short_id(voorschrift_id: str) -> str:
    """'Voorschrift 1.2.20.H.b: Onderzoeks...' -> '1.2.20.H.b'; '0.4.13.H, onder c' -> '0.4.13.H'."""
    s = re.sub(r"^[Vv]oorschrift\s+", "", voorschrift_id).split(":")[0].strip()
    s = re.sub(r"(?<=\d)\s+H$", ".H", s)
    return s.split(" ")[0].rstrip(",").rstrip(".")


def _onder_pairs(ids) -> set:
    """('0.4.13.H', 'c') for IDs written '..., onder c'."""
    out = set()
    for i in ids:
        m = re.search(r"onder\s+([a-z])\b", i, re.IGNORECASE)
        if m:
            out.add((short_id(i), m.group(1).lower()))
    return out


def cited_ids(report: str, retrieved: list) -> set:
    """Retrieved IDs the report cites. Bracketed exact/short matches first; bare matches use
    strict boundaries so '1.2.20' does NOT match inside '1.2.20.H.f'."""
    out = set()
    brackets = {b.strip().rstrip(".") for b in re.findall(r"\[([^\[\]\n]{1,120})\]", report)}
    for r in set(retrieved):
        s = short_id(r)
        if r.rstrip(".") in brackets or s in brackets:
            out.add(r)
            continue
        if re.fullmatch(r"[IVX]+|\d|[A-Z]+", s):        # roman / single digit / word IDs
            if re.search(rf"[Vv]oorschrift\s+{re.escape(s)}(?![\w.]\w)", report):
                out.add(r)
            continue
        if re.search(rf"(?<![\w.]){re.escape(s)}(?!\w|[.\-]\w|\s?H\b)", report) or \
           (s.endswith(".H") and re.search(rf"(?<![\w.]){re.escape(s[:-2])}\s?\.?H(?!\w|[.\-]\w)", report)):
            out.add(r)
    return out


ID_LIKE = re.compile(r"(?<![\w.])(\d\.\d\.\d{1,2}(?:\.H(?:\.[a-f])?|-A|\s?H)?)(?![\w.]\w)")


def _known(token: str, shorts: set, onder: set, context: str = "") -> bool:
    t = re.sub(r"(?<=\d)\s?H$", ".H", token)
    if t in shorts or t.split(".H")[0] in shorts:
        return True
    m = re.fullmatch(r"(.+\.H)\.([a-z])", t)
    if m and (m.group(1), m.group(2)) in onder:           # 0.4.13.H.c = 0.4.13.H, onder c
        return True
    return bool(context) and (token in context or t.replace(".H", "H") in context)


def check_citations(event_reports, period_report_text, permit_chunks, corpus_ids=None):
    """
    FIX R6. Per event (failed events skipped):
      cited_ids        retrieved conditions the report cites
      wrong_plant_ids  cited conditions labelled for the other plant (FIX R1 labeller)
      not_retrieved    x.y.z-style IDs that exist in the corpus but were not retrieved
      fabricated_ids   x.y.z-style IDs that do not exist in the corpus at all
    Rule-based and not hand-checked; only x.y.z-style identifiers are checked for invention.
    """
    corpus_ids = corpus_ids or [c.voorschrift_id for c in permit_chunks]
    corpus_short, corpus_onder = {short_id(i) for i in corpus_ids}, _onder_pairs(corpus_ids)
    scope = {}
    for c in permit_chunks:
        scope.setdefault(c.voorschrift_id, set()).add(c.chimney_scope)
    results = {"events": [], "period": {}, "note": "rule-based, not hand-checked"}
    n = n_fab = n_not_ret = n_wrong = 0
    for er in event_reports:
        if er.get("failed"):
            continue
        n += 1
        report, retrieved = er["llm_report"], er["retrieved_ids"]
        cited = cited_ids(report, retrieved)
        other = "KGF2" if er.get("chimney") == "KGF1" else "KGF1"
        wrong = {r for r in cited if other in scope.get(r, set())}
        r_short, r_onder = {short_id(r) for r in retrieved}, _onder_pairs(retrieved)
        context = " ".join(er.get("retrieved_contexts", []))
        unsupported = {re.sub(r"(?<=\d)\s?H$", ".H", t) for t in ID_LIKE.findall(report)
                       if not _known(t, r_short, r_onder, context)}
        fabricated = {t for t in unsupported if not _known(t, corpus_short, corpus_onder)}
        not_retrieved = unsupported - fabricated
        n_fab += bool(fabricated); n_not_ret += bool(not_retrieved); n_wrong += bool(wrong)
        results["events"].append({
            "event_idx": er["event_idx"], "cited_ids": sorted(cited), "wrong_plant_ids": sorted(wrong),
            "retrieved_ids": sorted(set(retrieved)), "fabricated_ids": sorted(fabricated),
            "not_retrieved": sorted(not_retrieved), "hallucination": bool(fabricated),
        })
    in_events = {short_id(i) for er in event_reports if not er.get("failed") for i in er["retrieved_ids"]}
    period_tokens = {re.sub(r"(?<=\d)\s?H$", ".H", t) for t in ID_LIKE.findall(period_report_text or "")}
    results["period"] = {
        "fabricated_ids": sorted(t for t in period_tokens if not _known(t, corpus_short, corpus_onder)),
        "not_in_event_reports": sorted(t for t in period_tokens if not _known(t, in_events, set())),
    }
    results["period"]["hallucination"] = bool(results["period"]["fabricated_ids"])
    results["events_checked"] = n
    results["hallucination_rate"] = round(n_fab / max(n, 1), 4)       # share with an invented ID
    results["not_retrieved_rate"] = round(n_not_ret / max(n, 1), 4)
    results["wrong_plant_rate"] = round(n_wrong / max(n, 1), 4)        # share citing the other plant
    return results


def citation_diversity_summary(citation_check, n_events):
    all_ids = [iid for e in citation_check["events"] for iid in e["cited_ids"]]
    counter = Counter(all_ids)
    top5    = counter.most_common(5)
    return {
        "unique_ids_cited": len(set(all_ids)),
        "total_citations":  len(all_ids),
        "top_5": [
            {"id": iid, "count": cnt, "pct": round(cnt / n_events * 100, 1)}
            for iid, cnt in top5
        ],
    }

# LLM

from openai import OpenAI

try:                                     # FIX R12: token and cost ledger (optional)
    from cost_tracker import CostLedger
except ImportError:
    CostLedger = None

SYSTEM_ROLE = (
    "You are a compliance assessment assistant for OD NZKG. "
    "You may only cite permit conditions and evidence present in the provided context. "
    "Do not infer rules not explicitly retrieved. "
    "If a relevant permit condition is absent from context, state this explicitly. "
    "All output must be written in English regardless of the language of the source documents."
)

HALLUCINATION_GUARD = (
    "After generating your response, verify that every voorschriftnummer "
    "you cite exists in the retrieved context above. "
    "If any cited ID is not present in context, remove it and note the omission."
)


def call_llm(client: OpenAI, system_prompt: str, user_prompt: str,
             model: str = None, temperature=LLM_TEMPERATURE) -> dict:
    """
    FIX R4: returns {"text", "error", "served_model", "finish_reason", "prompt_tokens",
    "completion_tokens", "reasoning_tokens", "seconds", "attempts"}; API errors are retried.
    Settings as run: max_tokens=LLM_MAX_TOKENS, temperature=0 (temperature=None sends none).
    """
    kwargs = {"model": model or LLM_MODEL, "max_tokens": LLM_MAX_TOKENS,
              "messages": [{"role": "system", "content": system_prompt},
                           {"role": "user",   "content": user_prompt}]}
    if temperature is not None:
        kwargs["temperature"] = temperature
    t0, last_error = time.time(), None
    for attempt in range(1, LLM_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as e:
            last_error = f"{type(e).__name__}: {str(e)[:300]}"
            log.warning(f"  API error (attempt {attempt}/{LLM_ATTEMPTS}): {last_error}")
            if attempt < LLM_ATTEMPTS:
                time.sleep(5 * attempt)
            continue
        usage = getattr(response, "usage", None)
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        choice = response.choices[0] if response.choices else None
        return {"text": ((choice.message.content if choice else None) or "").strip(), "error": None,
                "served_model": getattr(response, "model", None),
                "finish_reason": getattr(choice, "finish_reason", None) if choice else None,
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                "seconds": round(time.time() - t0, 1), "attempts": attempt}
    return {"text": "", "error": last_error, "served_model": None, "finish_reason": None,
            "prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None,
            "seconds": round(time.time() - t0, 1), "attempts": LLM_ATTEMPTS}


def failure_reason(result: dict):
    """FIX R5: why a reply cannot be used as a report (None = usable)."""
    if result["error"]:
        return f"api_error: {result['error']}"
    if result["finish_reason"] == "length":
        return "cut_off_at_max_tokens"
    if not result["text"]:
        return "empty_reply"
    return None


def format_permit_context(hits: list) -> str:
    lines = []
    for h in hits:
        lines.append(
            f"--- Permit condition [{h['voorschrift_id']}] "
            f"(theme: {h['theme']} | status: {h['status']}) ---\n"
            f"{h['content']}"
        )
    return "\n\n".join(lines)


def build_event_prompt(row: pd.Series, hits: list, top_k: int) -> str:
    paragraph  = str(row.get("retrieval_query", row.get("paragraph", "")))
    structured = row.get("structured_json", "{}")
    permit_ctx = format_permit_context(hits)

    return f"""=== EMISSION EVENT ===
Chimney   : {row['chimney']}
Timestamp : {row['event_datetime']}
Event type: {row.get('soort_voorval', 'N/A')}

--- Natural language summary ---
{paragraph}

--- Structured data (JSON) ---
{structured}

=== RETRIEVED PERMIT CONDITIONS (top {top_k}) ===
{permit_ctx}

=== TASK ===
Write a concise compliance mini-report for this single event. Structure it as:
1. Event summary (1-2 sentences)
2. Severity assessment (reference aq_severity_z, citizen descriptor counts, offshore_flag)
3. Permit conditions potentially relevant to this event (cite each by voorschriftnummer)
4. Preliminary compliance observations (what may or may not align with retrieved permits)
5. Data gaps (any missing evidence or absent permit conditions needed for full assessment)
Respond entirely in English.
{HALLUCINATION_GUARD}
"""


def build_period_prompt(
    event_reports: list,
    merged: pd.DataFrame,
    date_from: str,
    date_to: str,
) -> str:
    # FIX R8: failed events are left out and counted (as run, their text went into the prompt)
    valid = [er for er in event_reports
             if not er.get("failed") and str(er.get("llm_report", "")).strip()
             and not str(er.get("llm_report", "")).startswith(("[GENERATION FAILED", "[SKIPPED"))]
    n_skipped = len(event_reports) - len(valid)
    summaries = []
    for er in valid:
        summaries.append(
            f"[Event {er['event_idx']} | {er['chimney']} | {er['event_datetime']}]\n"
            f"Permits retrieved: {', '.join(er['retrieved_ids'])}\n"     # FIX R8 (as run: "Permits cited")
            f"{er['llm_report']}"
        )
    all_summaries = f"\n\n{'='*60}\n\n".join(summaries)

    aq_scores    = merged["aq_composite_z"].dropna().tolist()   # alias of aq_severity_z (same values)
    n_offshore   = int(merged["offshore_flag"].sum())
    n_concurrent = int((merged["concurrent_share"] < 1.0).sum())
    lines = [f"Period         : {date_from} to {date_to}\n",
             f"Total events   : {len(valid)}\n"]
    if n_skipped:
        lines.append(f"Excluded (generation failed): {n_skipped}\n")          # FIX R8
    lines.append(f"Events with no postcode in the plume path: {n_offshore}\n")   # FIX R11 (as run: "Offshore events")
    lines.append(f"Concurrent events (shared attribution): {n_concurrent}\n")
    if aq_scores:
        lines.append(f"AQ z-score     : mean={np.mean(aq_scores):.2f}, max={np.max(aq_scores):.2f}\n")
    period_stats = "".join(lines)

    return f"""=== PERIOD COMPLIANCE REVIEW ===
{period_stats}
=== PER-EVENT MINI-REPORTS ===
{all_summaries}

=== TASK ===
Based on the per-event reports above, write a consolidated compliance
assessment for this period. Structure it as:
1. Executive summary (3-5 sentences)
2. Recurring permit conditions of concern (group events by voorschriftnummer)
3. Highest-severity events (rank by aq_severity_z, note any with citizen descriptor evidence)
4. Overall recommendation: does this period warrant a formal investigation and why?
   Begin your answer to item 4 with one of: Yes / No / Inconclusive.
5. Data limitations for this assessment

Only cite voorschriftnummers that appear in the per-event reports above.
Write the full assessment in English.
{HALLUCINATION_GUARD}
"""
# FIX R8 notes: item 3 as run said "rank by aq_composite_z" (a field the model never sees);
# the Yes / No / Inconclusive line makes the recommendation readable (as in SRQ3).

# RETRIEVAL

def retrieve_dense(
    query_text: str,
    embedder,
    permit_embeddings: np.ndarray,
    permit_chunks: List[PermitChunk],
    k: int,
) -> list:
    query_embed = embedder.encode(
        f"query: {query_text}", normalize_embeddings=True
    )
    scores  = permit_embeddings @ query_embed
    top_idx = np.argsort(scores)[::-1][:k]
    return [
        {
            "voorschrift_id": permit_chunks[i].voorschrift_id,
            "content":        permit_chunks[i].content,
            "theme":          permit_chunks[i].theme,
            "status":         permit_chunks[i].status,
            "score":          float(scores[i]),
        }
        for i in top_idx
    ]


def rrf_fuse(rankings: list, k: int = 60) -> list:
    scores = {}
    for weight, ranked_list in rankings:
        for rank, idx in enumerate(ranked_list):
            scores[idx] = scores.get(idx, 0.0) + weight / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def retrieve_hybrid(
    query_text: str,
    embedder,
    permit_embeddings: np.ndarray,
    permit_chunks: List[PermitChunk],
    bm25_index,
    k: int,
    semantic_weight: float = 0.7,
    lexical_weight: float  = 0.3,
) -> list:
    query_embed  = embedder.encode(
        f"query: {query_text}", normalize_embeddings=True
    )
    dense_scores = permit_embeddings @ query_embed
    dense_ranked = list(np.argsort(dense_scores)[::-1])

    query_tokens = query_text.lower().split()
    bm25_scores  = bm25_index.get_scores(query_tokens)
    bm25_ranked  = list(np.argsort(bm25_scores)[::-1])

    fused = rrf_fuse(
        [(semantic_weight, dense_ranked), (lexical_weight, bm25_ranked)],
        k=60,
    )
    return [
        {
            "voorschrift_id": permit_chunks[idx].voorschrift_id,
            "content":        permit_chunks[idx].content,
            "theme":          permit_chunks[idx].theme,
            "status":         permit_chunks[idx].status,
            "score":          rrf_score,
            "dense_score":    float(dense_scores[idx]),
            "bm25_score":     float(bm25_scores[idx]),
        }
        for idx, rrf_score in fused[:k]
    ]


def retrieve_hybrid_rerank(
    query_text: str,
    embedder,
    permit_embeddings: np.ndarray,
    permit_chunks: List[PermitChunk],
    bm25_index,
    cross_encoder,
    k: int,
    candidate_pool: int,
) -> list:
    query_embed  = embedder.encode(
        f"query: {query_text}", normalize_embeddings=True
    )
    dense_scores = permit_embeddings @ query_embed
    dense_ranked = list(np.argsort(dense_scores)[::-1])

    query_tokens = query_text.lower().split()
    bm25_scores  = bm25_index.get_scores(query_tokens)
    bm25_ranked  = list(np.argsort(bm25_scores)[::-1])

    fused      = rrf_fuse([(0.7, dense_ranked), (0.3, bm25_ranked)], k=60)
    candidates = fused[:candidate_pool]

    pairs     = [
        (query_text, permit_chunks[idx].content)
        for idx, _ in candidates
    ]
    ce_scores = cross_encoder.predict(pairs)

    def _minmax(arr):
        lo, hi = arr.min(), arr.max()
        return np.ones_like(arr) if hi == lo else (arr - lo) / (hi - lo)

    ce_arr  = np.array([float(s) for s in ce_scores])
    rrf_arr = np.array([rrf_s for _, rrf_s in candidates])
    ce_norm  = _minmax(ce_arr)
    rrf_norm = _minmax(rrf_arr)
    combined = 0.8 * ce_norm + 0.2 * rrf_norm

    ranked = sorted(
        zip(candidates, ce_scores, ce_norm, rrf_norm, combined),
        key=lambda x: x[4],
        reverse=True,
    )
    return [
        {
            "voorschrift_id": permit_chunks[idx].voorschrift_id,
            "content":        permit_chunks[idx].content,
            "theme":          permit_chunks[idx].theme,
            "status":         permit_chunks[idx].status,
            "score":          float(comb),
            "rrf_score":      rrf_s,
            "ce_score":       float(ce_s),
            "dense_score":    float(dense_scores[idx]),
            "bm25_score":     float(bm25_scores[idx]),
        }
        for (idx, rrf_s), ce_s, ce_n, rrf_n, comb in ranked[:k]
    ]


# EMBEDDER LOADER

def retrieve_hybrid_rerank_chimney_aware(
    query_text: str,
    event_chimney: str,
    embedder,
    permit_embeddings: np.ndarray,
    permit_chunks: List[PermitChunk],
    bm25_index,
    cross_encoder,
    k: int,
    candidate_pool: int,
) -> list:

    wrong_chimney = "KGF2" if event_chimney == "KGF1" else "KGF1"

    query_embed  = embedder.encode(
        f"query: {query_text}", normalize_embeddings=True
    )
    dense_scores = permit_embeddings @ query_embed
    dense_ranked = list(np.argsort(dense_scores)[::-1])

    query_tokens = query_text.lower().split()
    bm25_scores  = bm25_index.get_scores(query_tokens)
    bm25_ranked  = list(np.argsort(bm25_scores)[::-1])

    fused      = rrf_fuse([(0.7, dense_ranked), (0.3, bm25_ranked)], k=60)
    candidates = fused[:candidate_pool]

    pairs     = [
        (query_text, permit_chunks[idx].content)
        for idx, _ in candidates
    ]
    ce_scores = cross_encoder.predict(pairs)

    def _minmax(arr):
        lo, hi = arr.min(), arr.max()
        return np.ones_like(arr) if hi == lo else (arr - lo) / (hi - lo)

    ce_arr  = np.array([float(s) for s in ce_scores])
    rrf_arr = np.array([rrf_s for _, rrf_s in candidates])
    ce_norm  = _minmax(ce_arr)
    rrf_norm = _minmax(rrf_arr)
    combined = 0.8 * ce_norm + 0.2 * rrf_norm

    ranked = sorted(
        zip(candidates, ce_scores, ce_norm, rrf_norm, combined),
        key=lambda x: x[4],
        reverse=True,
    )

    valid        = []
    contaminated = []

    for (idx, rrf_s), ce_s, ce_n, rrf_n, comb in ranked:
        scope = permit_chunks[idx].chimney_scope
        entry = {
            "voorschrift_id":   permit_chunks[idx].voorschrift_id,
            "content":          permit_chunks[idx].content,
            "theme":            permit_chunks[idx].theme,
            "status":           permit_chunks[idx].status,
            "score":            float(comb),
            "rrf_score":        rrf_s,
            "ce_score":         float(ce_s),
            "dense_score":      float(dense_scores[idx]),
            "bm25_score":       float(bm25_scores[idx]),
            "chimney_scope":    scope,
            "chimney_filtered": False,
        }
        if scope != wrong_chimney:
            valid.append(entry)
        else:
            entry["chimney_filtered"] = True
            contaminated.append(entry)

    result = valid[:k]
    if len(result) < k:
        needed = k - len(result)
        log.debug(
            f"  [VariantD] Chimney filter: {len(contaminated)} wrong-chimney "
            f"chunks removed, {needed} fallback(s) added"
        )
        result.extend(contaminated[:needed])

    return result[:k]


def load_embedder_and_embeddings(model_name: str, permit_chunks: List[PermitChunk]):
    from sentence_transformers import SentenceTransformer
    log.info(f"Loading embedder: {model_name}")
    embedder          = SentenceTransformer(model_name)
    permit_texts      = [c.embed_text for c in permit_chunks]
    permit_embeddings = embedder.encode(
        permit_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    permit_embeddings = np.array(permit_embeddings)
    log.info(f"  Embeddings shape: {permit_embeddings.shape}")
    return embedder, permit_embeddings


# VARIANT RUNNER

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def settings_fingerprint(variant_name: str, top_k: int, retrieval_mode: str, embed_model: str) -> dict:
    """FIX R7/R9: everything that must match for a checkpoint to be reused."""
    return {"variant": variant_name, "model": LLM_MODEL, "max_tokens": LLM_MAX_TOKENS,
            "temperature": LLM_TEMPERATURE, "top_k": top_k, "retrieval_mode": retrieval_mode,
            "embed_model": embed_model, "labeller": "asrun" if USE_ASRUN_LABELLER else "fixed (R1)",
            "system_role": _sha(SYSTEM_ROLE), "period": f"{DATE_FROM}_to_{DATE_TO}", "chimney": CHIMNEY}


def run_variant(
    variant_name: str,
    top_k: int,
    retrieval_mode: str,
    embed_model: str,
    permit_chunks: List[PermitChunk],
    permit_embeddings: np.ndarray,
    embedder,
    merged: pd.DataFrame,
    llm_client: OpenAI,
    bm25_index=None,
    cross_encoder=None,
    fresh: bool = False,
    retrieval_only: bool = False,
    corpus_ids=None,
):
    # FIX R1/R3: own folder per variant; the --asrun-labeller run gets a separate one
    folder = variant_name + ("_asrun_labeller" if USE_ASRUN_LABELLER else "")
    output_dir  = Path(BASE_OUTPUT_DIR) / folder
    output_dir.mkdir(parents=True, exist_ok=True)
    period_slug = f"{DATE_FROM}_to_{DATE_TO}" + (f"_{CHIMNEY}" if CHIMNEY else "")
    settings    = settings_fingerprint(variant_name, top_k, retrieval_mode, embed_model)
    events_path = output_dir / f"event_reports_{period_slug}.json"
    period_path = output_dir / f"period_report_{period_slug}.txt"
    meta_path   = output_dir / f"run_meta_{period_slug}.json"
    ckpt_path   = output_dir / f"checkpoint_{period_slug}.json"
    # FIX R12: one ledger for all variants of this output folder (no calls are made with --retrieval-only)
    ledger = CostLedger(Path(BASE_OUTPUT_DIR) / "cost_log.csv") if (CostLedger and not retrieval_only) else None

    log.info(f"\n{'='*70}")
    log.info(
        f"VARIANT {variant_name} | mode={retrieval_mode} | "
        f"k={top_k} | embedder={embed_model} | model={LLM_MODEL} | labeller={settings['labeller']}"
    )
    log.info(f"Output → {output_dir}")
    log.info(f"{'='*70}")

    # FIX R7: a finished run with the same settings is not repeated
    if not fresh and not retrieval_only and meta_path.exists() and events_path.exists() and period_path.exists():
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta.get("settings") == settings and meta.get("complete"):
            log.info(f"[{variant_name}] Already finished with these settings - skipped (use --fresh to redo).")
            return {**meta.get("summary", {}), "variant": variant_name, "status": "skipped (already done)"}

    # 1. Retrieve
    log.info(f"[{variant_name}] Retrieving permits for {len(merged)} events...")
    retrieved_per_event = []
    for _, row in merged.iterrows():
        # Use retrieval_query (clean paragraph without boilerplate) if available
        para = str(row.get("retrieval_query", row.get("paragraph", "")))

        if retrieval_mode == "dense":
            hits = retrieve_dense(
                para, embedder, permit_embeddings, permit_chunks, top_k
            )
        elif retrieval_mode == "hybrid":
            hits = retrieve_hybrid(
                para, embedder, permit_embeddings, permit_chunks,
                bm25_index, top_k,
            )
        elif retrieval_mode == "hybrid_rerank":
            hits = retrieve_hybrid_rerank(
                para, embedder, permit_embeddings, permit_chunks,
                bm25_index, cross_encoder, top_k, RERANK_CANDIDATE_POOL,
            )
        elif retrieval_mode == "hybrid_rerank_chimney":
            hits = retrieve_hybrid_rerank_chimney_aware(
                para, str(row["chimney"]),
                embedder, permit_embeddings, permit_chunks,
                bm25_index, cross_encoder, top_k,
                RERANK_CANDIDATE_POOL * 2,   # larger pool to cover filtering losses
            )
        retrieved_per_event.append(hits)
    log.info(f"[{variant_name}] Retrieval complete.")

    # FIX R10: retrieval and prompts only - no API calls
    if retrieval_only:
        out = [{"event_idx": int(row["event_idx"]), "chimney": str(row["chimney"]),
                "retrieved_ids": [h["voorschrift_id"] for h in hits],
                "retrieved_contexts": [h["content"] for h in hits],
                "user_input": build_event_prompt(row, hits, top_k)}
               for (_, row), hits in zip(merged.iterrows(), retrieved_per_event)]
        path = output_dir / f"retrieval_only_{period_slug}.json"
        json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log.info(f"[{variant_name}] --retrieval-only: contexts and prompts written to {path}")
        return {"variant": variant_name, "status": "retrieval only", "path": str(path)}

    # FIX R7: resume - reuse events from a checkpoint with the same settings and prompt
    done = {}
    if not fresh and ckpt_path.exists():
        ck = json.load(open(ckpt_path, encoding="utf-8"))
        if ck.get("settings") == settings:
            done = {(int(r["event_idx"]), r["prompt_sha"]): r for r in ck["events"] if not r.get("failed")}
            log.info(f"[{variant_name}] Resuming: {len(done)} finished events found in the checkpoint.")
        else:
            log.info(f"[{variant_name}] Checkpoint has other settings - not used.")

    # 2. Generate per-event reports
    log.info(f"[{variant_name}] Generating {len(merged)} event reports...")
    event_reports = []
    for i, (_, row) in enumerate(merged.iterrows()):
        hits        = retrieved_per_event[i]
        user_prompt = build_event_prompt(row, hits, top_k)
        key = (int(row["event_idx"]), _sha(user_prompt))
        if key in done:
            event_reports.append(done[key])
            continue
        res = call_llm(llm_client, SYSTEM_ROLE, user_prompt)         # FIX R4
        reason = failure_reason(res)                                 # FIX R5
        if ledger:                                                   # FIX R12
            ledger.log(folder, "event", int(row["event_idx"]), LLM_MODEL, res, reason)
        if reason:
            log.warning(f"[{variant_name}] Event {i+1} failed: {reason}")

        event_reports.append({
            "event_idx":          int(row["event_idx"]),
            "chimney":            str(row["chimney"]),
            "event_datetime":     str(row["event_datetime"]),
            "user_input":         user_prompt,
            "retrieved_contexts": [h["content"] for h in hits],
            "llm_report":         "" if reason else res["text"],       # FIX R5 (as run: error text)
            "retrieved_ids":      [h["voorschrift_id"] for h in hits],
            "retrieval_scores":   [round(float(h["score"]), 4) for h in hits],
            # FIX R4/R5: what happened in the call
            "failed": bool(reason), "failure": reason, "raw_reply_chars": len(res["text"]),
            "served_model": res["served_model"], "finish_reason": res["finish_reason"],
            "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
            "reasoning_tokens": res["reasoning_tokens"], "seconds": res["seconds"],
            "attempts": res["attempts"], "prompt_sha": key[1],
        })
        # FIX R7: checkpoint after every event (written to a temp file, then swapped in)
        tmp = ckpt_path.with_suffix(".tmp")
        json.dump({"settings": settings, "events": event_reports}, open(tmp, "w", encoding="utf-8"),
                  ensure_ascii=False, default=str)
        os.replace(tmp, ckpt_path)

        if (i + 1) % 10 == 0:
            log.info(f"[{variant_name}] Event reports: {i+1}/{len(merged)}"
                     + (f" | {ledger.line(folder)}" if ledger else ""))          # FIX R12

    n_failed = sum(er["failed"] for er in event_reports)
    log.info(f"[{variant_name}] All event reports generated ({n_failed} failed).")

    # 3. Generate period report (FIX R8: failed events left out inside build_period_prompt)
    log.info(f"[{variant_name}] Generating period report...")
    period_prompt = build_period_prompt(event_reports, merged, DATE_FROM, DATE_TO)
    pres = call_llm(llm_client, SYSTEM_ROLE, period_prompt)          # FIX R4
    period_failure = failure_reason(pres)                             # FIX R5
    if ledger:                                                        # FIX R12
        ledger.log(folder, "period", None, LLM_MODEL, pres, period_failure)
        log.info(f"[{variant_name}] Cost so far (list price): {ledger.line(folder)}")
    period_report = "" if period_failure else pres["text"]
    if period_failure:
        log.warning(f"[{variant_name}] Period report failed: {period_failure}")
    log.info(f"[{variant_name}] Period report done.")

    # 4. Citation check (FIX R6)
    log.info(f"[{variant_name}] Running citation check (rule-based)...")
    citation_check = check_citations(event_reports, period_report, permit_chunks, corpus_ids)
    diversity      = citation_diversity_summary(citation_check, max(citation_check["events_checked"], 1))
    log.info(
        f"[{variant_name}] Invented IDs: {citation_check['hallucination_rate']:.1%} of events | "
        f"other plant cited: {citation_check['wrong_plant_rate']:.1%} | "
        f"not retrieved: {citation_check['not_retrieved_rate']:.1%}"
    )

    # 5. Save outputs
    log.info(f"[{variant_name}] Saving outputs...")
    with open(events_path, "w", encoding="utf-8") as f:
        json.dump(event_reports, f, ensure_ascii=False, indent=2, default=str)

    with open(period_path, "w", encoding="utf-8") as f:
        f.write(f"Period  : {DATE_FROM} → {DATE_TO}\n")
        f.write(f"Variant : {variant_name}\n")
        f.write(f"Model   : {LLM_MODEL}\n")
        f.write(f"Embedder: {embed_model}\n")
        f.write(f"Top-k   : {top_k}\n\n")
        f.write(period_report)

    citation_path = output_dir / f"citation_check_{period_slug}.json"
    with open(citation_path, "w", encoding="utf-8") as f:
        json.dump({**citation_check, "diversity": diversity}, f, ensure_ascii=False, indent=2)

    checks = {cc["event_idx"]: cc for cc in citation_check["events"]}
    summary_rows = []
    for er in event_reports:
        cc = checks.get(er["event_idx"], {})
        row_data = merged[merged["event_idx"] == er["event_idx"]]
        row      = row_data.iloc[0] if not row_data.empty else pd.Series()
        summary_rows.append({
            "event_idx":        er["event_idx"],
            "chimney":          er["chimney"],
            "event_datetime":   er["event_datetime"],
            "aq_severity_z":    row.get("aq_severity_z", None),
            "failed":           er["failed"],                                       # FIX R5
            "retrieved_ids":    " | ".join(er["retrieved_ids"]),
            "retrieval_scores": " | ".join(str(s) for s in er["retrieval_scores"]),
            "cited_ids":        " | ".join(cc.get("cited_ids", [])),                # FIX R6
            "wrong_plant_ids":  " | ".join(cc.get("wrong_plant_ids", [])),          # FIX R6
            "hallucination":    cc.get("hallucination"),
            "fabricated_ids":   " | ".join(cc.get("fabricated_ids", [])),
            "not_retrieved":    " | ".join(cc.get("not_retrieved", [])),
        })
    pd.DataFrame(summary_rows).to_csv(
        output_dir / f"summary_table_{period_slug}.csv",
        index=False, encoding="utf-8",
    )

    # FIX R9: run metadata
    summary = {
        "variant": variant_name, "embed_model": embed_model,
        "hallucination_rate": citation_check["hallucination_rate"],
        "wrong_plant_rate": citation_check["wrong_plant_rate"],
        "not_retrieved_rate": citation_check["not_retrieved_rate"],
        "failed_events": n_failed, "period_failed": bool(period_failure), "diversity": diversity,
    }
    tokens = {k: sum(er.get(k) or 0 for er in event_reports) + (pres.get(k) or 0)
              for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")}
    meta = {"settings": settings, "complete": True, "summary": summary,
            "served_models": dict(Counter(er.get("served_model") for er in event_reports)),
            "period_call": {k: pres.get(k) for k in ("served_model", "finish_reason", "prompt_tokens",
                                                       "completion_tokens", "reasoning_tokens", "seconds")},
            "period_failure": period_failure, "tokens_total": tokens,
            "cost": ({"usd_list_price_all_calls": round(ledger.totals_for(folder)["usd"], 4), "prices_usd_per_million": ledger.prices,
                      "price_source": ledger.price_source} if ledger else None),          # FIX R12
            "failures": [{"event_idx": er["event_idx"], "failure": er["failure"]} for er in event_reports if er["failed"]],
            "inputs": {p: _sha(Path(p).read_text(encoding="utf-8", errors="replace")) if Path(p).suffix in (".py", ".txt")
                       else hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
                       for p in (__file__, PERMITS_PATH, EVENTS_PARQUET, PARAGRAPHS_PARQUET) if Path(p).exists()},
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    log.info(f"[{variant_name}] Outputs saved → {output_dir}")
    return summary


# MAIN

def main(argv=None, llm_client=None, components=None):
    global BASE_OUTPUT_DIR, USE_ASRUN_LABELLER   # FIX R1/R3: set from the command line
    # CLI argument parsing 
    # Allows targeting a single variant without editing the VARIANTS list.
    # Example: python run_generation.py --variant VariantD
    # Included during the testing phase
    parser = argparse.ArgumentParser(description="Stage 2 report generation")
    parser.add_argument(
        "--variant", type=str, default=None,
        help="Run only this variant (VariantA / VariantB / VariantC / VariantD). "
             "Omit to run all variants in VARIANTS list.",
    )
    # FIX R1-R10 options
    parser.add_argument("--output-dir", default=BASE_OUTPUT_DIR, help="FIX R3: where outputs go")
    parser.add_argument("--key-file", default=LLM_KEY_FILE, help="FIX R2: API key file")
    parser.add_argument("--asrun-labeller", action="store_true",
                        help="FIX R1: the as-run facility labeller (before/after run of Variant D)")
    parser.add_argument("--fresh", action="store_true", help="FIX R7: ignore checkpoints and finished runs")
    parser.add_argument("--retrieval-only", action="store_true", help="FIX R10: no API calls")
    args = parser.parse_args(argv)

    BASE_OUTPUT_DIR = args.output_dir
    if Path(BASE_OUTPUT_DIR).resolve() == Path(ASRUN_OUTPUT_DIR).resolve() or \
       Path(ASRUN_OUTPUT_DIR).resolve() in Path(BASE_OUTPUT_DIR).resolve().parents:
        sys.exit(f"FIX R3: refusing to write into {ASRUN_OUTPUT_DIR} (the as-run results).")
    USE_ASRUN_LABELLER = args.asrun_labeller

    valid_names   = [v[0] for v in VARIANTS]
    variants_to_run = VARIANTS
    if args.variant:
        if args.variant not in valid_names:
            log.error(
                f"Unknown variant '{args.variant}'. "
                f"Valid options: {valid_names}"
            )
            sys.exit(1)
        variants_to_run = [v for v in VARIANTS if v[0] == args.variant]
        log.info(f"--variant flag set: running {args.variant} only.")

    log.info("=" * 70)
    log.info("Stage 2 — Report Generation")
    log.info(f"Period  : {DATE_FROM} → {DATE_TO} | Chimney: {CHIMNEY or 'both'}")
    log.info(f"Model   : {LLM_MODEL}")
    log.info(f"Variants: {[(v[0], v[3]) for v in variants_to_run]}")
    log.info("=" * 70)

    # Parse permit corpus
    log.info("Loading permit corpus...")
    permit_chunks = parse_permit_chunks(PERMITS_PATH)
    log.info(f"  {len(permit_chunks)} active permit chunks loaded.")

    # Load event data
    log.info("Loading event data...")
    events_df     = pd.read_parquet(EVENTS_PARQUET)
    paragraphs_df = pd.read_parquet(PARAGRAPHS_PARQUET)

    events_df["event_datetime"] = pd.to_datetime(events_df["event_datetime"])
    paragraphs_df["datetime"]   = pd.to_datetime(paragraphs_df["datetime"])

    mask = (
        (events_df["event_datetime"] >= DATE_FROM) &
        (events_df["event_datetime"] <= DATE_TO + " 23:59:59")
    )
    if CHIMNEY:
        mask &= (events_df["chimney"] == CHIMNEY)

    events_filtered     = events_df[mask].reset_index(drop=True)
    para_mask           = paragraphs_df["event_idx"].isin(
        events_filtered["event_idx"]
    )
    paragraphs_filtered = paragraphs_df[para_mask].reset_index(drop=True)

    # Merge — include retrieval_query if present, fall back gracefully
    merge_cols = ["event_idx", "paragraph", "structured_json"]
    if "retrieval_query" in paragraphs_filtered.columns:
        merge_cols.append("retrieval_query")
        log.info("  retrieval_query field found — using clean paragraphs for retrieval.")
    else:
        log.warning(
            "  retrieval_query field not found in parquet — "
            "falling back to full paragraph for retrieval. "
            "Re-run Stage 1 Cells 21-22 to generate clean retrieval queries."
        )

    merged = events_filtered.merge(
        paragraphs_filtered[merge_cols],
        on="event_idx", how="left",
    )
    log.info(f"  {len(merged)} events in period.")

    # Shared components
    log.info("Initialising LLM client...")
    if llm_client is None and not args.retrieval_only:
        key_path = Path(os.path.expanduser(args.key_file))                      # FIX R2
        if not key_path.is_file():
            sys.exit(f"FIX R2: key file not found: {key_path}")
        api_key = next((l.strip() for l in key_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()), "")
        llm_client = OpenAI(base_url=LLM_BASE_URL, api_key=api_key)
    corpus_ids = [c.voorschrift_id for c in parse_permit_chunks(PERMITS_PATH, include_revoked=True)]   # FIX R6

    if components:                       # tests: stand-in models, no downloads
        bm25_index, cross_encoder, load_embedder = components
    else:
        load_embedder = load_embedder_and_embeddings
        log.info("Building BM25 index...")
        from rank_bm25 import BM25Okapi
        bm25_corpus = [c.content.lower().split() for c in permit_chunks]
        bm25_index  = BM25Okapi(bm25_corpus)
        log.info(f"  BM25 index built over {len(bm25_corpus)} chunks.")

        log.info(f"Loading cross-encoder: {CROSS_ENCODER_MODEL}")
        from sentence_transformers import CrossEncoder
        cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        log.info("  Cross-encoder loaded.")

    # Run variants
    # Embedder cache — load each model only once
    embedder_cache = {}

    def get_embedder(model_name):
        if model_name not in embedder_cache:
            embedder, embeddings = load_embedder(
                model_name, permit_chunks
            )
            embedder_cache[model_name] = (embedder, embeddings)
            log.info(
                f"  Embedder cached: {model_name} "
                f"(dim={embeddings.shape[1]})"
            )
        return embedder_cache[model_name]

    all_results = []
    for variant_name, top_k, retrieval_mode, embed_model in variants_to_run:
        embedder, permit_embeddings = get_embedder(embed_model)
        try:
            result = run_variant(
                variant_name=variant_name,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                embed_model=embed_model,
                permit_chunks=permit_chunks,
                permit_embeddings=permit_embeddings,
                embedder=embedder,
                merged=merged,
                llm_client=llm_client,
                bm25_index=bm25_index,
                cross_encoder=cross_encoder,
                fresh=args.fresh,                    # FIX R7
                retrieval_only=args.retrieval_only,  # FIX R10
                corpus_ids=corpus_ids,               # FIX R6
            )
            all_results.append(result)
        except Exception as e:
            log.error(
                f"VARIANT {variant_name} FAILED: {e}\n{traceback.format_exc()}"
            )
            all_results.append({"variant": variant_name, "error": str(e)})

    # Summary
    log.info("\n" + "=" * 70)
    log.info("GENERATION COMPLETE — SUMMARY")
    log.info("=" * 70)
    for r in all_results:
        if "error" in r:
            log.info(f"  {r['variant']}: FAILED — {r['error']}")
        elif "status" in r:
            log.info(f"  {r['variant']}: {r['status']}")
        else:
            log.info(
                f"  {r['variant']} ({r['embed_model']}) | "
                f"failed={r['failed_events']} | invented={r['hallucination_rate']:.1%} | "
                f"other plant={r['wrong_plant_rate']:.1%} | "
                f"unique_ids={r['diversity']['unique_ids_cited']} | "
                f"total_citations={r['diversity']['total_citations']}"
            )

    Path(BASE_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    if CostLedger and not args.retrieval_only and (Path(BASE_OUTPUT_DIR) / "cost_log.csv").is_file():   # FIX R12
        gt = CostLedger(Path(BASE_OUTPUT_DIR) / "cost_log.csv").grand_total()
        log.info(f"TOTAL in {BASE_OUTPUT_DIR}/cost_log.csv (all sessions, list price): {gt['calls']} calls | "
                 f"in {gt['prompt_tokens']:,} / out {gt['completion_tokens']:,} tokens | ${gt['usd']:.2f}")
    summary_path = Path(BASE_OUTPUT_DIR) / "generation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    log.info(f"\nSummary saved → {summary_path}")
    log.info("Next: st2_models.py (GPT-5-mini, GPT-5-nano), then the judge and rule checks on this folder.")
    failed = [r for r in all_results if "error" in r]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
