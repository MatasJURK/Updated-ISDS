"""
st3_ablation_v2.py - Sub-RQ 3 modality ablation, rerun with fixes.

Same structure and function names as the as-run st3_ablation.py (git tag `as-run`); every
change is marked "# FIX n" and listed below. The as-run script and its outputs in
Generation_Output/Sub3Ablation are not touched: everything this script writes goes to
Generation_v2/st3/<run>/.

Four conditions (the baseline is now generated in the same run):
  baseline     - all evidence
  no_aq        - AQ sensor readings removed from the event paragraph and JSON
  no_citizen   - Citizen complaint data removed
  no_weather   - Atmospheric context removed: the observations (wind, stability class) and
                 every statement derived from them (plume direction, offshore, "in plume
                 cone", "within plume window"). AQ and citizen evidence that was selected
                 with the weather is kept.

Comparison matrix records per event (vs baseline):
  - Which voorschriften are cited in each condition and repeat
  - Which voorschriften are dropped / newly introduced (consistently across repeats)
  - How much the cited set differs from the baseline, compared with how much it differs
    between baseline repeats (the noise floor)

Period-level comparison:
  - Does the overall investigation recommendation (Yes/No/Inconclusive) change?
  - Which permit conditions disappear from the period summary?

FIX LOG (as-run line numbers)
  FIX 1  Outputs go to Generation_v2/st3/<run>/, never Generation_Output; one log file per
         run in that folder (as-run appended to run_sub3_ablation.log in the repo root, l.33).
         File names carry the repeat (event_reports_<condition>_r<n>_<period>.json). A period
         report .txt holds only the model's text; its settings, prompt and finish reason go
         in the .json next to it (as-run wrote a header into the .txt, l.832-838).
  FIX 2  The baseline is generated in the same run with the same model and settings. As-run
         compared the ablations with the stored gpt-5.1 Variant D reports (l.711-724).
  FIX 3  Ablated evidence comes from st1_paragraphs_v2.py (Generation_v2/st3_inputs/
         event_evidence_v2.parquet): each paragraph and JSON is rebuilt from the Stage 1
         fields with the modality left out, and leak-tested there. strip_aq, strip_citizen,
         strip_weather and strip_structured_json (l.100-236) are removed: their keyword
         lists left raw_concentrations_ugm3 in 60/74 no_aq prompts and pg_class in 74/74
         no_weather prompts, and 36/74 no_citizen paragraphs unchanged.
  FIX 4  One event prompt for every condition: the stored Variant D prompt with only the
         paragraph line and the JSON line swapped (parse_user_input now returns exact
         slices). As-run rebuilt the prompt in its own words (l.318-336): a different task
         item 2, no "Respond entirely in English", and a duplicated "(top 8) ===" line.
         SYSTEM_ROLE is st2's (as-run l.62 differed).
  FIX 5  One period prompt for every condition (build_period_prompt_ablation): st2's
         template; only the statistics lines that carry a modality are dropped. The DATA
         CONSTRAINT blocks and the condition-specific instructions (l.364-413) are removed.
         Every condition asks item 4 to begin with Yes / No / Inconclusive, and "Permits
         cited" becomes "Permits retrieved" (the line lists the RETRIEVED ids).
  FIX 6  Model and settings: Qwen3.5 (GPT-5.1 is not available), with the model card's
         thinking-mode values for general tasks, stored with every output. As-run set no
         temperature (l.672-681). A reply that is empty or stops for any reason other than
         "stop" is marked failed, kept out of the period prompt and the metrics, and
         counted; API errors are retried. Free-model guard; key file outside the project
         folder (as-run read ./Data/API.txt, l.54).
  FIX 7  Repeats: every condition is generated REPEATS times (default 3), all conditions of
         repeat 1 first, so a run stopped early is still balanced.
  FIX 8  Calls run in parallel (WORKERS) inside the as-run event loop. Checkpoints and
         outputs store the settings; a resume with different settings stops instead of
         mixing results. Calls that ended in an API error are retried on resume.
  FIX 9  extract_cited_ids_from_report matches each report against the IDs retrieved for
         that event (pilot_model_comparison.cited_ids) instead of the CANONICAL_IDS
         whitelist (l.430-439), which missed most of the corpus and read "2" as one ID.
  FIX 10 classify_recommendation reads the required first word of period item 4 and keeps
         the text it read. Event reports are not classified: the event prompt never asks
         for a recommendation, and the as-run keyword counts (l.498-546) gave the baseline
         62 "no", 12 "unclear", 0 "yes".
  FIX 11 build_comparison_matrix compares each ablation with the spread between baseline
         repeats, and adds failed reports, wrong-chimney citations and unsupported IDs.
  FIX 12 check_inputs runs every test that needs no API calls before any run: baseline
         prompt = stored Variant D prompt for every event, no leaks in any ablated prompt,
         period builder = st2's with FIX 5 switched off.
  FIX 13 (RERUN, October 2026) Inputs and outputs follow the rerun. The baseline is the RERUN Variant D
         (Generation_v2/st2_rerun/VariantD; as run: Generation_Output/VariantD): its stored prompts
         must equal the baseline built from the FINAL stage 1 (st1_paragraphs_v2 FIX S1), and check_inputs
         refuses a Variant D whose run_meta is missing, incomplete or from the as-run labeller. Outputs
         go to Generation_v2/st3_rerun/<run>/ so they can never be mixed with the first SRQ3 run.
  FIX 14 (RERUN) The period prompt is st2's NEW template (st2 FIX R8, R11): "Events with no postcode
         in the plume path" (as run "Offshore events"), "rank by aq_severity_z" (as run aq_composite_z),
         "Permits retrieved", the Yes / No / Inconclusive line, failed or empty reports left out and
         counted. With PERIOD_FIXES on, the baseline period prompt must equal st2's build_period_prompt
         byte for byte (check_inputs also tests it with one failed report); PERIOD_FIXES off gives the
         as-run template. The no_weather condition drops the "no postcode in the plume path" line, the
         no_aq condition the AQ line, as before.
  FIX 15 (RERUN, November 2026) Generator = gpt-5.1, the model of the main results (st2 Variant D), a PAID
         model: PAID_MODELS lets this one model through the guard (every other model outside FREE_MODELS
         is still refused). Qwen3.5 values removed: top_p, top_k, min_p, presence_penalty and
         repetition_penalty are None and are not sent (set a value to send it). Settings as st2 except
         the temperature: max_tokens 7,000 for events and period reports, temperature 1.0 (st2 used 0; at 0
         the three repeats would be almost identical and the noise floor meaningless). Every record also
         stores prompt_tokens and served_model (the model the proxy actually answered with). Outputs of
         different settings never mix: use a NEW run name (--run gpt51) if the folder holds Qwen outputs.

USAGE (repo root)
  python st3_ablation_v2.py --check           tests only, no API calls
  python st3_ablation_v2.py --smoke           2 events x 4 conditions x repeat 1 -> smoke/
  python st3_ablation_v2.py --repeats 1       repeat 1 -> main/
  python st3_ablation_v2.py                   repeats 1-3 -> main/ (finished parts are reused)
  python st3_ablation_v2.py --compare-only    comparison matrix from finished outputs, no API
  Options: --run NAME  --workers N  --retry-failed  --no-period  --key-file PATH
"""

import os
import re
import ast
import json
import time
import logging
import argparse
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

import st1_paragraphs_v2 as evidence_v2          # FIX 3: conditions and leak scanner
import pilot_model_comparison as pilot           # FIX 6/9: think-tag stripping, citation metrics

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Logging (FIX 1: the file handler is added in main(), inside the run folder)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# CONFIGURATION  - edit these to match your local paths

DATE_FROM = "2025-03-01"
DATE_TO   = "2025-03-31"

# Path to VariantD event_reports JSON (FIX 4: its stored prompts and contexts are reused)
VARIANT_D_EVENTS_JSON = (
    f"./Generation_v2/st2_rerun/VariantD/"        # FIX 13 (as run: ./Generation_Output/VariantD/)
    f"event_reports_{DATE_FROM}_to_{DATE_TO}.json"
)
EVIDENCE_PARQUET = "./Generation_v2/st3_inputs/event_evidence_v2.parquet"   # FIX 3
EVENTS_PARQUET   = "./Processed/aggregated_events.parquet"                  # FIX 5: period statistics
ST2_SCRIPT       = "./st2_retrieval_generation.py"                          # FIX 12: checks only

BASE_OUTPUT_DIR = "./Generation_v2/st3_rerun"                               # FIX 1 / FIX 13 (first run: ./Generation_v2/st3)
PERIOD_SLUG     = f"{DATE_FROM}_to_{DATE_TO}"

LLM_BASE_URL   = "https://llmproxy.uva.nl/v1"
KEY_FILE       = "~/Desktop/Files/API.txt"       # FIX 6: must be OUTSIDE the project folder
LLM_MODEL      = "gpt-5.1"                       # FIX 15 (RERUN): the generator of the main results (as run: Qwen3.5)
FREE_MODELS    = {"gpt-oss-120b", "qwen3.5", "qwen3.6", "mistral-small-3.2"}
PAID_MODELS    = {"gpt-5.1"}                     # FIX 15: the only paid model this script may call
LLM_MAX_TOKENS    = 7000     # FIX 15: as st2 (gpt-5.1 has no reasoning tokens; its longest event report used 1,278)
PERIOD_MAX_TOKENS = 7000     # FIX 15: as st2 (its period report used 3,978)
CONTEXT_LIMIT     = 128_000  # pre-flight limit, kept conservative: gpt-5.1 accepted the st2 period prompt of 83,906 tokens

# FIX 15: sampling. gpt-5.1 gets only max_tokens and temperature, as in st2. None = not sent.
TEMPERATURE        = 1.0      # NOT 0: with temperature 0 the repeats are almost identical (st2 ran at 0)
TOP_P              = None
TOP_K              = None     # not an OpenAI field: would go in extra_body
MIN_P              = None     # extra_body
PRESENCE_PENALTY   = None
REPETITION_PENALTY = None     # extra_body
ATTEMPTS           = 3        # retries on API errors

REPEATS          = 3          # FIX 7
WORKERS          = 4          # FIX 8: parallel calls; lower it on 429/504 errors
CHECKPOINT_EVERY = 5          # save progress every N events
SMOKE_EVENTS     = 2
PERIOD_FIXES     = True       # FIX 5: Yes/No/Inconclusive line + "Permits retrieved" label

SETTINGS = {                  # stored with every output (FIX 6, FIX 8)
    "model": LLM_MODEL, "base_url": LLM_BASE_URL, "temperature": TEMPERATURE, "top_p": TOP_P,
    "top_k": TOP_K, "min_p": MIN_P, "presence_penalty": PRESENCE_PENALTY,
    "repetition_penalty": REPETITION_PENALTY, "max_tokens_event": LLM_MAX_TOKENS,
    "max_tokens_period": PERIOD_MAX_TOKENS, "period_fixes": PERIOD_FIXES,
}

# CONSTANTS

# FIX 4: st2's SYSTEM_ROLE and HALLUCINATION_GUARD, word for word (st2_retrieval_generation.py
# l.263 and l.271); test_st3_ablation_v2.py checks that they still match.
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

ABLATION_CONDITIONS = ["no_aq", "no_citizen", "no_weather"]
CONDITIONS          = ["baseline"] + ABLATION_CONDITIONS          # FIX 2

# The placeholder lines ("[Air quality data not available for this event.]" etc.) are now set
# in st1_paragraphs_v2.PLACEHOLDER, where the ablated paragraphs are built (FIX 3).

# ABLATED EVIDENCE (FIX 3)
# The as-run strip_aq / strip_citizen / strip_weather / strip_structured_json deleted text
# from finished paragraphs with keyword lists, which missed fields and sentences. The
# paragraphs are now built by st1_paragraphs_v2.py from the Stage 1 fields, with every
# sentence and JSON field tagged with the modality it depends on; this script only loads them.

def load_ablated_evidence(path: str = EVIDENCE_PARQUET) -> dict:
    """{(condition, event_idx): (paragraph, structured_json)} for every event and condition."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run st1_paragraphs_v2.py first "
                                f"(it writes the file only if its tests pass).")
    df = pd.read_parquet(path)
    return {(r.condition, int(r.event_idx)): (r.paragraph, r.structured_json)
            for r in df.itertuples(index=False)}


# PROMPT MANIPULATION
#
# Rather than re-reading the parquet, we parse the stored user_input from
# VariantD event_reports. Structure of user_input (from build_event_prompt):
#
#   === EMISSION EVENT ===
#   Chimney   : ...
#   Timestamp : ...
#   Event type: ...
#
#   --- Natural language summary ---
#   [paragraph]
#
#   --- Structured data (JSON) ---
#   [structured_json]
#
#   === RETRIEVED PERMIT CONDITIONS (top 8) ===
#   [permit context]
#
#   === TASK ===
#   ...
# =============================================================================

SECTION_SUMMARY    = "--- Natural language summary ---"
SECTION_STRUCTURED = "--- Structured data (JSON) ---"
SECTION_PERMITS    = "=== RETRIEVED PERMIT CONDITIONS"
SECTION_TASK       = "=== TASK ==="


def parse_user_input(user_input: str) -> dict:
    """
    Split a stored user_input string into exact slices (FIX 4: as-run stripped whitespace and
    rebuilt the text, so its prompts could not equal the stored ones). Joining the five
    slices in order gives back user_input exactly.
    """
    for marker in (SECTION_SUMMARY, SECTION_STRUCTURED, SECTION_PERMITS):
        if user_input.count(marker) != 1:
            raise ValueError(f"marker {marker!r} occurs {user_input.count(marker)} times")
    p_start = user_input.index(SECTION_SUMMARY) + len(SECTION_SUMMARY) + 1      # after its newline
    p_end   = user_input.index("\n\n" + SECTION_STRUCTURED)
    j_start = user_input.index(SECTION_STRUCTURED) + len(SECTION_STRUCTURED) + 1
    j_end   = user_input.index("\n\n" + SECTION_PERMITS)
    return {
        "before_paragraph": user_input[:p_start],          # header
        "paragraph":        user_input[p_start:p_end],
        "between":          user_input[p_end:j_start],
        "structured_json":  user_input[j_start:j_end],
        "after_json":       user_input[j_end:],            # permit context + task + guard
    }


def build_ablated_prompt(user_input: str, condition: str, event_idx: int, evidence: dict) -> str:
    """
    FIX 4: the stored Variant D prompt with only the paragraph and the JSON swapped for the
    condition's versions. For the baseline this returns the stored prompt unchanged.
    """
    parts = parse_user_input(user_input)
    paragraph, structured_json = evidence[(condition, event_idx)]
    return (parts["before_paragraph"] + paragraph + parts["between"]
            + structured_json + parts["after_json"])


def check_inputs(baseline_events: list, evidence: dict, merged: pd.DataFrame) -> list:
    """
    FIX 12: every test that needs no API calls. Returns a list of problems (empty = passed).
    """
    problems = []
    if sorted(merged["event_idx"].astype(int)) != sorted(int(e["event_idx"]) for e in baseline_events):
        problems.append("March events in aggregated_events.parquet != stored Variant D events")
    for e in baseline_events:
        eid = int(e["event_idx"])
        try:
            parts = parse_user_input(e["user_input"])
        except ValueError as x:
            problems.append(f"event {eid}: {x}")
            continue
        if (CONDITIONS[0], eid) not in evidence:
            problems.append(f"event {eid}: missing from {EVIDENCE_PARQUET}")
            continue
        # the stored st2 input and the tested evidence must be the same text
        if (parts["paragraph"], parts["structured_json"]) != evidence[("baseline", eid)]:
            problems.append(f"event {eid}: stored paragraph/JSON != evidence baseline")
        if build_ablated_prompt(e["user_input"], "baseline", eid, evidence) != e["user_input"]:
            problems.append(f"event {eid}: baseline prompt != stored Variant D prompt")
        for condition in ABLATION_CONDITIONS:
            if (condition, eid) not in evidence:
                problems.append(f"event {eid}: {condition} missing from {EVIDENCE_PARQUET}")
                continue
            p = parse_user_input(build_ablated_prompt(e["user_input"], condition, eid, evidence))
            if (p["before_paragraph"], p["between"], p["after_json"]) != \
               (parts["before_paragraph"], parts["between"], parts["after_json"]):
                problems.append(f"event {eid} {condition}: text outside the evidence differs")
            removed = evidence_v2.CONDITIONS[condition]
            for mod, pattern, ctx in (evidence_v2.scan_text(p["paragraph"], removed)
                                      + evidence_v2.scan_json(p["structured_json"], removed)):
                problems.append(f"event {eid} {condition}: leak {mod}/{pattern}: {ctx}")
    # FIX 13: the Variant D this baseline comes from must be the finished rerun with the fixed labeller
    meta_path = Path(VARIANT_D_EVENTS_JSON).with_name(f"run_meta_{PERIOD_SLUG}.json")
    if not meta_path.is_file():
        problems.append(f"{meta_path} not found: is {VARIANT_D_EVENTS_JSON} the RERUN Variant D?")
    else:
        d_meta = json.load(open(meta_path, encoding="utf-8"))
        if not d_meta.get("complete") or d_meta.get("settings", {}).get("labeller") != "fixed (R1)":
            problems.append(f"{meta_path}: Variant D run is incomplete or did not use the fixed labeller (R1)")
    # FIX 14: the period builder, with the period fixes on, must reproduce the rerun st2's exactly
    src = Path(ST2_SCRIPT).read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "build_period_prompt")
    ns = {"np": np, "pd": pd, "HALLUCINATION_GUARD": HALLUCINATION_GUARD}
    exec(ast.get_source_segment(src, fn), ns)
    probes = {"all reports valid": baseline_events}
    if baseline_events:           # reports that must be left out and counted, each for a different reason
        for label, changes in (("one report marked failed", {"failed": True, "llm_report": "partial text"}),
                               ("one empty report", {"failed": False, "llm_report": ""}),
                               ("one [GENERATION FAILED] report", {"failed": False, "llm_report": "[GENERATION FAILED: x]"})):
            probe = [dict(e) for e in baseline_events]
            probe[0].update(changes)
            probes[label] = probe
    for label, events in probes.items():
        if build_period_prompt_ablation(events, "baseline", DATE_FROM, DATE_TO, merged, fixes=True) \
                != ns["build_period_prompt"](events, merged, DATE_FROM, DATE_TO):
            problems.append(f"period builder (baseline, {label}) != st2 build_period_prompt")
    return problems


# PERIOD REPORT BUILDER
# (FIX 5: st2's period template for every condition; the statistics lines that carry a
#  modality are dropped in that condition, nothing else changes)

def period_stats_block(merged: pd.DataFrame, n_valid: int, n_skipped: int, condition: str,
                       fixes: bool = True) -> str:
    aq_scores    = merged["aq_composite_z"].dropna().tolist()   # alias of aq_severity_z (same values)
    n_offshore   = int(merged["offshore_flag"].sum())
    n_concurrent = int((merged["concurrent_share"] < 1.0).sum())
    lines = [
        f"Period         : {DATE_FROM} to {DATE_TO}\n",
        f"Total events   : {n_valid}\n",
    ]
    if n_skipped:
        lines.append(f"Excluded (generation failed): {n_skipped}\n")
    if condition != "no_weather":
        # FIX 14: st2 FIX R11 (stage 1 K6 changed what the flag means); as run "Offshore events"
        lines.append(f"{'Events with no postcode in the plume path' if fixes else 'Offshore events'}: {n_offshore}\n")
    if condition != "no_aq":
        lines.append(f"Concurrent events (shared attribution): {n_concurrent}\n")
    else:
        lines.append(f"Concurrent events: {n_concurrent}\n")     # the count is not AQ data
    if aq_scores and condition != "no_aq":
        lines.append(f"AQ z-score     : mean={np.mean(aq_scores):.2f}, "
                     f"max={np.max(aq_scores):.2f}\n")
    return "".join(lines)


def build_period_prompt_ablation(
    event_reports: list,
    condition: str,
    date_from: str,
    date_to: str,
    merged: pd.DataFrame,
    fixes: bool = PERIOD_FIXES,
) -> str:
    # Filter out events where generation failed - their text would inject garbage into the
    # period context (FIX 6: also replies marked failed, e.g. cut off at max_tokens)
    valid_reports = [
        er for er in event_reports
        if not er.get("failed") and not str(er.get("llm_report", "")).startswith(
            ("[SKIPPED", "[GENERATION FAILED", "[PERIOD REPORT GENERATION FAILED")
        )
        and (not fixes or str(er.get("llm_report", "")).strip())          # FIX 14: st2 also leaves out empty reports
    ]
    n_skipped = len(event_reports) - len(valid_reports)

    label = "Permits retrieved" if fixes else "Permits cited"                 # FIX 5
    summaries = []
    for er in valid_reports:
        summaries.append(
            f"[Event {er['event_idx']} | {er['chimney']} | {er['event_datetime']}]\n"
            f"{label}: {', '.join(er['retrieved_ids'])}\n"
            f"{er['llm_report']}"
        )
    all_summaries = f"\n\n{'='*60}\n\n".join(summaries)
    period_stats  = period_stats_block(merged, len(valid_reports), n_skipped, condition, fixes)
    item4 = ("4. Overall recommendation: does this period warrant a formal investigation and why?\n"
             + ("   Begin your answer to item 4 with one of: Yes / No / Inconclusive.\n" if fixes else ""))

    return f"""=== PERIOD COMPLIANCE REVIEW ===
{period_stats}
=== PER-EVENT MINI-REPORTS ===
{all_summaries}

=== TASK ===
Based on the per-event reports above, write a consolidated compliance
assessment for this period. Structure it as:
1. Executive summary (3-5 sentences)
2. Recurring permit conditions of concern (group events by voorschriftnummer)
3. Highest-severity events (rank by {'aq_severity_z' if fixes else 'aq_composite_z'}, note any with citizen descriptor evidence)
{item4}5. Data limitations for this assessment

Only cite voorschriftnummers that appear in the per-event reports above.
Write the full assessment in English.
{HALLUCINATION_GUARD}
"""


# COMPARISON MATRIX BUILDERS

def extract_cited_ids_from_report(text: str, retrieved_ids: list) -> set:
    """
    FIX 9: the retrieved IDs (for that event, or for the period the union over its events)
    that the report cites. Bracketed exact or short matches first; bare matches use strict
    boundaries, so "1.2.20" does not match inside "1.2.20.H.f".
    """
    return pilot.cited_ids(text or "", retrieved_ids)


# The item 4 heading, as the period prompt words it ("4. Overall recommendation: ..."), at the
# start of a line, with or without markdown (#, **). A bare "4." is not enough: numbered lists
# inside sections 2-3 also start with "4.".
REC_HEADING_RE = re.compile(r"^[#*_\s]*(?:4\s*[.):]\s*)?[*_]*\s*overall\s+recommendation[^\n]*", re.I | re.M)
ITEM4_RE       = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?\s*4\s*[.)][^\n]*", re.M)
# The answer must START with the label, followed by bold/italic markers (**Yes**), punctuation,
# a dash or the end of the line, so "No single event shows ..." is not read as "No".
ANSWER_RE      = re.compile(r"^[\s*_\"'>]*(yes|no|inconclusive)(?=$|[*_]|\s*[.,:;!)\u2013\u2014-]|\s+$)", re.I)


def classify_recommendation(report_text: str) -> tuple:
    """
    FIX 10: the recommendation of a PERIOD report. The prompt asks item 4 to begin with
    Yes / No / Inconclusive, so the label is the first word of the answer: the rest of the
    heading line (after an echoed question) or else the first non-empty line below it. If
    the answer does not start that way the label is "unparsed": read that report yourself.
    Returns (label, text it read). Labels: Yes, No, Inconclusive, unparsed, no item 4.
    """
    text = report_text or ""
    m = REC_HEADING_RE.search(text) or ITEM4_RE.search(text)
    if not m:
        return "no item 4", ""
    heading = m.group(0)
    rest = heading.split("?", 1)[1] if "?" in heading else re.sub(
        r"^[#*_\s]*(?:4\s*[.):]\s*)?[*_]*\s*overall\s+recommendation[*_]*\s*[:\u2013\u2014-]?", "", heading, flags=re.I)
    after = text[m.end():]
    answer = rest.strip(" *_") or next((line for line in after.split("\n") if line.strip(" *_#")), "")
    found = ANSWER_RE.match(answer)
    label = found.group(1).capitalize() if found else "unparsed"
    return label, (answer.strip() + " ... " + after.strip()[:150]).replace("\n", " ")[:250]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def build_comparison_matrix(
    events_by_condition: dict,
    periods_by_condition: dict,
) -> dict:
    """
    Build the structured Sub-RQ 3 comparison matrix.

    events_by_condition  : {(condition, repeat): [event records]}
    periods_by_condition : {(condition, repeat): period report text}

    Returns a dict with:
      - per_event: per-event cited IDs per condition and repeat, IDs dropped/added
      - period_summary: recommendation per condition and repeat
      - aggregate: summary statistics per condition

    "Dropped" = cited in every baseline repeat but in no repeat of the condition; "added" =
    the reverse. Citation overlap compares baseline with the condition (all repeat pairs)
    against baseline with itself (FIX 11: the noise floor).
    """
    repeats = sorted({r for (_, r) in events_by_condition})
    report  = {}       # (condition, repeat, event_idx) -> metrics
    events  = {}
    for (condition, repeat), recs in events_by_condition.items():
        for er in recs:
            eid = int(er["event_idx"])
            events[eid] = er
            row = {"failed": bool(er.get("failed")), "chars": len(er.get("llm_report") or "")}
            if not row["failed"]:
                text   = er["llm_report"]
                scopes = {r: pilot.chunk_scope(r, c) for r, c in zip(er["retrieved_ids"], er["retrieved_contexts"])}
                cited  = extract_cited_ids_from_report(text, er["retrieved_ids"])
                row.update(
                    cited_ids=sorted(cited),
                    wrong_chimney_ids=sorted(r for r in cited if scopes[r] not in ("shared", er["chimney"])),
                    unsupported_ids=sorted(pilot.unsupported_ids(text, er)),
                    sections_found=sum(bool(rx.search(text)) for rx in pilot.SECTION_RE.values()),
                )
            report[(condition, repeat, eid)] = row

    def cited_sets(condition, eid):
        return [set(report[(condition, r, eid)]["cited_ids"]) for r in repeats
                if (condition, r, eid) in report and not report[(condition, r, eid)]["failed"]]

    per_event, stability = [], {c: [] for c in ABLATION_CONDITIONS}
    for eid in sorted(events):
        er = events[eid]
        base_sets = cited_sets("baseline", eid)
        noise = [jaccard(a, b) for a, b in itertools.combinations(base_sets, 2)]
        event_row = {
            "event_idx":      eid,
            "chimney":        er["chimney"],
            "event_datetime": er["event_datetime"],
            "baseline_ids":   {r: report[("baseline", r, eid)].get("cited_ids")
                               for r in repeats if ("baseline", r, eid) in report},
            "conditions":     {},
        }
        for condition in ABLATION_CONDITIONS:
            abl_sets = cited_sets(condition, eid)
            if not abl_sets or not base_sets:
                event_row["conditions"][condition] = {"status": "missing or failed"}
                continue
            always_base = set.intersection(*base_sets)
            always_abl  = set.intersection(*abl_sets)
            effect      = [jaccard(a, b) for a in base_sets for b in abl_sets]
            event_row["conditions"][condition] = {
                "cited_ids":     {r: report[(condition, r, eid)].get("cited_ids")
                                  for r in repeats if (condition, r, eid) in report},
                "ids_dropped":   sorted(always_base - set.union(*abl_sets)),
                "ids_added":     sorted(always_abl - set.union(*base_sets)),
                "j_baseline_vs_baseline": round(float(np.mean(noise)), 3) if noise else None,
                "j_baseline_vs_condition": round(float(np.mean(effect)), 3),
            }
            if noise:
                stability[condition].append(float(np.mean(noise)) - float(np.mean(effect)))
        per_event.append(event_row)

    # Period-level summary (FIX 10)
    period_summary = {}
    for (condition, repeat), text in sorted(periods_by_condition.items()):
        label, read = classify_recommendation(text)
        union_ids = sorted({i for er in events_by_condition.get((condition, repeat), [])
                            for i in er["retrieved_ids"]})
        period_summary.setdefault(condition, {})[f"r{repeat}"] = {
            "recommendation": label,
            "text_after_item_4": read,
            "cited_ids": sorted(extract_cited_ids_from_report(text, union_ids)),
        }

    # Aggregate statistics
    rng = np.random.default_rng(0)
    aggregate = {}
    for condition in CONDITIONS:
        rows = [v for (c, _, _), v in report.items() if c == condition]
        ok   = [v for v in rows if not v["failed"]]
        entry = {
            "n_reports":                     len(rows),
            "n_failed":                      len(rows) - len(ok),
            "mean_ids_cited":                round(float(np.mean([len(v["cited_ids"]) for v in ok])), 2) if ok else None,
            "share_with_wrong_chimney_cite": round(float(np.mean([bool(v["wrong_chimney_ids"]) for v in ok])), 3) if ok else None,
            "share_with_unsupported_id":     round(float(np.mean([bool(v["unsupported_ids"]) for v in ok])), 3) if ok else None,
            "mean_sections_found":           round(float(np.mean([v["sections_found"] for v in ok])), 2) if ok else None,
            "mean_chars":                    round(float(np.mean([v["chars"] for v in ok]))) if ok else None,
        }
        recs = [v["recommendation"] for v in period_summary.get(condition, {}).values()]
        entry["period_recommendations"] = dict(Counter(recs))
        if condition != "baseline":
            evaluated = [e for e in per_event if "ids_dropped" in e["conditions"][condition]]
            dropped   = [i for e in evaluated for i in e["conditions"][condition]["ids_dropped"]]
            diff      = np.array(stability[condition])
            entry.update({
                "n_events_evaluated":        len(evaluated),
                "mean_ids_dropped":          round(len(dropped) / max(len(evaluated), 1), 2),
                "top_dropped_voorschriften": [{"id": k, "count": v} for k, v in Counter(dropped).most_common(5)],
                "mean_j_baseline_vs_baseline":  round(float(np.mean([e["conditions"][condition]["j_baseline_vs_baseline"]
                                                                    for e in evaluated if e["conditions"][condition]["j_baseline_vs_baseline"] is not None])), 3)
                                                if len(diff) else None,
                "mean_j_baseline_vs_condition": round(float(np.mean([e["conditions"][condition]["j_baseline_vs_condition"]
                                                                    for e in evaluated])), 3) if evaluated else None,
            })
            if len(diff):
                boots = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
                entry["overlap_difference"] = round(float(diff.mean()), 3)
                entry["overlap_difference_95ci"] = [round(float(np.percentile(boots, 2.5)), 3),
                                                    round(float(np.percentile(boots, 97.5)), 3)]
                try:
                    from scipy.stats import wilcoxon
                    entry["overlap_difference_wilcoxon_p"] = (round(float(wilcoxon(diff, zero_method="zsplit").pvalue), 4)
                                                              if np.any(diff) else 1.0)
                except ImportError:
                    entry["overlap_difference_wilcoxon_p"] = "scipy not installed"
            else:
                entry["overlap_difference"] = "needs at least 2 baseline repeats"
            base_recs = Counter(v["recommendation"] for v in period_summary.get("baseline", {}).values())
            cond_recs = Counter(recs)
            entry["period_rec_changed"] = (base_recs.most_common(1)[0][0] != cond_recs.most_common(1)[0][0]
                                           if base_recs and cond_recs else None)
        aggregate[condition] = entry

    return {
        "period":    PERIOD_SLUG,
        "baseline":  "generated in this run (FIX 2)",
        "model":     LLM_MODEL,
        "settings":  SETTINGS,
        "repeats":   repeats,
        "read_me":   "overlap_difference = citation overlap between baseline repeats minus overlap "
                     "between baseline and condition, per event. Above 0 with a 95% interval that "
                     "excludes 0: removing the modality changed which conditions are cited by more "
                     "than chance. Check every period label against text_after_item_4.",
        "per_event": per_event,
        "period_summary": period_summary,
        "aggregate": aggregate,
    }


# LLM CALL

def load_key(path: str) -> str:
    """FIX 6: the key file must be outside the project folder (zips ignore .gitignore)."""
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(p):
        raise SystemExit(f"API key file not found: {p}")
    if p.startswith(os.path.abspath(os.getcwd()) + os.sep):
        raise SystemExit(f"Key file {p} is inside the project folder - move it out.")
    return open(p, encoding="utf-8").readline().strip()


def request_kwargs(prompt: str, max_tokens: int) -> dict:
    """FIX 15: the arguments of one call. Sampling values that are None are not sent."""
    kwargs = {
        "model":       LLM_MODEL,
        "max_tokens":  max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_ROLE},
            {"role": "user",   "content": prompt},
        ],
    }
    if TEMPERATURE is not None:           # None = send none (the model's default, 1.0 for gpt-5.1)
        kwargs["temperature"] = TEMPERATURE
    if TOP_P is not None:
        kwargs["top_p"] = TOP_P
    if PRESENCE_PENALTY is not None:
        kwargs["presence_penalty"] = PRESENCE_PENALTY
    extra = {k: v for k, v in (("top_k", TOP_K), ("min_p", MIN_P),
                               ("repetition_penalty", REPETITION_PENALTY)) if v is not None}
    if extra:
        kwargs["extra_body"] = extra
    return kwargs


def call_llm(client: OpenAI, prompt: str, max_tokens: int = LLM_MAX_TOKENS) -> dict:
    """FIX 6: pinned settings; failure = empty reply or finish_reason other than "stop"."""
    if LLM_MODEL.lower() not in FREE_MODELS | PAID_MODELS:                        # FIX 15
        raise SystemExit(f"Refusing to call {LLM_MODEL}: not an approved model "
                         f"(free: {sorted(FREE_MODELS)}; paid: {sorted(PAID_MODELS)}).")
    error = None
    for attempt in range(1, ATTEMPTS + 1):
        t0 = time.time()
        try:
            response = client.chat.completions.create(**request_kwargs(prompt, max_tokens))
            choice  = response.choices[0]
            raw     = choice.message.content or ""
            content = pilot.THINK_RE.sub("", raw).strip()           # Qwen-style reasoning, if shown
            usage   = getattr(response, "usage", None)
            return {
                "content":           content,
                "failed":            (not content) or choice.finish_reason != "stop",
                "finish_reason":     choice.finish_reason,
                "error":             None,
                "prompt_tokens":     getattr(usage, "prompt_tokens", None),      # FIX 15
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "served_model":      getattr(response, "model", None),           # FIX 15
                "seconds":           round(time.time() - t0, 1),
            }
        except Exception as e:     # every failure is recorded
            error = f"{type(e).__name__}: {str(e)[:300]}"
            log.warning(f"  attempt {attempt}/{ATTEMPTS} failed: {error}")
            time.sleep(10 * attempt)
    return {"content": "", "failed": True, "finish_reason": None, "error": error,
            "prompt_tokens": None, "completion_tokens": None, "served_model": None, "seconds": None}


def generate_event(client: OpenAI, base_er: dict, condition: str, repeat: int, evidence: dict) -> dict:
    """One event report for one condition and repeat, in the st2 report format (+ v2 fields)."""
    event_idx = int(base_er["event_idx"])
    prompt = build_ablated_prompt(base_er["user_input"], condition, event_idx, evidence)
    result = call_llm(client, prompt)
    return {
        "event_idx":          event_idx,
        "chimney":            base_er["chimney"],
        "event_datetime":     base_er["event_datetime"],
        "condition":          condition,
        "repeat":             repeat,                               # FIX 7
        "ablated_prompt":     prompt,
        "llm_report":         result["content"],
        "retrieved_ids":      base_er.get("retrieved_ids", []),
        "retrieved_contexts": base_er.get("retrieved_contexts", []),  # for the judge
        "retrieval_scores":   base_er.get("retrieval_scores", []),
        "model":              LLM_MODEL,
        "failed":             result["failed"],                     # FIX 6
        "finish_reason":      result["finish_reason"],
        "error":              result["error"],
        "prompt_tokens":      result["prompt_tokens"],              # FIX 15
        "completion_tokens":  result["completion_tokens"],
        "served_model":       result["served_model"],               # FIX 15
        "seconds":            result["seconds"],
        "settings":           SETTINGS,                             # FIX 8
    }


# CHECKPOINT HELPERS

class StaleOutput(Exception):
    pass


def check_settings(records: list, path: Path):
    """FIX 8: never mix outputs made with different settings."""
    bad = [r["event_idx"] for r in records if r.get("settings") != SETTINGS]
    if bad:
        raise StaleOutput(f"{path} was made with different settings (events {bad[:5]}...). "
                          f"Use a new --run name or move the old folder away; never mix the two.")


def load_checkpoint(path: Path) -> list:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        check_settings(data, path)
        data = [r for r in data if r.get("error") is None]           # FIX 8: retry API errors
        log.info(f"  Resumed from checkpoint: {len(data)} events already done.")
        return data
    return []


def save_checkpoint(path: Path, data: list):
    tmp = path.with_suffix(".tmp")                                   # write, then rename
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


# MAIN

def load_outputs(output_dir: Path) -> tuple:
    """Finished event and period outputs in a run folder (used by --compare-only)."""
    events, periods = {}, {}
    for f in sorted(output_dir.glob(f"event_reports_*_r*_{PERIOD_SLUG}.json")):
        m = re.match(rf"event_reports_(.+)_r(\d+)_{re.escape(PERIOD_SLUG)}\.json$", f.name)
        if m and m.group(1) in CONDITIONS:
            events[(m.group(1), int(m.group(2)))] = json.load(open(f, encoding="utf-8"))
    for f in sorted(output_dir.glob(f"period_report_*_r*_{PERIOD_SLUG}.txt")):
        m = re.match(rf"period_report_(.+)_r(\d+)_{re.escape(PERIOD_SLUG)}\.txt$", f.name)
        if m and m.group(1) in CONDITIONS:
            periods[(m.group(1), int(m.group(2)))] = f.read_text(encoding="utf-8")
    return events, periods


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sub-RQ 3 modality ablation, rerun with fixes")
    parser.add_argument("--check",        action="store_true", help="tests only, no API calls")
    parser.add_argument("--smoke",        action="store_true", help="2 events x 4 conditions x repeat 1")
    parser.add_argument("--compare-only", action="store_true", help="comparison matrix from finished outputs")
    parser.add_argument("--run",          default="main")
    parser.add_argument("--repeats",      type=int, default=REPEATS)
    parser.add_argument("--workers",      type=int, default=WORKERS)
    parser.add_argument("--retry-failed", action="store_true", help="re-run reports saved as failed")
    parser.add_argument("--no-period",    action="store_true")
    parser.add_argument("--key-file",     default=KEY_FILE)
    args = parser.parse_args(argv)

    output_dir = Path(BASE_OUTPUT_DIR) / ("smoke" if args.smoke else args.run)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_dir / f"run_sub3_ablation_v2_{time.strftime('%Y%m%d-%H%M%S')}.log",
                                       encoding="utf-8")                                         # FIX 1
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(file_handler)
    try:
        return run(args, output_dir)
    except StaleOutput as e:
        log.error(str(e))
        return 2
    finally:
        log.removeHandler(file_handler)
        file_handler.close()


def run(args, output_dir: Path) -> int:
    repeats = 1 if args.smoke else args.repeats
    log.info("=" * 70)
    log.info("Sub-RQ 3 Modality Ablation (v2)")
    log.info(f"Period    : {DATE_FROM} -> {DATE_TO}")
    log.info(f"Model     : {LLM_MODEL} | temperature {TEMPERATURE} | repeats {repeats}")
    log.info(f"Conditions: {CONDITIONS}")
    log.info(f"Output    : {output_dir}")
    log.info("=" * 70)

    # Load the stored VariantD reports (prompts and contexts are reused, FIX 4)
    log.info(f"Loading VariantD prompts and contexts: {VARIANT_D_EVENTS_JSON}")
    with open(VARIANT_D_EVENTS_JSON, encoding="utf-8") as f:
        baseline_events = json.load(f)
    log.info(f"  {len(baseline_events)} events loaded.")
    evidence = load_ablated_evidence()
    merged = pd.read_parquet(EVENTS_PARQUET)
    merged["event_datetime"] = pd.to_datetime(merged["event_datetime"])
    merged = merged[(merged["event_datetime"] >= DATE_FROM) &
                    (merged["event_datetime"] <= DATE_TO + " 23:59:59")].reset_index(drop=True)

    # FIX 12: tests before anything else
    problems = check_inputs(baseline_events, evidence, merged)
    if problems:
        for p in problems[:30]:
            log.error(f"  CHECK FAILED: {p}")
        log.error(f"{len(problems)} problems - nothing was sent.")
        return 1
    log.info("Checks passed: baseline prompts = stored (rerun) Variant D prompts, no leaks, "
             "period builder = the rerun st2's build_period_prompt.")
    if args.check:
        return 0

    if args.compare_only:
        events_by_condition, periods_by_condition = load_outputs(output_dir)
        return write_comparison(output_dir, events_by_condition, periods_by_condition)

    client = OpenAI(base_url=LLM_BASE_URL, api_key=load_key(args.key_file), max_retries=0)
    events = baseline_events[:SMOKE_EVENTS] if args.smoke else baseline_events

    events_by_condition  = {}
    periods_by_condition = {}

    # Run each condition, repeat by repeat (FIX 7)
    for repeat, condition in itertools.product(range(1, repeats + 1), CONDITIONS):
        log.info(f"\n{'-'*60}")
        log.info(f"Condition: {condition} | repeat {repeat}")
        log.info(f"{'-'*60}")

        checkpoint_path    = output_dir / f"_checkpoint_{condition}_r{repeat}_{PERIOD_SLUG}.json"
        output_events_path = output_dir / f"event_reports_{condition}_r{repeat}_{PERIOD_SLUG}.json"

        # Skip if final output already exists (FIX 8: only if made with the same settings)
        if output_events_path.exists() and not args.retry_failed:
            log.info("  Output already exists - loading and skipping generation.")
            with open(output_events_path, encoding="utf-8") as f:
                done_events = json.load(f)
            check_settings(done_events, output_events_path)
        else:
            if output_events_path.exists():               # --retry-failed: keep the good ones
                with open(output_events_path, encoding="utf-8") as f:
                    done_events = json.load(f)
                check_settings(done_events, output_events_path)
                done_events = [r for r in done_events if not r["failed"]]
            else:
                done_events = load_checkpoint(checkpoint_path)
            done_idxs = {e["event_idx"] for e in done_events}
            remaining = [e for e in events if int(e["event_idx"]) not in done_idxs]
            log.info(f"  {len(done_events)} already done, {len(remaining)} remaining.")

            # FIX 8: parallel calls; results are collected and checkpointed here
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(generate_event, client, base_er, condition, repeat, evidence)
                           for base_er in remaining]
                for i, future in enumerate(as_completed(futures), 1):
                    er = future.result()
                    done_events.append(er)
                    log.info(f"  [{condition} r{repeat}] event {er['event_idx']}: "
                             f"finish={er['finish_reason']} chars={len(er['llm_report'])} "
                             f"tokens={er['completion_tokens']} {er['seconds']}s"
                             + (" FAILED" if er["failed"] else "")
                             + (f" error={er['error']}" if er["error"] else ""))
                    if i % CHECKPOINT_EVERY == 0:
                        save_checkpoint(checkpoint_path, done_events)

            order = {int(e["event_idx"]): k for k, e in enumerate(events)}
            done_events.sort(key=lambda e: order[int(e["event_idx"])])
            if any(e["error"] for e in done_events):
                save_checkpoint(checkpoint_path, done_events)
                log.warning(f"  [{condition} r{repeat}] some calls ended in API errors - "
                            f"run the same command again to retry them.")
                return 1
            save_checkpoint(output_events_path, done_events)
            log.info(f"  [{condition} r{repeat}] Event reports saved -> {output_events_path} "
                     f"({sum(e['failed'] for e in done_events)} failed)")
            if checkpoint_path.exists():
                checkpoint_path.unlink()

        events_by_condition[(condition, repeat)] = done_events

        # Generate period report
        if args.smoke or args.no_period:
            continue
        period_out_path  = output_dir / f"period_report_{condition}_r{repeat}_{PERIOD_SLUG}.txt"
        period_meta_path = output_dir / f"period_report_{condition}_r{repeat}_{PERIOD_SLUG}.json"
        if period_out_path.exists():
            meta = json.load(open(period_meta_path, encoding="utf-8"))
            if meta.get("settings") != SETTINGS:
                raise StaleOutput(f"{period_out_path} was made with different settings.")
            log.info(f"  [{condition} r{repeat}] Period report already exists - loading.")
            periods_by_condition[(condition, repeat)] = period_out_path.read_text(encoding="utf-8")
            continue
        period_prompt = build_period_prompt_ablation(done_events, condition, DATE_FROM, DATE_TO, merged)
        if len(period_prompt) / 3.5 + PERIOD_MAX_TOKENS > CONTEXT_LIMIT:              # pre-flight check
            log.error(f"  [{condition} r{repeat}] period prompt too long (~{len(period_prompt) / 3.5:,.0f} tokens); skipped.")
            continue
        log.info(f"  [{condition} r{repeat}] Generating period report "
                 f"(~{len(period_prompt) / 3.5:,.0f} prompt tokens)...")
        result = call_llm(client, period_prompt, PERIOD_MAX_TOKENS)
        if result["error"]:
            log.warning(f"  [{condition} r{repeat}] Period report failed: {result['error']} - run again to retry.")
            continue
        period_out_path.write_text(result["content"], encoding="utf-8")
        save_checkpoint(period_meta_path, {
            "condition": condition, "repeat": repeat, "settings": SETTINGS, "model": LLM_MODEL,
            "failed": result["failed"], "finish_reason": result["finish_reason"],
            "prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
            "served_model": result["served_model"], "seconds": result["seconds"],
            "n_event_reports_used": sum(not e["failed"] for e in done_events),
            "prompt": period_prompt,
        })
        log.info(f"  [{condition} r{repeat}] Period report saved -> {period_out_path}"
                 + (" (FAILED: " + str(result["finish_reason"]) + ")" if result["failed"] else ""))
        periods_by_condition[(condition, repeat)] = result["content"]

    if args.smoke:
        ok = all(not e["failed"] and len(e["llm_report"]) > 200
                 for recs in events_by_condition.values() for e in recs)
        log.info("SMOKE TEST PASSED - read the reports in the smoke folder before the full run."
                 if ok else "SMOKE TEST FAILED - read the log and the reports.")
        return 0 if ok else 1

    return write_comparison(output_dir, events_by_condition, periods_by_condition)


def write_comparison(output_dir: Path, events_by_condition: dict, periods_by_condition: dict) -> int:
    # Build comparison matrix
    log.info("\nBuilding Sub-RQ 3 comparison matrix...")
    comparison = build_comparison_matrix(events_by_condition, periods_by_condition)
    comparison_path = output_dir / f"sub3_comparison_{PERIOD_SLUG}.json"
    save_checkpoint(comparison_path, comparison)
    log.info(f"Comparison matrix saved -> {comparison_path}")

    # Print summary
    log.info("\n" + "=" * 70)
    log.info("SUB-RQ 3 ABLATION - SUMMARY")
    log.info("=" * 70)
    for condition, stats in comparison["aggregate"].items():
        line = (f"  {condition:11s} | reports={stats['n_reports']} failed={stats['n_failed']} | "
                f"ids_cited={stats['mean_ids_cited']} | wrong_chimney={stats['share_with_wrong_chimney_cite']}")
        if condition != "baseline":
            line += (f" | overlap_diff={stats.get('overlap_difference')} "
                     f"{stats.get('overlap_difference_95ci', '')} | ids_dropped={stats['mean_ids_dropped']}")
        log.info(line)
    log.info("\nPeriod-level recommendations:")
    for condition in CONDITIONS:
        recs = comparison["period_summary"].get(condition, {})
        log.info(f"  {condition:11s}: " + ", ".join(f"{r}={v['recommendation']}" for r, v in recs.items()))
    log.info(f"\nAll outputs in: {output_dir}")
    log.info("Run complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
