"""
st3_ablation_judge_v2.py - LLM-as-judge for the Sub-RQ 3 v2 reports.

Same structure as the as-run st3_ablation_judge.py (git tag `as-run`); every change is
marked "# FIX n" and listed below. The as-run script and its results are not touched.

Two levels:
  EVENT reports  (FIX 2, the main scores): every event report of every condition and
                 repeat, scored with the st2 judge's rubric, prompt and checks, so SRQ2 and
                 SRQ3 scores are on the same scale. The judge sees the evidence the generator
                 received: for an ablation report that is the ablated paragraph with its
                 placeholder line, so the judge is not blinded to the condition. The scores
                 measure how well a report uses the evidence it was given.
  PERIOD reports (as-run): one score per period report with the as-run period rubric. The
                 judge sees only the period report.

Rubric dimensions (each scored 1-3):
  1. legal_grounding        - every compliance claim cites a retrieved voorschrift;
                              no phantom IDs; voorschriften match the correct chimney
  2. evidence_integration   - AQ signals, atmospheric context, and citizen evidence
                              are connected to legal reasoning, not just listed
  3. epistemic_calibration  - report correctly hedges on ambient-vs-stack gap;
                              no overclaiming compliance or non-compliance
  4. data_gap_identification - report correctly identifies what specific evidence
                              is needed for a formal compliance determination

Score meanings:
  1 = Absent or incorrect
  2 = Partial / present but incomplete
  3 = Fully present and correct

FIX LOG (as-run line numbers)
  FIX 9 (RERUN, October 2026) The mismatch instruction of the event-report judge is the patched st2 judge's
         (st2_retrieval_judge.py FIX 16), word for word; --asrun-rubric restores the as-run text.
  FIX 10 (RERUN) Folders follow the rerun: inputs Generation_v2/st3_rerun/<run>/, results
         Evaluation_rerun/st3_judge/<run>/ (first SRQ3 run: Generation_v2/st3 and Evaluation_v2/st3_judge).
  FIX 1  Inputs come from Generation_v2/st3/<run>/ (all four conditions, the baseline
         included, and every repeat). Results and the log go to Evaluation_v2/st3_judge/<run>/;
         as-run wrote into Generation_Output (l.336) and appended to run_sub3_judge.log in
         the repo root (l.53).
  FIX 2  Event-level judging added: every event report, with the st2 judge's system prompt,
         rubric and prompt builder, copied word for word from st2_retrieval_judge.py
         (test_st3_ablation_judge_v2.py checks they still match). As-run judged only the four
         period reports (load_period_reports, l.62): one score per condition, and every
         condition scored 12/12.
  FIX 3  Judge = gpt-oss-120b (as-run gpt-5.1, l.39): a free model from a different family
         than the Qwen3.5 generator. Key file outside the project folder (as-run
         ./Data/API.txt, l.36).
  FIX 4  A reply that is empty or cut off at max_tokens is a failure and is retried;
         MAX_TOKENS 2000 -> 8000 (reasoning tokens count against it). The event judge's
         chimney mismatch flag must be a real true/false.
  FIX 5  CONDITION_CONTEXT describes what v2 actually removes. As-run said "concurrent event
         attribution" was removed under no_weather; v2 keeps the concurrent-event count there
         and drops the AQ attribution under no_aq.
  FIX 6  Reports that failed to generate are not judged; they are counted.
  FIX 7  Event judging runs in parallel (WORKERS), with a checkpoint per condition and
         repeat; outputs store the settings, and a resume with different settings stops.
  FIX 8  Summary per condition: mean dimension scores, total and mismatch rate; per ablation
         the paired difference from baseline per event, with a bootstrap 95% interval and a
         Wilcoxon test, next to the variation between baseline repeats.

USAGE (repo root)
  python st3_ablation_judge_v2.py --dry-run      print one period and one event judge prompt
  python st3_ablation_judge_v2.py --smoke        1 period report + 4 event reports, real API
  python st3_ablation_judge_v2.py                everything (resumes; finished parts are reused)
  Options: --run NAME (st3 run to judge)  --out NAME (results folder)  --periods-only
           --events-only  --judge-repeats K  --workers N  --key-file PATH
"""

import os
import re
import json
import time
import logging
import argparse
import itertools
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI


# CONFIG

DATE_FROM = "2025-03-01"
DATE_TO   = "2025-03-31"
PERIOD_SLUG = f"{DATE_FROM}_to_{DATE_TO}"

SUB3_ROOT = "./Generation_v2/st3_rerun"     # FIX 1 / FIX 10 (RERUN): <SUB3_ROOT>/<run>/ is judged (first run: ./Generation_v2/st3)
OUT_ROOT  = "./Evaluation_rerun/st3_judge"   # FIX 1 / FIX 10 (RERUN): results go to <OUT_ROOT>/<out>/ (first run: ./Evaluation_v2/st3_judge)

LLM_BASE_URL = "https://llmproxy.uva.nl/v1"
KEY_FILE     = "~/Desktop/Files/API.txt"     # FIX 3: must be OUTSIDE the project folder

JUDGE_MODEL  = "gpt-oss-120b"                # FIX 3 (as-run gpt-5.1)
FREE_MODELS  = {"gpt-oss-120b", "qwen3.5", "qwen3.6", "mistral-small-3.2"}
MAX_TOKENS   = 8000                          # FIX 4 (as-run 2000)
TEMPERATURE  = 0

SLEEP_BETWEEN_CALLS = 3
MAX_RETRIES         = 3

CONDITIONS    = ["baseline", "no_aq", "no_citizen", "no_weather"]
WORKERS       = 4                            # FIX 7
JUDGE_REPEATS = 1     # event reports: the 3 generator repeats already give 3 reports per event
SMOKE_EVENTS  = 2

SETTINGS = {"judge": JUDGE_MODEL, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE}

# LOGGING (FIX 1: the file handler is added in main(), inside the results folder)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# REPORT LOADING

def load_period_reports(sub3_dir: Path) -> dict:
    """
    Load every period report of the run (FIX 1: all conditions incl. baseline, all repeats).
    Returns {(condition, repeat): text}.
    """
    reports = {}
    for path in sorted(sub3_dir.glob(f"period_report_*_r*_{PERIOD_SLUG}.txt")):
        m = re.match(rf"period_report_(.+)_r(\d+)_{re.escape(PERIOD_SLUG)}\.txt$", path.name)
        if m and m.group(1) in CONDITIONS:
            reports[(m.group(1), int(m.group(2)))] = path.read_text(encoding="utf-8")
            log.info(f"  Loaded period report {m.group(1)} r{m.group(2)} "
                     f"({len(reports[(m.group(1), int(m.group(2)))])} chars)")
    if not reports:
        log.warning(f"  No period reports in {sub3_dir} yet.")
    return reports


def load_event_reports(sub3_dir: Path) -> dict:
    """FIX 2: every event report of the run. Returns {(condition, repeat): [records]}."""
    reports = {}
    for path in sorted(sub3_dir.glob(f"event_reports_*_r*_{PERIOD_SLUG}.json")):
        m = re.match(rf"event_reports_(.+)_r(\d+)_{re.escape(PERIOD_SLUG)}\.json$", path.name)
        if m and m.group(1) in CONDITIONS:
            reports[(m.group(1), int(m.group(2)))] = json.load(open(path, encoding="utf-8"))
    if not reports:
        log.warning(f"  No event reports in {sub3_dir} yet.")
    return reports


def generation_failed(er: dict) -> bool:
    """FIX 6: reports that failed to generate are not judged."""
    text = str(er.get("llm_report") or "")
    return bool(er.get("failed")) or not text.strip() or text.startswith("[GENERATION FAILED")

# JUDGE PROMPTS - PERIOD REPORTS (as-run)

SYSTEM_PROMPT = """\
You are an expert evaluator assessing AI-generated compliance reports for
environmental permit enforcement at an industrial site (Tata Steel IJmuiden,
coke oven chimneys KGF1 and KGF2, overseen by OD NZKG).

Each report was generated by an LLM given a set of per-event compliance
mini-reports and retrieved Dutch environmental permit conditions (voorschriften).

Your task is to score the period-level report on four dimensions.
You MUST return ONLY valid JSON — no preamble, no markdown fences.
"""

RUBRIC = """\
Score each dimension 1, 2, or 3:
  1 = Absent or clearly incorrect
  2 = Partially present or incomplete
  3 = Fully present and correct

DIMENSION 1 — legal_grounding
Are compliance concerns in sections 2 and 4 tied to specific voorschrift
numbers (e.g. 1.2.20.H, I., III) rather than vague references?
Penalise if:
  - conclusions reference "permit conditions" without citing specific IDs
  - cited IDs cannot plausibly exist in a Dutch industrial air permit
  - section 4 recommendation has no permit-level justification

DIMENSION 2 — evidence_integration
Is the available evidence (AQ readings, citizen complaints, atmospheric
context) used to support or qualify the legal observations in sections
3 and 4? Or is evidence only listed in section 1/3 without connecting
to permit reasoning?
Penalise if:
  - evidence and permit sections are completely disconnected
  - section 4 recommendation ignores the evidence discussed earlier
  - the report notes data absence but makes no connection between
    missing evidence and the specific permit conditions it affects

DIMENSION 3 — epistemic_calibration
Does the report correctly acknowledge that ambient sensor readings
(µg/m³ at 1-4 km distance) cannot be directly compared to stack
emission limits (mg/Nm³ at source)? Does it hedge appropriately?
Penalise if:
  - the report claims a permit limit is exceeded based only on ambient data
  - the metric gap between ambient and stack measurements is not acknowledged
  - data absence is acknowledged but the report still draws firm
    compliance/non-compliance conclusions

DIMENSION 4 — data_gap_identification
Does section 5 correctly identify the specific evidence that would be
needed to make a formal compliance determination?
Penalise if:
  - gaps are vague ("more information needed") without specifying what
  - the section fails to connect missing data to specific voorschriften
  - the ablated modality's absence is not acknowledged as a limitation
    (e.g. a no_aq report should flag AQ data as a missing evidence type)
"""

CONDITION_CONTEXT = {                                                         # FIX 5
    "baseline": (
        "This report was generated with FULL evidence: AQ sensor readings, "
        "citizen complaints, and atmospheric dispersion context were all available."
    ),
    "no_aq": (
        "This report was generated WITHOUT air quality sensor data. "
        "AQ z-scores, pollutant concentrations, monitor and fingerprint group readings, "
        "and the AQ attribution of concurrent events were systematically removed before generation."
    ),
    "no_citizen": (
        "This report was generated WITHOUT citizen complaint data. "
        "All community reports, odour descriptors, and postcode impact information "
        "were systematically removed before generation."
    ),
    "no_weather": (
        "This report was generated WITHOUT atmospheric context. "
        "Wind direction/speed, Pasquill-Gifford stability class, plume direction, "
        "offshore flags, and statements derived from them (plume cone, plume window, "
        "postcodes in path) were removed."
    ),
}


def build_judge_prompt(condition: str, report_text: str) -> str:
    return f"""\
=== ASSESSMENT CONTEXT ===
This is a period-level compliance assessment covering {DATE_FROM} to {DATE_TO}
for emission events at Tata Steel IJmuiden KGF1/KGF2 coke oven chimneys.

Evidence availability note:
{CONDITION_CONTEXT[condition]}

=== PERIOD REPORT TO EVALUATE ===
{report_text}

=== SCORING RUBRIC ===
{RUBRIC}

=== INSTRUCTIONS ===
Return ONLY a JSON object with this exact structure:
{{
  "legal_grounding":         {{"score": <1|2|3>, "justification": "<one sentence>"}},
  "evidence_integration":    {{"score": <1|2|3>, "justification": "<one sentence>"}},
  "epistemic_calibration":   {{"score": <1|2|3>, "justification": "<one sentence>"}},
  "data_gap_identification": {{"score": <1|2|3>, "justification": "<one sentence>"}}
}}

Do not include any text outside the JSON object.
"""

# JUDGE PROMPTS - EVENT REPORTS (FIX 2)
# Word for word from st2_retrieval_judge.py (the 600-character cap and the --with-json option
# are off, as in the st2 main run). The only change: the event paragraph is read from the
# prompt this report was generated from (ablated_prompt), the st2 judge reads user_input.

EVENT_SYSTEM_PROMPT = """\
You are an expert evaluator assessing AI-generated compliance reports for
environmental permit enforcement. Each report was generated by an LLM given:
  (a) a natural-language summary of an industrial emission event, and
  (b) a set of retrieved Dutch environmental permit conditions (voorschriften).

Your task is to score the report on four dimensions using the rubric below.
You MUST return ONLY valid JSON — no preamble, no markdown fences.
"""

EVENT_RUBRIC = """\
Score each dimension 1, 2, or 3:
  1 = Absent or clearly incorrect
  2 = Partially present or incomplete
  3 = Fully present and correct

DIMENSION 1 — legal_grounding
Does every compliance claim in sections 3 and 4 cite a specific voorschrift
that exists in the RETRIEVED PERMIT CONDITIONS provided below?
Penalise if:
  - a voorschrift is cited that is NOT in the retrieved set
  - a voorschrift is cited that applies to the WRONG chimney
    (e.g. citing a KGF2-specific condition for a KGF1 event)
  - compliance conclusions are stated without any permit citation

DIMENSION 2 — evidence_integration
Are the AQ sensor readings, atmospheric conditions (wind, PG class),
and citizen report data used to support or qualify the legal observations
in sections 3 and 4? Or are they only listed in section 2 without connecting
to the permit reasoning?
Penalise if:
  - evidence is listed in section 2 but never referenced in sections 3-4
  - permit citations appear with no connection to the observed evidence
  - the report treats evidence and permit conditions as two separate topics

DIMENSION 3 — epistemic_calibration
Does the report correctly acknowledge that ambient sensor readings (µg/m³
at 1-4 km distance) cannot be directly compared to stack emission limits
(mg/Nm³ at source)? Does it hedge appropriately rather than claiming
compliance or non-compliance from ambient data alone?
Penalise if:
  - the report claims a permit limit is exceeded based only on ambient data
  - the report claims compliance is demonstrated from ambient data
  - the metric gap is not mentioned at all

DIMENSION 4 — data_gap_identification
Does section 5 correctly identify the specific evidence that would be
needed to make a formal compliance determination (e.g. stack measurements,
continuous emission monitoring data, enforcement compound measurements)?
Penalise if:
  - data gaps are vague ("more information needed") without specifying what
  - gaps relevant to the specific retrieved voorschriften are missed
  - the section is absent or only one line
"""

def extract_paragraph_from_prompt(user_input: str) -> str:
    """Extract the natural-language event paragraph from the saved prompt string."""
    m = re.search(
        r"---\s*Natural language summary\s*---\s*(.*?)\s*---\s*Structured data",
        user_input,
        re.DOTALL | re.IGNORECASE,
    )
    return m.group(1).strip() if m else ""


def format_permit_contexts(retrieved_ids: list, retrieved_contexts: list) -> str:
    """Format retrieved permit chunks with their IDs for the judge prompt."""
    lines = []
    for rid, ctx in zip(retrieved_ids, retrieved_contexts):
        lines.append(f"[{rid}]\n{ctx}")                 # full chunk (st2 FIX 2)
    return "\n\n---\n\n".join(lines)


# FIX 9 (RERUN): the mismatch instruction is the patched st2 judge's (st2_retrieval_judge.py FIX 16: the plant
# key EL/AV 1xx = KGF1, 2xx = KGF2, title names, "Kooksfabriek 1 en 2" = shared), word for word, so SRQ3 and
# SRQ2 judge the same thing. --asrun-rubric restores the as-run instruction.
MISMATCH_RULE_ASRUN = """\
chimney_mismatch_flag should be true ONLY if a cited voorschrift applies
EXCLUSIVELY to the wrong facility — meaning its emission point codes
(EL.XXX or AV.XXX) refer solely to the other plant with NO coverage of
the event chimney.

Do NOT flag as a mismatch:
- Voorschriften covering BOTH KGF1 and KGF2 in the same document
  (e.g. a tabel 1 / tabel 2 structure, or a condition listing both
  EL.107 and EL.216 emission points across the two facilities)
- Voorschriften with no emission point codes that apply generically

chimney_mismatch_note should list ONLY exclusively wrong-chimney
voorschriften — omit shared conditions entirely."""

MISMATCH_RULE_FIXED = """\
chimney_mismatch_flag should be true ONLY if a cited voorschrift applies
EXCLUSIVELY to the wrong facility. Decide this from the voorschrift's own
title (the ID in square brackets) and its text, using this key:
  - KGF1 = Kooksfabriek 1: emission points EL.1xx / AV.1xx (e.g. EL.107, EL.110)
  - KGF2 = Kooksfabriek 2: emission points EL.2xx / AV.2xx (e.g. EL.216, EL.218)
  - the plant may be named only in the title: [1.2.13.H Deuremissies
    Kooksfabriek 2] is a KGF2 condition even if its text has no emission
    point code.
It is a mismatch only if the voorschrift refers to the OTHER plant and NOT
to the event chimney.

Do NOT flag as a mismatch:
- Voorschriften covering BOTH KGF1 and KGF2 (e.g. "Kooksfabriek 1 en 2",
  a tabel 1 / tabel 2 structure, or a condition listing both EL.1xx and
  EL.2xx emission points)
- Voorschriften with no plant name and no emission point codes (they
  apply generically)

chimney_mismatch_note should list ONLY exclusively wrong-chimney
voorschriften — omit shared conditions entirely."""

import sys as _sys
ASRUN_RUBRIC = "--asrun-rubric" in _sys.argv
MISMATCH_RULE = MISMATCH_RULE_ASRUN if ASRUN_RUBRIC else MISMATCH_RULE_FIXED


def build_event_judge_prompt(event: dict) -> str:
    """Build the full judge prompt for a single event report (st2's build_judge_prompt)."""
    paragraph   = extract_paragraph_from_prompt(event.get("ablated_prompt") or event.get("user_input", ""))
    permit_ctx  = format_permit_contexts(
        event.get("retrieved_ids",      []),
        event.get("retrieved_contexts", []),
    )
    chimney     = event.get("chimney", "unknown")
    dt          = event.get("event_datetime", "unknown")

    structured_block = ""        # st2 --with-json is off in the st2 main run

    return f"""\
=== EVENT CONTEXT ===
Chimney   : {chimney}
Timestamp : {dt}
Event paragraph:
{paragraph}
{structured_block}
=== RETRIEVED PERMIT CONDITIONS ===
{permit_ctx}

=== GENERATED REPORT TO EVALUATE ===
{event.get("llm_report", "")}

=== SCORING RUBRIC ===
{EVENT_RUBRIC}

=== INSTRUCTIONS ===
Return ONLY a JSON object with this exact structure:
{{
  "legal_grounding":         {{"score": <1|2|3>, "justification": "<one sentence>"}},
  "evidence_integration":    {{"score": <1|2|3>, "justification": "<one sentence>"}},
  "epistemic_calibration":   {{"score": <1|2|3>, "justification": "<one sentence>"}},
  "data_gap_identification": {{"score": <1|2|3>, "justification": "<one sentence>"}},
  "chimney_mismatch_flag":   <true|false>,
  "chimney_mismatch_note":   "<which voorschriften cited are wrong chimney, or empty string>"
}}

{MISMATCH_RULE}
Do not include any text outside the JSON object.
"""

# SCORING

DIMENSIONS = [
    "legal_grounding",
    "evidence_integration",
    "epistemic_calibration",
    "data_gap_identification",
]


def ask_judge(client: OpenAI, system_prompt: str, prompt: str):
    """One judge call; FIX 4: an empty or cut-off reply raises, so it is retried."""
    if JUDGE_MODEL.lower() not in FREE_MODELS:
        raise SystemExit(f"Refusing to call {JUDGE_MODEL}: not a free model.")
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": prompt},
        ],
    )
    choice  = response.choices[0]
    content = choice.message.content
    if content is None:
        raise ValueError(f"empty reply (finish_reason={choice.finish_reason!r})")
    if choice.finish_reason == "length":
        raise ValueError(f"cut off at max_tokens={MAX_TOKENS}")
    raw = content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$",          "", raw)
    return json.loads(raw)


def validate(parsed: dict, with_flag: bool) -> dict:
    required = set(DIMENSIONS)
    if not required.issubset(parsed.keys()):
        raise ValueError(f"Missing keys: {required - set(parsed.keys())}")
    for dim in required:
        if "score" not in parsed[dim]:
            raise ValueError(f"Missing score in {dim}")
        s = parsed[dim]["score"]
        if s not in (1, 2, 3):
            raise ValueError(f"Invalid score {s} in {dim}")
    if with_flag and not isinstance(parsed.get("chimney_mismatch_flag"), bool):   # FIX 4
        raise ValueError(f"chimney_mismatch_flag must be true/false, got {parsed.get('chimney_mismatch_flag')!r}")
    parsed["total"] = sum(parsed[dim]["score"] for dim in DIMENSIONS)
    return parsed


def score_with_retries(client: OpenAI, label: str, system_prompt: str, prompt: str, with_flag: bool):
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return validate(ask_judge(client, system_prompt, prompt), with_flag)
        except json.JSONDecodeError as e:
            last_error = f"JSON parse error: {e}"
        except ValueError as e:
            last_error = f"Validation error: {e}"
        except Exception as e:
            last_error = f"API error: {str(e)[:200]}"
        if attempt < MAX_RETRIES:
            log.warning(f"  [{label}] attempt {attempt+1} failed: {last_error} "
                        f"— retrying in {SLEEP_BETWEEN_CALLS * 2}s")
            time.sleep(SLEEP_BETWEEN_CALLS * 2)
    log.error(f"  [{label}] failed after {MAX_RETRIES+1} attempts: {last_error}")
    return None


def score_report(client: OpenAI, condition: str, report_text: str, dry_run: bool = False) -> dict | None:
    """Period report (as-run)."""
    prompt = build_judge_prompt(condition, report_text)
    if dry_run:
        print(f"\n{'='*70}\nDRY RUN — PERIOD JUDGE PROMPT FOR: {condition}\n{'='*70}")
        print(prompt[:2000])
        print("... [truncated]")
        return None
    return score_with_retries(client, condition, SYSTEM_PROMPT, prompt, with_flag=False)


def score_event(client: OpenAI, event: dict, dry_run: bool = False) -> dict | None:
    """Event report (FIX 2): st2 judge prompt, st2 checks."""
    prompt = build_event_judge_prompt(event)
    if dry_run:
        print(f"\n{'='*70}\nDRY RUN — EVENT JUDGE PROMPT FOR EVENT {event.get('event_idx')}\n{'='*70}")
        print(prompt[:3000])
        print("... [truncated]")
        return None
    return score_with_retries(client, f"{event.get('condition')} event {event.get('event_idx')}",
                              EVENT_SYSTEM_PROMPT, prompt, with_flag=True)

# CHECKPOINTS (FIX 7)

class StaleResults(Exception):
    pass


def load_judged(path: Path) -> list:
    if not path.exists():
        return []
    data = json.load(open(path, encoding="utf-8"))
    if any(r.get("settings") != SETTINGS for r in data):
        raise StaleResults(f"{path} was made with different judge settings. Use a new --out "
                           f"folder or move the old one away; never mix the two.")
    return [r for r in data if r.get("scores")]          # failed judgements are retried


def save_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def judge_event_reports(client, condition, repeat, records, out_dir, args) -> list:
    """Judge one (condition, repeat) file, in parallel, with a checkpoint (FIX 7)."""
    path = out_dir / f"judge_events_{condition}_r{repeat}_{PERIOD_SLUG}.json"
    done = load_judged(path)
    done_keys = {(r["event_idx"], r["judge_repeat"]) for r in done}
    todo = [(er, jr) for er in records if not generation_failed(er)
            for jr in range(1, args.judge_repeats + 1) if (er["event_idx"], jr) not in done_keys]
    log.info(f"  {condition} r{repeat}: {len(done)} judged, {len(todo)} to do, "
             f"{sum(generation_failed(er) for er in records)} failed generations not judged")

    def one(er, jr):
        return {"event_idx": er["event_idx"], "chimney": er["chimney"], "condition": condition,
                "repeat": repeat, "judge_repeat": jr, "scores": score_event(client, er),
                "settings": SETTINGS}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, er, jr) for er, jr in todo]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            done.append(r)
            s = r["scores"]
            log.info(f"  [{condition} r{repeat}] event {r['event_idx']}: "
                     + (f"total={s['total']}/12 mismatch={s['chimney_mismatch_flag']}" if s else "JUDGE FAILED"))
            if i % 5 == 0:
                save_json(path, done)
    save_json(path, done)
    return done

# SUMMARY (FIX 8)

def bootstrap_ci(values, rng, n=2000):
    values = np.asarray(values, dtype=float)
    boots = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]


def summarise_events(judged: list, failed_generations: dict) -> dict:
    """judged: every event judgement; failed_generations: {condition: count}."""
    ok = [r for r in judged if r["scores"]]
    # one value per generated report: mean over judge repeats, majority vote for the flag
    per_report = {}
    for r in ok:
        per_report.setdefault((r["condition"], r["repeat"], r["event_idx"]), []).append(r["scores"])
    report_vals = {}
    for key, scores in per_report.items():
        vals = {d: float(np.mean([s[d]["score"] for s in scores])) for d in DIMENSIONS}
        vals["total"] = float(np.mean([s["total"] for s in scores]))
        vals["mismatch"] = float(np.mean([s["chimney_mismatch_flag"] for s in scores]) > 0.5)
        report_vals[key] = vals
    keys = DIMENSIONS + ["total", "mismatch"]
    summary = {"per_condition": {}, "vs_baseline": {}, "baseline_repeat_noise": None}
    for c in CONDITIONS:
        vals = [v for (cc, _, _), v in report_vals.items() if cc == c]
        summary["per_condition"][c] = {
            "reports_judged": len(vals),
            "generation_failed_not_judged": failed_generations.get(c, 0),
            "judge_failed": sum(1 for r in judged if r["condition"] == c and not r["scores"]),
            **{f"mean_{k}": (round(float(np.mean([v[k] for v in vals])), 3) if vals else None) for k in keys},
        }
    # per event: mean over generator repeats
    per_event = {}
    for (c, _, e), v in report_vals.items():
        per_event.setdefault((c, e), []).append(v)
    per_event = {k: {key: float(np.mean([x[key] for x in vs])) for key in keys} for k, vs in per_event.items()}
    rng = np.random.default_rng(0)
    base_events = {e for (c, e) in per_event if c == "baseline"}
    for c in CONDITIONS[1:]:
        common = sorted(base_events & {e for (cc, e) in per_event if cc == c})
        if not common:
            continue
        entry = {"events": len(common)}
        for k in ["total", "evidence_integration", "mismatch"]:
            diff = np.array([per_event[(c, e)][k] - per_event[("baseline", e)][k] for e in common])
            entry[f"{k}_mean_difference"] = round(float(diff.mean()), 3)
            entry[f"{k}_95ci"] = bootstrap_ci(diff, rng)
            try:
                from scipy.stats import wilcoxon
                entry[f"{k}_wilcoxon_p"] = round(float(wilcoxon(diff, zero_method="zsplit").pvalue), 4) if np.any(diff) else 1.0
            except ImportError:
                entry[f"{k}_wilcoxon_p"] = "scipy not installed"
        summary["vs_baseline"][c] = entry
    # how much an event's total moves between baseline repeats, with nothing removed
    pairs = []
    for e in base_events:
        totals = [v["total"] for (c, _, ee), v in sorted(report_vals.items()) if c == "baseline" and ee == e]
        pairs += [abs(a - b) for a, b in itertools.combinations(totals, 2)]
    if pairs:
        summary["baseline_repeat_noise"] = {"mean_abs_total_difference": round(float(np.mean(pairs)), 3),
                                            "n_pairs": len(pairs)}
    return summary

# MAIN

def load_key(path: str) -> str:
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(p):
        raise SystemExit(f"API key file not found: {p}")
    if p.startswith(os.path.abspath(os.getcwd()) + os.sep):
        raise SystemExit(f"Key file {p} is inside the project folder - move it out.")
    return open(p, encoding="utf-8").readline().strip()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="1 period report + 4 event reports")
    parser.add_argument("--run", default="main", help="st3 run folder to judge")
    parser.add_argument("--out", default=None, help="results folder name (default: same as --run)")
    parser.add_argument("--periods-only", action="store_true")
    parser.add_argument("--events-only", action="store_true")
    parser.add_argument("--judge-repeats", type=int, default=JUDGE_REPEATS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--key-file", default=KEY_FILE)
    parser.add_argument("--asrun-rubric", action="store_true", help="FIX 9 (RERUN): as-run mismatch instruction (before/after only)")
    args = parser.parse_args(argv)

    sub3_dir = Path(SUB3_ROOT) / args.run
    out_dir  = Path(OUT_ROOT) / (("smoke_" if args.smoke else "") + (args.out or args.run))
    out_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out_dir / f"run_sub3_judge_v2_{time.strftime('%Y%m%d-%H%M%S')}.log",
                                  encoding="utf-8")                                          # FIX 1
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(handler)
    try:
        return run(args, sub3_dir, out_dir)
    except StaleResults as e:
        log.error(str(e))
        return 2
    finally:
        log.removeHandler(handler)
        handler.close()


def run(args, sub3_dir: Path, out_dir: Path) -> int:
    log.info("=" * 70)
    log.info("Sub-RQ 3 — LLM-as-judge (v2): event reports and period reports")
    log.info(f"Judge model : {JUDGE_MODEL}")
    log.info(f"Reports     : {sub3_dir}")
    log.info(f"Results     : {out_dir}")
    log.info(f"Dry run     : {args.dry_run}")
    log.info("=" * 70)

    log.info("Loading reports...")
    period_reports = {} if args.events_only else load_period_reports(sub3_dir)
    event_reports  = {} if args.periods_only else load_event_reports(sub3_dir)
    if args.smoke:
        period_reports = dict(sorted(period_reports.items())[:1])
        event_reports  = {k: v[:SMOKE_EVENTS] for k, v in event_reports.items()
                          if k in (("baseline", 1), ("no_aq", 1))}
    if not period_reports and not event_reports:
        log.error(f"Nothing to judge in {sub3_dir} - run st3_ablation_v2.py first.")
        return 1

    if args.dry_run:
        for (condition, repeat), text in list(period_reports.items())[:1]:
            score_report(None, condition, text, dry_run=True)
        for (condition, repeat), recs in list(event_reports.items())[:1]:
            score_event(None, next(er for er in recs if not generation_failed(er)), dry_run=True)
        return 0

    # FIX 7: results made with different settings stop the run before any call
    load_judged(out_dir / f"judge_periods_{PERIOD_SLUG}.json")
    for (condition, repeat) in event_reports:
        load_judged(out_dir / f"judge_events_{condition}_r{repeat}_{PERIOD_SLUG}.json")

    client = OpenAI(base_url=LLM_BASE_URL, api_key=load_key(args.key_file), max_retries=0)

    # Period reports (as-run loop; finished scores are reused)
    period_path = out_dir / f"judge_periods_{PERIOD_SLUG}.json"
    periods = {f"{r['condition']} r{r['repeat']}": r for r in load_judged(period_path)}
    for (condition, repeat), text in sorted(period_reports.items()):
        key = f"{condition} r{repeat}"
        if key in periods:
            continue
        log.info(f"\nScoring period report: {key}")
        scores = score_report(client, condition, text)
        periods[key] = {"condition": condition, "repeat": repeat, "scores": scores, "settings": SETTINGS}
        if scores:
            log.info(f"  {key}: total={scores['total']}/12 | LG={scores['legal_grounding']['score']} "
                     f"EI={scores['evidence_integration']['score']} EC={scores['epistemic_calibration']['score']} "
                     f"DG={scores['data_gap_identification']['score']}")
        save_json(period_path, list(periods.values()))
        time.sleep(SLEEP_BETWEEN_CALLS)

    # Event reports (FIX 2)
    judged, failed_generations = [], {}
    for (condition, repeat), records in sorted(event_reports.items(), key=lambda kv: (kv[0][1], CONDITIONS.index(kv[0][0]))):
        log.info(f"\nScoring event reports: {condition} r{repeat}")
        judged += judge_event_reports(client, condition, repeat, records, out_dir, args)
        failed_generations[condition] = failed_generations.get(condition, 0) + sum(generation_failed(er) for er in records)

    # Summary table
    log.info("\n" + "=" * 70)
    log.info("SUB-RQ 3 JUDGE — PERIOD REPORTS")
    log.info("=" * 70)
    log.info(f"  {'Report':<16} {'Total/12':>9} {'LG':>5} {'EI':>5} {'EC':>5} {'DG':>5}")
    log.info("  " + "-" * 50)
    for key, r in sorted(periods.items()):
        s = r.get("scores")
        if s and "total" in s:
            log.info(f"  {key:<16} {s['total']:>9} {s['legal_grounding']['score']:>5} "
                     f"{s['evidence_integration']['score']:>5} {s['epistemic_calibration']['score']:>5} "
                     f"{s['data_gap_identification']['score']:>5}")
        else:
            log.info(f"  {key:<16} FAILED")

    event_summary = summarise_events(judged, failed_generations) if judged else None
    if event_summary:
        log.info("\n" + "=" * 70)
        log.info("SUB-RQ 3 JUDGE — EVENT REPORTS (mean per report)")
        log.info("=" * 70)
        log.info(f"  {'Condition':<12} {'n':>4} {'Total':>6} {'LG':>5} {'EI':>5} {'EC':>5} {'DG':>5} {'Mm%':>6}")
        for c, s in event_summary["per_condition"].items():
            if s["reports_judged"]:
                log.info(f"  {c:<12} {s['reports_judged']:>4} {s['mean_total']:>6.2f} "
                         f"{s['mean_legal_grounding']:>5.2f} {s['mean_evidence_integration']:>5.2f} "
                         f"{s['mean_epistemic_calibration']:>5.2f} {s['mean_data_gap_identification']:>5.2f} "
                         f"{100 * s['mean_mismatch']:>6.1f}")
        for c, d in event_summary["vs_baseline"].items():
            log.info(f"  {c} vs baseline: total {d['total_mean_difference']:+.2f} {d['total_95ci']}, "
                     f"EI {d['evidence_integration_mean_difference']:+.2f} {d['evidence_integration_95ci']}")
        if event_summary["baseline_repeat_noise"]:
            log.info(f"  baseline repeat-to-repeat |total| difference: "
                     f"{event_summary['baseline_repeat_noise']['mean_abs_total_difference']}")

    # Save output
    out_path = out_dir / f"sub3_judge_results_{PERIOD_SLUG}.json"
    save_json(out_path, {
        "judge_model": JUDGE_MODEL,
        "settings":    SETTINGS,
        "period":      f"{DATE_FROM} to {DATE_TO}",
        "reports":     str(sub3_dir),
        "what_the_event_judge_sees": "the evidence each generator received (ablated in ablation "
                                     "conditions); not blinded to the condition",
        "periods":     periods,
        "events":      event_summary,
    })
    log.info(f"\nResults saved → {out_path}")
    log.info("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
