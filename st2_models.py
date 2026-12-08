"""
st2_models.py - Model comparison: GPT-5-mini and GPT-5-nano on the Variant D inputs.

FIX LOG (rerun, October 2026). Every change is marked "# FIX Mn" at the line. The as-run file is
git tag `as-run` (the as-run version re-ran the retrieval and wrote into Generation_Output).
  FIX M1  API key read from ~/Desktop/Files/API.txt (or --key-file), in main() only; importing this
          module needs no key (as-run l.63 opened ./Data/API.txt at import).
  FIX M2  Outputs go to Generation_v2/st2_rerun/ModelComparison (or --output-dir), never into
          Generation_Output, which holds the as-run results (as-run l.57).
  FIX M3  Inputs come from the NEW Variant D run (Generation_v2/st2_rerun/VariantD): the prompt of
          every event is that run's stored user_input, byte for byte, so mini and nano see exactly
          what GPT-5.1 saw. Nothing is retrieved again (as run, retrieval was repeated here and the
          GPT-5.1 files were copied from the OLD Variant D, l.372-373). The Variant D run must be
          finished, with the fixed labeller; otherwise this script stops before any API call.
  FIX M4  Calls go through st2_retrieval_generation.call_llm (3 attempts on API errors, served
          model, finish reason, token use). An API error, an empty reply or a reply cut off at
          max_tokens is a failure: failed=True, empty llm_report, left out of the period prompt
          (as run, the error text or an empty string was stored as the report).
  FIX M5  Checkpoint after every event and resume on restart; a finished model with the same
          settings is skipped (--fresh redoes it). To redo only the failed events and the period
          report, delete that model's run_meta_*.json and start the script again.
  FIX M6  run_meta_<period>.json per model: settings, served models, token totals, failures, hashes
          of the inputs (the Variant D reports it was built from).
  FIX M7  Rule-based citation check as in st2 (FIX R6). The summary table lists cited and other-plant
          IDs.
  FIX M8  --no-calls: validate everything (Variant D source, events, prompts) and stop before any API
          call. Per-model output-token limit in MAX_TOKENS: 25,000 for mini and nano (as run: 7,000);
          --max-tokens overrides it for the models selected (--max-tokens 7000 reproduces the as-run
          limit) and is recorded in run_meta. WHY 25,000: reasoning tokens count against the limit, and
          at the default reasoning effort nano used all 7,000 on reasoning for some prompts (empty
          report). OpenAI recommends reserving at least 25,000 tokens for reasoning and output. What
          7,000 would have done is still readable from the data: an event whose completion tokens reach
          7,000 would have been cut there (cost_report.py prints that share).
  FIX M9  Token and cost log, as FIX R12 in st2_retrieval_generation.py: <output dir>/cost_log.csv,
          running total every 10 events, "cost" in run_meta (needs cost_tracker.py).
Unchanged on purpose: the models, the system prompt, the event prompt, no temperature for mini and
nano (as run; GPT-5.1 ran at temperature 0).
"""
import os
import re
import sys
import json
import time
import shutil
import hashlib
import logging
import argparse
import traceback
import pandas as pd
from collections import Counter
from pathlib import Path
from openai import OpenAI

try:                                     # FIX M9: token and cost ledger (optional)
    from cost_tracker import CostLedger
except ImportError:
    CostLedger = None

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

#  Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("run_models.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# IMPORTS FROM st2_retrieval_generation
try:
    import st2_retrieval_generation as st2
    from st2_retrieval_generation import (
        parse_permit_chunks,
        build_period_prompt,
        check_citations,
        citation_diversity_summary,
        call_llm,
        failure_reason,
        SYSTEM_ROLE,
        LLM_BASE_URL,
        LLM_MAX_TOKENS,
        LLM_KEY_FILE,
        ASRUN_OUTPUT_DIR,
        EMBED_MODEL_LARGE,
        _sha,
    )
    log.info("Imports from st2_retrieval_generation.py: OK")
except ImportError as e:
    log.error(f"Could not import from st2_retrieval_generation.py: {e}")
    log.error("Ensure the FIXED st2_retrieval_generation.py (FIX R1-R10) is in the same directory.")
    sys.exit(1)

# CONFIG

PERMITS_PATH       = "./Data/env_permits.txt"
EVENTS_PARQUET     = "./Processed/aggregated_events.parquet"
PARAGRAPHS_PARQUET = "./Processed/event_paragraphs.parquet"
RESULTS_ROOT       = "./Generation_v2/st2_rerun"                      # FIX M2/M3
D_SOURCE_DIR       = f"{RESULTS_ROOT}/VariantD"                       # FIX M3: the new Variant D run
BASE_OUTPUT_DIR    = f"{RESULTS_ROOT}/ModelComparison"                # FIX M2 (as run: ./Generation_Output/ModelComparison)

DATE_FROM = "2025-03-01"
DATE_TO   = "2025-03-31"
CHIMNEY   = None   # None = both KGF1 and KGF2

# VariantD fixed configuration (recorded; the contexts themselves come from the Variant D run, FIX M3)
VARIANT_NAME      = "VariantD"
TOP_K             = 8
RETRIEVAL_MODE    = "hybrid_rerank_chimney"
EMBED_MODEL       = EMBED_MODEL_LARGE

# gpt-5.1 is excluded: its results are taken from the new Variant D run (temperature=0, identical
# configuration). Re-running it here would produce stochastic duplicates that cannot be compared cleanly.
MODELS = [
    "gpt-5-mini",
    "gpt-5-nano",
]

# FIX M8: output-token limit per model (reasoning + visible text). 25,000 for both (as run: 7,000), so the
# limit does not decide whether a report exists; the token demand is measured instead (cost_report.py).
# --max-tokens 7000 reproduces the as-run limit. Disclose the value in the paper.
MODEL_MAX_TOKENS_DEFAULT = 25000
MAX_TOKENS = {m: MODEL_MAX_TOKENS_DEFAULT for m in MODELS}
MODEL_TEMPERATURE = None   # as run: no temperature is sent to mini / nano


def model_slug_of(model: str) -> str:
    return re.sub(r"[^\w\-]", "-", model)   # gpt-5.1 -> gpt-5-1


def settings_fingerprint(model: str, d_sha: str, d_labeller: str) -> dict:
    """FIX M5/M6: everything that must match for a checkpoint or a finished run to be reused."""
    return {"model": model, "max_tokens": MAX_TOKENS[model], "temperature": MODEL_TEMPERATURE,
            "variant": VARIANT_NAME, "top_k": TOP_K, "retrieval_mode": RETRIEVAL_MODE,
            "embed_model": EMBED_MODEL, "labeller": d_labeller, "system_role": _sha(SYSTEM_ROLE),
            "period": f"{DATE_FROM}_to_{DATE_TO}", "chimney": CHIMNEY, "variant_d_reports_sha": d_sha}


# FIX M3: the Variant D inputs
def load_variant_d(d_dir: Path, period_slug: str):
    """The finished Variant D run: its event records (with the exact prompts), run_meta and a hash of the reports."""
    events_path = d_dir / f"event_reports_{period_slug}.json"
    meta_path   = d_dir / f"run_meta_{period_slug}.json"
    for p in (events_path, meta_path):
        if not p.is_file():
            sys.exit(f"FIX M3: {p} not found. Run st2_retrieval_generation.py --variant VariantD first "
                     f"(this script reuses its prompts and contexts).")
    meta = json.load(open(meta_path, encoding="utf-8"))
    if not meta.get("complete"):
        sys.exit(f"FIX M3: the Variant D run in {d_dir} is not complete.")
    labeller = meta.get("settings", {}).get("labeller")
    if labeller != "fixed (R1)":
        sys.exit(f"FIX M3: the Variant D run used labeller {labeller!r}, not the fixed one (R1). "
                 f"The model comparison must use the fixed Variant D.")
    records = {int(r["event_idx"]): r for r in json.load(open(events_path, encoding="utf-8"))}
    sha = hashlib.sha256(events_path.read_bytes()).hexdigest()[:16]
    return records, meta, labeller, sha


# MODEL RUNNER

def run_model(
    model: str,
    merged: pd.DataFrame,
    d_records: dict,
    d_sha: str,
    d_labeller: str,
    permit_chunks: list,
    corpus_ids: list,
    llm_client: OpenAI,
    period_slug: str,
    output_root: Path,
    fresh: bool = False,
) -> dict:
    """Generate reports for one model on the Variant D prompts. Returns a summary dict."""
    model_slug = model_slug_of(model)
    output_dir = output_root / model_slug
    output_dir.mkdir(parents=True, exist_ok=True)

    settings    = settings_fingerprint(model, d_sha, d_labeller)
    events_path = output_dir / f"event_reports_{period_slug}.json"
    period_path = output_dir / f"period_report_{period_slug}.txt"
    meta_path   = output_dir / f"run_meta_{period_slug}.json"
    ckpt_path   = output_dir / f"checkpoint_{period_slug}.json"
    ledger = CostLedger(output_root / "cost_log.csv") if CostLedger else None          # FIX M9

    log.info(f"\n{'='*70}")
    log.info(f"MODEL: {model} | max_tokens={MAX_TOKENS[model]} | temperature={MODEL_TEMPERATURE}")
    log.info(f"Variant: {VARIANT_NAME} | k={TOP_K} | inputs: {D_SOURCE_DIR}")
    log.info(f"Output → {output_dir}")
    log.info(f"{'='*70}")

    # FIX M5: a finished run with the same settings is not repeated
    if not fresh and meta_path.exists() and events_path.exists() and period_path.exists():
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta.get("settings") == settings and meta.get("complete"):
            log.info(f"[{model}] Already finished with these settings - skipped (use --fresh to redo).")
            return {**meta.get("summary", {}), "model": model, "model_slug": model_slug, "status": "skipped"}

    # FIX M5: resume - reuse events from a checkpoint with the same settings and prompt
    done = {}
    if not fresh and ckpt_path.exists():
        ck = json.load(open(ckpt_path, encoding="utf-8"))
        if ck.get("settings") == settings:
            done = {(int(r["event_idx"]), r["prompt_sha"]): r for r in ck["events"] if not r.get("failed")}
            log.info(f"[{model}] Resuming: {len(done)} finished events found in the checkpoint.")
        else:
            log.info(f"[{model}] Checkpoint has other settings - not used.")

    st2.LLM_MAX_TOKENS = MAX_TOKENS[model]       # call_llm reads this; restored below
    try:
        log.info(f"[{model}] Generating {len(merged)} event reports...")
        event_reports = []
        for i, (_, row) in enumerate(merged.iterrows()):
            d = d_records[int(row["event_idx"])]
            user_prompt = d["user_input"]                                  # FIX M3: exactly what GPT-5.1 saw
            key = (int(row["event_idx"]), _sha(user_prompt))
            if key in done:
                event_reports.append(done[key])
                continue
            res = call_llm(llm_client, SYSTEM_ROLE, user_prompt, model=model, temperature=MODEL_TEMPERATURE)   # FIX M4
            reason = failure_reason(res)                                   # FIX M4
            if ledger:                                                     # FIX M9
                ledger.log(model_slug, "event", int(row["event_idx"]), model, res, reason)
            if reason:
                log.warning(f"[{model}] Event {i+1} failed: {reason}")
            event_reports.append({
                "event_idx":          int(row["event_idx"]),
                "chimney":            str(row["chimney"]),
                "event_datetime":     str(row["event_datetime"]),
                "user_input":         user_prompt,
                "retrieved_contexts": d["retrieved_contexts"],
                "llm_report":         "" if reason else res["text"],
                "retrieved_ids":      d["retrieved_ids"],
                "retrieval_scores":   d.get("retrieval_scores", []),
                # FIX M4: what happened in the call
                "failed": bool(reason), "failure": reason, "raw_reply_chars": len(res["text"]),
                "served_model": res["served_model"], "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"], "seconds": res["seconds"],
                "attempts": res["attempts"], "prompt_sha": key[1],
            })
            # FIX M5: checkpoint after every event (temp file, then swapped in)
            tmp = ckpt_path.with_suffix(".tmp")
            json.dump({"settings": settings, "events": event_reports}, open(tmp, "w", encoding="utf-8"),
                      ensure_ascii=False, default=str)
            os.replace(tmp, ckpt_path)
            if (i + 1) % 10 == 0:
                log.info(f"[{model}] Event reports: {i+1}/{len(merged)}"
                         + (f" | {ledger.line(model_slug)}" if ledger else ""))      # FIX M9

        n_failed = sum(er["failed"] for er in event_reports)
        log.info(f"[{model}] All {len(event_reports)} event reports generated ({n_failed} failed).")

        #  Period report (failed events are left out inside build_period_prompt)
        log.info(f"[{model}] Generating period report...")
        period_prompt  = build_period_prompt(event_reports, merged, DATE_FROM, DATE_TO)
        pres           = call_llm(llm_client, SYSTEM_ROLE, period_prompt, model=model, temperature=MODEL_TEMPERATURE)
        period_failure = failure_reason(pres)
        if ledger:                                                         # FIX M9
            ledger.log(model_slug, "period", None, model, pres, period_failure)
            log.info(f"[{model}] Cost so far (list price): {ledger.line(model_slug)}")
        period_report  = "" if period_failure else pres["text"]
        if period_failure:
            log.warning(f"[{model}] Period report failed: {period_failure}")
        log.info(f"[{model}] Period report done.")
    finally:
        st2.LLM_MAX_TOKENS = LLM_MAX_TOKENS

    #  Citation check (FIX M7)
    log.info(f"[{model}] Running citation check (rule-based)...")
    citation_check = check_citations(event_reports, period_report, permit_chunks, corpus_ids)
    diversity      = citation_diversity_summary(citation_check, max(citation_check["events_checked"], 1))
    log.info(
        f"[{model}] Invented IDs: {citation_check['hallucination_rate']:.1%} of events | "
        f"other plant cited: {citation_check['wrong_plant_rate']:.1%} | "
        f"not retrieved: {citation_check['not_retrieved_rate']:.1%}"
    )

    #  Save outputs
    log.info(f"[{model}] Saving outputs...")
    with open(events_path, "w", encoding="utf-8") as f:
        json.dump(event_reports, f, ensure_ascii=False, indent=2, default=str)

    with open(period_path, "w", encoding="utf-8") as f:
        f.write(f"Period  : {DATE_FROM} → {DATE_TO}\n")
        f.write(f"Variant : {VARIANT_NAME}\n")
        f.write(f"Model   : {model}\n")
        f.write(f"Embedder: {EMBED_MODEL}\n")
        f.write(f"Top-k   : {TOP_K}\n\n")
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
            "failed":           er["failed"],
            "retrieved_ids":    " | ".join(er["retrieved_ids"]),
            "retrieval_scores": " | ".join(str(s) for s in er["retrieval_scores"]),
            "cited_ids":        " | ".join(cc.get("cited_ids", [])),
            "wrong_plant_ids":  " | ".join(cc.get("wrong_plant_ids", [])),
            "hallucination":    cc.get("hallucination"),
            "fabricated_ids":   " | ".join(cc.get("fabricated_ids", [])),
            "not_retrieved":    " | ".join(cc.get("not_retrieved", [])),
        })
    pd.DataFrame(summary_rows).to_csv(output_dir / f"summary_table_{period_slug}.csv", index=False, encoding="utf-8")

    #  FIX M6: run metadata
    summary = {
        "model": model, "model_slug": model_slug, "n_events": len(event_reports),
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
            "cost": ({"usd_list_price_all_calls": round(ledger.totals_for(model_slug)["usd"], 4), "prices_usd_per_million": ledger.prices,
                      "price_source": ledger.price_source} if ledger else None),   # FIX M9
            "failures": [{"event_idx": er["event_idx"], "failure": er["failure"]} for er in event_reports if er["failed"]],
            "inputs": {"variant_d_reports_sha": d_sha, "this_script_sha": _sha(Path(__file__).read_text(encoding="utf-8", errors="replace"))},
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    log.info(f"[{model}] Outputs saved → {output_dir}")
    return {**summary, "status": "done"}


# MAIN

def main(argv=None, llm_client=None):
    global BASE_OUTPUT_DIR, D_SOURCE_DIR
    parser = argparse.ArgumentParser(description="Model comparison generation - VariantD inputs")
    parser.add_argument("--model", type=str, default=None, help=f"Run one model only. Options: {MODELS}")
    parser.add_argument("--skip-done", action="store_true",
                        help="Kept for compatibility: a finished model with the same settings is always skipped (FIX M5).")
    parser.add_argument("--fresh", action="store_true", help="FIX M5: ignore checkpoints and finished runs")
    parser.add_argument("--output-dir", default=BASE_OUTPUT_DIR, help="FIX M2: where outputs go")
    parser.add_argument("--d-source", default=D_SOURCE_DIR, help="FIX M3: the finished Variant D run")
    parser.add_argument("--key-file", default=LLM_KEY_FILE, help="FIX M1: API key file")
    parser.add_argument("--max-tokens", type=int, default=None, help="FIX M8: output-token limit for the selected models")
    parser.add_argument("--no-calls", action="store_true", help="FIX M8: validate the inputs, make no API call")
    args = parser.parse_args(argv)

    BASE_OUTPUT_DIR, D_SOURCE_DIR = args.output_dir, args.d_source
    if Path(BASE_OUTPUT_DIR).resolve() == Path(ASRUN_OUTPUT_DIR).resolve() or \
       Path(ASRUN_OUTPUT_DIR).resolve() in Path(BASE_OUTPUT_DIR).resolve().parents:
        sys.exit(f"FIX M2: refusing to write into {ASRUN_OUTPUT_DIR} (the as-run results).")

    models_to_run = MODELS
    if args.model:
        if args.model not in MODELS:
            log.error(f"Unknown model '{args.model}'. Valid: {MODELS}")
            sys.exit(1)
        models_to_run = [args.model]
        log.info(f"--model flag set: running {args.model} only.")
    if args.max_tokens:
        for m in models_to_run:
            MAX_TOKENS[m] = args.max_tokens

    period_slug = f"{DATE_FROM}_to_{DATE_TO}" + (f"_{CHIMNEY}" if CHIMNEY else "")

    log.info("=" * 70)
    log.info("Model Comparison — VariantD inputs")
    log.info(f"Period  : {DATE_FROM} → {DATE_TO} | Chimney: {CHIMNEY or 'both'}")
    log.info(f"Variant : {VARIANT_NAME} | k={TOP_K} | embedder={EMBED_MODEL}")
    log.info(f"Models  : {models_to_run} | max_tokens: { {m: MAX_TOKENS[m] for m in models_to_run} }")
    log.info("=" * 70)

    #  Load permit corpus (for the citation check)
    log.info("Loading permit corpus...")
    permit_chunks = parse_permit_chunks(PERMITS_PATH)
    corpus_ids    = [c.voorschrift_id for c in parse_permit_chunks(PERMITS_PATH, include_revoked=True)]
    log.info(f"  {len(permit_chunks)} active permit chunks loaded.")

    #  Load event data (same merge as st2_retrieval_generation.main)
    log.info("Loading event data...")
    events_df     = pd.read_parquet(EVENTS_PARQUET)
    paragraphs_df = pd.read_parquet(PARAGRAPHS_PARQUET)
    events_df["event_datetime"] = pd.to_datetime(events_df["event_datetime"])
    paragraphs_df["datetime"]   = pd.to_datetime(paragraphs_df["datetime"])
    mask = (events_df["event_datetime"] >= DATE_FROM) & (events_df["event_datetime"] <= DATE_TO + " 23:59:59")
    if CHIMNEY:
        mask &= (events_df["chimney"] == CHIMNEY)
    events_filtered     = events_df[mask].reset_index(drop=True)
    paragraphs_filtered = paragraphs_df[paragraphs_df["event_idx"].isin(events_filtered["event_idx"])].reset_index(drop=True)
    merge_cols = ["event_idx", "paragraph", "structured_json"] + (
        ["retrieval_query"] if "retrieval_query" in paragraphs_filtered.columns else [])
    merged = events_filtered.merge(paragraphs_filtered[merge_cols], on="event_idx", how="left")
    log.info(f"  {len(merged)} events in period.")

    #  FIX M3: the finished Variant D run - and a check that it belongs to these events
    d_records, d_meta, d_labeller, d_sha = load_variant_d(Path(D_SOURCE_DIR), period_slug)
    missing = sorted(set(int(e) for e in merged["event_idx"]) - set(d_records))
    extra   = sorted(set(d_records) - set(int(e) for e in merged["event_idx"]))
    if missing or extra:
        sys.exit(f"FIX M3: the Variant D reports do not match the events in {EVENTS_PARQUET} "
                 f"(missing {missing[:5]}, extra {extra[:5]}). Was stage 1 rerun after Variant D?")
    mismatched = [int(r["event_idx"]) for _, r in merged.iterrows()
                  if str(r["event_datetime"]) != d_records[int(r["event_idx"])]["event_datetime"]]
    if mismatched:
        sys.exit(f"FIX M3: event timestamps differ from the Variant D reports for {len(mismatched)} events.")
    n_d_failed = sum(bool(r.get("failed")) for r in d_records.values())
    log.info(f"  Variant D source OK: {len(d_records)} events, {n_d_failed} failed there, labeller {d_labeller}.")

    if args.no_calls:
        log.info("--no-calls: inputs are valid; no API call made.")
        return 0

    #  FIX M1: key and client
    if llm_client is None:
        key_path = Path(os.path.expanduser(args.key_file))
        if not key_path.is_file():
            sys.exit(f"FIX M1: key file not found: {key_path}")
        api_key = next((l.strip() for l in key_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()), "")
        llm_client = OpenAI(base_url=LLM_BASE_URL, api_key=api_key)

    #  FIX M3: GPT-5.1 = the new Variant D (copied, not re-run)
    output_root = Path(BASE_OUTPUT_DIR)
    gpt51_dst = output_root / "gpt-5-1"
    gpt51_dst.mkdir(parents=True, exist_ok=True)
    for stem in ("event_reports", "period_report", "citation_check", "summary_table", "run_meta"):
        for src_path in Path(D_SOURCE_DIR).glob(f"{stem}_{period_slug}.*"):
            shutil.copy2(src_path, gpt51_dst / src_path.name)
            log.info(f"  Copied {src_path.name} → {gpt51_dst}")

    #  Run generation for each model
    all_results = []
    for model in models_to_run:
        try:
            all_results.append(run_model(
                model=model, merged=merged, d_records=d_records, d_sha=d_sha, d_labeller=d_labeller,
                permit_chunks=permit_chunks, corpus_ids=corpus_ids, llm_client=llm_client,
                period_slug=period_slug, output_root=output_root, fresh=args.fresh,
            ))
        except Exception as e:
            log.error(f"[{model}] FAILED: {e}")
            log.error(traceback.format_exc())
            all_results.append({"model": model, "status": "failed", "error": str(e)})

    # Cross-model summary
    log.info("\n" + "=" * 70)
    log.info("MODEL COMPARISON SUMMARY")
    log.info("=" * 70)
    log.info(f"  {'Model':<14} {'Status':<9} {'Failed':<7} {'Invented':<9} {'OtherPlant':<11} {'UniqueIDs':<10} {'TotalCitations'}")
    log.info(f"  {'-'*76}")
    for r in all_results:
        if r.get("status") in ("done", "skipped"):
            d = r.get("diversity", {})
            log.info(
                f"  {r['model']:<14} {r['status']:<9} {r.get('failed_events', 'N/A')!s:<7} "
                f"{r.get('hallucination_rate', float('nan')):<9.1%} {r.get('wrong_plant_rate', float('nan')):<11.1%} "
                f"{d.get('unique_ids_cited', 'N/A')!s:<10} {d.get('total_citations', 'N/A')}"
            )
        else:
            log.info(f"  {r['model']:<14} FAILED — {r.get('error', '')}")

    output_root.mkdir(parents=True, exist_ok=True)
    if CostLedger and (output_root / "cost_log.csv").is_file():                    # FIX M9
        gt = CostLedger(output_root / "cost_log.csv").grand_total()
        log.info(f"TOTAL in {output_root}/cost_log.csv (all sessions, list price): {gt['calls']} calls | "
                 f"in {gt['prompt_tokens']:,} / out {gt['completion_tokens']:,} tokens | ${gt['usd']:.2f}")
    summary_path = output_root / "model_comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    log.info(f"\nSummary saved → {summary_path}")
    log.info("Next: the judge and rule checks on Generation_v2/st2_rerun/ModelComparison/{model_slug}/ for each model.")
    return 1 if any(r.get("status") == "failed" for r in all_results) else 0


if __name__ == "__main__":
    sys.exit(main())
