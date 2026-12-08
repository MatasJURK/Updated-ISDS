#!/usr/bin/env python3
"""
st1_paragraphs_v2.py - modality-tagged event evidence for the SRQ3 (st3) rerun
==============================================================================

NEW FILE. The as-run code is not touched. This script only READS Processed/*.parquet and
WRITES to Generation_v2/st3_inputs/.

RERUN UPDATE (October 2026, stage 1 FIX K2-K6). The reference is now the FINAL stage 1
(st1_aggregation.ipynb with FIX K1-K6), not the as-run one. What changed here, each marked "# FIX S1":
  S1a  primary_monitor_in_cone is a structured-JSON field (tags AQ + weather).
  S1b  K3: the monitor label says where the reading comes from. ", in plume cone" is unchanged;
       the fallback monitor is ", outside the plume cone; nearest monitor, read at the incident
       start": "outside the plume cone" is an AQ+weather piece, "; nearest monitor, read at the
       incident start" an AQ piece (the weather part is the cone, the rest is AQ).
  S1c  K5: calm or variable wind (no plume direction): wind text "calm or variable", the plume
       sentence says "undefined", the AQ and citizen sentences say the direction is undefined,
       plume_dir_deg is None.
  S1d  K6: the offshore note and the zero-citizen sentences were reworded (offshore now means
       "no postcode in the plume path"): new text, same tags.

WHAT IT DOES
  The as-run paragraph (st1_aggregation.ipynb, section 7, format_paragraph) is rebuilt from
  small pieces. Every piece and every structured-JSON field is tagged with the modalities it
  depends on. A condition removes a modality by dropping every piece/field tagged with it.
  The text of every piece is copied from the as-run function; nothing is reworded.

CONDITIONS (option a)
  baseline    nothing removed - must equal the stage-1 paragraph and JSON byte for byte
  no_aq       monitor, readings, z-scores, and the AQ attribution of concurrent events
  no_citizen  citizen counts, descriptors, distances, postcodes
  no_weather  observations (wind, PG class) and everything that states weather explicitly:
              plume direction, offshore, "in plume cone", "within plume window", "in path".
              AQ and citizen values that were SELECTED with weather are kept. In stage 1,
              weather decides which monitor and which postcodes count (puff_times), so
              removing everything computed from it would remove nearly all evidence.

REMOVAL SIGNAL
  USE_PLACEHOLDERS = True puts one bracketed line where the removed modality was, worded the
  same way for all three. Set it to False for silent removal. Decide once; never mix.

TESTS (run on every build; nothing is written unless all pass)
  1. identity  baseline paragraph + structured_json == Processed/event_paragraphs.parquet (final stage 1)
  2. tags      no emitted piece or JSON field is tagged with a removed modality
  3. scan      independent string scan of the final paragraph and JSON for the removed
               modality's template labels, units and key names. It does not use the tags,
               so it catches pieces that were tagged wrongly; test 2 cannot.

USAGE
  python st1_paragraphs_v2.py                       # build, test, write
  python st1_paragraphs_v2.py --show 113            # print every condition for one event
  python st1_paragraphs_v2.py --check-asrun Generation_Output/Sub3Ablation
      Runs the scanner on the AS-RUN st3 prompts. It must report leaks there (at least:
      no_aq 60/74 with raw concentrations, no_weather 74/74 with pg_class, no_citizen 36/74
      paragraphs: 34 offshore + 2 "No residential postcodes"). If it reports none, it is broken.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("Processed")                 # as-run inputs, read-only
OUT_DIR = Path("Generation_v2") / "st3_inputs"    # everything this script writes
OUT_FILE = "event_evidence_v2.parquet"

AQ, WX, CIT = "aq", "weather", "citizen"
CONDITIONS = {
    "baseline":   frozenset(),
    "no_aq":      frozenset({AQ}),
    "no_citizen": frozenset({CIT}),
    "no_weather": frozenset({WX}),
}

USE_PLACEHOLDERS = True
PLACEHOLDER = {
    WX:  "[Weather data not available for this event.]",
    AQ:  "[Air quality data not available for this event.]",
    CIT: "[Citizen report data not available for this event.]",
}
# no_weather only: the as-run zero-report sentences all give a weather-derived reason
# ("plume offshore", "plume path", "valid window ... in path"). This keeps the citizen fact.
NEUTRAL_NO_CITIZEN = "No matched citizen reports."

# ---- copied verbatim from st1_aggregation.ipynb (sections 0 and 7) --------------------------
# test_st1_paragraphs_v2.py checks these against the notebook, so a drift fails the tests.
COKE_FINGERPRINT_CHEMS = ['SO2', 'H2S', 'NO', 'NOx']
GENERAL_COMBUSTION_CHEMS = ['BC', 'PM10', 'PM2.5', 'CO']
TARGET_CHEMICALS = COKE_FINGERPRINT_CHEMS + GENERAL_COMBUSTION_CHEMS + ['NO2']
PG_PLAIN = {
    'A':  'very unstable — strong convection, rapid plume dispersion',
    'AB': 'unstable to moderately unstable',
    'B':  'moderately unstable — good vertical mixing',
    'BC': 'moderately unstable to neutral',
    'C':  'slightly unstable',
    'CD': 'slightly unstable to neutral',
    'D':  'neutral — moderate dispersion, typical daytime conditions',
    'DE': 'neutral to slightly stable',
    'E':  'slightly stable — reduced dispersion',
    'F':  'stable — nocturnal, plume stays concentrated near ground level, '
          'highest ground-level exposure risk',
}
COMPASS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
           'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']

# ---- field inventory: every structured-JSON key, with the modalities it depends on ----------
# A key that is missing here is an error, so a new field can't slip through unassigned.
FIELD_TAGS = {
    'event_id': frozenset(), 'chimney': frozenset(), 'datetime': frozenset(),
    'soort_voorval': frozenset(),
    'pg_class': frozenset({WX}), 'pg_description': frozenset({WX}),
    'wind_dir_deg': frozenset({WX}), 'wind_speed_ms': frozenset({WX}),
    'plume_dir_deg': frozenset({WX}), 'offshore': frozenset({WX}),
    'primary_monitor': frozenset({AQ}), 'aq_fingerprint_z': frozenset({AQ}),
    # FIX S1a (stage 1 K2): says whether the monitor is inside the plume cone, i.e. AQ and weather
    'primary_monitor_in_cone': frozenset({AQ, WX}),
    'aq_general_z': frozenset({AQ}), 'aq_severity_z': frozenset({AQ}),
    'aq_per_chemical_z': frozenset({AQ}), 'raw_concentrations_ugm3': frozenset({AQ}),
    # Numerically this is 1/(1+n concurrent events) and uses no AQ values (stage 1, section 5),
    # but it is presented as the AQ attribution share, so it goes with AQ.
    'concurrent_share': frozenset({AQ}),
    'n_citizen_reports': frozenset({CIT}), 'citizen_coke_specific': frozenset({CIT}),
    'citizen_particulate': frozenset({CIT}), 'citizen_generic': frozenset({CIT}),
    # The name says "in path", and only postcodes with citizen reports are listed.
    'postcodes_in_path': frozenset({CIT, WX}),
}


@dataclass(frozen=True)
class Piece:
    text: str
    needs: frozenset = frozenset()            # modalities this text depends on
    only_if_removed: frozenset = frozenset()  # emitted only when ALL of these are removed
    placeholder: bool = False

    def emitted(self, removed: frozenset) -> bool:
        if self.needs & removed:
            return False
        if self.placeholder and not USE_PLACEHOLDERS:
            return False
        return self.only_if_removed <= removed if self.only_if_removed else True


def _P(text, needs=(), only_if_removed=(), placeholder=False):
    return Piece(text, frozenset(needs), frozenset(only_if_removed), placeholder)


def _placeholder(mod):
    return _P(PLACEHOLDER[mod], only_if_removed={mod}, placeholder=True)


# ---- builder: same logic and text as the as-run format_paragraph, split into pieces ---------
def build_pieces(row, df_cit):
    """Return ({part: [Piece, ...]}, struct) for one event.
    Joining every baseline piece of each part, and the parts with single spaces,
    gives exactly the as-run paragraph; struct is exactly the as-run struct."""
    chim = row['chimney']
    t = pd.Timestamp(row['event_datetime']).strftime('%d %B %Y at %H:%M')
    pg = str(row['pg_class'])
    wdir = row['wind_dir_deg']
    wspd = row['wind_speed_ms']
    pdir = row['plume_direction_deg']
    wcomp = COMPASS[int((wdir + 11.25) / 22.5) % 16] if pd.notna(wdir) else 'calm or variable'   # FIX S1c (as run '?')
    pg_desc = PG_PLAIN.get(pg, f'class {pg}')

    # 1. Header
    header = [_P(f"Emission event at {chim} reported on {t}. "
                 f"Event type: {row.get('soort_voorval', 'unspecified')}.")]

    # 2. Atmospheric context
    atm = [
        _placeholder(WX),
        _P(f"Wind {wcomp} at {wspd:.1f} m/s. ", {WX}),
        _P(f"Atmospheric stability: Pasquill-Gifford class {pg} ({pg_desc}). ", {WX}),
        # FIX S1c: no direction when the wind is calm or variable
        _P(f"Estimated plume direction: {pdir:.0f}°." if pd.notna(pdir)
           else "Estimated plume direction: undefined (calm or variable wind).", {WX}),
    ]
    if row['offshore_flag']:
        # FIX S1d (stage 1 K6): offshore = no postcode in the plume path (sea or unpopulated land)
        atm.append(_P(" Wind conditions directed the plume away from all postcodes (over the sea or unpopulated land); "
                      "community exposure is unlikely.", {WX}))
    con_share = float(row['concurrent_share'])
    if con_share < 0.99:
        n_concurrent = max(round(1 / con_share) - 1, 1)
        atm += [
            _P(f" Note: {n_concurrent} concurrent KGF event(s) within ±3 hours"),
            _P(f"; AQ readings attributed {round(con_share*100)}% to this event.", {AQ}),
            _P(".", only_if_removed={AQ}),
        ]

    # 3. AQ
    pm = row.get('primary_monitor')
    # As-run ran on the in-memory frame, where a missing monitor is None (falsy). Read back from
    # parquet it can be NaN (truthy -> "Monitor nan ..."), depending on the pandas version.
    if pm is not None and not isinstance(pm, str) and pd.isna(pm):
        pm = None
    fp_z = row.get('aq_fingerprint_z')
    gn_z = row.get('aq_general_z')
    sv_z = row.get('aq_severity_z')
    # FIX S1b (stage 1 K3): where does the reading come from? Same logic as the notebook.
    _in_cone = row.get('primary_monitor_in_cone')
    outside = _in_cone is not None and not pd.isna(_in_cone) and not bool(_in_cone)
    if outside and pd.isna(pdir):      # FIX S1c: without a direction there is no cone to be outside of
        where = [_P(", plume direction undefined", {AQ, WX}), _P("; nearest monitor, read at the incident start", {AQ})]
    elif outside:
        where = [_P(", outside the plume cone", {AQ, WX}), _P("; nearest monitor, read at the incident start", {AQ})]
    else:
        where = [_P(", in plume cone", {AQ, WX})]
    aq = [_placeholder(AQ)]
    if pd.notna(sv_z) and pm:
        chem_parts = []
        for chem in COKE_FINGERPRINT_CHEMS + GENERAL_COMBUSTION_CHEMS + ['NO2']:
            z_val = row.get(f'z_{chem}')
            raw_val = row.get(f'raw_{chem}')
            if pd.notna(z_val):
                raw_str = f" ({raw_val:.2f} µg/m³)" if pd.notna(raw_val) else ""
                chem_parts.append(f"{chem}: z={z_val:.2f}{raw_str}")
        chem_detail = '; '.join(chem_parts) if chem_parts else 'no readings available'
        fp_str = (f"Coke fingerprint group (SO2, H2S, NO, NOx): "
                  f"max z={fp_z:.2f}" if pd.notna(fp_z)
                  else "Coke fingerprint group: no data")
        gn_str = (f"General combustion group (BC, PM10, PM2.5, CO): "
                  f"max z={gn_z:.2f}" if pd.notna(gn_z)
                  else "General combustion group: no data")
        aq += [
            _P(f"Monitor {pm} (primary", {AQ}),
            *where,
            _P(f"): {chem_detail}. "
               f"{fp_str}. {gn_str}. "
               f"Primary severity indicator: z={sv_z:.2f}. "
               f"Values are 1-hour means; instantaneous peak during short-duration "
               f"puff events may be higher.", {AQ}),
        ]
    elif pm:
        pm10_z, pm25_z = row.get('z_PM10'), row.get('z_PM2.5')
        pm10_raw, pm25_raw = row.get('raw_PM10'), row.get('raw_PM2.5')
        parts = []
        if pd.notna(pm10_z):
            raw_str = f" ({pm10_raw:.2f} µg/m³)" if pd.notna(pm10_raw) else ""
            parts.append(f"PM10: z={pm10_z:.2f}{raw_str}")
        if pd.notna(pm25_z):
            raw_str = f" ({pm25_raw:.2f} µg/m³)" if pd.notna(pm25_raw) else ""
            parts.append(f"PM2.5: z={pm25_z:.2f}{raw_str}")
        readings = "; ".join(parts) if parts else "no readings available"
        aq += [
            _P(f"Monitor {pm} (particulate monitor — PM10 and PM2.5 only", {AQ}),
            *where,
            _P(f"): {readings}. "
               f"Gas-phase coke fingerprint chemicals (SO2, H2S, NO, NOx) are not "
               f"measured at this station. Severity indicator reflects particulate "
               f"signal only.", {AQ}),
        ]
    elif pd.isna(pdir):      # FIX S1c
        aq += [
            _P("Plume direction could not be determined (calm or variable wind), so no monitor "
               "could be assigned to the plume. ", {AQ, WX}),
            _P("AQ evidence absent.", {AQ}),
        ]
    else:
        aq += [
            _P("No monitor fell within the plume cone for this event. ", {AQ, WX}),
            _P("AQ evidence absent.", {AQ}),
        ]

    # 4. Citizen reports
    nv = int(row['n_valid_citizen_reports'])
    n_coke = int(row.get('citizen_coke_specific', 0))
    n_part = int(row.get('citizen_particulate', 0))
    n_gen = int(row.get('citizen_generic', 0))
    neutral = _P(NEUTRAL_NO_CITIZEN, {CIT}, only_if_removed={WX})
    cit = [_placeholder(CIT)]
    if nv > 0:
        pcs = row['postcodes_in_path'].split('|') if row['postcodes_in_path'] else []
        ev_cit = df_cit[df_cit['event_idx'] == row['event_idx']]
        dists = ev_cit['dist_m'].dropna() if 'dist_m' in ev_cit.columns else pd.Series(dtype=float)
        dist_str = (
            f"Distance range of reporting postcodes: "
            f"{dists.min()/1000:.1f} km to {dists.max()/1000:.1f} km from chimney. "
            if not dists.empty else ""
        )
        cit += [
            _P(f"{nv} citizen report(s)", {CIT}),
            _P(" within plume window", {CIT, WX}),
            _P(f" across {len(pcs)} postcode(s). "
               f"Coke-specific descriptors (Kooks, Zwavel/rotte eieren, Bakeliet/Fenol, "
               f"Teer, Ammoniak): {n_coke}. "
               f"Particulate descriptors (Zwart/grijs, Stofwolk): {n_part}. "
               f"Generic descriptors: {n_gen}. "
               f"{dist_str}", {CIT}),
        ]
    elif pd.isna(pdir):      # FIX S1c
        cit += [_P("Plume direction undefined (calm or variable wind); "
                   "citizen reports could not be matched to a plume path.", {CIT, WX}), neutral]
    elif row['offshore_flag']:
        cit += [_P("No citizen reports expected (no postcode in the plume path).", {CIT, WX}), neutral]   # FIX S1d
    elif row['n_postcodes_in_path'] == 0:
        # FIX S1d: as run "No residential postcodes in plume path."
        cit += [_P("Postcodes lie in the plume path, but none of them has filed any report during 2025.", {CIT, WX}), neutral]
    else:
        cit += [_P(f"No citizen reports within valid window "
                   f"({row['n_postcodes_in_path']} postcode(s) in path). "
                   "Possible low-visibility, nocturnal, or short-duration release.",
                   {CIT, WX}), neutral]

    struct = {
        'event_id':              int(row['event_idx']),
        'chimney':               chim,
        'datetime':              str(row['event_datetime']),
        'soort_voorval':         row.get('soort_voorval', ''),
        'pg_class':              pg,
        'pg_description':        pg_desc,
        'wind_dir_deg':          round(float(wdir), 1) if pd.notna(wdir) else None,
        'wind_speed_ms':         round(float(wspd), 2) if pd.notna(wspd) else None,
        'plume_dir_deg':         round(float(pdir), 1) if pd.notna(pdir) else None,   # FIX S1c
        'offshore':              bool(row['offshore_flag']),
        'primary_monitor':       pm,
        # FIX S1a (stage 1 K2): False = fallback monitor outside the plume cone
        'primary_monitor_in_cone': (None if row.get('primary_monitor_in_cone') is None
                                    or pd.isna(row.get('primary_monitor_in_cone'))
                                    else bool(row.get('primary_monitor_in_cone'))),
        'aq_fingerprint_z':      round(float(fp_z), 3) if pd.notna(fp_z) else None,
        'aq_general_z':          round(float(gn_z), 3) if pd.notna(gn_z) else None,
        'aq_severity_z':         round(float(sv_z), 3) if pd.notna(sv_z) else None,
        'aq_per_chemical_z':     {
            c: round(float(row[f'z_{c}']), 3)
            for c in TARGET_CHEMICALS if pd.notna(row.get(f'z_{c}'))
        },
        'raw_concentrations_ugm3': {
            c: round(float(row[f'raw_{c}']), 3)
            for c in TARGET_CHEMICALS if pd.notna(row.get(f'raw_{c}'))
        },
        'concurrent_share':       round(float(con_share), 3),
        'n_citizen_reports':      nv,
        'citizen_coke_specific':  n_coke,
        'citizen_particulate':    n_part,
        'citizen_generic':        n_gen,
        'postcodes_in_path':      row['postcodes_in_path'].split('|')
                                  if row['postcodes_in_path'] else [],
    }
    missing = set(struct) ^ set(FIELD_TAGS)
    if missing:
        raise KeyError(f"structured-JSON keys not in FIELD_TAGS (or stale): {sorted(missing)}")
    return {"header": header, "atm": atm, "aq": aq, "cit": cit}, struct


def render(parts, removed: frozenset):
    """Paragraph for one condition, plus the pieces that were emitted."""
    out, emitted = [], []
    for pieces in parts.values():
        kept = [p for p in pieces if p.emitted(removed)]
        text = "".join(p.text for p in kept)
        if kept != [p for p in pieces if p.emitted(frozenset())]:
            text = text.strip()        # tidy only where something changed; baseline stays exact
        if text:
            out.append(text)
        emitted += kept
    return " ".join(out), emitted


def ablate_struct(struct, removed: frozenset):
    return {k: v for k, v in struct.items() if not (FIELD_TAGS[k] & removed)}


# ---- test 3: independent scan (does not use the tags) ----------------------------------------
_BRACKETED = re.compile(r"\[[^\[\]]*\]")      # removal labels (ours and as-run) are bracketed
SCAN_PATTERNS = {
    WX:  [r"\bwind\b", r"m/s", r"pasquill", r"stability", r"plume", r"offshore", r"°",
          r"valid window", r"\bin path\b", r"\bcone\b"] + [re.escape(d) for d in PG_PLAIN.values()],
    AQ:  [r"\bmonitor\b", r"\bNL495\d\d\b", r"z=", r"µg/m³", r"fingerprint",
          r"combustion group", r"severity indicator", r"\bAQ\b", r"attributed"],
    CIT: [r"citizen", r"descriptor", r"postcode\(s\)", r"reporting postcodes",
          r"No residential postcodes", r"Stofwolk", r"Zwavel",
          r"filed any report"],                       # FIX S1d: K6 sentence "...none of them has filed any report..."
}
SCAN_PATTERNS = {m: [re.compile(p, re.I) for p in ps] for m, ps in SCAN_PATTERNS.items()}
KEY_PATTERNS = {
    WX:  re.compile(r"pg_|wind|plume|offshore|in_path", re.I),
    AQ:  re.compile(r"^aq_|raw_conc|monitor|concurrent", re.I),
    CIT: re.compile(r"citizen|postcode", re.I),
}


def scan_text(text: str, removed: frozenset):
    t = _BRACKETED.sub(" ", text)
    hits = []
    for mod in sorted(removed):
        for pat in SCAN_PATTERNS[mod]:
            m = pat.search(t)
            if m:
                hits.append((mod, pat.pattern, t[max(0, m.start() - 40): m.end() + 40]))
    return hits


def _string_values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _string_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _string_values(v)
    elif isinstance(obj, str):
        yield obj


def scan_json(sj: str, removed: frozenset):
    d = json.loads(sj)
    hits = [(mod, "json key", k) for mod in sorted(removed) for k in d if KEY_PATTERNS[mod].search(k)]
    hits += scan_text(" | ".join(_string_values(d)), removed)
    return hits


# ---- build -----------------------------------------------------------------------------------
def build_all(agg, df_cit, ref):
    rows, problems = [], []
    for _, row in agg.iterrows():
        eid = int(row['event_idx'])
        parts, struct = build_pieces(row, df_cit)
        for cond, removed in CONDITIONS.items():
            para, emitted = render(parts, removed)
            sj = json.dumps(ablate_struct(struct, removed), default=str)
            # test 1: identity
            if cond == "baseline":
                if eid not in ref.index:
                    problems.append((eid, cond, "identity", "event missing from event_paragraphs.parquet"))
                else:
                    for col, mine in (("paragraph", para), ("structured_json", sj)):
                        theirs = ref.at[eid, col]
                        if mine != theirs:
                            i = next((k for k, (a, b) in enumerate(zip(mine, theirs)) if a != b),
                                     min(len(mine), len(theirs)))
                            problems.append((eid, cond, "identity",
                                             f"{col} differs at char {i}: ours {mine[i:i+50]!r} "
                                             f"vs as-run {theirs[i:i+50]!r}"))
            # test 2: tags
            for p in emitted:
                if p.needs & removed:
                    problems.append((eid, cond, "tags", f"emitted piece needs {set(p.needs)}: {p.text!r}"))
            # test 3: scan
            for mod, pat, ctx in scan_text(para, removed) + scan_json(sj, removed):
                problems.append((eid, cond, "scan", f"{mod} / {pat}: ...{ctx}..."))
            rows.append({
                "event_idx": eid, "chimney": row['chimney'], "datetime": row['event_datetime'],
                "condition": cond, "removed": ",".join(sorted(removed)),
                "paragraph": para, "structured_json": sj,
                "pieces": json.dumps([{"text": p.text, "needs": sorted(p.needs)} for p in emitted],
                                     ensure_ascii=False),
            })
    return pd.DataFrame(rows), problems


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: Path, write):
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix + ".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_inputs(processed: Path):
    agg = pd.read_parquet(processed / "aggregated_events.parquet")
    # The as-run paragraphs were made from the in-memory frame, where a missing string is None.
    # Newer pandas reads it back from parquet as NaN, which prints "nan" instead of "None".
    for c in agg.columns:
        if pd.api.types.is_string_dtype(agg[c]) and not pd.api.types.is_object_dtype(agg[c]):
            agg[c] = pd.Series([None if pd.isna(v) else v for v in agg[c]], index=agg.index, dtype=object)
    cit_path = processed / "matched_citizen_reports.parquet"
    df_cit = (pd.read_parquet(cit_path) if cit_path.exists()
              else pd.DataFrame({"event_idx": pd.Series(dtype="int64"), "dist_m": pd.Series(dtype=float)}))
    ref = pd.read_parquet(processed / "event_paragraphs.parquet")
    if not ref["event_idx"].is_unique:
        raise ValueError("event_paragraphs.parquet: event_idx is not unique")
    ref["event_idx"] = ref["event_idx"].astype(int)
    return agg, df_cit, ref.set_index("event_idx")


def cmd_build(processed: Path, out_dir: Path) -> int:
    agg, df_cit, ref = load_inputs(processed)
    df, problems = build_all(agg, df_cit, ref)
    out_dir.mkdir(parents=True, exist_ok=True)
    if problems:
        rep = out_dir / "FAILED_tests.csv"
        pd.DataFrame(problems, columns=["event_idx", "condition", "test", "detail"]).to_csv(rep, index=False)
        by_test = pd.Series([p[2] for p in problems]).value_counts().to_dict()
        print(f"TESTS FAILED {by_test} - nothing written except {rep}. Read it before changing anything.")
        return 1
    out = out_dir / OUT_FILE
    _atomic_write(out, lambda tmp: df.to_parquet(tmp, index=False))
    changed = {c: int((df[df.condition == c].paragraph.values !=
                       df[df.condition == "baseline"].paragraph.values).sum()) for c in CONDITIONS}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": Path(__file__).name, "script_sha256": _sha256(Path(__file__)),
        "inputs": {p.name: _sha256(p) for p in sorted(processed.glob("*.parquet"))
                   if p.name in ("aggregated_events.parquet", "matched_citizen_reports.parquet",
                                 "event_paragraphs.parquet")},
        "output": OUT_FILE, "n_events": int(agg.shape[0]), "conditions": list(CONDITIONS),
        "use_placeholders": USE_PLACEHOLDERS, "placeholders": PLACEHOLDER if USE_PLACEHOLDERS else None,
        "neutral_no_citizen_under_no_weather": NEUTRAL_NO_CITIZEN,
        "paragraphs_changed_vs_baseline": changed,
        "tests": "identity, tags, scan: all passed",
        "pandas": pd.__version__,
    }
    _atomic_write(out_dir / "manifest.json",
                  lambda tmp: Path(tmp).write_text(json.dumps(manifest, indent=2, ensure_ascii=False)))
    print(f"ALL TESTS PASSED - {len(df)} rows ({agg.shape[0]} events x {len(CONDITIONS)} conditions) "
          f"-> {out}")
    print(f"paragraphs changed vs baseline: {changed}")
    return 0


def cmd_show(processed: Path, event_idx: int) -> int:
    agg, df_cit, _ = load_inputs(processed)
    row = agg[agg["event_idx"].astype(int) == event_idx]
    if row.empty:
        print(f"event {event_idx} not found")
        return 1
    parts, struct = build_pieces(row.iloc[0], df_cit)
    for cond, removed in CONDITIONS.items():
        para, _ = render(parts, removed)
        dropped = [k for k in struct if FIELD_TAGS[k] & removed]
        print(f"\n=== {cond} ===\n{para}\nJSON keys removed: {dropped}")
    return 0


# ---- validate the scanner on the as-run st3 prompts --------------------------------------------
_MOD_OF_COND = {"no_aq": AQ, "no_weather": WX, "no_citizen": CIT}
# The paragraph is one line (format_paragraph joins with spaces): take the first non-empty line
# after the marker line.
_PARA_RE = re.compile(r"Natural language summary[^\n]*\n\s*([^\n]+)", re.I)


def _asrun_json_leaks(prompt: str, mod: str):
    """Keys of the removed modality that still carry a real value. As-run replaced values with
    "[removed ...]" strings instead of deleting keys; those, and empty values, are not leaks."""
    leaks = []
    for key, tags in FIELD_TAGS.items():
        if mod not in tags:
            continue
        for m in re.finditer(rf'"{re.escape(key)}"\s*:\s*("(?:[^"\\]|\\.)*"|\{{[^{{}}]*\}}|\[[^\]]*\]|[^,}}\n]+)', prompt):
            v = m.group(1).strip()
            if v.startswith('"[removed') or v in ('{}', '[]', '""', 'null', 'None', 'NaN'):
                continue
            leaks.append(f"{key}={v[:40]}")
    return leaks


def cmd_check_asrun(asrun_dir: Path) -> int:
    files = sorted(asrun_dir.glob("event_reports_no_*_*.json"))
    if not files:
        print(f"no event_reports_no_*_*.json in {asrun_dir}")
        return 1
    for f in files:
        cond = next((c for c in _MOD_OF_COND if f.name.startswith(f"event_reports_{c}_")), None)
        if cond is None:
            continue
        mod = _MOD_OF_COND[cond]
        recs = json.load(open(f, encoding="utf-8"))
        n_json = n_para = n_noparse = 0
        examples = []
        for r in recs:
            prompt = r.get("ablated_prompt") or r.get("user_input") or r.get("prompt") or ""
            jl = _asrun_json_leaks(prompt, mod)
            m = _PARA_RE.search(prompt)
            if m is None:
                n_noparse += 1
                ph = []
            else:
                ph = scan_text(m.group(1), frozenset({mod}))
            n_json += bool(jl)
            n_para += bool(ph)
            if (jl or ph) and len(examples) < 3:
                examples.append((r.get("event_idx"), jl[:3], [p[1] for p in ph[:3]]))
        print(f"{cond:11s} {len(recs)} prompts | JSON leaks: {n_json} | paragraph leaks: {n_para} "
              f"| paragraph not found: {n_noparse}")
        for e in examples:
            print(f"    e.g. event {e[0]}: json {e[1]} | paragraph patterns {e[2]}")
    print("\nExpected at least: no_aq 60 (raw concentrations), no_weather 74 (pg_class), "
          "no_citizen 36 (34 offshore + 2 no-postcode sentences).\nMore hits are possible: the new definition also "
          "covers derived content. 'paragraph not found' > 0 means the marker regex doesn't fit "
          "the as-run layout - fix _PARA_RE before trusting the paragraph counts.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--show", type=int, metavar="EVENT_IDX")
    ap.add_argument("--check-asrun", type=Path, metavar="SUB3ABLATION_DIR")
    a = ap.parse_args(argv)
    if a.check_asrun:
        return cmd_check_asrun(a.check_asrun)
    if a.show is not None:
        return cmd_show(a.processed_dir, a.show)
    return cmd_build(a.processed_dir, a.out_dir)


if __name__ == "__main__":
    sys.exit(main())
