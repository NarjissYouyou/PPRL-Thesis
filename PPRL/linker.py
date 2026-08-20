#!/usr/bin/env python3
"""
Exploratory Plaintext Linkage Heuristic
=======================================
Links iCARE (GP) and MINDD (triage) records using an author-defined weighted
score. This comparator is not ground truth and its score scale is not directly
comparable with Bloom-filter Dice similarity.

Shared quasi-identifiers between the two datasets:
  - Contact date:  iCARE "Datum contact" <-> MINDD "Start.1"
  - Sex/gender:    iCARE "Geslacht" (M/V) <-> MINDD "Gender" (male/female)
  - Age:           Derived from iCARE "Geboortedag" <-> MINDD "Age" (integer)

Additional scoring signals:
  - Medical content: ICPC-2 chapter code -> body area mapping vs MINDD body area
  - Urgency level:   iCARE (Routine/Dringend/...) vs MINDD (U1-U5/Geen urgentie)
  - Time proximity:  Same-day contact time difference

Linkage strategy:
  1. Block on (contact_date, sex) — deterministic
  2. Filter within blocks by age (±1 year tolerance)
  3. Score on age match, medical content similarity, urgency, and time proximity
    4. Output candidate pairs above a configurable threshold

Usage:
  python linker.py
  python linker.py --threshold 0.6 --output results.csv
"""

import argparse
import pandas as pd
from pathlib import Path
from collections import defaultdict
from datetime import datetime

from pprl_config import load_env_file, pseudonymize_record_id, require_secret

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
ICARE_CSV = SCRIPT_DIR / "iCARE" / "mainzelliste" / "data" / "iCARE_TNHT_Mar_MP.csv"
MINDD_CSV = SCRIPT_DIR / "MINDD" / "mainzelliste" / "data" / "MINDD_TNHT_mar_MP.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "artifacts" / "private" / "plaintext_heuristic_candidates.csv"

# ---------------------------------------------------------------------------
# ICPC-2 chapter -> Dutch body area mapping (approximate)
# Maps the first letter of an ICPC-2 code to the BodyAreaTitle used in MINDD
# ---------------------------------------------------------------------------
ICPC_BODY_MAP = {
    "A": ["Algemeen"],                      # General & unspecified
    "B": ["Algemeen"],                      # Blood / immune
    "D": ["Buik"],                          # Digestive → abdomen
    "F": ["Hoofd"],                         # Eye → head
    "H": ["Hoofd"],                         # Ear → head
    "K": ["Borstkas"],                      # Cardiovascular → chest
    "L": ["Benen"],                          # Harmonised with keyed-BF mapping
    "N": ["Hoofd"],                         # Neurological → head
    "P": ["Hoofd"],                         # Psychological → head
    "R": ["Borstkas"],                      # Respiratory → chest
    "S": ["Huid"],                          # Skin
    "T": ["Algemeen"],                      # Endocrine / metabolic
    "U": ["Buik"],                          # Urological → abdomen
    "W": ["Buik"],                          # Pregnancy / family planning
    "X": ["Geslacht"],                      # Female genital
    "Y": ["Geslacht"],                      # Male genital
    "Z": ["Algemeen"],                      # Social problems
}

# ---------------------------------------------------------------------------
# Urgency normalization  (both mapped to 0-2 scale)
#   0 = low/routine,  1 = medium,  2 = high/urgent
# ---------------------------------------------------------------------------
URGENCY_ICARE = {
    "routine": 0,
    "niet urgent": 0,
    "dringend": 2,
    "spoed": 2,
    "levensbedreigend": 2,
}
URGENCY_MINDD = {
    "geen urgentie": 0,
    "u5": 0,
    "u4": 1,
    "u3": 1,
    "u2": 2,
    "u1": 2,
}


# ========================== helpers ========================================

def normalize_sex(value) -> str:
    """Normalize sex/gender to 'm' or 'f'."""
    v = str(value).strip().lower() if pd.notna(value) else ""
    if v in ("m", "male", "man"):
        return "m"
    if v in ("f", "v", "female", "vrouw", "woman"):
        return "f"
    return "unknown"


def compute_age(dob: pd.Timestamp, ref_date: pd.Timestamp) -> int:
    """Age in whole years at *ref_date*."""
    if pd.isna(dob) or pd.isna(ref_date):
        return -1
    age = ref_date.year - dob.year
    if (ref_date.month, ref_date.day) < (dob.month, dob.day):
        age -= 1
    return age


def icpc_body_areas(code) -> list:
    """Map an ICPC-2 code to a list of possible MINDD body areas."""
    if pd.isna(code):
        return []
    code = str(code).strip()
    if not code:
        return []
    return ICPC_BODY_MAP.get(code[0].upper(), [])


def normalize_urgency(value, source: str) -> int:
    """Map urgency to 0-2 scale.  Returns -1 if unknown."""
    v = str(value).strip().lower() if pd.notna(value) else ""
    table = URGENCY_ICARE if source == "icare" else URGENCY_MINDD
    return table.get(v, -1)


def extract_hour(timestamp_str) -> int:
    """Extract hour-of-day from a timestamp or time string.  Returns -1 on failure."""
    if pd.isna(timestamp_str):
        return -1
    s = str(timestamp_str).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).hour
        except ValueError:
            continue
    return -1


# ========================== loaders ========================================

def load_icare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["_dob"] = pd.to_datetime(df["Geboortedag"], errors="coerce")
    df["_contact_date"] = pd.to_datetime(df["Datum contact"], errors="coerce")
    df["_contact_date_str"] = df["_contact_date"].dt.strftime("%Y-%m-%d")
    df["_sex"] = df["Geslacht"].apply(normalize_sex)
    df["_age"] = df.apply(lambda r: compute_age(r["_dob"], r["_contact_date"]), axis=1)
    df["_body_complaint"] = df["Klacht"].apply(icpc_body_areas)
    df["_body_diagnosis"] = df["Diagnose"].apply(icpc_body_areas)
    df["_urgency"] = df["Urgentie"].apply(lambda x: normalize_urgency(x, "icare"))
    df["_hour"] = df["Tijdstip contact"].apply(extract_hour)
    return df


def load_mindd(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["_contact_date_str"] = df["Start.1"].astype(str)
    df["_sex"] = df["Gender"].apply(normalize_sex)
    df["_age"] = pd.to_numeric(df["Age"], errors="coerce").fillna(-1).astype(int)
    df["_body_area"] = df["BodyAreaTitle"].fillna("")
    df["_urgency"] = df["AdviceUrgence"].apply(lambda x: normalize_urgency(x, "mindd"))
    df["_hour"] = df["Start.2"].apply(extract_hour)
    return df


# ========================== blocking & scoring =============================

def build_blocks(df: pd.DataFrame):
    """Index rows by (contact_date, sex)."""
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for idx, row in df.iterrows():
        if row["_sex"] == "unknown":
            continue
        key = (str(row["_contact_date_str"]), row["_sex"])
        blocks[key].append(idx)
    return blocks


def score_pair(i_row, m_row) -> dict | None:
    """
    Compute similarity between an iCARE row and a MINDD row.
    Returns a dict of component scores, or None to skip the pair.
    """
    # --- Age ---
    i_age = i_row["_age"]
    m_age = m_row["_age"]
    if i_age < 0 or m_age < 0:
        return None
    age_diff = abs(i_age - m_age)
    if age_diff > 1:
        return None  # hard filter: skip if age differs by more than 1 year
    age_score = 1.0 if age_diff == 0 else 0.7

    # --- Medical content (ICPC body area vs MINDD body area) ---
    m_body = str(m_row["_body_area"]).strip()
    i_bodies = set(i_row["_body_complaint"]) | set(i_row["_body_diagnosis"])
    if m_body and i_bodies:
        medical_score = 1.0 if m_body in i_bodies else 0.0
    else:
        medical_score = 0.0

    # --- Urgency ---
    i_urg = i_row["_urgency"]
    m_urg = m_row["_urgency"]
    if i_urg >= 0 and m_urg >= 0:
        if i_urg == m_urg:
            urgency_score = 1.0
        elif abs(i_urg - m_urg) == 1:
            urgency_score = 0.5
        else:
            urgency_score = 0.0
    else:
        urgency_score = 0.0

    # --- Time proximity (same-day hour difference) ---
    i_hr = i_row["_hour"]
    m_hr = m_row["_hour"]
    if i_hr >= 0 and m_hr >= 0:
        hr_diff = abs(i_hr - m_hr)
        if hr_diff <= 1:
            time_score = 1.0
        elif hr_diff <= 3:
            time_score = 0.5
        else:
            time_score = 0.0
    else:
        time_score = 0.0

    # --- Weighted total ---
    total = (
        0.40 * age_score
        + 0.25 * medical_score
        + 0.15 * urgency_score
        + 0.20 * time_score
    )

    return {
        "age": round(age_score, 3),
        "medical": round(medical_score, 3),
        "urgency": round(urgency_score, 3),
        "time": round(time_score, 3),
        "total": round(total, 4),
    }


# ========================== main linkage ===================================

def link(icare: pd.DataFrame, mindd: pd.DataFrame, threshold: float):
    icare_blocks = build_blocks(icare)
    mindd_blocks = build_blocks(mindd)
    common_keys = sorted(set(icare_blocks) & set(mindd_blocks))

    matches = []
    comparisons = 0

    for bk in common_keys:
        for i_idx in icare_blocks[bk]:
            i_row = icare.loc[i_idx]
            for m_idx in mindd_blocks[bk]:
                m_row = mindd.loc[m_idx]
                comparisons += 1

                scores = score_pair(i_row, m_row)
                if scores is None or scores["total"] < threshold:
                    continue

                matches.append({
                    "icare_row": i_idx,
                    "mindd_row": m_idx,
                    "score_age": scores["age"],
                    "score_medical": scores["medical"],
                    "score_urgency": scores["urgency"],
                    "score_time": scores["time"],
                    "score_total": scores["total"],
                })

    matches.sort(key=lambda m: m["score_total"], reverse=True)
    return matches, comparisons


# ========================== CLI ============================================

def main():
    parser = argparse.ArgumentParser(
        description="Exploratory plaintext heuristic between iCARE and MINDD"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Minimum total score to report a candidate pair (default: 0.5)",
    )
    parser.add_argument(
        "--output", type=str, default=str(DEFAULT_OUTPUT),
        help="Private output CSV path",
    )
    parser.add_argument("--env-file", type=str, default=str(SCRIPT_DIR / ".env"))
    parser.add_argument("--icare", type=str, default=str(ICARE_CSV))
    parser.add_argument("--mindd", type=str, default=str(MINDD_CSV))
    args = parser.parse_args()

    load_env_file(Path(args.env_file))
    output_key = require_secret("PPRL_OUTPUT_KEY")

    print("Exploratory plaintext heuristic (not ground truth)")
    print("Loading datasets...")
    icare = load_icare(Path(args.icare))
    mindd = load_mindd(Path(args.mindd))
    print(f"  iCARE : {len(icare):,} records")
    print(f"  MINDD : {len(mindd):,} records")

    print(f"\nLinkage  (threshold={args.threshold}) ...")
    matches, comparisons = link(icare, mindd, args.threshold)

    output_rows = [
        {
            "icare_id": pseudonymize_record_id("icare", row["icare_row"], output_key),
            "mindd_id": pseudonymize_record_id("mindd", row["mindd_row"], output_key),
            "score_age": row["score_age"],
            "score_medical": row["score_medical"],
            "score_urgency": row["score_urgency"],
            "score_time": row["score_time"],
            "score_total": row["score_total"],
        }
        for row in matches
    ]
    out = Path(args.output)
    if not out.is_absolute():
        out = SCRIPT_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        output_rows,
        columns=[
            "icare_id", "mindd_id", "score_age", "score_medical",
            "score_urgency", "score_time", "score_total",
        ],
    ).to_csv(out, index=False)

    print(f"\nDone:")
    print(f"  Comparisons      : {comparisons:,}")
    print(f"  Candidate pairs  : {len(matches):,}")
    print(f"  Saved to         : {out}")

    if matches:
        high = sum(1 for m in matches if m["score_total"] >= 0.8)
        med  = sum(1 for m in matches if 0.6 <= m["score_total"] < 0.8)
        low  = sum(1 for m in matches if m["score_total"] < 0.6)
        print(f"\n  Score distribution:")
        print(f"    High   (>= 0.8) : {high:,}")
        print(f"    Medium (0.6-0.8): {med:,}")
        print(f"    Low    (< 0.6)  : {low:,}")

        print("\n  Candidate-level output is pseudonymized and written to the private artifact directory.")


if __name__ == "__main__":
    main()
