#!/usr/bin/env python3
"""Trusted-CSP keyed Bloom-filter record linkage.

This prototype links iCARE and MINDD records after local normalization and
keyed Bloom-filter encoding.  Each holder can split a filter into two XOR
shares for transport, but both shares are delivered to the same computation
service provider (CSP).  The CSP therefore reconstructs each complete Bloom
filter before computing Dice similarity.

Security boundary
-----------------
* A data holder does not receive the other holder's raw source row.
* An isolated XOR share reveals no information about its filter.
* The CSP receives both shares and learns each reconstructed Bloom filter,
  blocking metadata, candidate structure, and similarity scores.
* Consequently this is a trusted/semi-trusted CSP design, not secure
  multi-party computation and not confidentiality against the CSP.

Candidate output contains only source-scoped HMAC pseudonyms and Dice scores.
It remains sensitive linkage data and is written below ``artifacts/private`` by
default.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import platform
import secrets
import time
import warnings
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from bitarray import bitarray

from pprl_config import (
    load_env_file,
    pseudonymize_record_id,
    require_secret,
    secret_fingerprint,
)


SCRIPT_DIR = Path(__file__).resolve().parent
ICARE_CSV = SCRIPT_DIR / "iCARE" / "mainzelliste" / "data" / "iCARE_TNHT_Mar_MP.csv"
MINDD_CSV = SCRIPT_DIR / "MINDD" / "mainzelliste" / "data" / "MINDD_TNHT_mar_MP.csv"
SCHEMA_PATH = SCRIPT_DIR / "pprl_schema.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "artifacts" / "private" / "keyed_bloom_candidates.csv"


ICPC_BODY_MAP = {
    "A": "Algemeen",
    "B": "Algemeen",
    "D": "Buik",
    "F": "Hoofd",
    "H": "Hoofd",
    "K": "Borstkas",
    "L": "Benen",
    "N": "Hoofd",
    "P": "Hoofd",
    "R": "Borstkas",
    "S": "Huid",
    "T": "Algemeen",
    "U": "Buik",
    "W": "Buik",
    "X": "Geslacht",
    "Y": "Geslacht",
    "Z": "Algemeen",
}

URGENCY_NORM = {
    # iCARE
    "routine": "low",
    "niet urgent": "low",
    "dringend": "high",
    "spoed": "high",
    "levensbedreigend": "high",
    # MINDD
    "geen urgentie": "low",
    "u5": "low",
    "u4": "medium",
    "u3": "medium",
    "u2": "high",
    "u1": "high",
}


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    """Load and validate the authoritative encoding schema."""
    schema = json.loads(path.read_text(encoding="utf-8"))
    if schema.get("model") != "trusted-csp-keyed-bloom-filter-linkage":
        raise ValueError(f"Unsupported linkage model in {path}")

    bloom = schema.get("bloomFilter", {})
    length = bloom.get("length")
    hashes = bloom.get("hashFunctions")
    if not isinstance(length, int) or length <= 0:
        raise ValueError("bloomFilter.length must be a positive integer")
    if not isinstance(hashes, int) or not 0 < hashes <= length:
        raise ValueError("bloomFilter.hashFunctions must be in [1, length]")

    features = schema.get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("features must be a non-empty object")
    for name, config in features.items():
        tokenizer = config.get("tokenizer")
        if tokenizer not in {"exact", "ngram"}:
            raise ValueError(f"Unsupported tokenizer for feature {name}: {tokenizer}")
        if tokenizer == "ngram" and (
            not isinstance(config.get("n"), int) or config["n"] <= 0
        ):
            raise ValueError(f"Feature {name} requires a positive n-gram length")
    source_windows = (
        schema.get("candidateReduction", {})
        .get("ageEligibility", {})
        .get("sourceWindows", {})
    )
    if set(source_windows) != {"iCARE", "MINDD"}:
        raise ValueError("candidateReduction.ageEligibility.sourceWindows must define iCARE and MINDD")
    if any(not isinstance(window, int) or window < 0 for window in source_windows.values()):
        raise ValueError("Age eligibility windows must be non-negative integers")
    return schema


SCHEMA = load_schema()
BF_LENGTH = int(SCHEMA["bloomFilter"]["length"])
NUM_HASH_FUNCS = int(SCHEMA["bloomFilter"]["hashFunctions"])
FEATURE_CONFIG = SCHEMA["features"]
AGE_BLOCK_WINDOWS = SCHEMA["candidateReduction"]["ageEligibility"]["sourceWindows"]


def _ngrams(value: str, n: int, *, padding: bool = True) -> list[str]:
    normalized = value.casefold()
    padded = f" {normalized} " if padding else normalized
    if len(padded) < n:
        return [padded] if padded else []
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def _coprime_step(value: int, modulus: int) -> int:
    """Map an integer to a non-zero step coprime with the filter length."""
    step = value % modulus
    if step == 0:
        step = 1
    while math.gcd(step, modulus) != 1:
        step = (step + 1) % modulus
        if step == 0:
            step = 1
    return step


def _double_hash(token: str, secret: str, bf_len: int, k: int) -> list[int]:
    """Derive distinct Bloom positions with domain-separated HMAC-SHA256."""
    key = secret.encode("utf-8")
    payload = token.encode("utf-8")
    h1 = int.from_bytes(
        hmac.new(key, b"pprl-bf-h1\x00" + payload, hashlib.sha256).digest(), "big"
    )
    raw_step = int.from_bytes(
        hmac.new(key, b"pprl-bf-h2\x00" + payload, hashlib.sha256).digest(), "big"
    )
    step = _coprime_step(raw_step, bf_len)
    return [(h1 + i * step) % bf_len for i in range(k)]


def _age_block_token(age: int, secret: str) -> str:
    """Create a keyed equality token for age-eligibility filtering."""
    digest = hmac.new(
        secret.encode("utf-8"),
        f"pprl-age-block-v1\x1f{age}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:32]


def _feature_units(field_name: str, value: object) -> Iterator[str]:
    config = FEATURE_CONFIG[field_name]
    values = value if isinstance(value, (list, tuple, set)) else [value]
    for item in values:
        if item is None:
            continue
        text = str(item).strip().casefold()
        if not text:
            continue
        if config["tokenizer"] == "exact":
            yield text
        else:
            yield from _ngrams(text, int(config["n"]), padding=bool(config.get("padding", True)))


def encode_record_to_bf(
    features: dict[str, object],
    secret: str,
    bf_len: int = BF_LENGTH,
    k: int = NUM_HASH_FUNCS,
) -> bitarray:
    """Encode configured distinguishing features into one keyed Bloom filter."""
    unknown = set(features) - set(FEATURE_CONFIG)
    if unknown:
        raise ValueError(f"Features are not defined by pprl_schema.json: {sorted(unknown)}")

    bloom_filter = bitarray(bf_len)
    bloom_filter.setall(0)
    for field_name in FEATURE_CONFIG:
        for unit in _feature_units(field_name, features.get(field_name)):
            token = f"{field_name}\x1f{unit}"
            for position in _double_hash(token, secret, bf_len, k):
                bloom_filter[position] = 1
    return bloom_filter


def normalize_sex(value: object) -> str:
    normalized = str(value).strip().casefold() if pd.notna(value) else ""
    if normalized in {"m", "male", "man"}:
        return "m"
    if normalized in {"f", "v", "female", "vrouw", "woman"}:
        return "f"
    return ""


def compute_age(dob: object, ref_date: object) -> int | None:
    if pd.isna(dob) or pd.isna(ref_date):
        return None
    age = ref_date.year - dob.year
    if (ref_date.month, ref_date.day) < (dob.month, dob.day):
        age -= 1
    minimum, maximum = FEATURE_CONFIG["age"]["validRange"]
    return age if minimum <= age <= maximum else None


def age_neighbor_values(age: object) -> list[str]:
    if age is None or age == "":
        return []
    try:
        parsed = int(age)
    except (TypeError, ValueError):
        return []
    minimum, maximum = FEATURE_CONFIG["age"]["validRange"]
    if not minimum <= parsed <= maximum:
        return []
    window = int(FEATURE_CONFIG["age"].get("neighborWindow", 0))
    return [str(value) for value in range(max(minimum, parsed - window), min(maximum, parsed + window) + 1)]


def icpc_to_body(code: object) -> str:
    if pd.isna(code) or not str(code).strip():
        return ""
    return ICPC_BODY_MAP.get(str(code).strip()[0].upper(), "")


def normalize_urgency(value: object) -> str:
    normalized = str(value).strip().casefold() if pd.notna(value) else ""
    return URGENCY_NORM.get(normalized, "")


def extract_hour(timestamp: object) -> str:
    if pd.isna(timestamp):
        return ""
    text = str(timestamp).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%H:%M:%S"):
        try:
            return str(datetime.strptime(text, fmt).hour)
        except ValueError:
            continue
    return ""


def _require_columns(frame: pd.DataFrame, required: set[str], source: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{source} input is missing required columns: {missing}")


class Party:
    """Normalized local records and keyed filters for one source holder."""

    def __init__(self, name: str, *, age_block_window: int):
        self.name = name
        self.age_block_window = age_block_window
        self.records: list[dict[str, object]] = []
        self.bloom_filters: list[bitarray] = []
        self.block_keys: list[tuple[str, str]] = []
        self.internal_ids: list[object] = []
        self.ages: list[int | None] = []
        self.age_block_tokens: list[set[str]] = []

    def encode_all(self, secret: str) -> None:
        self.bloom_filters = [encode_record_to_bf(record, secret) for record in self.records]
        self.age_block_tokens = []
        minimum, maximum = FEATURE_CONFIG["age"]["validRange"]
        for age in self.ages:
            if age is None:
                self.age_block_tokens.append(set())
                continue
            values = range(
                max(minimum, age - self.age_block_window),
                min(maximum, age + self.age_block_window) + 1,
            )
            self.age_block_tokens.append({_age_block_token(value, secret) for value in values})


def load_icare(path: Path) -> Party:
    party = Party("iCARE", age_block_window=int(AGE_BLOCK_WINDOWS["iCARE"]))
    frame = pd.read_csv(path)
    _require_columns(
        frame,
        {"Geboortedag", "Datum contact", "Geslacht", "Klacht", "Diagnose", "Urgentie", "Tijdstip contact"},
        "iCARE",
    )
    frame["_dob"] = pd.to_datetime(frame["Geboortedag"], errors="coerce")
    frame["_contact_date"] = pd.to_datetime(frame["Datum contact"], errors="coerce")

    for index, row in frame.iterrows():
        sex = normalize_sex(row["Geslacht"])
        contact = row["_contact_date"]
        date_text = contact.strftime("%Y-%m-%d") if pd.notna(contact) else ""
        age = compute_age(row["_dob"], contact)
        body = sorted(
            {
                value
                for value in (
                    icpc_to_body(row.get("Klacht")),
                    icpc_to_body(row.get("Diagnose")),
                )
                if value
            }
        )
        party.records.append(
            {
                "age": age_neighbor_values(age),
                "body_area": body,
                "urgency": normalize_urgency(row.get("Urgentie")),
                "hour": extract_hour(row.get("Tijdstip contact")),
            }
        )
        party.block_keys.append((date_text, sex))
        party.internal_ids.append(index)
        party.ages.append(age)
    return party


def load_mindd(path: Path) -> Party:
    party = Party("MINDD", age_block_window=int(AGE_BLOCK_WINDOWS["MINDD"]))
    frame = pd.read_csv(path)
    _require_columns(
        frame,
        {"Id", "Start.1", "Start.2", "Gender", "Age", "BodyAreaTitle", "AdviceUrgence"},
        "MINDD",
    )

    for index, row in frame.iterrows():
        sex = normalize_sex(row["Gender"])
        parsed_date = pd.to_datetime(row["Start.1"], errors="coerce")
        date_text = parsed_date.strftime("%Y-%m-%d") if pd.notna(parsed_date) else ""
        try:
            age = int(row["Age"]) if pd.notna(row["Age"]) else None
        except (TypeError, ValueError, OverflowError):
            age = None
        if not age_neighbor_values(age):
            age = None
        body = str(row.get("BodyAreaTitle", "")).strip() if pd.notna(row.get("BodyAreaTitle")) else ""
        party.records.append(
            {
                "age": age_neighbor_values(age),
                "body_area": body,
                "urgency": normalize_urgency(row.get("AdviceUrgence")),
                "hour": extract_hour(row.get("Start.2")),
            }
        )
        party.block_keys.append((date_text, sex))
        party.internal_ids.append(index)
        party.ages.append(age)
    return party


def generate_shares(bloom_filter: bitarray) -> tuple[bitarray, bitarray]:
    """Split a filter into two XOR shares; either share alone is uniform."""
    length = len(bloom_filter)
    share_one = bitarray()
    share_one.frombytes(secrets.token_bytes((length + 7) // 8))
    share_one = share_one[:length]
    return share_one, bloom_filter ^ share_one


def reconstruct_from_shares(share_one: bitarray, share_two: bitarray) -> bitarray:
    if len(share_one) != len(share_two):
        raise ValueError("XOR shares must have equal lengths")
    return share_one ^ share_two


def dice_coefficient(first: bitarray, second: bitarray) -> float:
    """Plaintext reference Dice computation on two equal-length filters."""
    if len(first) != len(second):
        raise ValueError("Bloom filters must have equal lengths")
    denominator = first.count(1) + second.count(1)
    if denominator == 0:
        return 0.0
    return 2.0 * (first & second).count(1) / denominator


def trusted_csp_dice_from_shares(
    share_a_one: bitarray,
    share_a_two: bitarray,
    share_b_one: bitarray,
    share_b_two: bitarray,
) -> float:
    """Reconstruct both filters at the trusted CSP and compute plaintext Dice."""
    first = reconstruct_from_shares(share_a_one, share_a_two)
    second = reconstruct_from_shares(share_b_one, share_b_two)
    return dice_coefficient(first, second)


def dice_coefficient_from_shares(
    share_a_one: bitarray,
    share_a_two: bitarray,
    share_b_one: bitarray,
    share_b_two: bitarray,
) -> float:
    """Backward-compatible name; this operation is explicitly trusted-CSP."""
    warnings.warn(
        "dice_coefficient_from_shares reconstructs filters at a trusted CSP; "
        "use trusted_csp_dice_from_shares for explicit semantics.",
        DeprecationWarning,
        stacklevel=2,
    )
    return trusted_csp_dice_from_shares(
        share_a_one, share_a_two, share_b_one, share_b_two
    )


def build_block_index(party: Party) -> dict[tuple[str, str], list[int]]:
    blocks: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, key in enumerate(party.block_keys):
        if key[0] and key[1]:
            blocks[key].append(index)
    return blocks


def iter_blocked_pairs(party_a: Party, party_b: Party) -> Iterator[tuple[int, int]]:
    blocks_a = build_block_index(party_a)
    blocks_b = build_block_index(party_b)
    for key in sorted(set(blocks_a) & set(blocks_b)):
        for index_a in blocks_a[key]:
            for index_b in blocks_b[key]:
                yield index_a, index_b


def collect_trusted_csp_scores(
    party_a: Party, party_b: Party
) -> tuple[list[tuple[int, int, float]], dict[str, int]]:
    """Return all blocked-pair scores produced after CSP reconstruction."""
    if len(party_a.bloom_filters) != len(party_a.records) or len(party_b.bloom_filters) != len(party_b.records):
        raise ValueError("Both parties must encode all records before comparison")
    if len(party_a.age_block_tokens) != len(party_a.records) or len(party_b.age_block_tokens) != len(party_b.records):
        raise ValueError("Both parties must derive age blocking tokens before comparison")

    shares_a = [generate_shares(value) for value in party_a.bloom_filters]
    shares_b = [generate_shares(value) for value in party_b.bloom_filters]
    scores: list[tuple[int, int, float]] = []
    date_sex_pairs = 0
    missing_age_pairs = 0
    age_ineligible_pairs = 0
    for index_a, index_b in iter_blocked_pairs(party_a, party_b):
        date_sex_pairs += 1
        tokens_a = party_a.age_block_tokens[index_a]
        tokens_b = party_b.age_block_tokens[index_b]
        if not tokens_a or not tokens_b:
            missing_age_pairs += 1
            continue
        if tokens_a.isdisjoint(tokens_b):
            age_ineligible_pairs += 1
            continue
        score = trusted_csp_dice_from_shares(
            shares_a[index_a][0],
            shares_a[index_a][1],
            shares_b[index_b][0],
            shares_b[index_b][1],
        )
        scores.append((index_a, index_b, score))

    common_blocks = len(set(build_block_index(party_a)) & set(build_block_index(party_b)))
    return scores, {
        "comparisons": len(scores),
        "date_sex_pairs": date_sex_pairs,
        "missing_age_pairs": missing_age_pairs,
        "age_ineligible_pairs": age_ineligible_pairs,
        "common_blocks": common_blocks,
        "filters_shared": len(shares_a) + len(shares_b),
    }


def trusted_csp_link(
    party_a: Party,
    party_b: Party,
    threshold: float,
    output_key: str,
) -> tuple[list[dict[str, object]], int]:
    """Return pseudonymous candidate pairs at or above a Dice threshold."""
    scores, statistics = collect_trusted_csp_scores(party_a, party_b)
    candidates = []
    for index_a, index_b, score in scores:
        if score < threshold:
            continue
        candidates.append(
            {
                "icare_id": pseudonymize_record_id(
                    "icare", party_a.internal_ids[index_a], output_key
                ),
                "mindd_id": pseudonymize_record_id(
                    "mindd", party_b.internal_ids[index_b], output_key
                ),
                "dice_score": round(score, 4),
            }
        )
    candidates.sort(key=lambda row: (-float(row["dice_score"]), str(row["icare_id"]), str(row["mindd_id"])))
    return candidates, statistics["comparisons"]


def mpc_link(
    party_a: Party,
    party_b: Party,
    threshold: float,
    output_key: str,
) -> tuple[list[dict[str, object]], int]:
    """Deprecated compatibility wrapper for the former misleading function name."""
    warnings.warn(
        "mpc_link is not MPC; use trusted_csp_link.",
        DeprecationWarning,
        stacklevel=2,
    )
    return trusted_csp_link(party_a, party_b, threshold, output_key)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_output(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else SCRIPT_DIR / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trusted-CSP keyed Bloom-filter linkage between iCARE and MINDD"
    )
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--env-file", default=str(SCRIPT_DIR / ".env"))
    parser.add_argument("--icare", default=str(ICARE_CSV))
    parser.add_argument("--mindd", default=str(MINDD_CSV))
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")

    load_env_file(Path(args.env_file))
    clk_secret = require_secret("PPRL_CLK_SECRET")
    output_key = require_secret("PPRL_OUTPUT_KEY")
    icare_path = Path(args.icare)
    mindd_path = Path(args.mindd)

    print("Trusted-CSP keyed Bloom-filter linkage")
    print("WARNING: the CSP reconstructs both Bloom filters; this is not MPC.")

    started = time.perf_counter()
    party_a = load_icare(icare_path)
    party_b = load_mindd(mindd_path)
    encode_started = time.perf_counter()
    party_a.encode_all(clk_secret)
    party_b.encode_all(clk_secret)
    encoding_seconds = time.perf_counter() - encode_started

    comparison_started = time.perf_counter()
    candidates, comparisons = trusted_csp_link(
        party_a, party_b, args.threshold, output_key
    )
    comparison_seconds = time.perf_counter() - comparison_started

    output_path = _resolve_output(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates, columns=["icare_id", "mindd_id", "dice_score"]).to_csv(
        output_path, index=False
    )

    densities_a = [value.count(1) / BF_LENGTH for value in party_a.bloom_filters]
    densities_b = [value.count(1) / BF_LENGTH for value in party_b.bloom_filters]
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": SCHEMA["model"],
        "security_note": "CSP reconstructs both keyed Bloom filters; not MPC confidentiality against CSP.",
        "python": platform.python_version(),
        "schema_sha256": _sha256_file(SCHEMA_PATH),
        "icare_input_sha256": _sha256_file(icare_path),
        "mindd_input_sha256": _sha256_file(mindd_path),
        "clk_key_fingerprint": secret_fingerprint(clk_secret),
        "threshold": args.threshold,
        "bloom_filter_length": BF_LENGTH,
        "hash_functions": NUM_HASH_FUNCS,
        "icare_records": len(party_a.records),
        "mindd_records": len(party_b.records),
        "comparisons": comparisons,
        "candidate_pairs": len(candidates),
        "icare_mean_density": float(np.mean(densities_a)),
        "mindd_mean_density": float(np.mean(densities_b)),
        "encoding_seconds": encoding_seconds,
        "comparison_seconds": comparison_seconds,
        "total_seconds": time.perf_counter() - started,
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Records: iCARE={len(party_a.records):,}, MINDD={len(party_b.records):,}")
    print(f"Blocked comparisons: {comparisons:,}")
    print(f"Candidate pairs at Dice >= {args.threshold:.2f}: {len(candidates):,}")
    print(f"Private output: {output_path}")
    print(f"Run manifest: {manifest_path}")


if __name__ == "__main__":
    main()
