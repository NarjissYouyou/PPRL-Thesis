#!/usr/bin/env python3
import sys
import pandas as pd
import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from pprl_config import load_env_file, require_secret

load_env_file(PROJECT_ROOT / ".env")

BASE = "http://localhost:8081"
APIKEY = require_secret("ICARE_MAINZELLISTE_API_KEY", minimum_length=16)
APIVER = "2.2"

HEADERS = {
    "mainzellisteApiKey": APIKEY,
    "mainzellisteApiVersion": APIVER,
    "Accept": "application/json",
}

CSV_PATH = Path(__file__).with_name("iCARE_TNHT_Mar_MP.csv")


def _raise_with_body(r: requests.Response):
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        body = ""
        try:
            body = r.text
        except Exception:
            pass
        raise requests.HTTPError(f"{e} | response body: {body}") from None


def create_session() -> str:
    r = requests.post(f"{BASE}/sessions", headers=HEADERS)
    _raise_with_body(r)

    if "Location" in r.headers and r.headers["Location"]:
        loc = r.headers["Location"]
        return loc if loc.startswith("http") else f"{BASE}{loc}"

    j = r.json()
    if "uri" in j:
        return j["uri"]
    if "sessionId" in j:
        return f"{BASE}/sessions/{j['sessionId']}"
    raise RuntimeError(f"Unexpected /sessions response: headers={dict(r.headers)} json={j}")


def create_addpatient_token(session_url: str, allowed_uses: int = 100000) -> str:
    r = requests.post(
        f"{session_url.rstrip('/')}/tokens",
        headers={**HEADERS, "Content-Type": "application/json"},
        json={
            "type": "addPatient",
            "allowedUses": str(allowed_uses),
            "data": {"idtypes": ["pid"]},
        },
    )
    _raise_with_body(r)

    loc = r.headers.get("Location", "")
    if loc:
        token_url = loc if loc.startswith("http") else f"{BASE}{loc}"
        return token_url.rstrip("/").split("/")[-1]

    j = r.json() if r.content else {}
    return j.get("tokenId") or j.get("id") or j.get("token") or ""


def map_sex(v) -> str:
    v = "" if pd.isna(v) else str(v).strip().lower()
    if v in ("m", "male", "man"):
        return "m"
    if v in ("f", "v", "female", "vrouw", "woman"):
        return "f"
    if v in ("o", "other"):
        return "o"
    if v in ("u", "unknown"):
        return "u"
    return "x"


def _payload_for_row(row_idx: int, dob: pd.Timestamp, sex: str, sureness: bool):
    ext_id = f"icare_row_{row_idx}"

    return {
        "fields": {
            "vorname": "UNKNOWN",
            "nachname": ext_id,
            "geburtstag": f"{int(dob.day):02d}",
            "geburtsmonat": f"{int(dob.month):02d}",
            "geburtsjahr": f"{int(dob.year):04d}",
            "geschlecht": sex,
        },
        "ids": {"extid": ext_id},
        "edcExtId": ext_id,
        "sureness": bool(sureness),
        "ignoreInvalidIDAT": False,
    }


def add_patient(token_id: str, row_idx: int, dob: pd.Timestamp, sex: str):
    """
    First try with sureness=false (safe).
    If Mainzelliste returns 409 "ambiguous", retry with sureness=true (force/tentative).
    """
    url = f"{BASE}/patients"
    params = {"tokenId": token_id}

    # attempt 1: sureness=false
    payload = _payload_for_row(row_idx, dob, sex, sureness=False)
    r = requests.post(url, params=params, headers={**HEADERS, "Content-Type": "application/json"}, json=payload)

    if r.status_code == 409:
        try:
            j = r.json()
        except Exception:
            j = None

        msg = (j or {}).get("message", "")
        if "resubmit with sureness=true" in msg or "sureness" in msg:
            # attempt 2: sureness=true
            payload2 = _payload_for_row(row_idx, dob, sex, sureness=True)
            r2 = requests.post(url, params=params, headers={**HEADERS, "Content-Type": "application/json"}, json=payload2)
            _raise_with_body(r2)
            return ("forced", r2.json() if r2.content else {})
        else:
            _raise_with_body(r)  # other 409
    else:
        _raise_with_body(r)
        return ("ok", r.json() if r.content else {})


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    dob_col = "Geboortedag"
    sex_col = "Geslacht"

    if dob_col not in df.columns:
        raise KeyError(f"CSV missing required column '{dob_col}'. Columns are: {list(df.columns)}")

    df[dob_col] = pd.to_datetime(df[dob_col], errors="coerce")

    session_url = create_session()
    token_id = create_addpatient_token(session_url)
    if not token_id:
        raise RuntimeError("Failed to create tokenId (empty). Check /sessions/{id}/tokens response.")

    ok = 0
    forced = 0
    failed = 0

    for i, row in df.iterrows():
        dob = row[dob_col]
        if pd.isna(dob):
            continue

        sex = map_sex(row.get(sex_col, ""))

        try:
            status, _ = add_patient(token_id, i, dob, sex)
            if status == "ok":
                ok += 1
            else:
                forced += 1
        except Exception as e:
            failed += 1
            print(f"failed row {i} ext_id=icare_row_{i} -> {e}")

    print(f"import done: ok={ok}, forced={forced}, failed={failed}")


if __name__ == "__main__":
    main()
