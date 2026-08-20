#!/usr/bin/env python3
import sys
import pandas as pd
import requests
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from pprl_config import load_env_file, require_secret

load_env_file(PROJECT_ROOT / ".env")

BASE = "http://localhost:8082"
APIKEY = require_secret("MINDD_MAINZELLISTE_API_KEY", minimum_length=16)
APIVER = "2.2"

HEADERS = {
    "mainzellisteApiKey": APIKEY,
    "mainzellisteApiVersion": APIVER,
    "Accept": "application/json",
}

CSV_PATH = Path(__file__).with_name("MINDD_TNHT_mar_MP.csv")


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

    loc = r.headers.get("Location", "")
    if loc:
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


def norm_str(v) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


def norm_int(v):
    if pd.isna(v):
        return None
    try:
        return int(float(v))
    except Exception:
        return None


def map_gender(v) -> str:
    v = norm_str(v).lower()
    if v in ("m", "male", "man"):
        return "m"
    if v in ("f", "female", "woman", "vrouw"):
        return "f"
    if v in ("o", "other"):
        return "o"
    if v in ("u", "unknown"):
        return "u"
    return "x"


def payload_for_row(row) -> dict:
    triage_id = norm_str(row.get("Id", ""))
    if not triage_id:
        triage_id = f"row_{row.name}"

    ext_id = f"triage_{triage_id}"

    start_date = norm_str(row.get("Start.1", ""))
    start_time = norm_str(row.get("Start.2", ""))
    age = norm_int(row.get("Age", None))

    return {
        "fields": {
            "session_id": triage_id,
            "device_id": norm_str(row.get("DeviceId", "")),
            "contact_date": start_date,
            "contact_time": start_time,
            "gender": map_gender(row.get("Gender", "")),
            "age": "" if age is None else str(age),
            "body_area": norm_str(row.get("BodyAreaTitle", "")),
            "triage_title": norm_str(row.get("TriageTitle", "")),
            "advice_urgence": norm_str(row.get("AdviceUrgence", "")),
        },
        "ids": {"extid": ext_id},
        "externalId": ext_id, 
        "edcExtId": ext_id,
        "sureness": False,
        "ignoreInvalidIDAT": True,
    }



def add_patient(token_id: str, payload: dict):
    url = f"{BASE}/patients"
    params = {"tokenId": token_id}
    r = requests.post(url, params=params, headers={**HEADERS, "Content-Type": "application/json"}, json=payload)
    _raise_with_body(r)
    return r.json() if r.content else {}


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    required = ["Id", "DeviceId", "Gender", "Age"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"CSV missing columns {missing}. Columns are: {list(df.columns)}")

    session_url = create_session()
    token_id = create_addpatient_token(session_url)
    if not token_id:
        raise RuntimeError("Failed to create tokenId (empty).")

    ok = 0
    failed = 0

    for _, row in df.iterrows():
        try:
            payload = payload_for_row(row)
            add_patient(token_id, payload)
            ok += 1
        except Exception as e:
            failed += 1
            print(f"failed row={row.name} id={row.get('Id','')} -> {e}")

    print(f"import done: ok={ok}, failed={failed}")


if __name__ == "__main__":
    main()
