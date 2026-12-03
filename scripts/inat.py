"""Minimal, polite client for the public iNaturalist API (v1)."""
import time

import requests

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "xai-animal-attributes/0.1 (academic research project)"}
MIN_INTERVAL = 1.1  # seconds between API calls (iNat asks for <= ~1 req/s)

_last_call = 0.0
_session = requests.Session()
_session.headers.update(HEADERS)


def get(path, **params):
    global _last_call
    wait = MIN_INTERVAL - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    for attempt in range(5):
        _last_call = time.monotonic()
        try:
            r = _session.get(f"{API}/{path}", params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"iNaturalist API failed 5 times: {path}")


def download(url, dest):
    r = _session.get(url, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)
