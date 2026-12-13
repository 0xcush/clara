"""The agent harness's one network call: a JSON POST to a model endpoint (the `openai` backend).

Kept apart from the loop, scoring and report, which read only local files (tests/test_fetch.py enforces it).
"""

import ipaddress
import json
import urllib.request
from urllib.parse import urlsplit


def is_local(url: str) -> bool:
    """Loopback only: `localhost` or a loopback address; `localhost.example.com` is remote."""
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def post_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
