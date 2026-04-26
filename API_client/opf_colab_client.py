# %% [markdown]
# # OPF API Client from Google Colab
#
# This notebook-style script joins the current Colab runtime to your Tailscale
# Tailnet and calls the OpenAI Privacy Filter API through that private network.
#
# Set these values in Colab Secrets or environment variables:
#
# - `TS_AUTHKEY`: Tailscale auth key for this Colab client node.
# - `OPF_API_KEY`: API key configured on the OPF API server.
# - `OPF_API_BASE_URL`: for example `https://opf-api.<tailnet-name>.ts.net`.

# %%
import json
import os
import subprocess
import time
from typing import Any

import requests


# %% [markdown]
# ## Install Tailscale and requests

# %%
def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(command))
    return subprocess.run(command, check=check, text=True)


run(["apt-get", "update"])
run(["apt-get", "install", "-y", "curl", "gnupg"])
run(["bash", "-lc", "curl -fsSL https://tailscale.com/install.sh | sh"])
run(["python", "-m", "pip", "install", "-q", "requests[socks]"])


# %% [markdown]
# ## Load Colab Secrets or environment variables

# %%
def get_secret(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        from google.colab import userdata  # type: ignore

        value = userdata.get(name)
    except Exception:
        value = None
    if not value:
        raise RuntimeError(f"Missing required secret or environment variable: {name}")
    os.environ[name] = value
    return value


TS_AUTHKEY = get_secret("TS_AUTHKEY")
OPF_API_KEY = get_secret("OPF_API_KEY")
OPF_API_BASE_URL = get_secret("OPF_API_BASE_URL").rstrip("/")


# %% [markdown]
# ## Join the Tailnet

# %%
tailscaled = subprocess.Popen(
    ["tailscaled", "--tun=userspace-networking", "--socks5-server=localhost:1055"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
time.sleep(3)

run(
    [
        "tailscale",
        "up",
        "--authkey",
        TS_AUTHKEY,
        "--hostname",
        "opf-colab-client",
    ]
)
run(["tailscale", "status"], check=False)


# %% [markdown]
# ## API helper functions

# %%
HEADERS = {
    "X-API-Key": OPF_API_KEY,
    "Accept": "application/json",
}
TAILSCALE_PROXIES = {
    "http": "socks5h://localhost:1055",
    "https": "socks5h://localhost:1055",
}


def print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def api_request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    response = requests.request(
        method,
        f"{OPF_API_BASE_URL}{path}",
        headers=HEADERS,
        proxies=TAILSCALE_PROXIES,
        timeout=30,
        **kwargs,
    )
    try:
        payload = response.json()
    except ValueError:
        payload = {"raw_body": response.text}
    if response.status_code >= 400:
        raise RuntimeError(
            json.dumps(
                {
                    "status_code": response.status_code,
                    "url": response.url,
                    "response": payload,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    if isinstance(payload, dict):
        return payload
    return {"data": payload}


def wait_for_job_result(
    job_id: str,
    *,
    poll_interval_seconds: float = 2.0,
    max_wait_seconds: float = 120.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + max_wait_seconds
    while time.monotonic() <= deadline:
        payload = api_request("GET", f"/v1/jobs/{job_id}/result")
        if payload.get("status") not in {"queued", "started", "deferred", "scheduled"}:
            return payload
        time.sleep(poll_interval_seconds)
    raise TimeoutError(f"Timed out waiting for job {job_id}")


# %% [markdown]
# ## Check API readiness

# %%
health = requests.get(
    f"{OPF_API_BASE_URL}/healthz",
    proxies=TAILSCALE_PROXIES,
    timeout=30,
)
try:
    health_payload = health.json()
except ValueError:
    health_payload = {"raw_body": health.text}
print_json({"status_code": health.status_code, "response": health_payload})


# %% [markdown]
# ## Synchronous text redaction

# %%
redact_payload = {
    "text": "Alice was born on 1990-01-02 and emailed alice@example.com.",
    "output_mode": "typed",
    "decode_mode": "viterbi",
    "wait_timeout_seconds": 5,
}

redact_result = api_request("POST", "/v1/redact/text", json=redact_payload)
print_json(redact_result)


# %% [markdown]
# ## Asynchronous text job

# %%
job_payload = {
    "text": "Call Bob at +1-415-555-0100 or email bob@example.com.",
    "output_mode": "typed",
    "decode_mode": "viterbi",
}

job = api_request("POST", "/v1/jobs/text", json=job_payload)
print_json(job)

job_result = wait_for_job_result(job["job_id"])
print_json(job_result)
