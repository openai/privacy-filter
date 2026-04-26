# OPF API Client Examples

This directory contains client examples for calling the OpenAI Privacy Filter API
through a Tailscale Tailnet.

The Docker Compose stack in this repository already includes a `tailscale`
service. By default it joins the Tailnet as `opf-api` and publishes the Flask API
with `tailscale serve`:

```bash
TS_HOSTNAME=opf-api
TS_SERVE_TARGET=http://api:8080
```

From a client node that has joined the same Tailnet, use either the full
Tailscale HTTPS name or your MagicDNS name as the API base URL:

```bash
export OPF_API_BASE_URL="https://opf-api.<tailnet-name>.ts.net"
# or, when MagicDNS/search domains work from the client:
export OPF_API_BASE_URL="https://opf-api"
export OPF_API_KEY="replace-with-the-server-api-key"
```

The API key is sent with the existing `X-API-Key` header.

## Normal Python Client

Install the only external dependency:

```bash
python -m pip install requests
```

Check API readiness:

```bash
python API_client/opf_api_client.py health
```

Run a synchronous text redaction request:

```bash
python API_client/opf_api_client.py redact-text \
  "Alice was born on 1990-01-02." \
  --output-mode typed \
  --decode-mode viterbi \
  --wait-timeout-seconds 5
```

Create an asynchronous text job and poll for the result:

```bash
JOB_ID="$(
  python API_client/opf_api_client.py create-text-job "Email alice@example.com" \
    | python -c 'import json,sys; print(json.load(sys.stdin)["job_id"])'
)"

python API_client/opf_api_client.py wait-result "$JOB_ID"
```

You can also inspect status and result endpoints directly:

```bash
python API_client/opf_api_client.py job-status "$JOB_ID"
python API_client/opf_api_client.py job-result "$JOB_ID"
```

## Google Colab Client

Two Colab variants are provided:

- `opf_colab_client.ipynb`: open directly in Google Colab.
- `opf_colab_client.py`: the same flow as cell-marked Python source.

Set these values in Colab Secrets or environment variables:

```text
TS_AUTHKEY       Tailscale auth key for joining the Tailnet
OPF_API_KEY      API_KEY configured on the OPF API server
OPF_API_BASE_URL https://opf-api.<tailnet-name>.ts.net
```

The Colab notebook installs Tailscale, starts `tailscaled` in userspace mode,
joins the Tailnet as `opf-colab-client`, then calls the OPF API through the
local Tailscale SOCKS proxy.

Use an ephemeral, reusable, or pre-authorized Tailscale auth key according to
your Tailnet policy. Do not hard-code auth keys or API keys in notebooks.
