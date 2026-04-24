#!/bin/sh
set -eu

STATE_DIR="${TS_STATE_DIR:-/var/lib/tailscale}"
TARGET="${TS_SERVE_TARGET:-http://api:8080}"

mkdir -p "${STATE_DIR}"

/usr/local/bin/tailscaled --state="${STATE_DIR}/tailscaled.state" &

until /usr/local/bin/tailscale up --authkey="${TS_AUTHKEY}" --hostname="${TS_HOSTNAME:-opf-api}"; do
  sleep 2
done

/usr/local/bin/tailscale serve --bg "${TARGET}"

wait
