#!/usr/bin/env python3
"""Small CLI client for the OPF Flask API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import requests


DEFAULT_TIMEOUT_SECONDS = 30.0


class ApiError(RuntimeError):
    """Raised when the API returns a non-success response."""

    def __init__(self, response: requests.Response) -> None:
        self.response = response
        super().__init__(f"HTTP {response.status_code} from {response.url}")


def _env_required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def _base_url() -> str:
    return _env_required("OPF_API_BASE_URL").rstrip("/")


def _headers() -> dict[str, str]:
    return {
        "X-API-Key": _env_required("OPF_API_KEY"),
        "Accept": "application/json",
    }


def _json_response(response: requests.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        payload = {"raw_body": response.text}
    if response.status_code >= 400:
        raise ApiError(response)
    if not isinstance(payload, dict):
        return {"data": payload}
    return payload


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _print_api_error(error: ApiError) -> int:
    response = error.response
    try:
        payload: Any = response.json()
    except ValueError:
        payload = {"raw_body": response.text}
    print(
        json.dumps(
            {
                "status_code": response.status_code,
                "url": response.url,
                "response": payload,
            },
            ensure_ascii=False,
            indent=2,
        ),
        file=sys.stderr,
    )
    return 1


def _request(
    method: str,
    path: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    **kwargs: Any,
) -> dict[str, Any]:
    response = requests.request(
        method,
        f"{_base_url()}{path}",
        headers=_headers(),
        timeout=timeout_seconds,
        **kwargs,
    )
    return _json_response(response)


def _text_payload(args: argparse.Namespace, *, include_wait: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "text": args.text,
        "output_mode": args.output_mode,
        "decode_mode": args.decode_mode,
        "trim_whitespace": args.trim_whitespace,
        "discard_overlapping_predicted_spans": args.discard_overlapping_predicted_spans,
    }
    if include_wait:
        payload["wait_timeout_seconds"] = args.wait_timeout_seconds
    return {key: value for key, value in payload.items() if value is not None}


def health(args: argparse.Namespace) -> int:
    response = requests.get(
        f"{_base_url()}/healthz",
        timeout=args.timeout_seconds,
        headers={"Accept": "application/json"},
    )
    _print_json(_json_response(response))
    return 0


def redact_text(args: argparse.Namespace) -> int:
    payload = _text_payload(args, include_wait=True)
    _print_json(
        _request(
            "POST",
            "/v1/redact/text",
            json=payload,
            timeout_seconds=args.timeout_seconds,
        )
    )
    return 0


def create_text_job(args: argparse.Namespace) -> int:
    payload = _text_payload(args, include_wait=False)
    _print_json(
        _request(
            "POST",
            "/v1/jobs/text",
            json=payload,
            timeout_seconds=args.timeout_seconds,
        )
    )
    return 0


def job_status(args: argparse.Namespace) -> int:
    _print_json(
        _request(
            "GET",
            f"/v1/jobs/{args.job_id}",
            timeout_seconds=args.timeout_seconds,
        )
    )
    return 0


def job_result(args: argparse.Namespace) -> int:
    _print_json(
        _request(
            "GET",
            f"/v1/jobs/{args.job_id}/result",
            timeout_seconds=args.timeout_seconds,
        )
    )
    return 0


def wait_result(args: argparse.Namespace) -> int:
    deadline = time.monotonic() + args.max_wait_seconds
    last_payload: dict[str, Any] | None = None

    while time.monotonic() <= deadline:
        payload = _request(
            "GET",
            f"/v1/jobs/{args.job_id}/result",
            timeout_seconds=args.timeout_seconds,
        )
        last_payload = payload
        if payload.get("status") not in {"queued", "started", "deferred", "scheduled"}:
            _print_json(payload)
            return 0
        time.sleep(args.poll_interval_seconds)

    _print_json(
        {
            "error": {
                "code": "timeout",
                "message": "Timed out while waiting for the job result.",
                "details": {
                    "job_id": args.job_id,
                    "last_payload": last_payload,
                },
            }
        }
    )
    return 2


def _add_common_request_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="HTTP request timeout in seconds.",
    )


def _add_text_options(parser: argparse.ArgumentParser, *, include_wait: bool) -> None:
    parser.add_argument("text", help="Text to send to the OPF API.")
    parser.add_argument(
        "--output-mode",
        choices=["typed", "redacted"],
        default="typed",
        help="API output mode.",
    )
    parser.add_argument(
        "--decode-mode",
        choices=["viterbi", "argmax"],
        default="viterbi",
        help="Span decoding mode.",
    )
    parser.add_argument(
        "--trim-whitespace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Trim whitespace around detected spans.",
    )
    parser.add_argument(
        "--discard-overlapping-predicted-spans",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Discard overlapping predicted spans.",
    )
    if include_wait:
        parser.add_argument(
            "--wait-timeout-seconds",
            type=float,
            default=5.0,
            help="Server-side synchronous wait timeout for /v1/redact/text.",
        )
    _add_common_request_options(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Call the OpenAI Privacy Filter API. Configure OPF_API_BASE_URL and "
            "OPF_API_KEY in the environment."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    health_parser = subparsers.add_parser("health", help="Call GET /healthz.")
    _add_common_request_options(health_parser)
    health_parser.set_defaults(func=health)

    redact_parser = subparsers.add_parser(
        "redact-text",
        help="Call POST /v1/redact/text.",
    )
    _add_text_options(redact_parser, include_wait=True)
    redact_parser.set_defaults(func=redact_text)

    create_parser = subparsers.add_parser(
        "create-text-job",
        help="Call POST /v1/jobs/text.",
    )
    _add_text_options(create_parser, include_wait=False)
    create_parser.set_defaults(func=create_text_job)

    status_parser = subparsers.add_parser(
        "job-status",
        help="Call GET /v1/jobs/{job_id}.",
    )
    status_parser.add_argument("job_id")
    _add_common_request_options(status_parser)
    status_parser.set_defaults(func=job_status)

    result_parser = subparsers.add_parser(
        "job-result",
        help="Call GET /v1/jobs/{job_id}/result once.",
    )
    result_parser.add_argument("job_id")
    _add_common_request_options(result_parser)
    result_parser.set_defaults(func=job_result)

    wait_parser = subparsers.add_parser(
        "wait-result",
        help="Poll GET /v1/jobs/{job_id}/result until complete.",
    )
    wait_parser.add_argument("job_id")
    wait_parser.add_argument(
        "--poll-interval-seconds",
        type=float,
        default=2.0,
        help="Delay between result polls.",
    )
    wait_parser.add_argument(
        "--max-wait-seconds",
        type=float,
        default=120.0,
        help="Maximum time to wait for a result.",
    )
    _add_common_request_options(wait_parser)
    wait_parser.set_defaults(func=wait_result)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ApiError as exc:
        return _print_api_error(exc)
    except requests.RequestException as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
