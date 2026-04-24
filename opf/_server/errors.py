"""Structured server-side exceptions."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ServerError(Exception):
    """Structured application error with an HTTP status code."""

    code: str
    message: str
    status_code: int
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = dict(self.details)
        return payload


class AuthenticationError(ServerError):
    """API key authentication failure."""

    def __init__(self) -> None:
        super().__init__(
            code="unauthorized",
            message="A valid X-API-Key header is required.",
            status_code=401,
        )


class ValidationError(ServerError):
    """Malformed request payload."""

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(
            code="invalid_request",
            message=message,
            status_code=400,
            details={} if details is None else details,
        )


class UnsupportedMediaTypeError(ServerError):
    """Raised when a document format is not supported."""

    def __init__(self, *, filename: str) -> None:
        super().__init__(
            code="unsupported_document_type",
            message="The uploaded file type is not supported.",
            status_code=415,
            details={"filename": filename},
        )


class UnprocessableDocumentError(ServerError):
    """Raised when text cannot be extracted from a document."""

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(
            code="unprocessable_document",
            message=message,
            status_code=422,
            details={} if details is None else details,
        )


class JobNotFoundError(ServerError):
    """Raised when a job id no longer exists."""

    def __init__(self, job_id: str) -> None:
        super().__init__(
            code="job_not_found",
            message="The requested job does not exist or has expired.",
            status_code=404,
            details={"job_id": job_id},
        )
