from __future__ import annotations

import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opf.__main__ import parse_args


HAS_TIKTOKEN = importlib.util.find_spec("tiktoken") is not None


def _nth_start(text: str, needle: str, occurrence: int) -> int:
    """Return the 0-based start index for the Nth occurrence of `needle`."""
    if occurrence <= 0:
        raise ValueError("occurrence must be >= 1")
    cursor = 0
    for _ in range(occurrence):
        idx = text.find(needle, cursor)
        if idx < 0:
            raise ValueError(f"Could not find occurrence {occurrence} of {needle!r}")
        cursor = idx + len(needle)
    return idx


def _span_for(
    text: str,
    *,
    label: str,
    surface: str,
    occurrence: int,
    placeholder: str,
) -> SimpleNamespace:
    """Build one detected span from text and an Nth-occurrence selector."""
    start = _nth_start(text, surface, occurrence)
    return SimpleNamespace(
        label=label,
        start=start,
        end=start + len(surface),
        text=surface,
        placeholder=placeholder,
    )


@unittest.skipUnless(HAS_TIKTOKEN, "tiktoken is required for OPF runtime imports")
class PlaceholderSchemeTests(unittest.TestCase):
    def _redact_with_prediction(
        self,
        *,
        text: str,
        spans: tuple[SimpleNamespace, ...],
        placeholder_scheme: str = "label",
        output_mode: str = "typed",
    ):
        """Run redact with a mocked prediction path for deterministic behavior."""
        from opf._api import OPF, RedactionResult

        prediction = SimpleNamespace(text=text, spans=spans, decoded_mismatch=False)
        runtime = SimpleNamespace(output_mode=output_mode)
        with (
            patch("opf._api.resolve_checkpoint_path", return_value="/tmp/mock-checkpoint"),
            patch.object(OPF, "get_prediction_components", return_value=(runtime, None)),
            patch("opf._api.predict_text", return_value=prediction),
        ):
            redactor = OPF(
                model="/tmp/mock-checkpoint",
                device="cpu",
                output_mode=output_mode,
                placeholder_scheme=placeholder_scheme,
            )
            result = redactor.redact(text)
        self.assertIsInstance(result, RedactionResult)
        return result

    def test_label_scheme_keeps_current_placeholders(self) -> None:
        text = (
            "Alice Jones was born on 1990-01-02. "
            "Her email is alice@example.com. Bob called Alice and Alice replied."
        )
        spans = (
            _span_for(
                text,
                label="private_person",
                surface="Alice Jones",
                occurrence=1,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_date",
                surface="1990-01-02",
                occurrence=1,
                placeholder="<PRIVATE_DATE>",
            ),
            _span_for(
                text,
                label="private_email",
                surface="alice@example.com",
                occurrence=1,
                placeholder="<PRIVATE_EMAIL>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Bob",
                occurrence=1,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Alice",
                occurrence=2,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Alice",
                occurrence=3,
                placeholder="<PRIVATE_PERSON>",
            ),
        )

        result = self._redact_with_prediction(text=text, spans=spans)

        self.assertEqual(
            result.redacted_text,
            "<PRIVATE_PERSON> was born on <PRIVATE_DATE>. "
            "Her email is <PRIVATE_EMAIL>. <PRIVATE_PERSON> called <PRIVATE_PERSON> "
            "and <PRIVATE_PERSON> replied.",
        )
        self.assertEqual(
            [span.placeholder for span in result.detected_spans],
            [span.placeholder for span in spans],
        )

    def test_indexed_scheme_reuses_same_surface_form(self) -> None:
        text = "Alice called Bob. Alice called Alice."
        spans = (
            _span_for(
                text,
                label="private_person",
                surface="Alice",
                occurrence=1,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Bob",
                occurrence=1,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Alice",
                occurrence=2,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Alice",
                occurrence=3,
                placeholder="<PRIVATE_PERSON>",
            ),
        )

        result = self._redact_with_prediction(
            text=text,
            spans=spans,
            placeholder_scheme="indexed",
        )

        self.assertEqual(
            result.redacted_text,
            "<PRIVATE_PERSON_1> called <PRIVATE_PERSON_2>. "
            "<PRIVATE_PERSON_1> called <PRIVATE_PERSON_1>.",
        )
        self.assertEqual(
            [span.placeholder for span in result.detected_spans],
            [
                "<PRIVATE_PERSON_1>",
                "<PRIVATE_PERSON_2>",
                "<PRIVATE_PERSON_1>",
                "<PRIVATE_PERSON_1>",
            ],
        )

    def test_indexed_scheme_uses_per_label_namespaces(self) -> None:
        text = (
            "Alice emailed alice@example.com. Bob emailed bob@example.com. "
            "Alice replied."
        )
        spans = (
            _span_for(
                text,
                label="private_person",
                surface="Alice",
                occurrence=1,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_email",
                surface="alice@example.com",
                occurrence=1,
                placeholder="<PRIVATE_EMAIL>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Bob",
                occurrence=1,
                placeholder="<PRIVATE_PERSON>",
            ),
            _span_for(
                text,
                label="private_email",
                surface="bob@example.com",
                occurrence=1,
                placeholder="<PRIVATE_EMAIL>",
            ),
            _span_for(
                text,
                label="private_person",
                surface="Alice",
                occurrence=2,
                placeholder="<PRIVATE_PERSON>",
            ),
        )

        result = self._redact_with_prediction(
            text=text,
            spans=spans,
            placeholder_scheme="indexed",
        )

        self.assertEqual(
            [span.placeholder for span in result.detected_spans],
            [
                "<PRIVATE_PERSON_1>",
                "<PRIVATE_EMAIL_1>",
                "<PRIVATE_PERSON_2>",
                "<PRIVATE_EMAIL_2>",
                "<PRIVATE_PERSON_1>",
            ],
        )
        self.assertEqual(
            result.summary["by_label"],
            {
                "private_email": 2,
                "private_person": 3,
            },
        )

    def test_redacted_output_mode_with_indexed_scheme(self) -> None:
        text = "Alice called Bob. Alice replied."
        spans = (
            _span_for(
                text,
                label="redacted",
                surface="Alice",
                occurrence=1,
                placeholder="<REDACTED>",
            ),
            _span_for(
                text,
                label="redacted",
                surface="Bob",
                occurrence=1,
                placeholder="<REDACTED>",
            ),
            _span_for(
                text,
                label="redacted",
                surface="Alice",
                occurrence=2,
                placeholder="<REDACTED>",
            ),
        )

        result = self._redact_with_prediction(
            text=text,
            spans=spans,
            output_mode="redacted",
            placeholder_scheme="indexed",
        )

        self.assertEqual(
            result.redacted_text,
            "<REDACTED_1> called <REDACTED_2>. <REDACTED_1> replied.",
        )
        self.assertEqual(result.summary["by_label"], {"redacted": 3})

    def test_build_redactor_from_args_threads_placeholder_scheme(self) -> None:
        from opf._cli.render import build_redactor_from_args

        args = parse_args(["--placeholder-scheme", "indexed", "Alice"])
        with patch("opf._api.resolve_checkpoint_path", return_value="/tmp/mock-checkpoint"):
            redactor = build_redactor_from_args(args, output_text_only=True)
        self.assertEqual(redactor._placeholder_scheme, "indexed")

    def test_api_rejects_invalid_placeholder_scheme(self) -> None:
        from opf._api import OPF

        with patch("opf._api.resolve_checkpoint_path", return_value="/tmp/mock-checkpoint"):
            with self.assertRaises(ValueError):
                OPF(model="/tmp/mock-checkpoint", placeholder_scheme="bogus")


class PlaceholderSchemeCliArgsTests(unittest.TestCase):
    def test_cli_rejects_invalid_placeholder_scheme(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--placeholder-scheme", "bogus", "Alice"])


if __name__ == "__main__":
    unittest.main()
