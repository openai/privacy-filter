from __future__ import annotations

import os
import importlib.util
from types import SimpleNamespace
import unittest
from unittest import mock

from opf.__main__ import parse_args
from opf._cli.render import build_redactor_from_args

HAS_RUNTIME_DEPS = (
    importlib.util.find_spec("tiktoken") is not None
    and importlib.util.find_spec("torch") is not None
)


class TestConfidenceScores(unittest.TestCase):
    @unittest.skipUnless(HAS_RUNTIME_DEPS, "requires torch and tiktoken")
    def test_redaction_result_to_dict_includes_score(self) -> None:
        from opf._api import RedactionResult
        from opf._core.runtime import DetectedSpan

        result = RedactionResult(
            schema_version=1,
            summary={
                "output_mode": "typed",
                "span_count": 1,
                "by_label": {"private_person": 1},
                "decoded_mismatch": False,
            },
            text="Alice",
            detected_spans=(
                DetectedSpan(
                    label="private_person",
                    start=0,
                    end=5,
                    text="Alice",
                    placeholder="<PRIVATE_PERSON>",
                    score=0.91,
                ),
            ),
            redacted_text="<PRIVATE_PERSON>",
        )

        payload = result.to_dict()

        self.assertIn("score", payload["detected_spans"][0])
        self.assertAlmostEqual(payload["detected_spans"][0]["score"], 0.91)

    @unittest.skipUnless(HAS_RUNTIME_DEPS, "requires torch and tiktoken")
    def test_opf_redact_filters_spans_by_min_score(self) -> None:
        from opf._api import OPF, RedactionResult
        from opf._core.runtime import DetectedSpan, PredictionResult

        low_conf_span = DetectedSpan(
            label="private_person",
            start=0,
            end=5,
            text="Alice",
            placeholder="<PRIVATE_PERSON>",
            score=0.42,
        )
        prediction = PredictionResult(
            text="Alice called.",
            spans=(low_conf_span,),
            decoded_mismatch=False,
        )
        runtime = SimpleNamespace(output_mode="typed")

        with mock.patch(
            "opf._api.resolve_checkpoint_path",
            return_value="/tmp/fake-checkpoint",
        ), mock.patch.object(
            OPF,
            "get_prediction_components",
            return_value=(runtime, None),
        ), mock.patch("opf._api.predict_text", return_value=prediction):
            redactor = OPF(output_text_only=False, min_score=0.8)
            result = redactor.redact("Alice called.")

        self.assertIsInstance(result, RedactionResult)
        assert isinstance(result, RedactionResult)
        self.assertEqual(result.detected_spans, ())
        self.assertEqual(result.redacted_text, "Alice called.")
        self.assertEqual(result.summary["span_count"], 0)

    @unittest.skipUnless(HAS_RUNTIME_DEPS, "requires torch and tiktoken")
    def test_cli_min_score_filters_all_spans(self) -> None:
        from opf._api import OPF
        from opf._core.runtime import DetectedSpan, PredictionResult

        args = parse_args(["--min-score", "0.99", "Alice called."])
        low_conf_span = DetectedSpan(
            label="private_person",
            start=0,
            end=5,
            text="Alice",
            placeholder="<PRIVATE_PERSON>",
            score=0.20,
        )
        prediction = PredictionResult(
            text="Alice called.",
            spans=(low_conf_span,),
            decoded_mismatch=False,
        )
        runtime = SimpleNamespace(output_mode="typed")

        with mock.patch(
            "opf._api.resolve_checkpoint_path",
            return_value="/tmp/fake-checkpoint",
        ), mock.patch.object(
            OPF,
            "get_prediction_components",
            return_value=(runtime, None),
        ), mock.patch("opf._api.predict_text", return_value=prediction):
            redactor = build_redactor_from_args(args, output_text_only=True)
            output = redactor.redact("Alice called.")

        self.assertEqual(output, "Alice called.")

    @unittest.skipUnless(os.environ.get("OPF_E2E") == "1", "requires OPF_E2E=1")
    def test_e2e_scores_in_range(self) -> None:
        if not HAS_RUNTIME_DEPS:
            self.skipTest("requires torch and tiktoken")
        from opf._api import OPF, RedactionResult

        redactor = OPF(device="cpu")
        result = redactor.redact("Alice was born on 1990-01-02.")

        self.assertIsInstance(result, RedactionResult)
        assert isinstance(result, RedactionResult)
        for span in result.detected_spans:
            self.assertGreaterEqual(span.score, 0.0)
            self.assertLessEqual(span.score, 1.0)


if __name__ == "__main__":
    unittest.main()
