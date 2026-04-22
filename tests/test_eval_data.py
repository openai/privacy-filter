import json
import tempfile
import unittest
from pathlib import Path

from opf._eval.data import iter_json_records


class IterJsonRecordsTest(unittest.TestCase):
    def test_existing_directory_loads_jsonl_files_in_sorted_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_dir = Path(tmp_dir)
            (dataset_dir / "b.jsonl").write_text(
                json.dumps({"text": "two"}) + "\n",
                encoding="utf-8",
            )
            (dataset_dir / "a.jsonl").write_text(
                json.dumps({"text": "one"}) + "\n",
                encoding="utf-8",
            )

            records = list(iter_json_records(str(dataset_dir)))

        self.assertEqual([record["text"] for record in records], ["one", "two"])


if __name__ == "__main__":
    unittest.main()
