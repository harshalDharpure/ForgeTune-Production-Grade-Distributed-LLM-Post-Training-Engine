import json
import tempfile
import unittest
from pathlib import Path
from forgetune.data.pipeline import prepare, verify


class DataTests(unittest.TestCase):
    def test_group_split_dedup_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"prompt": f"question {i}", "completion": "answer", "group_id": "family", "source": "original", "license": "CC0-1.0"} for i in range(10)]
            rows += [rows[0], {"text": "bad@example.com", "source": "x", "license": "x"}]
            source = root / "source.jsonl"
            source.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
            manifest = prepare(source, root / "out")
            self.assertEqual(sum(manifest["counts"].values()), 10)
            self.assertEqual(sum(n > 0 for n in manifest["counts"].values()), 1)
            self.assertEqual(manifest["rejected"]["exact duplicate"], 1)
            self.assertEqual(verify(root / "out"), manifest)
            (root / "out" / "train.jsonl").write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify(root / "out")

    def test_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input"
            source.write_text(json.dumps({"text": "hello", "source": "self", "license": "CC0"}), encoding="utf-8")
            self.assertEqual(prepare(source, root / "a"), prepare(source, root / "b"))

if __name__ == "__main__":
    unittest.main()

class ConnectedGroupTests(unittest.TestCase):
    def test_duplicate_links_groups(self):
        from forgetune.data.pipeline import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = {"source": "original", "license": "CC0"}
            rows = [{**common, "text": "shared", "group_id": "a"},
                    {**common, "text": "shared", "group_id": "b"},
                    {**common, "text": "different a", "group_id": "a"},
                    {**common, "text": "different b", "group_id": "b"}]
            source = root / "source"
            source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            result = prepare(source, root / "out")
            self.assertEqual(sorted(result["counts"].values()), [0, 0, 3])
