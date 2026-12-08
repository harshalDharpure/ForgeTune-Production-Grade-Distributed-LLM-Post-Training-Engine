import json
import tempfile
import unittest
from pathlib import Path
from forgetune.data.minhash import shingles, signature, similar_pairs
from forgetune.data.pipeline import prepare

class MinHashTests(unittest.TestCase):
    def test_similarity_and_determinism(self):
        a = "one two three four five six seven eight nine ten"
        b = "one two three four five six seven eight nine eleven"
        self.assertEqual(signature(shingles(a)), signature(shingles(a)))
        self.assertEqual(len(list(similar_pairs([a, b], .7))), 1)
        self.assertEqual(list(similar_pairs([a, 'completely unrelated words here'], .7)), [])

    def test_filter_connects_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = {"source": "original", "license": "CC0"}
            rows = [{**base, "text": "one two three four five six seven eight nine ten", "group_id": "a"},
                    {**base, "text": "one two three four five six seven eight nine eleven", "group_id": "b"},
                    {**base, "text": "distinct record for group a", "group_id": "a"},
                    {**base, "text": "distinct record for group b", "group_id": "b"}]
            source = root / 'source'
            source.write_text('\n'.join(json.dumps(x) for x in rows), encoding='utf-8')
            manifest = prepare(source, root / 'data', near_threshold=.7)
            self.assertEqual(manifest['rejected']['near duplicate'], 1)
            self.assertEqual(sorted(manifest['counts'].values()), [0, 0, 3])
