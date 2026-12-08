import json
import tempfile
import unittest
from pathlib import Path
from forgetune.data.contamination import contamination

class ContaminationTests(unittest.TestCase):
    def test_cross_split_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, bench = root / 'train', root / 'bench'
            train.write_text(json.dumps({'text': 'one two three four five six seven eight'}) + '\n', encoding='utf-8')
            bench.write_text(json.dumps({'text': 'one two three four five six seven eight'}) + '\n', encoding='utf-8')
            report = contamination(train, bench)
            self.assertEqual(len(report['matches']), 1)
            self.assertEqual(report['matches'][0]['jaccard'], 1)
