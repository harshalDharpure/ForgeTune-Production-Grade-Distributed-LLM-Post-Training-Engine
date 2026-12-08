import unittest
from forgetune.synthetic.generate import generate

class SyntheticTests(unittest.TestCase):
    def test_deduplicates_and_marks_unreviewed(self):
        def teacher(prompt, limit):
            return 'What is attention?' if prompt.startswith('Write') else 'A learned weighted combination.'
        rows = generate(['transformers'], teacher, candidates=2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['review_status'], 'unreviewed')
        self.assertFalse(rows[0]['verified_correct'])
        with self.assertRaises(ValueError):
            generate(['x'], teacher, candidates=0)
