import unittest
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch is not installed")
class MathTests(unittest.TestCase):
    def test_losses(self):
        import torch.nn.functional as F
        from forgetune.losses.core import log_softmax, softmax, causal_loss, sequence_log_probs
        torch.manual_seed(1)
        x = torch.randn(2, 4, 7) * 100
        labels = torch.tensor([[0, 1, -100, 2], [1, 2, 3, -100]])
        self.assertTrue(torch.allclose(log_softmax(x), F.log_softmax(x, -1), atol=1e-5))
        self.assertTrue(torch.allclose(softmax(x), F.softmax(x, -1), atol=1e-5))
        expected = F.cross_entropy(x[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1), ignore_index=-100)
        self.assertTrue(torch.allclose(causal_loss(x, labels), expected))
        seq, count = sequence_log_probs(x, labels)
        self.assertTrue(torch.allclose(-seq.sum() / count.sum(), expected))
        with self.assertRaises(ValueError):
            causal_loss(x, torch.full_like(labels, -100))

    def test_lora(self):
        from forgetune.adapters.lora import LoRALinear
        layer = LoRALinear(torch.nn.Linear(4, 3), 2, 4)
        torch.nn.init.normal_(layer.b)
        x = torch.randn(5, 4)
        expected = layer(x)
        layer.merge()
        self.assertTrue(torch.allclose(layer(x), expected, atol=1e-6))
        layer.unmerge()
        self.assertTrue(torch.allclose(layer(x), expected, atol=1e-6))

if __name__ == "__main__":
    unittest.main()

@unittest.skipIf(torch is None, "PyTorch is not installed")
class AccumulationTests(unittest.TestCase):
    def test_variable_length_accumulation_matches_full_batch(self):
        from types import SimpleNamespace
        from forgetune.trainers.native import accumulated_step
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(9, 5)
                self.proj = torch.nn.Linear(5, 9)
            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(logits=self.proj(self.embedding(input_ids)))
        import copy
        torch.manual_seed(5)
        a = Model()
        b = copy.deepcopy(a)
        ids = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 0]])
        labels = torch.tensor([[1, 2, 3, 4], [2, 3, -100, -100]])
        mask = torch.ones_like(ids)
        batch = {"input_ids": ids, "attention_mask": mask, "labels": labels}
        micro = [{k: v[i:i+1] for k, v in batch.items()} for i in range(2)]
        accumulated_step(a, micro, torch.optim.SGD(a.parameters(), lr=.1), 100)
        accumulated_step(b, [batch], torch.optim.SGD(b.parameters(), lr=.1), 100)
        for x, y in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.allclose(x, y, atol=1e-6))

@unittest.skipIf(torch is None, "PyTorch is not installed")
class MathEdgeTests(unittest.TestCase):
    def test_schedule_and_perplexity(self):
        import math
        from forgetune.losses.core import cosine_lr, perplexity
        self.assertEqual(cosine_lr(0, 10, 2, 1.0), 0)
        self.assertEqual(cosine_lr(2, 10, 2, 1.0), 1)
        self.assertAlmostEqual(cosine_lr(10, 10, 2, 1.0), 0)
        self.assertAlmostEqual(perplexity(2 * math.log(2), 2), 2)
        with self.assertRaises(ValueError):
            perplexity(1, 0)
    def test_extreme_logits_and_masked_sequence(self):
        from forgetune.losses.core import softmax, sequence_log_probs
        logits = torch.tensor([[[10000., -10000.], [-10000., 10000.], [1., 1.]]])
        self.assertTrue(torch.isfinite(softmax(logits)).all())
        values, counts = sequence_log_probs(logits, torch.full((1, 3), -100))
        self.assertEqual(values.item(), 0)
        self.assertEqual(counts.item(), 0)
