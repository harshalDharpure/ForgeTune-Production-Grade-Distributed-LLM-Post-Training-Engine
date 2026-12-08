import json
import tempfile
import unittest
from pathlib import Path
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingTests(unittest.TestCase):
    def test_train_resume_matches_uninterrupted_and_evaluates(self):
        from forgetune.data.pipeline import prepare
        from forgetune.trainers.tiny import train, evaluate, load_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "input.jsonl"
            rows = [{"prompt": f"Question {i}", "completion": f"Answer {i}", "group_id": str(i), "source": "original", "license": "CC0"} for i in range(50)]
            src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            data = root / "data"
            prepare(src, data)
            cfg = {"dataset": str(data), "output": str(root / "one"), "width": 8, "heads": 2, "max_length": 32, "steps": 2}
            train(cfg)
            full = load_checkpoint(root / "one" / "checkpoint.pt")
            cfg["output"] = str(root / "two")
            cfg["steps"] = 1
            train(cfg)
            cfg["steps"] = 2
            train(cfg, root / "two" / "checkpoint.pt")
            resumed = load_checkpoint(root / "two" / "checkpoint.pt")
            for k in full["model"]:
                self.assertTrue(torch.equal(full["model"][k], resumed["model"][k]), k)
            result = evaluate(root / "two" / "checkpoint.pt", data)
            self.assertGreater(result["tokens"], 0)
            self.assertEqual(result["checkpoint_step"], 2)
            path = root / "two" / "checkpoint.pt"
            path.write_bytes(path.read_bytes() + b"corrupt")
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_checkpoint(path)

    def test_lora_updates_and_mask(self):
        from forgetune.trainers.tiny import TinyLM, encode, collate
        from forgetune.trainers.native import accumulated_step
        row = {"prompt": "How?", "completion": "Yes"}
        ids, labels = encode(row, 64)
        self.assertEqual(labels[-1], 257)
        self.assertIn(-100, labels)
        model = TinyLM(width=8, heads=2, max_length=64, lora_rank=2)
        before = model.output.b.detach().clone()
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.01)
        accumulated_step(model, [collate([row], 64, "cpu")], opt, 1)
        self.assertFalse(torch.equal(before, model.output.b))
