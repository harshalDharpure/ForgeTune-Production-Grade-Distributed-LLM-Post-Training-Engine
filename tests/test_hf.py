import json
import tempfile
import unittest
from pathlib import Path
try:
    import torch
    import transformers
    import peft
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "training dependencies are not installed")
class HFTests(unittest.TestCase):
    def test_local_random_model_full_sft(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from forgetune.data.pipeline import prepare
        from forgetune.trainers.hf import train_hf
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "model"
            model = GPT2LMHeadModel(GPT2Config(vocab_size=6, n_positions=32, n_ctx=32, n_embd=8, n_layer=1, n_head=2, bos_token_id=1, eos_token_id=1, pad_token_id=0))
            model.save_pretrained(model_path)
            raw = Tokenizer(WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "User": 3, "Assistant": 4, ":": 5}, unk_token="[UNK]"))
            raw.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
            tokenizer.save_pretrained(model_path)
            data = root / "data"
            source = root / "input"
            rows = [{"prompt": f"Question {i}", "completion": f"Answer {i}", "group_id": str(i), "source": "test", "license": "CC0"} for i in range(30)]
            source.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            prepare(source, data)
            cfg = {"model": str(model_path), "revision": "main", "dataset": str(data), "output": str(root / "out"), "max_steps": 1, "method": "full", "max_length": 32}
            result = train_hf(cfg)
            self.assertIn("eval_loss", result)
            self.assertTrue((root / "out" / "final" / "model.safetensors").exists())
            cfg.update({"output": str(root / "adapter"), "method": "lora", "target_modules": ["c_attn"], "lora_rank": 2, "max_steps": 2})
            result = train_hf(cfg)
            self.assertIn("eval_loss", result)
            adapter_path = root / "adapter" / "final" / "adapter_model.safetensors"
            self.assertTrue(adapter_path.exists())
            from safetensors.torch import load_file
            adapter = load_file(str(adapter_path))
            self.assertTrue(any(torch.count_nonzero(v).item() for k, v in adapter.items() if "lora_B" in k))
            del adapter
            import gc
            gc.collect()
            train_hf(cfg, root / "adapter" / "checkpoint-1")
            state = json.loads((root / "adapter" / "checkpoint-2" / "trainer_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["global_step"], 2)
    def test_distributed_launch_fails_explicitly(self):
        from unittest.mock import patch
        from forgetune.trainers.hf import train_hf
        with patch.dict('os.environ', {'WORLD_SIZE': '2'}):
            with self.assertRaisesRegex(ValueError, 'distributed execution'):
                train_hf({})
