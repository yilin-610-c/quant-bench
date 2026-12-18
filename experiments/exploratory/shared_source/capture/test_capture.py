"""Random, tiny CPU interface fixtures only. No pretrained weights or downloads."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch
from transformers import AutoModel, LlamaConfig, MPNetConfig, OPTConfig, Qwen2Config

from capture import capture_request, write_run


def tiny(config_type):
    settings = dict(vocab_size=32, hidden_size=16, num_attention_heads=2, num_hidden_layers=2,
                    max_position_embeddings=64, attn_implementation="eager")
    if config_type == Qwen2Config:
        settings.update(num_key_value_heads=2)
    if config_type == OPTConfig:
        settings.update(ffn_dim=24, word_embed_proj_dim=16)
    else:
        settings.update(intermediate_size=24)
    return AutoModel.from_config(config_type(**settings)).cpu().float().eval()


class ToyTokenizer:
    truncation_side = "right"

    def __call__(self, text, **kwargs):
        return {"input_ids": [2, 3, 4, 5, 6, 7][:kwargs["max_length"]]}


class Interfaces(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(100)

    def test_decoders(self):
        for config in (LlamaConfig, Qwen2Config, OPTConfig):
            with self.subTest(config=config.__name__):
                model = tiny(config)
                ids = [2, 3, 4, 5, 6, 7]
                records = list(capture_request(model, ids, layers=[0, 1],
                                               prefill_tokens=4, decode_steps=2))
                full = list(capture_request(model, ids, layers=[0, 1],
                                            prefill_tokens=6, decode_steps=0))
                self.assertEqual(len(records), 4)
                for i in (0, 1):
                    self.assertEqual(records[i][:3], (i, "prefill", [0, 1, 2, 3]))
                    self.assertEqual(records[i+2][:3], (i, "decode", [4, 5]))
                    a, b = records[i][-1], records[i+2][-1]
                    self.assertEqual(a["x"].shape, (4, 24))
                    self.assertEqual(b["x"].shape, (2, 24))
                    for k in a:
                        np.testing.assert_allclose(np.concatenate([a[k], b[k]]), full[i][-1][k],
                                                   rtol=1e-5, atol=1e-6)
                    if config in (LlamaConfig, Qwen2Config):
                        expected = torch.nn.functional.silu(torch.from_numpy(a["gate"])).numpy()
                        np.testing.assert_allclose(expected * a["up"], a["x"], atol=1e-7)
                    else:
                        self.assertEqual(set(a), {"x"})
                        self.assertTrue(np.all(a["x"] >= 0))
                self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()))

    def test_encoder_manifest(self):
        model = tiny(MPNetConfig)
        with TemporaryDirectory(dir=HERE) as temp:
            out = Path(temp) / "run"
            req = Path(temp) / "requests.jsonl"
            sample = dict(document_id="d", request_id="r", split="dev", text="fixture",
                          corpus_revision="dummy", row=42)
            req.write_text(json.dumps(sample), encoding="utf-8")
            args = SimpleNamespace(requests=req, output=out, model_id="fixture",
                                   revision="a"*40, layers=[1], prefill_tokens=4, decode_steps=0)
            self.assertEqual(write_run(args, model, ToyTokenizer(), "fixture"), 1)
            meta = json.loads((out / "manifest.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((meta["phase"], meta["positions"]), ("encoder", [0, 1, 2, 3]))
            self.assertEqual((meta["corpus_revision"], meta["row"]), ("dummy", 42))
            self.assertEqual(meta["token_ids"], [2, 3, 4, 5])
            self.assertNotIn("text", meta)
            with np.load(out / meta["tensor_file"], allow_pickle=False) as arrays:
                self.assertEqual(arrays.files, ["x"])
                self.assertEqual(arrays["x"].dtype, np.float32)
                self.assertEqual(arrays["x"].shape, (4, 24))
            with self.assertRaises(FileExistsError):
                write_run(args, model, ToyTokenizer(), "fixture")
            sample2 = dict(sample, split="holdout", request_id="r2")
            req.write_text(json.dumps(sample) + "\n" + json.dumps(sample2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "both splits"):
                write_run(args, model, ToyTokenizer(), "fixture")
        with self.assertRaisesRegex(ValueError, "encoder-only"):
            list(capture_request(model, [2, 3], layers=[0], prefill_tokens=1, decode_steps=1))


if __name__ == "__main__":
    unittest.main()
