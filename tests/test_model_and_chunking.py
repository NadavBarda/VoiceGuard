"""Tests for WindowScamClassifier save/load and chunked MILScamDetector parity."""

from pathlib import Path

import torch
from transformers import DebertaV2Config

from scam_mil.model.mil_model import MILScamDetector, WindowScamClassifier
from scam_mil.model.pooling import LogSumExpPooling


def _tiny_config() -> DebertaV2Config:
    return DebertaV2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )


def test_chunked_vs_unchunked_forward_and_backward_parity():
    torch.manual_seed(0)
    cfg = _tiny_config()
    base = WindowScamClassifier.from_hf_config(cfg, dropout=0.0)
    base.eval()

    det_unchunked = MILScamDetector(base, LogSumExpPooling(3.0), max_windows_per_chunk=100)
    det_chunked = MILScamDetector(base, LogSumExpPooling(3.0), max_windows_per_chunk=3)

    input_ids = torch.randint(1, 200, (11, 16))
    attention_mask = torch.ones((11, 16), dtype=torch.long)
    bag_lengths = torch.tensor([5, 6])

    out_full = det_unchunked(input_ids, attention_mask, bag_lengths)
    out_chunk = det_chunked(input_ids, attention_mask, bag_lengths)

    assert torch.allclose(out_full.flat_window_logits, out_chunk.flat_window_logits, atol=1e-5)
    assert torch.allclose(out_full.bag_logits, out_chunk.bag_logits, atol=1e-5)

    # Verify gradient equivalence across chunking boundary.
    det_unchunked.zero_grad()
    out_full.bag_logits.sum().backward()
    grads_full = [p.grad.detach().clone() for p in base.parameters() if p.grad is not None]

    det_chunked.zero_grad()
    out_chunk2 = det_chunked(input_ids, attention_mask, bag_lengths)
    out_chunk2.bag_logits.sum().backward()
    grads_chunk = [p.grad.detach().clone() for p in base.parameters() if p.grad is not None]

    for gf, gc in zip(grads_full, grads_chunk):
        assert torch.allclose(gf, gc, atol=1e-5)


def test_standalone_window_classifier_save_and_load_roundtrip(tmp_path: Path):
    torch.manual_seed(7)
    model = WindowScamClassifier.from_hf_config(_tiny_config(), dropout=0.0)
    model.eval()

    input_ids = torch.randint(1, 200, (4, 12))
    attention_mask = torch.ones((4, 12), dtype=torch.long)
    expected = model(input_ids, attention_mask)

    ckpt_dir = tmp_path / "standalone_ckpt"
    model.save_pretrained(ckpt_dir, metadata={"window_size": 50, "stride": 20})
    loaded, _, meta = WindowScamClassifier.load_pretrained(ckpt_dir)
    loaded.eval()

    actual = loaded(input_ids, attention_mask)
    assert torch.allclose(expected, actual, atol=1e-6)
    assert meta["window_size"] == 50
    assert meta["stride"] == 20


def test_single_file_weights_safetensors_and_pt_roundtrip(tmp_path: Path):
    torch.manual_seed(19)
    model = WindowScamClassifier.from_hf_config(_tiny_config(), dropout=0.0)
    model.eval()
    input_ids = torch.randint(1, 200, (3, 10))
    attention_mask = torch.ones((3, 10), dtype=torch.long)
    expected = model(input_ids, attention_mask)

    for ext in (".safetensors", ".pt"):
        out_file = tmp_path / f"weights{ext}"
        model.save_single_file(out_file, metadata={"window_size": 35, "stride": 14}, save_dtype=torch.float32)
        reloaded, meta = WindowScamClassifier.load_single_file(out_file)
        reloaded.eval()
        actual = reloaded(input_ids, attention_mask)
        assert torch.allclose(expected, actual, atol=1e-6)
        assert meta["window_size"] == 35
        assert meta["stride"] == 14
