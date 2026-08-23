"""SDPA backend microbenchmark: EFFICIENT_ATTENTION vs CUDNN vs FLASH on the
exact shapes windextts uses (GPT decode q=1/kv=300, prefill causal T=300,
S2Mel DiT 600, emo-cond 120), fp16+bf16, with correctness check vs fp32 math.

Findings @ RTX 3090 sm86 / torch 2.8.0+cu128 (2026-08):
  - CUDNN rejects q_len=1 decode shapes outright (both masked & unmasked)
  - CUDNN prefill -38% in fp16 but saves <1ms e2e (24 layers, once per segment)
  - FLASH needs is_causal-only masks; our additive padding/graph masks exclude it
  => EFFICIENT_ATTENTION stays the pinned backend; re-run this if torch/cuDNN
     or GPU arch changes.

Usage: python scripts/bench_sdpa_backends.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(0)
dev = "cuda"

def bench(fn, iters=100, warmup=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000  # us

def ref_sdpa(q, k, v, mask):
    d = q.size(-1)
    logits = (q.float() @ k.float().transpose(-2, -1)) / (d ** 0.5)
    if mask is not None:
        logits = logits + mask.float()
    return logits.softmax(-1) @ v.float()

def run_case(name, B, H, Tq, Tk, dtype, mask_kind, iters=200):
    q = torch.randn(B, H, Tq, 64, device=dev, dtype=dtype)
    k = torch.randn(B, H, Tk, 64, device=dev, dtype=dtype)
    v = torch.randn(B, H, Tk, 64, device=dev, dtype=dtype)
    if mask_kind == "none":
        mask = None
    elif mask_kind == "decode":   # GPT decode: [B,1,1,Tk] additive, hide cols > pos
        pos = Tk // 2
        mask = torch.zeros(B, 1, 1, Tk, device=dev, dtype=dtype)
        mask[..., pos:] = float("-inf")
    else:                          # causal4d: GPT/DiT prefill
        mask = torch.full((B, 1, Tq, Tk), float("-inf"), device=dev, dtype=dtype)
        mask = torch.triu(mask, diagonal=1).to(dtype)
    ref = ref_sdpa(q, k, v, mask)

    row = []
    for tag, be in [("EFF", SDPBackend.EFFICIENT_ATTENTION),
                    ("CUDNN", SDPBackend.CUDNN_ATTENTION),
                    ("FLASH", SDPBackend.FLASH_ATTENTION)]:
        try:
            with sdpa_kernel([be]):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
            err = (out.float() - ref).abs().max().item()
            t_us = bench(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                                is_causal=False), iters=iters)
            row.append(f"{tag} {t_us:7.1f}us err={err:.1e}")
        except Exception:
            row.append(f"{tag} {'REJECT':>12}")
    print(f"{name:<38} | " + " | ".join(row), flush=True)

print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} (sm{torch.cuda.get_device_capability(0)})")
for dtag, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
    print(f"--- {dtag} ---")
    run_case("gpt-decode B3 H20 q1 kv300 mask", 3, 20, 1, 300, dt, "decode")
    run_case("gpt-decode B3 H20 q1 kv300 nomask", 3, 20, 1, 300, dt, "none")
    run_case("gpt-prefill B3 H20 T300 causal", 3, 20, 300, 300, dt, "causal4d")
    run_case("s2mel-dit B1 H8 T600 nomask", 1, 8, 600, 600, dt, "none")
    run_case("s2mel-dit B1 H8 T600 mask", 1, 8, 600, 600, dt, "decode")
    run_case("emo-cond B1 H8 T120 mask", 1, 8, 120, 120, dt, "decode")
