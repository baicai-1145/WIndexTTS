"""Convert an IndexTTS-2.5 weights directory to fp16 storage + strip optimizer state.

Why: official checkpoints are all-FP32 (and codec.pth carries ~405MB of dead
Adam optimizer state), while inference runs fp16/bf16 anyway. Converting halves
disk+download size with quality-neutral output (greedy mel-cosine >0.999,
identical code lengths; verified RTX 3090, v0.4.0).

What it does:
  - every floating-point tensor -> float16 (int buffers like BN counters kept)
  - codec.pth: drop 'optimizer'/'iteration'/'learning_rate', keep {'model': sd}
  - feat1.pt / feat2.pt / wav2vec2bert_stats.pt: kept F32 (<1MB total; stats
    feed a normalization denominator)
  - qwen0.6bemo4-merge/: copied verbatim (official BF16 already)
  - configs/jsons/tiktoken: copied verbatim

The loader (windextts.weights.WeightLoader) is dtype-agnostic — converted dirs
load exactly like original ones (verified E2E).

Usage:
    python scripts/convert_weights_fp16.py <src_dir> <dst_dir>
    # then swap directories after verifying
"""
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

DROP_KEYS = ("optimizer", "iteration", "learning_rate")   # codec.pth training residue
KEEP_F32 = {"feat1.pt", "feat2.pt", "wav2vec2bert_stats.pt"}


def cvt(obj):
    if hasattr(obj, "dtype"):
        return obj.half() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: cvt(v) for k, v in obj.items()}
    return obj


def human(n):
    return f"{n/1e9:.2f}GB" if n >= 1e9 else f"{n/1e6:.1f}MB"


def main(src, dst):
    src, dst = Path(src), Path(dst)
    assert src != dst, "src and dst must differ (convert, verify, then swap)"
    saved = 0

    def report(rel, osize, nsize):
        nonlocal saved
        saved += osize - nsize
        print(f"{rel:<48} {human(osize):>8} -> {human(nsize):>8}")

    # --- big torch pickles ---
    torch_files = ["gpt.pth", "s2mel.pth", "codec.pth",
                   "bigvgan/bigvgan_generator.pt",
                   "campplus_cn_common.bin"] + sorted(KEEP_F32)
    for rel in torch_files:
        s, d = src / rel, dst / rel
        if not s.exists():
            print(f"skip (missing): {rel}")
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        obj = torch.load(s, map_location="cpu", weights_only=False)
        if rel == "codec.pth":
            obj = {k: v for k, v in obj.items() if k not in DROP_KEYS}
        out = obj if rel in KEEP_F32 else cvt(obj)
        torch.save(out, d)
        report(rel, s.stat().st_size, d.stat().st_size)

    # --- w2v-bert safetensors ---
    s, d = src / "w2v-bert-2.0/model.safetensors", dst / "w2v-bert-2.0/model.safetensors"
    if s.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        sd = load_file(str(s))
        save_file({k: v.half() if v.is_floating_point() else v for k, v in sd.items()},
                  str(d), metadata={"format": "pt"})
        report(str(s.relative_to(src)), s.stat().st_size, d.stat().st_size)

    # --- everything else verbatim (configs, tiktoken, qwen BF16 bundle, ...) ---
    handled = {Path(rel).as_posix() for rel in torch_files}
    handled.add("w2v-bert-2.0/model.safetensors")
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if not p.is_file() or (dst / rel).exists():
            continue
        if rel.as_posix() in handled:
            continue  # already handled above
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst / rel)

    print(f"\ntotal saved: {human(saved)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])
