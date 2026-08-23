# Changelog

## 0.5.0

### Added
- **Windows W4A16 backend (bitsandbytes nf4)**: on win32 the INT4 path now uses
  bitsandbytes `Linear4bit` (official prebuilt CUDA kernels, zero compilation).
  Measured on RTX 3090: decode-shape GEMM ~1.9x faster than cuBLAS fp16;
  E2E sampling steady-state 2.92s vs fp16 3.15s, VRAM on par; speaker-embedding
  cosine between backends 0.976 (quality-neutral). Linux torchao path unchanged.
  CUDA-Graph capture-safe.
- **pyproject**: `bitsandbytes>=0.50` auto-installed as a core dependency on
  `sys_platform == 'win32'`; `quant` extra is now platform-split
  (torchao on non-win32 / bitsandbytes on win32).

### Fixed
- **download.py**: primary (and only) source is now the **WIndexTTS-Releases**
  mirror (`baicai1145/WIndexTTS-Releases`, subfolder `IndexTTS-2.5/`) —
  fp16-converted, optimizer-stripped, all-in-one (~4.6GB vs 8.3GB FP32
  originals); third-party weights included, so no more 404s after hf_cache/
  was removed from IndexTeam repos. Resume hardened: HTTP 416 drops stale
  local copies; 206 responses verify `Content-Range` start (a server that
  ignores Range would previously append-poison the file to the right size
  with wrong bytes); mid-stream failures roll back appended bytes.
- **weights.py / download.py / inference.py**: flat weight-directory layout is
  now canonical (`w2v-bert-2.0/`, `bigvgan/`, `campplus_cn_common.bin` at the
  top level; no `hf_cache/` prefix) — matches the release mirror 1:1.
- **download.py**: third-party weights (w2v-bert-2.0 / bigvgan / campplus) are no
  longer hosted in IndexTeam/IndexTTS-2.5 (`hf_cache/` removed from the ModelScope
  and HF repo copies ~2026-08), which made the downloader 404 on all subdirectory
  files. These now come from their original repos (hf-mirror.com first,
  huggingface.co fallback), resumable as before.
- **download.py**: progress output is GBK-console-safe (zh-CN Windows crashed on
  '✓' with UnicodeEncodeError when stdout was redirected).
- **inference.py**: `WIndexTTS(weights_dir=...)` now also drives `config.yaml`
  lookup; previously only `$WINDEXTTS_WEIGHTS_DIR` was honored and direct Python
  API use without the env var failed with a `/root/IndexTTS-2.5` FileNotFoundError.
- **inference.py**: `_apply_w4a16` no longer swallows real errors as "torchao not
  installed"; it reports the actual exception plus a Windows fix hint
  (torchao>=0.14 CUDA-int4 needs fbgemm-gpu-genai which has no Windows wheels;
  `pip install "torchao==0.13.*"` uses the aten tinygemm path instead).
- **inference.py**: `enable_w4a16=True` with `dtype != float16` now raises a
  clear ValueError instead of silently running the full-FP32 pipeline (the int4
  fast path only exists inside the fp16 branch; the old silent fallback made
  W4A16 benchmarks measure FP32).
- **scripts/convert_weights_fp16.py** (new): convert a weights dir to fp16 + strip
  codec.pth optimizer residue (~405MB dead Adam state); 8.3GB -> 4.55GB.
  Greedy A/B on RTX 3090: identical code lengths, mel-cosine 0.9991 vs F32
  storage (loader is dtype-agnostic; quality-neutral per project thresholds).
  Note: ModelScope/HF repos still host FP32 originals — run this after download,
  or publish fp16 variants upstream to halve download size.

## 0.3.0 (2026-08-16)

Density release: core inference package cut from 5702 → **5201 lines**
(-9%) via dead-code removal and shared-path consolidation. Pure refactor —
**zero behavior change**; every lane re-verified against the same align
suite and reference-audio fingerprints.

### Changed
- **config.py 205→72**: deleted 8 dataclasses mirroring config.yaml — only
  the 6 runtime-consumed fields remain (defaults == official 2.5).
- **gpt.py 637→582**: `_prefill`/`_eager_step`/`_get_graph` shared by the 4
  decode paths (eager / beam / beam-graph / cuda-graph); dispatch collapsed.
- **inference.py 555→507**: `_MEL_RATIO` 101-language table packed to one
  string; `_lazy` property factory; `_mat_lookup` dedup.
- **models sweep**: codec/campplus/length_regulator/s2mel_dit training-dead
  paths removed (params kept — strict ckpt load); `__main__` smoke blocks
  dropped from 11 files; `__all__` re-exports removed from 8 files.
- **scripts -500 lines**: dropped bench_harness / profile_windex (superseded
  by profile_windex_stages), measure_lang_ratios (output baked into source).
- README: one-line vs-official claim (16k fewer core code lines, 4.6x
  fastest lane, CUDA-Graph/W4A16/low-vram features official lacks).

### Verified
- 21/24 align tests green (same 3 pre-existing env failures as 0.2.0:
  campplus CUDA tolerance, tokenizer/w2v2 official-package compare).
- GPT: prefill max_diff 1.96e-05; greedy codes exact; graph 2.10x;
  beam3 eager-vs-graph bit-identical.
- E2E reference audio: duration bit-identical, RMS within run-to-run noise.

## 0.2.0 (2026-08-16)

Quality-focused release: fixes the "harsh/brittle audio" report, tightens
alignment with official IndexTTS-2.5, and speeds up every lane via a
CUDA-Graph KV-pool sizing fix.

### Fixed
- **TeaCache HF-energy artifacts (harsh audio)** — root cause: the monitor
  signal excluded the timestep and no model-specific rescaling coefficients
  were used, skipping up to 80% of DiT steps. Reimplemented with vLLM-Omni
  semantics (adaLN-modulated monitor + calibrated polyfit coefficients) but
  listening verification showed any effective skip rate is audible for this
  audio DiT → **disabled by default** (`teacache_thresh=0.0`); the enable
  switch is now explicit per call (was sticky).
- **Four alignment bugs vs official** (spk_cond diff 11.1 → 0.002):
  w2v-bert stats used variance as std; featurizer dropped odd tail frames
  (official pads with 1.0); w2v-bert encoder missed HF masked-position
  zeroing; emotion default path now matches official conformer semantics.
- **CUDA-Graph KV pool oversizing** — `max_mel_tokens` was derived from the
  segment token *limit* (120 × 13 = 1560 for ZH), so per-step attention/mask
  kernels scanned a ~1664-position pool while typical requests need ~130.
  Now derived per segment from actual token count (+2x headroom).

### Changed
- `cfm_steps` default 12 → **15** (listening-verified lossless floor; 12
  degrades syllable-final breaths).
- fp32 lane also uses the S2Mel CUDA Graph path (bit-identical to eager
  full steps, verified same-seed to 6 decimals).
- README perf table now leads with **RTF** + per-lane GPU memory.

### Performance (A10G, unified protocol, RTF = synth/audio)
- default lane (fp16 beam3 15 steps): 0.28 → **0.24** (2.6x official fp32)
- W4A16 greedy: 0.18 → **0.14**; W4A16 low-vram greedy: **0.12** @ 2.9G
- all lanes now beat vLLM-Omni's default deploy config (0.20 @ ~18G)

### Added
- `WIndexTTS.infer_from_codes()` — diagnostic seam (external GPT codes →
  win downstream) used for the A/B isolation that pinned the audio issues.

## 0.1.1
- deps fixes: correct text-normalizer package, torchcodec audio backend.

## 0.1.0
- initial release: pure-torch IndexTTS-2.5, CUDA-Graph GPT/S2Mel, W4A16,
  webui/server/CLI entry points, Windows portable package.
