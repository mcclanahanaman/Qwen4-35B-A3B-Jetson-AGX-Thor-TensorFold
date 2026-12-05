<p align="center">
  <img src="results/x-qwen4-card-4-phase4-update.png" alt="Qwen4-35B-A3B on Jetson AGX Thor — Phase 3 & 4 Update: 8,453 tok/s Prefill (+82%), 20.3x 4K Vision, 65.9–242 tok/s Phase-4 Decode, 412.5 tok/s at 16 Agents" width="100%">
</p>

# Qwen4-35B-A3B (NVFP4) + DFlash2 / MTP on Jetson AGX Thor (`sm_110a`), with TensorFold

High-throughput, dual-shape native Zig + CUDA (`sm_110a`) inference recipe for serving [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on **NVIDIA Jetson AGX Thor** (`128 GB` 256-bit LPDDR5X, `273 GB/s` spec / `253.4 GB/s` STREAM, `20 SMs`, `2,070` FP4 TFLOPS, `40–130 W` module TDP, `$5,499` MSRP) using the [TensorFold](https://github.com/ashhart/TensorFold) native CUDA engine (**`v1.3.8` + 30 atomic patches**).

> **Upstream Note:** This repository is a reproducible recipe and benchmark archive pinned to TensorFold `v1.3.8` (`fb00ac31e`) so Jetson AGX Thor users can reproduce and deploy immediately. Cleanly scoped `sm_110a` Thor backend support (zero behavioral change on `sm_120`/`sm_121`) is prepared for upstream coordination on [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (see [#6281](https://github.com/ashhart/TensorFold/issues/6281)).

---

## Phase-3 / Phase-4 Verified Update (30 Atomic Patches, `sm_110a`)

Thirteen new atomic commits (`patches/0018`–`0030`) unlock Thor's native Blackwell `tcgen05` compute across **text prefill**, **multimodal picture & video ingest (`--vision`)**, and **decode (`Plain` / `MTP` / `DFlash2`)** — with **0 register spills across 355 audited kernel symbols** and **100% verified raw JSON receipts** in [`results/phase3_4/`](results/phase3_4):

- **Cold Text Prefill (`4.6k → 8,453 tok/s`, `+82.0%`):**
  - `--mxfp8` (native `tcgen05` `W4A4` routed MoE + `cuBLASLt` `MXFP8×MXFP8` + `tcgen05` 16-row union QSA + `ThorHc`): **`8,453 tok/s`** at `16K` (`3.51 s → 1.93 s`, `+82.0%`), **`8,386 tok/s`** at `8K` (`+79.8%`), and **`8,193 tok/s`** at `32K` (**`3.97 s`** vs `7.03 s` baseline, `+77.1%`).
  - `--exact` (**100% unmodified BF16** dense & HC + `W4A16_EXP`): **`7,316 tok/s`** at `16K` (`+58.7%`) and **`7,114 tok/s`** at `32K` (`4.57 s`, `+55.6%`) — nearly **2× faster than DGX Spark TensorFold** even in pure BF16!
- **Vision & Video Read Speed (`--vision`, `10.8×` to `20.3×` faster):**
  - **`1080p JPG`:** `7.24 s → 0.51 s` (**`14.1×`**; PNG `0.53 s`, WebP `0.52 s`) · **`4K JPG`:** `24.29 s → 1.20 s` (**`20.3×`**) · **`8× 1080p` batch (`16,380` tok):** `57.13 s → 3.64 s` (**`15.7×`**).
  - **`6s 1080p H.264` video:** `18.50 s → 1.71 s` (**`10.8×`**) · **`10s 1080p HEVC` video:** fixed `>8`-pair limit bug → **`1.75 s`**.
  - Powered by **`55.5×` faster `sm_110a` `tcgen05` `BT=128` ViT attention** (`52.8 s → 0.95 s`), hardware `nvJPEG`, Blackwell NVDEC + 12-thread ARM NEON `libtfvideo.so`, fused ViT epilogues, and bit-exact GPU resize + patchify (**`0 / 14,155,776`** bit mismatches vs CPU at 4K!).
- **Phase-4 Decode (`--exact`, `--mxfp8`, and experimental `--rht4` + Stage 4B Pure-Zig Multipliers):**
  - Opt-in load-time **Block-64 RHT + NVFP4** (`--rht4`, `-691.2 MB/step`, `233.4 GB/s` = `92.1%` of Thor LPDDR5X peak) + **100% bit-exact pure-Zig Stage 4B multipliers** (Plain `Head2`+CUDA-graph fast round, `WindowGraph` parity retention, FR-Spec `98,304` rate-widened DFlash2 shortlist, causal `active_block=4` trim, `wide_verify`, fused drafter projections, warmed piecewise cost calibration, and `shared_cap=3`).
  - Standardized 256-token decode matrix (Stage 4A `--mxfp8` → Stage 4B `--rht4`): **Plain `+40.6%`** (`46.9 → 65.9 tok/s`, `GPU busy 105.7%`), **MTP `C1 120.9` / `P1 101.9` (`+20.8%`) / `C4 241.0` / `P4 219.2`**, **DFlash2 `C1_hi 156.6` / `Rust-256 112.8` / `C4 242.4` (`+11.8%`) / `P4 217.3` (`+18.9%`, 4-stream regression eliminated!)** — while Stage 4B pure-Zig multipliers also lift **`--mxfp8` alone by `+11% to +24%`** with zero accuracy change!
  - Plus **`211.0 tok/s`** solo code (`enable_thinking=false`), **`313.0 tok/s`** 4-way code, and **`412.5 tok/s`** across **`16` concurrent coding agents** (verified to `64/64` OK) with the `19.1 GiB` n-gram table on NVMe disk (`~84–90 GiB` unified RAM free).

---

## 3 Explicit Precision Tiers & Honest Quality Receipts

All quality evaluations use formal teacher-forced `flashnext-score-35b` G-B scoring across **16 diverse prompts (`2,546` token positions up to `38K` context)** against the unmodified BF16 checkpoint reference (`ref_nll = 0.417503`, `ref_ppl = 1.51817`). Raw JSON receipts are in [`results/phase3_4/quality_gb/`](results/phase3_4/quality_gb).

| Tier Flag | Dense & HC Weights / Prefill Path | Cold Prefill (`16K` / `32K`) | G-B `ΔNLL` vs Exact BF16 | `95% CI` (Token / Cluster) | Top-1 Agree | Median KL | Speculative Bit-Exact |
|---|---|---:|---:|---|---:|---:|:---:|
| **`--exact`** | **100% unmodified BF16** dense & HC + NVFP4 experts + `W4A16_EXP` prefill | `7,316` / `7,114` tok/s | **`-0.00056`** *(improved)* | `[-0.0043, +0.0032]` / `[-0.0040, +0.0029]` | **`98.15%`** | `1.01e-5` | **`11/11` PASS** |
| **`--mxfp8`** *(default)* | Opt-in load-time OCP MXFP8 (`gs=32`) dense & HC + `tcgen05` `W4A4` prefill | **`8,453`** / **`8,193`** tok/s | **`+0.00637`** *(`+0.00063` vs Stage 0 MXFP8)* | `[-0.0024, +0.0151]` / `[-0.0049, +0.0176]` *(straddles 0)* | **`95.56%`** | `3.67e-4` | **`11/11` PASS** |
| **`--rht4`** *(experimental opt-in)* | Load-time Block-64 RHT-NVFP4 (`linear_attn` + `shared_expert` + decoder `HC`, `-691.2 MB/step`); 10L `self_attn` stays MXFP8 | `7,762` *(8K)* / **`8,147`** *(32K)* | **`+0.01008`** *(`+0.00433` vs MXFP8)* | vs BF16 `[-0.0041, +0.0242]` · vs MXFP8 `[-0.0101, +0.0187]` *(both straddle 0)* | **`92.97%`** *(93.20% vs MX8)* | `8.04e-4` | **`11/11` PASS** |

### Hard Verification Gates (ALL PASS at `HEAD be68aa6e1`)
- **Zero CUDA Register Spills:** `cuobjdump --dump-resource-usage` across all 10 fatbins (**`355` kernel symbols**, including all `22/22` vision kernels and `43/43` RHT4 kernels): **`LOCAL: 0, STACK: 0`**.
- **Speculative & Cross-Stage Bit-Exactness (`11/11`):** `7/7` greedy + `4/4` seeded sampled: `Plain ≡ MTP ≡ DFlash2` across **all 3 precision tiers** (`--exact`, `--mxfp8`, `--rht4`), AND Stage 4B `be68aa6e1` is **100.00% bit-identical** to Stage 4A `9b53915c9`.
- **Live Stage-1 `Head2` Verification (`TF_FLASHNEXT_HEAD2_CHECK=1`):** **`0 / 2,716` mismatches** vs full BF16 `lm_head` (`1,216` Plain rows + `1,500` MTP rows, `0.000%` flagged).
- **Structured Outputs, KV, & Vision Parity:** **`5/5` xgrammar** tool-calling PASS · full `5 × 262,144` exact BF16 paged KV + exact QSA indexer · **`0 / 14,155,776`** (4K) & **`0 / 12,533,760`** (1080p) GPU vs CPU resize+patchify bit mismatches · **`520+` Zig host tests** across all 24 suites PASS.

<p align="center">
  <img src="results/x-qwen4-card-3-quality.png" alt="Zero Speed-Over-Quality Shortcuts — Accuracy and Integrity Receipt" width="92%">
</p>

---

## Phase-3 / Phase-4 Verified Benchmarks (Jetson AGX Thor, 2026-12-05)

All Phase-3/4 runs were measured uninstrumented (2 reps median, `TF_FLASHNEXT_TABLE_WARM=0` NVMe disk n-gram) on one NVIDIA Jetson AGX Thor (`sm_110a`, 20 SMs, `273 GB/s` spec / `253.4 GB/s` STREAM, `128 GB` unified, CUDA 13.2). Raw JSONs are in [`results/phase3_4/`](results/phase3_4).

### 1. Cold Text Prefill Progression (`Stage 0 → Stage 2B → Stage 4B`, tok/s & TTFT)

| Length | Stage 0 Exact (`575a1958b`) | Stage 0 MXFP8 (`575a1958b`) | **Stage 2B `--exact`** (`712383980`) | **Stage 2B `--mxfp8`** (`712383980`) | **Speedup (`--mxfp8`)** | **Stage 4B Final `--exact` / `--mxfp8` / `--rht4`** (`be68aa6e1`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`4K`** | 4,316 (`0.96s`) | 4,372 (`0.94s`) | **6,191** (`0.67s`) | **7,287** (`0.57s`) | **+66.7%** | — |
| **`8K`** | 4,637 (`1.76s`) | 4,664 (`1.75s`) | **7,237** (`1.13s`) | **8,386** (`0.97s`) | **+79.8%** | `6,943` / `7,464` / **`7,762`** (`1.05s`) |
| **`16K`** | 4,610 (`3.54s`) | 4,644 (`3.51s`) | **7,316** (`2.23s`) | **8,453** (`1.93s`) | **+82.0%** | — |
| **`32K`** | 4,571 (`7.12s`) | 4,626 (`7.03s`) | **7,114** (`4.57s`) | **8,193** (`3.97s`) | **+77.1%** | `7,088` / `8,115` / **`8,147`** (`3.99s`) |

### 2. Vision & Video End-to-End Cold TTFT (`--vision`, 2 Reps Median)

| Case | Prompt Tokens | Baseline (`712383980`) | **Final `--mxfp8`** (`e7791dc27`) | **Speedup vs Base** | **Final `--exact`** (`e7791dc27`) | Semantic OCR / Count / Scene Gate |
|---|---:|---:|---:|---:|---:|---|
| **`img_1080p_jpg`** | 2,087 | 7,237.3 ms | **511.6 ms** | **14.1×** | **611.8 ms** | PASS (`THOR-7429`, 5 red circles) |
| **`img_4k_jpg`** | 4,127 | 24,289.8 ms | **1,197.6 ms** | **20.3×** | **1,362.0 ms** | PASS (`4K-BLACKWELL-90`, 4 blue squares) |
| **`img_1080p_png`** | 2,087 | 7,237.0 ms | **526.7 ms** | **13.7×** | **616.2 ms** | PASS (`PNG-ALPHA-314`, 3 green triangles) |
| **`img_1080p_webp`** | 2,087 | 7,222.8 ms | **519.3 ms** | **13.9×** | **604.9 ms** | PASS (`WEBP-ZIG-512`, 6 yellow circles) |
| **`batch_4x_1080p_jpg`** | 8,212 | 28,683.1 ms | **1,872.6 ms** | **15.3×** | **2,143.5 ms** | PASS (`BATCH-IMG-1..4`) |
| **`batch_8x_1080p_jpg`** | 16,380 | 57,128.4 ms | **3,643.1 ms** | **15.7×** | **4,114.2 ms** | PASS (`BATCH-IMG-1..8`) |
| **`vid_1080p_6s_h264`** | 8,032 | 18,500.5 ms | **1,705.5 ms** | **10.8×** | **1,960.7 ms** | PASS (`Red → Green → Blue`) |
| **`vid_1080p_10s_hevc`** | 8,106 | *failed (`>8` pairs)* | **1,750.6 ms** | *(fixed)* | **1,983.6 ms** | PASS (`Red → Green → Blue → Yellow → Purple`) |

*(Spot-checked at `HEAD be68aa6e1 --rht4 --vision`: `0%` regression — `1080p JPG 524.1 ms` warm, `6s H.264 1.70 s` warm / `1.75 s` med, exact semantic outputs PASS.)*

### 3. Phase-4 Standardized 256-Token Decode Matrix (`HEAD be68aa6e1`, 2 Reps Median, `tok/s`)

Same-session comparison of Stage 4B (`be68aa6e1`) across all three precision tiers (`C1` = threaded Python code, `C1_hi` = Python dataclasses, `P1` = `T=0.7` prose, `Rust-256` = Rust CSV parser, `C4` / `P4` = 4 concurrent streams; percentages show Stage 4B vs Stage 4A `9b53915c9` of the same tier, plus cumulative gain vs Stage 4A `--mxfp8`):

#### A. Experimental Opt-In `--rht4` (`TF_THOR_DENSE_RHT4=1 TF_THOR_HC_RHT4=1` + MXFP8 `self_attn`)

| Mode | C1 (code) | C1_hi (datacls) | P1 (prose `T=0.7`) | Rust-256 | C4 (`4×` code) | P4 (`4×` prose) |
|---|---:|---:|---:|---:|---:|---:|
| **Plain** *(4A `RHT4` → **4B**)* | 52.14 → **65.94** *(`+26.5%`; `+40.6%` vs 4A MX8)* | 52.00 → **65.89** *(`+26.7%`)* | 51.92 → **63.83** *(`+22.9%`)* | 52.06 → **65.90** *(`+26.6%`)* | **172.72** | **166.94** |
| **MTP** *(4A `RHT4` → **4B**)* | 112.95 → **120.87** *(`+7.0%`; `+20.1%` vs 4A MX8)* | 114.45 → **122.28** *(`+6.8%`)* | 92.80 → **101.88** *(`+9.8%`; `+20.8%` vs 4A MX8)* | 102.00 → **109.97** *(`+7.8%`)* | 239.29 → **240.98** *(`+0.7%`)* | 210.54 → **219.17** *(`+4.1%`)* |
| **DFlash2** *(4A `RHT4` → **4B**)* | 118.70 → **119.73** *(`+0.9%`)* | 152.97 → **156.62** *(`+2.4%`)* | 89.35 → **91.54** *(`+2.5%`)* | 109.44 → **112.81** *(`+3.1%`)* | 218.23 → **242.39** *(`+11.1%`)* | 180.31 → **217.29** *(`+20.5%`; `+18.9%` vs 4A MX8)* |

#### B. Default `--mxfp8` (`TF_THOR_DENSE_MXFP8=1 TF_THOR_HC_MXFP8=1`, `RHT4=0`)

| Mode | C1 (code) | C1_hi (datacls) | P1 (prose `T=0.7`) | Rust-256 | C4 (`4×` code) | P4 (`4×` prose) |
|---|---:|---:|---:|---:|---:|---:|
| **Plain** *(4A → **4B**)* | 46.89 → **58.25** *(`+24.2%`)* | 46.97 → **58.16** *(`+23.8%`)* | 46.95 → **56.04** *(`+19.4%`)* | 47.12 → **57.95** *(`+23.0%`)* | **160.16** | **150.79** |
| **MTP** *(4A → **4B**)* | 100.60 → **107.69** *(`+7.0%`)* | 103.25 → **109.93** *(`+6.5%`)* | 84.37 → **87.91** *(`+4.2%`)* | 92.22 → **96.70** *(`+4.9%`)* | 234.59 → **239.37** *(`+2.0%`)* | 199.34 → **207.43** *(`+4.1%`)* |
| **DFlash2** *(4A → **4B**)* | 114.49 → **119.30** *(`+4.2%`)* | 142.91 → **148.62** *(`+4.0%`)* | 85.29 → **87.30** *(`+2.4%`)* | 99.27 → **101.16** *(`+1.9%`)* | 216.83 → **241.03** *(`+11.2%`)* | 182.75 → **202.83** *(`+11.0%`)* |

#### C. Strict `--exact` (100% Unmodified BF16 Dense & HC, `MXFP8=0`, `RHT4=0`)

| Mode | C1 (code) | C1_hi (datacls) | P1 (prose `T=0.7`) | Rust-256 | C4 (`4×` code) | P4 (`4×` prose) |
|---|---:|---:|---:|---:|---:|---:|
| **Plain** | **43.15** | **43.00** | **42.08** | **43.11** | **128.88** | **122.63** |
| **MTP** | **82.97** | **82.92** | **69.22** | **79.44** | **195.21** | **170.84** |
| **DFlash2** | **91.21** | **97.42** | **66.54** | **92.71** | **185.59** | **165.29** |

---

## Hardware & Head-to-Head vs DGX Spark + 16–64 Agent Concurrency

### Hardware & Price Comparison (Official NVIDIA Datasheets & Dec 2026 MSRP)

| Spec | **Jetson AGX Thor Dev Kit** | **DGX Spark (GB10)** | Advantage |
|---|---:|---:|---|
| **AI Compute (FP4 sparse) & SMs** | **2,070 TFLOPS** (`20 SMs`) | 1,000 TFLOPS (`48 SMs`) | **2.1× compute** on 58% fewer SMs |
| **Unified Memory & Bandwidth** | **128 GB · 273 GB/s** LPDDR5X | 128 GB · 273 GB/s LPDDR5X | **Spec parity** |
| **Power Envelope (TDP / PSU)** | **40–130 W** module (`140 W` PSU) | 140 W SoC (`240 W` PSU) | **7% lower TDP** (`42%` smaller PSU) |
| **Official NVIDIA 128 GB MSRP** | **$5,499** | $6,950 | **21% lower (Save $1,451)** |

<p align="center">
  <img src="results/x-qwen4-card-1-h2h.png" alt="Jetson AGX Thor vs DGX Spark Head-to-Head Comparison" width="88%">
</p>

### Apples-to-Apples vs DGX Spark TensorFold (`bench.py`: 600 tokens, thinking ON, Phase-2 Baseline + Phase-3 Prefill)

Same base checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`), same DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`), same 4 prompts (`greedy` = `T=0`, `card` = `T=1.0, top_p=0.95, top_k=20`, seeds `1235/1236`). DGX Spark numbers are as published in [`drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark`](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) (`64k` ctx, cache OFF). Raw JSONs in [`results/`](results).

| Workload | DGX Spark Plain *(drowzeys)* | **Thor Exact Plain (`MXFP8=0`)** | DGX Spark MTP *(drowzeys)* | **Thor Exact MTP (`MXFP8=0`)** | DGX Spark DFlash2 *(drowzeys)* | **Thor Exact DFlash2 (`MXFP8=0`)** | **Thor MXFP8 DFlash2 (`MXFP8=1`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CSV parser, greedy** | 33.1 | **36.2** *(Phase-4B: `43.1`)* | 72.4–72.6 | **82.4–82.6** | 86.1–94.9 | **101.1–101.4** | **111.5–111.7** |
| **Rust CSV parser, card sampled** | 31.6–31.7 | **36.3** | 73.9–75.8 | 66.6–71.3 | 65.9–106.1 | **71.0–82.7** | **101.8–118.8** |
| **300-word essay, greedy** | 33.1–33.2 | **36.0** | 63.7–64.2 | **69.0–69.6** | 68.3–71.7 | **77.9–78.9** | **86.8–87.9** |
| **300-word essay, card sampled** | 30.8 | **36.3** | 55.2–56.5 | **61.8–65.5** | 63.6–73.4 | **69.9–75.4** | **78.6–83.7** |
| **Cold prefill (`16k` tok)** | 4,345–4,364 | — | 4,175–4,178 | **7,316** *(Phase-3 BF16!)* | 4,101–4,154 | **7,316** *(Phase-3 BF16!)* | **8,453** *(Phase-3 MXFP8!)* |
| **First token (`16k` prompt)** | 3.8 s | — | 4.0 s | **2.23 s** *(Phase-3 BF16!)* | 3.7–4.1 s | **2.23 s** *(Phase-3 BF16!)* | **1.93 s** *(Phase-3 MXFP8!)* |

### Production Serving & Multi-Agent Concurrency Scaling (`C=16..64`, NVMe Disk n-gram)

Measured on Thor (`262k` ctx, `--parallel 5`, `16 GiB` prompt cache ON for solo/4-way; distinct polyglot prompts with `--prompt-cache-gib 0`, `--context 32768`, `TF_FLASHNEXT_TABLE_WARM=0` NVMe disk n-gram for `C=16..64`). Raw JSONs in [`results/concurrency/`](results/concurrency) and [`results/thor-matrix-summary.json`](results/thor-matrix-summary.json):

- **Solo & 4-Way Production (`enable_thinking=false` C1 / `T=0.7` P1):** `--mxfp8 --dflash2` hits **`211.0 tok/s`** solo code (`C1`) and **`313.0 tok/s`** 4-way code (`C4`), while `--exact --dflash2` hits **`154.3 tok/s`** `C1` and **`275.3 tok/s`** `C4`. Warm prompt-cache turns (`~1.5k` tok + 6 tools, `99.0%` KV hit): **`136.3 ms`** (`--mtp`) / **`147.9 ms`** (`--dflash2`).

| Mode | n-gram Table | Agents (`C`) | Code Decode / Wall (`tok/s`) | Per-Agent (`tok/s`) | Prose `T=0.7` Decode / Wall (`tok/s`) | Cold Load | Status |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`--mxfp8 + MTP` (Peak)** | **NVMe Disk (`WARM=0`)** | **16** | **412.5 / 388.3** | **27.3** | **373.9 / 354.3** | **26.3 s** | **16/16 OK** |
| `--mxfp8 + MTP` | OS Page Cache (`WARM=1`) | 16 | 403.6 / 380.3 | 26.7 | 361.6 / 343.3 | 34.0 s | 16/16 OK |
| **`--exact BF16 + MTP`** | **NVMe Disk (`WARM=0`)** | **16** | **376.5 / 353.8** | **24.5** | **345.7 / 327.7** | **31.1 s** | **16/16 OK** |
| `--mxfp8 + DFlash2` | NVMe Disk (`WARM=0`) | 32 | 367.0 / 346.3 | 11.5 | 320.1 / 304.4 *(C=24)* | 29.4 s | 32/32 OK |
| `--exact BF16 + DFlash2` | NVMe Disk (`WARM=0`) | 24 | 308.4 / 292.8 | 12.8 | 298.5 / 284.0 | 33.9 s | 24/24 OK |
| **`--mxfp8 + Plain`** | **NVMe Disk (`WARM=0`)** | **64** | **322.5 / 308.9** | **5.0** | **324.4 / 310.9** | **22.9 s** | **64/64 OK** |

- **Why NVMe disk n-gram (`TF_FLASHNEXT_TABLE_WARM=0`) is default:** The `19.1 GiB` Qwen4 PLE n-gram table is memory-mapped (`mmap`) from NVMe and never pinned in GPU/unified memory — **0% throughput penalty** (`412.5` vs `403.6 tok/s` at 16 agents), faster cold boot (`23–29 s`), and **`~84–90 GiB` unified RAM free** for co-resident robotics models (VLA, perception, TTS, Whisper) or large multi-agent KV pools.

---

## Quick Start

### 1. Download Checkpoints
```sh
mkdir -p models
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
# Optional (required for --dflash2; omit if using --mtp or --plain):
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

### 2. Build from Source (Zig 0.17.0 + CUDA 13.x `nvcc`)
```sh
scripts/build.sh
```
This clones upstream [TensorFold](https://github.com/ashhart/TensorFold) at `v1.3.8` (`fb00ac31e`), applies all **30 atomic patches** (`patches/0001`–`0030`), and builds `bin/tensorfold-native` targeting `sm_110` (`aarch64-linux-gnu.2.28`, `ReleaseFast`, stripped).

*(Optional for `--vision` video/JPEG/WebP acceleration: place `libtfvideo.so` [FFmpeg 9.0.2 + Blackwell NVDEC], `libturbojpeg.so.0` [3.1.4.1], and `libwebpdecoder.so.3` [1.6.0] inside `./lib/`; `scripts/serve.sh` automatically prepends `./lib` to `LD_LIBRARY_PATH`, and system CUDA 13.2 `libnvjpeg.so.13` loads dynamically at runtime.)*

### 3. Serve (`TF_FLASHNEXT_TABLE_WARM=0` NVMe disk n-gram by default)
```sh
# Default: Opt-in MXFP8 + DFlash2 + Vision (8,453 prefill / 20.3x 4K vision / 241 C4 / 211 solo think-OFF)
scripts/serve.sh start --dflash2 --mxfp8 --vision

# 100% unmodified BF16 target weights + DFlash2 (bit-exact reference: 7,316 prefill / 154 C1 / 275 C4)
scripts/serve.sh start --dflash2 --exact

# Experimental max-decode: Block-64 RHT-NVFP4 + MTP or DFlash2 (Plain 65.9 / MTP P1 101.9 / DF2 C4 242.4 / P4 217.3)
scripts/serve.sh start --dflash2 --rht4 --vision
scripts/serve.sh start --mtp --rht4

# Built-in MTP head for peak 16-agent concurrency (412.5 tok/s, 136 ms warm TTFT, no DFlash2 download)
PARALLEL=32 CONTEXT=32768 scripts/serve.sh start --mtp --mxfp8

# Stop
scripts/serve.sh stop
```

### 4. Benchmark
```sh
# Apples-to-apples bench.py (drowzeys prompts + optional --full)
python3 scripts/bench.py http://127.0.0.1:8000 --full

# Multi-agent concurrency sweep (16..64 simultaneous agents)
python3 scripts/conc_sweep.py http://127.0.0.1:8000 thor_run 8,16,32 code 256
```

---

## What the Patches Do (`patches/0001`–`0030`)

### Foundation & Phase 1–2 (`patches/0001`–`0017`)
1. **`0001`–`0008` (`sm_110a` Blackwell-Thor foundation — upstream candidates):** Native `sm_110a` profile, bit-exact `thor_select`, exact two-stage verify `lm_head`, `tcgen05` Thor kernels (`experts`, `lane`, `gdn`, `hc`, `scores`, `attn`, `fa4_union` to `262k`), F2FP+PDL decode tiles, TMA `hc_upmix`, and `16k` vision support.
2. **`0009`–`0011` (Dual-shape Qwen4-35B-A3B + xgrammar compat):** Serves official `qwen4_moe` checkpoints via runtime shape dispatch (both 80B and 35B in one binary), supports Qwen4 `tokenizer-compat/` assets (`tokenizer`, `chat_template`, xgrammar), and `reasoning_effort=off`.
3. **`0012` (Opt-in OCP MXFP8 `gs=32`):** Load-time BF16→MXFP8 conversion for dense (`TF_THOR_DENSE_MXFP8`) and hyper-connection (`TF_THOR_HC_MXFP8`) projections, cleanly disableable via `=0`.
4. **`0013`–`0016` (Phase-2 35B Thor dominance):** `thor_gdn` cut-split, `thor_lane` HC down, vectorized `dense_mix`, 35B `V_Y16`, `16,384` solo prefill chunk, 20-SM decode `qmmf` occupancy (`HC down unclustered sk=8`, `BN=32`), bit-exact affine-6/8 Stage-1 `Head2` (`TF_THOR_HEAD2_TOPK_BITS`), and target-lossless NVFP4 MTP experts + MXFP8 MTP mixer (`TF_THOR_MTP_NVFP4`, `TF_THOR_MTP_MXFP8`).
5. **`0017` (Dual-shape DFlash2 drafter bridge):** Ports [drowzeys](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark)'s Apache-2.0 Flash Next DFlash2 host, `fn_tap_rows` tap ring (`TF_FLASHNEXT_TAP`), causal block-8 attention (`TF_Q35_DFLASH_BLOCK`), and generic `DraftOf` adapter onto our dual-shape `sm_110a` stack with full prompt-cache (`--prompt-cache-gib 16`) and `--vision` compatibility.

### Phase 3: Text Prefill (`+82%`) & Vision/Video (`10.8×–20.3×`) (`patches/0018`–`0025`)
6. **`0018` (`thor(sm_110a)` 35B `tcgen05` `ThorHc` + vectorized HC writebacks + MTP `thor_lane`):** Fused `tcgen05` prompt HC readouts (BF16 + MXFP8) and 128-bit vectorized bit-exact HC writebacks (`+10.2%` prefill).
7. **`0019` (`thor(sm_110a)` native `cuBLASLt` `MXFP8×MXFP8` `VEC32_UE8M0`):** Zero-spill repack + dynamic activation quantization for wide (`N >= 4096`) MXFP8 prompt projections (`TF_THOR_LANE_MXFP8_GEMM=0` kill switch; `--exact` untouched).
8. **`0020` (`thor(sm_110a)` native `tcgen05` 16-row union-paged QSA prefill attention):** Zero-dep `tf_thor_union_d8` + `tf_thor_attn_tc_d8` (`G=8, HD=256`, `3.10×` faster attention, exact BF16 KV preserved, full `262K` context, `TF_THOR_ATTN_TC=0` kill switch).
9. **`0021` (`thor(moe)` chunked expert-persistent `W4A16_EXP` & native `tcgen05` `W4A4` prefill):** Persistent `W4A16_EXP` for `--exact` (`+55.6%` cumulative) and native `sm_110a` `tcgen05` `W4A4` NVFP4×NVFP4 routed experts for `--mxfp8`.
10. **`0022` (`thor(prefill)` vectorized `hc_upmix_d8` `bf16x2`, attn prep/gate, warp `route_topk`/`logits`):** Eliminates remaining memory-bound prefill glue to reach **`8,453 tok/s`** at `16K` and **`8,193 tok/s`** (`3.97 s`) at `32K`.
11. **`0023` (`thor(vision)` `sm_110a` `tcgen05` `BT=128` ViT attention + persistent `cuBLASLt` + batched grids):** **`55.5×` faster ViT attention** (`HD=72/64`), persistent BF16/MXFP8 `cuBLASLt` plan cache, multi-image/video grid batching up to `16,384` patches, and `>8`-pair video fix.
12. **`0024` (`thor(media)` NVDEC+MT12 `libtfvideo`, SIMD/MT bicubic resample & patchify, zero-copy RGB):** Cached CUDA `hwdevice_ctx` Blackwell NVDEC (`*_cuvid`) + 12-thread ARM NEON decode, bit-exact Zig SIMD bicubic resample, and 8-thread parallel image preparation.
13. **`0025` (`thor(sm_110a)` hardware `nvJPEG`, bit-exact GPU resize/patchify, fused ViT epilogues):** Dynamic CUDA 13.2 `NVJPEG_BACKEND_HARDWARE`, **`0 / 14,155,776`** bit-exact GPU bicubic resize+patchify (active in both `--exact` and `--mxfp8`), fused `EPILOGUE_GELU_BIAS`, and fused `tf_qv_res_ln_mx8`.

### Phase 4: Experimental RHT-NVFP4 & Pure-Zig Bit-Exact Decode Multipliers (`patches/0026`–`0030`)
14. **`0026` (`thor(sm_110a)` Block-64 RHT-NVFP4 decode & prefill kernels + CUDA dispatch):** Exact BF16 pre-scale GEMV (`E2M1×E4M3 <= 6` sig bits fits bit-exact in BF16 → `233.4 GB/s` = `92.1%` peak), L2 warp-shuffle B=64 RHT (`tf_rht4_xform_x`), zero-cluster Thor split-K schedule, and fast in-register inverse-RHT prefill repack (`43/43` kernels `LOCAL:0, STACK:0`).
15. **`0027` (`flashnext(thor)` opt-in load-time Block-64 RHT-NVFP4 dense & HC quantization):** Opt-in `TF_THOR_DENSE_RHT4=1` (`linear_attn` + `shared_expert`) and `TF_THOR_HC_RHT4=1` (decoder HC; 10L `self_attn` stays MXFP8, default `=0` keeps `--exact`/`--mxfp8` 100% untouched), saving `-691.2 MB/step`.
16. **`0028` (`flashnext(thor)` Plain `Head2`+graph fast round & decode graph/sync gap elimination):** Pure-Zig `cuda_plain_round.zig` (`TF_THOR_PLAIN_FAST`, cutting Plain `lm_head_sample` `5.35 → 1.98 ms/step`, `GPU busy 105.7%`), `WindowGraph` parity retention (`TF_FLASHNEXT_WINDOW_GRAPH_PARITY`), removal of redundant `Engine.windows()` sync, and default Thor DFlash2 graphs & batch absorb.
17. **`0029` (`flashnext(thor)` FR-Spec DFlash2 shortlist, causal trim, `wide_verify`, & fused drafter projections):** Draft-only `98,304`-token rate-widened shortlist (`TF_THOR_DFLASH_VOCAB_SHORTLIST`, lifting multi-stream narrow-head hit rate `46.7% → 100.0%` with 100% full-vocab target verification), causal `active_block=4` trim, unclustered `wide_verify`, and fused `gate+up` / `k+v` drafter projections.
18. **`0030` (`flashnext(thor)` `Head2`+graph piecewise DFlash2 cost calibration & `shared_cap=3`):** Calibrates real warmed `Head2`+graphed forward costs across `1..32` rows (`TF_THOR_DFLASH_COST_CAL`) and generalizes `shared_cap=3` (`TF_THOR_DFLASH_SHARED_CAP`) for shared multi-stream causal rounds (while lone 1-stream keeps full `depth=7`), eliminating the 4-stream DFlash2 regression (`P4 +20.5%`, `C4 +11.1%`).

---

## License & Attribution

- Repository scripts, patches, and benchmark artifacts are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- Built on [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart (`@ashxhart`), [RadixArk](https://huggingface.co/RadixArk) (`Qwen4-35B-A3B-NVFP4` + `Dflash2`), [drowzeys](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) (`@u1tra_instinct`), and [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B).
