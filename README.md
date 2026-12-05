<p align="center">
  <img src="results/x-qwen4-card-4-phase4-update.png" alt="Qwen4-35B-A3B on Jetson AGX Thor — Unified EAQ v2 Release: 8,321-8,453 tok/s Prefill (+82%), 20.3x 4K Vision, Mia-Calibrated EAQ-RHT4 v2 Decode" width="100%">
</p>

# Qwen4-35B-A3B (NVFP4) + DFlash2 / MTP on Jetson AGX Thor (`sm_110a`), with TensorFold

Turnkey, dual-shape native Zig + CUDA (`sm_110a`) inference package for serving [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on **NVIDIA Jetson AGX Thor** (`128 GB` 256-bit LPDDR5X, `273 GB/s` spec / `253.4 GB/s` STREAM, `20 SMs`, `2,070` FP4 TFLOPS, `40–130 W` module TDP, `$5,499` MSRP) using the [TensorFold](https://github.com/ashhart/TensorFold) native CUDA engine (**`v1.3.8` + 31 atomic patches**).

> **One Suggested Package (`--eaq` Default):** Every benchmark below is verified on **one unified binary (`d2ad0a061`, `sha256: 7afc9ad6...`)** bundled with all 4 native runtime libraries (`libtfgrammar.so`, Blackwell NVDEC `libtfvideo.so`, `libturbojpeg.so.0`, `libwebpdecoder.so.3`). Zero Phase-2 carryovers; zero hidden shortcuts. Cleanly scoped `sm_110a` support (zero behavioral change on `sm_120`/`sm_121`) is prepared for upstream coordination on [`ashhart/TensorFold#6281`](https://github.com/ashhart/TensorFold/issues/6281).

---

## Executive Highlights (31 Atomic Patches, Unified Binary `d2ad0a061`)

- **Cold Text Prefill (`+82.0%`):** Jumps from `4.6k` → **`8,321–8,453 tok/s`** at `16K` (`1.93–1.96 s`), **`8,257–8,386 tok/s`** at `8K` (`0.97–0.99 s`), and **`8,113–8,193 tok/s`** at `32K` (`3.97–4.01 s`) — and **`7,199–7,316 tok/s`** even in **100% unmodified BF16 (`--exact`)**, roughly **`~2.0×` DGX Spark TensorFold** (`4,101–4,154 tok/s`).
- **Multimodal Vision & Video (`10.8×` to `20.3×` faster, `8/8` Semantic PASS on `--eaq`):**
  - `4K JPG` (`4,127` tok): `24.29 s → 1.19 s` (**`20.3×`**) · `8× 1080p` batch (`16,380` tok): `57.13 s → 3.60 s` (**`15.9×`**) · `1080p JPG/PNG/WebP`: `7.24 s → 0.51–0.53 s` (**`14.0×`**).
  - `6s 1080p H.264`: `18.50 s → 1.71 s` (**`10.8×`**) · `10s 1080p HEVC`: fixed `>8`-pair bug → **`1.73 s`**.
  - Powered by **`55.5×` faster `tcgen05` `BT=128` ViT attention**, hardware `nvJPEG`, Blackwell NVDEC + 12-thread ARM NEON `libtfvideo.so`, and bit-exact GPU resize+patchify (**`0 / 14,155,776`** bit mismatches vs CPU at 4K).
- **EAQ-Calibrated RHT-NVFP4 v2 Decode (Explicit Contingencies — Zero Ambiguous Ranges):**
  - Calibrated against **Mia's AI Lab** published KLD/Top-1 bars (`Ornith-1.5-122B` 3:1 GDN+MoE, `DeepSeek-V4.1-Flash EAQ v1`, `Inkling-2-Small`) via a 23-arm component attribution sweep: packs ONLY the two low-KL, high-bandwidth projections (`linear_attn.in_proj` `355 MB` + `hc_down` `81 MB` + 100% target-lossless `MTP`) into Block-64 RHT-NVFP4 (`MSE-10+up`), keeping `10L self_attn`, `hc_up` (`8192×256`, `15×` higher KL/MB), `linear_attn.out_proj`, and `shared_expert` in OCP MXFP8.
  - **Cutting KL by `-44%` accelerated DFlash2 acceptance (`C1` jumped `+24%` over blind RHT4, `+26.5%` over MXFP8!):**
    - **Solo (1 user, `--eaq` default):** Plain `62–64 tok/s` · Built-in MTP `95–113 tok/s` *(prose → code)* · DFlash2 `93–149 tok/s` *(prose → code; `120.6` Rust-256)*.
    - **Multi-Stream (aggregate, `--eaq` / `--mxfp8`):** `4` streams `211–244 tok/s` (`~53–61/user`) · `16` concurrent agents **`397–404 tok/s`** (`16/16 OK`, NVMe disk n-gram `TABLE_WARM=0`, `~84 GiB` unified RAM free).

---

## Mia-AI-Lab-Calibrated Quality Receipts & 76-Task End-to-End Parity

### 1. Formal Teacher-Forced `flashnext-score-35b` G-B Eval (`16` Prompts, `2,546` Positions up to `38K`, vs. Exact BF16 Reference)

| Precision Tier | RHT4 / Quant Allocation | `meanKL` vs BF16 | `p95 KL` | `KL > 1` Tail | `Top-1` vs BF16 *(vs MX8)* | `ΔNLL` (`ΔPPL`) & `95%` Token CI |
|---|---|---:|---:|---:|---:|---|
| **`--exact`** | 100% unmodified BF16 dense+HC + `W4A16_EXP` | `~5e-4` *(med `1.0e-5`)* | — | **`0.00%`** | **`98.15%`** | **`-0.00056`** (`-0.06%`) `[-0.0043, +0.0032]` |
| **`--mxfp8`** | Pure OCP MXFP8 (`gs=32`) dense+HC + `W4A4` | **`0.01951`** | **`0.0907`** | **`0.00%`** (`0/2,546`) | **`95.56%`** *(96.62%)* | **`+0.00637`** (`+0.64%`) `[-0.0024, +0.0151]` |
| **`--eaq`** *(**DEFAULT**)* | **EAQ-RHT4 v2 (`MSE-10+up`):** `lin_in` + `hc_down` + lossless `MTP`; `self_attn`/`hc_up`/`lin_out`/`shared` MXFP8 | **`0.02842`** *(dec `0.0247`; **`-44%`** vs blind RHT4)* | **`0.1444`** *(`-45%`)* | **`0.04%`** (`1/2,546` — beats Ornith `0.061%`) | **`94.74%`** *(95.44%)* | **`+0.00474`** (**`+0.48%` PPL** — better than MX8!) `[-0.0061, +0.0156]` |
| *Old blind RHT4 (superseded)* | *All `linear_attn` + `shared` + `hc_down` + `hc_up`* | *`0.05114`* | *`0.2610`* | *`0.20%` (`5/2,546`)* | *`92.97%`* | *`+0.01008` (`+1.01%`) `[-0.0041, +0.0242]`* |

### 2. Real End-to-End Task Parity (`76` Tasks + `8` Multimodal Probes, Greedy `T=0`, Unified Binary `d2ad0a061`)

| Evaluation Suite | `--exact` (BF16) | `--mxfp8` (FP8) | **`--eaq` (EAQ-RHT4 v2 Default)** | Parity vs `--mxfp8` |
|---|---:|---:|---:|:---:|
| **Executable Python Coding** (`25` algorithmic problems, subprocess unit-tested) | `24 / 25` (`96.0%`) | `24 / 25` (`96.0%`) | **`24 / 25` (`96.0%`)** | **100% identical** (`0` flips) |
| **Exact Math & Multi-Step Reasoning** (`25` problems) | `24 / 25` *(25/25 solved)* | `23 / 25` *(25/25 solved)* | **`23 / 25`** *(**`25/25` solved**; 2 fmt diffs)* | **100% identical** |
| **Mia-EAQ Agent / Tool / Strict JSON / Stop** (`20` Jarvis scenarios) | `20 / 20` (`100%`) | `19 / 20` (`95.0%`) | **`19 / 20` (`95.0%`)** (`8/8` tool, `6/6` JSON) | **100% tied** (fixes `notool_2`, 1 flip) |
| **Long-Context NIAH (`32K / 64K / 116K` @ 10/50/90% depth)** | `6 / 6` (`100%`) | `6 / 6` (`100%`) | **`6 / 6` (`100%`)** | **100% identical** |
| **Vision & Video Semantic Parity** (`4K/1080p/8×batch/H.264/HEVC`) | `8 / 8` (`100%`) | `8 / 8` (`100%`) | **`8 / 8` (`100%`)** | **100% identical** |

### 3. Hard Verification Gates (`HEAD d2ad0a061`, `sha256: 7afc9ad6...`)
- **Zero CUDA Register Spills:** `355` kernel symbols across all 10 fatbins verified `LOCAL: 0, STACK: 0` (Commit #14 touched `0` `.cu` files).
- **Speculative Bit-Exactness:** `11/11` (`7/7` greedy + `4/4` sampled) `Plain ≡ MTP ≡ DFlash2` across all 3 tiers **AND** `6/6` bit-identical SHA hashes across 600-token greedy & card-sampled generations (`MTP ≡ DFlash2`).
- **Live Stage-1 `Head2` Verification (`TF_FLASHNEXT_HEAD2_CHECK=1`):** **`0 / 2,679` diffs** (`1,216` Plain + `1,463` MTP rows, `0.000%` flagged).

---

## Unified Benchmark Tables (Single Binary `d2ad0a061`, `TF_FLASHNEXT_TABLE_WARM=0`)

### 1. Standardized 256-Token Decode Matrix (Exact Contingencies, 2-Rep Median, `tok/s`)

| Tier | Mode | Solo Code `C1` | Solo Prose `P1` (`T=0.7`) | Solo `Rust-256` | 4-Stream Code `C4` *(agg / per-user)* | 4-Stream Prose `P4` *(agg / per-user)* |
|---|---|---:|---:|---:|---:|---:|
| **`--eaq` (Default)** | **Plain** (`--no-drafts`) | **64.4** | **62.3** | **64.1** | **173.3** *(43.3/u)* | **168.4** *(42.1/u)* |
| **`--eaq` (Default)** | **Built-In MTP** *(0 extra VRAM)* | **112.8** | **95.4** | **107.3** | **242.4** *(60.6/u)* | **210.6** *(52.7/u)* |
| **`--eaq` (Default)** | **DFlash2** *(FR-Spec 98K)* | **148.7** | **92.8** | **120.6** | **244.3** *(61.1/u)* | **203.6** *(50.9/u)* |
| **`--mxfp8`** | Plain / MTP / DFlash2 | `58.8` / `103.4` / `117.5` | `57.0` / `86.1` / `86.5` | `58.7` / `95.2` / `100.2` | `164.3` / `235.9` / `239.9` | `158.9` / `203.0` / `203.2` |
| **`--exact` (BF16)** | Plain / MTP / DFlash2 | `43.2` / `83.0` / `91.2` | `42.1` / `69.2` / `66.5` | `43.1` / `79.4` / `92.7` | `128.9` / `195.2` / `185.6` | `122.6` / `170.8` / `165.3` |

### 2. Apples-to-Apples vs. DGX Spark (`bench.py`, 600 Tokens, Thinking ON)

| Workload (600 tok / 16K Cold) | DGX Spark DFlash2 *(drowzeys, `$6,950`)* | **Thor `--exact` BF16 DF2** | **Thor `--mxfp8` DF2** | **Thor `--eaq` DF2** | **Thor `--eaq` MTP** |
|---|---:|---:|---:|---:|---:|
| **Rust CSV parser, greedy** | `86.1–94.9` | **`102.2–104.3`** | **`112.4–114.2`** | **`114.6–116.6`** *(+23–35%)* | `107.3–111.5` |
| **Rust CSV parser, card sampled** | `65.9–106.1` | `71.2–85.3` | **`107.0–125.5`** | **`108.6–110.8`** | `104.5–106.2` |
| **300-word essay, greedy** | `68.3–71.7` | **`80.2–81.0`** | **`86.5–90.4`** | **`101.8–104.1`** *(+45%)* | **`102.3–102.4`** |
| **300-word essay, card sampled** | `63.6–73.4` | **`70.7–77.3`** | **`79.6–85.7`** | **`85.5–89.1`** | **`89.5–92.5`** *(+26–41%)* |
| **Cold prefill (`16K` `argparse`)** | `4,101–4,154` (`3.7–4.1s`) | **`7,134–7,199`** (`2.14s`) | **`8,278–8,282`** (`1.86s`) | **`8,251`** (`1.87s`, **`~2.0×`**) | — |

### 3. Cold Text Prefill, Vision/Video, & 16-Agent Swarm (`d2ad0a061`, `TABLE_WARM=0`)
- **Cold Text Prefill (`--eaq`):** `4K 7,316` (`0.56s`) · `8K 8,257` (`0.99s`) · **`16K 8,321`** (`1.96s`; `--mxfp8` `8,453`) · **`32K 8,113`** (`4.01s`).
- **Vision & Video (`--vision --eaq`, `8/8 PASS`):** `4K JPG 1.19s` (`20.3×`) · `8×1080p 3.60s` (`15.9×`) · `1080p JPG/PNG/WebP 0.52s` (`14.0×`) · `6s H.264 1.71s` (`10.8×`) · `10s HEVC 1.73s` *(fixed)*.
- **16-Agent Swarm (`MTP`, `16/16 OK`, NVMe disk n-gram, `~84 GiB` RAM free):** `--eaq` **`397.4` code / `355.2` prose** (`26.2 tok/s/agent`) · `--mxfp8` **`403.7` code / `359.9` prose** (`26.7 tok/s/agent`).

---

## Quick Start (One Turnkey Package)

### 1. Download Checkpoints
```sh
mkdir -p models
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
# Optional (required for --dflash2; omit if using --mtp or --plain):
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

### 2. Build Complete Package (Server Binary + All 4 Native Media/Grammar Libraries)
```sh
# Compiles TensorFold v1.3.8 + all 31 atomic patches + libtfgrammar, NVDEC libtfvideo, libturbojpeg, libwebp:
scripts/build.sh --with-media

# Optional: pack one self-contained distributable Thor tarball (bin + lib + serve.sh + SHA256SUMS):
scripts/package_release.sh v0.4.0-thor-sm110a
```

### 3. Serve (`TF_FLASHNEXT_TABLE_WARM=0` NVMe Disk n-gram Default)
```sh
# Recommended Default: EAQ-RHT4 v2 + DFlash2 + Vision (best solo speed & 20.3x vision)
scripts/serve.sh start --vision

# Multi-Agent / Zero-Extra-Drafter Production Default (recommended for always-on Jarvis/agent servers):
scripts/serve.sh start --mtp --eaq --vision

# Pure OCP MXFP8 (zero 4-bit dense weights; 0.00% KL>1):
scripts/serve.sh start --mtp --mxfp8 --vision

# Strict Reference (100% unmodified BF16 dense & HC weights):
scripts/serve.sh start --dflash2 --exact --vision

# Stop:
scripts/serve.sh stop
```

## License & Credits
Apache-2.0. Built on [TensorFold](https://github.com/ashhart/TensorFold) (`@ashhart`), [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), [`drowzeys`](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark), Qwen Team, and calibrated against [Mia's AI Lab](https://mia-ai.net/eaq) EAQ / KLD methodology.
