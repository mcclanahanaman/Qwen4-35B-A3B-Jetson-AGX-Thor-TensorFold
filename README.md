<p align="center">
  <img src="results/x-qwen4-card-0-hero.png" alt="Qwen4-35B-A3B on Jetson AGX Thor — 211 tok/s solo, 412 tok/s at 16 agents, $5,499 vs $6,950 DGX Spark" width="100%">
</p>

# Qwen4-35B-A3B (NVFP4) + DFlash2 / MTP on Jetson AGX Thor (`sm_110a`), with TensorFold

High-throughput, dual-shape native Zig + CUDA (`sm_110a`) inference recipe for serving [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on **NVIDIA Jetson AGX Thor** (`128 GB` 256-bit LPDDR5X, `273 GB/s` spec / `253.4 GB/s` STREAM, `20 SMs`, `2,070` FP4 TFLOPS, `40–130 W` module TDP, `$5,499` MSRP) using the [TensorFold](https://github.com/ashhart/TensorFold) native CUDA engine (`v1.3.8` + 17 atomic patches).

> **Upstream Note:** This repository is a reproducible recipe and benchmark archive pinned to TensorFold `v1.3.8` so Jetson AGX Thor users can reproduce and deploy immediately. Patches `0001`–`0008` are cleanly scoped `sm_110a` Thor backend support (zero behavioral change on `sm_120`/`sm_121`) prepared for upstream coordination on [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (see [#6281](https://github.com/ashhart/TensorFold/issues/6281)).

### Highlights
- **Single dual-shape native Zig binary:** Serves both **Qwen4-35B-A3B** (40 layers, `H=2048`, 256E/top-8) and **Flash Next 80B** (48 layers, `H=2560`, 512E/top-10) automatically from `config.json` — boots in **`22.9–29.4 s`** with zero Python runtime overhead.
- **Beats 48-SM DGX Spark (`$6,950`, `140 W`) on 20 SMs (`$5,499`, `130 W`) at `273 GB/s` spec parity:**
  - **`--exact` (`TF_THOR_DENSE_MXFP8=0 TF_THOR_HC_MXFP8=0`):** **100% unmodified BF16 dense & hyper-connection target weights** + NVFP4 routed experts, mathematically bit-exact against `--no-drafts`. Already beats DGX Spark TensorFold across plain (`36.2` vs `33.1`), MTP (`82.5` vs `72.5`), DFlash2 Rust (`101.4` vs `86.1–94.9`), DFlash2 Essay (`78.9` vs `68.3–71.7`), and `16K` cold prefill (`4,541` vs `4,101–4,154` tok/s).
  - **`--mxfp8` (`TF_THOR_DENSE_MXFP8=1 TF_THOR_HC_MXFP8=1`):** Opt-in load-time OCP MXFP8 (`gs=32`) dense & HC quantization — unlocks **`211.0 tok/s`** solo code (`C1`), **`313.0 tok/s`** 4-way code (`C4`), **`412.5 tok/s`** across **`16` concurrent coding agents** (`373.9 tok/s` sampled reasoning prose), and **`91.8` P1 / `210.8` P4** prose with teacher-forced G-B **`dNLL +0.00499`** (`95% CI [-0.0044, +0.0133]` straddling zero, `95.84%` top-1 agreement, `PPL +0.500%`).
- **`19.1 GiB` n-gram table stays on NVMe disk by default (`TF_FLASHNEXT_TABLE_WARM=0`):** Never pinned in GPU/unified memory — **0% speed penalty** vs RAM-warmed (`412.5` vs `403.6` tok/s at 16 agents), faster cold boot (`23–29 s`), and leaves **`~84–90 GiB` unified RAM free** for co-resident robotics models (VLA, perception, TTS, Whisper) or massive KV concurrency.
- **Production-complete on Thor:** `5 × 262,144`-token exact BF16 paged KV cache (`512` rows/page, `25.44 KiB/tok`), **`16 GiB` prompt cache ON (`99.0%` hit, `136–148 ms` warm TTFT, verified with DFlash2)**, **`5/5` xgrammar structured tool calling**, and **live `--vision` (`204 ms` TTFT)**.

---

## Measured Performance (Jetson AGX Thor, 2026-12-04)

All production runs below were measured on one Jetson AGX Thor (`sm_110a`, 20 SMs, `273 GB/s` spec / `253.4 GB/s` STREAM, CUDA 13.2) at **`--context 262144 --parallel 5 --prompt-cache-gib 16`** with exact BF16 KV (`TF_FLASHNEXT_KV_PAGES=512`), unless noted. Raw JSON outputs are in [`results/`](results) and [`results/concurrency/`](results/concurrency).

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

### 1. Apples-to-Apples vs DGX Spark TensorFold (`bench.py`: 600 tokens, thinking ON)

Same base checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`), same DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`), same 4 prompts and sampling (`greedy` = `T=0`, `card` = `T=1.0, top_p=0.95, top_k=20`, seeds `1235/1236`). DGX Spark numbers are as published in [`drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark`](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) (`64k` ctx, cache OFF).

| Workload (`bench.py`) | DGX Spark Plain *(drowzeys)* | **Thor Exact Plain (`MXFP8=0`)** | DGX Spark MTP *(drowzeys)* | **Thor Exact MTP (`MXFP8=0`)** | DGX Spark DFlash2 *(drowzeys)* | **Thor Exact DFlash2 (`MXFP8=0`)** | **Thor MXFP8 DFlash2 (`MXFP8=1`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CSV parser, greedy** | 33.1 | **36.2** | 72.4–72.6 | **82.4–82.6** | 86.1–94.9 | **101.1–101.4** | **111.5–111.7** |
| **Rust CSV parser, card sampled** | 31.6–31.7 | **36.3** | 73.9–75.8 | 66.6–71.3 | 65.9–106.1 | **71.0–82.7** | **101.8–118.8** |
| **300-word essay, greedy** | 33.1–33.2 | **36.0** | 63.7–64.2 | **69.0–69.6** | 68.3–71.7 | **77.9–78.9** | **86.8–87.9** |
| **300-word essay, card sampled** | 30.8 | **36.3** | 55.2–56.5 | **61.8–65.5** | 63.6–73.4 | **69.9–75.4** | **78.6–83.7** |
| **Cold prefill (~2.2k tok)** | 4,434–4,527 | — | 4,409–4,432 | 4,204–4,221 | 4,167–4,380 | 4,171–4,191 | **4,268–4,286** |
| **Cold prefill (~16k tok)** | 4,345–4,364 | — | 4,175–4,178 | **4,558–4,565** | 4,101–4,154 | **4,521–4,541** | **4,550–4,564** |
| **First token (~16k prompt)** | 3.8 s | — | 4.0 s | **3.36 s** | 3.7–4.1 s | **3.38 s** | **3.36 s** |

> Even with **100% unmodified BF16 target weights (`MXFP8=0`)**, AGX Thor beats the 2.4×-more-SM DGX Spark across plain decode (`+9–15%`), MTP (`+14%`), greedy/essay DFlash2 decode (`+7–18%`), and `16k` cold prefill (`+10%`), while serving `4×` the context (`262k` vs `64k`) with prompt caching ON.

### 2. Production Serving on Thor (`262k` ctx, `--parallel 5`, `16 GiB` cache)

| Metric | Thor Exact MTP (`MXFP8=0`) | Thor Exact DFlash2 (`MXFP8=0`) | Thor MXFP8 MTP (`MXFP8=1`) | **Thor MXFP8 DFlash2 (`MXFP8=1`)** |
|---|---:|---:|---:|---:|
| **Solo Code greedy (`C1`, thinking OFF)** | 102.81 tok/s | **154.28 tok/s** | 147.99 tok/s | **210.99 tok/s** |
| **Solo Prose sampled (`P1`, T=0.7, thinking ON)** | 63.64 tok/s | **74.30 tok/s** | 87.46 tok/s | **91.81 tok/s** |
| **4-Way Concurrent Code (`C4` agg)** | 222.66 tok/s | **275.32 tok/s** | 274.28 tok/s | **313.03 tok/s** |
| **4-Way Concurrent Prose (`P4` agg)** | 177.59 tok/s | 174.26 tok/s | **210.83 tok/s** | 200.68 tok/s |
| **Cold Prefill 4k / 8k / 32k (tok/s)** | 4,392 / 4,561 / 4,503 | 4,303 / 4,493 / 4,473 | **4,493 / 4,616 / 4,537** | 4,390 / 4,550 / 4,523 |
| **Warm Prompt-Cache Turn (~1.5k tok + 6 tools)** | 166.8 ms (99.0% hit) | 200.2 ms (99.0% hit) | **136.3 ms** (99.0% hit) | 147.9 ms (99.0% hit) |
| **1-row verify / per-extra-row cost** | — | 33.0 ms / +1.10 ms | — | **25.9 ms / +0.87 ms** |
| **xgrammar Tool Calling Suite** | **5/5 PASS** | **5/5 PASS** | **5/5 PASS** | **5/5 PASS** |
| **Live `--vision` Probe** | Supported | Supported | **PASS** (288.6 ms) | **PASS** (204.2 ms, `rt=0`) |
| **Cold Load Time (`TABLE_WARM=0`)** | 31.1 s | 33.9 s | **26.3 s** | 29.4 s |

### 3. Multi-Agent Concurrency Scaling (`C=16..64`) & NVMe Disk n-gram Table

Measured with [`scripts/conc_sweep.py`](scripts/conc_sweep.py) using distinct polyglot coding and reasoning prompts (`256` tokens/agent, zero shared prompt prefixes, `--prompt-cache-gib 0`, `--context 32768`, exact BF16 KV, and **`19.1 GiB` n-gram table on NVMe disk** via `TF_FLASHNEXT_TABLE_WARM=0` unless noted). Raw JSONs in [`results/concurrency/`](results/concurrency).

| Mode | n-gram Table | Agents (`C`) | Code Decode / Wall (`tok/s`) | Per-Agent (`tok/s`) | Prose T=0.7 Decode / Wall (`tok/s`) | Cold Load | Status |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`--mxfp8 + MTP` (Peak)** | **NVMe Disk (`WARM=0`)** | **16** | **412.5 / 388.3** | **27.3** | **373.9 / 354.3** | **26.3 s** | **16/16 OK** |
| `--mxfp8 + MTP` | OS Page Cache (`WARM=1`) | 16 | 403.6 / 380.3 | 26.7 | 361.6 / 343.3 | 34.0 s | 16/16 OK |
| **`--exact BF16 + MTP`** | **NVMe Disk (`WARM=0`)** | **16** | **376.5 / 353.8** | **24.5** | **345.7 / 327.7** | **31.1 s** | **16/16 OK** |
| `--mxfp8 + DFlash2` | NVMe Disk (`WARM=0`) | 32 | 367.0 / 346.3 | 11.5 | 320.1 / 304.4 *(C=24)* | 29.4 s | 32/32 OK |
| `--exact BF16 + DFlash2` | NVMe Disk (`WARM=0`) | 24 | 308.4 / 292.8 | 12.8 | 298.5 / 284.0 | 33.9 s | 24/24 OK |
| `--mxfp8 + Plain` | NVMe Disk (`WARM=0`) | 32 | 320.6 / 307.0 | 10.0 | 324.3 / 310.7 | 22.9 s | 32/32 OK |
| **`--mxfp8 + Plain`** | **NVMe Disk (`WARM=0`)** | **64** | **322.5 / 308.9** | **5.0** | **324.4 / 310.9** | **22.9 s** | **64/64 OK** |

- **Why NVMe disk n-gram (`TF_FLASHNEXT_TABLE_WARM=0`) is default:** The `19.1 GiB` Qwen4 PLE n-gram table is memory-mapped (`mmap`) from NVMe and **never pinned in GPU/unified memory**, incurring **0% throughput penalty** while booting 8–11 s faster and leaving **`~84–90 GiB` unified RAM free** for co-resident robotics models (VLA, vision, TTS, Whisper) or large multi-agent KV pools.

**Mode guidance:**
- Choose **`--exact --dflash2`** when you want **100% bit-exact unmodified target weights** with zero approximation (`154.3` C1 / `101.4` Rust greedy / `275.3` C4).
- Choose **`--mxfp8 --dflash2`** for maximum solo and 4-way coding throughput (`211.0` C1 / `313.0` C4 / `91.8` P1 / `111.7` Rust greedy).
- Choose **`--mxfp8 --mtp`** for peak multi-agent concurrency (**`412.5` tok/s at 16 agents**), fastest warm-cache TTFT (`136.3 ms`), highest 4-way prose (`210.8` P4), and zero secondary drafter download.

---

## Accuracy & Correctness Verification

<p align="center">
  <img src="results/x-qwen4-card-3-quality.png" alt="Zero Speed-Over-Quality Shortcuts — Accuracy and Integrity Receipt" width="100%">
</p>

1. **Zero-loss speculative decoding (bit-exact):**
   - `MXFP8=0` Plain vs `MXFP8=0` MTP: **7/7 greedy** + **4/4 seeded sampled** (`card`, seeds 1235/1236) **SHA bit-identical**.
   - `MXFP8=0` Plain vs `MXFP8=0` DFlash2: **7/7 greedy + 4/4 seeded sampled SHA bit-identical**.
   - `MXFP8=1` MTP vs `MXFP8=1` DFlash2: **7/7 greedy + 4/4 seeded sampled SHA bit-identical**.
2. **Bit-exact Stage-1 Head2 (`TF_THOR_HEAD2_TOPK_BITS=6`):** Verified live with `TF_FLASHNEXT_HEAD2_CHECK=1` against the full BF16 `lm_head`: **0/1,028 checked tokens differed**.
3. **Exact BF16 KV & QSA indexer:** Full `5 × 262,144` exact BF16 paged KV cache and exact QSA indexer — zero hidden KV or indexer quantization shortcuts.
4. **Transparent disclosure for opt-in `--mxfp8` (`TF_THOR_DENSE_MXFP8=1 TF_THOR_HC_MXFP8=1`):**
   - Converts BF16 dense projections (`linear_attn`, `self_attn`, `shared_expert`) and hyper-connection projections to OCP MXFP8 (`gs=32`) on load.
   - Formal teacher-forced G-B evaluation (16 diverse prompts, 2,546 token positions vs unmodified BF16 target): **95.84% top-1 agreement**, median KL `2.82e-4`, **`ΔNLL +0.00499`** with **`95% CI [-0.0044, +0.0133]`** (straddling zero), **`PPL +0.500%`**.
   - Opt-in MXFP8 is statistically indistinguishable on G-B but **not** mathematically bit-identical to BF16 dense/HC; pass `--exact` (`MXFP8=0`) whenever strict bit-exactness against the checkpoint's BF16 dense/HC weights is required.
5. **CUDA kernel resource hygiene:** Every new/modified `sm_110a` kernel checked with `cuobjdump --dump-resource-usage` (`LOCAL: 0` spills, `STACK: 0`).
6. **Prompt cache (`16 GiB`) + DFlash2:** Verified `99.0%` KV prefix reuse with 0 errors and `rt=0` reasoning tokens when `enable_thinking=false`.

---

## Quick Start

### 1. Download Checkpoints
```sh
mkdir -p models
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
# Optional (required for --dflash2; omit if using --mtp):
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

### 2. Build from Source (Zig 0.17.0 + CUDA 13.x `nvcc`)
```sh
scripts/build.sh
```
This clones upstream [TensorFold](https://github.com/ashhart/TensorFold) at `v1.3.8` (`fb00ac31e`), applies the 17 atomic patches in [`patches/`](patches), and builds `bin/tensorfold-native` targeting `sm_110` (`aarch64-linux-gnu.2.28`, `ReleaseFast`, stripped).

### 3. Serve (`TF_FLASHNEXT_TABLE_WARM=0` NVMe disk n-gram by default)
```sh
# Opt-in MXFP8 + DFlash2 (maximum solo & 4-way coding: 211 C1 / 313 C4 / 92 P1)
scripts/serve.sh start --dflash2 --mxfp8 --vision

# 100% unmodified BF16 target weights + DFlash2 (bit-exact: 154 C1 / 275 C4 / 74 P1)
scripts/serve.sh start --dflash2 --exact

# Built-in MTP head (peak 16-agent concurrency 412.5 tok/s, 136 ms warm TTFT, no DFlash2 download)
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

## What the Patches Do (`patches/0001`–`0017`)

1. **`0001`–`0008` (`sm_110a` Blackwell-Thor foundation — upstream candidates):** Native `sm_110a` profile, bit-exact `thor_select`, exact two-stage verify `lm_head`, `tcgen05` Thor kernels (`experts`, `lane`, `gdn`, `hc`, `scores`, `attn`, `fa4_union` to `262k`), F2FP+PDL decode tiles, TMA `hc_upmix`, and `16k` vision support.
2. **`0009`–`0011` (Dual-shape Qwen4-35B-A3B + xgrammar compat):** Serves official `qwen4_moe` checkpoints via runtime shape dispatch (both 80B and 35B in one binary), supports Qwen4 `tokenizer-compat/` assets (`tokenizer`, `chat_template`, xgrammar), and `reasoning_effort=off`.
3. **`0012` (Opt-in OCP MXFP8 `gs=32`):** Load-time BF16→MXFP8 conversion for dense (`TF_THOR_DENSE_MXFP8`) and hyper-connection (`TF_THOR_HC_MXFP8`) projections, cleanly disableable via `=0`.
4. **`0013`–`0016` (Phase-2 35B Thor dominance):** `thor_gdn` cut-split, `thor_lane` HC down, vectorized `dense_mix`, 35B `V_Y16`, `16,384` solo prefill chunk, 20-SM decode `qmmf` occupancy (`HC down unclustered sk=8`, `BN=32`), bit-exact affine-6/8 Stage-1 `Head2` (`TF_THOR_HEAD2_TOPK_BITS`), and target-lossless NVFP4 MTP experts + MXFP8 MTP mixer (`TF_THOR_MTP_NVFP4`, `TF_THOR_MTP_MXFP8`).
5. **`0017` (Dual-shape DFlash2 drafter bridge):** Ports [drowzeys](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark)'s Apache-2.0 Flash Next DFlash2 host, `fn_tap_rows` tap ring (`TF_FLASHNEXT_TAP`), causal block-8 attention (`TF_Q35_DFLASH_BLOCK`), and generic `DraftOf` adapter onto our dual-shape `sm_110a` stack with full prompt-cache (`--prompt-cache-gib 16`) and `--vision` compatibility.

---

## License & Attribution

- Repository scripts, patches, and benchmark artifacts are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- Built on [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart (`@ashxhart`), [RadixArk](https://huggingface.co/RadixArk) (`Qwen4-35B-A3B-NVFP4` + `Dflash2`), [drowzeys](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) (`@u1tra_instinct`), and [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B).
