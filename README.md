<p align="center">
  <img src="results/x-qwen4-card-4-phase4-update.png" alt="Qwen4-35B-A3B on Jetson AGX Thor — Thor Forge v0.6.1 Release: 743.5 tok/s C64 MTP Decode, 590.2 C32 MTP, 99% Warm KV Hit / 61 ms TTFT, Mia-Verified Quality, 85.6 GiB Free RAM" width="100%">
</p>

# Qwen4-35B-A3B (NVFP4) + DFlash2 / MTP on Jetson AGX Thor (`sm_110a`), with TensorFold (`v0.6.1`)

Turnkey, dual-shape native Zig + CUDA (`sm_110a`) inference package for serving [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on **NVIDIA Jetson AGX Thor** (`128 GB` 256-bit LPDDR5X, `273 GB/s` spec / `253.4 GB/s` STREAM, `20 SMs`, `2,070` FP4 TFLOPS, `40–130 W` module TDP, `$5,499` MSRP) using the [TensorFold](https://github.com/ashhart/TensorFold) native CUDA engine (**`v1.3.8` + Thor Forge `v0.6.1` `sm_110a` stack**).

> **Thor Forge `v0.6.1` (`tensorfold-native` `sha256: dc5bb449...`, `41` atomic patches `0001–0041`):** Adds `snap_fork = true` on Flash Next lanes (patch `0041`) plus a production **`32 GiB` RAM + `32 GiB` NVMe SSD** prefix-cache spill recipe (`98.7–99.1%` live multi-agent prefix hit, `56–62 ms` warm TTFT, `16` parallel slots, `~84.5 GiB` RAM free). Full technical release notes, clean-room audit receipts, and reproducibility checklist live in [docs/RELEASE_NOTES_v0.6.md](docs/RELEASE_NOTES_v0.6.md). Cleanly scoped `sm_110a` support (zero behavioral change on `sm_120`/`sm_121`) is prepared for upstream coordination on [`ashhart/TensorFold#6281`](https://github.com/ashhart/TensorFold/issues/6281).

---

## Executive Highlights (`v0.6.1` Clean-Room Audited)

- **64-Agent Swarm MTP (`+13.1%` vs. `v0.5.1`, `+31σ`):** **`743.5 tok/s`** aggregate decode (`666.8` wall, `12.5 tok/s/agent`, 3-rep median `[740.0..746.5]`, `64/64 OK` across `3/3` runs) while cutting `p50` TTFT by **`-16.6%`** (`6,060.9 → 5,053.4 ms`).
- **32-Agent Swarm MTP (`+12.5%` vs. `v0.5.1`):** **`590.2 tok/s`** aggregate decode (`533.5` wall, `19.3 tok/s/agent`, 3-rep median `[586.4..597.9]`, `32/32 OK`).
- **16-Agent Swarm MTP (`+21.7%` to `+28.1%` vs. `v0.4.0`):** `conc_sweep` 256-token swarm hits **`483.5 tok/s` wall (`507.4` decode)** on code and **`454.9 tok/s` wall (`475.3` decode)** on prose (up from `397.4` / `355.2` in `v0.4.0`).
- **High-Concurrency DFlash2 (`+9.0%` to `+12.3%` + Graph-Pooling Fix):** 512-token Forge swarms hit **`487.9 tok/s`** decode at C16, **`598.4 tok/s`** (`+12.3%`) at C32, and **`693.8 tok/s`** (`+9.0%`) at C64. Fixed a latent multi-stream DFlash2 `CUDA_ERROR_ILLEGAL_ADDRESS (700)` graph-pooling bug (`SharedKey.initPooled` gated on `!cuda_batch_taps.on()`).
- **Production KV Prefix Cache & `snap_fork` (`v0.6.1`):** Enabling `snap_fork = true` on Flash Next lanes (`0041`) with `--parallel 16 --prompt-cache-gib 32 --prompt-cache-ssd-gib 32` + `TF_CACHE_EVICT=decayed_resume` achieves **`98.7–99.1%` live multi-agent prefix cache hits** and **`56–62 ms` warm TTFT** (`7×–9.6×` faster than cold) with clean `part - 1` divergence forks and `84.5–85.4 GiB` unified RAM still free.
- **1M Context, NVFP4 KV & `+1.6 GiB` More Free RAM:** Production `--context 262144 --parallel 5 --vision` leaves **`85.6 GiB` unified RAM free** (`40,179 MB` system used — **`+1.6 GiB` more free RAM** than `v0.4.0`'s `~84 GiB`), with native `sm_110a` NVFP4 KV cache supporting up to `1M` context and `64` lanes.
- **Vision & Cold Prefill:** `1080p JPG` **`512.0 ms`** (`-1.1%` vs. `v0.5.1`), `1080p PNG` **`521.1 ms`**, `4K JPG` **`1,206.6 ms`** (rep 2 `1,183 ms`, `20×` faster than baseline); cold prefill **`6,814.9 / 7,567.4 / 7,369.2 tok/s`** at `8K / 16K / 32K` (`+1.0–1.5%` faster than `v0.5.1`, `+18–37%` faster than DGX Spark FP8; see transparent `v0.4.0` trade-off table below).
- **Hard Guardrails:** **`0` `compute-sanitizer --tool memcheck` errors** (MTP ungraphed C1/C4/C20 + DFlash2 ungraphed & graphed C1/C4/C8), **`0` new register spills** across `197` audited functions (`31/31` new/modified `LOCAL: 0, STACK: 0`), **`244/244` Zig 0.17.0 host tests PASS** (`test-kv-pool`, `test-flashnext-loader-host`, `test-flashnext-vision-contracts-host`, `test-snap-fork-host`, `test-prompt-cache-ssd-host`), and **`100%` bit-exact `Plain === MTP === DFlash2` & `C1 === C32 === C64`**.

---

## Head-to-Head vs. Mia AI Lab DGX Spark FP8 Recipe (`v1.1`)

<p align="center">
  <img src="results/x-qwen4-card-1-h2h.png" alt="Jetson AGX Thor Forge v0.6.1 vs. Mia AI Lab DGX Spark FP8 v1.1 — Throughput Scaling, KV Cache & snap_fork, Mia Quality Suite Parity, and 2,546-Position Exact BF16 ΔNLL CI Plot" width="100%">
</p>

Evaluated against [Mia's AI Lab `Qwen4-35B-A3B` FP8 DGX Spark Recipe (`v1.1`, 2026-12-06)](https://github.com/MiaAI-Lab) (`$6,950` 48-SM `sm_121` DGX Spark, `Qwen/Qwen4-35B-A3B-FP8`, `512K` FP8 KV, `PARALLEL=16` max) using Mia's exact open-source quality scripts (`scripts/quality_check.py`, `scripts/hard_quality_eval.py`), long-context needle recall up to `140,371` tokens, TensorFold's 228-item `tools/quality_suite.py`, and 2,546-position exact BF16 teacher-forced scoring (`flashnext-score-35b`):

### 1. Output Quality & Logit Fidelity

| Quality Benchmark | Mia AI Lab DGX Spark FP8 (`v1.1`, `sm_121`) | **Thor Forge `v0.6` (`NVFP4 + EAQ-RHT4 v2`, `sm_110a`)** | Forensic Detail |
|---|---:|---:|---|
| **Mia `scripts/quality_check.py`** (`7` executable tasks) | **7 / 7 PASS** | **7 / 7 PASS** *(exact & semantic, `6.5 s`)* | `logic_1` self-corrected to `Alice`; Dijkstra & LRU executed `EXEC_OK` |
| **Mia `scripts/hard_quality_eval.py`** (`21` tasks) | **19 / 21** exact *(20 / 21 semantic)* | **18 / 21** exact *(**19 / 21** semantic, `36.1 s`)* | `math 5/6` (`math_comb` derived `10+20+30=60` right before `max_tokens=450` cutoff -> semantic PASS); `code 3/5` (`code_expr` tuple-unpack swap, `code_intervals` `lo < hi`); `logic 3/3`; `struct 3/3`; `longctx 1/1`; `prose_sampled 3/3` |
| **Sampled Prose Lexical Diversity** (`T=0.6`) | `dist2=0.957`, `dist3=0.995` | **`dist2=0.958`**, **`dist3=0.992`** | Virtually identical lexical diversity to FP8 on Spark |
| **Long-Context Needle Recall** (`4.3K` to `127.1K+`) | **100% PASS** (`4.3K–127.1K`) | **5 / 5 (100% PASS)** up to **`140,371` tokens** | Exact recall at `4,811`, `20,491`, `75,251`, `91,569`, and `140,371` tok (`5,306–6,026 tok/s`) |
| **TensorFold 228-Item `tools/quality_suite.py`** | *(not reported)* | **`191 / 228` (`83.8%`)** strict (`0` unscored, `140.7 s`) | **GSM8K `96/100` (`96%`)** · **IF `20/20` (`100%`)** · **LongCtx `8/8` (`100%`)** · **MMLU `67/100` strict** (`81/100` semantic; **`205/228 = 89.9%`** semantic overall) |
| **2,546-Pos Exact BF16 Logit Fidelity** (`flashnext-score-35b`) | *(FP8 reference)* | **`ΔNLL +0.0023`** (`+0.23%` PPL), 95% CI straddles `0` | Exact `ΔNLL +0.002318`; 95% CI `[-0.0086, +0.0132]` token / `[-0.0047, +0.0103]` cluster; `meanKL 0.03214`, `p95 KL 0.1564`, `KL>1 0.16% (4/2,546)`, `Top-1 94.38%` (`ΔNLL -0.00343`, `Top-1 94.78%` vs. MXFP8) |

### 2. Throughput Head-to-Head (`tok/s`)

| Workload | Mia DGX Spark FP8 (`v1.1`, `$6,950`) | **Thor Forge `v0.6` (`$5,499`)** | Thor vs. Spark |
|---|---:|---:|---:|
| **C1 Prose — MTP** | `70.9` | **`95.2`** (`P1 T=0.7`) / **`109.7`** (`T=0` warm) | **`+34%` to `+55%`** |
| **C1 Prose — DFlash2** | `79.4` | **`86.1–87.7`** (`P1 T=0.7`) / **`117.8–120.3`** (`T=0`) | **`+8%` to `+52%`** |
| **C1 Code — MTP** | `85.0` | **`104.5–116.3`** (`114.5` wall / `116.3` dec `conc_sweep`) | **`+23%` to `+37%`** |
| **C1 Code — DFlash2** | `86.1` | **`117.1–146.1`** (`144.0` wall / `146.1` str 4-domain; `196.7` math) | **`+36%` to `+70%`** |
| **C16 Concurrent — DFlash2** | `233.2` *(15.5/str)* | **`390.5` wall / `438.3` dec** (256t) · **`479.8` wall / `487.9` dec** (512t) | **`+67%` to `+109%`** |
| **C16 Concurrent — MTP** (`conc_sweep` 256t) | *(not run at C16 MTP)* | **`483.5` wall / `507.4` dec** (code) · **`454.9` wall / `475.3` dec** (prose) | **`~2.0×–2.2×` Spark C16** |
| **C32 Concurrent — MTP / DFlash2** (512t) | *(max `PARALLEL=16`)* | **MTP `590.2` dec** (`533.5` wall) · **DF2 `598.4` dec** (`577.4` wall) | **Beyond Spark C16 cap** |
| **C64 Concurrent — MTP / DFlash2** (512t) | *(max `PARALLEL=16`)* | **MTP `743.5` dec** (`666.8` wall, `802.9` sum) · **DF2 `693.8` dec** (`642.4` wall) | **`3.2×` Spark C16 peak** |
| **Cold Prefill — 8K / 16K / 32K** | `5,775.9` / `5,550.6` / `5,377.7` | **`6,814.9` / `7,567.4` / `7,369.2`** | **`+18.0%` / `+36.3%` / `+37.0%`** |

---

## Transparent Delta vs. Publicized `v0.4.0` (`d2ad0a061`) & `v0.5.1` (`c3205ada3`)

Every metric below was verified in same-session A/B runs on the same Jetson AGX Thor so `v0.6` wins and inherited `v0.5` trade-offs are attributed cleanly:

| Metric | Publicized `v0.4.0` (`d2ad0a061`) | `v0.5.1` (`c3205ada3`) | **`v0.6`** | Delta vs. `v0.5.1` *(vs. `v0.4.0`)* | Attribution |
|---|---:|---:|---:|---:|---|
| **C64 MTP `agg_decode` / `sum_stream`** (512t) | — | `657.6` / `706.7` | **`743.5` / `802.9`** | **`+13.1%` / `+13.6%`** | Direct `v0.6` win (`+31σ`, `-16.6%` p50 TTFT) |
| **C32 MTP `agg_decode` / `sum_stream`** (512t) | — | `524.5` / `547.8` | **`590.2` / `617.9`** | **`+12.5%` / `+12.8%`** | Direct `v0.6` win (`19.3 tok/s/agent`) |
| **C16 MTP Code / Prose** (`conc_sweep` 256t) | `397.4` / `355.2` | — | **`483.5` / `454.9`** wall *(`507.4` / `475.3` dec)* | *(**`+21.7%` / `+28.1%`** wall)* | Direct `v0.5`+`v0.6` win |
| **C32 / C64 DFlash2 `agg_decode`** (512t) | — | `532.9` / `636.6` *(v0.5)* | **`598.4` / `693.8`** | **`+12.3%` / `+9.0%`** | Direct `v0.6` win + graph-pool fix |
| **Cold Prefill 8K / 16K / 32K** (`--warmup`) | `8,257 / 8,321 / 8,113` | `6,715 / 7,484 / 7,296` | **`6,815 / 7,567 / 7,369`** | **`+1.5% / +1.1% / +1.0%`** *(`-17.5% / -9.1% / -9.2%`)* | **Inherited `v0.5` trade-off** (NVFP4 KV + `O_DIRECT` AIO PLE); **`v0.6` improves `+1.0–1.5%` over `v0.5.1`** (bit-exact hash) and stays `+18–37%` faster than Spark FP8 |
| **Vision 1080p JPG / PNG / 4K JPG** (`65K --par 2`) | `520 / 520 / 1,190 ms` | `517.6 / 525.8 / 1,208.6 ms` | **`512.0 / 521.1 / 1,206.6 ms`** | **`-1.1% / -0.9% / -0.2%`** *(parity)* | PASS (4K rep 2 `1,183 ms`, faster than `v0.4.0`) |
| **Prod Free RAM** (`262K --par 5 --vision`) | `~84.0 GiB` free | — | **`85.6 GiB` free** (`40,179 MB` used) | *(**`+1.6 GiB` MORE free**)* | `v0.5` NVFP4 KV + `O_DIRECT` PLE unlocks `+1.6 GiB` extra free RAM, `1M` context, and `64` lanes |
| **2,546-Pos BF16 Logit Fidelity** (`ΔNLL` / `meanKL`) | `+0.00474` / `0.02842` | `-0.00080` / `0.03114` *(v0.5 KV4)* | **`+0.00232`** / `0.03214` | **Better `ΔNLL` than `v0.4.0`** *(CI straddles 0)* | `meanKL` shift inherited from `v0.5` NVFP4 KV; perplexity delta improved (`+0.23%` vs. `+0.48%` PPL) |
| **MTP `p4_decode` C1 / P1 / Rust / C4 / P4** | `112.8 / 95.4 / 107.3 / 242.4 / 210.6` | — | `104.5 / 95.2 / 100.6 / 256.4 / 228.4` | *(`-7.4% / -0.2% / -6.3% / +5.8% / +8.5%`)* | C1/Rust prefix shift from `v0.5` NVFP4 KV (`C1_hi = 112.1`; C4/P4 `+5.8–8.5%` faster) |
| **DFlash2 `p4_decode` (`--par 4`) C1 / P1 / C4 / P4** | `148.7 / 92.8 / 244.3 / 203.6` | `115.3 / 87.8 / 254.4 / 222.0` | `117.1 / 86.1 / 249.6 / 219.0` | `+1.6% / -2.0% / -1.9% / -1.3%` | C1/Rust faster vs. `v0.5.1`; small `-1.3% to -2.0%` sampled trade-off from `k > 1` MXFP8 Stage-1 `Head2` (`TF_THOR_HEAD2_MXFP8=0` restores pure Q4) |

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
# Compiles TensorFold v1.3.8 + Thor sm_110a patches + libtfgrammar, NVDEC libtfvideo, libturbojpeg, libwebp:
scripts/build.sh --with-media

# Run Zig 0.17.0 host unit tests (244/244 PASS):
zig build test-kv-pool test-flashnext-loader-host test-flashnext-vision-contracts-host test-snap-fork-host test-prompt-cache-ssd-host --summary all

# Optional: pack one self-contained distributable Thor tarball (bin + lib + serve.sh + SHA256SUMS):
scripts/package_release.sh v0.6.1-thor-sm110a
```

### 3. Serve (`TF_FLASHNEXT_TABLE_WARM=0` NVMe `O_DIRECT` PLE Default)
```sh
# Recommended Default: EAQ-RHT4 v2 + DFlash2 + Vision (best solo speed & 20x vision)
scripts/serve.sh start --vision

# Multi-Agent Production Default (v0.6.1: 16 slots, 32 GiB RAM + 32 GiB NVMe prefix cache, snap_fork):
PARALLEL=16 PROMPT_CACHE_GIB=32 scripts/serve.sh start --mtp --eaq --vision --prompt-cache-ssd-dir /cache/prefix-ssd --prompt-cache-ssd-gib 32

# High-Concurrency 64-Agent Swarm (743.5 tok/s MTP decode):
CONTEXT=8192 PARALLEL=64 PROMPT_CACHE_GIB=2 scripts/serve.sh start --mtp --eaq

# Pure OCP MXFP8 (zero 4-bit dense weights):
scripts/serve.sh start --mtp --mxfp8 --vision

# Strict Reference (100% unmodified BF16 dense & HC weights):
scripts/serve.sh start --dflash2 --exact --vision

# Stop:
scripts/serve.sh stop
```

### 4. Reproducible Verification
- See [docs/RELEASE_NOTES_v0.6.md](docs/RELEASE_NOTES_v0.6.md#reproducibility--verification-checklist) for `cuobjdump --dump-resource-usage` spill checks, `compute-sanitizer --tool memcheck` runs, Mia quality scripts, and verified clean-room binary/fatbin SHA-256 receipts.

---

## License & Credits

Apache-2.0. Built on [TensorFold](https://github.com/ashhart/TensorFold) (`@ashhart`), [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [`drowzeys`](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark), Qwen Team, and evaluated against [Mia's AI Lab](https://mia-ai.net/eaq) EAQ / KLD methodology and open-source quality scripts.
