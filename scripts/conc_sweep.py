import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request

URL = sys.argv[1]
LABEL = sys.argv[2]
CONCS = [int(x) for x in sys.argv[3].split(",")]
MODE = sys.argv[4] if len(sys.argv) > 4 else "code"
MAX_TOK = int(sys.argv[5]) if len(sys.argv) > 5 else 256

CODE_TASKS = [
    "Write a Rust function to parse a CSV line with quoted fields and escaped quotes, plus unit tests.",
    "Write a Python asyncio rate limiter using a token bucket algorithm with unit tests.",
    "Write a Go HTTP middleware for structured JSON request logging and panic recovery.",
    "Write a C++20 lock-free single-producer single-consumer ring buffer template with comments.",
    "Write a TypeScript recursive JSON schema validator supporting strings, numbers, arrays, and objects.",
    "Write a Zig allocator wrapper that tracks live allocations and prints a leak summary on deinit.",
    "Write a SQL query set and Python SQLite wrapper for a double-entry ledger with balance checks.",
    "Write a Rust CLI subcommand parser for a key-value store with get, set, delete, and compaction.",
]

PROSE_TASKS = [
    "Explain how memory bandwidth limits autoregressive LLM decoding and why batching helps.",
    "Describe three practical failure modes in multi-agent orchestration and how to guard against them.",
    "Compare paged KV caching against contiguous KV buffers for long-context edge inference.",
    "Explain why confidence intervals on delta-NLL are more trustworthy than raw perplexity alone.",
    "Outline a reliable architecture for a sub-200ms duplex voice assistant running locally on edge silicon.",
    "Explain how Mixture-of-Experts routing changes the compute-to-bandwidth ratio during decode.",
    "Describe how speculative decoding guarantees exact target distribution parity under sampling.",
    "Explain the trade-offs between keeping large lookup tables on NVMe disk versus unified RAM.",
]


def run_one(idx: int, mode: str, max_tokens: int = 256) -> dict:
    tasks = CODE_TASKS if mode == "code" else PROSE_TASKS
    prompt = f"Agent task #{idx+1} (unique id {mode}-{idx*97+13}): {tasks[idx % len(tasks)]}"
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if mode == "code":
        body["temperature"] = 0
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body["temperature"] = 0.7
        body["top_p"] = 0.95
        body["seed"] = 2000 + idx
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    tf = {}
    usage = {}
    spec = {}
    chars = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            ch = ev.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                txt = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if txt:
                    chars += len(txt)
                    if first is None:
                        first = time.perf_counter()
            if "tensorfold" in ev and "tokens_per_second" in ev["tensorfold"]:
                tf = ev["tensorfold"]
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("speculative"):
                spec = ev["speculative"]
    t1 = time.perf_counter()
    return {
        "ok": chars > 20,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "ttft_s": (first - t0) if first else (t1 - t0),
        "first_ts": first or t1,
        "end_ts": t1,
        "wall_s": t1 - t0,
        "stream_tps": float(tf.get("tokens_per_second") or 0.0),
        "tpr": float(spec.get("tokens_per_round") or 0.0),
    }


run_one(0, MODE, 16)

results = []
for c in CONCS:
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        futs = [ex.submit(run_one, i, MODE, MAX_TOK) for i in range(c)]
        rows = [f.result() for f in futs]
    t_end = time.perf_counter()
    wall = t_end - t_start
    ok = sum(1 for r in rows if r["ok"])
    tot_comp = sum(r["completion_tokens"] for r in rows)
    tot_prompt = sum(r["prompt_tokens"] for r in rows)
    agg_wall_tps = tot_comp / wall
    med_first = statistics.median(r["first_ts"] for r in rows)
    decode_span = max(0.001, t_end - med_first)
    agg_dec_tps = tot_comp / decode_span
    per_agent = statistics.mean(r["stream_tps"] for r in rows)
    ttfts = sorted(r["ttft_s"] for r in rows)
    p50_ttft = ttfts[len(ttfts) // 2]
    p95_ttft = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))]
    mean_tpr = statistics.mean(r["tpr"] for r in rows)
    rec = {
        "label": LABEL,
        "mode": MODE,
        "c": c,
        "ok": f"{ok}/{c}",
        "total_comp_tok": tot_comp,
        "total_prompt_tok": tot_prompt,
        "wall_s": round(wall, 2),
        "agg_wall_tps": round(agg_wall_tps, 1),
        "agg_decode_tps": round(agg_dec_tps, 1),
        "per_agent_tps": round(per_agent, 1),
        "p50_ttft_ms": round(p50_ttft * 1000, 1),
        "p95_ttft_ms": round(p95_ttft * 1000, 1),
        "mean_tpr": round(mean_tpr, 2),
    }
    results.append(rec)
    print(json.dumps(rec), flush=True)

with open(f"/tmp/conc_{LABEL}_{MODE}.json", "w") as f:
    json.dump(results, f, indent=2)
