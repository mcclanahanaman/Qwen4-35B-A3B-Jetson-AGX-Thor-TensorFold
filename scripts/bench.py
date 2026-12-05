#!/usr/bin/env python3
"""Reproducible benchmark suite for Qwen4-35B-A3B on Jetson AGX Thor.

Runs two complementary suites against an OpenAI-compatible server:
  1. Drowzey-compatible single-stream suite (600 tok, thinking ON):
     - Rust CSV parser (greedy + model-card sampling: T=1.0, top_p=0.95, top_k=20)
     - 300-word essay (greedy + model-card sampling)
     - Cold prefill at ~2.2k (textwrap) and ~16.7k (argparse) prompt tokens
  2. Production concurrency & long-context suite (optional --full):
     - 4-way concurrent code (greedy, thinking OFF) and prose (T=0.7, thinking ON)
     - Cold prefill at 4k, 8k, and 32k prompt tokens
     - Warm prompt-cache turn (prefix reuse + TTFT)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import json
import random
import statistics
import textwrap
import time
import urllib.request

PROMPTS = {
    "code": "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, with tests.",
    "essay": "Write a 300-word essay on why public libraries matter.",
    "summary2k": "Summarise what this Python module does in five bullet points.\n\n" + inspect.getsource(textwrap)[:9000],
    "long16k": "Summarise what this Python module does in five bullet points.\n\n" + inspect.getsource(argparse)[:70000],
}

WORDS = [
    "alpha", "bravo", "cobalt", "delta", "ember", "fjord", "garnet", "harbor",
    "indigo", "juniper", "kelp", "lumen", "meadow", "nectar", "onyx", "pylon",
]


def synth_prompt(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    out = [f"Run {seed}."]
    for i in range(target_tokens * 32 // 100):
        out.append(WORDS[rng.randrange(len(WORDS))] if i % 3 else str(rng.randrange(100000)))
    return " ".join(out) + "\n\nReply with one word."


def stream_chat(url: str, body: dict, timeout: float = 600.0) -> dict:
    b = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(b).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    tf: dict = {}
    usage: dict = {}
    spec: dict = {}
    r_parts: list[str] = []
    c_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            ch = ev.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                rc = d.get("reasoning_content") or d.get("reasoning") or ""
                cc = d.get("content") or ""
                if rc:
                    r_parts.append(rc)
                if cc:
                    c_parts.append(cc)
                if first is None and (rc or cc):
                    first = time.perf_counter()
            if "tensorfold" in ev and "tokens_per_second" in ev["tensorfold"]:
                tf = ev["tensorfold"]
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("speculative"):
                spec = ev["speculative"]
    wall = time.perf_counter() - t0
    pt = int(usage.get("prompt_tokens") or 0)
    pre = float(tf.get("prefill_seconds") or 0.0)
    sha = hashlib.sha256(("R:" + "".join(r_parts) + "\nC:" + "".join(c_parts)).encode("utf-8")).hexdigest()[:16]
    return {
        "prompt_tokens": pt,
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "prefill_tok_s": round(pt / pre, 1) if pre > 0 else None,
        "ttft_s": round((first - t0) if first else wall, 3),
        "wall_s": round(wall, 3),
        "decode_tok_s": round(float(tf.get("tokens_per_second") or 0.0), 2),
        "tokens_per_round": round(float(spec.get("tokens_per_round") or 0.0), 2),
        "accepted": spec.get("accepted"),
        "drafted": spec.get("drafted"),
        "sha": sha,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8000")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--full", action="store_true", help="Also run 4-way concurrency and 32k cold prefill")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    stream_chat(args.url, {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 0})
    rows = []
    for name in ("code", "essay"):
        for sampling in ("greedy", "card"):
            for p in range(1, args.passes + 1):
                body = {"messages": [{"role": "user", "content": PROMPTS[name]}], "max_tokens": 600}
                if sampling == "greedy":
                    body["temperature"] = 0
                else:
                    body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1234 + p})
                row = {"kind": "decode", "prompt": name, "sampling": sampling, "pass": p, **stream_chat(args.url, body)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    for name in ("summary2k", "long16k"):
        for p in range(1, args.passes + 1):
            body = {"messages": [{"role": "user", "content": f"[run {time.time_ns()}]\n" + PROMPTS[name]}], "max_tokens": 16, "temperature": 0}
            row = {"kind": "prefill", "prompt": name, "sampling": "greedy", "pass": p, **stream_chat(args.url, body)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    if args.full:
        for mode, temp, think in (("C4", 0.0, False), ("P4", 0.7, True)):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = []
                for k in range(4):
                    prompt_txt = PROMPTS["code" if mode == "C4" else "essay"] + f"\n(Variant {k + 1})"
                    body = {
                        "messages": [{"role": "user", "content": prompt_txt}],
                        "max_tokens": 256,
                        "temperature": temp,
                        "seed": 20261204 + k,
                    }
                    if not think:
                        body["reasoning_effort"] = "off"
                        body["chat_template_kwargs"] = {"enable_thinking": False}
                    futs.append(ex.submit(stream_chat, args.url, body))
                res = [f.result() for f in futs]
            wall = time.perf_counter() - t0
            tot_tok = sum(r["completion_tokens"] for r in res)
            row = {
                "kind": "concurrency",
                "cell": mode,
                "agg_tok_s": round(tot_tok / wall, 2),
                "per_req_tok_s_med": round(statistics.median(r["decode_tok_s"] for r in res), 2),
                "ttft_s_med": round(statistics.median(r["ttft_s"] for r in res), 3),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

        for tok_n in (4096, 8192, 32768):
            body = {
                "messages": [{"role": "user", "content": synth_prompt(tok_n, int(time.time_ns() % 1000000))}],
                "max_tokens": 1,
                "temperature": 0,
                "reasoning_effort": "off",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            row = {"kind": "prefill_long", "target": tok_n, **stream_chat(args.url, body)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"rows": rows}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
