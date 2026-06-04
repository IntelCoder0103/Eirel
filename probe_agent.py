"""HTTP probe for a running `eirel serve` instance.

Drives `/v1/agent/infer` against the URL you point it at (defaults to
`http://localhost:9000`) and prints answer + perf metrics.

Usage:
    # in shell A — run the agent
    eirel serve --app my_agent.app:agent

    # in shell B — probe it
    python probe_agent.py "what's 17 * 23?"
    python probe_agent.py --mode thinking --repeat 5 "explain CRDTs"
    python probe_agent.py --stream "tell me a short story"
    python probe_agent.py --url http://other-host:9000 "ping"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from typing import Any

import httpx


def _build_request(args: argparse.Namespace) -> dict[str, Any]:
    history: list[dict[str, Any]] = []
    if args.history:
        with open(args.history) as f:
            history = json.load(f)
    payload: dict[str, Any] = {
        "prompt": args.prompt,
        "history": history,
        "mode": args.mode,
        "turn_id": f"probe-{int(time.time() * 1000)}",
    }
    if args.web_search is not None:
        payload["web_search"] = args.web_search
    return payload


async def _post(client: httpx.AsyncClient, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    r = await client.post(path, json=payload, timeout=120.0)
    r.raise_for_status()
    return r.json()


async def _stream(client: httpx.AsyncClient, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    deltas: list[str] = []
    final: dict[str, Any] = {}
    async with client.stream("POST", path, json=payload, timeout=120.0) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.strip():
                continue
            chunk = json.loads(line)
            event = chunk.get("event")
            if event == "delta" and chunk.get("text"):
                deltas.append(chunk["text"])
            elif event == "done":
                final = chunk
    answer = "".join(deltas) or (final.get("output") or {}).get("answer", "")
    return {
        "output": {"answer": answer},
        "citations": final.get("citations") or [],
        "status": final.get("status", "completed"),
        "latency_ms": (final.get("metadata") or {}).get("latency_ms", 0),
        "cost_tao": 0.0,
        "metadata": final.get("metadata") or {},
    }


def _print_result(idx: int | None, wall_ms: float, resp: dict[str, Any]) -> None:
    answer = (resp.get("output") or {}).get("answer", "") or "<empty>"
    meta = resp.get("metadata") or {}
    header = f"[{idx}] " if idx is not None else ""
    print(f"\n{header}── answer ──")
    print(answer.strip())
    print(f"\n{header}── perf ──")
    print(f"  wall_clock_ms    : {wall_ms:.1f}")
    print(f"  agent_latency_ms : {resp.get('latency_ms', 0)}")
    print(f"  cost_tao         : {resp.get('cost_tao', 0.0)}")
    print(f"  status           : {resp.get('status', '?')}")
    if resp.get("citations"):
        print(f"  citations        : {len(resp['citations'])} ({', '.join(resp['citations'][:3])}{'…' if len(resp['citations']) > 3 else ''})")
    executed = meta.get("executed_tool_calls") or []
    if executed:
        tools = [t.get("tool") or t.get("name") or "?" for t in executed]
        print(f"  tool_calls       : {len(executed)} ({', '.join(tools)})")
    for k in ("classification", "route", "branch", "knockout_reasons", "refusal_reason", "llm_error"):
        if k in meta:
            print(f"  {k:17}: {meta[k]}")


async def _run(args: argparse.Namespace) -> int:
    client = httpx.AsyncClient(base_url=args.url)
    path = "/v1/agent/infer/stream" if args.stream else "/v1/agent/infer"
    print(f"POST {args.url}{path}  (mode={args.mode}, repeat={args.repeat})")
    walls: list[float] = []
    last_resp: dict[str, Any] = {}
    async with client:
        for i in range(args.repeat):
            payload = _build_request(args)
            t0 = time.perf_counter()
            try:
                resp = await (_stream if args.stream else _post)(client, path, payload)
            except httpx.HTTPStatusError as exc:
                print(f"[{i+1}] HTTP {exc.response.status_code}: {exc.response.text[:500]}")
                return 1
            wall_ms = (time.perf_counter() - t0) * 1000
            walls.append(wall_ms)
            last_resp = resp
            _print_result(i + 1 if args.repeat > 1 else None, wall_ms, resp)

    if args.repeat > 1:
        print(f"\n── latency stats (n={len(walls)}) ──")
        print(f"  min   : {min(walls):.1f} ms")
        print(f"  p50   : {statistics.median(walls):.1f} ms")
        print(f"  mean  : {statistics.mean(walls):.1f} ms")
        print(f"  max   : {max(walls):.1f} ms")
        if len(walls) >= 2:
            print(f"  stdev : {statistics.stdev(walls):.1f} ms")

    return 0 if last_resp.get("status", "completed") == "completed" else 2


def main() -> None:
    p = argparse.ArgumentParser(description="Drive my_agent locally and print answer + perf.")
    p.add_argument("prompt", help="user prompt to send to the agent")
    p.add_argument("--mode", choices=["instant", "thinking"], default="instant")
    p.add_argument("--web-search", dest="web_search", action="store_true", default=None)
    p.add_argument("--no-web-search", dest="web_search", action="store_false")
    p.add_argument("--history", help="path to JSON file with prior ContextMessage list")
    p.add_argument("--url", default="http://localhost:9000", help="base URL of the running eirel serve (default: %(default)s)")
    p.add_argument("--stream", action="store_true", help="use /v1/agent/infer/stream NDJSON path")
    p.add_argument("--repeat", type=int, default=1, help="run the same prompt N times and report latency stats")
    args = p.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
