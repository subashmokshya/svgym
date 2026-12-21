"""Run Claude models on svgym tasks through the Anthropic API.

    python3 scripts/run_claude.py --model claude-haiku-5-5 [--limit 5] [--cap 20]

Results go to results/<model>.jsonl (one line per task) and every call's token
use to results/spend.jsonl. The run stops starting new tasks once the total in
spend.jsonl reaches --cap (USD). No fallback model is used: a refusal counts
as a failed task, so each score belongs to exactly one model.

The key is read from ANTHROPIC_API_KEY or from the file named by
SVGYM_KEY_FILE (a line ANTHROPIC_API_KEY=...). It is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import svgym  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
SPEND = os.path.join(RESULTS, "spend.jsonl")
# USD per million tokens: input, output. Cache reads bill at 5% of input here, writes at 125%.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-opus-5-5": (4.0, 20.0), "claude-fable-5-2": (8.0, 40.0)}
SYSTEM = ("You are working one task in a trading environment. Everything you need is in the task and the "
          "tools. Act only through the tools, and end by calling submit or finish as the task says.")
TASK_CAP = 0.60       # USD; a task that reaches this is stopped and graded as it stands
MAX_TOKENS = 48000    # room for long reasoning; 8,000 cut audit answers off before any tool call
_lock = threading.Lock()


def load_key() -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    path = os.path.expanduser(os.environ.get("SVGYM_KEY_FILE", "~/.config/signalview-outreach/env"))
    with open(path) as f:
        for line in f:
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                os.environ["ANTHROPIC_API_KEY"] = line.strip().split("=", 1)[1].strip().strip('"\'')
                return
    raise SystemExit("no ANTHROPIC_API_KEY found")


def spent() -> float:
    if not os.path.exists(SPEND):
        return 0.0
    with open(SPEND) as f:
        return sum(json.loads(line)["usd"] for line in f if line.strip())


def cost(model: str, u) -> float:
    pin, pout = PRICES[model]
    read = getattr(u, "cache_read_input_tokens", 0) or 0
    write = getattr(u, "cache_creation_input_tokens", 0) or 0
    return (u.input_tokens * pin + read * pin * 0.05 + write * pin * 1.25 + u.output_tokens * pout) / 1e6


def run_task(client, model: str, task: dict) -> dict:
    ep = svgym.Episode(task)
    obs = ep.reset()
    tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
             for t in obs["tools"]]
    messages = [{"role": "user", "content": obs["prompt"]}]
    usd, turns, tok_in, tok_out, note, info = 0.0, 0, 0, 0, "", None
    while info is None:
        turns += 1
        if usd >= TASK_CAP:               # one long task must not be able to spend the whole budget
            note = f"task spend limit ${TASK_CAP:g}"
            break
        with client.messages.stream(model=model, max_tokens=MAX_TOKENS, system=SYSTEM, tools=tools,
                                    messages=messages, cache_control={"type": "ephemeral"}) as stream:
            resp = stream.get_final_message()
        u = resp.usage
        usd += cost(model, u)
        with _lock:                       # every call is logged as it happens, so a stopped run still counts
            with open(SPEND, "a") as f:
                f.write(json.dumps({"ts": int(time.time()), "model": model, "task": task["id"],
                                    "usd": round(cost(model, u), 5), "call": turns}) + "\n")
        tok_in += u.input_tokens + (getattr(u, "cache_read_input_tokens", 0) or 0) + \
            (getattr(u, "cache_creation_input_tokens", 0) or 0)
        tok_out += u.output_tokens
        if resp.stop_reason == "refusal":
            note = "refusal"
            break
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            if resp.stop_reason == "max_tokens" or turns > task["max_steps"] + 5:
                note = "no tool call (" + str(resp.stop_reason) + ")"
                break
            messages.append({"role": "user", "content": "Use one of the tools to continue or to end the task."})
            continue
        results = []
        for c in calls:
            if info is not None:
                out = {"error": "the episode has already ended"}
            else:
                out, _, done, got = ep.step({"tool": c.name, "args": c.input})
                if done:
                    info = got
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    if info is None:        # refused, or stopped answering: grade whatever was done
        if task["family"] == "trade":
            info = svgym.grade.grade_trade(task, ep.sim, finished=False)
        elif task["family"] == "session":
            from svgym.session import grade_session
            info = grade_session(task, ep.sim, False)
        else:
            info = {"score": 0.0, "passed": False, "checks": {"answered": False}}
    row = {"id": task["id"], "family": task["family"], "variant": task["variant"], "model": model,
           "score": info["score"], "passed": info["passed"], "checks": info["checks"], "steps": ep.steps,
           "events": ep.sim.events if ep.sim else [],
           "turns": turns, "tokens_in": tok_in, "tokens_out": tok_out, "usd": round(usd, 5), "note": note}
    # the full decision trace: every reply, tool call and tool result, in order
    tdir = os.path.join(RESULTS, "traces", model)
    os.makedirs(tdir, exist_ok=True)
    trace = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], (str, list)) and
              not (isinstance(m["content"], list) and m["content"] and hasattr(m["content"][0], "model_dump"))
              else [b.model_dump(mode="json", exclude_none=True) for b in m["content"]]} for m in messages]
    with open(os.path.join(tdir, task["id"] + ".json"), "w") as f:
        json.dump({"task": task["id"], "model": model, "system": SYSTEM, "messages": trace,
                   "result": {k: row[k] for k in ("score", "passed", "checks", "steps", "usd")}}, f)
    with _lock:
        with open(os.path.join(RESULTS, model + ".jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(PRICES))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "tasks", "sample50.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--family", default="")
    ap.add_argument("--cap", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    load_key()
    import anthropic
    client = anthropic.Anthropic(max_retries=6, timeout=600)
    os.makedirs(RESULTS, exist_ok=True)
    with open(a.tasks) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    if a.family:
        tasks = [t for t in tasks if t["family"] == a.family]
    out_path = os.path.join(RESULTS, a.model + ".jsonl")
    have = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            have = {json.loads(line)["id"] for line in f if line.strip()}
    tasks = [t for t in tasks if t["id"] not in have]
    if a.limit:
        tasks = tasks[:a.limit]

    def guarded(t):
        if spent() >= a.cap:
            return None
        try:
            return run_task(client, a.model, t)
        except Exception as e:  # noqa: BLE001 - one failed call must not lose the rest
            print(f"  {t['id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return None

    with ThreadPoolExecutor(a.workers) as pool:
        rows = [r for r in pool.map(guarded, tasks) if r]
    for r in rows:
        print(f"{r['id']:<34}{r['score']:>6.2f} {'pass' if r['passed'] else 'FAIL'}  steps {r['steps']:>3}  "
              f"${r['usd']:.3f} {r['note']}")
    print(f"{a.model}: ran {len(rows)} of {len(tasks)}; this run ${sum(r['usd'] for r in rows):.2f}; "
          f"total spent ${spent():.2f} of cap ${a.cap:.0f}")


if __name__ == "__main__":
    main()
