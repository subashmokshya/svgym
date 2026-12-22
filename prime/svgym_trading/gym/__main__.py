"""Command line.

    python3 -m svgym build [--per-family 10] [--seed 0]   write tasks/sample*.jsonl
    python3 -m svgym run [--agent reference] [--tasks tasks/sample50.jsonl]
    python3 -m svgym show TASK_ID                          print one task as an agent sees it
"""
from __future__ import annotations

import argparse
import json
import os
import statistics

from . import build, public_view
from .agents import AGENTS, run_agent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "tasks", "sample50.jsonl")


def _load(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(prog="svgym")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--per-family", type=int, default=10)
    b.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--agent", default="all", choices=["all"] + sorted(AGENTS))
    r.add_argument("--tasks", default=DEFAULT)
    s = sub.add_parser("show")
    s.add_argument("task_id")
    s.add_argument("--tasks", default=DEFAULT)
    a = ap.parse_args()

    if a.cmd == "build":
        from .tasks import build_audit, build_expert, build_hard
        from .induce import build_induce
        from .plan import build_plan
        os.makedirs(os.path.join(ROOT, "tasks"), exist_ok=True)
        for stem, tasks in (("sample", build(a.per_family, a.seed)), ("hard", build_hard(a.seed)),
                            ("expert", build_expert(a.seed)), ("audit", build_audit(a.seed)),
                            ("induce", build_induce(a.seed)), ("plan", build_plan(a.seed))):
            n = len(tasks)
            for suffix, view in ((".jsonl", lambda t: t), (".public.jsonl", public_view)):
                path = os.path.join(ROOT, "tasks", f"{stem}{n}{suffix}")
                with open(path, "w") as f:
                    for t in tasks:
                        f.write(json.dumps(view(t), separators=(",", ":")) + "\n")
                print(f"wrote {n} tasks to {path}")
    elif a.cmd == "run":
        tasks = _load(a.tasks)
        fams = list(dict.fromkeys(t["family"] for t in tasks))
        names = sorted(AGENTS) if a.agent == "all" else [a.agent]
        print(f"{'agent':<11}" + "".join(f"{f:>9}" for f in fams) + f"{'ALL':>9}{'passed':>9}")
        for name in names:
            res = run_agent(name, tasks)
            row = [statistics.mean(x["score"] for x in res if x["family"] == f) for f in fams]
            total = statistics.mean(x["score"] for x in res)
            passed = sum(1 for x in res if x["passed"])
            print(f"{name:<11}" + "".join(f"{v:>9.2f}" for v in row) + f"{total:>9.2f}{passed:>6}/{len(res)}")
    else:
        hit = [t for t in _load(a.tasks) if t["id"] == a.task_id]
        if not hit:
            raise SystemExit(f"no task {a.task_id}")
        print(json.dumps(public_view(hit[0]), indent=1))


if __name__ == "__main__":
    main()
