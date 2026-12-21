"""The plan family: with the whole session known, pick the signals a desk should act on.

The desk still follows its fixed handling rules (one position, a time stop, a
breakeven move, a cooldown after a stop-out, sizing from current equity). The
agent only chooses which signals the desk is allowed to act on. The grader
replays the desk with that choice and compares the final equity with the best
that any choice can reach, found by exhaustive search. Nothing is judged by a
model, and any choice that reaches the best equity passes.
"""
from __future__ import annotations

import random

from .sim import Market
from .tasks import HISTORY, RULES, _bars_table, _session_once, _spec

OPEN = {"min_conf": 0.0, "max_stop_pct": 99.0, "halt_pct": 60.0}


def replay(task: dict, take) -> tuple:
    """(events, final equity) for the desk acting only on the signals in `take`."""
    from .agents import _run
    from .env import Episode
    from .session import policy
    h, take = task["hidden"], set(take)
    signals = {b: [s for s in ss if s["id"] in take] for b, ss in h["signals"].items()}
    clone = {"family": "session", "variant": "long", "tools": h["session_tools"], "max_steps": 10 ** 6,
             "prompt": "", "public": h["public"], "_replaying": True,
             "hidden": {"bars": h["bars"], "signals": signals, "rules": h["rules"]}}
    ep = Episode(clone)
    _run(ep, policy)
    return ep.sim.events, round(ep.sim._mark(ep.sim.last_close()), 4)


def search(task: dict) -> dict:
    """Every distinct sequence of trades the desk can be steered into, by depth-first search."""
    order = [(int(b), s["id"]) for b, ss in task["hidden"]["signals"].items() for s in ss]
    order.sort()
    leaves = {}

    def go(chosen: tuple, last_bar: int, n_fills: int):
        _, eq = replay(task, chosen)
        leaves[chosen] = eq
        for bar, sid in order:
            if bar <= last_bar:
                continue
            events, _ = replay(task, chosen + (sid,))
            fills = [e for e in events if e["kind"] == "fill"]
            if len(fills) == n_fills + 1 and fills[-1]["at"] == bar:
                go(chosen + (sid,), bar, n_fills + 1)

    go((), -1, 0)
    return leaves


def grade_plan(task: dict, answer) -> dict:
    h = task["hidden"]
    ids = {s["id"] for ss in h["signals"].values() for s in ss}
    take = answer.get("take") if isinstance(answer, dict) else None
    if not isinstance(take, list) or not all(isinstance(x, str) for x in take) or not set(take) <= ids:
        return {"score": 0.0, "passed": False, "checks": {"well_formed": False, "best_equity": False}}
    events, eq = replay(task, take)
    start, best = h["public"]["equity"], h["best_equity"]
    gain = max(0.0, eq - start) / (best - start) if best > start else float(eq >= best - 0.01)
    return {"score": round(min(1.0, gain), 4), "passed": eq >= best - 0.01,
            "checks": {"well_formed": True, "best_equity": eq >= best - 0.01, "final_equity": eq,
                       "best_possible": best, "trades": sum(e["kind"] == "fill" for e in events)}}


def gen_plan(seed: int) -> dict:
    """Redrawn until the choice is wide, the best is clear of the runner-up, and the obvious
    shortcuts (act on everything; act on every signal that wins on its own) fall short."""
    rng = random.Random(f"plan-{seed}")
    for _ in range(400):
        base = _session_once(rng, "long")
        rules = dict(base["hidden"]["rules"], **OPEN)
        task = {"hidden": {"bars": base["hidden"]["bars"], "signals": base["hidden"]["signals"],
                           "public": base["public"], "session_tools": base["tools"], "rules": rules}}
        ids = [s["id"] for ss in base["hidden"]["signals"].values() for s in ss]
        start = base["public"]["equity"]
        if any(e["kind"] == "reject" for e in replay(task, ids)[0]):
            continue
        leaves = search(task)
        if not 300 <= len(leaves) <= 60000:
            continue
        ranked = sorted(set(leaves.values()), reverse=True)
        best = ranked[0]
        solo_winners = [i for i in ids if replay(task, [i])[1] > start]
        if best - ranked[1] < start * 0.0002 or best < start * 1.01:
            continue
        if replay(task, ids)[1] >= best - 0.01 or replay(task, solo_winners)[1] >= best - 0.01:
            continue
        break
    else:
        raise RuntimeError("no plan task found")
    r, m, sig = rules, Market(**base["public"]["market"]), base["hidden"]["signals"]
    first, horizon, bars = HISTORY - 1, base["public"]["horizon"], base["hidden"]["bars"]
    prompt = (
        f"{RULES}\n\n{_spec(m)}\n\n"
        "Orders and closes fill at the open of the next bar. Inside a bar the stop is checked before the "
        "target. If price opens beyond a stop or target, the exit fills at the open.\n\n"
        f"A desk trades {m.name} from bar {first} to bar {first + horizon}, starting with {start:.0f} USDC. "
        "You are reviewing the session afterwards: you have every signal and every bar. Choose the set of "
        "signals the desk should have been allowed to act on so that it ends with the most equity. The desk "
        "handles every trade by the fixed rules below; your only decision is which signals it may act on.\n\n"
        "=== How the desk works ===\n"
        "After each bar, in this order:\n"
        f"1. Time stop. If a position is open and the current bar is fill_bar + {r['hold_bars']}, close it.\n"
        "2. Breakeven. Otherwise, if a position is open, its stop has not been moved yet, and this bar's close "
        "is at least 1R in its favour from the fill price (R = distance between fill price and the original "
        "stop), move the stop to the fill price rounded to the nearest tick.\n"
        "3. Entry. If the desk is flat (including just after a time-stop close), it looks at the signals "
        "issued on this bar that are in your chosen set. None is acted on on a bar where a position exited at "
        f"its stop, or on the {r['cooldown']} bars after such a bar, or on the last two bars of the session. "
        "Otherwise it acts on the chosen signal with the highest confidence (lowest id on a tie) by placing an "
        "order now. A chosen signal that arrives while a position is open, or in a cooldown, is simply lost.\n"
        "4. Stop = last close moved against the trade by the signal's stop distance, rounded to the nearest "
        "tick. Target = last close moved in favour by target multiple x (last close x stop distance), rounded "
        "to the nearest tick.\n"
        "5. Size = the largest lot multiple whose risk, measured from the last close as the entry, is at most "
        f"{r['risk_high'] * 100:g}% of current equity when confidence is at least {r['high_conf']:g}, and "
        f"{r['risk_low'] * 100:g}% otherwise. Leverage is always {r['leverage']}x.\n"
        "6. A position still open at the end of the session is valued at the last close.\n\n"
        "=== Signals (bar id side stop_pct target_multiple confidence) ===\n"
        + "\n".join(f"{b} {s['id']} {s['side']} {s['stop_pct']:g} {s['target_r']:g} {s['confidence']:g}"
                    for b in sorted(sig, key=int) for s in sig[b])
        + "\n\n=== Bars (bar open high low close) ===\n" + _bars_table(bars[first - 2:])
        + '\n\nCall submit with {"answer": {"take": ["S1", "S4", ...]}}. Your answer passes only if the desk, '
          "run with your set, ends within 0.01 USDC of the highest final equity that any set can reach.")
    best_set = max(leaves, key=leaves.get)
    hidden = dict(task["hidden"], best_equity=best, best_take=list(best_set), n_outcomes=len(leaves),
                  runner_up=ranked[1])
    return {"family": "plan", "variant": "hindsight", "difficulty": "judgment", "tier": "judgment",
            "tools": ["calc", "submit"], "max_steps": 800, "prompt": prompt, "hidden": hidden}


def build_plan(seed: int = 0, n: int = 6) -> list:
    out = []
    for i in range(n):
        t = gen_plan(seed * 1000 + i)
        t["id"] = f"plan-hindsight-{seed * 1000 + i:04d}"
        out.append(t)
    return out
