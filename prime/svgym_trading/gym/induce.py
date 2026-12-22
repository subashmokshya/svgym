"""The induce family: recover a desk's hidden rulebook from what it did.

The agent sees the rulebook with seven numbers blanked out, every signal, every
bar and the desk's full log. It must supply numbers under which the rulebook
reproduces the log exactly. Any such set passes: the grader replays the
rulebook with the submitted numbers and compares the actions, so there is no
single answer key to match and nothing is judged by a model.
"""
from __future__ import annotations

import random

from .sim import Market
from .tasks import HISTORY, RULES, _bars_table, _session_once, _spec

KEYS = ("min_conf", "high_conf", "risk_low_pct", "risk_high_pct", "max_stop_pct", "hold_bars", "cooldown")
BOUNDS = {"min_conf": (0.40, 0.80), "high_conf": (0.40, 0.80), "risk_low_pct": (0.05, 3.0),
          "risk_high_pct": (0.05, 3.0), "max_stop_pct": (0.5, 5.0), "hold_bars": (2, 40), "cooldown": (0, 12)}


def _rules(answer: dict, fixed: dict) -> dict:
    return {"min_conf": float(answer["min_conf"]), "high_conf": float(answer["high_conf"]),
            "risk_low": float(answer["risk_low_pct"]) / 100, "risk_high": float(answer["risk_high_pct"]) / 100,
            "max_stop_pct": float(answer["max_stop_pct"]), "hold_bars": int(answer["hold_bars"]),
            "cooldown": int(answer["cooldown"]), **fixed}


def replay(task: dict, answer: dict) -> list:
    """The desk's events under the rulebook with these numbers filled in."""
    from .agents import _run
    from .env import Episode
    from .session import policy
    h = task["hidden"]
    clone = {"family": "session", "variant": "long", "tools": h["session_tools"], "max_steps": 10 ** 6,
             "prompt": "", "public": h["public"], "_replaying": True,
             "hidden": {"bars": h["bars"], "signals": h["signals"], "rules": _rules(answer, h["fixed"])}}
    ep = Episode(clone)
    _run(ep, policy)
    return ep.sim.events


def grade_induce(task: dict, answer) -> dict:
    from .session import _actions
    want = [tuple(a) for a in task["hidden"]["actions"]]
    ok_shape = isinstance(answer, dict) and all(
        isinstance(answer.get(k), (int, float)) and not isinstance(answer.get(k), bool)
        and BOUNDS[k][0] <= answer[k] <= BOUNDS[k][1] for k in KEYS)
    if not ok_shape:
        return {"score": 0.0, "passed": False, "checks": {"well_formed": False, "reproduces_log": False}}
    try:
        got = _actions(replay(task, answer))
    except Exception:  # noqa: BLE001 - numbers the simulator cannot run are a wrong answer
        got = []
    common = 0
    for a, b in zip(want, got):
        if a != b:
            break
        common += 1
    exact = got == want
    return {"score": round(common / max(len(want), len(got), 1), 4), "passed": exact,
            "checks": {"well_formed": True, "reproduces_log": exact, "actions_in_log": len(want),
                       "matched_in_order": common}}


def _draw(rng: random.Random) -> dict:
    min_conf = round(rng.randrange(46, 61) / 100, 2)
    high_conf = round(min_conf + rng.randrange(4, 13) / 100, 2)
    low = rng.randrange(6, 19) * 0.05
    high = low + rng.randrange(5, 21) * 0.05
    return {"min_conf": min_conf, "high_conf": min(high_conf, 0.72), "risk_low_pct": round(low, 2),
            "risk_high_pct": round(min(high, 2.0), 2), "max_stop_pct": round(rng.randrange(10, 27) / 10, 1),
            "hold_bars": rng.randrange(5, 15), "cooldown": rng.randrange(1, 6)}


def gen_induce(seed: int) -> dict:
    """Redrawn until the log exercises every blank: both risk tiers, a time stop, a stop-out with a
    signal inside the cooldown, and signals turned down on confidence and on stop distance."""
    from .session import _actions
    rng = random.Random(f"induce-{seed}")
    for _ in range(3000):
        base = _session_once(rng, "long")
        truth = _draw(rng)
        fixed = {"leverage": base["hidden"]["rules"]["leverage"], "halt_pct": 60.0}
        task = {"hidden": {"bars": base["hidden"]["bars"], "signals": base["hidden"]["signals"],
                           "public": base["public"], "session_tools": base["tools"], "fixed": fixed}}
        events = replay(task, truth)
        fills = [e for e in events if e["kind"] == "fill"]
        exits = [e for e in events if e["kind"] == "exit"]
        if len(fills) < 8 or any(e["kind"] == "reject" for e in events):
            continue
        if not any(e["reason"] == "close" for e in exits) or sum(e["reason"] == "stop" for e in exits) < 2:
            continue
        taken_conf = set()
        sig = base["hidden"]["signals"]
        for f in fills:
            c = [s for s in sig.get(str(f["at"]), []) if s["side"] == f["side"]]
            taken_conf.update(s["confidence"] >= truth["high_conf"] for s in c)
        if taken_conf != {True, False}:
            continue
        break
    else:
        raise RuntimeError("no induce task found")
    m, bars = Market(**base["public"]["market"]), base["hidden"]["bars"]
    horizon, first, equity = base["public"]["horizon"], HISTORY - 1, base["public"]["equity"]
    log = []
    for e in events:
        if e["kind"] == "fill":
            log.append(f"bar {e['at']}: order {e['side']} size {e['size']:g} leverage {e['leverage']:g} stop "
                       f"{e['stop']:g} target {e['take_profit']:g}; equity before the order "
                       f"{e['equity_before']:.2f}; filled at {e['price']:g} on bar {e['fill_bar']}")
        elif e["kind"] == "set_stop":
            log.append(f"bar {e['at']}: stop moved to {e['stop']:g}")
        elif e["kind"] == "exit":
            how = {"close": "closed by the desk, filled at the next bar's open", "stop": "exit at stop",
                   "take_profit": "exit at target"}.get(e["reason"], e["reason"])
            log.append(f"bar {e['at']}: {how}, price {e['price']:g}, pnl {e['pnl']:.4f}")
    prompt = (
        f"{RULES}\n\n{_spec(m)}\n\n"
        "Orders and closes fill at the open of the next bar. Inside a bar the stop is checked before the "
        "target. If price opens beyond a stop or target, the exit fills at the open.\n\n"
        f"A desk traded {m.name} from bar {first} to bar {first + horizon} with {equity:.0f} USDC. It followed "
        "the rulebook below without a single mistake, but seven numbers in the rulebook are hidden, marked "
        "[A] to [G]. You have every signal, every bar and the desk's full log. Work out the hidden numbers.\n\n"
        "More than one set of numbers may fit. Any set is correct if the rulebook, run with your numbers on "
        "these signals and bars, produces exactly this log: the same orders on the same bars with the same "
        "size, stop and target, the same stop moves and the same closes.\n\n"
        "=== Rulebook ===\n"
        "After each bar, in this order:\n"
        "1. Time stop. If a position is open and the current bar is fill_bar + [A], close it.\n"
        "2. Breakeven. Otherwise, if a position is open, its stop has not been moved yet, and this bar's close "
        "is at least 1R in its favour from the fill price (R = distance between fill price and the original "
        "stop), move the stop to the fill price rounded to the nearest tick.\n"
        "3. Entry. If the desk is flat (including just after a time-stop close), look at the signals issued "
        "on this bar. A signal is eligible if its confidence is at least [B] and its stop distance is at most "
        "[C]%. No signal is eligible on a bar where a position exited at its stop, or on the [D] bars after "
        "such a bar. No signal is eligible on the last two bars of the session. Take the eligible signal with "
        "the highest confidence (lowest id on a tie) by placing an order now; ignore the rest.\n"
        "Orders:\n"
        "4. Stop = last close moved against the trade by the signal's stop distance, rounded to the nearest "
        "tick. Target = last close moved in favour by target multiple x (last close x stop distance), rounded "
        "to the nearest tick.\n"
        "5. Size = the largest lot multiple whose risk, measured from the last close as the entry, is at most "
        "[E]% of current equity when confidence is at least [F], and [G]% otherwise. Risk includes the "
        f"closing fee, as in the rules above. Leverage is always {fixed['leverage']}x.\n"
        "6. The desk never acts on a signal late, never moves a stop except by rule 2, never closes except by "
        "rule 1.\n\n"
        "What is known about the hidden numbers: [A] and [D] are whole numbers of bars; [B] and [F] have two "
        "decimals and [F] is greater than [B]; [C] has one decimal; [E] and [G] are multiples of 0.05 and [E] "
        "is greater than [G].\n\n"
        "=== Signals (bar id side stop_pct target_multiple confidence) ===\n"
        + "\n".join(f"{b} {s['id']} {s['side']} {s['stop_pct']:g} {s['target_r']:g} {s['confidence']:g}"
                    for b in sorted(sig, key=int) for s in sig[b])
        + "\n\n=== Desk log (every order, stop move and exit) ===\n" + "\n".join(log)
        + "\n\n=== Bars (bar open high low close) ===\n" + _bars_table(bars[first - 2:])
        + '\n\nCall submit with {"answer": {"hold_bars": <A>, "min_conf": <B>, "max_stop_pct": <C>, '
          '"cooldown": <D>, "risk_high_pct": <E>, "high_conf": <F>, "risk_low_pct": <G>}}.')
    hidden = dict(task["hidden"], truth=truth, actions=[list(a) for a in _actions(events)])
    return {"family": "induce", "variant": "rules7", "difficulty": "judgment", "tier": "judgment",
            "tools": ["calc", "submit"], "max_steps": 600, "prompt": prompt, "hidden": hidden}


def build_induce(seed: int = 0, n: int = 8) -> list:
    out = []
    for i in range(n):
        t = gen_induce(seed * 1000 + i)
        t["id"] = f"induce-rules7-{seed * 1000 + i:04d}"
        out.append(t)
    return out
