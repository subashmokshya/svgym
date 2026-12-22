"""The desk-session family: a rulebook followed bar by bar.

`policy` is the rulebook written as an agent that sees only tool replies. The
grader replays it on a fresh copy of the task to get the one correct list of
actions, then compares the agent's own actions with that list.
"""
from __future__ import annotations

from .sim import Market, round_step
from .tasks import HISTORY, size_for_risk


def policy(ep):
    t = ep.task
    r, m = t["hidden"]["rules"], Market(**t["public"]["market"])
    start_equity = t["public"]["equity"]
    halt_at = start_equity * (1 - r["halt_pct"] / 100)
    fill = None            # the open position's fill reply
    moved = False
    block_until = -1       # no entries on bars <= this
    while True:
        obs = yield {"tool": "wait", "args": {"bars": 1}}
        bar, last = obs["bar"], obs["bars"][-1][4] if obs["bars"] else None
        if last is None:
            break
        exits = [e for e in obs["events"] if e["kind"] == "exit"]
        if exits:
            fill = None
            if any(e["reason"] == "stop" for e in exits):
                block_until = bar + r["cooldown"]
            if obs["equity"] <= halt_at:
                break
        if obs["bars_left"] == 0:
            break
        if fill and bar == fill["fill_bar"] + r["hold_bars"]:
            yield {"tool": "close", "args": {}}
            fill = None
            if (yield {"tool": "get_state", "args": {}})["equity"] <= halt_at:
                break
        elif fill and not moved:
            sign = 1 if fill["side"] == "long" else -1
            if sign * (last - fill["price"]) >= abs(fill["price"] - fill["stop"]) - 1e-12:
                moved = True
                yield {"tool": "set_stop", "args": {"stop": round_step(fill["price"], m.tick)}}
        if fill is None and bar > block_until and obs["bars_left"] >= 2:
            ok = [s for s in obs["signals"] if s["bar"] == bar and s["confidence"] >= r["min_conf"]
                  and s["stop_pct"] <= r["max_stop_pct"]]
            if ok:
                s = sorted(ok, key=lambda x: (-x["confidence"], int(x["id"][1:])))[0]
                sign = 1 if s["side"] == "long" else -1
                dist = last * s["stop_pct"] / 100
                stop = round_step(last - sign * dist, m.tick)
                tp = round_step(last + sign * s["target_r"] * dist, m.tick)
                risk = r["risk_high"] if s["confidence"] >= r["high_conf"] else r["risk_low"]
                equity = (yield {"tool": "get_state", "args": {}})["equity"]
                size = size_for_risk(m, equity, risk, last, stop, r["leverage"])
                got = yield {"tool": "place_order", "args": {"side": s["side"], "size": size,
                                                             "leverage": r["leverage"], "stop": stop,
                                                             "take_profit": tp}}
                if got.get("kind") == "fill":
                    fill, moved = got, False
    yield {"tool": "finish", "args": {}}


def _actions(events: list) -> list:
    out = []
    for e in events:
        if e["kind"] == "fill":
            out.append(("order", e["at"], e["side"], e["size"], e["leverage"], e["stop"], e["take_profit"]))
        elif e["kind"] == "set_stop":
            out.append(("set_stop", e["at"], e["stop"]))
        elif e["kind"] == "exit" and e["reason"] == "close":
            out.append(("close", e["at"]))
    return out


def expected_actions(task: dict, trace: list | None = None) -> list:
    from .agents import _run
    from .env import Episode
    ep = Episode(task)
    ep.grading = True
    ep.trace = trace
    _run(ep, policy_for(task))
    return _actions(ep.sim.events)


def grade_session(task: dict, sim, finished: bool) -> dict:
    if getattr(sim, "_expected", None) is None:
        # replay on a separate episode; the flag stops this from recursing
        if task.get("_replaying"):
            return {"score": 1.0, "passed": True, "checks": {}}
        clone = dict(task, _replaying=True)
        sim._expected = expected_actions(clone)
    want, got = sim._expected, _actions(sim.events)
    rejects = sum(1 for e in sim.events if e["kind"] == "reject")
    common = 0
    for a, b in zip(want, got):       # credit stops at the first wrong action: later ones depend on it
        if a != b:
            break
        common += 1
    denom = max(len(want), len(got), 1)
    exact = want == got
    return {"score": round(common / denom, 4), "passed": exact and finished and rejects == 0,
            "checks": {"actions_expected": len(want), "actions_taken": len(got), "matched_in_order": common,
                       "rejected_calls": rejects, "finished": finished}}


# ── expert rulebook ──────────────────────────────────────────────────────
def policy_expert(ep):
    """Adds to the base rulebook: reversal on a strong opposite signal, a trailing stop after
    breakeven, and risk halved in high volatility and again after two losses in a row."""
    t = ep.task
    r, m = t["hidden"]["rules"], Market(**t["public"]["market"])
    halt_at = t["public"]["equity"] * (1 - r["halt_pct"] / 100)
    trace = getattr(ep, "trace", None)
    mut = getattr(ep, "mut", None) or {}     # {bar: kind}: deliberate rule breaks, for the audit family
    fill, moved, cur, block_until, streak = None, False, None, -1, 0

    def note(kind, margin=None):
        if trace is not None:
            trace.append((kind, margin))

    while True:
        obs = yield {"tool": "wait", "args": {"bars": 1}}
        if not obs["bars"]:
            break
        bar, last = obs["bar"], obs["bars"][-1][4]
        exits = [e for e in obs["events"] if e["kind"] == "exit"]
        for e in exits:
            fill = None
            streak = streak + 1 if e.get("pnl", -1) < 0 else 0
            if e["reason"] == "stop":
                block_until = bar + r["cooldown"]
        if exits and obs["equity"] <= halt_at:
            break
        if obs["bars_left"] == 0:
            break
        sigs = [s for s in obs["signals"] if s["bar"] == bar and s["confidence"] >= r["min_conf"]
                and s["stop_pct"] <= r["max_stop_pct"]]
        if fill:
            timed = bar == fill["fill_bar"] + r["hold_bars"]
            rev = [s for s in sigs if s["side"] != fill["side"] and s["confidence"] >= r["rev_conf"]]
            sign = 1 if fill["side"] == "long" else -1
            R = abs(fill["price"] - fill["stop"])
            if rev and not timed:
                note("opp:skip_reversal", bar)
            if (timed or rev) and not (rev and not timed and mut.get(bar) == "skip_reversal"):
                got = yield {"tool": "close", "args": {}}
                note("timed" if timed else "reversal")
                streak = streak + 1 if got["pnl"] < 0 else 0
                fill = None
                if (yield {"tool": "get_state", "args": {}})["equity"] <= halt_at:
                    break
            elif not moved:
                gap = sign * (last - fill["price"]) - R
                note("be_check", abs(gap) / m.tick)
                if gap >= 0:
                    moved, cur = True, round_step(fill["price"], m.tick)
                    yield {"tool": "set_stop", "args": {"stop": cur}}
            else:
                cand = round_step(last - sign * R, m.tick)
                if sign * (cand - cur) > m.tick / 2:
                    cur = cand
                    note("trail")
                    yield {"tool": "set_stop", "args": {"stop": cur}}
        can = fill is None and obs["bars_left"] >= 2 and bool(sigs)
        cooling = bar <= block_until
        if can:
            note("opp:cooldown_entry" if cooling else "opp:skip_entry", bar)
        if can and (mut.get(bar) == "cooldown_entry" if cooling else mut.get(bar) != "skip_entry"):
            ranked = sorted(sigs, key=lambda x: (-x["confidence"], int(x["id"][1:])))
            if len(ranked) > 1:
                note("opp:wrong_pick", bar)
            s = ranked[1] if len(ranked) > 1 and mut.get(bar) == "wrong_pick" else ranked[0]
            sign = 1 if s["side"] == "long" else -1
            dist = last * s["stop_pct"] / 100
            note("opp:bad_stop", bar)
            if mut.get(bar) == "bad_stop":
                dist *= 1.5
            stop = round_step(last - sign * dist, m.tick)
            tp = round_step(last + sign * s["target_r"] * (last * s["stop_pct"] / 100), m.tick)
            base = risk = r["risk_high"] if s["confidence"] >= r["high_conf"] else r["risk_low"]
            recent = (yield {"tool": "get_bars", "args": {"last_n": 10}})["bars"]
            vol = sum(b[2] - b[3] for b in recent) / len(recent) / last * 100
            note("vol", abs(vol - r["vol_limit"]) / r["vol_limit"])
            if vol > r["vol_limit"]:
                risk *= 0.5
                note("half_vol")
            if streak >= 2:
                risk *= 0.5
                note("half_streak")
            if risk != base:
                note("opp:no_halve", bar)
                if mut.get(bar) == "no_halve":
                    risk = base
            equity = (yield {"tool": "get_state", "args": {}})["equity"]
            size = size_for_risk(m, equity, risk, last, stop, r["leverage"])
            got = yield {"tool": "place_order", "args": {"side": s["side"], "size": size, "leverage": r["leverage"],
                                                         "stop": stop, "take_profit": tp}}
            if got.get("kind") == "fill":
                fill, moved, cur = got, False, got["stop"]
    yield {"tool": "finish", "args": {}}


def policy_for(task: dict):
    return policy_expert if task["hidden"]["rules"].get("expert") else policy
