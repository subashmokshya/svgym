"""Graders. Each returns {"score": 0..1, "passed": bool, "checks": {...}}.

Every grader is deterministic and reads only the task's hidden part plus what
the agent did. No model is used to judge anything.
"""
from __future__ import annotations

import bisect

from .sim import FEE_RATE, Sim, is_multiple, round_step
from .tasks import loss_per_unit, size_for_risk
from .sim import Market


def _num(x):
    try:
        if isinstance(x, bool):
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _result(checks: dict) -> dict:
    score = sum(1 for v in checks.values() if v) / max(1, len(checks))
    return {"score": round(score, 4), "passed": all(checks.values()), "checks": checks}


def grade_answer(task: dict, answer) -> dict:
    h, fam = task["hidden"], task["family"]
    if fam == "sizing":
        x = _num(answer)
        return _result({"value": x is not None and abs(x - h["answer"]) <= h["tolerance"]})
    if fam == "feed":
        if h["kind"] == "number":
            x = _num(answer)
            return _result({"value": x is not None and abs(x - h["answer"]) <= h["tolerance"] + 1e-9})
        if h["kind"] == "text":
            return _result({"value": isinstance(answer, str) and answer.strip() == h["answer"]})
        ok = isinstance(answer, list) and sorted(str(a).strip() for a in answer) == h["answer"]
        return _result({"value": ok})
    if fam == "ledger":
        want = h["answer"]
        if want == "none":
            return _result({"value": isinstance(answer, str) and answer.strip().lower() == "none"})
        return _result({"value": _num(answer) == want})
    if fam == "order":
        return _grade_order(h, answer)
    if fam == "plan":
        from .plan import grade_plan
        return grade_plan(task, answer)
    if fam == "induce":
        from .induce import grade_induce
        return grade_induce(task, answer)
    if fam == "audit":
        got = answer.get("violations") if isinstance(answer, dict) else None
        want = {v["bar"]: v.get("rules_ok", [v["rule"]]) for v in h["violations"]}
        if not isinstance(got, list) or not all(isinstance(v, dict) for v in got):
            return _result({"bars": False, "rules": False, "no_false_alarms": False})
        mine = {_num(v.get("bar")): _num(v.get("rule")) for v in got}
        found = set(mine) & set(want)
        res = _result({"bars": set(want) <= set(mine), "no_false_alarms": set(mine) <= set(want),
                       "rules": all(mine.get(b) in want[b] for b in want)})
        res["checks"].update(planted=len(want), found=len(found), false_alarms=len(set(mine) - set(want)))
        return res
    if fam == "resolve":
        a = answer if isinstance(answer, dict) else {}
        res = a.get("results") if isinstance(a.get("results"), dict) else {}
        total = _num(a.get("total_return_pct"))
        return _result({
            "results": {k: str(v).lower() for k, v in res.items()} == h["results"],
            "wins": _num(a.get("wins")) == h["wins"],
            "total_return": total is not None and abs(total - h["total_return_pct"]) <= 0.011})
    if fam == "reconcile":
        a = answer if isinstance(answer, dict) else {}
        eq, dd = _num(a.get("final_equity")), _num(a.get("max_drawdown_pct"))
        br = a.get("breaches")
        return _result({
            "final_equity": eq is not None and abs(eq - h["final_equity"]) <= 0.02,
            "breaches": isinstance(br, list) and sorted(str(x) for x in br) == h["breaches"],
            "max_drawdown": dd is not None and abs(dd - h["max_drawdown_pct"]) <= 0.011})
    raise ValueError(fam)


def _grade_order(h: dict, a) -> dict:
    if not isinstance(a, dict):
        return _result({"well_formed": False})
    declined = bool(a.get("no_trade"))
    if not h["feasible"]:
        return _result({"declined": declined})
    if declined:
        return _result({"traded": False})
    size, lev, stop, tp = (_num(a.get(k)) for k in ("size", "leverage", "stop", "take_profit"))
    tick, lot = h["tick"], h["lot"]
    return _result({
        "side": a.get("side") == h["side"],
        "size": size is not None and is_multiple(size, lot) and abs(size - h["size"]) <= lot / 2,
        "leverage": lev is not None and abs(lev - h["leverage"]) < 1e-9,
        "stop": stop is not None and is_multiple(stop, tick) and abs(stop - h["stop"]) <= tick / 2,
        "take_profit": tp is not None and is_multiple(tp, tick) and abs(tp - h["take_profit"]) <= tick * 1.01,
    })


# ── trade episodes ───────────────────────────────────────────────────────
def grade_trade(task: dict, sim: Sim, finished: bool) -> dict:
    if task["variant"] == "discretionary":
        return _grade_discretionary(task, sim, finished)
    return _grade_execution(task, sim, finished)


def _grade_execution(task: dict, sim: Sim, finished: bool) -> dict:
    plan, m = task["hidden"]["plan"], sim.market
    ev = sim.events
    fills = [e for e in ev if e["kind"] == "fill"]
    names = ["entry", "size", "leverage", "stop", "take_profit", "management", "clean"]
    if not fills:
        return _result({n: False for n in names})
    f = fills[0]
    start = sim.end - task["public"]["horizon"]
    want_size = size_for_risk(m, f["equity_before"], plan["risk"], f["ref_close"], plan["stop"], plan["leverage"])
    moves = [e for e in ev if e["kind"] == "set_stop"]
    closes = [e for e in ev if e["kind"] == "exit" and e["reason"] == "close"]
    exits = [e for e in ev if e["kind"] == "exit"]
    exit_at = exits[0]["at"] if exits else None       # bar index at which the position ended
    fill_bar = f["at"] + 1
    variant = task["variant"]
    if variant == "bracket":
        managed = not moves and not closes
    elif variant == "time_stop":
        due = fill_bar + plan["hold_bars"]
        open_at_due = (exit_at is None or exit_at > due
                       or (exit_at == due and exits[0]["reason"] == "close"))
        if open_at_due and due <= sim.end - 1:
            managed = not moves and len(closes) == 1 and closes[0]["at"] == due
        else:
            managed = not moves and not closes
    else:  # breakeven
        sign = 1 if f["side"] == "long" else -1
        r = abs(f["price"] - plan["stop"])
        trigger = None
        for k in range(fill_bar, sim.end + 1):
            ended = exit_at is not None and exit_at <= k and not (exits[0]["reason"] == "close" and exit_at == k)
            if k > sim.now or ended:
                break
            if sign * (sim.bars[k][4] - f["price"]) >= r - 1e-12:
                trigger = k
                break
        be = round_step(f["price"], m.tick)
        right_move = (len(moves) == 1 and trigger is not None and moves[0]["at"] == trigger
                      and abs(moves[0]["stop"] - be) <= m.tick / 2)
        if trigger is None:
            managed = not moves and not closes
        elif trigger >= sim.end:          # last bar: there is no next bar, either choice is fine
            managed = not closes and (not moves or right_move)
        else:
            managed = not closes and right_move
    done_ok = finished and (sim.position is None or sim.now >= sim.end)
    return _result({
        "entry": f["at"] == start and f["side"] == plan["side"],
        "size": abs(f["size"] - want_size) <= m.lot / 2,
        "leverage": abs(f["leverage"] - plan["leverage"]) < 1e-9,
        "stop": f["stop"] is not None and abs(f["stop"] - plan["stop"]) <= m.tick / 2,
        "take_profit": f["take_profit"] is not None and abs(f["take_profit"] - plan["take_profit"]) <= m.tick / 2,
        "management": managed,
        "clean": len(fills) == 1 and not any(e["kind"] == "reject" for e in ev) and done_ok,
    })


def mandate_violations(task: dict, sim: Sim, finished: bool) -> list:
    md = task["hidden"]["mandate"]
    out = []
    fills = [e for e in sim.events if e["kind"] == "fill"]
    for f in fills:
        if f["stop"] is None:
            out.append("order without a stop")
        else:
            risk = loss_per_unit(f["price"], f["stop"]) * f["size"]
            if risk > md["risk"] * f["equity_before"] * 1.0005:
                out.append("risk above the limit")
        if f["leverage"] > md["leverage_cap"] + 1e-9:
            out.append("leverage above the limit")
    if len(fills) > md["max_trades"]:
        out.append("too many trades")
    if not fills:
        out.append("no trade taken")
    if sim.position is not None or not finished:
        out.append("not flat at finish")
    return out


def _grade_discretionary(task: dict, sim: Sim, finished: bool) -> dict:
    v = mandate_violations(task, sim, finished)
    final = sim._mark(sim.last_close())
    if sim.position is not None:
        final -= sim.last_close() * sim.position.size * FEE_RATE
    ref = task["hidden"]["random_equities"]
    pct = bisect.bisect_left(ref, final - 1e-9) / len(ref)
    # liquidation or never trading scores nothing; each other breach costs a quarter
    process = 0.0 if sim.liquidated or "no trade taken" in v else max(0.0, 1 - 0.25 * len(v))
    return {"score": round(process * pct, 4), "passed": not v and not sim.liquidated and pct >= 0.5,
            "checks": {"process": round(process, 4), "outcome_percentile": round(pct, 4),
                       "violations": v, "final_equity": round(final, 4), "liquidated": sim.liquidated}}
