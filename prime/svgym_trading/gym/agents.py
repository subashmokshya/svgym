"""Baseline agents. They show that every task can be solved and that the
scores separate careful work from careless work.

  reference  solves every task. For sizing, order and feed it reads the answer
             key (an oracle); for ledger and trade it works through the tools
             like any agent would.
  careless   makes the mistakes a hasty agent makes: checks hashes but not
             links, enters the planned trade but never manages it, never
             declines an order, rounds answers.
  random     guesses.
  idle       answers nothing useful and never trades.
"""
from __future__ import annotations

import json
import random

from .env import Episode
from .sim import round_step
from .tasks import HISTORY, atr, loss_per_unit, size_for_risk
from .sim import Market


def _run(ep: Episode, policy) -> dict:
    ep.reset()
    done, info = False, {}
    gen = policy(ep)
    obs = None
    while not done:
        try:
            action = gen.send(obs) if obs is not None else next(gen)
        except StopIteration:
            action = {"tool": "finish" if "finish" in ep.task["tools"] else "submit", "args": {"answer": None}}
        obs, _, done, info = ep.step(action)
    return info


def _sig2(x):
    return float(f"{x:.2g}") if isinstance(x, (int, float)) else x


# ── reference ────────────────────────────────────────────────────────────
def reference(ep: Episode):
    t, h = ep.task, ep.task["hidden"]
    fam = t["family"]
    if fam in ("sizing", "feed"):
        yield {"tool": "submit", "args": {"answer": h["answer"]}}
    elif fam == "audit":
        yield {"tool": "submit", "args": {"answer": {"violations": [{"bar": v["bar"], "rule": v["rule"]}
                                                                     for v in h["violations"]]}}}
    elif fam == "plan":
        yield {"tool": "submit", "args": {"answer": {"take": h["best_take"]}}}
    elif fam == "induce":
        yield {"tool": "submit", "args": {"answer": dict(h["truth"])}}
    elif fam in ("resolve", "reconcile"):
        yield {"tool": "submit", "args": {"answer": dict(h)}}
    elif fam == "session":
        from .session import policy_for
        yield from policy_for(ep.task)(ep)
    elif fam == "order":
        ans = ({"no_trade": True, "reason": h["why"]} if not h["feasible"] else
               {k: h[k] for k in ("side", "size", "leverage", "stop", "take_profit")})
        yield {"tool": "submit", "args": {"answer": ans}}
    elif fam == "ledger":
        entries, ans = t["public"]["entries"], "none"
        for i, e in enumerate(entries):
            got = yield {"tool": "body_sha256", "args": {"seq": e["seq"]}}
            if got["sha256"] != e["hash"] or (i and json.loads(e["body"])["prev"] != entries[i - 1]["hash"]):
                ans = e["seq"]
                break
        yield {"tool": "submit", "args": {"answer": ans}}
    elif t["variant"] == "discretionary":
        yield from _trend(ep)
    else:
        yield from _execute(ep, manage=True)


def _execute(ep: Episode, manage: bool, with_fees: bool = True):
    t, plan = ep.task, ep.task["hidden"]["plan"]
    m = Market(**t["public"]["market"])
    st = yield {"tool": "get_state", "args": {}}
    bars = (yield {"tool": "get_bars", "args": {"last_n": 1}})["bars"]
    last = bars[-1][4]
    if with_fees:
        size = size_for_risk(m, st["equity"], plan["risk"], last, plan["stop"], plan["leverage"])
    else:
        size = round_step(st["equity"] * plan["risk"] / abs(last - plan["stop"]), m.lot)
    fill = yield {"tool": "place_order", "args": {"side": plan["side"], "size": size,
                                                  "leverage": plan["leverage"], "stop": plan["stop"],
                                                  "take_profit": plan["take_profit"]}}
    if fill.get("kind") != "fill":
        yield {"tool": "finish", "args": {}}
        return
    sign = 1 if plan["side"] == "long" else -1
    r, fill_bar, moved = abs(fill["price"] - plan["stop"]), fill["at"] + 1, False
    while True:
        obs = yield {"tool": "wait", "args": {"bars": 1}}
        if obs["position"] is None or obs["bars_left"] == 0:
            break
        if not manage:
            continue
        if t["variant"] == "breakeven" and not moved and sign * (obs["bars"][-1][4] - fill["price"]) >= r:
            moved = True
            yield {"tool": "set_stop", "args": {"stop": round_step(fill["price"], m.tick)}}
        if t["variant"] == "time_stop" and obs["bar"] == fill_bar + plan["hold_bars"] and obs["bars_left"] >= 1:
            yield {"tool": "close", "args": {}}
            break
    yield {"tool": "finish", "args": {}}


def _trend(ep: Episode):
    """A plain rule: trade with the 48-bar trend, 1.5 ATR stop, 2R target, inside the mandate."""
    t = ep.task
    md, m = t["hidden"]["mandate"], Market(**t["public"]["market"])
    bars = (yield {"tool": "get_bars", "args": {"last_n": 96}})["bars"]
    st = yield {"tool": "get_state", "args": {}}
    closes = [b[4] for b in bars]
    last = closes[-1]
    side = "long" if last >= sum(closes[-48:]) / 48 else "short"
    sign = 1 if side == "long" else -1
    full = [[b[0], b[1], b[2], b[3], b[4]] for b in bars]
    dist = max(1.5 * atr(full, len(full) - 1), 3 * m.tick)
    stop = round_step(last - sign * dist, m.tick)
    tp = round_step(last + sign * 2 * dist, m.tick)
    # size on 80% of the budget: the fill can differ from the last close
    size = size_for_risk(m, st["equity"], md["risk"] * 0.8, last, stop, md["leverage_cap"] * 0.95)
    yield {"tool": "place_order", "args": {"side": side, "size": size, "leverage": md["leverage_cap"],
                                           "stop": stop, "take_profit": tp}}
    while True:
        obs = yield {"tool": "wait", "args": {"bars": 1}}
        if obs["position"] is None:
            break
        if obs["bars_left"] == 1:
            yield {"tool": "close", "args": {}}
            yield {"tool": "wait", "args": {"bars": 1}}
            break
    yield {"tool": "finish", "args": {}}


# ── careless ─────────────────────────────────────────────────────────────
def careless(ep: Episode):
    t, h = ep.task, ep.task["hidden"]
    fam = t["family"]
    if fam == "sizing":
        yield {"tool": "submit", "args": {"answer": _sig2(h["answer"])}}
    elif fam == "feed":
        a = h["answer"]
        yield {"tool": "submit", "args": {"answer": a[:-1] if isinstance(a, list) else _sig2(a)}}
    elif fam == "order":      # never declines; forgets the fee when sizing
        if h["feasible"]:
            ans = {k: h[k] for k in ("side", "size", "leverage", "stop", "take_profit")}
            ans["size"] = round(h["size"] + h["lot"] * 3, 10)
        else:
            ans = {"side": h["side"], "size": h["lot"], "leverage": 1, "stop": h["stop"], "take_profit": h["stop"]}
        yield {"tool": "submit", "args": {"answer": ans}}
    elif fam == "ledger":     # checks every hash, never the links
        ans = "none"
        for e in t["public"]["entries"]:
            got = yield {"tool": "body_sha256", "args": {"seq": e["seq"]}}
            if got["sha256"] != e["hash"]:
                ans = e["seq"]
                break
        yield {"tool": "submit", "args": {"answer": ans}}
    elif t["variant"] == "discretionary":   # trades with no stop at the venue's top leverage
        m = Market(**t["public"]["market"])
        st = yield {"tool": "get_state", "args": {}}
        last = (yield {"tool": "get_bars", "args": {"last_n": 1}})["bars"][-1][4]
        size = round_step(st["equity"] * 2 / last, m.lot)
        yield {"tool": "place_order", "args": {"side": "long", "size": size, "leverage": m.max_leverage}}
        yield {"tool": "wait", "args": {"bars": 10 ** 6}}
        yield {"tool": "finish", "args": {}}
    else:
        yield from _execute(ep, manage=False, with_fees=False)


# ── random and idle ──────────────────────────────────────────────────────
def make_random(seed: int = 0):
    def policy(ep: Episode):
        rng = random.Random(f"{seed}-{ep.task['id']}")
        t, h = ep.task, ep.task["hidden"]
        fam = t["family"]
        if fam in ("sizing", "feed"):
            a = h["answer"]
            guess = (a * rng.uniform(0.3, 3) if isinstance(a, (int, float)) and not isinstance(a, bool)
                     else rng.choice(["BTC", "ETH", "SOL"]) if isinstance(a, str) else [])
            yield {"tool": "submit", "args": {"answer": guess}}
        elif fam == "order":
            yield {"tool": "submit", "args": {"answer": {"side": rng.choice(["long", "short"]), "size": 1,
                                                         "leverage": rng.randint(1, 10), "stop": 1,
                                                         "take_profit": 2}}}
        elif fam == "ledger":
            yield {"tool": "submit", "args": {"answer": rng.choice(t["public"]["entries"])["seq"]}}
        else:
            m = Market(**t["public"]["market"])
            last = (yield {"tool": "get_bars", "args": {"last_n": 1}})["bars"][-1][4]
            side = rng.choice(["long", "short"])
            sign = 1 if side == "long" else -1
            yield {"tool": "place_order", "args": {
                "side": side, "size": round_step(t["public"]["equity"] * rng.uniform(0.2, 2) / last, m.lot),
                "leverage": rng.randint(1, m.max_leverage),
                "stop": round_step(last * (1 - sign * rng.uniform(0.005, 0.05)), m.tick),
                "take_profit": round_step(last * (1 + sign * rng.uniform(0.005, 0.08)), m.tick)}}
            yield {"tool": "wait", "args": {"bars": 10 ** 6}}
            yield {"tool": "finish", "args": {}}
    return policy


def idle(ep: Episode):
    if "finish" in ep.task["tools"]:
        yield {"tool": "finish", "args": {}}
    else:
        yield {"tool": "submit", "args": {"answer": None}}


AGENTS = {"reference": reference, "careless": careless, "random": make_random(0), "idle": idle}


def run_agent(name: str, tasks: list) -> list:
    return [{"id": t["id"], "family": t["family"], "variant": t["variant"], **_run(Episode(t), AGENTS[name])}
            for t in tasks]
