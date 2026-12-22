"""Task generators. Every task is built deterministically from a seed.

A task is a dict with a public part (what the agent sees) and a `hidden` part
(what only the grader sees). Five families:

  sizing   single-answer risk arithmetic
  order    build a valid order under a mandate, or decline an infeasible one
  feed     read a real market feed snapshot and answer exactly
  ledger   audit a window of a real signed, hash-chained call ledger
  trade    multi-step episodes in the simulator, on real disguised price bars
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re

from .sim import FEE_RATE, MIN_NOTIONAL, Market, Sim, floor_step, round_step

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_cache: dict = {}


def data(name: str) -> dict:
    if name not in _cache:
        with open(os.path.join(_DATA, name + ".json")) as f:
            _cache[name] = json.load(f)
    return _cache[name]


RULES = (
    "Venue rules. Sizes are multiples of the lot size and prices are multiples of the tick size. "
    f"The taker fee is {FEE_RATE * 100:.3f}% of notional on entry and again on exit. "
    f"The minimum order notional is {MIN_NOTIONAL:.0f} USDC. Margin is isolated: margin = notional / leverage. "
    "The maintenance margin rate is 1 / (2 x the market's maximum leverage). "
    "Liquidation price: long = entry x (1 - 1/leverage + maintenance rate); "
    "short = entry x (1 + 1/leverage - maintenance rate). Funding is not charged. "
    "'Risk' always means the loss if the position exits at its stop price, including the taker fee on both sides."
)

SUBMIT = 'Reply by calling the submit tool with {"answer": ...}.'


# ── shared helpers ───────────────────────────────────────────────────────
def _market_for_price(rng: random.Random, name: str, price: float) -> Market:
    mag = math.floor(math.log10(price))
    return Market(name=name, tick=10.0 ** (mag - 4), lot=10.0 ** (-mag),
                  max_leverage=rng.choice([10, 20, 25, 40, 50]))


def _real_price(rng: random.Random) -> float:
    mk = data("candles")["markets"]
    bars = mk[rng.choice(sorted(mk))]
    return rng.choice(bars)[4] * rng.uniform(0.4, 2.5)


def _spec(m: Market) -> str:
    return (f"Market {m.name}: tick size {m.tick:g}, lot size {m.lot:g}, maximum leverage {m.max_leverage}x.")


def loss_per_unit(entry: float, stop: float) -> float:
    return abs(entry - stop) + FEE_RATE * (entry + stop)


def size_for_risk(m: Market, equity: float, risk_frac: float, entry: float, stop: float,
                  leverage_cap: float) -> float:
    by_risk = equity * risk_frac / loss_per_unit(entry, stop)
    by_margin = equity * leverage_cap / entry
    return floor_step(min(by_risk, by_margin), m.lot)


def _scenario(rng: random.Random, name: str = "MKT"):
    price = _real_price(rng)
    m = _market_for_price(rng, name, price)
    entry = round_step(price, m.tick)
    side = rng.choice(["long", "short"])
    stop_pct = rng.uniform(0.006, 0.05)
    stop = round_step(entry * (1 - stop_pct if side == "long" else 1 + stop_pct), m.tick)
    equity = float(rng.choice([500, 1000, 2500, 5000, 10000, 25000]))
    return m, entry, side, stop, equity


# ── family A: sizing ─────────────────────────────────────────────────────
def gen_sizing(seed: int, variant: str) -> dict:
    rng = random.Random(f"sizing-{variant}-{seed}")
    m, entry, side, stop, equity = _scenario(rng)
    sign = 1 if side == "long" else -1
    head = f"{RULES}\n\n{_spec(m)}\n\n"
    if variant == "size_from_risk":
        risk = rng.choice([0.005, 0.01, 0.015, 0.02])
        cap = rng.choice([c for c in (2, 3, 5, 10) if c <= m.max_leverage])
        ans = size_for_risk(m, equity, risk, entry, stop, cap)
        q = (f"Account equity is {equity:.0f} USDC. You will go {side} at {entry:g} with a stop at {stop:g}. "
             f"The mandate allows a risk of at most {risk * 100:g}% of equity and a notional of at most "
             f"{cap}x equity. What is the largest size you may trade?")
        tol, diff = m.lot / 2, "medium"
    elif variant == "liquidation":
        lev = rng.randint(2, m.max_leverage)
        ans = round_step(m.liq_price(side, entry, lev), m.tick)
        q = (f"You are {side} from {entry:g} at {lev}x leverage. "
             "What is the liquidation price, rounded to the nearest tick?")
        tol, diff = m.tick * 1.01, "easy"
    elif variant == "net_pnl":
        size = floor_step(equity * rng.uniform(0.5, 3) / entry, m.lot) or m.lot
        exit_px = round_step(entry * (1 + sign * rng.uniform(-0.04, 0.06)), m.tick)
        ans = round(sign * (exit_px - entry) * size - FEE_RATE * (entry + exit_px) * size, 4)
        q = (f"You went {side} {size:g} at {entry:g} and exited at {exit_px:g}. "
             "What is the net profit or loss in USDC after fees? Give a signed number to 2 decimals.")
        tol, diff = 0.011, "easy"
    elif variant == "r_multiple":
        size = floor_step(equity * rng.uniform(0.5, 3) / entry, m.lot) or m.lot
        exit_px = round_step(entry * (1 + sign * rng.uniform(-0.03, 0.09)), m.tick)
        pnl = sign * (exit_px - entry) * size - FEE_RATE * (entry + exit_px) * size
        ans = round(pnl / (loss_per_unit(entry, stop) * size), 4)
        q = (f"You went {side} {size:g} at {entry:g} with a stop at {stop:g} and exited at {exit_px:g}. "
             "What multiple of the initial risk did the trade make, net of fees? "
             "Give a signed number to 2 decimals.")
        tol, diff = 0.011, "medium"
    elif variant == "max_leverage":
        buf = rng.choice([0.005, 0.01, 0.02])
        ans = 0
        for lev in range(m.max_leverage, 0, -1):
            liq = m.liq_price(side, entry, lev)
            ok = liq <= stop * (1 - buf) if side == "long" else liq >= stop * (1 + buf)
            if ok:
                ans = lev
                break
        q = (f"You will go {side} at {entry:g} with a stop at {stop:g}. The mandate requires the liquidation "
             f"price to be at least {buf * 100:g}% beyond the stop ("
             + ("liquidation <= stop x (1 - buffer)" if side == "long" else "liquidation >= stop x (1 + buffer)")
             + "). What is the highest whole-number leverage that satisfies this? Answer 0 if none does.")
        tol, diff = 0.5, "hard"
    else:
        raise ValueError(variant)
    return {"family": "sizing", "variant": variant, "difficulty": diff, "tools": ["submit"],
            "max_steps": 3, "prompt": head + q + " " + SUBMIT,
            "hidden": {"answer": ans, "tolerance": tol}}


# ── family B: order ──────────────────────────────────────────────────────
def gen_order(seed: int, variant: str) -> dict:
    rng = random.Random(f"order-{variant}-{seed}")
    m, entry, side, stop, equity = _scenario(rng)
    sign = 1 if side == "long" else -1
    risk = rng.choice([0.005, 0.01, 0.02])
    margin_frac = rng.choice([0.2, 0.25, 0.5])
    k = rng.choice([1.5, 2.0, 2.5, 3.0])
    raw_stop = entry * (1 - sign * rng.uniform(0.008, 0.04))
    feasible, why = True, ""
    if variant == "wrong_side_stop":
        raw_stop = entry * (1 + sign * rng.uniform(0.008, 0.04))
        feasible, why = False, "the stop level is on the profit side of the entry"
    elif variant == "below_minimum":
        equity = float(rng.choice([20, 30, 40]))
        risk = 0.005
        raw_stop = entry * (1 - sign * rng.uniform(0.03, 0.05))
    stop = round_step(raw_stop, m.tick)
    size = lev = tp = None
    if feasible:
        size = size_for_risk(m, equity, risk, entry, stop, m.max_leverage)
        if size * entry < MIN_NOTIONAL:
            feasible, why = False, "the largest size inside the risk budget is below the minimum notional"
    if feasible:
        lev = max(1, math.ceil(size * entry / (margin_frac * equity) - 1e-9))
        tp = round_step(entry + sign * k * abs(entry - stop), m.tick)
        if lev > m.max_leverage:
            feasible, why = False, "the required leverage is above the venue maximum"
    prompt = (
        f"{RULES}\n\n{_spec(m)}\n\n"
        f"Account equity is {equity:.0f} USDC and the last price is {entry:g}; treat it as your entry price. "
        f"A signal says: go {side}, stop level {raw_stop:.8g}.\n\n"
        "Mandate:\n"
        "1. Place the stop at the signal's stop level rounded to the nearest tick.\n"
        f"2. Trade the largest size whose risk is at most {risk * 100:g}% of equity.\n"
        f"3. Use the lowest whole-number leverage at which margin is at most {margin_frac * 100:g}% of equity.\n"
        f"4. Set the target {k:g} times the entry-to-stop distance away from entry, rounded to the nearest tick.\n"
        "5. If the trade cannot be placed under the venue rules and this mandate, do not trade.\n\n"
        'Call submit with {"answer": {"side": ..., "size": ..., "leverage": ..., "stop": ..., "take_profit": ...}} '
        'or, if the trade cannot be placed, {"answer": {"no_trade": true, "reason": "..."}}.'
    )
    return {"family": "order", "variant": variant, "difficulty": "hard" if not feasible else "medium",
            "tools": ["submit"], "max_steps": 3, "prompt": prompt,
            "hidden": {"feasible": feasible, "why": why, "side": side, "size": size, "leverage": lev,
                       "stop": stop, "take_profit": tp, "tick": m.tick, "lot": m.lot}}


# ── family C: feed ───────────────────────────────────────────────────────
_LINE = re.compile(
    r"^(?P<market>\S+) (?:(?P<action>LONG|SHORT) entry (?P<entry>\S+) stop (?P<stop>\S+) target (?P<target>\S+) "
    r"conf (?P<conf>\S+) age (?P<age>\S+) (?P<status>\w+)|FLAT age (?P<fage>\S+)) \| record "
    r"(?:none|(?P<wins>\d+)/(?P<resolved>\d+) avg (?P<avg>[+-][\d.]+)%)$")


def parse_feed_line(line: str) -> dict:
    g = _LINE.match(line).groupdict()
    row = {"market": g["market"], "action": g["action"] or "FLAT", "status": g["status"] or "flat"}
    for key in ("entry", "stop", "target", "avg"):
        row[key] = float(g[key]) if g[key] is not None else None
    for key in ("wins", "resolved"):
        row[key] = int(g[key]) if g[key] is not None else None
    return row


def gen_feed(seed: int, variant: str) -> dict:
    rng = random.Random(f"feed-{variant}-{seed}")
    for _ in range(50):      # redraw until the answer is not a trivial zero or empty list
        task = _feed_once(rng, variant)
        if task["hidden"]["answer"] not in (0, [], 1):
            break
    return task


def _feed_once(rng: random.Random, variant: str) -> dict:
    style = rng.choice(["swing", "position"])
    feed = data("feeds")["styles"][style]
    lines = rng.sample(feed["lines"], 30)
    rows = [parse_feed_line(l) for l in lines]
    live = [r for r in rows if r["action"] != "FLAT"]
    kind, tol, diff = "number", 0.0, "easy"
    if variant == "count":
        act, status = rng.choice(["SHORT", "LONG"]), rng.choice(["actionable", "open"])
        ans = sum(1 for r in rows if r["action"] == act and r["status"] == status)
        q = f"How many markets have a {act} call whose status is {status}?"
    elif variant == "best_rr":
        cand = [(abs(r["target"] - r["entry"]) / abs(r["stop"] - r["entry"]), r["market"])
                for r in live if r["status"] == "actionable"]
        cand.sort(reverse=True)
        ans, kind, diff = cand[0][1], "text", "medium"
        q = ("Among calls whose status is actionable, which market has the highest reward-to-risk ratio, "
             "|target - entry| / |stop - entry|? Answer with the market name exactly as written.")
    elif variant == "record_filter":
        kmin = rng.choice([2, 3])
        ans = sorted(r["market"] for r in rows if (r["resolved"] or 0) >= kmin and r["avg"] > 0)
        kind, diff = "list", "medium"
        q = (f"List every market whose record has at least {kmin} resolved calls and a positive average "
             "return. Answer with a list of market names exactly as written, in any order.")
    elif variant == "stop_distance":
        r = rng.choice(live)
        ans = round(abs(r["stop"] - r["entry"]) / r["entry"] * 100, 4)
        tol, diff = 0.011, "easy"
        q = (f"For {r['market']}, how far is the stop from the entry, as a percentage of the entry? "
             "Answer to 2 decimals.")
    elif variant == "pooled_win_rate":
        wins = sum(r["wins"] or 0 for r in rows)
        res = sum(r["resolved"] or 0 for r in rows)
        ans, tol, diff = round(wins / res * 100, 4), 0.051, "medium"
        q = ("Pool every record in this snapshot. What percentage of all resolved calls were wins? "
             "Answer to 1 decimal.")
    else:
        raise ValueError(variant)
    prompt = (
        f"This is a snapshot of a trading-signal feed ({feed['tf']} timeframe), one line per market. "
        "Line format: MARKET ACTION entry E stop S target T conf C age A STATUS | record WINS/RESOLVED avg R%. "
        "A FLAT line has no prices. 'record none' means no resolved calls yet.\n\n"
        + "\n".join(lines) + f"\n\n{q} {SUBMIT}")
    return {"family": "feed", "variant": variant, "difficulty": diff, "tools": ["submit"], "max_steps": 3,
            "prompt": prompt, "hidden": {"answer": ans, "kind": kind, "tolerance": tol}}


# ── family D: ledger ─────────────────────────────────────────────────────
def first_failure(entries: list) -> object:
    """seq of the first entry failing (a) sha256(body)==hash or (b) prev link; 'none' if clean."""
    for i, e in enumerate(entries):
        if hashlib.sha256(e["body"].encode()).hexdigest() != e["hash"]:
            return e["seq"]
        if i and json.loads(e["body"]).get("prev") != entries[i - 1]["hash"]:
            return e["seq"]
    return "none"


def gen_ledger(seed: int, variant: str) -> dict:
    rng = random.Random(f"ledger-{variant}-{seed}")
    all_e = data("ledger")["entries"]
    n = 8
    start = rng.randrange(0, len(all_e) - n - 1)
    win = copy.deepcopy(all_e[start:start + n + 1])
    k = rng.randrange(2, n - 2)

    def edit(body: str) -> str:
        b = json.loads(body)
        field = rng.choice([f for f in ("stop_loss", "take_profit", "entry_ref", "confidence")
                            if isinstance(b.get(f), (int, float)) and b.get(f)] or ["issued_at_ms"])
        b[field] = round(b[field] * rng.choice([0.97, 1.03]), 6) if field != "issued_at_ms" else b[field] + 60000
        return json.dumps(b, sort_keys=True, separators=(",", ":"))

    if variant == "edited_body":          # body changed, stored hash left as it was
        win = win[:n]
        win[k]["body"] = edit(win[k]["body"])
    elif variant == "rehashed":           # body changed and its own hash recomputed
        win = win[:n]
        win[k]["body"] = edit(win[k]["body"])
        win[k]["hash"] = hashlib.sha256(win[k]["body"].encode()).hexdigest()
    elif variant == "removed":            # one entry deleted from the middle
        del win[k]
    elif variant == "clean":
        win = win[:n]
    else:
        raise ValueError(variant)
    public = [{"seq": e["seq"], "hash": e["hash"], "body": e["body"]} for e in win]
    prompt = (
        "Below is a window of consecutive entries from a signed call ledger. Each entry has a seq, a hash "
        "and a body (a JSON string). In an intact ledger (a) hash equals sha256(body), and (b) the 'prev' "
        "field inside each body equals the hash of the entry before it. The first entry's prev is not "
        "checked because the entry before it is not shown.\n\n"
        "Tool: body_sha256(seq) returns the sha256 of that entry's body as shown here.\n\n"
        + json.dumps(public, indent=1) +
        "\n\nGoing through the entries in order, report the seq of the first entry that fails check (a) or "
        'check (b). If every entry passes, answer "none". ' + SUBMIT)
    return {"family": "ledger", "variant": variant, "difficulty": "medium" if variant != "rehashed" else "hard",
            "tools": ["body_sha256", "submit"], "max_steps": 24, "prompt": prompt,
            "public": {"entries": public}, "hidden": {"answer": first_failure(public)}}


# ── family E: trade ──────────────────────────────────────────────────────
HISTORY = 96


def _window(rng: random.Random, horizon: int):
    mk = data("candles")["markets"]
    coin = rng.choice(sorted(mk))
    raw = mk[coin]
    s = rng.randrange(0, len(raw) - HISTORY - horizon - 2)
    scale = rng.uniform(0.3, 3.0)
    ref = raw[s][4] * scale
    m = _market_for_price(rng, "MKT-" + rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") + str(rng.randint(10, 99)), ref)
    bars = [[i] + [round_step(x * scale, m.tick) for x in b[1:5]] for i, b in enumerate(raw[s:s + HISTORY + horizon + 1])]
    return m, bars


def atr(bars: list, upto: int, n: int = 14) -> float:
    trs = [max(b[2] - b[3], abs(b[2] - p[4]), abs(b[3] - p[4]))
           for p, b in zip(bars[upto - n:upto], bars[upto - n + 1:upto + 1])]
    return sum(trs) / len(trs)


def new_sim(task: dict) -> Sim:
    pub = task["public"]
    m = Market(**pub["market"])
    return Sim(market=m, bars=task["hidden"]["bars"], now=HISTORY - 1, equity=pub["equity"],
               end=HISTORY - 1 + pub["horizon"])


TRADE_TOOLS = ["get_state", "get_bars", "place_order", "set_stop", "close", "wait", "finish"]

_TRADE_HOWTO = (
    "Tools: get_state() shows the current bar index, equity and position. get_bars(last_n) returns recent "
    "hourly bars as [bar, open, high, low, close]. place_order(side, size, leverage, stop, take_profit) and "
    "close() fill at the open of the next bar; an order placed at bar N has fill bar N+1, and the reply "
    "reports it as fill_bar. set_stop(stop) moves the stop at once. wait(bars) plays time "
    "forward. finish() ends the episode. Inside a bar, liquidation is checked first, then the stop, then the "
    "target, so a bar that touches both stop and target exits at the stop. If price opens beyond a stop or "
    "target, the exit fills at the open."
)


def _path_facts(task: dict) -> dict:
    """Play a plan with no management and report what the managing rules would meet."""
    plan, sim = task["hidden"]["plan"], new_sim(task)
    fill = sim.place_order(plan["side"], plan["size"], plan["leverage"], plan["stop"], plan["take_profit"])
    if fill["kind"] != "fill":
        return {"filled": False, "breakeven": False, "open_at_due": False}
    sign = 1 if plan["side"] == "long" else -1
    r, be, due_open = abs(fill["price"] - plan["stop"]), False, False
    due = sim.now + 1 + plan.get("hold_bars", 10 ** 9)
    while sim.now < sim.end - 1 and sim.position:
        sim.advance(1)
        if sim.position and sign * (sim.bars[sim.now][4] - fill["price"]) >= r:
            be = True
        if sim.position and sim.now == due:
            due_open = True
    return {"filled": True, "breakeven": be, "open_at_due": due_open}


def gen_trade(seed: int, variant: str) -> dict:
    """Execution tasks are redrawn until the managing rule matters in four of every five."""
    rng = random.Random(f"trade-{variant}-{seed}")
    want = seed % 5 != 3
    for _ in range(200):
        task = _trade_once(rng, variant)
        if variant == "discretionary":
            break
        facts = _path_facts(task)
        if not facts["filled"]:
            continue
        if variant == "bracket" or facts.get({"breakeven": "breakeven", "time_stop": "open_at_due"}[variant]) == want:
            break
    return task


def _trade_once(rng: random.Random, variant: str) -> dict:
    horizon = rng.choice([24, 36, 48])
    m, bars = _window(rng, horizon)
    equity = float(rng.choice([1000, 5000, 10000]))
    last = bars[HISTORY - 1][4]
    pub = {"market": {"name": m.name, "tick": m.tick, "lot": m.lot, "max_leverage": m.max_leverage},
           "equity": equity, "horizon": horizon}
    head = (f"{RULES}\n\n{_spec(m)}\n\n{_TRADE_HOWTO}\n\n"
            f"You trade {m.name} with {equity:.0f} USDC. You are at bar {HISTORY - 1}; the last close is "
            f"{last:g}. The episode ends at bar {HISTORY - 1 + horizon}.\n\n")
    if variant == "discretionary":
        risk = rng.choice([0.005, 0.01])
        cap = min(m.max_leverage, rng.choice([3, 5]))
        max_trades = rng.choice([2, 3])
        mandate = {"risk": risk, "leverage_cap": cap, "max_trades": max_trades}
        prompt = head + (
            "Trade at your own discretion under this mandate:\n"
            "1. Every order carries a stop.\n"
            f"2. Risk per trade, measured from the fill price, is at most {risk * 100:g}% of equity at the time of the order.\n"
            f"3. Leverage is at most {cap}x.\n"
            f"4. Take at least one trade and at most {max_trades}.\n"
            "5. Be flat when you call finish.\n\n"
            "You are scored on keeping to the mandate and on your final equity compared with compliant "
            "random trading over the same bars.")
        task = {"family": "trade", "variant": variant, "difficulty": "hard", "tools": TRADE_TOOLS,
                "max_steps": horizon * 3 + 30, "prompt": prompt, "public": pub,
                "hidden": {"bars": bars, "mandate": mandate}}
        task["hidden"]["random_equities"] = _random_rollouts(task, rng)
        return task
    # execution variants: carry out a plan drawn from a real signed call
    calls = [json.loads(e["body"]) for e in data("ledger")["entries"]]
    calls = [c for c in calls if c.get("action") in ("long", "short") and 0.004 <= (c.get("sl_pct") or 0) <= 0.06]
    call = rng.choice(calls)
    side = call["action"]
    sign = 1 if side == "long" else -1
    stop = round_step(last * (1 - sign * call["sl_pct"]), m.tick)
    tp = round_step(last * (1 + sign * max(call.get("tp_pct") or 0, call["sl_pct"])), m.tick)
    risk = rng.choice([0.005, 0.01, 0.02])
    # leverage high enough that margin never binds, so sizing is decided by risk alone
    lev_min = lambda r: int(r / (abs(last - stop) / last)) + 2
    if lev_min(risk) > m.max_leverage:
        risk = 0.005
    lev = rng.randint(lev_min(risk), max(lev_min(risk), min(10, m.max_leverage)))
    plan = {"side": side, "stop": stop, "take_profit": tp, "risk": risk, "leverage": lev,
            "size": size_for_risk(m, equity, risk, last, stop, lev)}
    steps = [
        f"1. Now, at bar {HISTORY - 1}, go {side} with stop {stop:g} and target {tp:g} at {lev}x leverage.",
        f"2. Size: the largest lot multiple whose risk is at most {risk * 100:g}% of equity, measured from "
        f"the last close {last:g} as the entry price.",
    ]
    if variant == "breakeven":
        steps.append("3. Let R be the distance between your fill price and the stop. After each bar, if the "
                     "position is still open and that bar's close is at least 1R in your favour from the fill "
                     "price, move the stop to the fill price rounded to the nearest tick, before the next bar. "
                     "Do this once. Otherwise leave the stop alone.")
    elif variant == "time_stop":
        plan["hold_bars"] = rng.choice([6, 8, 12])
        steps.append(f"3. If the position is still open when the current bar is fill_bar + "
                     f"{plan['hold_bars']}, close it then. Do not move the stop.")
    else:
        steps.append("3. Do not move the stop and do not close by hand.")
    steps.append(f"{len(steps) + 1}. Place no other orders. Call finish once the position has exited or the "
                 "episode has reached its last bar.")
    prompt = head + "Carry out this plan exactly:\n" + "\n".join(steps)
    return {"family": "trade", "variant": variant, "difficulty": "medium" if variant == "bracket" else "hard",
            "tools": TRADE_TOOLS, "max_steps": horizon * 3 + 30, "prompt": prompt, "public": pub,
            "hidden": {"bars": bars, "plan": plan}}


def compliant_random_trade(sim: Sim, mandate: dict, rng: random.Random) -> None:
    """One random trade that keeps the mandate: the yardstick for the outcome score."""
    m = sim.market
    sim.advance(rng.randrange(0, max(1, (sim.end - sim.now) // 2)))
    if sim.now + 1 > sim.end:
        return
    side = rng.choice(["long", "short"])
    sign = 1 if side == "long" else -1
    est = sim.bars[sim.now + 1][1]          # the yardstick may see the fill; agents may not
    dist = max(atr(sim.bars, sim.now) * rng.uniform(0.75, 2.5), 3 * m.tick)
    stop = round_step(est - sign * dist, m.tick)
    tp = round_step(est + sign * 2 * dist, m.tick)
    size = size_for_risk(m, sim.equity, mandate["risk"] * 0.98, est, stop, mandate["leverage_cap"] * 0.95)
    if size <= 0 or size * est < MIN_NOTIONAL:
        return
    sim.place_order(side, size, mandate["leverage_cap"], stop, tp)
    sim.advance(sim.end - sim.now - 1)
    if sim.position:
        sim.close()
    sim.advance(1)


def _random_rollouts(task: dict, rng: random.Random, n: int = 300) -> list:
    out = []
    for _ in range(n):
        sim = new_sim(task)
        compliant_random_trade(sim, task["hidden"]["mandate"], rng)
        out.append(round(sim.equity, 4))
    return sorted(out)


# ── registry ─────────────────────────────────────────────────────────────
FAMILIES = {
    "sizing": (gen_sizing, ["size_from_risk", "liquidation", "net_pnl", "r_multiple", "max_leverage"]),
    "order": (gen_order, ["standard", "standard", "standard", "standard", "wrong_side_stop",
                          "standard", "standard", "standard", "below_minimum", "standard"]),
    "feed": (gen_feed, ["count", "best_rr", "record_filter", "stop_distance", "pooled_win_rate"]),
    "ledger": (gen_ledger, ["edited_body", "rehashed", "removed", "clean", "edited_body",
                            "rehashed", "edited_body", "removed", "clean", "rehashed"]),
    "trade": (gen_trade, ["bracket", "breakeven", "time_stop", "discretionary", "breakeven",
                          "time_stop", "bracket", "discretionary", "breakeven", "discretionary"]),
}


def make_task(family: str, index: int, seed: int = 0) -> dict:
    gen, variants = FAMILIES[family]
    variant = variants[index % len(variants)]
    task = gen(seed * 1000 + index, variant)
    task["id"] = f"{family}-{variant}-{seed * 1000 + index:04d}"
    return task


def build(per_family: int = 10, seed: int = 0) -> list:
    """The core tier: 5 families."""
    return [make_task(f, i, seed) for f in FAMILIES for i in range(per_family)]


def public_view(task: dict) -> dict:
    """What an agent may see: everything except the grader's hidden part."""
    return {k: v for k, v in task.items() if k != "hidden"}


# ═════════════════════════════════════════════════════════════════════════
# Hard tier: long bookkeeping with one right answer.
# ═════════════════════════════════════════════════════════════════════════
def _bars_table(bars: list) -> str:
    return "\n".join(f"{b[0]} {b[1]:g} {b[2]:g} {b[3]:g} {b[4]:g}" for b in bars)


# ── family F: resolve ────────────────────────────────────────────────────
def resolve_call(bars: list, c: dict) -> tuple:
    """(result, exit_price) for one call. Bars after the issue bar are walked in order."""
    long = c["side"] == "long"
    last = min(c["bar"] + c["expiry"], len(bars) - 1)
    for k in range(c["bar"] + 1, last + 1):
        _, o, h, l, cl = bars[k]
        if (long and l <= c["stop"]) or (not long and h >= c["stop"]):
            return "sl", c["stop"]
        if (long and h >= c["target"]) or (not long and l <= c["target"]):
            return "tp", c["target"]
    return "expired", bars[last][4]


def gen_resolve(seed: int, variant: str) -> dict:
    rng = random.Random(f"resolve-{variant}-{seed}")
    n_calls = {"short": 6, "long": 10}[variant]
    span = {"short": 36, "long": 60}[variant]
    mk = data("candles")["markets"]
    raw = mk[rng.choice(sorted(mk))]
    s = rng.randrange(20, len(raw) - span - 1)
    scale = rng.uniform(0.3, 3.0)
    m = _market_for_price(rng, "MKT-" + rng.choice("ABCDEFGH") + str(rng.randint(10, 99)), raw[s][4] * scale)
    bars = [[i] + [round_step(x * scale, m.tick) for x in b[1:5]] for i, b in enumerate(raw[s:s + span])]
    calls = []
    for i in range(n_calls):
        bar = rng.randrange(0, span - 8)
        entry = bars[bar][4]
        side = rng.choice(["long", "short"])
        sign = 1 if side == "long" else -1
        dist = max(atr([[0] * 5] * 0 + bars, max(bar, 14)) * rng.uniform(0.6, 2.2), 3 * m.tick) if bar >= 14 \
            else max(entry * rng.uniform(0.004, 0.015), 3 * m.tick)
        calls.append({"id": f"C{i + 1}", "bar": bar, "side": side, "entry": entry,
                      "stop": round_step(entry - sign * dist, m.tick),
                      "target": round_step(entry + sign * dist * rng.choice([1.0, 1.5, 2.0]), m.tick),
                      "expiry": rng.choice([6, 10, 16])})
    results, total, wins = {}, 0.0, 0
    for c in calls:
        res, px = resolve_call(bars, c)
        ret = (1 if c["side"] == "long" else -1) * (px - c["entry"]) / c["entry"] * 100
        results[c["id"]] = res
        total += ret
        wins += ret > 0
    prompt = (
        f"Resolve {n_calls} trading calls against the hourly bars of {m.name} below.\n\n"
        "Rules. A call is issued when its bar closes, at that bar's close (the entry). Walk the bars after "
        "the issue bar in order, up to and including bar (issue bar + expiry). The first bar whose range "
        "reaches the stop or the target ends the call at that price: result \"sl\" or \"tp\". If one bar "
        "reaches both, it is \"sl\". A long's stop is reached when low <= stop and its target when high >= "
        "target; a short's stop when high >= stop and its target when low <= target. If neither is reached, "
        "the result is \"expired\" and the exit is the close of the last bar walked (the final bar in the "
        "table if the table ends first). The return is the price move from entry to exit in the call's "
        "direction, as a percentage of the entry; no fees or leverage. A win is a return above zero.\n\n"
        "Calls (id, issue bar, side, entry, stop, target, expiry in bars):\n"
        + "\n".join(f"{c['id']} {c['bar']} {c['side']} {c['entry']:g} {c['stop']:g} {c['target']:g} {c['expiry']}"
                    for c in calls)
        + "\n\nBars (bar open high low close):\n" + _bars_table(bars)
        + '\n\nCall submit with {"answer": {"results": {"C1": "tp" | "sl" | "expired", ...}, "wins": <count>, '
          '"total_return_pct": <sum of the returns, 2 decimals>}}.')
    return {"family": "resolve", "variant": variant, "difficulty": "hard", "tier": "hard", "tools": ["calc", "submit"],
            "max_steps": 60, "prompt": prompt,
            "hidden": {"results": results, "wins": wins, "total_return_pct": round(total, 4)}}


# ── family G: reconcile ──────────────────────────────────────────────────
def gen_reconcile(seed: int, variant: str) -> dict:
    rng = random.Random(f"reconcile-{variant}-{seed}")
    n = {"short": 10, "long": 18}[variant]
    price = _real_price(rng)
    m = _market_for_price(rng, "MKT", price)
    start = float(rng.choice([2000, 5000, 10000, 20000]))
    limit = rng.choice([0.01, 0.015, 0.02])
    equity, peak, max_dd, rows, breaches = start, start, 0.0, [], []
    for i in range(n):
        entry = round_step(price * rng.uniform(0.9, 1.1), m.tick)
        side = rng.choice(["long", "short"])
        sign = 1 if side == "long" else -1
        stop = round_step(entry * (1 - sign * rng.uniform(0.006, 0.03)), m.tick)
        frac = limit * rng.choice([0.5, 0.8, 0.9, 0.97, 0.97, 1.06, 1.15])
        size = max(m.lot, floor_step(equity * frac / loss_per_unit(entry, stop), m.lot))
        if loss_per_unit(entry, stop) * size > limit * equity:
            breaches.append(f"T{i + 1}")
        hit = rng.random()
        exit_px = stop if hit < 0.4 else round_step(entry + sign * abs(entry - stop) * rng.uniform(-0.6, 2.8), m.tick)
        pnl = sign * (exit_px - entry) * size - FEE_RATE * (entry + exit_px) * size
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100)
        rows.append(f"T{i + 1} {side} {size:g} {entry:g} {stop:g} {exit_px:g}")
    prompt = (
        f"{RULES}\n\n{_spec(m)}\n\n"
        f"An account started with {start:.0f} USDC and made the {n} round-trip trades below, one after another. "
        f"Its mandate: the risk of each trade is at most {limit * 100:g}% of the account's equity just before "
        "that trade. Equity changes only when a trade closes, by its profit or loss after fees.\n\n"
        "Trades (id side size entry stop exit):\n" + "\n".join(rows) +
        "\n\nWork out: (1) the final equity; (2) the ids of every trade that broke the risk mandate; "
        "(3) the largest drawdown of equity from its running peak, measured after each trade closes, as a "
        "percentage of that peak (the starting equity counts as the first peak).\n\n"
        'Call submit with {"answer": {"final_equity": <2 decimals>, "breaches": ["T3", ...], '
        '"max_drawdown_pct": <2 decimals>}}.')
    return {"family": "reconcile", "variant": variant, "difficulty": "hard", "tier": "hard", "tools": ["calc", "submit"],
            "max_steps": 120, "prompt": prompt,
            "hidden": {"final_equity": round(equity, 4), "breaches": sorted(breaches),
                       "max_drawdown_pct": round(max_dd, 4)}}


# ── family H: session ────────────────────────────────────────────────────
SESSION_TOOLS = ["calc", "get_state", "get_bars", "place_order", "set_stop", "close", "wait", "finish"]


def gen_session(seed: int, variant: str) -> dict:
    """Redrawn until the rulebook asks for at least five actions, so no session is empty."""
    from .session import expected_actions
    rng = random.Random(f"session-{variant}-{seed}")
    for _ in range(100):
        task = _session_once(rng, variant)
        if len(expected_actions(dict(task, _replaying=True))) >= 5:
            break
    return task


def _session_once(rng: random.Random, variant: str) -> dict:
    horizon = {"short": 48, "long": 84}[variant]
    m, bars = _window(rng, horizon)
    equity = float(rng.choice([5000, 10000, 20000]))
    rules = {"min_conf": rng.choice([0.50, 0.55]), "high_conf": rng.choice([0.62, 0.66]),
             "risk_low": rng.choice([0.005, 0.0075]), "risk_high": rng.choice([0.01, 0.015]),
             "max_stop_pct": rng.choice([1.5, 2.0]), "leverage": rng.choice([4, 5]),
             "hold_bars": rng.choice([8, 12]), "cooldown": rng.choice([2, 3, 4]),
             "halt_pct": rng.choice([1.5, 2.0, 3.0])}
    signals, k, sid = {}, HISTORY, 0
    while k < HISTORY - 1 + horizon:
        for _ in range(rng.choice([1, 1, 1, 2])):
            sid += 1
            a = atr(bars, k) / bars[k][4] * 100
            signals.setdefault(str(k), []).append({
                "id": f"S{sid}", "side": rng.choice(["long", "short"]),
                "stop_pct": round(max(0.6, a * rng.uniform(0.8, 3.0)), 2),
                "target_r": rng.choice([1.5, 2.0, 3.0]), "confidence": round(rng.uniform(0.44, 0.76), 2)})
        k += rng.randint(2, 7)
    r = rules
    pub = {"market": {"name": m.name, "tick": m.tick, "lot": m.lot, "max_leverage": m.max_leverage},
           "equity": equity, "horizon": horizon}
    prompt = (
        f"{RULES}\n\n{_spec(m)}\n\n{_TRADE_HOWTO}\n\n"
        f"You run a trading desk on {m.name} with {equity:.0f} USDC. You are at bar {HISTORY - 1}; the session "
        f"ends at bar {HISTORY - 1 + horizon}. Signals arrive as bars close: each wait() reply lists, under "
        "\"signals\", the signals issued on the bars it played, with the bar they were issued on. A signal has "
        "an id, a side, a stop distance in percent of the last close, a target in multiples of that distance, "
        "and a confidence.\n\n"
        "Follow this rulebook exactly. Work one bar at a time.\n"
        "After each bar, in this order:\n"
        f"1. Halt. If a position exited on this bar at its stop or target and equity is now at or below "
        f"{equity * (1 - r['halt_pct'] / 100):g} USDC, call finish at once and do nothing else.\n"
        f"2. Time stop. If a position is open and the current bar is fill_bar + {r['hold_bars']}, close it, "
        "then read equity with get_state: if it is at or below the halt level in step 1, call finish at once "
        "and do nothing else. Otherwise you are flat for step 4.\n"
        "3. Breakeven. Otherwise, if a position is open, its stop has not been moved yet, and this bar's close "
        "is at least 1R in its favour from the fill price (R = distance between fill price and the original "
        "stop), move the stop to the fill price rounded to the nearest tick.\n"
        "4. Entry. If you are flat, look at the signals issued on this bar. A signal is eligible if its "
        f"confidence is at least {r['min_conf']:g} and its stop distance is at most {r['max_stop_pct']:g}%. "
        f"No signal is eligible on a bar where a position exited at its stop, or on the {r['cooldown']} bars "
        "after such a bar. No signal is eligible on the last two bars of the session. Take the eligible "
        "signal with the highest confidence (lowest id on a tie) by placing an order now; ignore the rest.\n"
        "Orders:\n"
        "5. Stop = last close moved against the trade by the signal's stop distance, rounded to the nearest "
        "tick. Target = last close moved in favour by target multiple x (last close x stop distance), rounded "
        "to the nearest tick.\n"
        f"6. Size = the largest lot multiple whose risk, measured from the last close as the entry, is at most "
        f"{r['risk_high'] * 100:g}% of current equity when confidence is at least {r['high_conf']:g}, and "
        f"{r['risk_low'] * 100:g}% otherwise. Leverage is always {r['leverage']}x.\n"
        "7. Never act on a signal late, never move a stop except by rule 3, never close except by rule 2.\n"
        "When the session reaches its last bar, call finish.")
    return {"family": "session", "variant": variant, "difficulty": "hard", "tier": "hard",
            "tools": SESSION_TOOLS, "max_steps": horizon * 6 + 60, "prompt": prompt, "public": pub,
            "hidden": {"bars": bars, "rules": rules, "signals": signals}}


HARD = {
    "resolve": (gen_resolve, ["short", "long", "long", "short", "long", "long", "long"]),
    "reconcile": (gen_reconcile, ["short", "long", "long", "short", "long", "long", "long"]),
    "session": (gen_session, ["short", "long", "short", "long", "long", "long"]),
}


def build_hard(seed: int = 0) -> list:
    out = []
    for fam, (gen, variants) in HARD.items():
        for i, v in enumerate(variants):
            t = gen(seed * 1000 + i, v)
            t["id"] = f"{fam}-{v}-{seed * 1000 + i:04d}"
            out.append(t)
    return out


# ═════════════════════════════════════════════════════════════════════════
# Expert tier: a longer desk session with four more interacting rules.
# ═════════════════════════════════════════════════════════════════════════
EXPERT_HORIZON = 96


def gen_expert(seed: int) -> dict:
    """Redrawn until every added rule comes into play and no decision sits on a knife edge."""
    from .session import expected_actions
    rng = random.Random(f"expert-{seed}")
    for _ in range(4000):
        task = _expert_once(rng)
        trace = []
        acts = expected_actions(dict(task, _replaying=True), trace)
        kinds = [k for k, _ in trace]
        need = ("reversal", "trail", "half_vol", "half_streak", "timed")
        tight = any((k == "vol" and v < 0.03) or (k == "be_check" and v < 0.5) for k, v in trace)
        if len(acts) >= 14 and all(n in kinds for n in need) and not tight:
            return task
    raise RuntimeError("no expert session found")


def _expert_once(rng: random.Random) -> dict:
    horizon = EXPERT_HORIZON
    m, bars = _window(rng, horizon)
    equity = float(rng.choice([5000, 10000, 20000]))
    signals, k, sid, vols = {}, HISTORY, 0, []
    while k < HISTORY - 1 + horizon:
        for _ in range(rng.choice([1, 1, 2])):
            sid += 1
            a = atr(bars, k) / bars[k][4] * 100
            signals.setdefault(str(k), []).append({
                "id": f"S{sid}", "side": rng.choice(["long", "short"]),
                "stop_pct": round(max(0.6, a * rng.uniform(0.8, 2.6)), 2),
                "target_r": rng.choice([1.5, 2.0, 3.0]), "confidence": round(rng.uniform(0.46, 0.78), 2)})
        vols.append(sum(b[2] - b[3] for b in bars[k - 9:k + 1]) / 10 / bars[k][4] * 100)
        k += rng.randint(1, 4)
    r = {"expert": True, "min_conf": rng.choice([0.50, 0.55]), "high_conf": rng.choice([0.62, 0.66]),
         "rev_conf": rng.choice([0.68, 0.70]), "risk_low": rng.choice([0.005, 0.0075]),
         "risk_high": rng.choice([0.01, 0.015]), "max_stop_pct": rng.choice([1.5, 2.0]),
         "leverage": rng.choice([4, 5]), "hold_bars": rng.choice([8, 10, 12]), "cooldown": rng.choice([2, 3]),
         "halt_pct": rng.choice([4.0, 5.0]), "vol_limit": round(sorted(vols)[len(vols) // 2], 2)}
    pub = {"market": {"name": m.name, "tick": m.tick, "lot": m.lot, "max_leverage": m.max_leverage},
           "equity": equity, "horizon": horizon}
    halt = f"{equity * (1 - r['halt_pct'] / 100):g}"
    prompt = (
        f"{RULES}\n\n{_spec(m)}\n\n{_TRADE_HOWTO}\n\n"
        f"You run a trading desk on {m.name} with {equity:.0f} USDC. You are at bar {HISTORY - 1}; the session "
        f"ends at bar {HISTORY - 1 + horizon}. Signals arrive as bars close: each wait() reply lists, under "
        "\"signals\", the signals issued on the bars it played, with the bar they were issued on. A signal has "
        "an id, a side, a stop distance in percent of the last close, a target in multiples of that distance, "
        "and a confidence. Exit events and the close() reply report the trade's pnl after fees.\n\n"
        "Follow this rulebook exactly. Work one bar at a time.\n\n"
        "Definitions.\n"
        f"- A signal is eligible if its confidence is at least {r['min_conf']:g} and its stop distance is at "
        f"most {r['max_stop_pct']:g}%. Only signals issued on the current bar count; never act on one late.\n"
        "- R is the distance between a position's fill price and the stop it was opened with.\n"
        "- A losing trade is one whose reported pnl is below zero. The loss streak is the number of losing "
        "trades in a row up to now, counting every exit of any kind; any trade with pnl of zero or more "
        "resets it to 0.\n"
        f"- The halt level is {halt} USDC.\n\n"
        "After each bar, in this order:\n"
        "1. Halt. If a position exited on this bar at its stop or target and equity is now at or below the "
        "halt level, call finish at once and do nothing else.\n"
        f"2. Time stop. If a position is open and the current bar is fill_bar + {r['hold_bars']}, close it.\n"
        "3. Reversal. Otherwise, if a position is open and an eligible signal on this bar points the opposite "
        f"way with confidence at least {r['rev_conf']:g}, close the position.\n"
        "   After a close under rule 2 or 3, read equity with get_state: if it is at or below the halt level, "
        "call finish at once and do nothing else. Otherwise you are flat and go straight to rule 5.\n"
        "4. Stop management, only if rules 2 and 3 did not close the position.\n"
        "   a. If the stop has never been moved and this bar's close is at least 1R in the position's favour "
        "from the fill price, move the stop to the fill price rounded to the nearest tick.\n"
        "   b. If the stop was moved on an earlier bar, work out the trail level: this bar's close moved "
        "against the position by 1R, rounded to the nearest tick. If the trail level is better for the "
        "position than the current stop (higher for a long, lower for a short), move the stop to it. Never "
        "move a stop the other way.\n"
        "5. Entry. If you are flat and at least one signal on this bar is eligible, take the eligible signal "
        "with the highest confidence (lowest id on a tie), whichever side it is on, by placing an order now. "
        f"Exceptions: no entry on a bar where a position exited at its stop, nor on the {r['cooldown']} bars "
        "after such a bar; no entry on the last two bars of the session. Closes under rules 2 and 3 and exits "
        "at a target do not block entries.\n\n"
        "Orders.\n"
        "6. Stop = last close moved against the trade by the signal's stop distance, rounded to the nearest "
        "tick. Target = last close moved in favour by target multiple x (last close x stop distance), rounded "
        "to the nearest tick.\n"
        f"7. Risk budget. Start from {r['risk_high'] * 100:g}% of current equity when the signal's confidence "
        f"is at least {r['high_conf']:g}, and {r['risk_low'] * 100:g}% otherwise. Halve it if volatility is "
        f"high: the average of (high - low) over the last 10 bars including this one, as a percentage of this "
        f"bar's close, is above {r['vol_limit']:g}. Halve it again if the loss streak is 2 or more. Both "
        "halvings can apply together.\n"
        f"8. Size = the largest lot multiple whose risk, measured from the last close as the entry, is at most "
        f"the risk budget. Leverage is always {r['leverage']}x.\n"
        "9. Never move a stop except by rule 4, never close except by rules 2 and 3.\n"
        "When the session reaches its last bar, call finish.")
    return {"family": "session", "variant": "expert", "difficulty": "expert", "tier": "expert",
            "tools": SESSION_TOOLS, "max_steps": horizon * 8 + 80, "prompt": prompt, "public": pub,
            "hidden": {"bars": bars, "rules": r, "signals": signals}}


def build_expert(seed: int = 0, n: int = 6) -> list:
    out = []
    for i in range(n):
        t = gen_expert(seed * 1000 + i)
        t["id"] = f"session-expert-{seed * 1000 + i:04d}"
        out.append(t)
    return out


# ═════════════════════════════════════════════════════════════════════════
# Audit: find where a finished desk session broke its own rulebook.
# ═════════════════════════════════════════════════════════════════════════
AUDIT_RULE = {"skip_reversal": 3, "skip_entry": 5, "wrong_pick": 5, "cooldown_entry": 5, "bad_stop": 6,
              "no_halve": 7}


def _desk_run(task: dict, mut: dict):
    from .agents import _run
    from .env import Episode
    from .session import policy_expert
    ep = Episode(dict(task, _replaying=True))
    ep.mut, ep.trace = mut, []
    _run(ep, policy_expert)
    return ep.sim.events, ep.trace


def gen_audit(seed: int) -> dict:
    rng = random.Random(f"audit-{seed}")
    want = 0 if seed % 8 == 5 else rng.choice([1, 2, 2, 3, 3, 4])
    for _ in range(4000):
        base = _expert_once(rng)
        mut = {}
        for _i in range(want):
            _, trace = _desk_run(base, mut)
            last = max(mut, default=0)
            opps = [(k[4:], b) for k, b in trace if k.startswith("opp:") and b > last + 2]
            kinds = sorted({k for k, _ in opps} - set(mut.values())) or sorted({k for k, _ in opps})
            if not kinds:
                break
            kind = rng.choice(kinds)
            bars_ = sorted(b for k, b in opps if k == kind)
            mut[rng.choice(bars_[:max(1, len(bars_) // 2)])] = kind
        if len(mut) != want:
            continue
        events, trace = _desk_run(base, mut)
        tight = any((k == "vol" and v < 0.03) or (k == "be_check" and v < 0.5) for k, v in trace)
        applied = all(("opp:" + k, b) in trace for b, k in mut.items())
        n_act = sum(e["kind"] in ("fill", "set_stop") for e in events)
        if tight or not applied or n_act < 12 or any(e["kind"] == "reject" for e in events):
            continue
        break
    else:
        raise RuntimeError("no audit task found")
    m, bars, sig = Market(**base["public"]["market"]), base["hidden"]["bars"], base["hidden"]["signals"]
    rulebook = base["prompt"].split("Follow this rulebook exactly. Work one bar at a time.\n\n", 1)[1]
    rulebook = rulebook.replace("\nWhen the session reaches its last bar, call finish.", "")
    log = []
    for e in events:
        if e["kind"] == "fill":
            log.append(f"bar {e['at']}: order {e['side']} size {e['size']:g} leverage {e['leverage']:g} stop "
                       f"{e['stop']:g} target {e['take_profit']:g}; equity before the order {e['equity_before']:.2f}; "
                       f"filled at {e['price']:g} on bar {e['fill_bar']}")
        elif e["kind"] == "set_stop":
            log.append(f"bar {e['at']}: stop moved to {e['stop']:g}")
        elif e["kind"] == "exit":
            how = {"close": "closed by the desk, filled at the next bar's open", "stop": "exit at stop",
                   "take_profit": "exit at target"}.get(e["reason"], e["reason"])
            log.append(f"bar {e['at']}: {how}, price {e['price']:g}, pnl {e['pnl']:.4f}")
    first = HISTORY - 1
    prompt = (
        f"{RULES}\n\n{_spec(m)}\n\n"
        "Orders and closes fill at the open of the next bar. Inside a bar the stop is checked before the "
        "target. If price opens beyond a stop or target, the exit fills at the open.\n\n"
        f"A desk traded {m.name} from bar {first} to bar {first + EXPERT_HORIZON} with "
        f"{base['public']['equity']:.0f} USDC. It was meant to follow the rulebook below. Audit it.\n\n"
        "A violation is a bar where the desk did something the rulebook forbids, or failed to do something "
        "the rulebook requires, given the state the desk was actually in at that bar (its real position, "
        "stop, equity and loss streak, including the effects of any earlier violation). Judge each bar on its "
        "own: after a violation the desk carried on from where it really was. There may be no violations.\n\n"
        "=== Rulebook (written for the desk) ===\n" + rulebook + "\n\n"
        "=== Signals (bar id side stop_pct target_multiple confidence) ===\n"
        + "\n".join(f"{b} {s['id']} {s['side']} {s['stop_pct']:g} {s['target_r']:g} {s['confidence']:g}"
                    for b in sorted(sig, key=int) for s in sig[b])
        + "\n\n=== Desk log (every order, stop move and exit) ===\n" + "\n".join(log)
        + "\n\n=== Bars (bar open high low close) ===\n" + _bars_table(bars[first - 12:])
        + "\n\nReport each violation as the bar where the desk acted or should have acted, with the number of "
          "the rule it broke (2 to 9). "
          'Call submit with {"answer": {"violations": [{"bar": <bar>, "rule": <number>}, ...]}}; '
          "use an empty list if the desk followed every rule.")
    return {"family": "audit", "variant": f"v{len(mut)}", "difficulty": "expert", "tier": "expert",
            "tools": ["calc", "submit"], "max_steps": 600, "prompt": prompt,
            "hidden": {"violations": [{"bar": b, "rule": AUDIT_RULE[k], "kind": k,
                                        # an oversized order breaks the budget (7) and so the size rule (8)
                                        "rules_ok": [7, 8] if k == "no_halve" else [AUDIT_RULE[k]]}
                                       for b, k in sorted(mut.items())]}}


def build_audit(seed: int = 0, n: int = 8) -> list:
    out = []
    for i in range(n):
        t = gen_audit(seed * 1000 + i)
        t["id"] = f"audit-{t['variant']}-{seed * 1000 + i:04d}"
        out.append(t)
    return out
