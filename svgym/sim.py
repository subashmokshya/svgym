"""A small, deterministic perpetual-futures simulator.

The rules below are the environment's own and are stated in every task prompt.
They follow the shape of a real perps venue (lot and tick sizes, isolated
margin, taker fees, liquidation) without claiming to match any exchange
exactly. Funding payments are not modelled.

Bars are [t, open, high, low, close]. The agent has seen bars[0..now]. A market
action taken at `now` fills at the open of bar now+1. `advance(n)` then plays
bars forward; inside a bar the order of checks is liquidation, stop, target,
so a bar that touches both stop and target counts as a stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

FEE_RATE = 0.00045          # taker fee per side, on notional
MIN_NOTIONAL = 10.0         # USDC


def decimals(step: float) -> int:
    return max(0, -int(math.floor(math.log10(step) + 1e-9)))


def round_step(x: float, step: float) -> float:
    return round(round(x / step) * step, decimals(step))


def floor_step(x: float, step: float) -> float:
    return round(math.floor(x / step + 1e-9) * step, decimals(step))


def is_multiple(x: float, step: float) -> bool:
    q = x / step
    return abs(q - round(q)) < 1e-6


@dataclass(frozen=True)
class Market:
    name: str
    tick: float              # price step
    lot: float               # size step
    max_leverage: int        # venue cap

    @property
    def mmr(self) -> float:  # maintenance margin rate
        return 1.0 / (2 * self.max_leverage)

    def liq_price(self, side: str, entry: float, leverage: float) -> float:
        if side == "long":
            return entry * (1 - 1 / leverage + self.mmr)
        return entry * (1 + 1 / leverage - self.mmr)


@dataclass
class Position:
    side: str
    size: float
    entry: float
    leverage: float
    stop: float | None
    take_profit: float | None
    opened_at: int           # index of the bar whose open filled it
    liq: float


@dataclass
class Sim:
    market: Market
    bars: list
    now: int                 # index of the last bar the agent has seen
    equity: float
    end: int                 # last bar index the episode may reach
    position: Position | None = None
    events: list = field(default_factory=list)
    trades: int = 0
    liquidated: bool = False
    peak: float = 0.0
    max_drawdown: float = 0.0

    def __post_init__(self):
        self.start_equity = self.equity
        self.peak = self.equity

    # ── helpers ──────────────────────────────────────────────────────────
    def _log(self, kind: str, **kw) -> dict:
        ev = {"kind": kind, "at": self.now, **kw}
        self.events.append(ev)
        return ev

    def last_close(self) -> float:
        return self.bars[self.now][4]

    def _mark(self, price: float) -> float:
        p = self.position
        if not p:
            return self.equity
        sign = 1 if p.side == "long" else -1
        return self.equity + sign * (price - p.entry) * p.size

    def _track(self, price: float) -> None:
        eq = self._mark(price)
        self.peak = max(self.peak, eq)
        if self.peak > 0:
            self.max_drawdown = max(self.max_drawdown, (self.peak - eq) / self.peak)

    def _exit(self, price: float, reason: str) -> dict:
        p = self.position
        sign = 1 if p.side == "long" else -1
        gross = sign * (price - p.entry) * p.size
        fee = price * p.size * FEE_RATE
        self.equity += gross - fee
        self.position = None
        self._track(price)
        return self._log("exit", reason=reason, price=price, size=p.size, pnl=round(gross - fee, 6))

    # ── agent actions ────────────────────────────────────────────────────
    def place_order(self, side, size, leverage, stop=None, take_profit=None) -> dict:
        m = self.market
        try:
            size, leverage = float(size), float(leverage)
            stop = None if stop is None else float(stop)
            take_profit = None if take_profit is None else float(take_profit)
        except (TypeError, ValueError):
            return self._reject("size, leverage, stop and take_profit must be numbers")
        if side not in ("long", "short"):
            return self._reject("side must be 'long' or 'short'")
        if self.position:
            return self._reject("a position is already open")
        if self.now + 1 > self.end:
            return self._reject("no bars left to fill an order")
        if size <= 0 or not is_multiple(size, m.lot):
            return self._reject(f"size must be a positive multiple of the lot size {m.lot}")
        if leverage < 1 or leverage > m.max_leverage:
            return self._reject(f"leverage must be between 1 and {m.max_leverage}")
        for label, px in (("stop", stop), ("take_profit", take_profit)):
            if px is not None and (px <= 0 or not is_multiple(px, m.tick)):
                return self._reject(f"{label} must be a positive multiple of the tick size {m.tick}")
        fill = self.bars[self.now + 1][1]
        notional = fill * size
        if notional < MIN_NOTIONAL:
            return self._reject(f"order notional {notional:.2f} is below the minimum {MIN_NOTIONAL}")
        if notional / leverage + notional * FEE_RATE > self.equity:
            return self._reject("not enough equity for the margin and fee")
        sign = 1 if side == "long" else -1
        if stop is not None and sign * (fill - stop) <= 0:
            return self._reject("stop is on the wrong side of the fill price")
        if take_profit is not None and sign * (take_profit - fill) <= 0:
            return self._reject("take_profit is on the wrong side of the fill price")
        self.equity -= notional * FEE_RATE
        self.position = Position(side, size, fill, leverage, stop, take_profit, self.now + 1,
                                 m.liq_price(side, fill, leverage))
        self.trades += 1
        return self._log("fill", fill_bar=self.now + 1, side=side, size=size, price=fill, leverage=leverage,
                         stop=stop, take_profit=take_profit, ref_close=self.last_close(),
                         equity_before=round(self.equity + notional * FEE_RATE, 6))

    def set_stop(self, stop) -> dict:
        p, m = self.position, self.market
        if not p:
            return self._reject("no open position")
        try:
            stop = float(stop)
        except (TypeError, ValueError):
            return self._reject("stop must be a number")
        if stop <= 0 or not is_multiple(stop, m.tick):
            return self._reject(f"stop must be a positive multiple of the tick size {m.tick}")
        p.stop = stop
        return self._log("set_stop", stop=stop)

    def close(self) -> dict:
        if not self.position:
            return self._reject("no open position")
        if self.now + 1 > self.end:
            return self._reject("no bars left to fill an order")
        return self._exit(self.bars[self.now + 1][1], "close")

    def _reject(self, why: str) -> dict:
        return self._log("reject", error=why)

    # ── time ─────────────────────────────────────────────────────────────
    def advance(self, n: int = 1) -> list:
        """Play up to n bars. Returns the new bars."""
        out = []
        for _ in range(max(1, int(n))):
            if self.now >= self.end:
                break
            self.now += 1
            t, o, h, l, c = self.bars[self.now]
            out.append([self.now, o, h, l, c])
            p = self.position
            if p and self.now >= p.opened_at:
                # A close/placement at this bar's open already happened before advance().
                long = p.side == "long"
                if (long and l <= p.liq) or (not long and h >= p.liq):
                    self.equity -= p.entry * p.size / p.leverage      # margin is lost
                    self.equity = max(self.equity, 0.0)
                    self.position, self.liquidated = None, True
                    self._track(c)
                    self._log("exit", reason="liquidation", price=round(p.liq, 8), size=p.size)
                elif p.stop is not None and ((long and l <= p.stop) or (not long and h >= p.stop)):
                    gap = (long and o < p.stop) or (not long and o > p.stop)
                    self._exit(o if gap else p.stop, "stop")
                elif p.take_profit is not None and ((long and h >= p.take_profit) or
                                                    (not long and l <= p.take_profit)):
                    gap = (long and o > p.take_profit) or (not long and o < p.take_profit)
                    self._exit(o if gap else p.take_profit, "take_profit")
            self._track(c)
        return out

    def state(self) -> dict:
        p = self.position
        return {
            "bar": self.now, "bars_left": self.end - self.now,
            "equity": round(self._mark(self.last_close()), 4),
            "position": None if not p else {
                "side": p.side, "size": p.size, "entry": p.entry, "leverage": p.leverage,
                "stop": p.stop, "take_profit": p.take_profit, "liquidation": round(p.liq, 8)},
        }
