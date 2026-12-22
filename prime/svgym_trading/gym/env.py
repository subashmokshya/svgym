"""The episode loop: reset, then step with one tool call at a time.

    ep = Episode(task)
    obs = ep.reset()                       # {"prompt": ..., "tools": [...schemas...]}
    obs, reward, done, info = ep.step({"tool": "submit", "args": {"answer": 3}})

Reward is 0 until the episode ends, then the grader's score in [0, 1].
"""
from __future__ import annotations

import hashlib

from . import grade
from .tasks import new_sim

import ast
import math
import operator

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"floor": math.floor, "ceil": math.ceil, "round": round, "abs": abs, "min": min, "max": max}


def calc(expression: str) -> float:
    """Arithmetic only: numbers, + - * / // % **, brackets, floor ceil round abs min max."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e12):
                raise ValueError("power too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(x) for x in n.args])
        raise ValueError("only arithmetic is allowed")
    if not isinstance(expression, str) or len(expression) > 400:
        raise ValueError("expression must be a string of at most 400 characters")
    return ev(ast.parse(expression, mode="eval").body)


TOOLS = {
    "calc": {"description": "Evaluate one arithmetic expression. Allowed: numbers, + - * / // % **, brackets, "
                            "and floor, ceil, round, abs, min, max.",
             "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                            "required": ["expression"]}},
    "submit": {"description": "Give your final answer and end the task.",
               "parameters": {"type": "object", "properties": {"answer": {}}, "required": ["answer"]}},
    "body_sha256": {"description": "sha256 of the body of the entry with this seq, as shown in the task.",
                    "parameters": {"type": "object", "properties": {"seq": {"type": "integer"}},
                                   "required": ["seq"]}},
    "get_state": {"description": "Current bar index, bars left, equity and open position.",
                  "parameters": {"type": "object", "properties": {}}},
    "get_bars": {"description": "The most recent hourly bars as [bar, open, high, low, close].",
                 "parameters": {"type": "object", "properties": {"last_n": {"type": "integer", "minimum": 1,
                                                                             "maximum": 96}}}},
    "place_order": {"description": "Open a position at the next bar's open.",
                    "parameters": {"type": "object", "properties": {
                        "side": {"type": "string", "enum": ["long", "short"]}, "size": {"type": "number"},
                        "leverage": {"type": "number"}, "stop": {"type": "number"},
                        "take_profit": {"type": "number"}}, "required": ["side", "size", "leverage"]}},
    "set_stop": {"description": "Move the stop of the open position.",
                 "parameters": {"type": "object", "properties": {"stop": {"type": "number"}},
                                "required": ["stop"]}},
    "close": {"description": "Close the open position at the next bar's open.",
              "parameters": {"type": "object", "properties": {}}},
    "wait": {"description": "Play time forward by this many bars and return them.",
             "parameters": {"type": "object", "properties": {"bars": {"type": "integer", "minimum": 1}}}},
    "finish": {"description": "End the episode.", "parameters": {"type": "object", "properties": {}}},
}


def tool_schemas(task: dict) -> list:
    return [{"name": n, **TOOLS[n]} for n in task["tools"]]


SIM_FAMILIES = ("trade", "session")


class Episode:
    def __init__(self, task: dict):
        self.task = task
        self.sim = None
        self.steps = 0
        self.done = False
        self.result = None

    def reset(self) -> dict:
        self.steps, self.done, self.result = 0, False, None
        self.sim = new_sim(self.task) if self.task["family"] in SIM_FAMILIES else None
        return {"prompt": self.task["prompt"], "tools": tool_schemas(self.task)}

    def _end(self, result: dict):
        self.done, self.result = True, result
        return {"done": True}, result["score"], True, result

    def step(self, action: dict):
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        self.steps += 1
        tool = (action or {}).get("tool")
        args = (action or {}).get("args") or {}
        t = self.task
        if tool not in t["tools"]:
            obs = {"error": f"unknown tool {tool!r}; available: {t['tools']}"}
        elif tool == "submit":
            return self._end(grade.grade_answer(t, args.get("answer")))
        elif tool == "calc":
            try:
                obs = {"result": calc(args.get("expression"))}
            except Exception as e:  # noqa: BLE001 - any bad expression is the agent's error to read
                obs = {"error": f"{type(e).__name__}: {e}"[:160]}
        elif tool == "body_sha256":
            hit = [e for e in t["public"]["entries"] if e["seq"] == args.get("seq")]
            obs = ({"sha256": hashlib.sha256(hit[0]["body"].encode()).hexdigest()} if hit
                   else {"error": "no entry with that seq"})
        elif tool == "finish":
            return self._end(self._grade_sim(True))
        else:
            obs = self._trade(tool, args)
        if self.steps >= t["max_steps"]:
            if t["family"] in SIM_FAMILIES:
                return self._end(self._grade_sim(False))
            return self._end({"score": 0.0, "passed": False, "checks": {"answered": False}})
        return obs, 0.0, False, {}

    def _grade_sim(self, finished: bool) -> dict:
        if self.task["family"] == "session":
            from .session import grade_session
            return grade_session(self.task, self.sim, finished)
        return grade.grade_trade(self.task, self.sim, finished)

    def _trade(self, tool: str, args: dict) -> dict:
        s = self.sim
        if tool == "get_state":
            return s.state()
        if tool == "get_bars":
            try:
                n = max(1, min(96, int(args.get("last_n", 24))))
            except (TypeError, ValueError):
                return {"error": "last_n must be an integer"}
            return {"bars": [[i] + s.bars[i][1:5] for i in range(max(0, s.now - n + 1), s.now + 1)]}
        if tool == "place_order":
            ev = s.place_order(args.get("side"), args.get("size"), args.get("leverage"),
                               args.get("stop"), args.get("take_profit"))
        elif tool == "set_stop":
            ev = s.set_stop(args.get("stop"))
        elif tool == "close":
            ev = s.close()
        else:  # wait
            try:
                n = int(args.get("bars", 1))
            except (TypeError, ValueError):
                return {"error": "bars must be an integer"}
            mark = len(s.events)
            played = s.advance(n)
            out = {"bars": played, "events": s.events[mark:], **s.state()}
            if self.task["family"] == "session":
                sig = self.task["hidden"]["signals"]
                out["signals"] = [{"bar": b[0], **x} for b in played for x in sig.get(str(b[0]), [])]
            return out
        return {k: v for k, v in ev.items() if k not in ("ref_close", "equity_before")}
