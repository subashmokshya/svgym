"""svgym-trading: run a perpetual-futures desk by the rulebook.

Tasks range from one-step questions (size a position inside a risk limit, build a valid order,
find the altered entry in a signed ledger) to desk sessions of 50 to 800 tool calls under a
written rulebook, audits of a finished session and two judgment families. Every task is graded
by code against real Hyperliquid hourly bars; no judge model is involved. The reward is the
grader's score in [0, 1]; a task counts as passed only when every check holds.
"""

import json
from collections.abc import Iterator
from importlib.resources import files
from typing import Literal

import verifiers.v1 as vf
from svgym_trading.gym.agents import reference
from svgym_trading.gym.env import SIM_FAMILIES
from svgym_trading.server import DeskState, DeskToolset, record, replay

TIERS = {
    "core": "sample50",  # sizing, order, feed, ledger, trade: 50 tasks, 1 to 40 calls
    "hard": "hard20",  # resolve, reconcile, session: 20 tasks, up to 120 calls
    "expert": "expert6",  # long desk sessions with reversals and trailing stops
    "audit": "audit8",  # find the planted rule breaks in a finished session
    "induce": "induce8",  # work out the unwritten parameters of a rulebook
    "plan": "plan6",  # choose the best set of signals with hindsight
}
SYSTEM = (
    "You are operating a trading desk through tools. Work only through the tools you are given "
    "and end the task with the tool the task names (submit or finish). Text replies are not graded."
)


class DeskData(vf.TaskData):
    spec: str
    """The gym's task as JSON, including the answer key. Stays on the evaluator and tool server."""
    family: str
    tier: str


class DeskTaskConfig(vf.TaskConfig):
    tools: vf.ToolsetConfig = vf.ToolsetConfig()


class DeskTask(vf.Task[DeskData, DeskState, DeskTaskConfig]):
    @classmethod
    def toolsets(cls, config: DeskTaskConfig) -> list[vf.Toolset]:
        return [DeskToolset(config.tools)]

    @vf.stop
    async def task_over(self, trace: vf.Trace) -> bool:
        return trace.state.done

    def _result(self, state: DeskState) -> tuple[float, bool]:
        """The grade for the actions taken. A desk left running is graded as it stands;
        a question never answered scores zero."""
        if state.done:
            return state.score, state.passed
        spec = json.loads(self.data.spec)
        if spec["family"] not in SIM_FAMILIES:
            return 0.0, False
        ep, _ = replay(spec, state.actions)
        result = ep.result if ep.done else ep._grade_sim(False)
        return float(result["score"]), bool(result["passed"])

    @vf.reward(weight=1.0)
    async def grade(self, trace: vf.Trace) -> float:
        score, passed = self._result(trace.state)
        trace.info["passed_all_checks"] = passed
        trace.info["checks"] = trace.state.checks
        trace.info["tool_calls"] = len(trace.state.actions)
        return score

    def passed(self, trace: vf.Trace) -> bool:
        return bool(trace.info.get("passed_all_checks"))

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Play the scripted reference agent through the same replay path the tools use.
        Valid when it passes; the open-ended trade tasks have no single right answer, so
        there the reference only has to score."""
        spec = json.loads(self.data.spec)
        state = DeskState()
        ep, obs = replay(spec, [])
        policy = reference(ep)
        while not ep.done:
            try:
                action = policy.send(obs) if state.actions else next(policy)
            except StopIteration:
                action = {
                    "tool": "finish" if "finish" in spec["tools"] else "submit",
                    "args": {"answer": None},
                }
            obs, _, _, _ = ep.step(action)
            state.actions.append(action)
        check, _ = replay(
            spec, state.actions
        )  # the stored actions alone must reproduce the grade
        record(state, check)
        if check.result != ep.result:
            return False
        if spec["family"] == "trade":
            return state.score > 0
        return state.passed


class SvgymConfig(vf.TasksetConfig):
    task: DeskTaskConfig = DeskTaskConfig()
    tier: Literal["core", "hard", "expert", "audit", "induce", "plan", "all"] = "core"


class SvgymTaskset(vf.Taskset[DeskTask, SvgymConfig]):
    def load(self) -> Iterator[DeskTask]:
        tiers = list(TIERS) if self.config.tier == "all" else [self.config.tier]
        for tier in tiers:
            text = (
                files("svgym_trading")
                .joinpath("tasks", TIERS[tier] + ".jsonl")
                .read_text()
            )
            for line in text.splitlines():
                if not line.strip():
                    continue
                spec = json.loads(line)
                yield DeskTask(
                    DeskData(
                        id=spec["id"],
                        name=spec["id"],
                        prompt=spec["prompt"],
                        system_prompt=SYSTEM,
                        spec=line,
                        family=spec["family"],
                        tier=tier,
                    ),
                    self.config.task,
                )
