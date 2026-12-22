"""The MCP tool path gives the same grade as the gym's own episode loop, for every task.

Run from a verifiers checkout with this package installed:  uv run pytest <path>/prime/tests
"""

import asyncio
import json

import pytest
from svgym_trading import SvgymTaskset
from svgym_trading.gym.agents import _run, reference
from svgym_trading.gym.env import Episode
from svgym_trading.server import DeskState, DeskToolset
from svgym_trading.taskset import SvgymConfig

import verifiers.v1 as vf
from verifiers.v1.mcp.server import _call_state

TASKS = list(SvgymTaskset(SvgymConfig(tier="all")).load())


def play(task, policy_factory):
    """Drive the toolset the way a harness would, one tool call at a time, on one shared state."""

    async def go():
        tools = DeskToolset(vf.ToolsetConfig())
        await tools.setup_task(task.data)
        spec = json.loads(task.data.spec)
        state = DeskState()
        token = _call_state.set(state)
        try:
            names = [t.name for t in await tools.list_tools()]
            assert names == spec["tools"]
            shadow = Episode(spec)
            shadow.reset()
            policy, obs, first = policy_factory(shadow), None, True
            while not state.done:
                try:
                    action = next(policy) if first else policy.send(obs)
                except StopIteration:
                    action = {
                        "tool": "finish" if "finish" in names else "submit",
                        "args": {"answer": None},
                    }
                first = False
                out = await tools.call_tool(action["tool"], action["args"])
                obs = json.loads(out.content[0].text)
            late = await tools.call_tool(names[0], {})
            assert "over" in late.content[0].text
        finally:
            _call_state.reset(token)
        return state

    return asyncio.run(go())


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.data.id)
def test_reference_matches_gym(task):
    spec = json.loads(task.data.spec)
    want = _run(Episode(spec), reference)
    state = play(task, reference)
    assert state.score == pytest.approx(want["score"])
    assert state.passed == want["passed"]
    assert task._result(state) == (state.score, state.passed)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.data.id)
def test_untouched_task_fails(task):
    score, passed = task._result(DeskState())
    assert not passed and score < 1.0


def test_counts():
    assert len(TASKS) == 98
    assert len({t.data.id for t in TASKS}) == 98
