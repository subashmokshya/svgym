"""The task's tools, served to the agent over MCP.

Each task offers its own short list of tools (a sizing question has only `submit`; a desk
session has eight), so the catalog is built per rollout from the task instead of from fixed
`@vf.tool` methods. The server keeps no episode of its own: the list of actions taken so far
lives in the rollout state, and every call replays it on the deterministic simulator. That
makes scoring on the evaluator and a restarted server see exactly the same episode.
"""

import json
from typing import Any, cast

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import Field

import verifiers.v1 as vf
from svgym_trading.gym.env import Episode, tool_schemas


class DeskState(vf.State):
    actions: list[dict[str, Any]] = Field(default_factory=list)
    """Every tool call so far, in order, as {"tool": ..., "args": ...}."""
    done: bool = False
    score: float = 0.0
    passed: bool = False
    checks: dict[str, Any] = Field(default_factory=dict)


def replay(spec: dict, actions: list[dict]) -> tuple[Episode, Any]:
    """A fresh episode advanced through `actions`; returns it with the last observation."""
    ep = Episode(spec)
    ep.reset()
    obs = None
    for action in actions:
        if ep.done:
            break
        obs, _, _, _ = ep.step(action)
    return ep, obs


def record(state: DeskState, ep: Episode) -> None:
    if ep.done and ep.result is not None:
        state.done = True
        state.score = float(ep.result["score"])
        state.passed = bool(ep.result["passed"])
        state.checks = json.loads(json.dumps(ep.result.get("checks", {}), default=str))


class DeskToolset(vf.Toolset[vf.ToolsetConfig, DeskState]):
    TOOL_PREFIX = None  # the task prompts name the tools bare: "call the submit tool"
    spec: dict | None = None

    async def setup_task(self, task) -> None:
        self.spec = json.loads(task.spec)

    def register(self, mcp: MCPServer) -> None:
        server = cast(Any, mcp)
        server.list_tools = self._with_state(self.list_tools)
        server.call_tool = self._with_state(self.call_tool)

    async def list_tools(self) -> list[Tool]:
        return [
            Tool(
                name=t["name"],
                description=t["description"],
                input_schema=t["parameters"],
            )
            for t in tool_schemas(self.spec or {"tools": []})
        ]

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult:
        if self.spec is None:
            raise ValueError("the task has not been loaded")
        if self.state.done:
            obs: Any = {"error": "the task is over"}
        else:
            self.state.actions = [
                *self.state.actions,
                {"tool": name, "args": arguments or {}},
            ]
            ep, obs = replay(self.spec, self.state.actions)
            record(self.state, ep)
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(obs))])


if __name__ == "__main__":
    DeskToolset.run()
