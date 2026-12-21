"""svgym: a graded perpetual-futures trading environment for AI agents."""
from .env import Episode, TOOLS, tool_schemas
from . import grade
from .tasks import FAMILIES, build, make_task, public_view

__version__ = "0.1.0"
__all__ = ["Episode", "TOOLS", "tool_schemas", "FAMILIES", "build", "make_task", "public_view"]
