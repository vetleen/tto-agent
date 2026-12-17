"""Built-in tools — web search and fetch, math."""

from django.conf import settings

from llm.tools.math_tools import CalculateTool, RandomPickTool
from llm.tools.registry import get_tool_registry
from llm.tools.web_fetch import WebFetchTool

registry = get_tool_registry()
registry.register_tool(WebFetchTool())
registry.register_tool(RandomPickTool())
registry.register_tool(CalculateTool())

if getattr(settings, "BRAVE_SEARCH_API_KEY", None):
    from llm.tools.brave_search import BraveSearchTool
    from llm.tools.web_search_and_read import WebSearchAndReadTool
    registry.register_tool(BraveSearchTool())
    registry.register_tool(WebSearchAndReadTool())

if getattr(settings, "EPO_OPS_KEY", None) and getattr(settings, "EPO_OPS_SECRET", None):
    from llm.tools.epo_ops import (
        PatentEpoOpsClassificationTool,
        PatentEpoOpsFamilyTool,
        PatentEpoOpsGetTool,
        PatentEpoOpsSearchTool,
    )
    registry.register_tool(PatentEpoOpsSearchTool())
    registry.register_tool(PatentEpoOpsGetTool())
    registry.register_tool(PatentEpoOpsFamilyTool())
    registry.register_tool(PatentEpoOpsClassificationTool())

__all__: list[str] = []
