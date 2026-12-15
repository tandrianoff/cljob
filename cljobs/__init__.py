"""Find entry-level (or any described type of) jobs on Craigslist with a LangGraph pipeline and an optional ReAct agent."""
import warnings

# langchain_core imports pydantic.v1 for backward compatibility, which warns on Python 3.14+.
# cljobs only uses Pydantic v2 models. This must run before anything imports LangChain.
warnings.filterwarnings(
    "ignore", message="Core Pydantic V1 functionality isn't compatible", category=UserWarning)

from .graph import build_graph, run_search  # noqa: E402
from .source import CraigslistBlocked, CraigslistSource, JobSource  # noqa: E402

__all__ = ["build_graph", "run_search", "CraigslistSource", "CraigslistBlocked", "JobSource"]
