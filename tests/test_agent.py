"""The ReAct wrapper wires up: a scripted fake model calls the search tool, then answers."""
import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from cljobs.agent import build_agent

from test_graph import FakeSource, geocoder, stub_classifier


class ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_calls_pipeline():
    model = ToolCallingFake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "find_jobs", "id": "1",
                                           "args": {"location": "02139", "radius_mi": 10}}]),
        AIMessage(content="Found 1 job: Warehouse Helper."),
    ]))
    agent = build_agent(model=model, source=FakeSource(), classifier=stub_classifier, geocoder=geocoder,
                        title_picker=lambda listings, job_type: {})
    out = agent.invoke({"messages": [{"role": "user", "content": "entry level jobs near 02139"}]},
                       config={"recursion_limit": 12})
    tool_msg = next(m for m in out["messages"] if m.type == "tool")
    payload = json.loads(tool_msg.content)
    assert [r["title"] for r in payload["results"]] == ["Warehouse Helper - No Experience Needed"]
    assert out["messages"][-1].content.startswith("Found 1 job")
