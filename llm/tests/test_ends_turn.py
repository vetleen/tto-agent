"""A successful call of an ``ends_turn`` tool (chat_ask_user_question) ends the
main agent's turn after that round: no further model call, one final
message_end with the turn's aggregated usage, ``loop_stop == "awaiting_user"``.
Only one such call runs per round; sub-agents ignore the flag."""

import json
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase
from pydantic import BaseModel, Field

from llm.pipelines.simple_chat import SimpleChatPipeline
from llm.tools.interfaces import ContextAwareTool
from llm.types.context import RunContext
from llm.types.messages import Message, ToolCall
from llm.types.requests import ChatRequest
from llm.types.responses import ChatResponse, Usage
from llm.types.streaming import StreamEvent

CALLS: list = []


class _AskInput(BaseModel):
    q: str = Field(description="q")


class _AskTool(ContextAwareTool):
    name: str = "ask"
    description: str = "asks"
    ends_turn: bool = True
    args_schema: type[BaseModel] = _AskInput

    def _run(self, q: str) -> str:
        CALLS.append(("ask", q))
        if q == "bad":
            return json.dumps({"status": "error", "message": "fix it"})
        return json.dumps({"status": "ok"})


class _OtherTool(ContextAwareTool):
    name: str = "other"
    description: str = "other"
    args_schema: type[BaseModel] = _AskInput

    def _run(self, q: str) -> str:
        CALLS.append(("other", q))
        return json.dumps({"status": "ok"})


def _call(i, name="ask", q="which?"):
    return {"id": f"c{i}", "name": name, "arguments": {"q": q}}


def _stream_of(data: dict):
    def gen():
        yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id="")
        yield StreamEvent(event_type="message_end", data=dict(data), sequence=2, run_id="")
    return gen()


class EndsTurnTests(SimpleTestCase):
    def setUp(self):
        CALLS.clear()
        tools = {"ask": _AskTool(), "other": _OtherTool()}
        registry = MagicMock()
        registry.return_value.get_tool.side_effect = lambda n: tools.get(n)
        self._registry = patch("llm.pipelines.simple_chat.get_tool_registry", registry)

    def _request(self, *, stream=True, agent_kind="main"):
        ctx = RunContext.create(user_id="1")
        ctx.agent_kind = agent_kind
        return ChatRequest(
            messages=[Message(role="user", content="go")],
            stream=stream, model="gpt-5.4", tools=["ask", "other"], context=ctx,
            params={"max_context_tokens": 200_000},
        )

    def _run_stream(self, request, datas):
        seen = []

        def fake_stream(req):
            seen.append(req)
            return _stream_of(datas[len(seen) - 1])

        fake_model = MagicMock()
        fake_model.stream.side_effect = fake_stream
        with patch("llm.pipelines.simple_chat.create_chat_model", return_value=fake_model), \
             self._registry:
            events = list(SimpleChatPipeline().stream(request))
        return events, seen

    def _run_generate(self, request, responses):
        seen = []

        def fake_generate(req):
            seen.append(req)
            return responses[len(seen) - 1]

        fake_model = MagicMock()
        fake_model.generate.side_effect = fake_generate
        with patch("llm.pipelines.simple_chat.create_chat_model", return_value=fake_model), \
             self._registry:
            response = SimpleChatPipeline().run(request)
        return response, seen

    # -- streaming -------------------------------------------------------

    def test_ok_call_ends_the_turn_without_another_model_call(self):
        request = self._request()
        events, seen = self._run_stream(request, [
            {"content": "", "tool_calls": [_call(1)], "input_tokens": 10,
             "output_tokens": 5, "total_tokens": 15, "stop_reason": "tool_use"},
        ])
        self.assertEqual(len(seen), 1)
        self.assertEqual(CALLS, [("ask", "which?")])
        types = [e.event_type for e in events]
        self.assertEqual(types.count("message_end"), 1)
        self.assertLess(types.index("tool_end"), types.index("message_end"))
        end = events[-1]
        self.assertEqual(end.event_type, "message_end")
        self.assertEqual(end.data["input_tokens"], 10)
        self.assertEqual(end.data["output_tokens"], 5)
        self.assertNotIn("tool_calls", end.data)
        self.assertNotIn("content", end.data)
        self.assertEqual(request.context.observability["loop_stop"], "awaiting_user")

    def test_usage_is_aggregated_over_earlier_rounds(self):
        request = self._request()
        events, seen = self._run_stream(request, [
            {"content": "", "tool_calls": [_call(1, "other")], "input_tokens": 10, "output_tokens": 5},
            {"content": "", "tool_calls": [_call(2)], "input_tokens": 20, "output_tokens": 3},
        ])
        self.assertEqual(len(seen), 2)
        self.assertEqual(events[-1].data["input_tokens"], 30)
        self.assertEqual(events[-1].data["output_tokens"], 8)

    def test_error_result_does_not_end_the_turn(self):
        request = self._request()
        _events, seen = self._run_stream(request, [
            {"content": "", "tool_calls": [_call(1, q="bad")]},
            {"content": "final answer"},
        ])
        self.assertEqual(len(seen), 2)
        self.assertEqual(request.context.observability["loop_stop"], "answered")

    def test_second_call_in_a_round_is_not_run(self):
        request = self._request()
        events, seen = self._run_stream(request, [
            {"content": "", "tool_calls": [_call(1), _call(2, "other"), _call(3, q="again")]},
        ])
        self.assertEqual(len(seen), 1)
        self.assertEqual(sorted(CALLS), [("ask", "which?"), ("other", "which?")])
        ends = {e.data["tool_call_id"]: e.data for e in events if e.event_type == "tool_end"}
        self.assertTrue(ends["c3"]["is_error"])
        self.assertIn("NOT run", ends["c3"]["result"])
        self.assertFalse(ends["c1"]["is_error"])
        self.assertEqual(list(ends), ["c1", "c2", "c3"])

    def test_subagent_ignores_the_flag(self):
        request = self._request(agent_kind="subagent")
        _events, seen = self._run_stream(request, [
            {"content": "", "tool_calls": [_call(1), _call(2, q="again")]},
            {"content": "final"},
        ])
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(CALLS), 2)
        self.assertEqual(request.context.observability["loop_stop"], "answered")

    # -- non-streaming ---------------------------------------------------

    def test_generate_ok_call_ends_the_turn(self):
        request = self._request(stream=False)
        asking = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[ToolCall(**_call(1))]),
            model="gpt-5.4",
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            metadata={},
        )
        response, seen = self._run_generate(request, [asking])
        self.assertEqual(len(seen), 1)
        self.assertEqual(response.message.content, "")
        self.assertFalse(response.message.tool_calls)
        self.assertEqual(response.usage.prompt_tokens, 10)
        self.assertEqual(request.context.observability["loop_stop"], "awaiting_user")

    def test_generate_error_result_continues(self):
        request = self._request(stream=False)
        asking = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[ToolCall(**_call(1, q="bad"))]),
            model="gpt-5.4", usage=None, metadata={},
        )
        final = ChatResponse(
            message=Message(role="assistant", content="final"), model="gpt-5.4",
            usage=None, metadata={},
        )
        response, seen = self._run_generate(request, [asking, final])
        self.assertEqual(len(seen), 2)
        self.assertEqual(response.message.content, "final")
