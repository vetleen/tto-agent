"""Tests for the simple_chat pipeline (tool loop and model delegation)."""

from datetime import datetime, timedelta, timezone
import json
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase, TestCase
from pydantic import BaseModel, Field

from llm.pipelines.simple_chat import SimpleChatPipeline
from llm.tools.interfaces import ContextAwareTool
from llm.types.context import RunContext
from llm.types.messages import Message, ToolCall
from llm.types.requests import ChatRequest
from llm.types.responses import ChatResponse, Usage
from llm.types.streaming import StreamEvent


class _MockInput(BaseModel):
    a: float = Field(description="First number")
    b: float = Field(description="Second number")


class _MockToolImpl(ContextAwareTool):
    name: str = "document_search"
    description: str = "A mock tool"
    args_schema: type[BaseModel] = _MockInput
    _return_value: str = '{"result": 5}'

    def _run(self, a: float, b: float) -> str:
        return self._return_value


class _LabeledMockTool(ContextAwareTool):
    """Mock tool exercising start_label/end_label + end_label_for_result."""

    name: str = "document_search"
    description: str = "A labeled mock tool"
    args_schema: type[BaseModel] = _MockInput
    start_label: str = "Scanning..."
    end_label: str = "Scanned"
    _return_value: str = '{"count": 7}'

    def _run(self, a: float, b: float) -> str:
        return self._return_value

    def end_label_for_result(self, result: dict):
        n = result.get("count")
        return None if n is None else f"Found {n}"

    def result_image_ids(self, result: dict):
        return [result["image"]] if result.get("image") else []


class _AttachSimInput(BaseModel):
    note: str = Field(default="", description="unused")


class _AttachSimTool(ContextAwareTool):
    """Simulates chat_skill_attach: pushes a tool name onto the shared
    RunContext.added_tool_names so the pipeline unlocks it mid-loop."""

    name: str = "chat_skill_attach"
    description: str = "attach sim"
    args_schema: type[BaseModel] = _AttachSimInput

    def _run(self, **kwargs) -> str:
        if self.context is not None:
            self.context.added_tool_names.append("late_tool")
        return '{"status": "ok"}'


class SimpleChatPipelineTests(TestCase):
    """Test simple_chat pipeline: tool loop and model delegation."""

    def test_run_no_tools_delegates_directly_to_model(self):
        """When request.tools is None/empty, pipeline delegates to model without tool loop."""
        request = ChatRequest(
            messages=[Message(role="user", content="Hello")],
            stream=False,
            model="gpt-4o-mini",
            context=RunContext.create(),
        )
        fake_response = ChatResponse(
            message=Message(role="assistant", content="Hi there"),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.return_value = fake_response

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create:
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)
            mock_create.assert_called_once_with("gpt-4o-mini")
            fake_model.generate.assert_called_once()
            # Request should not have tool_schemas
            call_args = fake_model.generate.call_args[0][0]
            self.assertIsNone(call_args.tool_schemas)
        self.assertEqual(response.message.content, "Hi there")

    def _make_mock_tool(self, name="mock_tool"):
        """Create a mock ContextAwareTool for testing."""
        tool = _MockToolImpl(name=name)
        return tool

    def _patch_tool_registry(self, tool):
        """Return a patch context for get_tool_registry that returns the given tool."""
        mock_registry = MagicMock()
        mock_registry.return_value.get_tool.side_effect = lambda n: tool if n == tool.name else None
        return patch("llm.pipelines.simple_chat.get_tool_registry", mock_registry)

    def _patch_tool_registry_multi(self, tools_by_name):
        """Patch get_tool_registry to resolve any of several tools by name."""
        mock_registry = MagicMock()
        mock_registry.return_value.get_tool.side_effect = lambda n: tools_by_name.get(n)
        return patch("llm.pipelines.simple_chat.get_tool_registry", mock_registry)

    def test_stream_tool_added_mid_loop_becomes_callable(self):
        """A tool that pushes a name onto context.added_tool_names on iteration 1
        makes that previously-absent tool callable on iteration 2 of the SAME turn."""
        attach_tool = _AttachSimTool()
        late_tool = _MockToolImpl(name="late_tool")
        late_tool._return_value = '{"late": true}'
        tools_by_name = {"chat_skill_attach": attach_tool, "late_tool": late_tool}

        request = ChatRequest(
            messages=[Message(role="user", content="attach then use")],
            stream=True,
            model="gpt-4o-mini",
            tools=["chat_skill_attach"],  # late_tool NOT initially available
            context=RunContext.create(),
        )

        def stream_attach(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "a1", "name": "chat_skill_attach", "arguments": {}}],
            }, sequence=2, run_id="")

        def stream_use_late(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "l1", "name": "late_tool", "arguments": {"a": 1, "b": 2}}],
            }, sequence=2, run_id="")

        def stream_final(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "done"}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "done"}, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [stream_attach(None), stream_use_late(None), stream_final(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry_multi(tools_by_name):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        # late_tool actually executed (not an "Unknown tool" error result)
        late_ends = [
            e for e in events
            if e.event_type == "tool_end" and e.data["tool_name"] == "late_tool"
        ]
        self.assertEqual(len(late_ends), 1)
        self.assertIn("late", late_ends[0].data["result"])
        self.assertNotIn("Unknown tool", late_ends[0].data["result"])
        # Iteration 2's request was sent the enlarged tool set.
        self.assertEqual(fake_model.stream.call_count, 3)
        second_req = fake_model.stream.call_args_list[1][0][0]
        self.assertIn("late_tool", {t.name for t in second_req.tool_schemas})

    def test_run_tool_added_mid_loop_becomes_callable(self):
        """Same mid-loop unlock in the non-streaming run() loop."""
        attach_tool = _AttachSimTool()
        late_tool = _MockToolImpl(name="late_tool")
        late_tool._return_value = '{"late": true}'
        tools_by_name = {"chat_skill_attach": attach_tool, "late_tool": late_tool}

        request = ChatRequest(
            messages=[Message(role="user", content="attach then use")],
            stream=False,
            model="gpt-4o-mini",
            tools=["chat_skill_attach"],
            context=RunContext.create(),
        )

        def _tc(id_, name, args):
            return ChatResponse(
                message=Message(role="assistant", content="", tool_calls=[
                    ToolCall(id=id_, name=name, arguments=args)]),
                model="gpt-4o-mini", usage=None, metadata={},
            )

        attach_call = _tc("a1", "chat_skill_attach", {})
        late_call = _tc("l1", "late_tool", {"a": 1, "b": 2})
        final = ChatResponse(
            message=Message(role="assistant", content="done"),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [attach_call, late_call, final]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry_multi(tools_by_name):
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)

        self.assertEqual(fake_model.generate.call_count, 3)
        self.assertEqual(response.message.content, "done")
        # Iteration 2 carried the enlarged tool set...
        second_req = fake_model.generate.call_args_list[1][0][0]
        self.assertIn("late_tool", {t.name for t in second_req.tool_schemas})
        # ...and late_tool's result reached history (executed, not "Unknown tool").
        third_req = fake_model.generate.call_args_list[2][0][0]
        tool_msgs = [m for m in third_req.messages if m.role == "tool"]
        self.assertTrue(any("late" in m.content for m in tool_msgs))
        self.assertFalse(any("Unknown tool" in m.content for m in tool_msgs))

    def test_expand_tools_from_context_dedupes_and_noops(self):
        """_expand_tools_from_context is a no-op with nothing queued, drains the
        slot, and never duplicates a tool already in the dispatch map."""
        pipeline = SimpleChatPipeline()
        existing = _MockToolImpl(name="document_search")
        tools = [existing]
        tool_by_name = {"document_search": existing}
        ctx = RunContext.create()
        req = ChatRequest(
            messages=[Message(role="user", content="x")],
            model="gpt-4o-mini", context=ctx,
        )

        # Nothing queued -> same list, unchanged map.
        out = pipeline._expand_tools_from_context(tools, tool_by_name, req)
        self.assertIs(out, tools)
        self.assertEqual(set(tool_by_name), {"document_search"})

        # Queued name already active -> deduped (no growth), slot drained.
        ctx.added_tool_names.append("document_search")
        out = pipeline._expand_tools_from_context(tools, tool_by_name, req)
        self.assertEqual(len(out), 1)
        self.assertEqual(ctx.added_tool_names, [])

    def test_run_tool_loop_executes_tool_and_returns_final_response(self):
        """Model returns tool_calls on first call, then text on second; tool is executed."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="What is 2 + 3?")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )
        tool_call = ToolCall(id="call_1", name="document_search", arguments={"a": 2, "b": 3})
        response_with_tool = ChatResponse(
            message=Message(
                role="assistant",
                content="",
                tool_calls=[tool_call],
            ),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        final_response = ChatResponse(
            message=Message(role="assistant", content="The sum is 5."),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [response_with_tool, final_response]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)

        self.assertEqual(fake_model.generate.call_count, 2)
        self.assertEqual(response.message.content, "The sum is 5.")
        # First call had tool_schemas, second had messages with assistant + tool result
        first_call = fake_model.generate.call_args_list[0][0][0]
        self.assertIsNotNone(first_call.tool_schemas)
        self.assertEqual(len(first_call.messages), 1)
        second_call = fake_model.generate.call_args_list[1][0][0]
        self.assertEqual(len(second_call.messages), 3)  # user, assistant with tool_calls, tool result
        self.assertEqual(second_call.messages[2].role, "tool")
        self.assertIn("5", second_call.messages[2].content)

    def test_model_branch_calls_factory_and_returns_response(self):
        request = ChatRequest(
            messages=[Message(role="user", content="Hello")],
            stream=False,
            model="gpt-4o-mini",
            context=RunContext.create(),
        )
        fake_response = ChatResponse(
            message=Message(role="assistant", content="Hi there"),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.return_value = fake_response

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create:
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)
            mock_create.assert_called_once_with("gpt-4o-mini")
            fake_model.generate.assert_called_once()
        self.assertEqual(response.message.content, "Hi there")

    def test_model_branch_stream_yields_from_model(self):
        request = ChatRequest(
            messages=[Message(role="user", content="Hi")],
            stream=True,
            model="gpt-4o-mini",
            context=RunContext.create(),
        )
        def fake_stream(req):
            yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id=req.context.run_id)
            yield StreamEvent(event_type="token", data={"text": "Hello"}, sequence=2, run_id=req.context.run_id)
            yield StreamEvent(event_type="message_end", data={}, sequence=3, run_id=req.context.run_id)

        fake_model = MagicMock()
        fake_model.stream.side_effect = fake_stream

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create:
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))
        self.assertEqual(len(events), 3)
        self.assertEqual(events[1].data.get("text"), "Hello")

    def test_run_no_user_message_delegates_to_model(self):
        """When there is no user message, pipeline delegates to model (model branch)."""
        request = ChatRequest(
            messages=[Message(role="assistant", content="Only assistant")],
            stream=False,
            model="gpt-4o-mini",
            context=RunContext.create(),
        )
        fake_response = ChatResponse(
            message=Message(role="assistant", content="Echo"),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.return_value = fake_response
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create:
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)
            mock_create.assert_called_once_with("gpt-4o-mini")
        self.assertEqual(response.message.content, "Echo")

    def test_run_missing_model_raises_value_error(self):
        """When request.model is empty, pipeline raises ValueError."""
        request = ChatRequest(
            messages=[Message(role="user", content="Hello")],
            stream=False,
            model="",
            context=RunContext.create(),
        )
        with self.assertRaises(ValueError) as ctx:
            SimpleChatPipeline().run(request)
        self.assertIn("model", str(ctx.exception))

    def test_stream_missing_model_raises_value_error(self):
        """When request.model is empty, stream raises ValueError."""
        request = ChatRequest(
            messages=[Message(role="user", content="Hello")],
            stream=True,
            model="",
            context=RunContext.create(),
        )
        with self.assertRaises(ValueError) as ctx:
            list(SimpleChatPipeline().stream(request))
        self.assertIn("model", str(ctx.exception))

    def test_run_max_iterations_strips_tools_and_returns(self):
        """When model keeps returning tool_calls, cap at max_tool_iterations then final generate."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Loop")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        tool_response = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        final_response = ChatResponse(
            message=Message(role="assistant", content="Done."),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        fake_model = MagicMock()
        # Return tool_calls for 3 rounds, then final response when tool_schemas stripped
        fake_model.generate.side_effect = [tool_response, tool_response, tool_response, final_response]

        pipeline = SimpleChatPipeline(max_tool_iterations=3)
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            response = pipeline.run(request)

        # 3 tool rounds + 1 final. The final call keeps its tools bound (a stable
        # request prefix) and disables them via tool_choice="none".
        self.assertEqual(fake_model.generate.call_count, 4)
        last_call = fake_model.generate.call_args_list[3][0][0]
        self.assertEqual([t.name for t in last_call.tool_schemas], ["document_search"])
        self.assertEqual(last_call.params["_tool_choice"], "none")
        self.assertEqual(response.message.content, "Done.")

    def test_run_final_call_ignores_stray_tool_calls(self):
        """A tool call returned despite tool_choice="none" is dropped, never
        persisted (an unanswered tool call would 400 the next turn)."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Loop")],
            stream=False, model="gpt-4o-mini", tools=["document_search"],
            context=RunContext.create(),
        )
        tool_response = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[
                ToolCall(id="c1", name="document_search", arguments={})]),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        stray = ChatResponse(
            message=Message(role="assistant", content="Answer.", tool_calls=[
                ToolCall(id="c9", name="document_search", arguments={})]),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [tool_response, stray]
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            response = SimpleChatPipeline(max_tool_iterations=1).run(request)
        self.assertEqual(response.message.content, "Answer.")
        self.assertFalse(response.message.tool_calls)

    def test_resolve_tools_skips_unknown_names(self):
        """Unknown tool names are skipped, not raised — a stale skill tool must
        never crash a turn."""
        resolved = SimpleChatPipeline()._resolve_tools(["nonexistent_tool"])
        self.assertEqual(resolved, [])

    def test_resolve_tools_keeps_known_drops_unknown(self):
        mock_tool = self._make_mock_tool("document_search")
        with self._patch_tool_registry(mock_tool):
            resolved = SimpleChatPipeline()._resolve_tools(
                ["document_search", "nonexistent_tool"]
            )
        self.assertEqual([t.name for t in resolved], ["document_search"])

    def test_run_with_only_unknown_tool_completes(self):
        """A skill whose only declared tool no longer exists still completes."""
        request = ChatRequest(
            messages=[Message(role="user", content="Hi")],
            stream=False,
            model="gpt-4o-mini",
            tools=["nonexistent_tool"],
            context=RunContext.create(),
        )
        fake_response = ChatResponse(
            message=Message(role="assistant", content="Hello"),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.return_value = fake_response
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create:
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)
        self.assertEqual(response.message.content, "Hello")

    def test_run_tool_error_sent_back_to_llm(self):
        """When tool._run() raises, error JSON is appended as tool message and LLM gets another turn."""
        # Create a tool that raises
        class _ErrorTool(ContextAwareTool):
            name: str = "document_search"
            description: str = "A tool that errors"
            args_schema: type[BaseModel] = _MockInput
            def _run(self, a: float, b: float) -> str:
                raise ValueError("Invalid arguments")

        mock_tool = _ErrorTool()
        request = ChatRequest(
            messages=[Message(role="user", content="Use bad tool")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 0, "b": 0})
        tool_response = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        final_response = ChatResponse(
            message=Message(role="assistant", content="I apologize for the error."),
            model="gpt-4o-mini",
            usage=None,
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [tool_response, final_response]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            # The crash must be logged (not silently swallowed) so a regression
            # is visible in Sentry, while the error is still returned to the model.
            with self.assertLogs("llm.pipelines.simple_chat", level="ERROR") as logs:
                response = SimpleChatPipeline().run(request)

        self.assertTrue(
            any("document_search" in line for line in logs.output),
            "tool crash should be logged at ERROR with the tool name",
        )
        self.assertEqual(fake_model.generate.call_count, 2)
        second_req = fake_model.generate.call_args_list[1][0][0]
        tool_msg = second_req.messages[2]
        self.assertEqual(tool_msg.role, "tool")
        self.assertIn("error", tool_msg.content.lower())
        self.assertEqual(response.message.content, "I apologize for the error.")

    def test_stream_with_tools_emits_tool_start_and_tool_end(self):
        """When model returns tool_calls in stream path, tool_start/tool_end events are
        emitted and the final response streams tokens in real-time."""
        mock_tool = self._make_mock_tool("document_search")
        mock_tool._return_value = '{"result": 3}'
        request = ChatRequest(
            messages=[Message(role="user", content="Add 1 and 2")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )

        def fake_tool_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "s1", "name": "document_search", "arguments": {"a": 1, "b": 2}}],
            }, sequence=2, run_id="")

        def fake_final_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "The result is 3."}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "The result is 3."}, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [fake_tool_stream(None), fake_final_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        # Verify tool events
        tool_starts = [e for e in events if e.event_type == "tool_start"]
        tool_ends = [e for e in events if e.event_type == "tool_end"]
        self.assertEqual(len(tool_starts), 1)
        self.assertEqual(len(tool_ends), 1)
        self.assertEqual(tool_starts[0].data["tool_name"], "document_search")
        self.assertEqual(tool_starts[0].data["tool_call_id"], "s1")
        self.assertEqual(tool_starts[0].data["arguments"], {"a": 1, "b": 2})
        self.assertEqual(tool_ends[0].data["tool_name"], "document_search")
        self.assertIn("3", tool_ends[0].data["result"])
        # display_label ships with every tool event; the bare mock tool inherits
        # the base-class defaults.
        self.assertEqual(tool_starts[0].data["display_label"], "Working...")
        self.assertEqual(tool_ends[0].data["display_label"], "Done")

        # Verify stream() was called (not generate()) for all iterations
        self.assertEqual(fake_model.stream.call_count, 2)
        fake_model.generate.assert_not_called()

        # Verify streamed tokens for final response
        tokens = [e for e in events if e.event_type == "token"]
        self.assertEqual(len(tokens), 1)
        self.assertEqual(tokens[0].data["text"], "The result is 3.")

    def test_stream_beats_the_heartbeat_on_every_chunk(self):
        """Each streamed chunk signals progress (RunContext.note_activity), so
        a long live generation never looks hung to the sub-agent sweeper."""
        mock_tool = self._make_mock_tool("document_search")
        mock_tool._return_value = '{"result": 3}'
        ctx = RunContext.create()
        ctx.agent_kind = "subagent"
        beats = []
        ctx.on_activity = lambda: beats.append(1)
        request = ChatRequest(
            messages=[Message(role="user", content="Add 1 and 2")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=ctx,
        )

        def fake_tool_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "s1", "name": "document_search", "arguments": {"a": 1}}],
            }, sequence=2, run_id="")

        def fake_final_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            for i in range(5):
                yield StreamEvent(event_type="token", data={"text": f"t{i}"}, sequence=2 + i, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "t0t1t2t3t4"}, sequence=8, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [fake_tool_stream(None), fake_final_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            list(SimpleChatPipeline().stream(request))

        # 2 + 7 streamed events, plus the round starts and the tool call's end.
        self.assertGreaterEqual(len(beats), 9)

    def test_stream_ships_display_label_from_tool(self):
        """tool_start/tool_end carry display_label from the tool's metadata;
        end_label_for_result drives the completion label, falling back to
        end_label when the result is not a JSON dict."""
        def run_with_result(return_value):
            tool = _LabeledMockTool(name="document_search")
            tool._return_value = return_value
            request = ChatRequest(
                messages=[Message(role="user", content="go")],
                stream=True, model="gpt-4o-mini", tools=["document_search"],
                context=RunContext.create(),
            )

            def fake_tool_stream(req):
                yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
                yield StreamEvent(event_type="message_end", data={
                    "content": "",
                    "tool_calls": [{"id": "s1", "name": "document_search", "arguments": {"a": 1, "b": 2}}],
                }, sequence=2, run_id="")

            def fake_final_stream(req):
                yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
                yield StreamEvent(event_type="message_end", data={"content": "ok"}, sequence=2, run_id="")

            fake_model = MagicMock()
            fake_model.stream.side_effect = [fake_tool_stream(None), fake_final_stream(None)]
            with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
                 self._patch_tool_registry(tool):
                mock_create.return_value = fake_model
                events = list(SimpleChatPipeline().stream(request))
            starts = [e for e in events if e.event_type == "tool_start"]
            ends = [e for e in events if e.event_type == "tool_end"]
            return starts[0].data["display_label"], ends[0].data["display_label"]

        start_label, end_label = run_with_result('{"count": 7}')
        self.assertEqual(start_label, "Scanning...")
        self.assertEqual(end_label, "Found 7")

        # Non-JSON result → fall back to the static end_label
        _, end_label = run_with_result("plain text, not json")
        self.assertEqual(end_label, "Scanned")

    def test_tool_end_flags_error_results(self):
        """tool_end carries is_error, keyed on the tool's {"status": "error"}
        result, so the client never draws a success check for a refusal."""
        def end_event_for(return_value):
            tool = _LabeledMockTool(name="document_search")
            tool._return_value = return_value
            request = ChatRequest(
                messages=[Message(role="user", content="go")],
                stream=True, model="gpt-4o-mini", tools=["document_search"],
                context=RunContext.create(),
            )

            def fake_tool_stream(req):
                yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
                yield StreamEvent(event_type="message_end", data={
                    "content": "",
                    "tool_calls": [{"id": "s1", "name": "document_search", "arguments": {"a": 1, "b": 2}}],
                }, sequence=2, run_id="")

            def fake_final_stream(req):
                yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
                yield StreamEvent(event_type="message_end", data={"content": "ok"}, sequence=2, run_id="")

            fake_model = MagicMock()
            fake_model.stream.side_effect = [fake_tool_stream(None), fake_final_stream(None)]
            with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
                 self._patch_tool_registry(tool):
                mock_create.return_value = fake_model
                events = list(SimpleChatPipeline().stream(request))
            return next(e for e in events if e.event_type == "tool_end").data

        self.assertTrue(end_event_for('{"status": "error", "message": "nope"}')["is_error"])
        self.assertFalse(end_event_for('{"status": "ok", "count": 1}')["is_error"])
        self.assertFalse(end_event_for('{"count": 7}')["is_error"])
        self.assertFalse(end_event_for("plain text, not json")["is_error"])

        # Images a call produced ride on tool_end, for thumbnails on its row.
        image_id = "0f8fad5b-d9cb-469f-a165-70867728950e"
        self.assertEqual(
            end_event_for('{"status": "ok", "image": "%s"}' % image_id)["images"], [image_id]
        )
        self.assertEqual(end_event_for('{"count": 7}')["images"], [])
        self.assertEqual(end_event_for("plain text, not json")["images"], [])

    def test_safe_result_dict(self):
        """_safe_result_dict returns a dict only for JSON objects, else None."""
        from llm.pipelines.simple_chat import _safe_result_dict
        self.assertEqual(_safe_result_dict('{"a": 1}'), {"a": 1})
        self.assertIsNone(_safe_result_dict("not json"))
        self.assertIsNone(_safe_result_dict("[1, 2, 3]"))
        self.assertIsNone(_safe_result_dict("42"))

    def test_real_tool_end_labels(self):
        """Representative real tools compute their dynamic completion labels."""
        from chat.tool_loops import LoopListTool
        from chat.subagent_tool import CreateSubagentTool
        self.assertEqual(LoopListTool().end_label_for_result({"count": 2}), "Found 2 loops")
        self.assertEqual(LoopListTool().end_label_for_result({"count": 1}), "Found 1 loop")
        self.assertIsNone(LoopListTool().end_label_for_result({}))
        sub = CreateSubagentTool()
        self.assertEqual(sub.end_label_for_result({"status": "queued"}), "Sub-agent queued")
        self.assertEqual(sub.end_label_for_result({"status": "error"}), "Sub-agent failed")
        self.assertIsNone(sub.end_label_for_result({"status": "weird"}))

    def test_stream_cancel_check_aborts_before_model_call(self):
        """A sub-agent cancels via a DB-poll ``_cancel_check`` (no threading.Event);
        the streaming tool loop must honor it like the consumer's ``_cancel_event``."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="go")],
            stream=True, model="gpt-4o-mini", tools=["document_search"],
            context=RunContext.create(),
            params={"_cancel_check": lambda: True},
        )
        fake_model = MagicMock()
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))
        self.assertEqual(events, [])
        fake_model.stream.assert_not_called()

    def test_stream_cancel_check_polled_per_iteration_not_per_token(self):
        """``_cancel_check`` is a DB query — it must be polled per-iteration, never
        per streamed token (which would hammer the DB)."""
        mock_tool = self._make_mock_tool("document_search")
        mock_tool._return_value = '{"result": 3}'
        cancel_check = MagicMock(return_value=False)
        request = ChatRequest(
            messages=[Message(role="user", content="go")],
            stream=True, model="gpt-4o-mini", tools=["document_search"],
            context=RunContext.create(),
            params={"_cancel_check": cancel_check},
        )

        def fake_tool_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "s1", "name": "document_search", "arguments": {"a": 1, "b": 2}}],
            }, sequence=2, run_id="")

        def fake_final_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
            for i in range(20):
                yield StreamEvent(event_type="token", data={"text": f"t{i} "}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "done"}, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [fake_tool_stream(None), fake_final_stream(None)]
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        tokens = [e for e in events if e.event_type == "token"]
        self.assertEqual(len(tokens), 20)  # all tokens streamed through
        # Per-iteration polling: a small constant number of checks (loop-top,
        # post-stream, post-tool_start per iteration), far fewer than 20 tokens —
        # cancel_check must never be polled per token (it is a DB query).
        self.assertLessEqual(cancel_check.call_count, 6)
        self.assertLess(cancel_check.call_count, len(tokens))

    def test_stream_cancel_event_unset_completes_normally(self):
        """Passing only the consumer's ``_cancel_event`` (unset) is unaffected by
        the ``_cancel_check`` addition — backward-compatible for the orchestrator."""
        import threading

        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="go")],
            stream=True, model="gpt-4o-mini", tools=["document_search"],
            context=RunContext.create(),
            params={"_cancel_event": threading.Event()},
        )

        def fake_final_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "done"}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "done"}, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [fake_final_stream(None)]
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))
        tokens = [e for e in events if e.event_type == "token"]
        self.assertEqual(len(tokens), 1)

    def test_stream_tool_start_emitted_before_execution(self):
        """tool_start must be yielded BEFORE the tool runs, not after."""
        execution_log = []

        class _TimingTool(ContextAwareTool):
            name: str = "document_search"
            description: str = "Records execution order"
            args_schema: type[BaseModel] = _MockInput
            def _run(self, a: float, b: float) -> str:
                execution_log.append("tool_executed")
                return '{"ok": true}'

        mock_tool = _TimingTool()
        request = ChatRequest(
            messages=[Message(role="user", content="test")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )

        def fake_tool_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "t1", "name": "document_search", "arguments": {"a": 1, "b": 1}}],
            }, sequence=2, run_id="")

        def fake_final_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "Done"}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "Done"}, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [fake_tool_stream(None), fake_final_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            for event in SimpleChatPipeline().stream(request):
                if event.event_type == "tool_start":
                    execution_log.append("tool_start_yielded")
                elif event.event_type == "tool_end":
                    execution_log.append("tool_end_yielded")

        # tool_start must appear before tool_executed, and tool_end after
        self.assertEqual(execution_log, [
            "tool_start_yielded",
            "tool_executed",
            "tool_end_yielded",
        ])

    def test_stream_uses_real_streaming_for_all_iterations(self):
        """All iterations (tool-calling and final) should use stream(), not generate()."""
        request = ChatRequest(
            messages=[Message(role="user", content="test")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )
        mock_tool = self._make_mock_tool("document_search")

        def fake_tool_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "t1", "name": "document_search", "arguments": {"a": 1, "b": 1}}],
            }, sequence=2, run_id="")

        def fake_final_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "Answer"}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "Answer"}, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [fake_tool_stream(None), fake_final_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            list(SimpleChatPipeline().stream(request))

        # stream() used for all iterations, generate() never called
        self.assertEqual(fake_model.stream.call_count, 2)
        fake_model.generate.assert_not_called()

    def test_stream_respects_per_request_max_iterations(self):
        """Per-request max_tool_iterations override should work in streaming mode."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Loop")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
            params={"max_tool_iterations": 2},
        )

        def fake_tool_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "c1", "name": "document_search", "arguments": {"a": 1, "b": 2}}],
            }, sequence=2, run_id="")

        def fake_final_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "Capped."}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={"content": "Capped."}, sequence=3, run_id="")

        fake_model = MagicMock()
        # 2 tool rounds + 1 final stream (after max iterations)
        fake_model.stream.side_effect = [
            fake_tool_stream(None), fake_tool_stream(None), fake_final_stream(None),
        ]

        pipeline = SimpleChatPipeline(max_tool_iterations=10)  # default=10 but request says 2
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(pipeline.stream(request))

        # Should be 2 tool rounds + 1 final = 3 stream calls
        self.assertEqual(fake_model.stream.call_count, 3)
        tokens = [e for e in events if e.event_type == "token"]
        self.assertEqual(len(tokens), 1)
        self.assertEqual(tokens[0].data["text"], "Capped.")

    def test_stream_final_response_is_real_streaming(self):
        """Final response (no tool calls) is emitted as message_start, token, message_end."""
        request = ChatRequest(
            messages=[Message(role="user", content="Hi")],
            stream=True,
            model="gpt-4o-mini",
            context=RunContext.create(),
        )
        def fake_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "gpt-4o-mini"}, sequence=1, run_id=req.context.run_id)
            yield StreamEvent(event_type="token", data={"text": "Hello"}, sequence=2, run_id=req.context.run_id)
            yield StreamEvent(event_type="message_end", data={}, sequence=3, run_id=req.context.run_id)

        fake_model = MagicMock()
        fake_model.stream.side_effect = fake_stream

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create:
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        self.assertEqual(events[0].event_type, "message_start")
        self.assertEqual(events[1].event_type, "token")
        self.assertEqual(events[1].data.get("text"), "Hello")
        self.assertEqual(events[2].event_type, "message_end")

    def test_run_tool_loop_aggregates_usage_across_iterations(self):
        """Usage from all tool loop iterations should be summed, not just the last."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Multi-step")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})

        iter1 = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini",
            usage=Usage(prompt_tokens=500, completion_tokens=100, total_tokens=600, cost_usd=0.01),
            metadata={},
        )
        iter2 = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini",
            usage=Usage(prompt_tokens=800, completion_tokens=150, total_tokens=950, cached_tokens=200, cost_usd=0.02),
            metadata={},
        )
        final = ChatResponse(
            message=Message(role="assistant", content="Done."),
            model="gpt-4o-mini",
            usage=Usage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200, cost_usd=0.03),
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [iter1, iter2, final]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)

        self.assertEqual(response.message.content, "Done.")
        self.assertIsNotNone(response.usage)
        self.assertEqual(response.usage.prompt_tokens, 2300)
        self.assertEqual(response.usage.completion_tokens, 450)
        self.assertEqual(response.usage.total_tokens, 2750)
        self.assertEqual(response.usage.cached_tokens, 200)
        self.assertAlmostEqual(response.usage.cost_usd, 0.06)

    def test_stream_tool_loop_aggregates_usage_across_iterations(self):
        """Streaming tool loop should aggregate usage from all iterations into message_end."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Multi-step stream")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )

        def tool_stream(req):
            yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "t1", "name": "document_search", "arguments": {"a": 1, "b": 1}}],
                "input_tokens": 500, "output_tokens": 100, "total_tokens": 600, "cost_usd": 0.01,
            }, sequence=2, run_id="")

        def final_stream(req):
            yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "Done"}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "Done",
                "input_tokens": 800, "output_tokens": 200, "total_tokens": 1000, "cost_usd": 0.02,
            }, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [tool_stream(None), final_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        end_events = [e for e in events if e.event_type == "message_end"]
        self.assertEqual(len(end_events), 1)
        end_data = end_events[0].data
        self.assertEqual(end_data["input_tokens"], 1300)
        self.assertEqual(end_data["output_tokens"], 300)
        self.assertEqual(end_data["total_tokens"], 1600)
        self.assertAlmostEqual(end_data["cost_usd"], 0.03)

    def test_stream_error_emits_usage_only_message_end(self):
        """A provider error ends the stream with a USAGE-ONLY message_end (so the
        ERROR row can log accumulated tokens/cost) — never content/tool_calls.
        log_stream keys status off the error event, so it still logs ERROR even
        with this message_end present (see the logger tests)."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Hi")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )

        def error_stream(req):
            yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "partial"}, sequence=2, run_id="")
            yield StreamEvent(event_type="error", data={
                "message": "Provider overloaded", "error_code": "overloaded",
            }, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [error_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        self.assertEqual(fake_model.stream.call_count, 1)
        error_events = [e for e in events if e.event_type == "error"]
        end_events = [e for e in events if e.event_type == "message_end"]
        self.assertEqual(len(error_events), 1)
        self.assertEqual(len(end_events), 1)
        # Usage-only: no content / tool_calls leak into the terminal event (so
        # the frontend's post-error message_end stays a no-op).
        self.assertNotIn("content", end_events[0].data)
        self.assertNotIn("tool_calls", end_events[0].data)
        self.assertIn("input_tokens", end_events[0].data)

    def test_stream_error_in_final_exhaustion_stream_emits_usage_message_end(self):
        """Same usage-only message_end for the tool-stripped final stream."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Hi")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
            params={"max_tool_iterations": 0},  # skip straight to the final stream
        )

        def error_stream(req):
            yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id="")
            yield StreamEvent(event_type="error", data={
                "message": "Rate limited", "error_code": "rate_limited",
            }, sequence=2, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [error_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        self.assertEqual(len([e for e in events if e.event_type == "error"]), 1)
        end_events = [e for e in events if e.event_type == "message_end"]
        self.assertEqual(len(end_events), 1)
        self.assertNotIn("content", end_events[0].data)

    def test_stream_error_message_end_carries_prior_iteration_usage(self):
        """When a later tool-loop iteration errors, usage from earlier successful
        iterations must survive in the message_end so the ERROR row isn't logged
        with NULL tokens/cost (the whole point of the usage-only message_end)."""
        mock_tool = self._make_mock_tool("document_search")
        mock_tool._return_value = '{"result": 3}'
        request = ChatRequest(
            messages=[Message(role="user", content="go")],
            stream=True, model="gpt-4o-mini", tools=["document_search"],
            context=RunContext.create(),
        )

        def iter1_stream(req):
            yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                "cost_usd": 0.01,
                "tool_calls": [{"id": "s1", "name": "document_search", "arguments": {"a": 1, "b": 2}}],
            }, sequence=2, run_id="")

        def iter2_error(req):
            yield StreamEvent(event_type="message_start", data={"model": "m"}, sequence=1, run_id="")
            yield StreamEvent(event_type="error", data={
                "message": "Provider overloaded", "error_code": "overloaded",
            }, sequence=2, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [iter1_stream(None), iter2_error(None)]
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        self.assertEqual(len([e for e in events if e.event_type == "error"]), 1)
        end_events = [e for e in events if e.event_type == "message_end"]
        self.assertEqual(len(end_events), 1)
        # Iteration 1's usage/cost survived the iteration-2 error.
        self.assertEqual(end_events[0].data["input_tokens"], 100)
        self.assertEqual(end_events[0].data["output_tokens"], 20)
        self.assertAlmostEqual(end_events[0].data["cost_usd"], 0.01)

    def test_run_tool_loop_aggregates_cache_and_reasoning_tokens(self):
        """cache_write and reasoning tokens must aggregate across iterations too."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Multi-step")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        iter1 = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini",
            usage=Usage(
                prompt_tokens=500, completion_tokens=100, total_tokens=600,
                cached_tokens=100, cache_write_tokens=300, reasoning_tokens=40,
            ),
            metadata={},
        )
        final = ChatResponse(
            message=Message(role="assistant", content="Done."),
            model="gpt-4o-mini",
            usage=Usage(
                prompt_tokens=800, completion_tokens=200, total_tokens=1000,
                cached_tokens=400, cache_write_tokens=50, reasoning_tokens=60,
            ),
            metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [iter1, final]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            response = SimpleChatPipeline().run(request)

        self.assertEqual(response.usage.cached_tokens, 500)
        self.assertEqual(response.usage.cache_write_tokens, 350)
        self.assertEqual(response.usage.reasoning_tokens, 100)

    def test_stream_tool_loop_aggregates_cache_and_reasoning_tokens(self):
        """Streaming loop: cached/cache_write/reasoning tokens summed into message_end."""
        mock_tool = self._make_mock_tool("document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Multi-step stream")],
            stream=True,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),
        )

        def tool_stream(req):
            yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "",
                "tool_calls": [{"id": "t1", "name": "document_search", "arguments": {"a": 1, "b": 1}}],
                "input_tokens": 500, "output_tokens": 100, "total_tokens": 600,
                "cached_tokens": 100, "cache_write_tokens": 300, "reasoning_tokens": 40,
            }, sequence=2, run_id="")

        def final_stream(req):
            yield StreamEvent(event_type="message_start", data={}, sequence=1, run_id="")
            yield StreamEvent(event_type="token", data={"text": "Done"}, sequence=2, run_id="")
            yield StreamEvent(event_type="message_end", data={
                "content": "Done",
                "input_tokens": 800, "output_tokens": 200, "total_tokens": 1000,
                "cached_tokens": 400, "cache_write_tokens": 50, "reasoning_tokens": 60,
            }, sequence=3, run_id="")

        fake_model = MagicMock()
        fake_model.stream.side_effect = [tool_stream(None), final_stream(None)]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            events = list(SimpleChatPipeline().stream(request))

        end_data = [e for e in events if e.event_type == "message_end"][0].data
        self.assertEqual(end_data["cached_tokens"], 500)
        self.assertEqual(end_data["cache_write_tokens"], 350)
        self.assertEqual(end_data["reasoning_tokens"], 100)

    def test_oversized_tool_result_truncated_with_notice(self):
        """A tool result above MAX_TOOL_RESULT_CHARS is truncated with a notice."""
        from llm.pipelines.simple_chat import MAX_TOOL_RESULT_CHARS

        class _HugeTool(ContextAwareTool):
            name: str = "document_search"
            description: str = "Returns a huge result"
            args_schema: type[BaseModel] = _MockInput
            def _run(self, a: float, b: float) -> str:
                return "x" * (MAX_TOOL_RESULT_CHARS + 50_000)

        tc = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        results = SimpleChatPipeline._execute_tool_calls(
            [tc], {"document_search": _HugeTool()}
        )
        _, result_str = results[0]
        self.assertIn("[TOOL RESULT TRUNCATED", result_str)
        self.assertIn(f"{MAX_TOOL_RESULT_CHARS + 50_000:,} chars", result_str)
        self.assertIn("50,000", result_str)
        # Capped content + a short notice, nothing more
        self.assertLess(len(result_str), MAX_TOOL_RESULT_CHARS + 500)

    def test_normal_tool_result_not_truncated(self):
        """Results under the cap pass through untouched."""
        tc = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        results = SimpleChatPipeline._execute_tool_calls(
            [tc], {"document_search": self._make_mock_tool("document_search")}
        )
        _, result_str = results[0]
        self.assertEqual(result_str, '{"result": 5}')
        self.assertNotIn("TRUNCATED", result_str)

    def test_echoed_omitted_marker_refused_before_run(self):
        """A model copying its own trimmed history back as content (2026-10-15
        prod: canvas_write with the marker wiped a search table) gets an error
        and the tool never runs — for a top-level string or one nested in a list."""
        from llm.tools.interfaces import omitted_note

        marker = omitted_note("the 26,695-char document this call sent (content)", "Call canvas_read.")
        for args in (
            {"title": "T", "content": marker},
            {"edits": [{"old_text": "a", "new_text": "rows…\n" + marker}]},
        ):
            with self.subTest(args=args):
                tool = MagicMock()
                tc = ToolCall(id="c1", name="canvas_write", arguments=args)
                (_, result_str), = SimpleChatPipeline._execute_tool_calls([tc], {"canvas_write": tool})
                tool.invoke.assert_not_called()
                result = json.loads(result_str)
                self.assertEqual(result["status"], "error")
                self.assertIn("Not run", result["message"])

    def test_marker_in_old_text_is_allowed(self):
        """old_text names text to FIND, so a canvas already holding a marker can be
        repaired with a targeted edit."""
        from llm.tools.interfaces import find_echoed_marker, omitted_note

        marker = omitted_note("the note this call sent (note)", "It is in your scratchpad.")
        self.assertIsNone(find_echoed_marker({"edits": [{"old_text": marker, "new_text": "real"}]}))
        self.assertEqual(find_echoed_marker({"note": marker}), "note")
        self.assertEqual(find_echoed_marker({"edits": [{"new_text": marker}]}), "edits[0].new_text")

    def test_deadline_seconds_no_longer_bounds_the_loop(self):
        """Sub-agents are bounded by their round budget, not a wall clock: an
        already-expired deadline_seconds on the context does not cut the loop."""
        mock_tool = self._make_mock_tool("document_search")
        ctx = RunContext.create(deadline_seconds=60)
        ctx.started_at = datetime.now(timezone.utc) - timedelta(seconds=120)

        request = ChatRequest(
            messages=[Message(role="user", content="Loop")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=ctx,
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        tool_response = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        final_response = ChatResponse(
            message=Message(role="assistant", content="Done."),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [tool_response, final_response]

        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             self._patch_tool_registry(mock_tool):
            mock_create.return_value = fake_model
            response = SimpleChatPipeline(max_tool_iterations=50).run(request)

        self.assertEqual(fake_model.generate.call_count, 2)
        self.assertEqual(response.message.content, "Done.")
        self.assertEqual(ctx.observability["rounds"], 2)
        self.assertEqual(ctx.observability["loop_stop"], "answered")


class RunsFirstOrderingTests(SimpleTestCase):
    """ContextAwareTool.runs_first: such calls finish, one at a time and in the
    order sent, before the rest of the batch starts (2026-11-11 prod: a
    slides_set_theme racing the slides_create_deck it targeted saw no deck)."""

    def _tools(self, first_names=(), sleep=0.0):
        import threading
        import time as _time

        log: list[str] = []
        lock = threading.Lock()

        def make(name):
            tool = MagicMock()
            tool.timeout_seconds = None
            tool.runs_first.side_effect = lambda args, n=name: n in first_names

            def invoke(args, n=name):
                with lock:
                    log.append(f"start:{n}:{args.get('k')}")
                _time.sleep(sleep)
                with lock:
                    log.append(f"end:{n}:{args.get('k')}")
                return json.dumps({"tool": n, "k": args.get("k")})

            tool.invoke.side_effect = invoke
            return tool

        names = ("create", "delete", "edit", "theme")
        return {n: make(n) for n in names}, log

    @staticmethod
    def _calls(*specs):
        return [ToolCall(id=f"c{i}", name=n, arguments={"k": i}) for i, n in enumerate(specs)]

    def test_first_call_finishes_before_others_start(self):
        tools, log = self._tools(first_names=("create",), sleep=0.05)
        calls = self._calls("theme", "create", "edit")
        SimpleChatPipeline._execute_tool_calls(calls, tools)
        self.assertEqual(log[:2], ["start:create:1", "end:create:1"])
        self.assertEqual(len(log), 6)

    def test_first_calls_keep_sent_order_and_run_serially(self):
        tools, log = self._tools(first_names=("create", "delete"), sleep=0.02)
        calls = self._calls("edit", "delete", "theme", "create")
        SimpleChatPipeline._execute_tool_calls(calls, tools)
        self.assertEqual(log[:4], ["start:delete:1", "end:delete:1", "start:create:3", "end:create:3"])

    def test_results_come_back_in_original_order(self):
        tools, _log = self._tools(first_names=("create",))
        calls = self._calls("theme", "create", "edit")
        results = SimpleChatPipeline._execute_tool_calls(calls, tools)
        self.assertEqual([tc.id for tc, _ in results], ["c0", "c1", "c2"])
        self.assertEqual([json.loads(r)["tool"] for _, r in results], ["theme", "create", "edit"])

    def test_no_first_calls_runs_everything_as_before(self):
        tools, log = self._tools(sleep=0.05)
        calls = self._calls("theme", "edit")
        results = SimpleChatPipeline._execute_tool_calls(calls, tools)
        self.assertEqual(len(results), 2)
        # Parallel: both start before either ends.
        self.assertTrue(log[0].startswith("start") and log[1].startswith("start"))

    def test_raising_hook_counts_as_false(self):
        tools, _log = self._tools()
        tools["create"].runs_first.side_effect = RuntimeError("boom")
        results = SimpleChatPipeline._execute_tool_calls(self._calls("create", "edit"), tools)
        self.assertEqual(len(results), 2)

    def test_subagent_round_runs_first_calls_first(self):
        tools, log = self._tools(first_names=("create",), sleep=0.05)
        ctx = RunContext.create()
        ctx.agent_kind = "subagent"
        results = SimpleChatPipeline._execute_tool_calls(self._calls("edit", "create"), tools, ctx)
        self.assertEqual(log[:2], ["start:create:1", "end:create:1"])
        self.assertEqual([tc.id for tc, _ in results], ["c0", "c1"])


class SerialGroupTests(SimpleTestCase):
    """ContextAwareTool.serial_group: calls naming the same group run one after
    another in the order sent, in place; the rest of the batch stays parallel
    (three slides appended in one round landed in thread-scheduling order)."""

    def _tools(self, groups, sleep=0.03):
        import threading
        import time as _time

        log: list[str] = []
        lock = threading.Lock()

        def make(name):
            tool = MagicMock()
            tool.timeout_seconds = None
            tool.runs_first.side_effect = lambda args: False
            tool.serial_group.side_effect = lambda args, n=name: groups.get(n)

            def invoke(args, n=name):
                with lock:
                    log.append(f"start:{n}:{args.get('k')}")
                _time.sleep(sleep)
                with lock:
                    log.append(f"end:{n}:{args.get('k')}")
                return json.dumps({"tool": n, "k": args.get("k")})

            tool.invoke.side_effect = invoke
            return tool

        return {n: make(n) for n in ("write", "edit", "search")}, log

    @staticmethod
    def _calls(*specs):
        return [ToolCall(id=f"c{i}", name=n, arguments={"k": i}) for i, n in enumerate(specs)]

    def test_grouped_calls_run_serially_in_sent_order(self):
        tools, log = self._tools({"write": "deck", "edit": "deck"})
        results = SimpleChatPipeline._execute_tool_calls(self._calls("write", "edit", "write", "write"), tools)
        self.assertEqual(log, [
            "start:write:0", "end:write:0", "start:edit:1", "end:edit:1",
            "start:write:2", "end:write:2", "start:write:3", "end:write:3",
        ])
        self.assertEqual([tc.id for tc, _ in results], ["c0", "c1", "c2", "c3"])

    def test_ungrouped_call_overlaps_the_chain_and_results_keep_their_place(self):
        tools, log = self._tools({"write": "deck"})
        results = SimpleChatPipeline._execute_tool_calls(self._calls("write", "search", "write"), tools)
        deck = [entry for entry in log if ":write:" in entry]
        self.assertEqual(deck, ["start:write:0", "end:write:0", "start:write:2", "end:write:2"])
        # The search started while the first write was still running.
        self.assertLess(log.index("start:search:1"), log.index("end:write:0"))
        self.assertEqual([json.loads(r)["k"] for _, r in results], [0, 1, 2])

    def test_raising_hook_is_ungrouped(self):
        tools, _log = self._tools({"write": "deck"})
        tools["write"].serial_group.side_effect = RuntimeError("boom")
        results = SimpleChatPipeline._execute_tool_calls(self._calls("write", "write"), tools)
        self.assertEqual(len(results), 2)


class IterationNoticeTests(TestCase):
    """_iteration_notice: sub-agents get a round-budget countdown with a pacing
    stage every round; main chat keeps the warn-only-near-the-end behavior."""

    def _notice(self, i, max_iter, agent_kind):
        from llm.pipelines.simple_chat import _iteration_notice

        return _iteration_notice(i, max_iter, agent_kind)

    def _stage(self, rounds_left, budget):
        from llm.pipelines.simple_chat import _round_stage_line

        line = _round_stage_line(rounds_left, budget)
        if line.startswith("You still have room to explore"):
            return "explore"
        if line.startswith("It may be time to converge"):
            return "converge"
        if line.startswith("Your rounds are almost up"):
            return "wrap"
        self.assertIn("This is your final round", line)
        return "final"

    def test_main_no_notice_far_from_limit(self):
        self.assertIsNone(self._notice(0, 10, "main"))

    def test_main_warning_text_at_two_remaining(self):
        notice = self._notice(7, 10, "main")  # finished 8 of 10 -> 2 remaining
        self.assertEqual(
            notice.content,
            "IMPORTANT: You have 2 tool iterations remaining. Wrap up your work "
            "and prepare to deliver your final response.",
        )

    def test_main_warning_text_unchanged_at_last_iteration(self):
        notice = self._notice(8, 10, "main")  # finished 9 of 10 -> 1 remaining
        self.assertIn("This is your last tool iteration.", notice.content)

    def test_subagent_countdown_text(self):
        notice = self._notice(5, 15, "subagent")  # round 6 of 15 done -> 9 left
        self.assertEqual(notice.role, "user")
        self.assertTrue(notice.content.startswith(
            "[Round budget: 9 rounds left (round 6/15 done). Complete your task and "
            "report your findings within round 15/15.] "
        ))

    def test_subagent_final_round_notice(self):
        notice = self._notice(13, 15, "subagent")  # round 14 done -> 1 left
        self.assertIn("1 round left (round 14/15 done)", notice.content)
        self.assertIn("This is your final round: finish your canvas", notice.content)
        self.assertIn("Do not repeat what is in the canvas", notice.content)

    def test_subagent_no_notice_after_the_last_round(self):
        """After the last budgeted round the only message is _final_request's
        "budget used up, tools are off" — a countdown promising a final round
        with tools would contradict it."""
        self.assertIsNone(self._notice(14, 15, "subagent"))  # round 15 done -> 0 left
        self.assertIsNone(self._notice(15, 15, "subagent"))

    def _stages_after_each_round(self, budget):
        """Stage shown after rounds 1..budget-1 (no notice is needed after the last)."""
        return [self._stage(budget - n, budget) for n in range(1, budget)]

    # Budgets as in chat.subagent_service.ROUND_BUDGETS (quick / standard / deep).
    def test_quick_budget_stages(self):
        self.assertEqual(
            self._stages_after_each_round(10),
            ["explore"] * 4 + ["converge"] * 3 + ["wrap"] + ["final"],
        )

    def test_standard_budget_stages(self):
        stages = self._stages_after_each_round(20)
        self.assertEqual(stages[:9], ["explore"] * 9)       # after rounds 1-9
        self.assertEqual(stages[9:15], ["converge"] * 6)    # after rounds 10-15
        self.assertEqual(stages[15:18], ["wrap"] * 3)       # after rounds 16-18
        self.assertEqual(stages[18], "final")               # after round 19

    def test_deep_budget_stages(self):
        stages = self._stages_after_each_round(40)
        # Notices after rounds 1-19 explore (rounds 1-20 explore), 20-31 converge,
        # 32-38 wrap up, 39 announces the final round 40.
        self.assertEqual(stages.count("explore"), 19)
        self.assertEqual(stages.count("converge"), 12)
        self.assertEqual(stages.count("wrap"), 7)
        self.assertEqual(stages[-1], "final")

    def test_budgets_match_round_budgets(self):
        from chat.subagent_service import ROUND_BUDGETS, SUBAGENT_MAX_ROUNDS

        self.assertEqual(ROUND_BUDGETS, {"quick": 10, "standard": 20, "deep": 40})
        self.assertLessEqual(max(ROUND_BUDGETS.values()), SUBAGENT_MAX_ROUNDS)

    def test_run_loop_injects_countdown_for_subagent_context(self):
        """Integration: a 2-tool-round sub-agent run sees a countdown message
        after each round in the history the next generate receives."""
        tool = _MockToolImpl(name="document_search")
        ctx = RunContext.create()
        ctx.agent_kind = "subagent"
        request = ChatRequest(
            messages=[Message(role="user", content="Go")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=ctx,
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        tool_response = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        final_response = ChatResponse(
            message=Message(role="assistant", content="Done."),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [tool_response, tool_response, final_response]

        mock_registry = MagicMock()
        mock_registry.return_value.get_tool.side_effect = (
            lambda n: tool if n == "document_search" else None
        )
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             patch("llm.pipelines.simple_chat.get_tool_registry", mock_registry):
            mock_create.return_value = fake_model
            response = SimpleChatPipeline(max_tool_iterations=5).run(request)

        self.assertEqual(response.message.content, "Done.")
        final_messages = fake_model.generate.call_args_list[2][0][0].messages
        countdown = [
            m.content.split("]")[0] + "]" for m in final_messages
            if m.role == "user" and isinstance(m.content, str)
            and m.content.startswith("[Round budget:")
        ]
        self.assertEqual(len(countdown), 2)
        self.assertIn("4 rounds left (round 1/5 done)", countdown[0])
        self.assertIn("3 rounds left (round 2/5 done)", countdown[1])
        self.assertEqual(ctx.observability["rounds"], 3)
        self.assertEqual(ctx.observability["loop_stop"], "answered")

    def test_budget_exhaustion_forces_subagent_final_reply(self):
        """Round budget used up: one more call with tools switched off and the
        sub-agent's "budget used up" text; the loop records stop=budget."""
        tool = _MockToolImpl(name="document_search")
        ctx = RunContext.create()
        ctx.agent_kind = "subagent"
        request = ChatRequest(
            messages=[Message(role="user", content="Go")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=ctx,
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        tool_response = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        final_response = ChatResponse(
            message=Message(role="assistant", content="Summary. Not covered: X."),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [tool_response, tool_response, final_response]

        mock_registry = MagicMock()
        mock_registry.return_value.get_tool.side_effect = (
            lambda n: tool if n == "document_search" else None
        )
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             patch("llm.pipelines.simple_chat.get_tool_registry", mock_registry):
            mock_create.return_value = fake_model
            SimpleChatPipeline(max_tool_iterations=2).run(request)

        final_req = fake_model.generate.call_args_list[2][0][0]
        self.assertEqual(final_req.params.get("_tool_choice"), "none")
        last = final_req.messages[-1]
        self.assertEqual(last.role, "user")
        self.assertTrue(last.content.startswith(
            "[Round 3/2: your round budget is used up. Tools are off.]"
        ))
        self.assertIn('"Not covered" list', last.content)
        self.assertEqual(ctx.observability["rounds"], 3)
        self.assertEqual(ctx.observability["loop_stop"], "budget")

    def test_run_loop_no_counter_for_main_context(self):
        tool = _MockToolImpl(name="document_search")
        request = ChatRequest(
            messages=[Message(role="user", content="Go")],
            stream=False,
            model="gpt-4o-mini",
            tools=["document_search"],
            context=RunContext.create(),  # agent_kind defaults to "main"
        )
        tool_call = ToolCall(id="c1", name="document_search", arguments={"a": 1, "b": 2})
        tool_response = ChatResponse(
            message=Message(role="assistant", content="", tool_calls=[tool_call]),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        final_response = ChatResponse(
            message=Message(role="assistant", content="Done."),
            model="gpt-4o-mini", usage=None, metadata={},
        )
        fake_model = MagicMock()
        fake_model.generate.side_effect = [tool_response, final_response]

        mock_registry = MagicMock()
        mock_registry.return_value.get_tool.side_effect = (
            lambda n: tool if n == "document_search" else None
        )
        with patch("llm.pipelines.simple_chat.create_chat_model") as mock_create, \
             patch("llm.pipelines.simple_chat.get_tool_registry", mock_registry):
            mock_create.return_value = fake_model
            SimpleChatPipeline(max_tool_iterations=10).run(request)

        final_messages = fake_model.generate.call_args_list[1][0][0].messages
        progress = [
            m for m in final_messages
            if m.role == "user" and isinstance(m.content, str)
            and ("[Round budget:" in m.content or "IMPORTANT:" in m.content)
        ]
        self.assertEqual(progress, [])


class MidturnPruningTests(TestCase):
    """Phase 6: the pipeline stubs old tool results mid-loop when the next
    request would exceed the model's input ceiling."""

    def _asst(self, cid, name, args):
        return Message(
            role="assistant", content="",
            tool_calls=[ToolCall(id=cid, name=name, arguments=args)],
        )

    def _tool(self, cid, body):
        return Message(role="tool", content=body, tool_call_id=cid)

    def _req(self, messages, *, max_context_tokens=50_000, effort="low"):
        return ChatRequest(
            messages=messages, model="gpt-5.4", stream=True,
            context=RunContext.create(),
            params={"max_context_tokens": max_context_tokens, "thinking_level": effort},
        )

    # -- _pipeline_call_meta / _prune_tool_messages_midturn --

    def test_call_meta_maps_ids(self):
        from llm.pipelines.simple_chat import _pipeline_call_meta

        msgs = [self._asst("c1", "web_search", {"query": "x"}), self._tool("c1", "r")]
        meta = _pipeline_call_meta(msgs)
        self.assertEqual(meta["c1"], ("web_search", {"query": "x"}))

    def test_prune_protects_recent_and_current(self):
        from llm.pipelines.simple_chat import _prune_tool_messages_midturn

        msgs = [
            Message(role="user", content="q"),
            self._asst("c1", "document_view_native", {"doc_indices": [1]}),
            self._tool("c1", "OLD_ONE"),
            self._asst("c2", "web_search", {"query": "y"}),
            self._tool("c2", "OLD_TWO"),
            self._asst("c3", "web_search", {"query": "z"}),
            self._tool("c3", "CURRENT"),
        ]
        out, n = _prune_tool_messages_midturn(
            msgs, keep_recent=1, protect_call_ids={"c3"},
        )
        self.assertEqual(n, 2)
        bodies = {m.tool_call_id: m.content for m in out if m.role == "tool"}
        self.assertTrue(bodies["c1"].startswith("[Earlier result of"))
        self.assertIn("document_view_native", bodies["c1"])
        self.assertTrue(bodies["c2"].startswith("[Earlier result of"))
        self.assertEqual(bodies["c3"], "CURRENT")  # protected

    def test_prune_preserves_tool_call_ids(self):
        from llm.pipelines.simple_chat import _prune_tool_messages_midturn

        msgs = [
            self._asst("c1", "web_search", {"query": "x"}),
            self._tool("c1", "OLD"),
            self._asst("c2", "web_search", {"query": "y"}),
            self._tool("c2", "NEW"),
        ]
        out, n = _prune_tool_messages_midturn(msgs, keep_recent=1, protect_call_ids=set())
        self.assertEqual(n, 1)
        self.assertEqual(out[1].tool_call_id, "c1")  # id kept for pairing

    def test_prune_skips_already_stubbed(self):
        from llm.pipelines.simple_chat import _prune_tool_messages_midturn

        msgs = [
            self._asst("c1", "web_search", {"query": "x"}),
            self._tool("c1", "[Earlier result of web_search(query=x) was cleared to save context.]"),
            self._asst("c2", "web_search", {"query": "y"}),
            self._tool("c2", "REAL"),
        ]
        _, n = _prune_tool_messages_midturn(msgs, keep_recent=0, protect_call_ids={"c2"})
        self.assertEqual(n, 0)  # c1 already a stub, c2 protected

    # -- _midturn_ceiling --

    def test_midturn_ceiling_uses_params(self):
        # min(window, 50000) - output_reservation(low=16384, capped at 25% of the
        # 50k aim = 12500) - margin(8000).
        req = self._req([Message(role="user", content="q")])
        ceiling = SimpleChatPipeline()._midturn_ceiling(req)
        self.assertEqual(ceiling, 50_000 - 12_500 - 8_000)

    # -- pruning at edit points (llm/pipelines/edit_points.py) --

    def _finish(self, new_messages, req, *, real_input_tokens, protect):
        from llm.pipelines.edit_points import EditPointManager

        mgr = EditPointManager(SimpleChatPipeline(), req, {})
        out, _ = mgr.finish_round(
            new_messages, req, [], prior_len=len(req.messages),
            real_input_tokens=real_input_tokens, round_call_ids=protect, notice=None,
        )
        return out

    def test_growing_loop_prunes_when_over_ceiling(self):
        base = [
            Message(role="user", content="q"),
            self._asst("c1", "web_search", {"query": "x"}),
            self._tool("c1", "OLD_ONE"),
            self._asst("c2", "web_search", {"query": "y"}),
            self._tool("c2", "OLD_TWO"),
        ]
        req = self._req(base)
        new_messages = base + [self._asst("c3", "web_search", {"query": "z"}), self._tool("c3", "CURRENT")]
        with self.settings(CONTEXT_MIDTURN_KEEP_TOOL_RESULTS=1):
            out = self._finish(new_messages, req, real_input_tokens=30_000, protect={"c3"})
        bodies = {m.tool_call_id: m.content for m in out if m.role == "tool"}
        self.assertTrue(bodies["c1"].startswith("[Earlier result of"))
        self.assertEqual(bodies["c3"], "CURRENT")
        self.assertEqual(req.context.observability.get("prunes"), 1)

    def test_growing_loop_noop_when_under_ceiling(self):
        base = [
            Message(role="user", content="q"),
            self._asst("c1", "web_search", {"query": "x"}),
            self._tool("c1", "OLD_ONE"),
        ]
        req = self._req(base)
        new_messages = base + [self._asst("c2", "web_search", {"query": "z"}), self._tool("c2", "CURRENT")]
        with self.settings(CONTEXT_MIDTURN_KEEP_TOOL_RESULTS=1):
            out = self._finish(new_messages, req, real_input_tokens=100, protect={"c2"})
        self.assertEqual(out[2].content, "OLD_ONE")  # untouched

    def test_final_prune_backstops_over_ceiling(self):
        from llm.pipelines.edit_points import EditPointManager

        big = "word " * 40_000  # a large tool body pushing the estimate over the ceiling
        msgs = [
            Message(role="user", content="q"),
            self._asst("c1", "web_search", {"query": "x"}),
            self._tool("c1", big),
            self._asst("c2", "web_search", {"query": "y"}),
            self._tool("c2", "small recent"),
            Message(role="user", content="final answer please"),
        ]
        req = self._req(msgs, max_context_tokens=50_000)
        with self.settings(CONTEXT_MIDTURN_KEEP_TOOL_RESULTS=1):
            out = EditPointManager(SimpleChatPipeline(), req, {}).finish_final(list(msgs), req)
        bodies = {m.tool_call_id: m.content for m in out if m.role == "tool"}
        self.assertTrue(bodies["c1"].startswith("[Earlier result of"))
        self.assertEqual(req.context.observability["edit_point:prune"], 1)

    # -- observability counters --

    def test_record_tool_round_stats_counts_calls_and_tokens(self):
        ctx = RunContext.create()
        results = [
            (ToolCall(id="c1", name="web_search", arguments={}), "hello world foo"),
            (ToolCall(id="c2", name="web_fetch", arguments={}), "a b c d e"),
        ]
        SimpleChatPipeline._record_tool_round_stats(ctx, results)
        SimpleChatPipeline._record_tool_round_stats(ctx, results)  # a second round
        self.assertEqual(ctx.observability["tool_calls"], 4)
        self.assertGreater(ctx.observability["tool_result_tokens"], 0)

    def test_record_tool_round_stats_no_context_is_safe(self):
        # Must not raise when there's no context.
        SimpleChatPipeline._record_tool_round_stats(None, [])

    def test_record_outbound_estimate_accumulates(self):
        ctx = RunContext.create()
        req = self._req([
            Message(role="user", content="word " * 200),
            self._asst("c1", "web_search", {"query": "x"}),
            self._tool("c1", "word " * 200),
        ])
        SimpleChatPipeline._record_outbound_estimate(ctx, req)
        first = ctx.observability["estimated_input_tokens"]
        self.assertGreater(first, 0)
        SimpleChatPipeline._record_outbound_estimate(ctx, req)  # second round sums
        self.assertEqual(ctx.observability["estimated_input_tokens"], first * 2)

    def test_record_outbound_estimate_no_context_is_safe(self):
        req = self._req([Message(role="user", content="hi")])
        SimpleChatPipeline._record_outbound_estimate(None, req)


class FinalReplyReplayBlocksTests(TestCase):
    """The final message_end hands signed text blocks to the caller as
    replay_blocks and never leaks the raw content_blocks."""

    def test_signed_blocks_become_replay_blocks(self):
        from llm.pipelines.simple_chat import _keep_replay_blocks

        blocks = [
            {"type": "thinking", "thinking": "plan"},
            {"type": "text", "text": "Answer"},
            {"type": "text", "text": "", "extras": {"signature": "c2ln"}},
        ]
        end_data = {"content_blocks": blocks}
        _keep_replay_blocks(end_data)
        self.assertEqual(end_data, {"replay_blocks": blocks[1:]})

    def test_unsigned_blocks_are_dropped(self):
        from llm.pipelines.simple_chat import _keep_replay_blocks

        end_data = {"content_blocks": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "y"}]}
        _keep_replay_blocks(end_data)
        self.assertEqual(end_data, {})

    @patch("llm.pipelines.simple_chat.create_chat_model")
    def test_tool_less_stream_also_hands_over_replay_blocks(self, create_model):
        blocks = [{"type": "text", "text": "Hi", "extras": {"signature": "c2ln"}}]
        create_model.return_value.stream.return_value = iter([
            StreamEvent(event_type="token", data={"text": "Hi"}, sequence=0, run_id="r"),
            StreamEvent(
                event_type="message_end",
                data={"content": "Hi", "content_blocks": blocks},
                sequence=1, run_id="r",
            ),
        ])
        req = ChatRequest(messages=[Message(role="user", content="hi")], model="gemini/gemini-4-hydrogen")
        end = list(SimpleChatPipeline().stream(req))[-1]
        self.assertEqual(end.data["replay_blocks"], blocks)
        self.assertNotIn("content_blocks", end.data)
        self.assertEqual(end.data["content"], "Hi")
