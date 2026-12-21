"""Tests for llm.tools.display — the completion label shared by the live
``tool_end`` event and the reloaded chat history."""

import json
from types import SimpleNamespace

from django.test import SimpleTestCase

from llm.tools.display import (
    MAX_RESULT_IMAGES,
    parse_tool_result,
    tool_end_display,
    tool_result_image_ids,
)


class _Tool(SimpleNamespace):
    def end_label_for_result(self, result):
        return self.dynamic(result) if self.dynamic else None


def _tool(end_label="Did it", dynamic=None):
    return _Tool(end_label=end_label, dynamic=dynamic)


class ToolEndDisplayTests(SimpleTestCase):
    def test_static_end_label(self):
        self.assertEqual(tool_end_display(_tool(), '{"ok": 1}'), ("Did it", False))

    def test_dynamic_label_wins(self):
        tool = _tool(dynamic=lambda r: f"Found {len(r['results'])}")
        self.assertEqual(tool_end_display(tool, '{"results": [1, 2]}'), ("Found 2", False))

    def test_dynamic_none_falls_back_to_end_label(self):
        tool = _tool(dynamic=lambda r: None)
        self.assertEqual(tool_end_display(tool, '{"a": 1}')[0], "Did it")

    def test_non_json_result_uses_end_label_without_calling_dynamic(self):
        def boom(_):
            raise AssertionError("must not be called for non-JSON results")
        self.assertEqual(tool_end_display(_tool(dynamic=boom), "markdown text"), ("Did it", False))

    def test_unknown_tool_is_done(self):
        self.assertEqual(tool_end_display(None, '{"a": 1}'), ("Done", False))

    def test_error_status_flags_failure(self):
        self.assertEqual(
            tool_end_display(_tool(), '{"status": "error", "message": "x"}'),
            ("Did it", True),
        )
        self.assertTrue(tool_end_display(None, '{"status": "error"}')[1])

    def test_missing_result(self):
        self.assertEqual(tool_end_display(_tool(), ""), ("Did it", False))
        self.assertEqual(tool_end_display(_tool(), None), ("Did it", False))

    def test_parse_tool_result(self):
        self.assertEqual(parse_tool_result('{"a": 1}'), {"a": 1})
        self.assertIsNone(parse_tool_result("[1]"))
        self.assertIsNone(parse_tool_result(None))


_ID1 = "0f8fad5b-d9cb-469f-a165-70867728950e"
_ID2 = "7c9e6679-7425-40de-944b-e07fc1f90ae7"


class _ImageTool(SimpleNamespace):
    name = "image_tool"

    def result_image_ids(self, result):
        return self.images(result)


class ToolResultImageIdsTests(SimpleTestCase):
    """Thumbnails on an image tool's timeline row (live tool_end + reload)."""

    def test_ids_from_the_hook(self):
        tool = _ImageTool(images=lambda r: [r["id"]])
        self.assertEqual(tool_result_image_ids(tool, json.dumps({"id": _ID1})), [_ID1])

    def test_default_hook_is_empty(self):
        from llm.tools.interfaces import ContextAwareTool

        self.assertEqual(ContextAwareTool.result_image_ids(None, {"token": _ID1}), [])

    def test_unknown_tool_non_json_and_non_dict_give_nothing(self):
        tool = _ImageTool(images=lambda r: [_ID1])
        self.assertEqual(tool_result_image_ids(None, json.dumps({"a": 1})), [])
        self.assertEqual(tool_result_image_ids(tool, "markdown"), [])
        self.assertEqual(tool_result_image_ids(tool, "[1]"), [])
        self.assertEqual(tool_result_image_ids(tool, None), [])

    def test_malformed_ids_dropped_and_case_normalized(self):
        tool = _ImageTool(images=lambda r: ["not-a-uuid", "../etc", _ID1.upper(), None])
        self.assertEqual(tool_result_image_ids(tool, "{}"), [_ID1])

    def test_dedupe_and_cap(self):
        many = [_ID1, _ID1, _ID2] + [
            f"00000000-0000-4000-8000-00000000000{i}" for i in range(6)
        ]
        tool = _ImageTool(images=lambda r: many)
        ids = tool_result_image_ids(tool, "{}")
        self.assertEqual(len(ids), MAX_RESULT_IMAGES)
        self.assertEqual(ids[:2], [_ID1, _ID2])

    def test_hook_exception_is_swallowed(self):
        def boom(_):
            raise RuntimeError("bad result")
        with self.assertLogs("llm.tools.display", level="ERROR"):
            self.assertEqual(tool_result_image_ids(_ImageTool(images=boom), "{}"), [])
