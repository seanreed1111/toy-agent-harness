import copy
import importlib
import json
import subprocess
import sys

import pytest

pytest.importorskip("openai")

from intermediate_agentic_harness.models import (
    AssistantMessage,
    AssistantToolCallMessage,
    SystemMessage,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)
from intermediate_agentic_harness.openai_model import (
    OpenAIResponsesConfig,
    build_request,
    is_strict_compatible,
)
from intermediate_agentic_harness.tools import create_demo_tools

CONFIG = OpenAIResponsesConfig()
SEARCH = create_demo_tools()["search_notes"].spec
CALL = ToolCall("call_1", "search_notes", {"query": "version 2.4"})


def _spec(schema):
    return ToolSpec("t", "d", schema)


def test_system_message_becomes_developer_item_in_place():
    request = build_request([UserMessage("a"), SystemMessage("s")], [], CONFIG)
    assert request["input"] == [
        {"role": "user", "content": "a"},
        {"role": "developer", "content": "s"},
    ]


def test_user_and_assistant_text_items():
    request = build_request([UserMessage("u"), AssistantMessage("a")], [], CONFIG)
    assert request["input"] == [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]


def test_tool_call_message_one_item_per_call_without_id():
    second = ToolCall("call_2", "search_notes", {"query": "x"})
    request = build_request([AssistantToolCallMessage((CALL, second))], [], CONFIG)
    assert request["input"] == [
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "search_notes",
            "arguments": json.dumps({"query": "version 2.4"}),
        },
        {
            "type": "function_call",
            "call_id": "call_2",
            "name": "search_notes",
            "arguments": json.dumps({"query": "x"}),
        },
    ]
    assert all("id" not in item for item in request["input"])  # type: ignore[union-attr]


def test_tool_result_item():
    request = build_request(
        [ToolResultMessage("call_1", "search_notes", "out")], [], CONFIG
    )
    assert request["input"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "out"}
    ]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_tools_and_tool_choice_present_only_with_tools(count):
    specs = [SEARCH, _spec({"type": "object"})][:count]
    request = build_request([UserMessage("u")], specs, CONFIG)
    if count == 0:
        assert "tools" not in request
        assert "tool_choice" not in request
    else:
        assert len(request["tools"]) == count  # type: ignore[arg-type]
        assert request["tool_choice"] == "auto"


def test_tool_item_shape_and_strict_flag():
    request = build_request([UserMessage("u")], [SEARCH], CONFIG)
    assert request["tools"] == [
        {
            "type": "function",
            "name": "search_notes",
            "description": SEARCH.description,
            "parameters": SEARCH.input_schema,
            "strict": True,
        }
    ]


def test_top_level_fields_and_omitted_options():
    request = build_request([UserMessage("u")], [], CONFIG)
    assert request == {
        "model": "gpt-6-luna",
        "input": [{"role": "user", "content": "u"}],
        "store": False,
        "max_output_tokens": 16384,
    }


def test_optional_fields_sent_only_when_set():
    config = OpenAIResponsesConfig(reasoning_effort="low", parallel_tool_calls=False)
    request = build_request([UserMessage("u")], [], config)
    assert request["reasoning"] == {"effort": "low"}
    assert request["parallel_tool_calls"] is False


def test_store_follows_config():
    request = build_request([], [], OpenAIResponsesConfig(store=True))
    assert request["store"] is True


FORBIDDEN = {"temperature", "top_p", "previous_response_id", "instructions", "include"}


def test_sampling_and_state_parameters_never_sent():
    config = OpenAIResponsesConfig(reasoning_effort="high", parallel_tool_calls=True)
    request = build_request([SystemMessage("s"), UserMessage("u")], [SEARCH], config)
    assert FORBIDDEN.isdisjoint(request)


def test_full_two_turn_history_payload():
    messages = [
        SystemMessage("be brief"),
        UserMessage("when is 2.4?"),
        AssistantToolCallMessage((CALL,)),
        ToolResultMessage("call_1", "search_notes", "2026-09-10"),
    ]
    assert build_request(messages, [SEARCH], CONFIG) == {
        "model": "gpt-6-luna",
        "input": [
            {"role": "developer", "content": "be brief"},
            {"role": "user", "content": "when is 2.4?"},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "search_notes",
                "arguments": '{"query": "version 2.4"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "2026-09-10",
            },
        ],
        "tools": [
            {
                "type": "function",
                "name": "search_notes",
                "description": SEARCH.description,
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
                "strict": True,
            }
        ],
        "tool_choice": "auto",
        "store": False,
        "max_output_tokens": 16384,
    }


def test_inputs_are_not_mutated():
    messages = [UserMessage("u"), AssistantToolCallMessage((CALL,))]
    tools = [SEARCH]
    schema_before = copy.deepcopy(SEARCH.input_schema)
    request = build_request(messages, tools, CONFIG)
    request["tools"][0]["parameters"]["properties"]["query"]["type"] = "x"  # type: ignore[index]
    assert SEARCH.input_schema == schema_before
    assert messages == [UserMessage("u"), AssistantToolCallMessage((CALL,))]


QUALIFYING = {
    "type": "object",
    "properties": {
        "a": {"type": "string", "enum": ["x"]},
        "b": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"c": {"type": "integer"}},
                "required": ["c"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["a", "b"],
    "additionalProperties": False,
}


def _with(**changes):
    schema = copy.deepcopy(QUALIFYING)
    schema.update(changes)
    return schema


def _nested(mutate):
    schema = copy.deepcopy(QUALIFYING)
    mutate(schema["properties"]["b"]["items"])
    return schema


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (QUALIFYING, True),
        (
            {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            True,
        ),
        (_with(required=["a"]), False),
        (_with(additionalProperties=True), False),
        (_with(additionalProperties=None), False),
        (_nested(lambda n: n.pop("additionalProperties")), False),
        (_nested(lambda n: n.update(required=[])), False),
        (_nested(lambda n: n["properties"].update(d={"type": "string"})), False),
        (_with(properties={"b": {"type": "array"}}, required=["b"]), False),
        (_with(title="t"), False),
        ({"type": "object"}, False),
    ],
)
def test_is_strict_compatible_table(schema, expected):
    assert is_strict_compatible(schema) is expected


def test_demo_schema_qualifies():
    assert is_strict_compatible(SEARCH.input_schema) is True


def test_non_qualifying_tool_sends_strict_false():
    spec = _spec({"type": "object", "properties": {"q": {"type": "string"}}})
    request = build_request([], [spec], CONFIG)
    assert request["tools"][0]["strict"] is False  # type: ignore[index]
    assert spec.input_schema == {
        "type": "object",
        "properties": {"q": {"type": "string"}},
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_id": ""},
        {"model_id": "  "},
        {"model_id": 3},
        {"max_output_tokens": 0},
        {"max_output_tokens": True},
        {"max_output_tokens": 1.5},
        {"request_timeout_seconds": 0},
        {"request_timeout_seconds": -1},
        {"request_timeout_seconds": float("inf")},
        {"request_timeout_seconds": float("nan")},
        {"request_timeout_seconds": True},
        {"reasoning_effort": "extreme"},
        {"reasoning_effort": 3},
        {"parallel_tool_calls": "yes"},
        {"store": 1},
    ],
)
def test_config_validation_errors(kwargs):
    with pytest.raises(ValueError):
        OpenAIResponsesConfig(**kwargs)


def test_config_accepts_valid_values():
    config = OpenAIResponsesConfig(
        model_id="m",
        max_output_tokens=5,
        request_timeout_seconds=2,
        reasoning_effort="minimal",
        parallel_tool_calls=True,
        store=True,
    )
    assert config.model_id == "m"


def test_import_guard_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delitem(sys.modules, "intermediate_agentic_harness.openai_model")
    with pytest.raises(ImportError, match=r"toy-agentic-harness\[openai\]"):
        importlib.import_module("intermediate_agentic_harness.openai_model")
    monkeypatch.undo()
    importlib.import_module("intermediate_agentic_harness.openai_model")


def test_package_init_does_not_import_the_adapter():
    code = (
        "import sys, intermediate_agentic_harness;"
        "assert 'intermediate_agentic_harness.openai_model' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
