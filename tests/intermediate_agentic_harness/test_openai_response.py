import asyncio
from typing import cast

import httpx2
import openai
import pytest
from openai.types.responses import Response

from intermediate_agentic_harness.models import (
    ModelUsage,
    ToolCall,
    ToolSpec,
    UserMessage,
)
from intermediate_agentic_harness.openai_model import (
    OpenAIResponsesConfig,
    OpenAIResponsesModel,
    ProviderResponseError,
    map_error,
    parse_response,
)
from intermediate_agentic_harness.reliability import (
    OperationError,
    PermanentOperationError,
    TransientOperationError,
)
from intermediate_agentic_harness.tools import create_demo_tools

SEARCH = create_demo_tools()["search_notes"].spec


def make_response(
    output=(), *, status="completed", usage="default", error=None, request_id=None
):
    data = {
        "id": "resp_1",
        "created_at": 0,
        "model": "gpt-6-luna",
        "object": "response",
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "status": status,
        "error": error,
    }
    if usage == "default":
        usage = {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    if usage is not None:
        data["usage"] = usage
    response = Response.model_validate(data)
    if request_id is not None:
        response._request_id = request_id
    return response


def message(*parts):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": list(parts),
    }


def text(value):
    return {"type": "output_text", "text": value, "annotations": []}


def refusal(value):
    return {"type": "refusal", "refusal": value}


def call(
    call_id="call_1", name="search_notes", arguments='{"query": "x"}', item_id="fc_1"
):
    item = {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }
    if item_id:
        item["id"] = item_id
    return item


REASONING = {"id": "rs_1", "type": "reasoning", "summary": []}


def test_text_answer():
    result = parse_response(make_response([message(text("hi "), text("there"))]))
    assert result.content == "hi there"
    assert result.finish_reason == "stop"
    assert result.tool_calls == ()


def test_reasoning_items_are_ignored():
    result = parse_response(make_response([REASONING, message(text("ok"))]))
    assert result.content == "ok"


def test_tool_calls_in_order_with_call_id_not_item_id():
    result = parse_response(
        make_response(
            [
                REASONING,
                call("call_a", arguments='{"query": "a"}', item_id="fc_9"),
                call("call_b", arguments='{"query": "b"}'),
            ]
        )
    )
    assert result.finish_reason == "tool_calls"
    assert result.content is None
    assert result.tool_calls == (
        ToolCall("call_a", "search_notes", {"query": "a"}),
        ToolCall("call_b", "search_notes", {"query": "b"}),
    )


def test_tool_calls_win_over_text():
    result = parse_response(make_response([message(text("secret words")), call()]))
    assert result.content is None
    assert len(result.tool_calls) == 1


def test_unknown_tool_name_is_not_rejected_here():
    result = parse_response(make_response([call(name="nope")]))
    assert result.tool_calls[0].name == "nope"


def test_refusal_only():
    result = parse_response(make_response([message(refusal("no"))]))
    assert (result.content, result.finish_reason) == ("no", "other")


def test_text_beats_refusal_in_mixed_message():
    result = parse_response(make_response([message(refusal("no"), text("yes"))]))
    assert (result.content, result.finish_reason) == ("yes", "stop")


@pytest.mark.parametrize(
    "status", ["incomplete", "failed", "cancelled", "in_progress", "queued"]
)
def test_non_completed_status_raises(status):
    with pytest.raises(ProviderResponseError):
        parse_response(make_response([message(text("partial"))], status=status))


def test_response_error_field_raises():
    err = {"code": "server_error", "message": "boom"}
    with pytest.raises(ProviderResponseError):
        parse_response(make_response([message(text("x"))], error=err))


def test_unknown_item_type_raises():
    web = {
        "id": "fs_1",
        "type": "file_search_call",
        "queries": [],
        "status": "completed",
    }
    with pytest.raises(ProviderResponseError):
        parse_response(make_response([web, message(text("x"))]))


@pytest.mark.parametrize(
    "output",
    [[], [message()], [message(text(""))], [REASONING]],
)
def test_empty_output_raises(output):
    with pytest.raises(ProviderResponseError):
        parse_response(make_response(output))


@pytest.mark.parametrize(
    "arguments", ["not json", "null", "[1]", '"s"', "3", "", "NaN", '{"a": NaN}']
)
def test_bad_arguments_raise(arguments):
    with pytest.raises(ProviderResponseError):
        parse_response(make_response([call(arguments=arguments)]))


def test_duplicate_call_ids_raise():
    with pytest.raises(ProviderResponseError):
        parse_response(make_response([call("call_1"), call("call_1")]))


def test_empty_call_id_raises():
    with pytest.raises(ProviderResponseError):
        parse_response(make_response([call(call_id="")]))


def test_empty_name_raises():
    with pytest.raises(ProviderResponseError):
        parse_response(make_response([call(name="")]))


def test_error_messages_never_contain_model_text():
    with pytest.raises(ProviderResponseError) as info:
        parse_response(make_response([message(text("SECRET"))], status="incomplete"))
    assert "SECRET" not in str(info.value)


def test_usage_present():
    assert parse_response(make_response([message(text("a"))])).usage == ModelUsage(
        10, 5, 15
    )


def test_usage_absent():
    assert parse_response(make_response([message(text("a"))], usage=None)).usage is None


def test_usage_failing_invariant_is_none_not_error():
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 99,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    result = parse_response(make_response([message(text("a"))], usage=usage))
    assert result.content == "a"
    assert result.usage is None


def test_request_id_present_and_absent():
    assert (
        parse_response(
            make_response([message(text("a"))], request_id="req_1")
        ).provider_request_id
        == "req_1"
    )
    assert (
        parse_response(make_response([message(text("a"))])).provider_request_id is None
    )
    assert (
        parse_response(
            make_response([message(text("a"))], request_id="  ")
        ).provider_request_id
        is None
    )


# ---- error mapping ---------------------------------------------------------

REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/responses")


def status_error(cls, status, body=None):
    return cls("msg", response=httpx2.Response(status, request=REQUEST), body=body)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (openai.APITimeoutError(REQUEST), TransientOperationError),
        (openai.APIConnectionError(request=REQUEST), TransientOperationError),
        (status_error(openai.InternalServerError, 500), TransientOperationError),
        (
            status_error(openai.RateLimitError, 429, {"code": "rate_limit_exceeded"}),
            TransientOperationError,
        ),
        (status_error(openai.RateLimitError, 429, None), TransientOperationError),
        (
            status_error(openai.RateLimitError, 429, {"code": "insufficient_quota"}),
            PermanentOperationError,
        ),
        (status_error(openai.AuthenticationError, 401), PermanentOperationError),
        (status_error(openai.PermissionDeniedError, 403), PermanentOperationError),
        (status_error(openai.NotFoundError, 404), PermanentOperationError),
        (status_error(openai.BadRequestError, 400), PermanentOperationError),
        (status_error(openai.UnprocessableEntityError, 422), PermanentOperationError),
        (status_error(openai.ConflictError, 409), PermanentOperationError),
    ],
)
def test_map_error_table(error, expected):
    mapped = map_error(error)
    assert type(mapped) is expected


def test_unclassified_and_provider_response_errors_map_to_none():
    assert map_error(ValueError("x")) is None
    assert map_error(ProviderResponseError("x")) is None


# ---- complete() ------------------------------------------------------------


class FakeResponses:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.behaviour, BaseException):
            raise self.behaviour
        if callable(self.behaviour):
            return await self.behaviour()
        return self.behaviour


class FakeClient:
    def __init__(self, behaviour):
        self.responses = FakeResponses(behaviour)


def run(coro):
    return asyncio.run(coro)


def model_with(behaviour):
    client = FakeClient(behaviour)
    return OpenAIResponsesModel(OpenAIResponsesConfig(), client), client


def test_complete_success_sends_built_request():
    model, client = model_with(make_response([message(text("done"))]))
    result = run(model.complete([UserMessage("q")], [SEARCH]))
    assert result.content == "done"
    sent = client.responses.calls[0]
    assert sent["input"] == [{"role": "user", "content": "q"}]
    assert sent["store"] is False


def test_complete_maps_error_and_chains_cause():
    cause = status_error(openai.InternalServerError, 500)
    model, _ = model_with(cause)
    with pytest.raises(TransientOperationError) as info:
        run(model.complete([UserMessage("q")], []))
    assert info.value.__cause__ is cause


def test_complete_propagates_unclassified_exception_unchanged():
    boom = KeyError("boom")
    model, _ = model_with(boom)
    with pytest.raises(KeyError) as info:
        run(model.complete([UserMessage("q")], []))
    assert info.value is boom


def test_complete_raises_provider_response_error_for_bad_output():
    model, _ = model_with(make_response([message(text("x"))], status="incomplete"))
    with pytest.raises(ProviderResponseError):
        run(model.complete([UserMessage("q")], []))


def test_cancellation_inside_create_propagates_untouched():
    async def scenario():
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.sleep(60)

        model, _ = model_with(hang)
        task = asyncio.create_task(model.complete([UserMessage("q")], []))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(scenario())


def test_cancelled_error_raised_by_create_is_not_mapped():
    model, _ = model_with(asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        run(model.complete([UserMessage("q")], []))


def test_default_client_has_no_sdk_retries_and_configured_timeout():
    model = OpenAIResponsesModel(
        OpenAIResponsesConfig(request_timeout_seconds=12.5), api_key="sk-test"
    )
    client = cast(openai.AsyncOpenAI, model._client)
    assert client.max_retries == 0
    assert client.timeout == 12.5


def test_complete_does_not_mutate_inputs():
    messages = [UserMessage("q")]
    tools = [SEARCH]
    schema = dict(SEARCH.input_schema)
    model, _ = model_with(make_response([message(text("a"))]))
    run(model.complete(messages, tools))
    assert messages == [UserMessage("q")]
    assert tools == [ToolSpec(SEARCH.name, SEARCH.description, schema)]


def test_operation_error_base_for_all_mapped():
    assert issubclass(ProviderResponseError, PermanentOperationError)
    assert issubclass(PermanentOperationError, OperationError)
