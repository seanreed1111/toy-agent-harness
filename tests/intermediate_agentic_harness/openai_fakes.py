"""Shared test builders: real SDK types and a scripted fake client."""

import httpx2
from openai.types.responses import Response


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


REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/responses")


def status_error(cls, status, body=None):
    return cls("msg", response=httpx2.Response(status, request=REQUEST), body=body)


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
