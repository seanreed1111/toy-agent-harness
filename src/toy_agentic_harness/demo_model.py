from typing import Sequence

from toy_agentic_harness.models import Message, ModelResponse, Tool, ToolCall


class DemoModel:
    """A deterministic stand-in for a language model; it makes no API calls."""

    def complete(
        self,
        messages: Sequence[Message],
        available_tools: Sequence[Tool],
    ) -> ModelResponse:
        tool_result = next(
            (message for message in reversed(messages) if message["role"] == "tool"),
            None,
        )
        if tool_result is not None:
            return ModelResponse(
                content=f"According to the notes: {tool_result['content']}"
            )

        if not any(tool.name == "search_notes" for tool in available_tools):
            raise RuntimeError("DemoModel requires the search_notes tool.")

        user_request = next(
            message["content"]
            for message in reversed(messages)
            if message["role"] == "user"
        )
        return ModelResponse(
            tool_call=ToolCall(
                name="search_notes",
                arguments={"query": user_request},
            )
        )
