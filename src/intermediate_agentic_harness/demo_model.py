from collections.abc import Sequence

from intermediate_agentic_harness.models import (
    Message,
    ModelResponse,
    ToolCall,
    ToolSpec,
    ToolResultMessage,
    UserMessage,
)


class DemoModel:
    """A deterministic stand-in for a language model; it makes no API calls."""

    async def complete(
        self,
        messages: Sequence[Message],
        available_tools: Sequence[ToolSpec],
    ) -> ModelResponse:
        tool_result = next(
            (
                message
                for message in reversed(messages)
                if isinstance(message, ToolResultMessage)
            ),
            None,
        )
        if tool_result is not None:
            return ModelResponse(
                content=f"According to the notes: {tool_result.content}"
            )

        if not any(tool.name == "search_notes" for tool in available_tools):
            raise RuntimeError("DemoModel requires the search_notes tool.")

        user_request = next(
            message.content
            for message in reversed(messages)
            if isinstance(message, UserMessage)
        )
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    call_id="demo-search-notes-1",
                    name="search_notes",
                    arguments={"query": user_request},
                ),
            )
        )
