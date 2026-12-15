from toy_agentic_harness.models import Message, Model, Tool, ToolCall

SYSTEM_PROMPT = (
    "Answer the user using the available tools when useful. "
    "Do not claim facts that are not in the conversation or tool results."
)


def execute_tool(call: ToolCall, available_tools: dict[str, Tool]) -> str:
    tool = available_tools.get(call.name)
    if tool is None:
        raise ValueError(f"Unknown tool requested: {call.name}")

    if set(call.arguments) != tool.required_arguments:
        raise ValueError(
            f"{call.name} requires exactly these arguments: "
            f"{sorted(tool.required_arguments)}"
        )

    if not all(isinstance(value, str) for value in call.arguments.values()):
        raise ValueError("Tool arguments must be strings.")

    return tool.run(call.arguments)


def run_agent(
    user_request: str,
    model: Model,
    available_tools: dict[str, Tool],
    max_steps: int = 5,
) -> str:
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_request},
    ]

    for _ in range(max_steps):
        response = model.complete(messages, list(available_tools.values()))

        if response.tool_call is None:
            if response.content is None:
                raise RuntimeError(
                    "Model response must contain an answer or a tool call."
                )
            return response.content

        if response.content is not None:
            raise RuntimeError(
                "Model response cannot contain both an answer and a tool call."
            )

        call = response.tool_call
        result = execute_tool(call, available_tools)
        messages.append(
            {
                "role": "assistant",
                "content": f"Requested tool {call.name} with {call.arguments}",
            }
        )
        messages.append(
            {"role": "tool", "name": call.name, "content": result}
        )

    raise RuntimeError(f"Agent exceeded its limit of {max_steps} steps.")
