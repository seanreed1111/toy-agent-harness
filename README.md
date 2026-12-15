# Build a Tiny Agentic Harness in Python

This tutorial builds a small agentic harness one piece at a time. The harness
receives a request, lets a model choose an approved tool, runs that tool, sends
the result back to the model, and returns the model's answer.

The example is intentionally self-contained: it uses a scripted model instead
of an API or external package, so you can run it without credentials. The
scripted model stands in for a real language model; the surrounding harness
parts are the same ones you would need in a more capable system.

The snippets below build the ideas in order and can be concatenated into a
single `toy_agent.py` for learning. The actual implementation is split into
modules in a `src/` package, as shown here. The project requires Python 3.10
or later.

## Map of the pieces

This diagram maps those responsibilities to the implementation files:

```mermaid
flowchart LR
    User([User]) -->|request| CLI

    subgraph Package["src/toy_agentic_harness/"]
        CLI["cli.py<br/>main()"]
        Harness["harness.py<br/>run_agent(), execute_tool()"]
        Models["models.py<br/>Model, ModelResponse,<br/>ToolCall, Tool"]
        Demo["demo_model.py<br/>DemoModel"]
        ToolModule["tools.py<br/>NOTES, search_notes(),<br/>create_demo_tools()"]

        CLI -->|starts run| Harness
        CLI -->|creates model| Demo
        CLI -->|creates tool registry| ToolModule
        Harness -. uses protocol and data types .-> Models
        Demo -. implements Model .-> Models
        ToolModule -. uses Tool .-> Models
        Harness -->|calls complete()| Demo
        Demo -->|answer or ToolCall| Harness
        Harness -->|validated tool call| ToolModule
    end

    ToolModule -->|tool result| Harness
    Harness -->|final answer| CLI
    CLI --> User
```

The model proposes what to do; it does not call Python functions directly.
`run_agent` routes proposed calls through `execute_tool`, which checks the
allowlist and arguments before running a tool.

## Install and run

From the project directory, install the package with its test dependency,
run the tests, and try the command-line demo:

```console
python -m pip install -e ".[dev]"
python -m pytest
python -m toy_agentic_harness.cli "When is version 2.4 planned?"
```

The source package is under `src/toy_agentic_harness/`; the tests are under
`tests/`. The `pyproject.toml` also installs a `toy-agent` console command.
The example command prints:

```text
According to the notes: Version 2.4 is planned for 2026-09-10.
```

## 1. Define the messages exchanged with the model

The model needs to be able to either answer the user or request a tool call.
Represent those two outcomes explicitly:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, str]


@dataclass(frozen=True)
class ModelResponse:
    content: str | None = None
    tool_call: ToolCall | None = None
```

`ToolCall` is the model's proposed action. `ModelResponse` keeps a normal
answer distinct from a request to take an action. A real model adapter would
convert the provider's response into one of these values.

## 2. Describe the tools the harness is allowed to run

Tools are ordinary Python functions wrapped with a name, description, and
argument requirements. The registry later acts as an allowlist: the model can
request only tools present in it.

```python
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    required_arguments: frozenset[str]
    run: Callable[[dict[str, str]], str]
```

Here is a small read-only tool backed by fixed notes:

```python
NOTES = (
    "Version 2.4 is planned for 2026-09-10.",
    "The migration guide explains how to upgrade from version 2.3.",
)


def search_notes(arguments: dict[str, str]) -> str:
    ignored_words = {"when", "is", "the", "a", "an", "for", "of"}
    terms = {
        word.strip(".,?!").lower()
        for word in arguments["query"].split()
    } - ignored_words
    matches = [
        note
        for note in NOTES
        if terms and all(term in note.lower() for term in terms)
    ]
    if not matches:
        return "No matching notes found."
    return "\n".join(matches)


tools = {
    "search_notes": Tool(
        name="search_notes",
        description="Find notes containing all significant query words.",
        required_arguments=frozenset({"query"}),
        run=search_notes,
    )
}
```

The tool is deliberately narrow: it searches known text rather than giving the
model arbitrary filesystem, network, or shell access. It ignores a few common
question words and requires the remaining query words to appear in a note.

## 3. Give the harness a model interface

The harness should not depend on a particular model provider. A protocol
defines the small interface it needs:

```python
class Model(Protocol):
    def complete(
        self,
        messages: Sequence[dict[str, str]],
        available_tools: Sequence[Tool],
    ) -> ModelResponse:
        ...
```

`messages` is the conversation so far. `available_tools` tells the model what
actions it may request. In production, an adapter would send these to a model
API and translate the returned answer or tool call into `ModelResponse`.

For a runnable demo, use this predictable stand-in:

```python
class DemoModel:
    def complete(
        self,
        messages: Sequence[dict[str, str]],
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
```

This demo always searches first and then reports the tool result. It does not
reason like a language model; that is intentional. It lets us exercise the
harness control flow without a network dependency.

## 4. Validate and dispatch tool calls

Treat model-produced tool calls as untrusted input. Before invoking a function,
check that the tool is allowlisted and that its arguments have the expected
names and types:

```python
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
```

The explicit errors make invalid requests visible instead of silently turning
them into successful-looking results. Real tools also need their own
authorization and input checks; validating the call shape is not sufficient
protection for sensitive actions.

## 5. Add the agent loop

The loop alternates between model responses and tool execution. It also caps
the number of turns so an agent cannot run forever:

```python
SYSTEM_PROMPT = (
    "Answer the user using the available tools when useful. "
    "Do not claim facts that are not in the conversation or tool results."
)


def run_agent(
    user_request: str,
    model: Model,
    available_tools: dict[str, Tool],
    max_steps: int = 5,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_request},
    ]

    for _ in range(max_steps):
        response = model.complete(messages, list(available_tools.values()))

        if response.tool_call is None:
            if response.content is None:
                raise RuntimeError("Model returned neither an answer nor a tool call.")
            return response.content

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
```

The harness owns the loop and the tool dispatch; the model only proposes the
next answer or action. The step limit, allowlist, and argument checks are
simple controls that make this toy safer and easier to inspect.

Here is the runtime interaction for a request that uses a tool. If the model
returns a tool call, the harness runs it and loops back to the model with the
result. If the model returns text, the harness returns that answer to the user.

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli.main
    participant Harness as harness.run_agent
    participant Model as demo_model.DemoModel
    participant Dispatch as harness.execute_tool
    participant Tool as tools.search_notes
    database Notes as tools.NOTES

    User->>CLI: Ask a question
    CLI->>Harness: run_agent(request, model, tools)
    Harness->>Harness: Build system and user messages
    loop Up to max_steps
        Harness->>Model: complete(messages, available_tools)
        alt Model requests a tool
            Model-->>Harness: ModelResponse(tool_call=ToolCall)
            Harness->>Dispatch: execute_tool(call, registry)
            Dispatch->>Dispatch: Check name and arguments
            Dispatch->>Tool: run(arguments)
            Tool->>Notes: Search note text
            Notes-->>Tool: Matching note(s)
            Tool-->>Dispatch: Tool result
            Dispatch-->>Harness: Tool result
            Harness->>Harness: Add call and result to messages
        else Model returns an answer
            Model-->>Harness: ModelResponse(content=...)
            Harness-->>CLI: Final answer
            CLI-->>User: Print answer
        end
    end
```

## 6. Run it

Put this at the bottom of the same file:

```python
if __name__ == "__main__":
    answer = run_agent(
        "When is version 2.4 planned?",
        model=DemoModel(),
        available_tools=tools,
    )
    print(answer)
```

Expected output:

```text
According to the notes: Version 2.4 is planned for 2026-09-10.
```

## What this harness contains

- **Model interface:** `Model` and `ModelResponse` define how the harness
  communicates with its decision-maker.
- **Instructions and context:** `SYSTEM_PROMPT` and `messages` provide
  task guidance and conversation history.
- **Tools and tool registry:** `Tool` describes permitted capabilities, and
  `tools` is the allowlist.
- **Control loop:** `run_agent` asks for a decision, dispatches tool calls,
  feeds results back, and stops on an answer or a step limit.
- **Validation:** `execute_tool` checks requested tools and arguments before
  execution.
- **Environment:** `NOTES` is the tiny data source the tool can access.

This is a teaching example, not a production agent. A production harness
typically adds a real model adapter, stronger schemas and authorization,
timeouts, structured logging, retries, human approval for consequential
actions, and tests for both tool behavior and the full loop.
