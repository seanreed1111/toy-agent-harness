**Last updated:** 2026-12-19

# Toy Agentic Harness

A small, installable Python project that demonstrates the mechanics around an
agent: typed model/tool contracts, a bounded control loop, tool validation,
and runnable Python and command-line examples. It uses a deterministic demo
model, not an LLM or a network API, so it runs without credentials. The toy
package uses only the Python standard library; the shared project environment
also installs `pydantic-settings` and `structlog` for the intermediate harness.

New users can follow the [runbook](RUNBOOK.md) for setup, commands, and
extension guidance. For a frank assessment of the toy's limitations and the
phased plan that addressed them, see the
[intermediate harness roadmap](../intermediate_agentic_harness/projected_changes.md).

The implementation requires Python 3.12 or later. The runnable toy harness is
in this directory; [`../intermediate_agentic_harness/`](../intermediate_agentic_harness/README.md)
contains the phased intermediate harness (phases 00 to 07, including an
optional OpenAI adapter) and its roadmap. Runnable tests live in
`../../tests/toy_agentic_harness/`.

## Quick start: run the demo

From the repository root, install the project and run its standalone demo:

```console
uv sync
uv run python -m toy_agentic_harness.demo
```

Expected output:

```text
According to the notes: Version 2.4 is planned for 2026-09-10.
```

[`demo.py`](demo.py) shows how to use the public Python API: it passes a
request, the scripted `DemoModel`, and the `search_notes` tool registry to
`run_agent`. The model asks the tool to search the repository's fixed in-memory
notes, then returns the tool result as its answer. This is a deterministic
teaching example—not a live LLM—and makes no model API calls. Change the
request string in `demo.py` to try another question, or use the CLI shown
below to supply a question without editing the script.

## Project layout

Only the toy package is expanded below; the intermediate package is described
in [its own README](../intermediate_agentic_harness/README.md).

```text
toy-agent-harness/
├── pyproject.toml
├── uv.lock
├── README.md                         # repository index
├── .env.example                      # settings template (intermediate harness)
├── src/
│   ├── intermediate_agentic_harness/ # phased harness, docs and plans
│   └── toy_agentic_harness/
│       ├── __init__.py
│       ├── README.md
│       ├── RUNBOOK.md
│       ├── demo.py
│       ├── cli.py
│       ├── demo_model.py
│       ├── harness.py
│       ├── models.py
│       └── tools.py
└── tests/
    ├── test_gitleaks_config.py
    ├── intermediate_agentic_harness/
    └── toy_agentic_harness/
        └── test_harness.py
```

`pyproject.toml` declares the package metadata, Python floor, exact Hatchling
build requirement (`1.33.0`), the intermediate harness's runtime dependencies
(`pydantic-settings`, `structlog`), the optional `openai` extra, the `dev` extra
(pytest `9.2.0`, ruff, ty), the `toy-agent` console script, and the build and
pytest configuration (`../../pyproject.toml::L1-L38`). `uv.lock` locks the
full dependency resolution. `uv` creates and synchronizes the project environment using the
Python 3.12+ requirement from `pyproject.toml`. `__init__.py` re-exports the
small public API (`__init__.py::L1-L15`).

## Install and run

From the project directory:

```console
uv sync --extra dev
uv run --extra dev python -m pytest
uv run python -m toy_agentic_harness.cli "When is version 2.4 planned?"
```

`uv sync --extra dev` installs the locked project and test dependencies into
the local environment. `uv run` keeps that environment synchronized before
running a command. The installed `toy-agent` console script runs the same CLI:

```console
uv run toy-agent "When is version 2.4 planned?"
```

Expected output:

```text
According to the notes: Version 2.4 is planned for 2026-09-10.
```

The console entry point is declared in `../../pyproject.toml::L26-L27`;
`cli.py` parses a required question and optional `--max-steps` value, then
builds the demo model and tool registry (`cli.py::L8-L31`).

The same API can be used from Python:

```python
from toy_agentic_harness import DemoModel, create_demo_tools, run_agent

answer = run_agent(
    "When is version 2.4 planned?",
    model=DemoModel(),
    available_tools=create_demo_tools(),
)
print(answer)
```

## How the components fit together

The diagram maps each responsibility to its source file. `cli.py` constructs
the demo model and registry and passes them to `run_agent`; the harness asks
the model for an answer or tool call, validates tool calls, and returns a final
answer.

```mermaid
flowchart LR
    User([User]) -->|question| CLI

    subgraph Package["src/toy_agentic_harness/"]
        CLI["cli.py<br/>main()"]
        Harness["harness.py<br/>run_agent(), execute_tool()"]
        Contracts["models.py<br/>Model, ModelResponse,<br/>ToolCall, Tool"]
        Demo["demo_model.py<br/>DemoModel.complete()"]
        ToolFactory["tools.py<br/>create_demo_tools()"]
        Tool["search_notes()"]
        Notes[("NOTES")]

        CLI -->|passes model, tools, request| Harness
        CLI -->|constructs| Demo
        CLI -->|creates registry| ToolFactory
        Harness -. uses contracts .-> Contracts
        Demo -. implements Model .-> Contracts
        ToolFactory -. creates Tool .-> Contracts
        Harness -->|complete(messages, tools)| Demo
        Demo -->|answer or ToolCall| Harness
        Harness -->|validated registered call| Tool
        ToolFactory -->|registry contains Tool| Harness
        Tool --> Notes
    end

    Tool -->|result| Harness
    Harness -->|answer| CLI
    CLI --> User
```

The central data contracts are in `models.py`:

- `Message` is a `dict[str, str]` used for conversation entries.
- `ToolCall` names a tool and carries string arguments.
- `ModelResponse` has optional answer text and optional `ToolCall`.
- `Tool` names a capability, describes its required argument names, and holds
  its Python function.
- `Model` is a protocol requiring `complete(messages, available_tools)`.

These are defined in `models.py::L7-L37`. A
`ModelResponse` dataclass does not enforce that exactly one field is set;
`run_agent` checks that at runtime (`harness.py::L43-L53`).

## The request and tool-call cycle

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli.main
    participant Harness as harness.run_agent
    participant Model as DemoModel.complete
    participant Dispatch as harness.execute_tool
    participant Tool as tools.search_notes
    database Notes as tools.NOTES

    User->>CLI: Ask a question
    CLI->>Harness: Pass request, model, tools
    Harness->>Harness: Initialize system and user messages
    loop At most max_steps model responses
        Harness->>Model: complete(messages, available_tools)
        alt Response contains a tool call only
            Model-->>Harness: ModelResponse(tool_call=...)
            Harness->>Dispatch: execute_tool(call, registry)
            Dispatch->>Dispatch: Check allowlist and arguments
            Dispatch->>Tool: Run registered function
            Tool->>Notes: Search note text
            Notes-->>Tool: Matching note(s)
            Tool-->>Dispatch: Tool result
            Dispatch-->>Harness: Tool result
            Harness->>Harness: Append assistant call and tool result
        else Response contains answer text only
            Model-->>Harness: ModelResponse(content=...)
            Harness-->>CLI: Final answer
            CLI-->>User: Print answer
        end
    end
```

### Contracts and model

`Model.complete` receives the conversation and the available `Tool` objects.
`DemoModel` is a deterministic implementation of that protocol: before a tool
result exists it requests `search_notes` with the full user request; after a
tool result exists it returns text prefixed with “According to the notes”.
It verifies that `search_notes` is among the available tools before making its
first request. It does not interpret questions or generate tool calls using
language-model reasoning (`demo_model.py::L6-L36`).

The production-facing seam is the `Model` protocol in
`models.py::L30-L37`. To connect a real model, provide an implementation of
that protocol that translates provider responses into `ModelResponse` values.
No provider SDK is included in this project.

### Tool registry and lookup behavior

`create_demo_tools()` returns a dictionary keyed by tool name. Its sole entry
is `search_notes`, which takes exactly one string argument named `query`
(`tools.py::L26-L34`). The fixed notes are defined at `tools.py::L3-L6`.

The search is intentionally simple, not semantic: it lowercases query words,
strips `.,?!` from their ends, ignores the common words `when`, `is`, `the`,
`a`, `an`, `for`, and `of`, then returns notes containing every remaining
term as a substring. If no note matches—or no significant terms remain—it
returns `"No matching notes found."` (`tools.py::L8-L23`).

### Harness control flow and validation

`run_agent` starts with a system message and the user's request. On each step
it calls `Model.complete` with the current messages and registered tools. It
returns answer text, or dispatches the requested tool and appends the request
and result to the conversation before asking the model again
(`harness.py::L26-L67`).

The loop requires `max_steps >= 1`. A response with neither content nor a tool
call, or with both, raises `RuntimeError`. If all allowed steps are used
without an answer, the loop also raises `RuntimeError`. One step is one model
response; a response that uses a tool consumes a step, so the model needs a
subsequent step to turn that result into an answer.

Before calling a function, `execute_tool` checks that the requested name is in
the registry, the argument names match the tool's requirements exactly, and
all argument values are strings (`harness.py::L9-L23`).
Invalid step limits and tool calls raise `ValueError`. Tool-function
exceptions are not caught by the harness; they propagate to the caller.

## Tests

`uv run --extra dev python -m pytest tests/toy_agentic_harness` runs the toy's
eight focused tests in
`../../tests/toy_agentic_harness/test_harness.py::L11-L83` (without the path,
pytest also runs the intermediate harness tests). They cover the
demo request/tool/result round-trip, unknown tools, extra and non-string
arguments, invalid and exhausted step limits, ambiguous model responses, and
the demo tool schema and lookup result.

## Scope and limitations

This is a teaching harness, not a production agent:

- `DemoModel` is scripted and makes no API calls.
- The tool data is fixed in memory; conversation messages exist only during
  one `run_agent` call.
- Tool validation checks names and basic argument shape, not authorization or
  domain-specific constraints.
- There are no retries, timeouts, logging, persistent memory, or human
  approval workflow. The intermediate harness adds retries, timeouts,
  approval checks, observability events, and in-memory session state.
- The harness is bounded by model-response count, but an individual model or
  tool call has no timeout.

The harness/model boundary and tool execution path are deliberately small so
they can be replaced or extended without changing the basic control-loop
shape.
