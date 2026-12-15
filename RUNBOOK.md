# Runbook: Using the Toy Agentic Harness

This guide takes you from a fresh checkout to running the demo, explains what
to expect, and shows where to look when you want to adapt it.

## What this repository does

The CLI accepts a question, passes it through a bounded agent loop, and prints
the result. The included `DemoModel` is deterministic: it requests the
`search_notes` tool, then formats that tool's result as an answer. It is not a
real language model and makes no network or model-provider calls.

## 1. Set up the project

Requirements:

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/)
- Git, if you are cloning the repository

In PowerShell, clone the repo and enter its folder:

```powershell
git clone https://github.com/seanreed1111/toy-agent-harness.git
Set-Location toy-agent-harness
```

Create and sync the project environment, including the test dependency:

```powershell
uv sync --extra dev
```

The package requires Python 3.12 or newer (`pyproject.toml`). `uv` uses a
compatible interpreter and `uv.lock` records the resolved dependency versions.
The runtime package itself has no third-party dependencies; the `dev` extra
installs pytest. If you specifically want to use Python 3.12, install it once
with `uv python install 3.12`, then select it with
`uv sync --python 3.12 --extra dev`.

## 2. Run the demo

Ask a question covered by the built-in notes:

```powershell
uv run toy-agent "When is version 2.4 planned?"
```

Expected output:

```text
According to the notes: Version 2.4 is planned for 2026-09-10.
```

The other built-in note describes the migration guide from version 2.3. For
example:

```powershell
uv run toy-agent "migration guide version 2.3"
```

See the command-line options:

```powershell
uv run toy-agent --help
```

The optional `--max-steps` argument limits the number of model responses; it
defaults to 5:

```powershell
uv run toy-agent --max-steps 5 "When is version 2.4 planned?"
```

The demo needs two model responses: one to request the tool and another to
answer from its result. Setting `--max-steps 1` therefore raises a step-limit
error. The CLI entry point and argument parsing are in
[`cli.py`](src/toy_agentic_harness/cli.py).

To see the same flow wired through the Python API, run the standalone example:

```powershell
uv run python examples/demo.py
```

It prints the same expected output shown above.

## 3. Understand the result

The note search is literal and intentionally simple, not semantic. It
lowercases words, strips `.,?!` from word ends, ignores a small set of common
words, and returns notes containing every remaining query term as a substring.
If there is no match, the answer says `No matching notes found.` Try wording
queries with terms that appear in a note, such as `version 2.4` or
`migration guide 2.3`.

The request path is:

1. [`cli.py`](src/toy_agentic_harness/cli.py) creates the demo model and tool
   registry.
2. [`harness.py`](src/toy_agentic_harness/harness.py) calls the model and
   validates and dispatches any tool request.
3. [`demo_model.py`](src/toy_agentic_harness/demo_model.py) deterministically
   requests `search_notes` before returning an answer.
4. [`tools.py`](src/toy_agentic_harness/tools.py) searches the fixed in-memory
   notes.
5. The harness returns the model's answer and the CLI prints it.

The shared contracts (`Model`, `ModelResponse`, `ToolCall`, and `Tool`) are
defined in [`models.py`](src/toy_agentic_harness/models.py).

## 4. Use the harness from Python

[`examples/demo.py`](examples/demo.py) is a runnable Python example using the
public API (`DemoModel`, `create_demo_tools`, and `run_agent`). Change its
request string to try another question, then run it from the repository root
with `uv run python examples/demo.py`.

## 5. Adapt the harness

### Connect another model

Implement the `Model` protocol's `complete(messages, available_tools)` method
and return a `ModelResponse` containing either answer text or one `ToolCall`.
Pass an instance of that implementation to `run_agent`. The response must not
contain both answer text and a tool call; the harness raises `RuntimeError` if
it does. The included `DemoModel` always looks for `search_notes`, so replacing
or removing that tool also requires replacing the demo model. This repository
does not include a provider SDK, credentials handling, or a model adapter.

### Add or change a tool

Define a function that accepts `dict[str, str]` and returns a string. Wrap it
in a `Tool`, then include it in the dictionary passed as `available_tools`.
`execute_tool` allows only registered tool names and requires the argument
names to match the tool's declared `required_arguments` exactly; argument
values must all be strings. A custom model must request your new tool by its
registered name.

The existing tool factory in [`tools.py`](src/toy_agentic_harness/tools.py)
shows the project pattern. The demo model is a scripted example, not a general
router that chooses tools from natural-language questions.

## 6. Run the tests

From the project directory:

```powershell
uv run --extra dev python -m pytest
```

The tests cover the demo round trip, tool-call validation, response validation,
and step limits. Add or update tests in `tests/` when changing behavior.

## Troubleshooting

- **`uv` is not recognized:** install uv using the
  [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/),
  then reopen your terminal.
- **No suitable Python is available:** install Python 3.12 or newer and rerun
  `uv sync --extra dev`. If uv cannot discover an already installed managed
  interpreter, select its `python.exe` explicitly with
  `uv sync --python "C:\path\to\python.exe" --extra dev` (replace the example
  path with the installed interpreter's path).
- **`toy-agent` is not found:** run commands from the repository root and make
  sure `uv sync` completed successfully. `uv run` executes in the project
  environment.
- **The answer says no notes were found:** the tool requires every significant
  query word to occur in a note. Try a shorter query such as `version 2.4`.
- **The agent exceeded its step limit:** allow at least two steps for the demo
  model's tool request and follow-up answer.

For a fuller component walkthrough and diagrams, see the [README](README.md).
