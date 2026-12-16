# Agentic Harness Examples

This repository keeps the original educational harness separate from the
phased intermediate implementation:

- **Toy harness:** [`src/toy_agentic_harness/`](src/toy_agentic_harness/)
  contains the runnable package, its
  [README](src/toy_agentic_harness/README.md), and
  [new-user runbook](src/toy_agentic_harness/RUNBOOK.md).
- **Intermediate harness:** [`src/intermediate_agentic_harness/`](src/intermediate_agentic_harness/)
  contains the Phase 00 contracts implementation and its
  [README](src/intermediate_agentic_harness/README.md). The
  [projected changes plan](src/intermediate_agentic_harness/projected_changes.md)
  documents the full design and remaining phases.

## Run the toy harness

Requires Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/). From the
repository root:

```console
uv sync --extra dev
uv run toy-agent "When is version 2.4 planned?"
```

For the Python API example, run `uv run python -m toy_agentic_harness.demo`.
The demo model is deterministic and does not call an LLM or network service.

Run the intermediate Phase 00 demo with
`uv run python -m intermediate_agentic_harness.demo`. It is also deterministic
and makes no LLM or network calls.

Run the tests with:

```console
uv run --extra dev python -m pytest
```

The test command runs the toy tests and the intermediate contract tests.

The root `pyproject.toml` and `uv.lock` manage the shared environment and both
source packages. Keep toy-specific usage documentation with the toy package;
put new intermediate implementation code under
`src/intermediate_agentic_harness/`.
