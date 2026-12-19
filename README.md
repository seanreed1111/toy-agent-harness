# Agentic Harness Examples

This repository keeps the original educational harness separate from the
phased intermediate implementation:

- **Toy harness:** [`src/toy_agentic_harness/`](src/toy_agentic_harness/)
  contains the runnable package, its
  [README](src/toy_agentic_harness/README.md), and
  [new-user runbook](src/toy_agentic_harness/RUNBOOK.md).
- **Intermediate harness:** [`src/intermediate_agentic_harness/`](src/intermediate_agentic_harness/)
  builds on the toy in phases 00 to 07: typed contracts, execution limits,
  policy and approval checks, retries, observability events, session state and
  retrieval, a provider contract with offline evaluation, and an optional
  OpenAI Responses adapter. All phases are merged into `main`. Start with its
  [README](src/intermediate_agentic_harness/README.md), then the
  [architecture reference](src/intermediate_agentic_harness/docs/ARCHITECTURE.md)
  and the [deep-dive tutorial](src/intermediate_agentic_harness/docs/TUTORIAL.md).
  The [projected changes plan](src/intermediate_agentic_harness/projected_changes.md)
  documents the design and phase history.

## Run the toy harness

Requires Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/). From the
repository root:

```console
uv sync --extra dev
uv run toy-agent "When is version 2.4 planned?"
```

For the Python API example, run `uv run python -m toy_agentic_harness.demo`.
The demo model is deterministic and does not call an LLM or network service.

Run the intermediate harness demo with
`uv run python -m intermediate_agentic_harness.demo`. It is also deterministic
and makes no LLM or network calls. The optional OpenAI demo, which is billable,
is described in the intermediate README.

Run the tests with:

```console
uv run --extra dev python -m pytest
```

The test command runs the toy tests, the offline intermediate tests, and the
gitleaks configuration check. Billable live tests are skipped unless you opt in;
see the intermediate README.

## Secret scanning

[gitleaks](https://github.com/gitleaks/gitleaks) blocks secrets from commits.
Install the local hook once per clone with `uvx pre-commit install`; CI runs
the same pinned gitleaks release over the full history on every push and pull
request. Rules are in `.gitleaks.toml`. Copy `.env.example` to `.env` (git
ignores it) for local settings, and never commit a real key.

## Repository layout

The root `pyproject.toml` and `uv.lock` manage the shared environment and both
source packages. Keep toy-specific usage documentation with the toy package;
put new intermediate implementation code under
`src/intermediate_agentic_harness/`.
