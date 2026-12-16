from intermediate_agentic_harness.models import JsonValue, Tool, ToolSpec

NOTES = (
    "Version 2.4 is planned for 2026-09-10.",
    "The migration guide explains how to upgrade from version 2.3.",
)

_IGNORED_QUERY_WORDS = frozenset({"when", "is", "the", "a", "an", "for", "of"})


async def search_notes(
    arguments: dict[str, JsonValue],
    *,
    idempotency_key: str | None,
) -> str:
    query = arguments["query"]
    if not isinstance(query, str):
        raise ValueError("query must be a string.")
    terms = {
        word.strip(".,?!").lower()
        for word in query.split()
    } - _IGNORED_QUERY_WORDS
    matches = [
        note
        for note in NOTES
        if terms and all(term in note.lower() for term in terms)
    ]
    if not matches:
        return "No matching notes found."
    return "\n".join(matches)


def create_demo_tools() -> dict[str, Tool]:
    spec = ToolSpec(
        name="search_notes",
        description=(
            "Find notes that contain every query word. Use 1-3 short keywords "
            "that must all appear in a note, for example: version 2.4."
        ),
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    )
    return {
        "search_notes": Tool(
            spec=spec,
            run=search_notes,
            required_capabilities=frozenset({"notes:read"}),
            requires_approval=False,
            supports_idempotency=False,
        )
    }
