from toy_agentic_harness.models import Tool

NOTES = (
    "Version 2.4 is planned for 2026-09-10.",
    "The migration guide explains how to upgrade from version 2.3.",
)

_IGNORED_QUERY_WORDS = frozenset({"when", "is", "the", "a", "an", "for", "of"})


def search_notes(arguments: dict[str, str]) -> str:
    terms = {
        word.strip(".,?!").lower()
        for word in arguments["query"].split()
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
    return {
        "search_notes": Tool(
            name="search_notes",
            description="Find notes containing all significant query words.",
            required_arguments=frozenset({"query"}),
            run=search_notes,
        )
    }
