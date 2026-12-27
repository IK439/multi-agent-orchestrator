def normalise_json_output(content: str) -> str:
    """Remove a supported enclosing Markdown fence from JSON output."""

    text = content.strip()

    if not text.startswith("```"):
        return content

    opening, _, remainder = text.partition("\n")

    payload, separator, closing = remainder.rpartition("\n")

    # Accept only a complete, recognised wrapper.
    # Never extract arbitrary JSON fragments from surrounding prose.
    if opening.strip().lower() in ("```", "```json") and separator and closing.strip() == "```":
        return payload

    return content
