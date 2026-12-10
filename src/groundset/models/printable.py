def printable(text: str, *, keep_newlines: bool = False) -> str:
    """Text from a config or a server, safe to show: no escape codes or other control characters."""
    return "".join(c for c in text if c.isprintable() or (keep_newlines and c == "\n"))
