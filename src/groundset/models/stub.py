class StubBackend:
    """Returns scripted raw replies in order, and records the prompts it received."""

    model = "stub"

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str, json_schema: dict[str, object]) -> str:
        self.prompts.append(prompt)
        return self._replies.pop(0)
