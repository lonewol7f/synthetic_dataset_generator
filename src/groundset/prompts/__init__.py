"""Versioned prompt and rubric templates, and the one way to fill them."""

import re
from importlib import resources

# The tags the templates put around untrusted text. A closing one inside that text is defused,
# or the rest of it would read as instructions.
_CLOSING_TAG = re.compile(
    r"<(?=\s*/\s*(?:text|question|gold_answer|pipeline_answer|examples)\b)", re.IGNORECASE
)


def fill(version: str, **values: str) -> str:
    """The template `<version>.md` with each `{name}` in `values` replaced.

    One pass over the template only: inserted text comes from documents and models, so a
    placeholder inside it must stay as written. A closing fence tag inside it is the one thing
    that gets rewritten.
    """
    template = resources.files(__name__).joinpath(f"{version}.md").read_text()
    safe = {name: _CLOSING_TAG.sub("&lt;", value) for name, value in values.items()}
    return re.sub(r"\{(\w+)\}", lambda found: safe.get(found[1], found[0]), template)
