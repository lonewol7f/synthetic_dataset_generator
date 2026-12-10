"""Versioned prompt and rubric templates, and the one way to fill them."""

import re
from importlib import resources


def fill(version: str, **values: str) -> str:
    """The template `<version>.md` with each `{name}` in `values` replaced.

    One pass over the template only: inserted text comes from documents and models, so a
    placeholder inside it must stay as written.
    """
    template = resources.files(__name__).joinpath(f"{version}.md").read_text()
    return re.sub(r"\{(\w+)\}", lambda found: values.get(found[1], found[0]), template)
