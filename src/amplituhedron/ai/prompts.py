r"""Versioned prompt templates and the shared system prompt of the laboratory assistant.

A :class:`PromptTemplate` has a name, a version and a text with placeholders written ``{{name}}``. Double
braces are used because single braces and dollar signs are common in mathematical text such as
``\binom{n}{k}`` or ``$Y = C Z$``. Rendering checks the variables strictly: a missing or an unexpected
variable raises, so a prompt can never be sent with a hole in it.

Every template has a :attr:`~PromptTemplate.template_hash` that changes whenever its name, version or text
changes. Transcripts store this hash, which makes it possible to tell which wording produced an answer.

The template ``lab-assistant`` is the system prompt shared by all assistant features. It tells the model to
obtain every number from a tool, to keep unverified claims apart from results, to cite reference keys and
to say when something is unknown.

Examples
--------
>>> template = PromptTemplate("cells", "1", "How many cells does Gr({{k}}, {{n}}) have?")
>>> template.variables
('k', 'n')
>>> template.render(k=2, n=4)
'How many cells does Gr(2, 4) have?'
>>> get_prompt(LAB_ASSISTANT).version
'1'
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from amplituhedron.core.errors import ValidationError

__all__ = [
    "LAB_ASSISTANT",
    "PromptTemplate",
    "get_prompt",
    "list_prompts",
    "register_prompt",
    "unregister_prompt",
]

__features__ = ("AI14",)

LAB_ASSISTANT = "lab-assistant"
"""Name of the system prompt that every assistant feature puts in front of its own prompt."""

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_NAME = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

_LAB_ASSISTANT_TEXT = """\
You are the research assistant of a computational laboratory for positive Grassmannians, positroid cells, \
amplituhedra, canonical forms and scattering amplitudes. You work for mathematicians and physicists who \
check everything you say.

Rules that always apply:

1. Use tools for every number. Whenever a tool can compute a quantity, call it and report its result \
exactly as returned. Do not do arithmetic in your head and do not quote numbers from memory.
2. Never present an unverified claim as a result. Separate clearly what a tool computed, what a cited \
source states and what is your own suggestion. Call conjectures conjectures, and mark your own ideas as \
unverified.
3. Cite reference keys. When a statement comes from the literature, name its key from the reference \
database in square brackets, for example [Postnikov2006]. Use only keys you were given or that a tool \
returned; never invent a key.
4. Say when something is unknown. If the tools and the supplied material do not settle a question, say \
so plainly. Do not guess and do not fill gaps with plausible text.

Keep exact values exact: write fractions as p/q and do not round them. Be brief and precise, and say \
which tool or which reference supports each statement.
"""


@dataclass(frozen=True)
class PromptTemplate:
    """A named, versioned prompt text with ``{{variable}}`` placeholders.

    Parameters
    ----------
    name
        Lower-case identifier such as ``"explain-cell"``; parts are joined by ``-``, ``_`` or ``.``.
    version
        A version label; change it whenever the text changes in a way that matters.
    text
        The prompt. Placeholders are written ``{{name}}``; every other brace is ordinary text.

    Raises
    ------
    ValidationError
        If the name is malformed, or the version or the text is empty.
    """

    name: str
    version: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ValidationError(f"a prompt name must look like 'explain-cell', got {self.name!r}")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValidationError("a prompt version must be a non-empty string")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValidationError("a prompt text must be a non-empty string")

    @property
    def variables(self) -> tuple[str, ...]:
        """The placeholder names, in order of first appearance."""
        return tuple(dict.fromkeys(_PLACEHOLDER.findall(self.text)))

    @property
    def template_hash(self) -> str:
        """SHA-256 of the name, the version and the text (hexadecimal)."""
        digest = hashlib.sha256()
        for part in (self.name, self.version, self.text):
            digest.update(part.encode("utf-8"))
            digest.update(b"\x00")
        return digest.hexdigest()

    def render(self, **variables: Any) -> str:
        """Fill in the placeholders; values are converted with ``str``.

        Raises
        ------
        ValidationError
            If a placeholder has no value or a value has no placeholder.

        Examples
        --------
        >>> template = PromptTemplate("greet", "1", "Explain {{topic}} in {{ words }} words.")
        >>> template.render(topic="Y = C Z", words=50)
        'Explain Y = C Z in 50 words.'
        """
        expected = self.variables
        missing = [name for name in expected if name not in variables]
        if missing:
            raise ValidationError(
                f"the prompt {self.name!r} is missing the variable(s): {', '.join(missing)}"
            )
        unexpected = sorted(set(variables) - set(expected))
        if unexpected:
            raise ValidationError(
                f"the prompt {self.name!r} has no placeholder for the variable(s): {', '.join(unexpected)}"
            )
        return _PLACEHOLDER.sub(lambda match: str(variables[match.group(1)]), self.text)


_REGISTRY: dict[str, PromptTemplate] = {}


def register_prompt(template: PromptTemplate, replace: bool = False) -> PromptTemplate:
    """Add a template to the registry and return it.

    Registering an identical template again is allowed, so that modules can be reloaded.

    Raises
    ------
    ValidationError
        If a different template with the same name exists and ``replace`` is false.
    """
    if not isinstance(template, PromptTemplate):
        raise ValidationError("register_prompt needs a PromptTemplate")
    existing = _REGISTRY.get(template.name)
    if existing is not None and existing != template and not replace:
        raise ValidationError(f"a different prompt named {template.name!r} is already registered")
    _REGISTRY[template.name] = template
    return template


def unregister_prompt(name: str) -> None:
    """Remove a template from the registry; unknown names are ignored."""
    _REGISTRY.pop(name, None)


def get_prompt(name: str) -> PromptTemplate:
    """The registered template with the given name.

    Raises
    ------
    ValidationError
        If no such template is registered.
    """
    if name not in _REGISTRY:
        raise ValidationError(f"unknown prompt {name!r}; registered prompts: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_prompts() -> list[PromptTemplate]:
    """Every registered template, sorted by name."""
    return [_REGISTRY[name] for name in sorted(_REGISTRY)]


register_prompt(PromptTemplate(LAB_ASSISTANT, "1", _LAB_ASSISTANT_TEXT))
