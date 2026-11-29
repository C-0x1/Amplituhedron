"""Tool definitions that expose laboratory functions to language models."""

from amplituhedron._autoload import attach

__getattr__, __dir__ = attach(__name__)
