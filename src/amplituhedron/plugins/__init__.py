"""Plugin interface and registry for external algorithms."""

from amplituhedron._autoload import attach

__getattr__, __dir__ = attach(__name__)
