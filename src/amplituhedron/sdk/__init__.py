"""High-level Python SDK facade."""

from amplituhedron._autoload import attach

__getattr__, __dir__ = attach(__name__)
