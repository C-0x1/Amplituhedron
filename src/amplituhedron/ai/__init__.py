"""Optional AI research assistant: providers, grounded tools, copilots and machine-learning helpers."""

from amplituhedron._autoload import attach

__getattr__, __dir__ = attach(__name__)
