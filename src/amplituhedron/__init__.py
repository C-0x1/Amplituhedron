"""Amplituhedron: a computational laboratory for positive geometry and scattering amplitudes."""

from amplituhedron._autoload import attach

__version__ = "0.1.0"
__all__ = ["__version__"]

__getattr__, __dir__ = attach(__name__, also=("sdk",))
