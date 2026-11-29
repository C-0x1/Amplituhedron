"""Root test configuration: close figures, keep the assistant offline and keep data out of the home."""

import sys

import pytest

_ASSISTANT_VARIABLES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "XAI_API_KEY",
    "ANTHROPIC_VERSION",
    "AMPLITUHEDRON_AI_PROVIDER",
    "AMPLITUHEDRON_AI_MODEL",
    "AMPLITUHEDRON_AI_WIRE",
    "AMPLITUHEDRON_AI_MAX_TOKENS",
    "AMPLITUHEDRON_AI_BASE_URL",
    "AMPLITUHEDRON_AI_API_KEY",
)
_ASSISTANT_CACHES = (
    ("amplituhedron.ai.client", "reset_client"),
    ("amplituhedron.ai.models", "clear_model_cache"),
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture(autouse=True)
def _offline_assistant(monkeypatch):
    """Hide provider keys and assistant settings of the surrounding shell, and reset the shared client."""
    for name in _ASSISTANT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    yield
    for module_name, function_name in _ASSISTANT_CACHES:
        module = sys.modules.get(module_name)
        if module is not None:
            getattr(module, function_name)()


@pytest.fixture(autouse=True)
def _private_data_dir(tmp_path_factory):
    """Give every test and doctest its own data directory for registries, caches and transcripts."""
    from amplituhedron.core.configuration import override

    with override(data_dir=tmp_path_factory.mktemp("data")):
        yield
