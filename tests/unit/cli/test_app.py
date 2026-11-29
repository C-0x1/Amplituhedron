import amplituhedron
from amplituhedron.cli.app import build_parser, main


def test_version_and_help(capsys):
    assert main([]) == 0
    assert "usage: amplituhedron" in capsys.readouterr().out
    assert amplituhedron.__version__


def test_commands_discovered():
    parser = build_parser()
    assert "features" in parser.format_help()


def test_lazy_namespace():
    assert callable(amplituhedron.core.load_catalog)
    assert "core" in dir(amplituhedron)
