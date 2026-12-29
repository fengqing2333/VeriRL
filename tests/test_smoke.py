from verirl import __version__
from verirl.cli import build_parser, main


def test_version_string() -> None:
    assert __version__ == "0.1.0.dev0"


def test_cli_help_path_returns_zero() -> None:
    parser = build_parser()
    assert parser.prog == "verirl"
    assert main([]) == 0
