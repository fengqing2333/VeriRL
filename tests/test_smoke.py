from verirl import __version__
from verirl.cli import build_parser, main


def test_version_string() -> None:
    assert __version__ == "0.1.0"


def test_cli_help_path_and_subcommands() -> None:
    parser = build_parser()
    assert parser.prog == "verirl"
    assert main([]) == 0
    for cmd in ("diagnose", "convert", "train", "compare"):
        parsed = parser.parse_args(
            ["train", "--config", "cfg.yaml"]
            if cmd == "train"
            else ["convert", "in.jsonl", "--adapter", "trl", "--out", "out.jsonl"]
            if cmd == "convert"
            else [cmd, "sample.jsonl"]
        )
        assert parsed.command == cmd
