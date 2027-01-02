from verirl import __version__
from verirl.cli import build_parser, main


def test_version_string() -> None:
    assert __version__ == "5.3.0"


def test_cli_help_path_and_subcommands() -> None:
    parser = build_parser()
    assert parser.prog == "verirl"
    assert main([]) == 0
    for cmd in (
        "diagnose",
        "convert",
        "eval",
        "train",
        "compare",
        "audit-advantages",
        "visualize",
        "stream",
        "plugins",
    ):
        if cmd == "train":
            args = ["train", "--config", "cfg.yaml"]
        elif cmd == "convert":
            args = ["convert", "in.jsonl", "--adapter", "trl", "--out", "out.jsonl"]
        elif cmd == "eval":
            args = ["eval", "preds.jsonl", "--tasks", "tasks.jsonl"]
        elif cmd == "plugins":
            args = ["plugins"]
        elif cmd == "visualize":
            args = ["visualize", "sample.jsonl", "--out", "report.html"]
        elif cmd == "stream":
            args = ["stream", "sample.jsonl", "--out", "report.html"]
        else:
            args = [cmd, "sample.jsonl"]
        parsed = parser.parse_args(args)
        assert parsed.command == cmd
