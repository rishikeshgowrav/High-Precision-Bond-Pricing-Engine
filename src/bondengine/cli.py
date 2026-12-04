"""Command line: ``bondengine run | bench | demo | serve``."""
import argparse
import json
import sys
from pathlib import Path

from . import bench, pipeline
from .conventions.calendar import data_dir
from .errors import BondEngineError


def _run(args) -> None:
    result = pipeline.run(Path(args.data), Path(args.out))
    print(pipeline.report(result).split("## Government")[0].strip())
    print(f"\nWrote {args.out}/prices.csv, rejections.csv, report.md")


def _bench(args) -> None:
    results = bench.run(unique=args.unique, tiles=args.tiles)
    text = json.dumps(results, indent=2)
    print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(text + "\n", encoding="utf-8")


def _demo(args) -> None:
    print("=== 1/3 End-to-end valuation of the sample data ===", flush=True)
    _run(args)
    first = pipeline.run(Path(args.data)).output_sha256
    second = pipeline.run(Path(args.data)).output_sha256
    if first != second:
        sys.exit("determinism check FAILED")
    print(f"\n=== 2/3 Determinism: two further runs produced identical hashes ===\n{first}")
    print("\n=== 3/3 Benchmark ===", flush=True)
    _bench(args)


def _serve(args) -> None:
    import uvicorn

    uvicorn.run("bondengine.api.server:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bondengine")
    parser.add_argument("command", choices=("run", "bench", "demo", "serve"))
    parser.add_argument("--data", default=str(data_dir()))
    parser.add_argument("--out", default="out")
    parser.add_argument("--unique", type=int, default=4000, help="benchmark: distinct bonds")
    parser.add_argument("--tiles", type=int, default=50, help="benchmark: book replication factor")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        {"run": _run, "bench": _bench, "demo": _demo, "serve": _serve}[args.command](args)
    except BondEngineError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
