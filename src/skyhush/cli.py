"""Command line entry point. Heavy imports stay inside the commands that need them."""

import argparse
import json
import os
from pathlib import Path

DEFAULT_MODEL = Path("models/synthetic/model.onnx")


def _synth(args: argparse.Namespace) -> None:
    from skyhush.synthset import build_synthetic

    rows = build_synthetic(
        args.out,
        drones=args.drones,
        others=args.others,
        seconds=args.seconds,
        seed=args.seed,
        workers=args.workers,
    )
    print(f"{len(rows)} synthetic recordings, manifest at {args.out / 'manifest.jsonl'}")


def _fetch(args: argparse.Namespace) -> None:
    from skyhush.data.fetch import catalogue, describe, extract, fetch

    known = catalogue()
    names: list[str] = args.names or sorted(known)
    if unknown := set(names) - set(known):
        raise SystemExit(f"unknown dataset: {', '.join(sorted(unknown))}")
    for name in names:
        print(describe(name, known[name]))
    if not args.yes:
        print("\nNothing was downloaded. Add --yes to download the datasets listed above.")
        return

    import httpx

    with httpx.Client(timeout=60, headers={"User-Agent": "skyhush-fetch"}) as client:
        for name in names:
            print(name)
            target = args.out / name
            fetch(known[name], target, client)
            for remote in known[name].files:
                if remote.path.endswith(".zip"):
                    extract(target / remote.path, target / "extracted")


def _prepare(args: argparse.Namespace) -> None:
    from skyhush.data.prepare import prepare, summary

    print(summary(prepare(args.raw, args.out)))


def _train(args: argparse.Namespace) -> None:
    from skyhush.training import TrainConfig, train

    config = TrainConfig(
        seed=args.seed,
        steps=args.steps,
        eval_every=max(1, min(100, args.steps // 4)),
        val_windows=args.val_windows,
        baseline_windows=args.baseline_windows,
        threads=args.threads,
    )
    card = train(args.manifest, args.out, config)
    print(f"{card.name}, trained on {card.trained_on}, saved to {args.out}")


def _evaluate(args: argparse.Namespace) -> None:
    from skyhush.evaluate import evaluate
    from skyhush.report import report

    evaluate(args.manifest, args.run, split=args.split)
    print(report(args.run, args.split, args.figure or args.run / f"metrics-{args.split}.png"))


def _bench(args: argparse.Namespace) -> None:
    from skyhush.bench import bench

    print(json.dumps(bench(args.model, rounds=args.rounds), indent=2))


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from skyhush.detector import ModelCard
    from skyhush.service.app import create_app, parse_node_tokens

    text = os.environ.get("SKYHUSH_NODE_TOKENS")
    try:
        tokens = None if text is None else parse_node_tokens(text)
    except ValueError as error:
        raise SystemExit(f"SKYHUSH_NODE_TOKENS {error}") from error
    app = create_app(ModelCard.load(args.model), node_tokens=tokens, dashboard=args.dashboard)
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=2)


def _demo(args: argparse.Namespace) -> None:
    import asyncio
    import contextlib

    from skyhush.demo import run_demo

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(
            run_demo(
                args.model,
                host=args.host,
                port=args.port,
                dashboard=args.dashboard,
                seconds=args.seconds,
            )
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skyhush", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("synth", help="write a synthetic dataset and its manifest")
    p.add_argument("--out", type=Path, default=Path("data/synthetic"))
    p.add_argument("--drones", type=int, default=100, help="drone recordings")
    p.add_argument("--others", type=int, default=150, help="recordings per other category")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run_command=_synth)

    p = commands.add_parser("fetch", help="list or download the public datasets")
    p.add_argument("names", nargs="*", help="default: all")
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--yes", action="store_true", help="really download")
    p.set_defaults(run_command=_fetch)

    p = commands.add_parser("prepare", help="turn the downloaded datasets into one manifest")
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/field"))
    p.set_defaults(run_command=_prepare)

    p = commands.add_parser("train", help="train the baseline and the CNN, export ONNX")
    p.add_argument("--manifest", type=Path, default=Path("data/synthetic/manifest.jsonl"))
    p.add_argument("--out", type=Path, default=Path("runs/synthetic"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--val-windows", type=int, default=1500)
    p.add_argument("--baseline-windows", type=int, default=6000)
    p.add_argument("--threads", type=int, default=6)
    p.set_defaults(run_command=_train)

    p = commands.add_parser("evaluate", help="measure a run on a held-out split")
    p.add_argument("--manifest", type=Path, default=Path("data/synthetic/manifest.jsonl"))
    p.add_argument("--run", type=Path, default=Path("runs/synthetic"))
    p.add_argument("--split", choices=["test", "external"], default="test")
    p.add_argument("--figure", type=Path)
    p.set_defaults(run_command=_evaluate)

    p = commands.add_parser("bench", help="CPU latency of the exported model")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--rounds", type=int, default=1000)
    p.set_defaults(run_command=_bench)

    for name, command, text in (
        ("serve", _serve, "run the alert service only"),
        ("demo", _demo, "service, dashboard and six simulated nodes in one process"),
    ):
        p = commands.add_parser(name, help=text)
        p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8090)
        p.add_argument("--dashboard", type=Path, default=Path("web/dist"))
        if name == "demo":
            p.add_argument("--seconds", type=float, help="stop after this long")
        p.set_defaults(run_command=command)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.run_command(args)
