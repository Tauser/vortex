"""Dataset Factory v1 CLI."""

import argparse
import json
from pathlib import Path

from .ingest import acquire, sources

ROOT = Path("datasets/factory/v1")


def main():
    parser = argparse.ArgumentParser(prog="python -m electronics_ai.factory")
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("catalog")
    generate = commands.add_parser("generate")
    generate.add_argument("recipe")
    generate.add_argument("--param", action="append", default=[])
    commands.add_parser("tools")
    collect = commands.add_parser("collect")
    collect.add_argument("source")
    collect.add_argument("output", type=Path)
    collect.add_argument("--input", type=Path)
    collect.add_argument("--purpose", choices=("training", "rag"), default="training")
    build = commands.add_parser("build")
    build.add_argument("output", type=Path)
    build.add_argument("--document", type=Path, action="append", default=[])
    verify = commands.add_parser("verify")
    verify.add_argument("release", type=Path)
    args = parser.parse_args()
    registry = sources(args.root / "sources.json")
    if args.command == "catalog":
        for source in registry.values():
            print(f"{source.id}: {source.status}; training={source.permissions.training}; {source.license or 'pending review'}")
    elif args.command == "tools":
        print((args.root / "tools_catalog.json").read_text(encoding="utf-8"))
    elif args.command == "generate":
        from .engineering import evaluate
        from .pipeline import read_jsonl

        recipe = next((row for path in sorted(args.root.glob("recipes/*.jsonl"))
                       for row in read_jsonl(path) if row["id"] == args.recipe), None)
        if recipe is None:
            parser.error("Recipe not found")
        values = dict(recipe["values"])
        for item in args.param:
            key, _, value = item.partition("=")
            if key not in values or not value.strip():
                parser.error(f"Invalid override: {item}")
            values[key] = value.strip()
        result = evaluate(recipe["equation"], values, recipe["unit"])
        print(json.dumps({
            "parent_recipe": recipe["id"], "origin_group": recipe.get("family", recipe["id"]),
            "prompt": recipe["prompt"].format_map(values), "parameters": values, "formula": recipe["equation"],
            "value": float(result), "unit": recipe["unit"], "status": "review",
            "reason": "A changed variant requires an independent reference before approval.",
        }, ensure_ascii=False, indent=2))
    elif args.command == "collect":
        if args.source not in registry:
            parser.error("Source ID not found")
        print(acquire(registry[args.source], args.output, args.purpose, args.input))
    else:
        from .pipeline import build_release, validate_release

        if args.command == "build":
            report = build_release(args.root, args.output, registry, args.document)
        else:
            report = validate_release(args.release, args.root)
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
