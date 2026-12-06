"""CLI offline para congelar, executar e comparar o ElectroBench."""

import argparse
import json
import re
import tomllib
from pathlib import Path

from .benchmark_data import DEFAULT, freeze, verified
from .benchmark_report import compare, summarize
from .benchmark_run import run


def selectors(parser):
    parser.add_argument("--split", choices=["development", "evaluation"], default="evaluation")
    parser.add_argument("--domain", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reviews", type=Path)


def main():
    parser = argparse.ArgumentParser(prog="python -m electronics_ai.benchmark")
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    parser.add_argument("--config", type=Path, default=Path("configs/electrobench.toml"))
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze", help="Congelar um conjunto novo e validar seu manifesto")
    commands.add_parser("validate", help="Validar um conjunto congelado")
    evaluate = commands.add_parser("run", help="Executar ou retomar inferência local")
    evaluate.add_argument("model")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--adapter", type=Path)
    selectors(evaluate)
    report = commands.add_parser("report", help="Gerar relatórios a partir das respostas locais")
    report.add_argument("output", type=Path)
    selectors(report)
    match = commands.add_parser("compare", help="Comparar resultados nas mesmas questões pontuadas")
    match.add_argument("left", type=Path)
    match.add_argument("right", type=Path)
    match.add_argument("output", type=Path)
    args = parser.parse_args()

    if args.action == "compare":
        result = compare(args.left, args.right, args.output)
    else:
        if args.action == "freeze":
            freeze(args.dataset)
        questions, manifest = verified(args.dataset)
        if args.action in ("freeze", "validate"):
            result = {"verified": len(questions), "manifest_sha256": manifest}
        else:
            selection = [q for q in questions if q["split"] == args.split
                         and (not args.domain or q["domain"] in args.domain)]
            if args.limit is not None and args.limit <= 0:
                parser.error("--limit deve ser positivo")
            selection = selection[:args.limit]
            if not selection:
                parser.error("A seleção não contém questões verificadas")
            if args.action == "run":
                with args.config.open("rb") as file:
                    config = tomllib.load(file)
                model = config["models"].get(args.model)
                generation = config["generation"]
                if not model or not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
                    parser.error("Informe modelo com revisão imutável")
                if generation["batch_size"] != 1 or not 1 <= generation["max_new_tokens"] < generation["context"]:
                    parser.error("A configuração exige batch 1 e orçamento de geração compatível com o contexto")
                results = run(args, selection, manifest, model, generation)
            else:
                metadata = json.loads((args.output / "metadata.json").read_text(encoding="utf-8"))
                if metadata["benchmark_sha256"] != manifest or metadata["split"] != args.split:
                    parser.error("Manifesto ou split divergente da execução")
                results = {}
                for line in (args.output / "answers.jsonl").read_text(encoding="utf-8").splitlines():
                    answer = json.loads(line)
                    results[answer["id"]] = answer
            result = summarize(args.output, selection, results, args.reviews)["overall"]
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
