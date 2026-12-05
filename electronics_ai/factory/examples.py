"""Typed training conversations and independent validators for pilot recipes."""

import ast
import json
import math
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from ..benchmark_data import StrictModel, file_sha
from ..benchmark_grade import resistor
from ..vision_data import Media
from .engineering import check_expected, evaluate

ORIGINAL = "original-factory-v1"


class Message(StrictModel):
    role: Literal["user", "assistant", "tool", "system"]
    content: str
    tool_calls: list[dict] | None = None


class Example(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    version: int = Field(ge=1)
    domain: str
    subdomain: str
    difficulty: Literal["basic", "intermediate", "advanced", "professional"]
    language: Literal["pt", "en"]
    task_type: Literal["calculation", "document_grounded", "tool_use", "multimodal"]
    messages: list[Message]
    expected_answer: str
    assumptions: list[str]
    sources: list[str]
    evidence: list[dict]
    license: str
    validation_method: str
    validation_result: Literal["approved", "review", "quarantine", "rejected"]
    quality: str
    origin_group: str
    tools: list[dict] = Field(default_factory=list)
    media: list[Media] = Field(default_factory=list)
    tool_failure_behavior: str | None = None
    split: Literal["train", "validation"] | None = None
    token_audit: dict | None = None
    sha256: str | None = None

    @model_validator(mode="after")
    def check_conversation(self):
        roles = [message.role for message in self.messages]
        wanted = ["user", "assistant", "tool", "assistant"] if self.task_type == "tool_use" else ["user", "assistant"]
        if roles != wanted or self.messages[-1].content != self.expected_answer:
            raise ValueError("Invalid message sequence or final answer")
        if self.task_type == "tool_use" and (
            not self.tools or not self.messages[1].tool_calls or not self.tool_failure_behavior
        ):
            raise ValueError("Tool examples require schema, a structured call and failure behavior")
        if (self.task_type == "multimodal") != bool(self.media):
            raise ValueError("Media references are required only for multimodal examples")
        return self


class FormulaArgs(StrictModel):
    formula: str = Field(max_length=200)
    values: dict[str, str] = Field(max_length=12)
    unit: str = Field(max_length=16)


class CardArgs(StrictModel):
    card: str = Field(max_length=140)


class RegistryArgs(StrictModel):
    source_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]+$")
    purpose: Literal["training", "rag", "redistribution"]


class Vector(StrictModel):
    x: int = Field(ge=0, le=0xFFFF)
    expected: int = Field(ge=0, le=0xFFFF)


class BitArgs(StrictModel):
    expression: str = Field(max_length=80)
    vectors: list[Vector] = Field(min_length=1, max_length=16)


def check_bits(args):
    tree = ast.parse(args.expression, mode="eval").body
    if sum(1 for _ in ast.walk(tree)) > 24:
        raise ValueError("Bit expression is too complex")

    def interpret(node, x):
        if isinstance(node, ast.Name) and node.id == "x":
            return x
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 0xFFFF:
            return node.value
        if isinstance(node, ast.BinOp):
            a, b = interpret(node.left, x), interpret(node.right, x)
            if isinstance(node.op, ast.BitAnd):
                return a & b
            if isinstance(node.op, ast.RShift) and b <= 16:
                return a >> b
        raise ValueError("Only x, bounded integer constants, & and >> are allowed")

    count = sum(interpret(tree, case.x) == case.expected for case in args.vectors)
    return {"status": "OK", "value": count, "unit": "cases", "total": len(args.vectors)}


TOOL_SPECS = {
    "check_bitfield": (BitArgs, "Validate a restricted integer expression against independent test vectors."),
    "evaluate_quantity": (FormulaArgs, "Evaluate a bounded formula and verify requested SI dimensions."),
    "inspect_resistor": (CardArgs, "Parse one passive SPICE resistor card without simulation."),
    "source_permission": (RegistryArgs, "Read the recorded decision for a known source and intended use."),
}


def tool_result(name, payload, registry):
    schema, _ = TOOL_SPECS[name]
    try:
        args = schema.model_validate(payload)
        if isinstance(args, FormulaArgs):
            result = evaluate(args.formula, args.values, args.unit)
            return {"status": "OK", "value": float(result), "unit": args.unit}
        if isinstance(args, CardArgs):
            part, nodes, value = resistor(args.card)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Nonpositive or nonfinite resistance")
            return {"status": "OK", "reference": part, "nodes": nodes, "value": value, "unit": "ohm"}
        if isinstance(args, BitArgs):
            return check_bits(args)
        source = registry.get(args.source_id)
        if source is None:
            return {"status": "NOT_FOUND"}
        return {"status": getattr(source.permissions, args.purpose).upper(), "source_id": source.id}
    except (ValidationError, ValueError, SyntaxError, OverflowError):
        return {"status": "INVALID_ARGUMENT"}


def kickoff(identifier, domain, language, level, kind, prompt, answer, source_ids, origin_group):
    return {
        "id": identifier, "version": 1, "domain": domain, "subdomain": identifier,
        "language": language, "difficulty": level, "task_type": kind,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "expected_answer": answer, "sources": source_ids, "origin_group": origin_group,
        "validation_result": "approved", "quality": "verified",
    }


def numerical(raw):
    parts = raw["values"]
    result = check_expected(raw["equation"], parts, raw["unit"], raw["expected"])
    prompt = raw["prompt"].format_map(parts)
    premises = ", ".join(f"{name} = {value}" for name, value in parts.items())
    suffix = f" {raw['unit']}" if raw["unit"] else ""
    if raw["lang"] == "pt":
        answer = f"Com {premises}, {raw['equation']} resulta em {result}{suffix}. Hipótese: {raw['assumption']}"
    else:
        answer = f"Using {premises}, {raw['equation']} gives {result}{suffix}. Assumption: {raw['assumption']}"
    row = kickoff(raw["id"], raw["domain"], raw["lang"], raw["level"], "calculation", prompt, answer,
                  [ORIGINAL], raw.get("family", raw["id"]))
    return dict(row, assumptions=[raw["assumption"]], license="Autoral; uso interno",
                validation_method="independent-number-and-SI-dimensions",
                evidence=[{"golden": raw["expected"], "formula": raw["equation"], "inputs": parts, "computed": result,
                           "unit": raw["unit"], "reference_relative_tolerance": 0.001}])


def documentary(raw, documents, registry):
    source = registry[raw["source"]]
    source.authorize("training")
    data = documents.get(source.id)
    if data is None:
        raise LookupError("Licensed source has not been acquired")
    block = next((b for b in data["blocks"] if b["section"] == raw["section"]
                  and raw["marker"].casefold() in b.get("text", "").casefold() and b["kind"] == "p"), None)
    if block is None:
        raise LookupError("Review: the source section or evidence marker changed")
    answer = f"{raw['answer']} [KiCad Documentation Contributors, KiCad PCB Editor 9, {raw['section']}, {source.url}, CC BY 3.0. Paraphrase.]"
    row = kickoff(raw["id"], "pcb", raw["lang"], "intermediate", "document_grounded", raw["prompt"], answer,
                  [source.id], f"source:{source.id}")
    return dict(row, assumptions=["KiCad 9.0.9, manual revision 152cd19e"], license=source.license,
                validation_method="licensed-document-section-and-reviewed-paraphrase",
                evidence=[{"source": source.id, "section": raw["section"], "marker": raw["marker"],
                           "source_sha256": source.sha256}])


def tool_example(raw, registry):
    name, args = raw["name"], raw["args"]
    result = tool_result(name, args, registry)
    expected = raw["expected"]
    if result["status"] == "OK":
        if not math.isclose(float(result["value"]), float(expected), rel_tol=0.001, abs_tol=1e-12):
            raise ValueError("Independent tool result differs from the reference")
        conclusion = f"{expected} {result['unit']}."
    elif result["status"] != expected:
        raise ValueError("Tool status differs from the reference")
    else:
        conclusion = f"{expected}."
    schema, description = TOOL_SPECS[name]
    row = kickoff(raw["id"], "tools", raw["lang"], "intermediate", "tool_use", raw["prompt"],
                  f"{conclusion} {raw['rationale']}", [ORIGINAL], raw.get("family", raw["id"]))
    row["messages"][1:1] = [
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]},
        {"role": "tool", "content": json.dumps(result, ensure_ascii=False, sort_keys=True)},
    ]
    return dict(row, assumptions=["Deterministic local tool; all arguments are explicit"], license="Autoral; uso interno",
                validation_method="schema-and-deterministic-tool-execution",
                evidence=[{"tool": name, "arguments": args, "result": result}],
                tool_failure_behavior="Report the tool status; request corrected inputs when required.",
                tools=[{"type": "function", "function": {"name": name, "description": description,
                                                          "parameters": schema.model_json_schema()}}])


def documents_by_source(paths, registry):
    documents = {}
    for path in paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        source = registry[doc["source_id"]]
        source.authorize("training")
        raw_hash = file_sha(path.parent / f"raw.{source.kind}")
        if not source.sha256 or doc["source_sha256"] != source.sha256 or raw_hash != source.sha256:
            raise ValueError(f"Document evidence does not match pinned acquisition: {source.id}")
        if doc["purpose"] != "training" or doc["version"] != source.version or doc["license"] != source.license:
            raise ValueError(f"Document evidence does not match permission scope: {source.id}")
        if source.id in documents:
            raise ValueError(f"Duplicate acquired source: {source.id}")
        documents[source.id] = doc
    return documents
