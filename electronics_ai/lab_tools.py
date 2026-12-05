"""Deterministic electronic calculations and a bounded virtual bench."""

import json
import math
import re
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from .benchmark_data import StrictModel

Positive = Annotated[float, Field(gt=0, le=1e9)]
Voltage = Annotated[float, Field(ge=-1e5, le=1e5)]


class Current(StrictModel):
    voltage_v: Voltage
    resistance_ohm: Positive


class Parallel(StrictModel):
    r1_ohm: Positive
    r2_ohm: Positive


class TimeConstant(StrictModel):
    resistance_ohm: Positive
    capacitance_f: Positive


class Divider(StrictModel):
    input_v: Voltage
    upper_ohm: Positive
    lower_ohm: Positive


class Fixture(StrictModel):
    channel: str = Field(pattern=r"^[a-z][a-z0-9_]{0,23}$")


TOOLS = {
    "resistor_current": (Current, "Compute signed resistor current, in amperes.",
                         lambda p: (p.voltage_v / p.resistance_ohm, "A")),
    "parallel_pair": (Parallel, "Equivalent resistance of two positive parallel resistors, in ohms.",
                      lambda p: (p.r1_ohm * p.r2_ohm / (p.r1_ohm + p.r2_ohm), "ohm")),
    "rc_time": (TimeConstant, "RC time constant, in seconds; supply capacitance in farads.",
                lambda p: (p.resistance_ohm * p.capacitance_f, "s")),
    "divider_output": (Divider, "Unloaded divider output, in volts, measured across lower_ohm.",
                       lambda p: (p.input_v * p.lower_ohm / (p.upper_ohm + p.lower_ohm), "V")),
    "bench_read": (Fixture, "Read a named channel from the current virtual electronics bench.",
                   None),
}


def specifications(names):
    result = []
    for name in names:
        schema, description, _ = TOOLS[name]
        parameters = schema.model_json_schema()
        parameters.pop("title", None)
        for prop in parameters["properties"].values():
            prop.pop("title", None)
        result.append({"type": "function", "function": {
            "name": name, "description": description, "parameters": parameters,
        }})
    return result


def dispatch(name, arguments, allowed, fixture):
    if name not in TOOLS:
        return {"status": "UNKNOWN_TOOL"}
    if name not in allowed:
        return {"status": "DENIED"}
    schema, _, compute = TOOLS[name]
    try:
        data = schema.model_validate(arguments)
    except ValidationError:
        return {"status": "INVALID_ARGUMENT"}
    if compute is None:
        result = fixture.get(data.channel)
        return dict(result) if result is not None else {"status": "NOT_FOUND"}
    value, unit = compute(data)
    if not math.isfinite(value):
        return {"status": "INVALID_ARGUMENT"}
    return {"status": "OK", "value": value, "unit": unit}


FUNCTION = re.compile(r"<tool_call>\s*<function=([a-z][a-z0-9_]*)>\s*(.*?)\s*</function>\s*</tool_call>\s*$", re.S)
PARAMETER = re.compile(r"<parameter=([a-z][a-z0-9_]*)>\s*(.*?)\s*</parameter>\s*", re.S)


def reject_nonfinite(value):
    raise ValueError(f"Non-finite JSON literal: {value}")


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        reject_nonfinite(value)
    return result


def parse_call(text):
    """Parse one Qwen tool call, preserving supplied types and rejecting duplicates."""
    if "<tool_call" not in text and "<function=" not in text:
        return None
    match = FUNCTION.search(text)
    if not match or text.count("<tool_call>") != 1:
        raise ValueError("invalid tool envelope")
    name, body = match.groups()
    arguments = {}
    position = 0
    for parameter in PARAMETER.finditer(body):
        if body[position:parameter.start()].strip():
            raise ValueError("unrecognized parameter content")
        key, raw = parameter.groups()
        if key in arguments or len(raw) > 128 or "<" in raw:
            raise ValueError("ambiguous parameter")
        if name in TOOLS and TOOLS[name][0].model_fields.get(key) and key == "channel":
            value = json.loads(raw) if raw.startswith('"') else raw
        else:
            try:
                value = json.loads(raw, parse_constant=reject_nonfinite, parse_float=finite_float)
            except ValueError:
                value = raw
        arguments[key] = value
        position = parameter.end()
    if body[position:].strip():
        raise ValueError("invalid parameter content")
    return name, arguments
