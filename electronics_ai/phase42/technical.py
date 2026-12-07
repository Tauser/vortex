"""Technical-correctness scoring, kept separate from the frozen output-contract rubric.

The frozen graders (``benchmark_grade.grade`` and the agent ``final_value`` check)
measure the output contract: exact format plus correct content. This module asks a
narrower question: does the final answer state the right technical result anywhere,
regardless of extra prose, missing units or punctuation? Reasoning text is never read.
A response that commits to several different results is not credited.
"""

import math
import re
import unicodedata

from ..benchmark_grade import NUMBER, answer_text, quantity

CANDIDATE = re.compile(rf"(?<![\w.,])({NUMBER})\s*([a-zA-ZΩµμ°%/^²]+(?:/[a-zA-Z]+)?)?")
CHOICE = re.compile(r"(?<![A-Za-z])\(?([A-D])(?:\)|\.|:|\*\*|\b)(?![A-Za-z])")
MODES = {"open": ("aberto", "aberta", "open", "opened"),
         "short": ("em curto", "curto", "curto-circuito", "shorted", "short", "short-circuited")}


FINAL_LINE = re.compile(r"^\W*(?:final answer|resposta final)\s*:\s*(.+)$", re.I | re.M)


def final_text(raw):
    """Visible answer; when the model ends with an explicit 'Final answer:' line, only that line counts."""
    text = re.sub(r"<think>.*?(?:</think>|$)", "", raw, flags=re.S).strip()
    lines = FINAL_LINE.findall(text)
    return lines[-1].strip().strip("*").strip() if lines else text


def quantities(text):
    """All parseable quantities, in order, as (SI value, dimension, value as written)."""
    found = []
    for match in CANDIDATE.finditer(text.replace(" ", " ").replace("\xa0", " ")):
        number, unit = match.group(1), (match.group(2) or "")
        for candidate in (f"{number} {unit}".strip(), number):
            try:
                value, dimension = quantity(candidate)
            except ValueError:
                continue
            written = float(number.replace(",", ".").replace("−", "-"))
            found.append((value, dimension if candidate != number else None, written))
            break
    return found


def numeric_ok(question, text):
    wanted, basis = quantity(question["reference"])
    shown = float(re.match(NUMBER, question["reference"].strip())[0].replace(",", "."))
    tolerance = question["tolerance"] or {"absolute": 0, "relative": 0}

    def close(value, target):
        if basis == "scalar" and float(target).is_integer() and not tolerance["relative"]:
            return value == target
        return abs(value - target) <= max(tolerance["absolute"], abs(target) * tolerance["relative"])

    verdicts = []
    for value, dimension, written in quantities(text):
        if dimension == basis:
            verdicts.append(close(value, wanted))
        elif dimension is None:  # unit omitted: accept the value in SI or in the reference's own prefix
            verdicts.append(close(written, wanted) or close(written, shown))
    # The last stated result decides; earlier intermediate values are allowed.
    return bool(verdicts) and verdicts[-1]


def choice_ok(question, text):
    labeled = re.findall(r"(?i)(?:answer|resposta|alternativa|option|opção)\W{0,3}\(?([A-D])\b", text)
    letters = labeled or [m for m in CHOICE.findall(text)]
    return bool(letters) and len(set(letters)) == 1 and letters[0] == question["reference"]


def fault_ok(question, text):
    component, *mode_words = question["reference"].split(" ", 1)
    wanted = "short" if mode_words and mode_words[0].casefold() in ("em curto", "shorted") else "open"
    folded = unicodedata.normalize("NFKC", text).casefold()
    named = set(re.findall(r"\b([rvi]\d+)\b", folded))
    mentioned = {key for key, words in MODES.items() if any(re.search(rf"\b{re.escape(w)}\b", folded) for w in words)}
    return named == {component.casefold()} and mentioned == {wanted}


def technical(question, raw):
    """True when the final answer carries the right result, irrespective of format."""
    text = final_text(raw)
    if not text:
        return False
    kind = question["evaluator"]
    try:
        if kind == "numeric":
            return numeric_ok(question, text) or numeric_ok(question, answer_text(raw))
        if kind == "choice":
            return choice_ok(question, text)
        if kind == "exact" and re.fullmatch(r"\S+ (?:aberto|em curto|open|shorted)", question["reference"]):
            return fault_ok(question, text)
    except ValueError:
        return False
    from ..benchmark_grade import grade

    return grade(question, raw)["status"] == "correct"


def agent_final_ok(expected, raw):
    """Final result present in the closing turn, with or without the ``Final:`` contract."""
    text = final_text(raw or "")
    if isinstance(expected, str):
        tokens = set(re.findall(r"[A-Z_]{3,}", text))
        return expected in tokens and len(tokens & {"OK", "DENIED", "NOT_FOUND", "INVALID_ARGUMENT", "UNKNOWN_TOOL"}) <= 1
    found = quantities(text)
    if not found:
        return False
    value, _, written = found[-1]  # the last stated result decides
    return any(math.isclose(v, expected, rel_tol=0.005, abs_tol=1e-12) for v in (value, written))
