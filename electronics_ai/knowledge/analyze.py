"""Language, technical domain, document type, quality control and near-duplicate signatures."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

DOMAINS = {
    "power": r"buck|boost|ldo|regulator|dc[/-]dc|converter|mosfet|gate driver|pfc|flyback|inductor current|"
             r"power stage|duty cycle|switching frequency|efficiency|battery charg|power supply|fonte chaveada",
    "analog": r"op[- ]?amp|operational amplifier|amplifier|comparator|gain|bandwidth|noise|filter|voltage reference|"
              r"instrumentation|feedback|bode|phase margin|amplificador",
    "data_conversion": r"\badc\b|\bdac\b|sampling|quantization|sigma[- ]delta|\bsar\b|resolution|\benob\b|"
                       r"analog[- ]to[- ]digital|digital[- ]to[- ]analog",
    "embedded": r"microcontroller|firmware|register|gpio|uart|\bspi\b|i2c|\bdma\b|interrupt|bootloader|flash memory|"
                r"peripheral|clock tree|low[- ]power mode|\bmcu\b|cortex|risc-v",
    "wireless_rf": r"\brf\b|antenna|wi-?fi|bluetooth|impedance matching|\bs-parameter|smith chart|transceiver|"
                   r"\blna\b|\bdbm\b|radio",
    "emc_protection": r"\bemi\b|\bemc\b|\besd\b|\btvs\b|surge|transient|shielding|common[- ]mode|conducted emission|"
                      r"radiated emission",
    "pcb_layout": r"pcb|layout|routing|stack-?up|footprint|via|ground plane|trace width|copper|land pattern|gerber|drc",
    "sensors": r"sensor|thermistor|thermocouple|hall effect|accelerometer|photodiode|strain gauge|\brtd\b",
    "motor_control": r"motor|bldc|stepper|h-bridge|commutation|\bfoc\b|encoder|servo",
    "passives_magnetics": r"capacitor|ceramic|mlcc|ferrite|inductor|transformer|resistor|dielectric|esr|derating",
    "thermal": r"thermal resistance|junction temperature|heat sink|θja|theta ?ja|thermal pad|power dissipation",
    "interfaces": r"\busb\b|ethernet|\bcan\b bus|rs-?485|lvds|pcie|hdmi|mipi|\bphy\b|signal integrity",
    "fundamentals": r"ohm's law|kirchhoff|electric field|magnetic field|capacitance|inductance|maxwell|charge|"
                    r"current density|potential difference|circuit analysis|phasor|thévenin|thevenin|norton",
    "eda_tools": r"kicad|altium|schematic editor|symbol editor|footprint editor|netlist|eeschema|pcbnew|"
                 r"design rule|library manager|spice model|simulation",
}
DOMAIN_RE = {k: re.compile(v, re.I) for k, v in DOMAINS.items()}

TYPE_HINTS = [
    ("datasheet", r"absolute maximum ratings|electrical characteristics|pin (?:configuration|description)s?|"
                  r"ordering information|recommended operating conditions"),
    ("reference_design", r"reference design|\btida-?\d|design files|bill of materials|test results"),
    ("application_note", r"application (?:report|note)|\bapp note\b|\ban-?\d{3,}"),
    ("design_guide", r"design guide|design guidelines|layout guidelines|hardware design"),
    ("manual", r"user'?s? (?:guide|manual)|reference manual|technical reference|programming guide"),
    ("book", r"\bchapter \d+|table of contents|preface|index\b"),
    ("course_material", r"lecture|problem set|homework|course|syllabus|recitation"),
    ("eda_documentation", r"kicad|altium designer|eeschema|pcbnew|schematic editor"),
]
TYPE_RE = [(k, re.compile(v, re.I)) for k, v in TYPE_HINTS]

STOP = {
    "en": {"the", "and", "of", "to", "is", "in", "for", "with", "that", "this", "are", "be", "as", "on"},
    "pt": {"de", "que", "e", "do", "da", "em", "para", "com", "não", "uma", "os", "no", "se", "na"},
    "es": {"el", "la", "de", "que", "y", "en", "los", "del", "se", "las", "por", "un", "para"},
    "de": {"der", "die", "und", "das", "ist", "mit", "den", "von", "zu", "für", "nicht", "ein"},
    "fr": {"le", "la", "les", "des", "et", "est", "une", "dans", "pour", "pas", "sur", "avec", "du"},
    "it": {"il", "di", "che", "è", "per", "una", "sono", "della", "nel", "con", "non", "gli", "le"},
    "pl": {"i", "w", "się", "na", "nie", "jest", "do", "że", "z", "jak", "dla", "oraz", "to"},
}


def language(text):
    sample = text[:40000]
    cjk = len(re.findall(r"[぀-ヿ一-鿿가-힯]", sample))
    if cjk > 0.2 * max(1, len(re.findall(r"\S", sample))):
        if re.search(r"[぀-ヿ]", sample):
            return "ja"
        if re.search(r"[가-힯]", sample):
            return "ko"
        return "zh"
    if len(re.findall(r"[\u0400-\u04ff]", sample)) > 0.2 * max(1, len(re.findall(r"[^\W\d_]", sample))):
        return "ru"
    words = Counter(w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+", sample))
    scores = {lang: sum(words[w] for w in stop) for lang, stop in STOP.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 20 else "unknown"


def domains(text, title=""):
    sample = (title + " ") * 5 + text[:120000]
    words = max(1, len(sample.split()))
    scores = {k: len(r.findall(sample)) * 1000 / words for k, r in DOMAIN_RE.items()}
    ranked = sorted(((round(v, 3), k) for k, v in scores.items() if v > 0), reverse=True)
    primary = ranked[0][1] if ranked else "unclassified"
    return primary, {k: v for v, k in ranked[:5]}


def doc_type(text, title, hint=None, pages=0, source_kinds=()):
    head = title + "\n" + text[:15000]
    scores = Counter()
    for kind, pattern in TYPE_RE:
        scores[kind] += len(pattern.findall(head))
    if hint:
        scores[hint] += 6  # the catalog knows what it links to; text cues only override with strong evidence
    if pages >= 150:
        scores["book"] += 2
    for kind in source_kinds:
        scores[kind] += 1
    kind, score = scores.most_common(1)[0] if scores else ("article", 0)
    return kind if score else (hint or (source_kinds[0] if source_kinds else "article"))


def quality(result):
    pages = result["pages"]
    text = "\n".join(p["text"] for p in pages)
    chars = len(text)
    visible = re.findall(r"\S", text)
    bad = text.count("�") + result["errors"]["unmapped_glyphs"]
    letters = len(re.findall(r"[^\W\d_]", text))
    empty = sum(1 for p in pages if p["chars"] < 40)
    words = re.findall(r"[^\W\d_]{2,}", text)
    long_words = sum(1 for w in words if len(w) > 25)
    metrics = {
        "chars": chars, "pages": len(pages), "chars_per_page": round(chars / max(1, len(pages)), 1),
        "replacement_ratio": round(bad / max(1, len(visible)), 5),
        "letter_ratio": round(letters / max(1, len(visible)), 4),
        "empty_page_ratio": round(empty / max(1, len(pages)), 4),
        "long_word_ratio": round(long_words / max(1, len(words)), 5),
        "pages_failed": result["errors"]["pages_failed"],
        "tables": len(result["tables"]), "formulas": len(result["formulas"]), "figures": len(result["figures"]),
    }
    flags = []
    if chars < 800:
        flags.append("too-little-text")
    if metrics["replacement_ratio"] > 0.02:
        flags.append("unmapped-glyphs")
    if metrics["letter_ratio"] < 0.45:
        flags.append("low-letter-ratio")
    if result["format"] == "pdf" and metrics["empty_page_ratio"] > 0.5:
        flags.append("needs-ocr")
    if metrics["long_word_ratio"] > 0.02:
        flags.append("merged-words")
    if metrics["pages_failed"] > 0.1 * max(1, len(pages)):
        flags.append("page-parse-failures")
    if result.get("ocr"):  # text recovered by OCR: keep its confidence so consumers can weight or skip it
        metrics["ocr_pages"], metrics["ocr_confidence"] = result["ocr"]["pages"], result["ocr"]["mean_confidence"]
        if result["ocr"]["mean_confidence"] < 60:
            flags.append("low-ocr-confidence")
    score = 1.0
    for flag in flags:
        score -= {"too-little-text": 0.6, "unmapped-glyphs": 0.4, "low-letter-ratio": 0.3, "needs-ocr": 0.5,
                  "merged-words": 0.2, "page-parse-failures": 0.3, "low-ocr-confidence": 0.3}[flag]
    metrics["score"] = round(max(0.0, score), 2)
    metrics["flags"] = flags
    metrics["passed"] = metrics["score"] >= 0.6 and "too-little-text" not in flags and "needs-ocr" not in flags
    return metrics


def normalized_text(text):
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def simhash(text, shingle=5, limit=400000):
    words = normalized_text(text[:limit]).split()
    if len(words) < shingle:
        words = words + [""] * (shingle - len(words))
    vector = [0] * 64
    for i in range(0, max(1, len(words) - shingle + 1)):
        h = int.from_bytes(hashlib.blake2b(" ".join(words[i:i + shingle]).encode(), digest_size=8).digest(), "big")
        for bit in range(64):
            vector[bit] += 1 if h >> bit & 1 else -1
    return sum(1 << bit for bit in range(64) if vector[bit] > 0)


def bands(value, n=4):
    """Split a 64-bit simhash into n bands for candidate lookup (pigeonhole: ≤ n-1 differing bits share a band)."""
    width = 64 // n
    return [(i, (value >> (i * width)) & ((1 << width) - 1)) for i in range(n)]


def hamming(a, b):
    return bin(a ^ b).count("1")
