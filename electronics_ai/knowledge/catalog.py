"""Source catalog and per-purpose permission policy of the Knowledge Pipeline.

Permissions are decided per source, per purpose and (optionally) per document version.
The default is never "allowed": a purpose is allowed only when the catalog records an
explicit open license for the source or a human decision in ``decisions.json``. Evidence
found inside a document can only restrict permissions further, never widen them, except
an explicit open license supplied by the publisher's own metadata (e.g. the OpenStax API)
on sources whose policy says ``"document_license": "trusted-metadata"``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

CATALOG = Path("datasets/knowledge/sources.json")
DECISIONS = Path("datasets/knowledge/decisions.json")
PURPOSES = ("store", "rag", "cpt", "sft", "multimodal", "redistribute")
LEVELS = ("denied", "review", "allowed")  # ordered from most to least restrictive
KINDS = ("application_note", "reference_design", "datasheet", "design_guide", "manual", "book",
         "course_material", "hardware_project", "eda_documentation", "spice_model", "article", "component_library")

OPEN_LICENSES = {
    # purpose permissions implied by a verified license, before any human decision
    "CC-BY-4.0": {"store": "allowed", "rag": "allowed", "cpt": "allowed", "sft": "allowed", "multimodal": "review",
                  "redistribute": "review"},
    "CC-BY-1.0": {"store": "allowed", "rag": "allowed", "cpt": "allowed", "sft": "allowed", "multimodal": "review",
                  "redistribute": "review"},
    "CC-BY-3.0": {"store": "allowed", "rag": "allowed", "cpt": "allowed", "sft": "allowed", "multimodal": "review",
                  "redistribute": "review"},
    "CC-BY-SA-4.0": {"store": "allowed", "rag": "allowed", "cpt": "review", "sft": "review", "multimodal": "review",
                     "redistribute": "review"},
    "CC-BY-NC-SA-4.0": {"store": "allowed", "rag": "allowed", "cpt": "review", "sft": "review", "multimodal": "review",
                        "redistribute": "denied"},
    "Apache-2.0": {"store": "allowed", "rag": "allowed", "cpt": "allowed", "sft": "allowed", "multimodal": "review",
                   "redistribute": "review"},
    "GPL-3.0-or-later OR CC-BY-3.0": {"store": "allowed", "rag": "allowed", "cpt": "allowed", "sft": "allowed",
                                      "multimodal": "review", "redistribute": "review"},
}
_SA = {"store": "allowed", "rag": "allowed", "cpt": "review", "sft": "review", "multimodal": "review", "redistribute": "review"}
_PERMISSIVE = {"store": "allowed", "rag": "allowed", "cpt": "allowed", "sft": "allowed", "multimodal": "review",
               "redistribute": "review"}
OPEN_LICENSES.update({
    "CC-BY-SA-3.0": dict(_SA), "CC-BY-NC-4.0": {**_SA, "redistribute": "denied"},
    "GPL-2.0-or-later": dict(_SA), "GPL-3.0-or-later": dict(_SA), "CERN-OHL-S-2.0": dict(_SA), "CERN-OHL-W-2.0": dict(_SA),
    "CERN-OHL-P-2.0": dict(_PERMISSIVE), "MIT": dict(_PERMISSIVE), "BSD-3-Clause": dict(_PERMISSIVE),
    "CC0-1.0": dict(_PERMISSIVE),
    # NoDerivatives: adapted material may not be shared; reading and private use are free
    "CC-BY-ND-4.0": {**_SA, "redistribute": "denied"}, "CC-BY-NC-ND-4.0": {**_SA, "redistribute": "denied"},
    # arXiv default licence: distribution right for arXiv only. arXiv's terms let users "retrieve, store, and use the
    # content of arXiv e-prints for your own personal use, or for research purposes"
    "arXiv-nonexclusive-1.0": {**_SA, "redistribute": "denied"},
})
# Use profile "personal-noncommercial": private, local use with no distribution of data or weights. Share-alike,
# copyleft and non-commercial conditions apply to distribution or commercial use, so for this profile they do not
# block training. They never override an express prohibition (catalog permissions, human decisions, in-document notices).
PERSONAL_UPGRADES = {spdx: {"cpt": "allowed", "sft": "allowed", "multimodal": "allowed"}
                     for spdx in ("CC-BY-SA-4.0", "CC-BY-SA-3.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "GPL-2.0-or-later",
                                  "GPL-3.0-or-later", "GPL-3.0-or-later OR CC-BY-3.0", "CERN-OHL-S-2.0", "CERN-OHL-W-2.0",
                                  "CC-BY-ND-4.0", "CC-BY-NC-ND-4.0", "arXiv-nonexclusive-1.0")}
for _spdx in ("CC-BY-4.0", "CC-BY-3.0", "CC-BY-1.0", "CC0-1.0", "Apache-2.0", "CERN-OHL-P-2.0", "MIT", "BSD-3-Clause"):
    PERSONAL_UPGRADES[_spdx] = {"multimodal": "allowed"}
SCHOLARLY_LICENSES = {"cc-by": "CC-BY-4.0", "cc-by-4.0": "CC-BY-4.0", "cc-by-3.0": "CC-BY-3.0", "cc-by-sa": "CC-BY-SA-4.0",
                      "cc-by-nc": "CC-BY-NC-4.0", "cc-by-nc-sa": "CC-BY-NC-SA-4.0", "cc-by-nd": "CC-BY-ND-4.0",
                      "cc-by-nc-nd": "CC-BY-NC-ND-4.0", "cc0": "CC0-1.0",
                      "arxiv-nonexclusive": "arXiv-nonexclusive-1.0"}  # index labels → policy


def license_levels(spdx, profile=None):
    levels = dict(OPEN_LICENSES[spdx])
    if profile == "personal-noncommercial":
        levels.update(PERSONAL_UPGRADES.get(spdx, {}))
    return levels
VENDOR_DEFAULT = {"store": "review", "rag": "review", "cpt": "review", "sft": "review", "multimodal": "review",
                  "redistribute": "denied"}

# In-document notices that restrict use. Each match can only lower permissions.
RESTRICTIVE = [
    (re.compile(r"(?i)other reproduction and display of these resources is prohibited"),
     "vendor notice restricts use to designing with the vendor's products", ("cpt", "sft", "multimodal", "redistribute")),
    (re.compile(r"(?i)\bnon[- ]?commercial\b|\bCC[ -]BY[ -]NC\b"), "non-commercial license", ("redistribute",)),
    (re.compile(r"(?i)may not be (?:reproduced|copied|distributed)|reproduction .{0,40} (?:is )?(?:prohibited|not permitted)"),
     "reproduction prohibited", ("cpt", "sft", "multimodal", "redistribute")),
    (re.compile(r"(?i)\b(?:proprietary and confidential|confidential and proprietary|company confidential|strictly "
                r"confidential|under (?:an? )?NDA|confidential information of)\b"), "confidential marking", PURPOSES),
    (re.compile(r"(?i)\ball rights reserved\b"), "all rights reserved", ("cpt", "sft", "multimodal", "redistribute")),
]
CARVE_OUT = re.compile(r"(?i)\b(?:logo|trademark|name|book cover)s?\b[^.]{0,250}\bnot subject to the (?:creative commons )?licen[cs]e")
OPEN_NOTICE = [
    (re.compile(r"(?i)\bCC BY 4\.0\b|creative commons attribution 4\.0"), "CC-BY-4.0"),
    (re.compile(r"(?i)creative commons attribution licen[cs]e|creativecommons\.org/licenses/by/"), "CC-BY (version unstated)"),
    (re.compile(r"(?i)attribution-noncommercial-sharealike|\bCC BY-NC-SA\b"), "CC-BY-NC-SA-4.0"),
]


def lower(a, b):
    return a if LEVELS.index(a) <= LEVELS.index(b) else b


def load(catalog=CATALOG, decisions=DECISIONS):
    data = json.loads(Path(catalog).read_text(encoding="utf-8"))
    ids = [s["id"] for s in data["sources"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source id in the catalog")
    for source in data["sources"]:
        validate_source(source)
    human = json.loads(Path(decisions).read_text(encoding="utf-8")) if Path(decisions).is_file() else {"decisions": []}
    human["use_profile"] = data.get("use_profile")  # travels with the decisions to every permission computation
    override = human.get("owner_override")
    if override:
        if not set(override.get("purposes", [])) <= set(PURPOSES) or not override.get("decided_by") or not override.get("rationale"):
            raise ValueError("owner_override needs valid purposes, decided_by and rationale")
    for d in human["decisions"]:
        if d["purpose"] not in PURPOSES or d["level"] not in LEVELS or d["source"] not in ids:
            raise ValueError(f"Invalid license decision: {d}")
        if not d.get("decided_by") or not d.get("rationale"):
            raise ValueError("Every license decision needs decided_by and rationale")
    digest = hashlib.sha256(Path(catalog).read_bytes() + (Path(decisions).read_bytes() if Path(decisions).is_file()
                                                           else b"")).hexdigest()
    return data, human, digest


def validate_source(source):
    required = ("id", "publisher", "homepage", "kinds", "adapter", "license", "terms")
    missing = [k for k in required if k not in source]
    if missing:
        raise ValueError(f"Source {source.get('id')} misses {missing}")
    if not set(source["kinds"]) <= set(KINDS):
        raise ValueError(f"Unknown kind in {source['id']}: {source['kinds']}")
    if source["adapter"]["type"] not in ("seeds", "sitemap", "openstax", "links", "git", "inbox", "openalex", "doaj", "arxiv_match", "disabled"):
        raise ValueError(f"Unknown adapter for {source['id']}")
    for purpose, level in source.get("permissions", {}).items():
        if purpose not in PURPOSES or level not in LEVELS:
            raise ValueError(f"Invalid permission {purpose}={level} in {source['id']}")


def source_permissions(source, human, version=None):
    """Purpose → (level, basis) from license, catalog overrides and human decisions."""
    spdx = source["license"].get("spdx")
    open_ = source["license"].get("verified") and spdx in OPEN_LICENSES
    profile = human.get("use_profile")
    base = license_levels(spdx, profile) if open_ else dict(VENDOR_DEFAULT)
    basis = {p: (f"license:{spdx}" + (f"+profile:{profile}" if p in PERSONAL_UPGRADES.get(spdx, {}) and profile else ""))
             if open_ else "default:not-assumed" for p in PURPOSES}
    for purpose, level in source.get("permissions", {}).items():
        base[purpose] = lower(base[purpose], level)  # the catalog may only restrict the license
        basis[purpose] = f"catalog:{level}"
    for d in human["decisions"]:
        if d["source"] == source["id"] and (d.get("version") in (None, version)):
            base[d["purpose"]] = d["level"]
            basis[d["purpose"]] = f"decision:{d['decided_by']}:{d.get('date', '')}"
    return {p: (base[p], basis[p]) for p in PURPOSES}


def document_permissions(source_perms, text, metadata_license=None, trust_metadata=False, profile=None):
    """Apply in-document evidence. Returns (permissions, findings)."""
    perms = {p: list(v) for p, v in source_perms.items()}
    findings = []
    if trust_metadata and metadata_license in OPEN_LICENSES:
        for purpose, level in license_levels(metadata_license, profile).items():
            if perms[purpose][1].startswith("default:"):
                perms[purpose] = [level, f"publisher-metadata:{metadata_license}"]
        findings.append({"open_license_metadata": metadata_license})
    sample = text[:20000] + "\n" + text[-30000:]
    for pattern, label, purposes in RESTRICTIVE:
        hits = list(pattern.finditer(sample))
        real = [m for m in hits if not CARVE_OUT.search(sample[max(0, m.start() - 300):m.end() + 50])]
        if hits and not real:
            findings.append({"carve_out": f"{label} applies only to names, logos or trademarks"})
        if real:
            findings.append({"restriction": label})
            for p in purposes:
                if perms[p][0] != "denied":
                    perms[p] = [lower(perms[p][0], "review"), f"{perms[p][1]}+notice:{label}"]
    for pattern, spdx in OPEN_NOTICE:
        if pattern.search(sample):
            findings.append({"license_notice": spdx})
    return {p: tuple(v) for p, v in perms.items()}, findings


def apply_owner_override(perms, human):
    """Owner's blanket decision for a private, local deployment. Applied last, so it lifts licenses, human decisions and
    in-document notices alike, but the original level and basis stay in the basis string as evidence of what was
    overridden. Purposes outside the override (e.g. redistribute) keep their computed level."""
    override = human.get("owner_override")
    if not override:
        return perms
    tag = f"owner-override:{override.get('date', '')}"
    return {p: (("allowed", f"{tag}(was {v[0]}:{v[1]})") if p in override["purposes"] and v[0] != "allowed" else v)
            for p, v in perms.items()}
