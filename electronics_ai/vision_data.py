"""Versionable dataset schema and verified visual fixtures."""

import json
import re
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import Field, model_validator

from .benchmark_data import StrictModel, file_sha, write_json
from .benchmark_grade import answer_text, grade
from .vision_fixtures import render

DEFAULT = Path("benchmarks/electrobench/vision-v1")


class Media(StrictModel):
    path: str
    mime_type: Literal["image/png", "image/jpeg"]
    width: int = Field(ge=1, le=4096)
    height: int = Field(ge=1, le=4096)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    provenance: str = Field(min_length=1)
    license: str = Field(min_length=1)
    source_url: str | None = None


class VisualSample(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]+$")
    version: int = Field(ge=1)
    split: Literal["training", "validation", "development", "evaluation", "regression"]
    category: Literal["schematic", "pcb", "component", "datasheet_graph"]
    language: Literal["pt", "en"]
    prompt: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    options: list[str] | None = None
    media: list[Media] = Field(min_length=1, max_length=8)
    review: Literal["verified", "quarantine"]

    @model_validator(mode="after")
    def validate_options(self):
        if self.options is not None:
            labels = "ABCD"[:len(self.options)]
            if not 2 <= len(self.options) <= 4 or len(self.reference) != 1 or self.reference not in labels:
                raise ValueError("Invalid multiple-choice sample")
        return self


def materialize(root):
    root.mkdir(parents=True, exist_ok=False)
    rows = render(root / "images")
    for row in rows:
        for media in row["media"]:
            media["sha256"] = file_sha(root / "images" / media["path"])
        VisualSample.model_validate(row)
    write_json(root / "schema.json", VisualSample.model_json_schema())
    write_json(root / "samples.json", rows)
    write_json(root / "manifest.json", {
        "version": "electrobench-vision-v1", "schema_sha256": file_sha(root / "schema.json"),
        "samples_sha256": file_sha(root / "samples.json"),
    })


def load_samples(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name in ("samples", "schema"):
        if file_sha(root / f"{name}.json") != manifest[f"{name}_sha256"]:
            raise ValueError(f"Visual fixture manifest mismatch: {name}")
    if json.loads((root / "schema.json").read_text(encoding="utf-8")) != VisualSample.model_json_schema():
        raise ValueError("Visual schema diverges from validator")
    samples = [VisualSample.model_validate(row) for row in json.loads((root / "samples.json").read_text(encoding="utf-8"))]
    root_images = (root / "images").resolve()
    seen = set()
    by_hash = {}
    for sample in samples:
        if sample.id in seen:
            raise ValueError(f"Duplicate visual sample: {sample.id}")
        seen.add(sample.id)
        for media in sample.media:
            path = (root_images / media.path).resolve()
            if not path.is_relative_to(root_images) or file_sha(path) != media.sha256:
                raise ValueError(f"Invalid or changed visual fixture: {media.path}")
            if media.sha256 in by_hash and by_hash[media.sha256] != sample.split:
                raise ValueError(f"Visual fixture duplicated across splits: {media.path}")
            by_hash[media.sha256] = sample.split
            with Image.open(path) as image:
                if image.size != (media.width, media.height) or Image.MIME.get(image.format) != media.mime_type:
                    raise ValueError(f"Visual fixture metadata mismatch: {media.path}")
                image.verify()
    return [sample for sample in samples if sample.review == "verified" and sample.split == "regression"]


def visual_prompt(sample):
    options = "\n".join(f"{letter}) {choice}" for letter, choice in zip("ABCD", sample.options))
    return f"{sample.prompt}\n{options}\nAnswer with the option letter only."

def visual_grade(sample, raw):
    text = answer_text(raw)
    match = re.fullmatch(r"([A-D])\s*[.):]\s+(.+?)\s*\.?", text, re.I)
    if match:
        letter = match[1].upper()
        position = "ABCD".index(letter)
        if position < len(sample.options) and match[2].strip().casefold() == sample.options[position].casefold():
            text = letter
    return grade({"evaluator": "choice", "reference": sample.reference, "critical_errors": []}, text)
