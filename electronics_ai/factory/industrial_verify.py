"""Stream-verify industrial output and replay its deterministic export."""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from ..benchmark_data import file_sha
from .industrial import write_release
from .quality import canonical_hash


def verify(root):
    import pyarrow.parquet as pq

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = {"records.parquet", "approved.jsonl", "train.tokens.jsonl", "validation.tokens.jsonl", "report.json"}
    if set(manifest["files_sha256"]) != expected or any(
        file_sha(root / name) != digest for name, digest in manifest["files_sha256"].items()
    ):
        raise ValueError("Industrial release manifest does not match required outputs")
    groups = {}
    ids = set()
    splits = Counter()
    parquet = pq.ParquetFile(root / "records.parquet")
    with ((root / "approved.jsonl").open(encoding="utf-8") as records,
          (root / "train.tokens.jsonl").open(encoding="utf-8") as train,
          (root / "validation.tokens.jsonl").open(encoding="utf-8") as validation):
        targets = {"train": train, "validation": validation}
        for batch in parquet.iter_batches(batch_size=256):
            for record in batch.to_pylist():
                line = records.readline()
                if line.rstrip("\n") != record["record_json"]:
                    raise ValueError("Parquet and JSONL row differ")
                data = json.loads(line)
                split, family, identity = data["split"], data["origin_group"], data["id"]
                if identity in ids or groups.setdefault(family, split) != split:
                    raise ValueError("Duplicate ID or cross-split family")
                ids.add(identity)
                splits[split] += 1
                own_digest = data.pop("sha256")
                if own_digest != canonical_hash(data) or own_digest != record["sha256"]:
                    raise ValueError("Invalid example hash")
                token_view = json.loads(targets[split].readline())
                ids_, labels = token_view["input_ids"], token_view["labels"]
                mask = []
                for token, label in zip(ids_, labels, strict=True):
                    if label not in (-100, token):
                        raise ValueError("Invalid token label")
                    mask.append(label != -100)
                audit = data["token_audit"]
                if (
                    token_view["id"] != identity or record["input_ids"] != ids_ or record["labels"] != labels
                    or not 0 < sum(mask) == audit["supervised_tokens"] <= len(ids_) == audit["tokens"] <= 1024
                    or canonical_hash(ids_) != audit["input_ids_sha256"] or canonical_hash(mask) != audit["loss_mask_sha256"]
                ):
                    raise ValueError("Tokenized data or supervision mask differs across formats")
        if any(stream.readline() for stream in (records, train, validation)):
            raise ValueError("Unexpected trailing records in JSONL")
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    if len(ids) != manifest["target"] or dict(splits) != report["splits"] or len(groups) != report["origin_groups"]:
        raise ValueError("Incorrect release coverage")
    return {"count": len(ids), "splits": dict(splits), "groups": len(groups),
            "manifest_sha256": file_sha(root / "manifest.json")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--expand", type=int)
    args = parser.parse_args()
    result = verify(args.release)
    if args.replay:
        if not args.queue or not args.queue.is_file():
            parser.error("--replay requires --queue to an existing SQLite database")
        metadata = json.loads((args.release / "manifest.json").read_text(encoding="utf-8"))
        db = sqlite3.connect(f"{args.queue.resolve().as_uri()}?mode=ro", uri=True)
        try:
            count = args.expand or metadata["target"]
            if not 1 <= count <= 10000:
                parser.error("--expand must be between 1 and 10000")
            write_release(db, args.replay, count, metadata["identity"], metadata.get("domain_filter"))
        finally:
            db.close()
        other = verify(args.replay)
        if args.expand:
            result = {"source": result, "expanded": other}
        else:
            if result != other:
                raise ValueError("Replay was not byte-identical")
            result["byte_identical_replay"] = True
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
