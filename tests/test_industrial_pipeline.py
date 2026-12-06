import json
import tempfile
import unittest
from pathlib import Path

from electronics_ai.factory.industrial import open_queue, validate_candidate, write_approved, write_release
from electronics_ai.factory.industrial_diagnostics import candidates as diagnostics
from electronics_ai.factory.industrial_simulated import candidates as simulated
from electronics_ai.factory.industrial_probe import rows_from, schedule, stats
from electronics_ai.factory.industrial_screen import normalize_prompt
from electronics_ai.factory.industrial_verify import verify
from electronics_ai.factory.quality import canonical_hash


class StorageTests(unittest.TestCase):
    def test_queue_identity_and_transactional_resume(self):
        with tempfile.TemporaryDirectory() as location:
            path = Path(location) / "queue.sqlite3"
            db = open_queue(path, {"version": 1})
            with db:
                db.executemany("INSERT INTO jobs(id,payload) VALUES (?,?)", (("a", "{}"), ("b", "{}")))
                db.execute("UPDATE jobs SET status='approved' WHERE id='a'")
            db.close()
            db = open_queue(path, {"version": 1})
            self.assertEqual(db.execute("SELECT id FROM jobs WHERE status='pending'").fetchall(), [("b",)])
            db.close()
            with self.assertRaises(ValueError):
                open_queue(path, {"version": 2})

    def test_quantity_only_variants_share_fingerprint(self):
        self.assertEqual(normalize_prompt("Uma bobina de 3 mH"), normalize_prompt("Uma bobina de 14 mH"))

    def test_parquet_jsonl_and_token_masks_agree(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            db = open_queue(root / "queue.sqlite3", {"version": 1})
            for n, split in enumerate(("train", "validation"), 1):
                row = {"id": str(n), "domain": "pcb", "language": "en", "origin_group": f"family-{n}",
                       "validation_method": "fixture", "task_type": "calculation",
                       "token_audit": {"tokens": 2, "supervised_tokens": 1,
                                       "input_ids_sha256": canonical_hash([2, n]),
                                       "loss_mask_sha256": canonical_hash([False, True])}}
                write_approved(db, n, row, {"id": str(n), "input_ids": [2, n], "labels": [-100, n]},
                               split, f"prompt-{n}", None)
            db.commit()
            write_release(db, root / "release", 2, {"version": 1})
            write_release(db, root / "replay", 2, {"version": 1})
            db.close()
            self.assertEqual(verify(root / "release"), verify(root / "replay"))
            path = root / "release/train.tokens.jsonl"
            path.write_text(path.read_text() + '{"bad":1}\n')
            with self.assertRaises(ValueError):
                verify(root / "release")


class ProbeTests(unittest.TestCase):
    def test_token_schedule_reproducible_and_no_validation_dependency(self):
        with tempfile.TemporaryDirectory() as location:
            path = Path(location) / "train.tokens.jsonl"
            payload = [{"id": name, "input_ids": [3, i], "labels": [-100, i]}
                       for i, name in enumerate("abcd")]
            path.write_text("\n".join(json.dumps(row) for row in payload), encoding="utf-8")
            rows = rows_from(path, 1024)
            first = schedule(rows, 3407, 9)
            self.assertEqual(first, schedule(rows, 3407, 9))
            self.assertEqual(len({item[0] for item in first[:4]}), 4)

    def test_projections_use_measured_token_throughput(self):
        steps = [{"seconds": 1.0, "tokens": 100, "supervised_tokens": 40}] * 10
        report = stats(steps, [("a", [1] * 200, [1] * 200)], {})
        self.assertEqual(report["tokens_per_second"], 100)
        self.assertEqual(report["supervised_tokens_per_second"], 40)
        self.assertEqual(report["projections_seconds_per_epoch"]["1000"], 2000)


class EvidenceTests(unittest.TestCase):
    def test_diagnostic_ambiguity_and_full_signatures(self):
        rows = list(diagnostics(2))
        self.assertEqual(len(rows), 137)
        self.assertTrue(any(len(row["evidence"][0]["compatible_indices"]) == 2 for row in rows))
        self.assertTrue(any(len(row["evidence"][0]["compatible_indices"]) == 1 for row in rows))
        self.assertTrue(all(validate_candidate(row)[4] is None for row in rows))

    def test_simulated_receipts_revalidate_analytical_values(self):
        rows = list(simulated(2))
        self.assertEqual(len(rows), 14)
        self.assertTrue(all(row["evidence"][0]["measurement"]["passed"] for row in rows))
        self.assertEqual(len({row["origin_group"] for row in rows}), 3)
        self.assertTrue(all(validate_candidate(row)[4] is None for row in rows))
