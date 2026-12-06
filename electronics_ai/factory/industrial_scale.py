"""Measure the queue index at scale using synthetic metadata only."""

import argparse
import resource
import time
from pathlib import Path

from ..benchmark_data import write_json
from .industrial import open_queue


def run(directory, n):
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "queue.sqlite3"
    db = open_queue(path, {"purpose": "scalability-only", "rows": n})
    start = time.perf_counter()
    try:
        for offset in range(0, n, 8192):
            with db:
                db.executemany("INSERT INTO jobs(id,payload,status) VALUES (?, '{}', ?)", (
                    (f"metadata-{i}", "pending" if i % 97 == 0 else "approved")
                    for i in range(offset, min(offset + 8192, n))
                ))
        ingest = time.perf_counter() - start
        begin = time.perf_counter()
        rows = db.execute("SELECT seq,id,payload FROM jobs WHERE status='pending' ORDER BY seq LIMIT 24").fetchall()
        elapsed = time.perf_counter() - begin
        plan = db.execute("EXPLAIN QUERY PLAN SELECT seq,id,payload FROM jobs WHERE status='pending' ORDER BY seq LIMIT 24").fetchall()
        if len(rows) != min(24, (n+96)//97) or not any("jobs_status" in item[-1] for item in plan):
            raise ValueError("Queue coverage or status index invalid")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        db.close()
    report = {"scope": "synthetic queue metadata, no engineering samples", "rows": n,
              "insert_seconds": ingest, "fetch_24_seconds": elapsed, "db_bytes": path.stat().st_size,
              "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "query_plan": plan}
    write_json(directory / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=1000000)
    args = parser.parse_args()
    if not 1 <= args.rows <= 1000000:
        parser.error("Choose 1 to 1,000,000 metadata rows")
    print(run(args.output, args.rows))


if __name__ == "__main__":
    main()
