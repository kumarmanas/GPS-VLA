"""Atomic training progress and hourly records for the staged RoboMME study."""

import datetime
import json
import time
from pathlib import Path

from mme_vla_suite.shared.evaluation_audit import atomic_json


class TrainingProgress:
    def __init__(self, directory: Path, total_updates: int, *, clock=time.monotonic):
        self.directory = Path(directory)
        self.total = total_updates
        self.clock = clock
        self.last = None
        self.last_hourly = clock()

    def record(self, updates: int, metrics: dict, *, status="running"):
        now = self.clock()
        rate = None
        if self.last is not None:
            old_time, old_updates = self.last
            if now > old_time and updates > old_updates:
                rate = (updates - old_updates) / (now - old_time)
        report = {"schema_version": 1, "status": status, "updates_completed": updates,
                  "target_updates": self.total, "metrics": {k: float(v) for k, v in metrics.items()},
                  "updates_per_second": rate,
                  "estimated_seconds_remaining": max(0, self.total - updates) / rate if rate else None,
                  "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        atomic_json(self.directory / "training_progress.json", report)
        if now - self.last_hourly >= 3600 or status != "running":
            with (self.directory / "hourly_progress.jsonl").open("a") as handle:
                handle.write(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")
            self.last_hourly = now
        self.last = now, updates
        return report
