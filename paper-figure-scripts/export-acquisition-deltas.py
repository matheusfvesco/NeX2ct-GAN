#!/usr/bin/env python3
"""Export one TSV row per real-split patient with recorded capture times and deltas.

Sign convention follows the audit's rx_minus_ct: delta = radiograph - CT, so a
negative value means the radiograph was recorded before the CT (rx1 = frontal,
rx2 = lateral; delta_rx1_rx2 = rx2 - rx1). Deltas are hours rounded to 4
decimals and are empty when either resolved acquisition datetime is missing.

datetime cells hold the audit's resolved acquisition datetime (most precise
concordant source; for CT series the first observed instance), falling back to
the resolved calendar date when only a date was captured, so date-only exams
appear with their recorded value instead of an empty cell. series_id is the CT
SeriesInstanceUID.

Interpretation caveats (D01): LIDC-IDRI dates are the constant de-identification
placeholder 2000-01-01 (confirmed against the official TCIA distribution), so
LIDC deltas are recorded clock differences, not proven calendar intervals;
the non-LIDC collections were date-shifted per patient with intervals
preserved, so their deltas are true calendar intervals.

Usage:
  python paper-figure-scripts/export-acquisition-deltas.py \
      --audit /outputs/preprocess/audit/clinical/clinical_pairs.json \
      --output reports/acquisition-deltas.tsv
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data.temporal import resolve_acquisition_observation

ROLES = ("ct", "frontal", "lateral")
REAL_SPLITS = ("real_train", "real_test")
MIXED_SPLITS = ("mixed_train", "mixed_test")
COLUMNS = (
    "patient_id", "dataset", "series_id",
    "delta_ct_rx1_hours", "delta_ct_rx2_hours", "delta_rx1_rx2_hours",
    "split_mixed", "split_real",
    "datetime_ct", "datetime_rx1", "datetime_rx2",
)
SCHEMA = {name: pl.Utf8 for name in COLUMNS} | {name: pl.Float64 for name in COLUMNS[3:6]}


def _clean_dataset(value):
    text = str(value or "").strip()
    if text.startswith(("b'", 'b"')) and len(text) >= 3 and text[-1] == text[1]:
        text = text[2:-1].strip()
    return text


def _load_split(splits_dir: Path, name: str) -> set:
    return set((splits_dir / f"{name}.txt").read_text(encoding="utf-8").split())


def _membership(patient_id: str, splits: dict, names) -> str:
    for name in names:
        if patient_id in splits[name]:
            return name.rsplit("_", 1)[1]
    return "none"


def _resolve(record: dict | None) -> dict:
    if not record:
        return {}
    return record.get("resolved_acquisition") or resolve_acquisition_observation(record)


def _captured(resolved: dict):
    return resolved.get("acquisition_datetime") or resolved.get("calendar_date")


def _delta_hours(later: str | None, earlier: str | None):
    if not (later and earlier):
        return None
    seconds = (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds()
    return round(seconds / 3600, 4)


def build_rows(audit_path: Path, splits_dir: Path) -> list[dict]:
    records = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    splits = {name: _load_split(splits_dir, name) for name in (*REAL_SPLITS, *MIXED_SPLITS)}
    real_ids = splits["real_train"] | splits["real_test"]
    rows, seen = [], set()
    for record in records:
        patient_id = record.get("patient_id")
        if patient_id not in real_ids:
            continue
        if patient_id in seen:
            raise ValueError(f"Duplicate audit rows for patient {patient_id!r}")
        seen.add(patient_id)
        exams = {role: record.get(role) for role in ROLES}
        resolved = {role: _resolve(exams[role]) for role in ROLES}
        captured = {role: _captured(resolved[role]) for role in ROLES}
        clock = {role: resolved[role].get("acquisition_datetime") for role in ROLES}
        rows.append({
            "patient_id": patient_id,
            "dataset": _clean_dataset(record.get("collection")),
            "series_id": (exams["ct"] or {}).get("series_instance_uid"),
            "delta_ct_rx1_hours": _delta_hours(clock["frontal"], clock["ct"]),
            "delta_ct_rx2_hours": _delta_hours(clock["lateral"], clock["ct"]),
            "delta_rx1_rx2_hours": _delta_hours(clock["lateral"], clock["frontal"]),
            "split_mixed": _membership(patient_id, splits, MIXED_SPLITS),
            "split_real": _membership(patient_id, splits, REAL_SPLITS),
            "datetime_ct": captured["ct"],
            "datetime_rx1": captured["frontal"],
            "datetime_rx2": captured["lateral"],
        })
    missing = real_ids - seen
    if missing:
        raise ValueError(f"Real split patients absent from the audit: {sorted(missing)}")
    rows.sort(key=lambda row: row["patient_id"])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit", type=Path, required=True,
                        help="Repaired audit export (clinical/clinical_pairs.json)")
    parser.add_argument("--splits-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "splits")
    parser.add_argument("--output", type=Path, required=True, help="Destination TSV path")
    args = parser.parse_args(argv)
    rows = build_rows(args.audit, args.splits_dir)
    frame = pl.DataFrame({name: [row[name] for row in rows] for name in COLUMNS}, schema=SCHEMA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(args.output, separator="\t")
    print(f"wrote {len(rows)} patients to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
