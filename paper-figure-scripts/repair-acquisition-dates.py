#!/usr/bin/env python3
"""Repair acquisition observations in an existing audit without reading images."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data.audit import resolve_audit_temporal_fields, write_exam_rows, write_json
from lib.data.temporal import (
    PRECISIONS, is_lidc_collection, parse_acquisition_time,
    resolve_acquisition_observation, temporal_observation,
)


def _calendar_day(observation):
    value = observation.get("parsed")
    return value.date() if isinstance(value, datetime) else value if type(value) is date else None


def _coverage(samples):
    results = {role: {"denominator": 0, "calendar_days": 0, "timestamps": 0,
                      "precision_improvements": 0, "days_recovered": 0,
                      "precision_improvement_denominator": 0, "days_recovered_denominator": 0,
                      "unresolved": 0, "conflicts": 0, "changed": 0}
               for role in ("frontal", "lateral")}
    roster = []
    paired = [sample for sample in samples if is_lidc_collection(sample.get("collection"))
              and sample.get("frontal") and sample.get("lateral")]
    for sample in samples:
        if not is_lidc_collection(sample.get("collection")):
            continue
        resolved_pair = {}
        old_pair = {}
        raw_time_pair = {}
        for role in ("frontal", "lateral"):
            record = sample.get(role)
            resolved = (record or {}).get("resolved_acquisition")
            if not record:
                resolved_pair[role] = None
                continue
            stats = results[role]
            stats["denominator"] += 1
            old = temporal_observation(record)
            old_day = _calendar_day(old)
            stats["days_recovered_denominator"] += old_day is None
            stats["precision_improvement_denominator"] += old_day is not None
            current_day = (date.fromisoformat(resolved["calendar_date"]) if resolved["calendar_date"] else None) if resolved else old_day
            current_status = resolved.get("status") if resolved else old.get("status")
            stats["calendar_days"] += current_day is not None
            stats["timestamps"] += bool(
                resolved.get("acquisition_datetime") if resolved else isinstance(old.get("parsed"), datetime)
            )
            stats["days_recovered"] += old_day is None and current_day is not None
            stats["unresolved"] += current_day is None
            stats["conflicts"] += current_status == "conflict"
            old_precision = old.get("precision")
            new_precision = resolved.get("precision") if resolved else old_precision
            stats["precision_improvements"] += bool(
                old_day is not None and current_day is not None and old_precision in PRECISIONS and new_precision in PRECISIONS
                and PRECISIONS.index(new_precision) > PRECISIONS.index(old_precision)
            )
            previous = record.get("resolved_acquisition")
            target = resolve_acquisition_observation(record)
            stats["changed"] += previous != target
            raw = ((record.get("temporal") or {}).get("raw_fields") or record.get("metadata") or {})
            reconstructed = parse_acquisition_time({**raw, "AcquisitionDateTime": None})
            raw_time_pair[role] = isinstance(reconstructed.get("parsed"), datetime)
            old_pair[role] = {
                "precision": old_precision, "status": old.get("status"),
                "calendar_date": old_day.isoformat() if old_day else None,
            }
            resolved_pair[role] = resolved
        if sample.get("frontal") or sample.get("lateral"):
            roster.append({
                "sample_id": sample.get("sample_id"), "patient_id": sample.get("patient_id"),
                "collection": sample.get("collection"),
                "paired": bool(sample.get("frontal") and sample.get("lateral")),
                "known_precision_pair": bool(raw_time_pair.get("frontal") and raw_time_pair.get("lateral")),
                "frontal_before": old_pair.get("frontal"), "frontal_resolved": resolved_pair.get("frontal"),
                "lateral_before": old_pair.get("lateral"), "lateral_resolved": resolved_pair.get("lateral"),
            })
    results["overall"] = {key: results["frontal"][key] + results["lateral"][key] for key in results["frontal"]}
    return results, roster, len(paired)


def _write_roster(path, rows):
    fields = ("sample_id", "patient_id", "collection", "paired", "known_precision_pair",
              "frontal_before", "frontal_resolved", "lateral_before", "lateral_resolved")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def _protected_sample_identity(samples):
    return [(
        row.get("sample_id"), row.get("patient_id"), row.get("collection"),
        (row.get("ct") or {}).get("path"),
        (row.get("frontal") or {}).get("path"),
        (row.get("lateral") or {}).get("path"),
    ) for row in samples]


def repair(audit_dir: Path) -> dict:
    audit_dir = audit_dir.resolve()
    run_path = audit_dir / "run.json"
    if run_path.is_symlink():
        raise ValueError("repair requires a local run.json, not a symlink")
    with run_path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    if not isinstance(report.get("samples"), list):
        raise ValueError("audit run.json has no samples array")
    if report.get("subset") is not None:
        raise ValueError("repair requires a full-run audit, not a subset")
    for root in (report.get("source_root"), report.get("output_root")):
        if root and audit_dir.is_relative_to(Path(root).resolve()):
            raise ValueError("audit directory overlaps source data or processed images")
    if (audit_dir / "clinical").is_symlink():
        raise ValueError("repair requires a local clinical directory, not a symlink")
    original_identity = _protected_sample_identity(report["samples"])
    original_intervals_path = audit_dir / "clinical" / "clinical_pairs.json"
    original_intervals = {}
    if original_intervals_path.is_file():
        original_rows = json.loads(original_intervals_path.read_text(encoding="utf-8"))
        original_intervals = {(row.get("sample_id"), row.get("patient_id")): row.get("intervals")
                              for row in original_rows}
    original_selection = json.dumps({key: report.get(key) for key in
                                     ("selection", "patients", "cohort_snapshot", "split_files")},
                                    sort_keys=True, default=str)

    before, _, paired_count = _coverage(report["samples"])
    resolve_audit_temporal_fields(report)
    after, roster, _ = _coverage(report["samples"])
    if paired_count != 197:
        print(f"Note: this audit has {paired_count} paired LIDC-IDRI samples (reference: 197)", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix=".acquisition-repair-", dir=audit_dir) as temporary:
        stage = Path(temporary)
        write_json(stage / "run.json", report)
        write_exam_rows(None, stage / "exams.json", report.get("run_id"), payload=report)
        clinical = stage / "clinical"
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("export-clinical-audit.py")),
            "--run", str(stage / "run.json"), "--output-dir", str(clinical),
        ], check=True)
        shutil.copyfile(clinical / "exams.csv", stage / "exams.csv")
        if _protected_sample_identity(report["samples"]) != original_identity:
            raise ValueError("acquisition repair changed selected sample or exam identities")
        if json.dumps({key: report.get(key) for key in
                       ("selection", "patients", "cohort_snapshot", "split_files")},
                      sort_keys=True, default=str) != original_selection:
            raise ValueError("acquisition repair changed cohort or split metadata")
        exported = json.loads((clinical / "clinical_pairs.json").read_text(encoding="utf-8"))
        if original_intervals_path.is_file():
            updated_intervals = {(row.get("sample_id"), row.get("patient_id")): row.get("intervals")
                                 for row in exported}
            if updated_intervals != original_intervals:
                raise ValueError("existing clinical interval values differ from the source audit")
        summary = {
            "run_id": report.get("run_id"), "source": str(run_path),
            "paired_lidc_samples": paired_count,
            "known_precision_recovery_pairs": sum(row["known_precision_pair"] and row["paired"] for row in roster),
            "remaining_paired_cases": paired_count - sum(row["known_precision_pair"] and row["paired"] for row in roster),
            "resolved_acquisition_before": before,
            "resolved_acquisition_after": after,
            "newly_changed_observations": before["overall"]["changed"],
            "outputs": "updated audit metadata only; no image or raw DICOM reads",
        }
        # Coverage and per-view delta availability for the LIDC rows are derived from staged exports.
        summary["exploratory_intervals"] = {}
        for role in ("frontal", "lateral"):
            name = f"{role}_minus_ct"
            deltas = [row["exploratory_intervals"][name] for row in exported
                      if row.get("exploratory_intervals") and row.get(role) is not None]
            summary["exploratory_intervals"][name] = {
                "available": sum(row["status"] == "available" for row in deltas),
                "unavailable": sum(row["status"] != "available" for row in deltas),
                "denominator": len(deltas),
            }
        write_json(stage / "acquisition_repair_summary.json", summary)
        _write_roster(stage / "lidc-date-validation.csv", roster)

        destinations = {
            "run.json": audit_dir / "run.json",
            "exams.json": audit_dir / "exams.json",
            "exams.csv": audit_dir / "exams.csv",
            "clinical/exams.csv": audit_dir / "clinical/exams.csv",
            "clinical/clinical_pairs.json": audit_dir / "clinical/clinical_pairs.json",
            "clinical/clinical_pairs.csv": audit_dir / "clinical/clinical_pairs.csv",
            "clinical/clinical_summary.json": audit_dir / "clinical/clinical_summary.json",
            "acquisition_repair_summary.json": audit_dir / "acquisition_repair_summary.json",
            "lidc-date-validation.csv": audit_dir / "lidc-date-validation.csv",
        }
        backup = audit_dir / f"backup-acquisition-dates-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}"
        backup.mkdir()
        for relative, destination in destinations.items():
            if destination.exists():
                saved = backup / relative
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, saved)
        published = []
        try:
            for relative, destination in destinations.items():
                source = stage / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, destination)
                published.append(relative)
        except OSError:
            for relative in reversed(published):
                saved = backup / relative
                destination = destinations[relative]
                if saved.exists():
                    os.replace(saved, destination)
                elif destination.exists():
                    destination.unlink()
            raise
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True,
                        help="Existing preprocessing audit directory containing run.json")
    args = parser.parse_args(argv)
    repair(args.audit_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
