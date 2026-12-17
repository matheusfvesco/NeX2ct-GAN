import json
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


def test_lidc_temporal_diagnostic_reads_only_run(tmp_path):
    script = Path(__file__).resolve().parents[1] / "paper-figure-scripts/export-clinical-audit.py"
    da = {"metadata": {"AcquisitionDate": "20000101"}}
    dt = {"metadata": {"AcquisitionDateTime": "20000101120100+0000"}}
    tm = {"metadata": {"AcquisitionDate": "20000101", "AcquisitionTime": "120000"}}
    pair = {"collection": "LIDC-IDRI", "frontal": tm, "lateral": dt}
    run = tmp_path / "run.json"
    original = json.dumps({"samples": [
        pair, {**pair, "lateral": da, "collection": "b'LIDC-IDRI '"}, {**pair, "lateral": tm},
        {**pair, "collection": "MIDRC-RICORD-1A"}, {**pair, "lateral": None},
    ]})
    run.write_text(original, encoding="utf-8")
    result = subprocess.run([sys.executable, str(script), "--run", str(run),
                             "--diagnose-lidc-temporal"], check=True, capture_output=True, text=True)
    diagnostic = json.loads(result.stdout)
    assert diagnostic["paired_samples"] == 3
    assert diagnostic["available"] == 1
    assert diagnostic["unavailable_by_reason"] == {
        "incompatible_precision": 1, "instant_comparability_not_demonstrated": 1,
    }
    assert diagnostic["unavailable_with_both_acquisition_time_tags"] == 0
    assert diagnostic["unavailable_with_both_parsed_datetimes"] == 1
    assert run.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [run]


def test_repair_writes_consistent_audit_and_is_idempotent(tmp_path, monkeypatch):
    from lib.data.cohort import SPLIT_FILES
    from lib.data.temporal import parse_acquisition_time

    script = Path(__file__).resolve().parents[1] / "paper-figure-scripts/repair-acquisition-dates.py"
    spec = importlib.util.spec_from_file_location("repair_dates", script)
    repair = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repair)
    audit = tmp_path / "audit"
    (audit / "clinical").mkdir(parents=True)
    splits = tmp_path / "splits"
    splits.mkdir()
    for name in SPLIT_FILES:
        (splits / name).write_text("", encoding="utf-8")
    ct = {"temporal_scope": "series_assumed_from_representative_header",
          "temporal": parse_acquisition_time({"AcquisitionDateTime": "20240101"}),
          "metadata": {"AcquisitionDateTime": "20240101"}}
    rx = {"temporal": parse_acquisition_time({"AcquisitionDateTime": "20240101",
                                               "AcquisitionDate": "20240101",
                                               "AcquisitionTime": "120000"}),
          "metadata": {"AcquisitionDateTime": "20240101", "AcquisitionDate": "20240101",
                       "AcquisitionTime": "120000"}}
    report = {"run_id": "fixture", "status": "succeeded", "selection": {"splits_dir": str(splits)},
              "files": [], "series": [], "patients": [{"patient_id": "p1"}],
              "samples": [{"sample_id": "LIDC-IDRI::p1", "patient_id": "p1", "collection": "LIDC-IDRI",
                           "ct": ct, "frontal": rx, "lateral": None}]}
    (audit / "run.json").write_text(json.dumps(report, default=lambda value: value.isoformat()), encoding="utf-8")

    first = repair.repair(audit)
    first_pairs = json.loads((audit / "clinical/clinical_pairs.json").read_text(encoding="utf-8"))
    import csv
    with (audit / "clinical/clinical_pairs.csv").open(newline="", encoding="utf-8") as stream:
        exported = next(csv.DictReader(stream))
    second = repair.repair(audit)
    second_pairs = json.loads((audit / "clinical/clinical_pairs.json").read_text(encoding="utf-8"))
    assert first_pairs[0]["frontal"]["resolved_acquisition"]["calendar_date"] == "2024-01-01"
    assert first_pairs[0]["exploratory_intervals"]["frontal_minus_ct"]["calendar_days_signed"] == 0
    assert exported["frontal_resolved_acquisition_calendar_date"] == "2024-01-01"
    assert exported["exploratory_frontal_minus_ct_calendar_days_signed"] == "0"
    assert first_pairs[0]["exploratory_intervals"]["lateral_minus_ct"]["reason"] == "selected_exam_missing"
    assert first_pairs[0]["exploratory_intervals"] == second_pairs[0]["exploratory_intervals"]
    assert first["resolved_acquisition_after"] == second["resolved_acquisition_after"]
    assert first["newly_changed_observations"] == 1
    assert second["newly_changed_observations"] == 0
    assert list((audit).glob("backup-acquisition-dates-*"))

    protected = {path: path.read_bytes() for path in (
        audit / "run.json", audit / "exams.json", audit / "exams.csv",
        audit / "clinical/clinical_pairs.json", audit / "clinical/clinical_pairs.csv",
    )}
    replace = repair.os.replace

    def fail_on_second_publish(source, destination):
        if Path(destination) == audit / "exams.json":
            raise OSError("simulated publication failure")
        return replace(source, destination)

    monkeypatch.setattr(repair.os, "replace", fail_on_second_publish)
    with pytest.raises(OSError, match="simulated publication failure"):
        repair.repair(audit)
    assert all(path.read_bytes() == content for path, content in protected.items())


def test_normal_audit_persists_resolved_view_and_exploratory_delta(tmp_path):
    from lib.data.audit import DicomAudit
    from lib.data.temporal import parse_acquisition_time

    source = {"path": "/read-only/LIDC-IDRI/view.dcm",
              "metadata": {"AcquisitionDateTime": "20240101", "AcquisitionDate": "20240101",
                           "AcquisitionTime": "120000"},
              "temporal": parse_acquisition_time({"AcquisitionDateTime": "20240101",
                                                   "AcquisitionDate": "20240101",
                                                   "AcquisitionTime": "120000"})}
    audit = DicomAudit()
    audit.add_file(path=source["path"], patient_id="p1", collection="LIDC-IDRI",
                   source_metadata=source, selection_status="selected", metadata_status="observed")
    audit.samples.append({
        "sample_id": "LIDC-IDRI::p1", "patient_id": "p1", "collection": "LIDC-IDRI",
        "ct": {"temporal_scope": "series_assumed_from_representative_header",
               "metadata": {"AcquisitionDateTime": "20240101"},
               "temporal": parse_acquisition_time({"AcquisitionDateTime": "20240101"})},
        "frontal": source, "lateral": None,
    })
    audit.persist_run_report({"run_id": "normal", "status": "succeeded"}, tmp_path)
    report = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    exams = json.loads((tmp_path / "exams.json").read_text(encoding="utf-8"))
    assert report["samples"][0]["frontal"]["resolved_acquisition"]["precision"] == "second"
    assert report["samples"][0]["exploratory_intervals"]["frontal_minus_ct"]["calendar_days_signed"] == 0
    assert exams[0]["resolved_acquisition"]["calendar_date"] == "2024-01-01"
