import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import preprocess
from lib.data.audit import DicomAudit, EventJournal
from lib.data.dicom import DicomDataset
from lib.data.inventory import plan_preprocessing_subset


@pytest.fixture
def diagnostic_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reference = tmp_path / "data" / "patient-selection-annotation.json"
    reference.parent.mkdir()
    reference.write_text("{}")
    official = tmp_path / "output/preprocess"
    official.mkdir(parents=True)
    marker = official / "raw_data_summary.csv"
    marker.write_text("official output")
    split = tmp_path / "splits/train.txt"
    split.parent.mkdir()
    split.write_text("official split")

    class Dataset(dict):
        def __init__(self, subset_plan=None, **kwargs):
            super().__init__()
            self.audit = DicomAudit()
            self.selection_annotation_path = reference
            self.selection_annotation_sha256 = hashlib.sha256(reference.read_bytes()).hexdigest()
            self.selection_annotations = {}
            self.selection_preservation = {}
            self._audit_root = reference.parent
            self.subset_plan = subset_plan
            self.event_journal = subset_plan.get("event_journal") if subset_plan is not None else None

        def load(self):
            if self.subset_plan is not None:
                events = [json.loads(line) for line in self.event_journal.path.read_text().splitlines()]
                events = [event for event in events if event.get("patient_id")]
                assert {event["patient_id"] for event in events} == set(self.subset_plan["selected_patient_ids"])
                patients = self.subset_plan["selected_patient_ids"]
                patient_sources = self.subset_plan["selected_sources_by_patient"]
            else:
                patients = [f"{source}-{index}" for source in "abc" for index in range(4)]
                patient_sources = {patient: [patient[0]] for patient in patients}
            for patient in patients:
                source = patient_sources[patient][0]
                ct = SimpleNamespace(dataset=source, is_valid_scan=True, is_valid_axial_scan=True,
                                     is_axial=True, cache={})
                self[patient] = {"cts": [ct], "xrays": [], "multiview": []}
                self.audit.add_patient(patient_id=patient)
                self.audit.add_series(patient_id=patient, collection=source, path=patient)

        def filter_dataset(self):
            for patient in list(self):
                if patient.endswith("-3") or (patient.startswith("c-") and empty_source[0]):
                    self.audit.series_by_patient[patient][0].update(
                        selection_status="excluded", reason="test_filter"
                    )
                    if self.subset_plan is not None:
                        preprocess.record_preprocessing_subset_outcome(
                            self.subset_plan, patient, "discarded", self.event_journal,
                            "filter", "test_filter",
                        )
                    del self[patient]

    attempts, empty_source = [], [False]

    class Storer:
        def __init__(self, patient_id, **kwargs):
            self.patient = patient_id

        def store_to_file(self, dirpath, compression):
            attempts.append(self.patient)
            if self.patient.startswith("a-") and sum(p.startswith("a-") for p in attempts) == 1:
                raise ValueError("test generation failure")
            path = dirpath / self.patient / "ct_xray_data.h5"
            path.parent.mkdir()
            path.touch()

    plan_calls = []

    def select_plan(data_root, dataset_names, count, event_journal=None, *, patient_ids=None):
        if patient_ids is not None:
            return plan_preprocessing_subset(
                data_root, dataset_names, count, event_journal, patient_ids=patient_ids,
            )
        plan_calls.append(count)
        selected = {"a": ["a-0", "a-1", "a-2"], "b": ["b-0", "b-1", "b-2"],
                    "c": [] if empty_source[0] else ["c-0", "c-3", "c-2"]}
        selected = {source: ids[:count] for source, ids in selected.items()}
        patient_sources = {}
        for source, ids in selected.items():
            for patient in ids:
                patient_sources.setdefault(patient, []).append(source)
        plan = {
            "selected_by_source": selected,
            "selected_sources_by_patient": patient_sources,
            "selected_patient_ids": sorted(patient_sources),
            "patient_roots_by_id": {},
            "missing_series": [],
            "index_hashes": {"aggregate": "index-sha"},
            "summary": {
                source: {
                    "candidate_count": 4,
                    "selected_count": len(ids),
                    "selected_patient_ids": ids,
                    "discarded": 0,
                    "failed": 0,
                    "succeeded": 0,
                    "pending": len(ids),
                }
                for source, ids in selected.items()
            },
        }
        if event_journal is not None:
            event_journal.record_subset_selection(
                plan["selected_by_source"], plan["index_hashes"], "test-ranking", 42
            )
        return plan

    monkeypatch.setattr(preprocess, "plan_preprocessing_subset", select_plan)
    monkeypatch.setattr(preprocess, "DicomDataset", Dataset)
    monkeypatch.setattr(preprocess, "PatientDataStorer", Storer)
    monkeypatch.setattr(preprocess, "setup_logger", lambda **kwargs: logging.getLogger("test-subset"))

    def run(*args):
        attempts.clear()
        prior = set(official.glob("subset/*/audit/run.json"))
        preprocess.main(list(args))
        if not args:
            assert set(official.glob("subset/*/audit/run.json")) == prior
            return json.loads((official / "audit/run.json").read_text()), attempts.copy()
        report_path, = set(official.glob("subset/*/audit/run.json")) - prior
        assert marker.read_text() == "official output"
        assert split.read_text() == "official split"
        return json.loads(report_path.read_text()), attempts.copy()

    return run, empty_source, plan_calls


def test_explicit_subset_runs_only_requested_patients(diagnostic_run, caplog):
    run, _, _ = diagnostic_run
    index = Path("data/gan_dataset/metadata.csv")
    index.parent.mkdir()
    index.write_text(
        "Collection,Subject ID,File Location,Modality,Series UID,Study UID\n"
        "b,b-0,b/b-0/series,CT,1,study\n"
        "b,b-1,b/b-1/series,CT,2,study\n"
        "c,c-3,c/c-3/series,CT,3,study\n"
    )
    report, attempts = run("--subset-patients", "b-1, c-3")
    assert attempts == ["b-1"]
    assert report["subset"]["selected_by_source"] == {"b": ["b-1"], "c": ["c-3"]}
    assert report["subset"]["algorithm"] == "explicit_patient_ids"
    assert report["subset"]["seed"] is None
    assert "Requested patient c-3 was not processed (discarded)" in caplog.text
    with pytest.raises(ValueError, match="Patient IDs not found in the index: missing-1, missing-2"):
        run("--subset-patients", "b-1,missing-2,missing-1")


def test_subset_runs_two_per_source_and_keeps_diagnostic_results_separate(diagnostic_run):
    run, _, _ = diagnostic_run
    report, attempts = run("--subset", "2")
    assert len(attempts) == 5
    assert {source: counts["selected_count"] for source, counts in report["subset"]["summary"].items()} == dict.fromkeys("abc", 2)
    assert (report["subset"]["summary"]["a"]["succeeded"], report["subset"]["summary"]["a"]["failed"]) == (1, 1)
    assert report["subset"]["summary"]["c"]["discarded"] == 1
    assert report["inventory_complete"] is False
    assert report["subset_inventory_complete"] is True
    assert any(row.get("reason") == "test_filter" for row in report["series"])
    assert sum(counts["succeeded"] for counts in report["subset"]["summary"].values()) == 4
    assert run("--subset", "2")[1] == attempts


def test_subset_default_matches_explicit_three_and_reports_empty_source(diagnostic_run):
    run, empty_source, _ = diagnostic_run
    empty_source[0] = True
    report, attempts = run("--subset")
    assert len(attempts) == 6
    assert report["subset"]["summary"]["c"]["selected_count"] == 0
    assert run("--subset", "3")[1] == attempts


def test_omitted_flag_uses_full_worklist_and_official_report(diagnostic_run):
    run, _, plan_calls = diagnostic_run
    report, attempts = run()
    assert attempts == [f"{source}-{index}" for source in "abc" for index in range(3)]
    assert "subset" not in report
    assert report["output_root"].endswith("/GAN-dataset-complete-clipped-shifted")
    assert plan_calls == []


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "abc"])
def test_invalid_subset_fails_before_setup(value, monkeypatch, capsys):
    monkeypatch.setattr(preprocess, "setup_logger", lambda **kwargs: pytest.fail("setup started"))
    with pytest.raises(SystemExit) as error:
        preprocess.main(["--subset", value])
    assert error.value.code == 2
    assert "positive integer" in capsys.readouterr().err


def test_dicom_loader_walks_only_selected_patient_roots(tmp_path, monkeypatch):
    root = tmp_path / "data"
    selected_root = root / "aggregate" / "source-a" / "selected"
    other_root = root / "aggregate" / "source-b" / "not-selected"
    selected_series = [selected_root / name for name in ("series-1", "series-2")]
    for series in selected_series + [other_root / "series"]:
        series.mkdir(parents=True)
        (series / "image.dcm").touch()
    linked_series = selected_root / "linked-series"
    linked_series.mkdir()
    (linked_series / "image.dcm").symlink_to(other_root / "series" / "image.dcm")
    opened = []

    def directory_factory(path):
        opened.append(Path(path))
        return SimpleNamespace(
            source_root=None,
            dataset_agnostic_patient_id="selected",
            dataset="b'source-a\\x00'",
            is_multiview=False,
            is_ct=False,
            is_singleview=True,
        )

    monkeypatch.setattr("lib.data.dicom.DicomDirectory", directory_factory)
    dataset = DicomDataset(
        root_dir=root,
        accepted_datasets=["aggregate"],
        logger=logging.getLogger("subset-load-test"),
        subset_plan={
            "patient_roots_by_id": {"selected": [selected_root]},
            "patient_root_sources": {str(selected_root): ["source-a"]},
            "selected_sources_by_patient": {"selected": ["source-a"]},
            "event_journal": EventJournal(tmp_path / "audit" / "events.jsonl"),
        },
    )
    monkeypatch.setattr(
        dataset,
        "_record_directory_inventory",
        lambda directory, dirpath, dataset_name, dcm_paths, patient_id: dataset.audit.add_series(
            patient_id=patient_id, path=str(dirpath), read_status="read_ok"
        ),
    )

    dataset.load()

    assert set(opened) == set(selected_series)
    assert list(dataset.keys()) == ["selected"]
    records = EventJournal(dataset.event_journal.path).consolidate(None)
    completed_roots = [row for row in records if row["stage"] == "directory_discovery"]
    assert len(completed_roots) == 1
    assert completed_roots[0]["series_loaded"] == 2
    assert completed_roots[0]["series_failed"] == 1


def test_existing_journal_callers_persist_each_append_immediately(tmp_path):
    path = tmp_path / "events.jsonl"
    journal = EventJournal(path)
    journal.append({"patient_id": "p1", "status": "started"})

    assert json.loads(path.read_text())["status"] == "started"


def test_subset_selection_journal_is_durable_and_keeps_partial_results(tmp_path):
    journal_path = tmp_path / "audit" / "events.jsonl"
    journal = EventJournal(journal_path)
    journal.record_subset_selection(
        {"source-a": ["p1", "p2"]}, {"source-a": "index-sha"}, "algorithm", 42
    )
    journal.record_subset_outcome("p1", "source-a", "succeeded", "generation")

    records = EventJournal(journal_path).consolidate(None)

    assert [row["status"] for row in records] == ["selected", "selected", "succeeded"]
    assert [row["patient_id"] for row in records] == ["p1", "p2", "p1"]
    assert records[0]["index_sha256"] == {"source-a": "index-sha"}


def test_invalid_subset_index_is_audited_before_dicom_dataset_is_created(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    index = tmp_path / "data" / "gan_dataset" / "metadata.csv"
    index.parent.mkdir(parents=True)
    index.write_text("wrong,columns\nvalue,row\n")
    monkeypatch.setattr(preprocess, "setup_logger", lambda **kwargs: logging.getLogger("bad-index"))
    monkeypatch.setattr(
        preprocess, "DicomDataset", lambda **kwargs: pytest.fail("DICOM dataset was created")
    )

    with pytest.raises(ValueError, match="lacks columns"):
        preprocess.main(["--subset", "1"])

    events = list((tmp_path / "output/preprocess/subset").glob("*/audit/events.jsonl"))
    assert len(events) == 1
    record, = [json.loads(line) for line in events[0].read_text().splitlines()]
    assert record["stage"] == "index_selection"
    assert record["status"] == "failed"
