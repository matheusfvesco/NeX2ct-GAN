import argparse
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "paper-figure-scripts" / "split_samples.py"


def write_reference(directory, reverse=False, impossible=False, many_conflicts=False, clean=False):
    directory.mkdir(parents=True)
    entries = {
        "real_train.txt": ["R2", "R3"],
        "real_test.txt": ["R0", "R1"],
        "mixed_train.txt": ["R2", "R3", "N2", "N3"],
        "mixed_test.txt": ["R0", "R1", "N0", "N1"],
        "synthetic_train.txt": ["R2", "R3", "N2", "N3"],
        "synthetic_test.txt": ["R0", "R1", "N0", "N1"],
        "x2ct_train.txt": (["Ctrain"] if clean else ["R0", "N0"]) + (
            ["R1", "R2", "R3"] if impossible else ["R1", "N1"] if many_conflicts else []
        ),
        "x2ct_test.txt": ["Ctest"] if clean else ["R0"],
    }
    for name, values in entries.items():
        if reverse:
            values.reverse()
        (directory / name).write_text("\n".join(values) + "\n", encoding="utf-8")


def run_audit(tmp_path, reference, name, extra_args=()):
    output = tmp_path / f"output-{name}"
    report = tmp_path / f"{name}-audit.md"
    conflicts = tmp_path / f"{name}-conflicts.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "audit",
            "--reference-dir",
            str(reference),
            "--output-dir",
            str(output),
            "--report",
            str(report),
            "--conflicts",
            str(conflicts),
            *extra_args,
        ],
        capture_output=True,
        text=True,
    )
    return result, output, report, conflicts


def test_audit_rebalances_test_by_stratum_and_reports_patient_conflicts(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference)
    reference_files = {
        name: (reference / name).read_bytes()
        for name in (
            "real_train.txt", "real_test.txt", "synthetic_train.txt", "synthetic_test.txt",
            "mixed_train.txt", "mixed_test.txt", "x2ct_train.txt", "x2ct_test.txt",
        )
    }

    result, output, report, conflicts = run_audit(tmp_path, reference, "first")

    assert result.returncode == 0, result.stderr
    for name in ("real", "synthetic", "mixed"):
        train = set((output / f"{name}_train.txt").read_text().splitlines())
        test = set((output / f"{name}_test.txt").read_text().splitlines())
        assert len(test) == {"real": 2, "synthetic": 4, "mixed": 4}[name]
        assert train.isdisjoint(test)
        assert not test.intersection({"R0", "N0"})
    assert (output / "synthetic_test.txt").read_bytes() == (output / "mixed_test.txt").read_bytes()
    assert (output / "synthetic_train.txt").read_bytes() == (output / "mixed_train.txt").read_bytes()

    data = json.loads(conflicts.read_text())
    assert data["status"] == "ready"
    assert data["summary"]["initial_conflict_patient_count"] == 2
    assert data["summary"]["remaining_internal_test_x2ct_train_patient_count"] == 0
    assert data["versioned_reference"]["conflict_patient_count"] == 2
    assert all(patient["resolution"] == "fixed" for patient in data["versioned_reference"]["conflicts"])
    assert data["first_attempt"]["status"] == "not_run"
    assert data["repaired_reference"]["status"] == "ready"
    assert data["repaired_reference"]["moves"]
    assert data["summary"]["x2ct_train_test_patient_overlap_count"] == 1
    assert all((reference / name).read_bytes() == raw for name, raw in reference_files.items())
    assert "real-X-ray availability" in report.read_text()
    assert report.is_file()


def test_audit_output_is_reproducible_when_reference_lines_are_reordered(tmp_path):
    first_ref, second_ref = tmp_path / "reference-a", tmp_path / "reference-b"
    write_reference(first_ref)
    write_reference(second_ref, reverse=True)

    first, first_out, _, _ = run_audit(tmp_path, first_ref, "first")
    second, second_out, _, _ = run_audit(tmp_path, second_ref, "second")

    assert first.returncode == second.returncode == 0
    for name in (
        "real_train.txt",
        "real_test.txt",
        "synthetic_train.txt",
        "synthetic_test.txt",
        "mixed_train.txt",
        "mixed_test.txt",
    ):
        assert (first_out / name).read_bytes() == (second_out / name).read_bytes()


def test_audit_blocks_when_a_stratum_has_no_replacement_candidates(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference, impossible=True)

    result, output, report, conflicts = run_audit(tmp_path, reference, "blocked")

    assert result.returncode == 2
    assert not (output / "real_train.txt").exists()
    assert json.loads(conflicts.read_text())["status"] == "blocked"
    assert "Cannot preserve" in report.read_text()


def test_missing_x2ct_reference_still_writes_blocked_diagnostic(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference)
    (reference / "x2ct_train.txt").unlink()
    result, output, _, conflicts = run_audit(tmp_path, reference, "missing")
    assert result.returncode == 2, result.stderr
    assert not output.exists()
    data = json.loads(conflicts.read_text())
    assert data["versioned_reference"]["status"] == "not_run"
    assert "x2ct_train.txt" in data["reason"]


def test_unresolved_x2ct_series_does_not_pass_as_unrelated_patient(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference)
    (reference / "x2ct_train.txt").write_text("LIDC-IDRI-0013.unknown\n")
    result, output, _, conflicts = run_audit(tmp_path, reference, "unresolved")
    assert result.returncode == 2, result.stderr
    assert not output.exists()
    assert "unresolved X2CT" in json.loads(conflicts.read_text())["reason"]


def test_audit_repairs_more_than_three_patients_without_changing_stratum_quotas(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference, many_conflicts=True)

    result, output, _, conflicts = run_audit(tmp_path, reference, "many")

    assert result.returncode == 0, result.stderr
    data = json.loads(conflicts.read_text())
    assert data["versioned_reference"]["conflict_patient_count"] == 4
    assert data["repaired_reference"]["status"] == "ready"
    assert data["repaired_reference"]["patient_counts"]["real"]["test"] == 2
    assert data["repaired_reference"]["patient_counts"]["mixed"]["test"] == 4
    assert not set((output / "real_test.txt").read_text().splitlines()) & {"R0", "R1"}
    assert not set((output / "mixed_test.txt").read_text().splitlines()) & {"R0", "R1", "N0", "N1"}


def test_audit_reports_empty_conflict_sets_when_reference_is_clean(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference, clean=True)

    result, _, _, conflicts = run_audit(tmp_path, reference, "clean")

    assert result.returncode == 0, result.stderr
    data = json.loads(conflicts.read_text())
    assert data["versioned_reference"]["conflicts"] == []
    assert data["repaired_reference"]["moves"] == []
    assert data["first_attempt"]["status"] == "not_run"


def test_canonical_patient_id_collapses_lidc_series_suffixes(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference)
    (reference / "x2ct_train.txt").write_text(
        "LIDC-IDRI-0013.20000101.1234.1\n", encoding="utf-8"
    )
    (reference / "real_test.txt").write_text("LIDC-IDRI-0013\nR1\n", encoding="utf-8")
    (reference / "real_train.txt").write_text("R2\nR3\n", encoding="utf-8")
    (reference / "mixed_test.txt").write_text(
        "LIDC-IDRI-0013\nR1\nN0\nN1\n", encoding="utf-8"
    )
    (reference / "synthetic_test.txt").write_bytes((reference / "mixed_test.txt").read_bytes())
    (reference / "mixed_train.txt").write_text("R2\nR3\nN2\nN3\n", encoding="utf-8")
    (reference / "synthetic_train.txt").write_bytes((reference / "mixed_train.txt").read_bytes())

    result, output, _, conflicts = run_audit(tmp_path, reference, "series")

    assert result.returncode == 0, result.stderr
    data = json.loads(conflicts.read_text())
    assert any(row["patient"] == "LIDC-IDRI-0013" for row in data["versioned_reference"]["conflicts"])
    assert "LIDC-IDRI-0013" not in (output / "real_test.txt").read_text()


def test_first_attempt_inventory_is_separate_and_lists_conflicting_files(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference)
    names = [f"A{index}" for index in range(10)] + [f"D{index}" for index in range(10)]
    x2ct_train = reference / "x2ct_train.txt"
    x2ct_train.write_text(x2ct_train.read_text() + "".join(f"{name}\n" for name in names))
    real_root, derived_root = tmp_path / "real", tmp_path / "derived"
    for root, prefix in ((real_root, "A"), (derived_root, "D")):
        for index in range(10):
            sample = root / f"{prefix}{index}"
            sample.mkdir(parents=True)
            (sample / "sample.h5").write_bytes(b"")

    result, _, _, conflicts = run_audit(
        tmp_path,
        reference,
        "inventory",
        ("--real-root", str(real_root), "--derived-root", str(derived_root), "--test-size", "0.2"),
    )

    assert result.returncode == 0, result.stderr
    data = json.loads(conflicts.read_text())
    assert data["first_attempt"]["status"] == "audited"
    assert data["first_attempt"]["conflict_patient_count"] > 0
    assert data["versioned_reference"]["conflict_patient_count"] == 2
    assert data["repaired_reference"]["status"] == "ready"
    first_conflict = data["first_attempt"]["conflicts"][0]
    assert first_conflict["physical_file_count"] >= 1
    assert first_conflict["files"]


def test_first_attempt_groups_different_hdf5_series_for_one_patient(tmp_path):
    reference = tmp_path / "reference"
    write_reference(reference, clean=True)
    patient = "LIDC-IDRI-0013"
    c_train = reference / "x2ct_train.txt"
    c_train.write_text(c_train.read_text() + f"{patient}.20000101.999.1\n", encoding="utf-8")
    real_root, derived_root = tmp_path / "real", tmp_path / "derived"
    real_sample = real_root / "REAL-001"
    real_sample.mkdir(parents=True)
    (real_sample / "real.h5").write_bytes(b"")
    for series in ("20000101.111.1", "20000101.222.1", "20000101.333.1"):
        sample = derived_root / f"{patient}.{series}"
        sample.mkdir(parents=True)
        (sample / "sample.h5").write_bytes(b"")

    result, _, _, conflicts = run_audit(
        tmp_path,
        reference,
        "series-inventory",
        ("--real-root", str(real_root), "--derived-root", str(derived_root), "--test-size", "0.67"),
    )

    assert result.returncode == 0, result.stderr
    data = json.loads(conflicts.read_text())
    patient_conflict = next(
        row for row in data["first_attempt"]["conflicts"] if row["patient"] == patient
    )
    assert len(patient_conflict["internal_test_entries"]) == 4
    assert patient_conflict["physical_file_count"] == 2


def test_lidc_revision_keeps_existing_membership_and_applies_only_required_moves():
    module = runpy.run_path(str(SCRIPT))
    apply_revision = module["apply_lidc_revision"]
    excluded = [
        "ACRIN-NSCLC-FDG-PET-134",
        "ACRIN-NSCLC-FDG-PET-164",
        "AP-2BGM",
        "AP-ANXW",
        "COVID-19-AR-16406502",
    ]
    lidc = [f"LIDC-IDRI-{index:04}" for index in range(1, 198)]
    real_test = set(lidc[:16] + excluded[1:])
    real_train = set(lidc[16:] + [excluded[0]])
    x2ct_train = set(sorted(real_train & set(lidc))[:-6])
    nonreal = [f"SYN-{index:04}" for index in range(2026)]
    nonreal_test = set(nonreal[:202])
    nonreal_train = set(nonreal[202:])
    patient_of = {patient: patient for patient in lidc + excluded + nonreal}
    outputs = {
        "real_train.txt": sorted(real_train),
        "real_test.txt": sorted(real_test),
        "synthetic_train.txt": sorted(real_train | nonreal_train),
        "synthetic_test.txt": sorted(real_test | nonreal_test),
        "mixed_train.txt": sorted(real_train | nonreal_train),
        "mixed_test.txt": sorted(real_test | nonreal_test),
    }

    def make_plan(reverse=False):
        entries = {name: list(values) for name, values in outputs.items()}
        if reverse:
            entries = {name: list(reversed(values)) for name, values in entries.items()}
        return {"outputs": entries, "patient_of": patient_of, "x2ct_train": x2ct_train}

    first, reordered = make_plan(), make_plan(reverse=True)
    apply_revision(first)
    apply_revision(reordered)

    assert first["outputs"] == reordered["outputs"]
    assert len(first["outputs"]["real_train.txt"]) == 177
    assert len(first["outputs"]["real_test.txt"]) == 20
    assert set(first["outputs"]["real_test.txt"]) - set(first["cohort_promotions"]) == set(lidc[:16])
    assert len(first["cohort_promotions"]) == 4
    assert not set(first["outputs"]["real_train.txt"] + first["outputs"]["real_test.txt"]) & set(excluded)
    assert first["outputs"]["synthetic_train.txt"] == first["outputs"]["mixed_train.txt"]
    assert first["outputs"]["synthetic_test.txt"] == first["outputs"]["mixed_test.txt"]
    assert len(first["outputs"]["mixed_test.txt"]) == 222
    assert len(first["outputs"]["mixed_train.txt"]) == 2001
    assert first["quota_moves"] == []
    assert set(first["outputs"]["mixed_test.txt"]) & x2ct_train == set()
    assert all(set(excluded).isdisjoint(entries) for entries in first["outputs"].values())


def test_historical_inventory_does_not_require_excluded_hdf5(tmp_path):
    module = runpy.run_path(str(SCRIPT))
    retained = tmp_path / "LIDC-IDRI-0001"
    retained.mkdir()
    (retained / "sample.h5").touch()
    first = module["split_inventory"](tmp_path, 0.5, 42, "real", historical=True)
    for patient in module["COHORT_EXCLUSIONS"]:
        folder = tmp_path / patient
        folder.mkdir()
        (folder / "sample.h5").touch()
    second = module["split_inventory"](tmp_path, 0.5, 42, "real", historical=True)
    assert (first["train"], first["test"]) == (second["train"], second["test"])
    assert not module["COHORT_EXCLUSIONS"] & first["files_by_sample"].keys()


def test_generate_is_identical_for_empty_and_existing_output_directories(tmp_path, monkeypatch):
    module = runpy.run_path(str(SCRIPT))
    excluded = [
        "ACRIN-NSCLC-FDG-PET-134",
        "ACRIN-NSCLC-FDG-PET-164",
        "AP-2BGM",
        "AP-ANXW",
        "COVID-19-AR-16406502",
    ]
    lidc = [f"LIDC-IDRI-{index:04}" for index in range(1, 198)]
    real_test = set(lidc[:16] + excluded[1:])
    real_train = set(lidc[16:] + [excluded[0]])
    x2ct_train = set(sorted(real_train & set(lidc))[:-6])
    nonreal = [f"SYN-{index:04}" for index in range(2026)]
    nonreal_test = set(nonreal[:202])
    nonreal_train = set(nonreal[202:])
    attempts = {
        "real": {"train": real_train, "test": real_test, "files_by_sample": {}},
        "synthetic": {
            "train": real_train | nonreal_train,
            "test": real_test | nonreal_test,
            "files_by_sample": {},
        },
        "mixed": {
            "train": real_train | nonreal_train,
            "test": real_test | nonreal_test,
            "files_by_sample": {},
        },
    }
    monkeypatch.setitem(
        module["generate"].__globals__, "first_attempt_from_inventories", lambda *args, **kwargs: attempts
    )
    baseline = "".join(
        f"{entry}\n"
        for variant in ("real", "synthetic", "mixed")
        for split in ("train", "test")
        for entry in sorted(attempts[variant][split])
    ).encode()
    monkeypatch.setitem(module["generate"].__globals__, "HISTORICAL_SPLITS_SHA256", hashlib.sha256(baseline).hexdigest())
    reference = tmp_path / "official-x2ct"
    reference.mkdir()
    (reference / "x2ct_train.txt").write_bytes(b"Ctrain\r\n")
    (reference / "x2ct_test.txt").write_bytes(b"Ctest\r\n")
    output = tmp_path / "output"
    args = argparse.Namespace(
        real_root="unused-real-root",
        derived_root="unused-derived-root",
        x2ct_reference_dir=reference,
        output_dir=output,
        report=tmp_path / "audit.md",
        conflicts=tmp_path / "conflicts.json",
    )

    with monkeypatch.context() as invalid:
        invalid.setitem(module["generate"].__globals__, "HISTORICAL_SPLITS_SHA256", "invalid")
        with pytest.raises(ValueError, match="did not reproduce"):
            module["generate"](args)
        assert not output.exists()
    assert module["generate"](args) == 0
    first = {path.name: path.read_bytes() for path in output.glob("*.txt")}
    assert module["generate"](args) == 0
    second = {path.name: path.read_bytes() for path in output.glob("*.txt")}

    historical_output = tmp_path / "historical-output"
    historical_output.mkdir()
    for variant, split_data in attempts.items():
        for split in ("train", "test"):
            (historical_output / f"{variant}_{split}.txt").write_text(
                "".join(f"{entry}\n" for entry in sorted(split_data[split])), encoding="utf-8"
            )
    for name in ("x2ct_train.txt", "x2ct_test.txt"):
        (historical_output / name).write_bytes((reference / name).read_bytes())
    args.output_dir = historical_output
    assert module["generate"](args) == 0
    historical = {path.name: path.read_bytes() for path in historical_output.glob("*.txt")}

    assert first == second
    assert first == historical
    assert first["x2ct_train.txt"] == b"Ctrain\r\n"
    assert first["x2ct_test.txt"] == b"Ctest\r\n"
    assert len(first) == 8
