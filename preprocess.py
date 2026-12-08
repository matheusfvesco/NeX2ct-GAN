"""
Preprocesses and filters the datasets of CT scans and X-rays.

This script filters a dataset of patients with associated CT scans and/or X-rays,
and writes summary statistics and individual patient data to disk in CSV and HDF5 formats.
"""

from lib.dicom import (
    CTScanDirectory,
    SingleViewXRayDirectory,
    MultiviewXRayDirectory,
)
from lib.io import PatientDataStorer
from lib.data.dicom import DicomDataset
from lib.data.audit import EventJournal, preprocessing_subset_report
from lib.data.inventory import (
    SUBSET_ALGORITHM,
    SUBSET_SEED,
    plan_preprocessing_subset,
    preprocessing_subset_context,
    record_preprocessing_subset_outcome,
)
from lib.logging import setup_logger
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
from tqdm import tqdm
import argparse
import csv
import hashlib


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subset_options = parser.add_mutually_exclusive_group()
    subset_options.add_argument(
        "--subset", nargs="?", const="3", metavar="X",
        help="Create an isolated diagnostic dataset with up to X patients per source (default: 3)",
    )
    subset_options.add_argument(
        "--subset-patients", metavar="ID1,ID2,...",
        help="Create an isolated diagnostic dataset for the specified patient IDs",
    )
    args = parser.parse_args(argv)
    patient_ids = None
    if args.subset_patients is not None:
        patient_ids = {patient.strip() for patient in args.subset_patients.split(",")}
        if "" in patient_ids:
            parser.error("--subset-patients requires a comma-separated list of non-empty IDs")
    is_subset = args.subset is not None or patient_ids is not None
    if args.subset is not None:
        try:
            args.subset = int(args.subset)
        except ValueError:
            parser.error("--subset requires a positive integer")
        if args.subset <= 0:
            parser.error("--subset requires a positive integer")

    run_id = datetime.now(timezone.utc).isoformat()
    subset_run_dir = None
    if is_subset:
        subset_run_dir = Path("output/preprocess/subset") / run_id.replace(":", "-")
        subset_run_dir.mkdir(parents=True)

    # Setup logger
    logger = setup_logger(
        logger_name="preprocess" if subset_run_dir is None else f"preprocess-subset-{subset_run_dir.name}",
        experiment_name="creating gan dataset",
        filename_comment="preprocess",
        log_dir=subset_run_dir / "logs" if is_subset else "logs",
    )

    DATA_ROOT = Path("data")
    SAVE_ROOT = Path("output/preprocess/GAN-dataset-complete-clipped-shifted")
    DATASETS = ["MIDRC-RICORD-1A", "MIDRC-RICORD-1C", "LIDC-IDRI"]
    DATASETS = ["gan_dataset"]

    if is_subset:
        SAVE_ROOT = subset_run_dir / "GAN-dataset"
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    subset_plan = None
    event_journal = None
    if is_subset:
        event_journal = EventJournal(SAVE_ROOT.parent / "audit" / "events.jsonl", batch=True)
        subset_plan = plan_preprocessing_subset(
            DATA_ROOT, DATASETS, args.subset, event_journal, patient_ids=patient_ids,
        )
        subset_plan["event_journal"] = event_journal

    dataset = DicomDataset(
        root_dir=DATA_ROOT, accepted_datasets=DATASETS, logger=logger,
        subset_plan=subset_plan,
    )

    dataset.load()

    # Prints and writes Patient and basic data availability for each patient on disk
    # before filtering them
    counts = defaultdict(int)
    data_summary = []
    logger.info("Acquiring per patient statistics...")

    for patient in dataset:
        ct_scans: list[CTScanDirectory] = dataset[patient]["cts"]
        singleview_dirs: list[SingleViewXRayDirectory] = dataset[patient]["xrays"]
        multiview_dirs: list[MultiviewXRayDirectory] = dataset[patient]["multiview"]
        data_summary.append(
            {
                "patient": patient,
                "total_number_of_cts": len(ct_scans),  # CTs
                "number_of_valid_cts": len([x for x in ct_scans if x.is_valid_scan]),
                "number_of_valid_axial_cts": len(
                    [x for x in ct_scans if x.is_valid_axial_scan]
                ),
                "number_of_axial_cts": len([x for x in ct_scans if x.is_axial]),
                # singleviews
                "total_number_of_singleview_xrays": len(singleview_dirs),
                "number_of_frontal_singleview_xrays": len(
                    [x for x in singleview_dirs if x.is_frontal]
                ),
                "number_of_lateral_singleview_xrays": len(
                    [x for x in singleview_dirs if x.is_lateral]
                ),
                # multiviews
                "total_number_of_multiview_xrays": len(multiview_dirs),
                "number_of_both_views_available_multiview_xrays": len(
                    [x for x in multiview_dirs if x.has_both_views]
                ),
                "number_of_frontal_multiview_xrays": len(
                    [x for x in multiview_dirs if x.has_frontal]
                ),
                "number_of_lateral_multiview_xrays": len(
                    [x for x in multiview_dirs if x.has_lateral]
                ),
                "is_paired_patient": True
                if ct_scans and (singleview_dirs or multiview_dirs)
                else False,
            }
        )
    logger.info("Finished!\n\n")

    logger.info(
        f"Writing per patient summary to {SAVE_ROOT.parent / 'raw_data_summary.csv'}..."
    )
    with open(SAVE_ROOT.parent / "raw_data_summary.csv", "w") as f:
        if data_summary:
            raw_summary_fields = data_summary[0].keys()
        elif is_subset:
            raw_summary_fields = ["patient"]
        else:
            raw_summary_fields = data_summary[0].keys()
        writer = csv.DictWriter(f=f, fieldnames=raw_summary_fields, delimiter=";")
        writer.writeheader()
        writer.writerows(data_summary)
    logger.info("Success!\n\n")

    logger.debug("Counting full dataset statistics for printing...")
    for patient in dataset:
        counts["total_patients"] += 1
        ct_scans: list[CTScanDirectory] = dataset[patient]["cts"]
        singleview_dirs: list[SingleViewXRayDirectory] = dataset[patient]["xrays"]
        multiview_dirs: list[MultiviewXRayDirectory] = dataset[patient]["multiview"]

        if ct_scans and (singleview_dirs or multiview_dirs):
            counts["paired_patients"] += 1

        if singleview_dirs or multiview_dirs:
            counts["at_least_one_xray"] += 1
            if singleview_dirs and multiview_dirs:
                counts["has_singleview_and_multiview"] += 1

            if len(singleview_dirs) > 1:
                counts["more_than_one_singleview"] += 1

            if len(multiview_dirs) > 1:
                counts["more_than_one_multiview"] += 1

        if ct_scans:
            counts["at_least_one_ct"] += 1
            if len(ct_scans) > 1:
                counts["more_than_one_CT"] += 1

        if ct_scans and "LIDC-IDRI" in ct_scans[0].dataset:
            counts["LIDC_IDRI_CT_scans"] += 1

        if ct_scans and "LIDC-IDRI" not in ct_scans[0].dataset:
            counts["RICORD_CT_scans"] += 1

        if (
            ct_scans
            and (singleview_dirs or multiview_dirs)
            and "LIDC-IDRI" in ct_scans[0].dataset
        ):
            counts["LIDC_IDRI_paired_patients"] += 1

        if (
            ct_scans
            and (singleview_dirs or multiview_dirs)
            and "LIDC-IDRI" not in ct_scans[0].dataset
        ):
            counts["RICORD_paired_patients"] += 1
    logger.debug("Finished!\n\n")

    logger.debug("Counts:")
    for count in counts:
        logger.debug(f"{count}: {counts[count]}")
    logger.debug("Finished!\n\n")

    # filters dataset
    dataset.filter_dataset()
    subset_summary = subset_plan["summary"] if subset_plan is not None else None

    source_root = Path(__file__).resolve().parent
    selection_context = {
        "annotation_path": dataset.selection_annotation_path,
        "annotation_sha256": dataset.selection_annotation_sha256,
        "datasets": list(DATASETS), "compression": "lzf", "seed": None,
        "selection_policy": "unchanged_legacy_ordering_and_multiview_preference",
        "processing_source_sha256": {
            name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
            for name in ("preprocess.py", "lib/dicom.py", "lib/io.py", "lib/data/dicom.py",
                         "lib/data/cohort.py", "lib/data/audit.py", "lib/data/temporal.py", "lib/data/respiratory.py",
                         "lib/utils/dicom.py", "lib/process/preprocess.py", "lib/process/drr.py")
        },
    }
    selection_context.update(
        preprocessing_subset_context(
            subset_plan, args.subset, source_root,
            selection_context["processing_source_sha256"],
        )
    )

    # Prints and writes Patient and basic data availability for each patient on disk
    # after filtering them.
    counts = defaultdict(int)
    data_summary = []

    logger.info("Acquiring per patient statistics (after filter)...")
    for patient in dataset:
        ct_scans: list[CTScanDirectory] = dataset[patient]["cts"]
        singleview_dirs: list[SingleViewXRayDirectory] = dataset[patient]["xrays"]
        multiview_dirs: list[MultiviewXRayDirectory] = dataset[patient]["multiview"]
        data_summary.append(
            {
                "patient": patient,
                "total_number_of_cts": len(ct_scans),  # CTs
                "number_of_valid_cts": len([x for x in ct_scans if x.is_valid_scan]),
                "number_of_valid_axial_cts": len(
                    [x for x in ct_scans if x.is_valid_axial_scan]
                ),
                "number_of_axial_cts": len([x for x in ct_scans if x.is_axial]),
                # singleviews
                "total_number_of_singleview_xrays": len(singleview_dirs),
                "number_of_frontal_singleview_xrays": len(
                    [x for x in singleview_dirs if x.is_frontal]
                ),
                "number_of_lateral_singleview_xrays": len(
                    [x for x in singleview_dirs if x.is_lateral]
                ),
                # multiviews
                "total_number_of_multiview_xrays": len(multiview_dirs),
                "number_of_both_views_available_multiview_xrays": len(
                    [x for x in multiview_dirs if x.has_both_views]
                ),
                "number_of_frontal_multiview_xrays": len(
                    [x for x in multiview_dirs if x.has_frontal]
                ),
                "number_of_lateral_multiview_xrays": len(
                    [x for x in multiview_dirs if x.has_lateral]
                ),
                "is_paired_patient": True
                if ct_scans and (singleview_dirs or multiview_dirs)
                else False,
            }
        )
    logger.info("Finished!\n\n")

    logger.info(
        f"Writing per patient summary to {SAVE_ROOT.parent / 'filtered_data_summary.csv'}..."
    )
    with open(SAVE_ROOT.parent / "filtered_data_summary.csv", "w") as f:
        filtered_summary_fields = ["patient"] if is_subset and not data_summary else data_summary[0].keys()
        writer = csv.DictWriter(
            f=f, fieldnames=filtered_summary_fields, delimiter=";"
        )
        writer.writeheader()
        writer.writerows(data_summary)
    logger.info("Finished!\n\n")

    logger.debug("Counting full dataset statistics for printing (after filter)...")
    for patient in dataset:
        counts["total_patients"] += 1
        ct_scans: list[CTScanDirectory] = dataset[patient]["cts"]
        singleview_dirs: list[SingleViewXRayDirectory] = dataset[patient]["xrays"]
        multiview_dirs: list[MultiviewXRayDirectory] = dataset[patient]["multiview"]

        if ct_scans and (singleview_dirs or multiview_dirs):
            counts["paired_patients"] += 1

        if singleview_dirs or multiview_dirs:
            counts["at_least_one_xray"] += 1
            if singleview_dirs and multiview_dirs:
                counts["has_singleview_and_multiview"] += 1

            if len(singleview_dirs) > 1:
                counts["more_than_one_singleview"] += 1

            if len(multiview_dirs) > 1:
                counts["more_than_one_multiview"] += 1

        if ct_scans:
            counts["at_least_one_ct"] += 1
            if len(ct_scans) > 1:
                counts["more_than_one_CT"] += 1

        if ct_scans and "LIDC-IDRI" in ct_scans[0].dataset:
            counts["LIDC_IDRI_CT_scans"] += 1

        if ct_scans and "LIDC-IDRI" not in ct_scans[0].dataset:
            counts["RICORD_CT_scans"] += 1

        if (
            ct_scans
            and (singleview_dirs or multiview_dirs)
            and "LIDC-IDRI" in ct_scans[0].dataset
        ):
            counts["LIDC_IDRI_paired_patients"] += 1

        if (
            ct_scans
            and (singleview_dirs or multiview_dirs)
            and "LIDC-IDRI" not in ct_scans[0].dataset
        ):
            counts["RICORD_paired_patients"] += 1
    logger.debug("Finished!\n\n")

    logger.debug("Counts:")
    for count in counts:
        logger.debug(f"{count}: {counts[count]}")
    logger.debug("Finished!\n\n")

    processing_failures = []
    writing_progress_bar = tqdm(total=len(dataset.keys()))
    if hashlib.sha256(Path(dataset.selection_annotation_path).read_bytes()).hexdigest() != dataset.selection_annotation_sha256:
        raise ValueError("Original patient selection annotations changed before generation; processing blocked")

    logger.info("Writing dataset to disk in hdf5 format...")
    for patient in dataset:
        logger.debug(f"Processing {patient}...")
        writing_progress_bar.set_description(
            f"Writing {patient}..."
        )  # update the progress bar description to show which patient we are currently processing
        writing_progress_bar.update()
        if not dataset[patient]["cts"]:
            logger.debug("No CT scans found for this patient. Skipping...")
            row = dataset.audit.patients_by_id.get(patient)
            if row is not None:
                row.update(processing_status="not_attempted", processing_reason="no_ct")
            record_preprocessing_subset_outcome(
                subset_plan, patient, "discarded", event_journal,
                "generation", "no_ct", durable=True,
            )
            continue

        patient_output_file = SAVE_ROOT / patient / "ct_xray_data.h5"
        if (
            patient_output_file.exists()
        ):  # if the file already exists, skip it to avoid overwriting
            logger.debug(f"'{patient_output_file}' already exists. Skipping...")
            row = dataset.audit.patients_by_id.get(patient)
            if row is not None:
                row.update(processing_status="existing_output_not_verified", output_path=str(patient_output_file),
                           metadata_status="not_verified")
            record_preprocessing_subset_outcome(
                subset_plan, patient, "discarded", event_journal,
                "generation", "existing_output_not_verified", durable=True,
            )
            continue
        logger.debug("Writing patient data to disk...")
        try:
            # passes logger tool to the storer
            storer = PatientDataStorer(
                patient_id=patient,
                patient_data_dictionary=dataset[patient],
                logger=logger,
            )
            storer.audit = dataset.audit
            storer.run_id = run_id
            storer.selection_context = selection_context
            storer.store_to_file(dirpath=SAVE_ROOT, compression="lzf")
            logger.debug("Finished writing patient data to disk.")
        except Exception as e:
            logger.error(
                f"An exception ocurred while processing the patient. Exception: {e}"
            )
            processing_failures.append(patient)
            row = dataset.audit.patients_by_id.get(patient)
            if row is not None:
                row.update(processing_status="processing_failed", processing_error=str(e))
            record_preprocessing_subset_outcome(
                subset_plan, patient, "failed", event_journal,
                "generation", str(e), durable=True,
            )
            for row in dataset.audit.series_by_patient[patient] + dataset.audit.files_by_patient[patient]:
                if row.get("selection_status") == "selected":
                    row.update(processing_status="processing_failed")
        else:
            record_preprocessing_subset_outcome(
                subset_plan, patient, "succeeded", event_journal,
                "generation", durable=True,
            )

        logger.debug("Clearing cache...")
        ct_scans: list[CTScanDirectory] = dataset[patient]["cts"]
        for ct_scan in ct_scans:
            ct_scan.cache.clear()
        singleview_dirs: list[SingleViewXRayDirectory] = dataset[patient]["xrays"]
        for singleview_dir in singleview_dirs:
            singleview_dir.cache.clear()
        multiview_dirs: list[MultiviewXRayDirectory] = dataset[patient]["multiview"]
        for multiview_dir in multiview_dirs:
            multiview_dir.cache.clear()
        logger.debug(f"Finished processing {patient}!\n")
    logger.info("Finished!\n\n")

    writing_progress_bar.close()
    if event_journal is not None:
        event_journal.log_subset_summary(logger, subset_summary)
    if patient_ids is not None:
        for patient in sorted(patient_ids):
            outcome = subset_plan.get("outcomes", {}).get(patient, "pending")
            if outcome != "succeeded":
                logger.warning("Requested patient %s was not processed (%s); see subset audit events",
                               patient, outcome)

    # TODO access the hdf5 and ensure the stats remain the same, like
    # total number of paired patients.
    counts = defaultdict(int)
    logger.debug("Accessing h5 dataset and validating statistics...")
    for patient in dataset:
        counts["total_patients"] += 1
        ct_scans: list[CTScanDirectory] = dataset[patient]["cts"]
        singleview_dirs: list[SingleViewXRayDirectory] = dataset[patient]["xrays"]
        multiview_dirs: list[MultiviewXRayDirectory] = dataset[patient]["multiview"]

        if ct_scans and (singleview_dirs or multiview_dirs):
            counts["paired_patients"] += 1

        if singleview_dirs or multiview_dirs:
            counts["at_least_one_xray"] += 1

        if ct_scans:
            counts["at_least_one_ct"] += 1

        if ct_scans and "LIDC-IDRI" in ct_scans[0].dataset:
            counts["LIDC_IDRI_CT_scans"] += 1

        if ct_scans and "LIDC-IDRI" not in ct_scans[0].dataset:
            counts["RICORD_CT_scans"] += 1

        if (
            ct_scans
            and (singleview_dirs or multiview_dirs)
            and "LIDC-IDRI" in ct_scans[0].dataset
        ):
            counts["LIDC_IDRI_paired_patients"] += 1

        if (
            ct_scans
            and (singleview_dirs or multiview_dirs)
            and "LIDC-IDRI" not in ct_scans[0].dataset
        ):
            counts["RICORD_paired_patients"] += 1
    logger.debug("Finished!\n\n")

    logger.debug("Counts:")
    for count in counts:
        logger.debug(f"{count}: {counts[count]}")
    logger.debug("Finished!\n\n")

    try:
        reference_unchanged = hashlib.sha256(Path(dataset.selection_annotation_path).read_bytes()).hexdigest() == dataset.selection_annotation_sha256
    except OSError:
        reference_unchanged = False
    selection_preservation = {**dataset.selection_preservation, "reference_bytes_unchanged": reference_unchanged}
    if not reference_unchanged:
        selection_preservation["status"] = "blocked_reference_changed"
    if event_journal is not None:
        event_journal.consolidate(SAVE_ROOT.parent / "audit" / "events.json")
    diagnostic_report, has_subset_issues = preprocessing_subset_report(
        subset_plan, args.subset, selection_context.get("subset_algorithm", SUBSET_ALGORITHM),
        selection_context.get("subset_seed", SUBSET_SEED),
        SAVE_ROOT.parent / "audit" / "events.json",
    )
    dataset.audit.persist_run_report(
        {
            "schema_version": 1,
            "run_id": run_id,
            "status": "blocked_reference_changed" if not reference_unchanged else (
                "partially_succeeded" if processing_failures or has_subset_issues else "succeeded"
            ),
            "processing_failures": sorted(processing_failures),
            **diagnostic_report,
            "selection_context": selection_context,
            "selection": {
                "annotation_path": str((DATA_ROOT / "patient-selection-annotation.json").resolve()),
                "annotation_sha256": dataset.selection_annotation_sha256,
                "patients": [
                    {"patient_id": patient, "annotation": status}
                    for patient, status in sorted(dataset.selection_annotations.items())
                ],
            },
            "source_root": str(DATA_ROOT.resolve()),
            "output_root": str(SAVE_ROOT.resolve()),
            "selection_preservation": selection_preservation,
        },
        SAVE_ROOT.parent / "audit",
    )
    logger.info("Preprocessing finished!")


if __name__ == "__main__":
    main()
