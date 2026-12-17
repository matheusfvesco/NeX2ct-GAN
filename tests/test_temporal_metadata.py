"""Synthetic metadata regressions; no image decoding or real dataset required."""

from datetime import date, datetime, timezone

import pytest

from lib.data.temporal import (
    is_lidc_collection, observed_interval, parse_acquisition_time, resolve_acquisition_observation,
    summarize_ct_acquisition,
)
from lib.data.selection import select_exams, selected_intervals


def test_resolved_acquisition_prefers_agreed_day_and_best_valid_precision():
    cases = [
        ({"AcquisitionDateTime": "20240101", "AcquisitionDate": "20240101", "AcquisitionTime": "1200"},
         ("2024-01-01", "minute", "AcquisitionDate+AcquisitionTime", "valid")),
        ({"AcquisitionDateTime": "20240102", "AcquisitionDate": "20240101", "AcquisitionTime": "120000"},
         ("2024-01-01", "second", "AcquisitionDate+AcquisitionTime", "conflict")),
        ({"AcquisitionDateTime": "20240101120000", "AcquisitionDate": "20240101", "AcquisitionTime": "130000"},
         ("2024-01-01", "second", "AcquisitionDateTime", "conflict")),
        ({"AcquisitionDateTime": "2024010112", "AcquisitionDate": "20240101", "AcquisitionTime": "bad"},
         ("2024-01-01", "hour", "AcquisitionDateTime", "valid")),
        ({"AcquisitionDate": "20240101", "AcquisitionTime": "bad"},
         ("2024-01-01", "day", "AcquisitionDate", "valid")),
        ({"AcquisitionDateTime": "202401", "AcquisitionDate": "202401", "AcquisitionTime": None},
         (None, "month", "AcquisitionDateTime", "partial")),
        ({"AcquisitionTime": "120000"}, (None, None, None, "invalid")),
        ({"AcquisitionDateTime": "20240101120000", "TimezoneOffsetFromUTC": "+9999"},
         ("2024-01-01", "day", "AcquisitionDateTime", "valid")),
    ]
    for fields, expected in cases:
        resolved = resolve_acquisition_observation({"metadata": fields})
        actual = (resolved["calendar_date"], resolved["precision"], resolved["source"], resolved["status"])
        assert actual == expected


def test_resolved_acquisition_withholds_datetime_when_timezone_comparison_is_ambiguous():
    resolved = resolve_acquisition_observation({"metadata": {
        "AcquisitionDateTime": "20240101120000+0000",
        "AcquisitionDate": "20240101", "AcquisitionTime": "130000",
    }})
    assert resolved["calendar_date"] == "2024-01-01"
    assert resolved["source_comparison"] == "incomparable_timezone"
    assert resolved["timezone_status"] == "ambiguous"
    assert resolved["acquisition_datetime"] is None
    assert resolved["precision"] == "day"


def test_exploratory_audit_requires_a_ct_series_reference():
    from lib.data.audit import resolve_audit_temporal_fields

    sample = {"collection": "LIDC-IDRI", "ct": {"metadata": {"AcquisitionDate": "20240101"}},
              "frontal": {"metadata": {"AcquisitionDate": "20240102"}}}
    report = {"samples": [sample]}
    resolve_audit_temporal_fields(report)
    assert sample["exploratory_intervals"]["frontal_minus_ct"]["reason"] == "ct_reference_unavailable"
    sample["ct"]["temporal_scope"] = "series"
    resolve_audit_temporal_fields(report)
    assert sample["exploratory_intervals"]["frontal_minus_ct"]["calendar_days_signed"] == 1


@pytest.mark.parametrize("label", ["LIDC-IDRI", "b'LIDC-IDRI '"])
def test_lidc_collection_labels_include_canonical_and_legacy(label):
    assert is_lidc_collection(label)


@pytest.mark.parametrize(("raw", "precision", "parsed"), [
    ("2024", "year", None),
    ("202402", "month", None),
    ("20240229", "day", date(2024, 2, 29)),
    ("2024022912", "hour", datetime(2024, 2, 29, 12)),
    ("202402291234", "minute", datetime(2024, 2, 29, 12, 34)),
    ("20240229123456", "second", datetime(2024, 2, 29, 12, 34, 56)),
    ("20240229123456.1", "microsecond", datetime(2024, 2, 29, 12, 34, 56, 100000)),
])
def test_dt_precision_is_not_invented(raw, precision, parsed):
    result = parse_acquisition_time({"AcquisitionDateTime": raw})
    assert result["precision"] == precision
    assert result["parsed"] == parsed
    assert result["status"] != "invalid"


@pytest.mark.parametrize("raw", ["0000", "202413", "20230229", "2024010124", "202401011260", "202401011234.5", "20240101123456+1260", "20240101123456-1300", "20240101123456+1401"])
def test_invalid_partial_dates_times_and_offsets_are_reported(raw):
    result = parse_acquisition_time({"AcquisitionDateTime": raw})
    assert result["status"] == "invalid"
    assert result["parsed"] is None
    assert result["error"]


@pytest.mark.parametrize("source", [
    {"AcquisitionDateTime": "20240101123000+0200"},
    {"AcquisitionDateTime": "20240101123000", "TimezoneOffsetFromUTC": "+0200"},
    {"AcquisitionDate": "20240101", "AcquisitionTime": "123000", "TimezoneOffsetFromUTC": "+0200"},
])
def test_timezone_is_supported_for_each_acquisition_source(source):
    result = parse_acquisition_time(source)
    assert result["parsed"].astimezone(timezone.utc) == datetime(2024, 1, 1, 10, 30, tzinfo=timezone.utc)


def test_source_conflict_is_visible_and_forces_temporal_fallback():
    record = parse_acquisition_time({"AcquisitionDateTime": "20240101120000", "AcquisitionDate": "20240102", "AcquisitionTime": "120000"})
    assert record["status"] == "conflict"
    assert len(record["sources"]) == 2
    ct = {"path": "ct", "slice_count": 30, "time_status": record["status"], "time_precision": record["precision"], "acquisition_datetime": record["parsed"]}
    view = {"path": "view", "acquisition_datetime": datetime(2024, 1, 1, 12), "time_precision": "second"}
    assert select_exams("temporal", [ct], [view], [view])["status"] == "temporal_fallback"


def test_consistent_sources_compare_at_common_precision_and_in_utc():
    record = parse_acquisition_time({"AcquisitionDateTime": "20240101120000.25+0200", "AcquisitionDate": "20240101", "AcquisitionTime": "100000", "TimezoneOffsetFromUTC": "+0000"})
    assert record["source_comparison"] == "consistent"


def test_bad_dt_falls_back_to_valid_da_tm_without_losing_error():
    record = parse_acquisition_time({"AcquisitionDateTime": "broken", "AcquisitionDate": "20240101", "AcquisitionTime": "12"})
    assert record["fallback_used"]
    assert record["precision"] == "hour"
    assert record["sources"][0]["status"] == "invalid"


def test_only_date_remains_date_and_intervals_use_days():
    record = parse_acquisition_time({"AcquisitionDate": "20240101"})
    assert type(record["parsed"]) is date
    selection = {"ct": {"acquisition_datetime": record["parsed"], "time_precision": "day"},
                 "frontal": {"acquisition_datetime": date(2024, 1, 3), "time_precision": "day"}}
    interval = selected_intervals(selection)["frontal_minus_ct"]
    assert (interval["value"], interval["unit"], interval["precision"]) == (2, "day", "day")


def test_missing_acquisition_never_uses_study_date_as_acquisition():
    record = parse_acquisition_time({"StudyDate": "20240101"})
    assert record["status"] == "missing"
    assert record["parsed"] is None
    assert record["alternatives"]["StudyDate"] == "20240101"


def test_local_wall_time_difference_is_preserved_without_claiming_absolute_time():
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({
        "AcquisitionDateTime": "20240101120000",
    })}
    rx = {"temporal": parse_acquisition_time({"AcquisitionDateTime": "20240101123000"})}
    result = observed_interval(ct, rx, {"source": "documented local clock", "local_time_comparable": True})
    assert result["status"] == "available"
    assert result["kind"] == "nominal_local_time"
    assert result["value"] == 1800
    assert observed_interval(ct, rx)["kind"] == "nominal_local_time"
    assert observed_interval({**ct, "temporal_summary": {"first_observed": None}}, rx)["reason"] == (
        "used_ct_acquisition_reference_unavailable"
    )
    assert observed_interval(ct, rx, {"source": "unknown", "local_time_comparable": False})["status"] == "unavailable"


def test_calendar_day_deltas_are_reported_for_all_pairs_without_comparability_evidence():
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({"AcquisitionDate": "20240510"})}
    frontal = {"temporal": parse_acquisition_time({"AcquisitionDate": "20240508"})}
    lateral = {"temporal": parse_acquisition_time({"AcquisitionDate": "20240511"})}

    frontal_minus_ct = observed_interval(ct, frontal)
    lateral_minus_ct = observed_interval(ct, lateral)
    lateral_minus_frontal = observed_interval(
        frontal, lateral, sign="lateral_minus_frontal",
    )

    assert [row["calendar_days_signed"] for row in (
        frontal_minus_ct, lateral_minus_ct, lateral_minus_frontal,
    )] == [-2, 1, 3]
    assert [row["calendar_days_absolute"] for row in (
        frontal_minus_ct, lateral_minus_ct, lateral_minus_frontal,
    )] == [2, 1, 3]
    assert all(row["seconds_signed"] is None for row in (
        frontal_minus_ct, lateral_minus_ct, lateral_minus_frontal,
    ))


@pytest.mark.parametrize("candidate", [
    {},
    {"temporal": parse_acquisition_time({"AcquisitionDate": "20240230"})},
    {"temporal": parse_acquisition_time({"AcquisitionDate": "2024"})},
])
def test_calendar_day_deltas_are_null_when_a_full_valid_date_is_unavailable(candidate):
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({"AcquisitionDate": "20240101"})}

    result = observed_interval(ct, candidate)

    assert result["calendar_days_signed"] is None
    assert result["calendar_days_absolute"] is None


@pytest.mark.parametrize("extra_fields", [
    {}, {"AcquisitionDateTime": "20240230120000"},
])
def test_calendar_days_survive_invalid_time_and_timezone_while_seconds_do_not(extra_fields):
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({
        "AcquisitionDate": "20240101", "AcquisitionTime": "1260", **extra_fields,
    })}
    rx = {"temporal": parse_acquisition_time({
        "AcquisitionDateTime": "20240103120000+0200",
    })}

    result = observed_interval(ct, rx)

    assert result["calendar_days_signed"] == 2
    assert result["calendar_days_absolute"] == 2
    assert result["seconds_signed"] is None
    assert result["seconds_absolute"] is None


def test_existing_temporal_result_fields_remain_available_with_calendar_deltas():
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({"AcquisitionDate": "20240101"})}
    rx = {"temporal": parse_acquisition_time({"AcquisitionDate": "20240103"})}

    result = observed_interval(ct, rx, {"source": "fixture", "calendar_comparable": True})

    assert result["value"] == 2
    assert result["unit"] == "day"
    assert result["precision"] == "day"
    assert result["kind"] == "calendar_date"


@pytest.mark.parametrize(("ct_raw", "rx_raw", "expected"), [
    ("20240101102159", "202401011020", -60),
    ("202401011020", "20240101102159", 60),
    ("2024010110", "20240101105959", 0),
    ("20240101120000.126", "20240101120000.13", 0.01),
])
def test_comparable_times_with_mixed_precision_are_truncated_to_common_precision(ct_raw, rx_raw, expected):
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({"AcquisitionDateTime": ct_raw})}
    rx = {"temporal": parse_acquisition_time({"AcquisitionDateTime": rx_raw})}

    result = observed_interval(ct, rx, {"source": "fixture", "local_time_comparable": True})

    assert result["seconds_signed"] == expected
    assert result["seconds_absolute"] == abs(expected)
    assert result["value"] == expected
    assert result["kind"] == "nominal_local_time"


def test_comparable_offsets_are_subtracted_after_common_precision_truncation():
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({
        "AcquisitionDateTime": "20240101102000+0200",
    })}
    rx = {"temporal": parse_acquisition_time({
        "AcquisitionDateTime": "2024010110+0100",
    })}

    result = observed_interval(ct, rx, {"source": "fixture", "instant_comparable": True})

    assert result["seconds_signed"] == 3600
    assert result["seconds_absolute"] == 3600
    assert result["calendar_days_signed"] == 0


def test_incompatible_naive_and_aware_times_leave_calendar_deltas_available():
    ct = {"temporal_scope": "series", "temporal": parse_acquisition_time({
        "AcquisitionDateTime": "20240101102000",
    })}
    rx = {"temporal": parse_acquisition_time({
        "AcquisitionDateTime": "20240101102100+0100",
    })}

    result = observed_interval(ct, rx, {"source": "fixture", "instant_comparable": True})

    assert result["calendar_days_signed"] == 0
    assert result["calendar_days_absolute"] == 0
    assert result["seconds_signed"] is None
    assert result["seconds_absolute"] is None


def test_original_patient_metadata_is_observed_without_using_age_fallback():
    from lib.data.temporal import observe_dataset

    recorded = observe_dataset({
        "PatientSex": "F", "PatientAge": "000Y", "ViewPosition": "AP",
    }, "image.dcm")
    missing = observe_dataset({}, "missing.dcm")

    assert {key: recorded["metadata"][key] for key in (
        "PatientSex", "PatientAge", "ViewPosition",
    )} == {"PatientSex": "F", "PatientAge": "000Y", "ViewPosition": "AP"}
    assert {key: missing["metadata"][key] for key in (
        "PatientSex", "PatientAge", "ViewPosition",
    )} == {"PatientSex": None, "PatientAge": None, "ViewPosition": None}
    assert missing["field_status"]["PatientAge"] == "missing"


def test_ct_temporal_summary_reports_observed_endpoints_not_confirmed_bounds():
    early = parse_acquisition_time({"AcquisitionDateTime": "20240101120000"})
    late = parse_acquisition_time({"AcquisitionDateTime": "20240101121500"})
    summary = summarize_ct_acquisition([late, early], 3)
    assert summary["first_observed"]["parsed"] == early["parsed"]
    assert summary["last_observed"]["parsed"] == late["parsed"]
    assert summary["instances_without_usable_time"] == 1
    assert summary["acquisition_start_confirmed"] is False
    assert summary["acquisition_end_confirmed"] is False


def test_frame_acquisition_datetime_is_observed_with_frame_origin():
    from lib.data.temporal import frame_acquisition_observations

    observations = frame_acquisition_observations({
        "PerFrameFunctionalGroupsSequence": [
            {"FrameContentSequence": [{"FrameAcquisitionDateTime": "20240101120000"}]},
            {"FrameAcquisitionDateTime": "20240101120500"},
        ],
    })
    assert [row["source"] for row in observations] == [
        "FrameAcquisitionDateTime", "FrameAcquisitionDateTime",
    ]
    assert [row["frame_index"] for row in observations] == [0, 1]
