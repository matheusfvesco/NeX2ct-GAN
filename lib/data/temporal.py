"""Tolerant acquisition timestamps with explicit precision and source conflicts.

Only acquisition attributes participate in selection. Calendar-only values are
dates, not acquisitions at midnight. Missing timezone remains unknown/local.
"""

import re
from datetime import date, datetime, timedelta, timezone


PRECISIONS = ("year", "month", "day", "hour", "minute", "second", "microsecond")
_DT = re.compile(r"(?P<calendar>\d{4}(?:\d{2}){0,5})(?:\.(?P<fraction>\d{1,6}))?(?P<offset>[+-]\d{4})?")
_TM = re.compile(r"\d{2}(?:\d{2}){0,2}(?:\.\d{1,6})?")


def _offset(text):
    if not text:
        return None
    if not re.fullmatch(r"[+-]\d{4}", text):
        raise ValueError(f"Invalid timezone offset {text!r}")
    hours, minutes = int(text[1:3]), int(text[3:5])
    total = hours * 60 + minutes
    if minutes > 59 or not (-720 <= (total if text[0] == "+" else -total) <= 840):
        raise ValueError(f"Timezone offset outside DICOM range: {text!r}")
    return timezone(timedelta(minutes=total if text[0] == "+" else -total))


def _parse_value(raw, inherited_offset):
    match = _DT.fullmatch(raw)
    if match is None:
        raise ValueError(f"Invalid DICOM acquisition value {raw!r}")
    calendar, fraction, explicit_offset = match.group("calendar", "fraction", "offset")
    if fraction and len(calendar) != 14:
        raise ValueError("Fractional time requires seconds")
    zone = _offset(explicit_offset or inherited_offset)
    parts = [int(calendar[:4])] + [int(calendar[index:index + 2]) for index in range(4, len(calendar), 2)]
    # Validate year/month as well as partial values without manufacturing a date.
    datetime(parts[0], parts[1] if len(parts) > 1 else 1, 1)
    precision = "microsecond" if fraction else PRECISIONS[len(parts) - 1]
    if len(parts) < 3:
        parsed = None
    elif len(parts) == 3:
        parsed = date(*parts)
    else:
        parsed = datetime(*(parts + [0] * (6 - len(parts))), microsecond=int((fraction or "0").ljust(6, "0")), tzinfo=zone)
    return {
        "raw": raw, "parsed": parsed, "precision": precision,
        "status": "partial" if len(parts) < 4 else "valid", "error": None,
        "timezone": (explicit_offset or inherited_offset) or None,
        "fractional_digits": len(fraction) if fraction else 0,
        "resolution_seconds": 10 ** -len(fraction) if fraction else {"hour": 3600, "minute": 60, "second": 1}.get(precision),
    }


def _read_source(raw, source, offset):
    try:
        record = _parse_value(raw, offset)
    except (ValueError, OverflowError, TypeError) as exc:
        record = {"raw": raw, "parsed": None, "precision": None, "status": "invalid",
                  "error": f"{type(exc).__name__}: {exc}", "timezone": None}
    return {"source": source, **record}


def _source_comparison(left, right):
    """Compare at their common precision, declining unknown timezone alignment."""
    a, b = left["parsed"], right["parsed"]
    precision = min(PRECISIONS.index(left["precision"]), PRECISIONS.index(right["precision"]))
    if precision < 2:
        width = 4 if precision == 0 else 6
        return "consistent" if left["raw"][:width] == right["raw"][:width] else "conflict"
    if a is None or b is None:
        return "incomparable"
    if precision <= 2:
        return "consistent" if (a.year, a.month, a.day) == (b.year, b.month, b.day) else "conflict"
    if (a.utcoffset() is None) != (b.utcoffset() is None):
        return "incomparable_timezone"
    if a.utcoffset() is not None:
        a, b = a.astimezone(timezone.utc), b.astimezone(timezone.utc)
    if precision == 6:
        digits = min(left["fractional_digits"], right["fractional_digits"])
        scale = 10 ** (6 - digits)
        a = a.replace(microsecond=a.microsecond // scale * scale)
        b = b.replace(microsecond=b.microsecond // scale * scale)
    components = lambda value: (value.year, value.month, value.day, value.hour, value.minute, value.second, value.microsecond)
    count = precision + 1
    return "consistent" if components(a)[:count] == components(b)[:count] else "conflict"


def parse_acquisition_time(dataset):
    """Prefer DT, fall back to DA/TM if invalid, expose disagreement and raw sources."""
    dt = str(dataset.get("AcquisitionDateTime") or "").strip()
    frame_dt = str(dataset.get("FrameAcquisitionDateTime") or "").strip()
    da = str(dataset.get("AcquisitionDate") or "").strip()
    tm = str(dataset.get("AcquisitionTime") or "").strip()
    offset = str(dataset.get("TimezoneOffsetFromUTC") or "").strip()
    sources = []
    if dt:
        sources.append(_read_source(dt, "AcquisitionDateTime", offset))
    if da or tm:
        raw = da + tm
        if (tm and (len(da) != 8 or not da.isdigit() or _TM.fullmatch(tm) is None)) or len(da) not in {4, 6, 8}:
            sources.append({"source": "AcquisitionDate+AcquisitionTime", "raw": raw,
                            "parsed": None, "precision": None, "status": "invalid",
                            "error": "Invalid AcquisitionDate/AcquisitionTime combination", "timezone": None})
        else:
            sources.append(_read_source(raw, "AcquisitionDate+AcquisitionTime" if tm else "AcquisitionDate", offset))
    if not dt and not da and not tm and frame_dt:
        sources.append(_read_source(frame_dt, "FrameAcquisitionDateTime", offset))
    usable = [source for source in sources if source["status"] != "invalid"]
    resolved = [source for source in usable if source["parsed"] is not None]
    chosen = (resolved or usable)[0] if usable else (sources[0] if sources else {
        "raw": None, "parsed": None, "precision": None, "source": None,
        "status": "missing", "error": None, "timezone": None,
    })
    try:
        comparison = _source_comparison(*usable[:2]) if len(usable) > 1 else "single_source"
    except (ValueError, OverflowError):
        comparison = "incomparable_timezone"
    result = {**chosen, "sources": sources, "source_comparison": comparison,
              "fallback_used": bool(sources and chosen is not sources[0]),
               "raw_fields": {"AcquisitionDateTime": dt or None, "FrameAcquisitionDateTime": frame_dt or None,
                               "AcquisitionDate": da or None,
                              "AcquisitionTime": tm or None, "TimezoneOffsetFromUTC": offset or None},
              "alternatives": {key: str(dataset.get(key)) for key in ("StudyDate", "StudyTime", "SeriesDate", "SeriesTime", "ContentDate", "ContentTime") if dataset.get(key)}}
    if comparison == "conflict":
        result.update(status="conflict", error="Acquisition sources disagree at their common precision")
    return result


def comparable_datetime(candidate):
    """Internal arithmetic value; precision and status remain mandatory companions."""
    if candidate.get("time_status") in {"invalid", "conflict", "missing"}:
        return None
    value = candidate.get("acquisition_datetime")
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    return None


def acquisition_distance(left, right):
    """Safe ordering distance for legacy directory callers with optional times."""
    a = comparable_datetime({"acquisition_datetime": left.get("parsed"), "time_status": left.get("status")})
    b = comparable_datetime({"acquisition_datetime": right.get("parsed"), "time_status": right.get("status")})
    precisions = {left.get("precision"), right.get("precision")}
    compatible = len(precisions) == 1 or precisions <= {"second", "microsecond"}
    if precisions == {"day"} and left.get("timezone") != right.get("timezone"):
        compatible = False
    if a is None or b is None or not compatible:
        return float("inf")
    if (a.utcoffset() is None) != (b.utcoffset() is None):
        return float("inf")
    return abs((a - b).total_seconds())


OBSERVATION_FIELDS = (
    "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
    "AcquisitionDateTime", "AcquisitionDate", "AcquisitionTime", "TimezoneOffsetFromUTC",
    "FrameAcquisitionDateTime",
    "LongitudinalTemporalInformationModified",
    "StudyDate", "StudyTime", "SeriesDate", "SeriesTime", "ContentDate", "ContentTime",
    "PatientSex", "PatientAge", "ViewPosition",
    "PatientPosition", "PatientOrientation", "TreatmentDate", "TreatmentTime",
    "ImagePositionPatient",
    "TreatmentMachineName", "RTPlanLabel", "RTPlanName",
    "NominalPercentageOfRespiratoryPhase", "StartingRespiratoryPhase", "EndingRespiratoryPhase",
)


def observe_dataset(dataset, path, *, ct_series=False):
    """Observe an already-read dataset; malformed optional tags cannot reject an image."""
    from lib.data.respiratory import AUXILIARY_TAGS, PERCENTAGE_TAGS, PHASE_TAGS, TEXT_FIELDS, extract_respiratory_evidence

    record = {"path": str(path), "metadata": {}, "field_status": {}, "metadata_errors": []}
    for field in OBSERVATION_FIELDS:
        if ct_series and field in {"SOPInstanceUID", "ImagePositionPatient"}:
            continue
        try:
            value = dataset.get(field)
            record["metadata"][field] = str(value) if value is not None else None
            record["field_status"][field] = "observed" if value is not None and str(value).strip() else "missing"
        except Exception as exc:
            record["metadata"][field] = None
            record["field_status"][field] = "invalid"
            record["metadata_errors"].append({"field": field, "message": str(exc)})
    portable, portable_errors = _portable_acquisition_evidence(dataset)
    record["metadata"]["portable_acquisition_evidence"] = portable
    record["field_status"]["portable_acquisition_evidence"] = "observed" if portable else "missing"
    record["metadata_errors"].extend(portable_errors)
    for field, key in (("StudyInstanceUID", "study_instance_uid"),
                       ("SeriesInstanceUID", "series_instance_uid"),
                       ("SOPInstanceUID", "sop_instance_uid")):
        if field in record["metadata"]:
            record[key] = record["metadata"][field]
    record["temporal"] = parse_acquisition_time(record["metadata"])
    if ct_series:
        # Only general header fields: never traverse functional groups or frames.
        general_fields = {}
        for field in (*PHASE_TAGS, *PERCENTAGE_TAGS, *AUXILIARY_TAGS, *TEXT_FIELDS):
            try:
                general_fields[field] = dataset.get(field)
            except Exception as exc:
                record["metadata_errors"].append({"field": field, "message": str(exc)})
        dataset = general_fields
    record["respiratory_evidence"] = extract_respiratory_evidence(dataset, path=str(path))
    return record


def _portable_acquisition_evidence(dataset):
    errors = []
    for field in ("ProtocolName", "SeriesDescription"):
        try:
            value = dataset.get(field)
        except Exception as exc:
            errors.append({"field": field, "message": str(exc)})
            continue
        if value is not None and str(value).strip().upper() == "PORTABLE":
            return {"source": field, "value": str(value)}, errors
    return None, errors


def observe_ct_series_header(dataset, series_path):
    """Represent one CT series from its already-loaded representative header."""
    record = observe_dataset(dataset, series_path, ct_series=True)
    record.update(role="ct_series", record_format="ct_series_header_v1",
                  header_source="existing_representative_header",
                  temporal_scope="series_assumed_from_representative_header",
                  series_temporal_policy="representative_header_applies_to_series")
    return record


def summarize_ct_acquisition(observations, expected_count, observed_instances=None):
    """Summarize observed acquisition endpoints without asserting complete bounds."""
    usable = [row for row in observations if row.get("parsed") is not None
              and row.get("status") not in {"invalid", "conflict", "missing"}]
    result = {
        "status": "observed" if usable else "unavailable",
        "instances_expected": expected_count,
        "instances_inspected": len(observations) if observed_instances is None else observed_instances,
        "time_observations_total": len(observations),
        "time_observations_usable": len(usable),
        "instances_without_usable_time": (None if any("frame_index" in row for row in observations)
                                          else max(0, expected_count - len(usable))),
        "observation_level": "frame" if any("frame_index" in row for row in observations) else "instance",
        "longitudinal_temporal_information_modified_values": sorted({
            row["longitudinal_temporal_information_modified"] for row in observations
            if row.get("longitudinal_temporal_information_modified") is not None
        }),
        "first_observed": None, "last_observed": None,
        "acquisition_start_confirmed": False, "acquisition_end_confirmed": False,
    }
    if not usable:
        return result
    bases = {row["parsed"].utcoffset() is not None if isinstance(row["parsed"], datetime) else "date"
             for row in usable}
    precisions = {row.get("precision") for row in usable}
    if len(bases) != 1:
        result.update(status="incomparable_observations", reason="mixed_timezone_or_calendar_basis")
        return result
    common_precision = min((row["precision"] for row in usable), key=PRECISIONS.index)
    def ordering_key(row):
        value = row["parsed"]
        if isinstance(value, date) and not isinstance(value, datetime):
            return (value.year, value.month, value.day)
        if value.utcoffset() is not None:
            value = value.astimezone(timezone.utc)
        components = (value.year, value.month, value.day, value.hour, value.minute, value.second, value.microsecond)
        return components[:PRECISIONS.index(common_precision) + 1]
    try:
        ordered = sorted(usable, key=ordering_key)
    except TypeError:
        result.update(status="incomparable_observations", reason="timestamps_not_comparable")
        return result
    def endpoint(row):
        return dict(row)
    result.update(
        first_observed=endpoint(ordered[0]), last_observed=endpoint(ordered[-1]),
        common_precision=common_precision,
        time_basis="absolute" if True in bases else "local_nominal" if False in bases else "calendar",
        status="observed_range" if len(usable) > 1 else "single_observation",
    )
    return result


def frame_acquisition_observations(dataset):
    """Read frame acquisition times from Enhanced DICOM functional groups."""
    offset = dataset.get("TimezoneOffsetFromUTC")
    values = []
    for index, group in enumerate(dataset.get("PerFrameFunctionalGroupsSequence") or []):
        frame_value = group.get("FrameAcquisitionDateTime")
        if not frame_value:
            for item in group.get("FrameContentSequence") or []:
                frame_value = item.get("FrameAcquisitionDateTime")
                if frame_value:
                    break
        if frame_value:
            observation = parse_acquisition_time({
                "FrameAcquisitionDateTime": str(frame_value), "TimezoneOffsetFromUTC": offset,
            })
            observation["frame_index"] = index
            values.append(observation)
    return values


def temporal_observation(candidate):
    """Restore a timestamp from raw DICOM fields after JSON serialization."""
    summary = candidate.get("temporal_summary")
    temporal = (summary.get("first_observed") if summary is not None else candidate.get("temporal")) or {}
    raw_fields = temporal.get("raw_fields")
    if raw_fields:
        return parse_acquisition_time(raw_fields)
    metadata = candidate.get("metadata")
    if metadata:
        return parse_acquisition_time(metadata)
    value = candidate.get("acquisition_datetime")
    precision = candidate.get("time_precision")
    if isinstance(value, (date, datetime)):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = date.fromisoformat(value) if precision == "day" else datetime.fromisoformat(value)
        except ValueError:
            return {"parsed": None, "precision": precision, "source": candidate.get("time_source"),
                    "status": "invalid", "fallback_used": False, "raw_fields": {}}
    else:
        return parse_acquisition_time({})
    return {
        "parsed": parsed, "precision": precision or ("day" if type(parsed) is date else "second"),
        "source": candidate.get("time_source"), "status": candidate.get("time_status", "valid"),
        "fallback_used": False, "raw_fields": {},
        "resolution_seconds": candidate.get("time_resolution_seconds", 1),
    }


def resolve_acquisition_observation(candidate):
    """Resolve LIDC audit fields without changing the shared temporal parser."""
    summary = candidate.get("temporal_summary")
    temporal = (summary.get("first_observed") if summary is not None else candidate.get("temporal")) or {}
    fields = temporal.get("raw_fields") or candidate.get("metadata") or {}
    dt = str(fields.get("AcquisitionDateTime") or "").strip()
    da = str(fields.get("AcquisitionDate") or "").strip()
    tm = str(fields.get("AcquisitionTime") or "").strip()
    offset = str(fields.get("TimezoneOffsetFromUTC") or "").strip() or None
    match = _DT.fullmatch(dt)
    explicit_offset = match.group("offset") if match else None
    try:
        ambiguous_zone = bool(explicit_offset and offset and _offset(explicit_offset) != _offset(offset))
        _offset(offset)
        _offset(explicit_offset)
    except ValueError:
        ambiguous_zone = True
    dt_source = _read_source(dt, "AcquisitionDateTime", offset) if dt else None
    if dt_source and dt_source["status"] == "invalid" and ambiguous_zone and match:
        dt_source = _read_source(match.group("calendar")[:8], "AcquisitionDateTime", None)
    date_source = _read_source(da, "AcquisitionDate", None) if da else None
    combined_source = None
    if da and tm and len(da) == 8 and da.isdigit() and _TM.fullmatch(tm):
        combined_source = _read_source(da + tm, "AcquisitionDate+AcquisitionTime", offset)

    candidates = [source for source in (dt_source, combined_source, date_source)
                  if source is not None and source["status"] != "invalid"]
    comparison = "single_source" if candidates else None
    if len(candidates) > 1 and candidates[0] is dt_source:
        left, right = candidates[:2]
        try:
            comparison = _source_comparison(left, right)
        except (OverflowError, ValueError):
            comparison = "incomparable_timezone"
        if left["parsed"] and right["parsed"] and left["raw"][:8] != right["raw"][:8]:
            comparison = "conflict"
    usable = [source for source in candidates if source["parsed"] is not None] or candidates
    chosen = max(usable, key=lambda source: (PRECISIONS.index(source["precision"]),
                                             source["source"] == "AcquisitionDateTime")) if usable else None
    parsed = chosen["parsed"] if chosen else None
    calendar = parsed.date() if isinstance(parsed, datetime) else parsed if type(parsed) is date else None
    precision = chosen.get("precision") if chosen else None
    status = ("conflict" if comparison == "conflict" else
              "valid" if type(parsed) is date else chosen["status"] if chosen else
              "invalid" if dt or da or tm else "missing")
    timezone_status = ("ambiguous" if ambiguous_zone or comparison == "incomparable_timezone" else
                       "explicit" if chosen and chosen.get("timezone") else
                       "unspecified" if isinstance(parsed, datetime) else "not_applicable")
    value = parsed.isoformat() if isinstance(parsed, datetime) and timezone_status != "ambiguous" else None
    if parsed is not None and value is None:
        precision = "day"
    return {
        "calendar_date": calendar.isoformat() if calendar else None,
        "acquisition_datetime": value,
        "source": chosen.get("source") if chosen else None,
        "precision": precision,
        "status": status,
        "source_comparison": comparison,
        "timezone_status": timezone_status,
    }


def is_lidc_collection(collection):
    value = str(collection or "").strip()
    if value.startswith(("b'", 'b"')) and len(value) >= 3 and value[-1] == value[1]:
        value = value[2:-1].strip()
    return value == "LIDC-IDRI"


def _calendar_date(observation):
    """Return the valid calendar component from the selected acquisition source."""
    parsed = observation.get("parsed")
    if isinstance(parsed, datetime):
        return parsed.date()
    if type(parsed) is date:
        return parsed
    raw_fields = observation.get("raw_fields") or {}
    for source in observation.get("sources", ()):
        key = source["source"].split("+")[0]
        raw = raw_fields.get(key) or ""
        date_text = raw if key == "AcquisitionDate" else raw[:8]
        if re.fullmatch(r"\d{8}", date_text):
            parsed_date = _read_source(date_text, key, None)["parsed"]
            if parsed_date is not None:
                return parsed_date
    return None


def _calculate_datetime_interval(left, right, evidence, result):
    a, b = left["parsed"], right["parsed"]
    precision_index = min(PRECISIONS.index(left["precision"]), PRECISIONS.index(right["precision"]))
    precision = PRECISIONS[precision_index]
    fields = {
        "hour": ("minute", "second", "microsecond"),
        "minute": ("second", "microsecond"),
        "second": ("microsecond",),
    }
    truncate = {field: 0 for field in fields.get(precision, ())}
    if precision == "microsecond":
        digits = min(left.get("fractional_digits", 6), right.get("fractional_digits", 6))
        scale = 10 ** (6 - digits)
        truncate["microsecond"] = a.microsecond // scale * scale
        a = a.replace(**truncate)
        truncate["microsecond"] = b.microsecond // scale * scale
        b = b.replace(**truncate)
    else:
        a = a.replace(**truncate)
        b = b.replace(**truncate)
    if a.utcoffset() is None and b.utcoffset() is None:
        if (evidence or {}).get("local_time_comparable") is False:
            return {**result, "reason": "local_time_comparability_not_demonstrated"}
        return {**result, "status": "available", "reason": None, "kind": "nominal_local_time",
                "value": (a - b).total_seconds(), "unit": "second", "precision": precision,
                "resolution_seconds": max(left["resolution_seconds"], right["resolution_seconds"])}
    if not evidence or not evidence.get("source") or evidence.get("instant_comparable") is not True or a.utcoffset() is None or b.utcoffset() is None:
        return {**result, "reason": "instant_comparability_not_demonstrated"}
    return {**result, "status": "available", "reason": None, "kind": "instant",
            "value": (a - b).total_seconds(), "unit": "second", "precision": precision,
            "resolution_seconds": max(left["resolution_seconds"], right["resolution_seconds"])}


def _calculate_interval(left, right, evidence, result):
    left_date, right_date = _calendar_date(left), _calendar_date(right)
    if left_date is not None and right_date is not None:
        calendar_days = (left_date - right_date).days
        result.update(calendar_days_signed=calendar_days,
                      calendar_days_absolute=abs(calendar_days))
    if any(row["parsed"] is None or row["status"] in {"missing", "invalid", "conflict"}
           or row["fallback_used"] for row in (left, right)):
        return {**result, "reason": "timestamps_missing_invalid_or_conflicting"}
    a, b = left["parsed"], right["parsed"]
    if type(a) is date and type(b) is date:
        if not evidence or not evidence.get("source") or evidence.get("calendar_comparable") is not True:
            return {**result, "reason": "calendar_comparability_not_demonstrated"}
        return {**result, "status": "available", "reason": None, "kind": "calendar_date",
                "value": (a - b).days, "unit": "day", "precision": "day"}
    if isinstance(a, datetime) and isinstance(b, datetime):
        return _calculate_datetime_interval(left, right, evidence, result)
    return {**result, "reason": "incompatible_precision"}


def observed_interval(ct, radiograph, evidence=None, *, sign="rx_minus_ct", reference_only=False):
    """Report recorded calendar deltas and, separately, comparable clock deltas."""
    result = {"status": "unavailable", "value": None, "unit": None, "precision": None,
              "sign_convention": sign, "calendar_days_signed": None,
              "calendar_days_absolute": None, "seconds_signed": None,
              "seconds_absolute": None,
              "comparability_evidence": evidence}
    if not ct or (not radiograph and not reference_only):
        return {**result, "reason": "selected_exam_missing"}
    if ct.get("record_format") not in {None, "ct_series_header_v1"}:
        return {**result, "reason": "unsupported_ct_record_format"}
    if sign != "lateral_minus_frontal" and ct.get("temporal_scope") not in {
        "series_assumed_from_representative_header", "series", "used_instance_acquisition_observations",
    }:
        return {**result, "reason": "ct_series_temporal_reference_not_defined"}
    if "temporal_summary" in ct and not ct["temporal_summary"].get("first_observed"):
        return {**result, "reason": "used_ct_acquisition_reference_unavailable"}
    right = temporal_observation(ct)
    if reference_only:
        return {"right_calendar_date": _calendar_date(right), "right_source": right["source"]}
    left = temporal_observation(radiograph)
    result.update(left_source=left["source"], right_source=right["source"])
    interval = _calculate_interval(left, right, evidence, result)
    if interval["unit"] == "second" and interval["status"] == "available":
        interval["seconds_signed"] = interval["value"]
        interval["seconds_absolute"] = abs(interval["value"])
    return interval
