"""Metadata-only respiratory evidence extraction for selected DICOM instances."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any
import pydicom


def _selected_header(candidate, path):
    header = getattr(candidate.get("_object"), "header", None)
    filename = getattr(header, "filename", None)
    if filename is not None and Path(filename).absolute() == Path(path).absolute():
        return header
    return None


def _temporal_observations(header):
    from lib.data.temporal import frame_acquisition_observations, parse_acquisition_time

    try:
        observations = frame_acquisition_observations(header) or [parse_acquisition_time(header)]
    except Exception:
        observations = [parse_acquisition_time({})]
    modified = _value(header, "LongitudinalTemporalInformationModified")
    for observation in observations:
        observation["longitudinal_temporal_information_modified"] = str(modified) if modified is not None else None
    return observations


def _inspect_instance(candidate, instance, *, inspect_temporal):
    """Read one selected header once and return compact extraction products."""
    try:
        record = instance.get("respiratory_evidence")
        temporal = [instance["temporal"]] if instance.get("temporal") else []
        header = None
        if record is None:
            header = _selected_header(candidate, instance["path"])
            if header is None:
                header = pydicom.dcmread(instance["path"], stop_before_pixels=True)
            record = extract_respiratory_evidence(header)
        if inspect_temporal and header is not None:
            temporal = _temporal_observations(header)
        return record, temporal, None
    except Exception as exc:
        return None, [], type(exc).__name__


def audit_selected_exams(selected: dict) -> dict:
    """Aggregate selected respiratory headers without retaining per-instance metadata."""
    result = {}
    clinical_pair = any(
        (selected.get(role) or {}).get("clinical")
        for role in ("frontal", "lateral")
    )
    for role in ("ct", "frontal", "lateral"):
        candidate = selected.get(role) or {}
        instances = candidate.get("instances", [])
        if role == "ct" and not clinical_pair:
            result[role] = {
                "evidence": [], "instances_total": len(instances),
                "instances_inspected": 0, "sampling": "not_required_without_clinical_radiograph",
            }
            continue
        inspected = [_inspect_instance(candidate, instance, inspect_temporal=role == "ct")
                     for instance in instances]
        rows = [record for record, _, _ in inspected if record is not None and record.get("status") != "unreadable"]
        temporal_rows = [observation for _, observations, _ in inspected for observation in observations]
        errors = Counter(error or record["error"]["type"] for record, _, error in inspected
                         if error or (record is not None and record.get("status") == "unreadable"))
        evidence = _aggregate_evidence(rows)
        if role == "ct":
            from lib.data.temporal import summarize_ct_acquisition
            temporal_summary = summarize_ct_acquisition(temporal_rows, len(instances), len(rows))
        else:
            temporal_summary = None
        result[role] = {
            "evidence": evidence,
            "temporal_summary": temporal_summary,
            "instances_total": len(instances),
            "instances_inspected": len(rows),
            "instances_unreadable": len(instances) - len(rows),
            "read_errors": dict(sorted(errors.items())),
            "sampling": "all_used_instances" if role == "ct" else "selected_view_instance",
        }
    return result


def _evidence_items(row):
    return [
        (field, item)
        for field in ("phase_evidence", "percentage_evidence", "auxiliary_evidence",
                      "textual_evidence", "textual_state_evidence")
        for item in row.get(field, [])
    ]


def _aggregate_evidence(rows):
    """Keep distinct values and origins, counting repeats instead of listing files."""
    aggregated = {}
    for row in rows:
        seen_in_instance = set()
        for field, evidence in _evidence_items(row):
            location = evidence.get("location", evidence.get("field"))
            if isinstance(location, str):
                location = re.sub(r"frame\[\d+\]", "frame[*]", location)
            key = (field, location, tuple((name, repr(value)) for name, value in sorted(evidence.items())
                                          if name != "location"))
            if key not in aggregated:
                aggregated[key] = {**evidence, "location": location,
                                   "evidence_type": field, "instance_count": 0,
                                   "occurrence_count": 0}
            if key not in seen_in_instance:
                aggregated[key]["instance_count"] += 1
                seen_in_instance.add(key)
            aggregated[key]["occurrence_count"] += 1
    return sorted(aggregated.values(), key=lambda item: (
        item["evidence_type"], str(item.get("keyword") or item.get("indicator")),
        str(item.get("location") or item.get("field")), str(item.get("value", item.get("matched", ""))),
    ))


def compare_respiratory_states(ct: dict, radiograph: dict) -> dict:
    """Compare single documented labels only; never infer physiological equivalence."""
    def state_set(exam):
        states = set()
        for item in exam.get("evidence", []):
            evidence_type = item.get("evidence_type", "textual_state_evidence")
            if evidence_type == "phase_evidence" and item.get("keyword") in {
                "StartingRespiratoryPhase", "EndingRespiratoryPhase",
            }:
                states.add(str(item.get("value", "")).casefold())
            elif evidence_type == "textual_state_evidence" and item.get("status") == "explicit":
                states.update(item["states"])
        return states

    left, right = state_set(ct or {}), state_set(radiograph or {})
    if any(exam.get("instances_inspected") != exam.get("instances_total")
           for exam in (ct or {}, radiograph or {})):
        return {"status": "indeterminate", "reason": "incomplete_inspection",
                "ct_states": sorted(left), "radiograph_states": sorted(right)}
    valid_states = {"inspiration", "expiration", "maximum", "minimum"}
    if len(left) != 1 or len(right) != 1 or not (left | right) <= valid_states:
        return {"status": "indeterminate", "reason": "missing_ambiguous_or_variable_state",
                "ct_states": sorted(left), "radiograph_states": sorted(right)}
    if left == right:
        status, reason = "concordant", None
    elif (left | right) <= {"inspiration", "expiration"}:
        status, reason = "discordant", None
    else:
        status, reason = "indeterminate", "incompatible_label_semantics"
    return {"status": status,
            "reason": reason, "ct_states": sorted(left), "radiograph_states": sorted(right)}


def audit_source_records(ct_scan, ct_record, records):
    """Attach respiratory and CT timing summaries for a selected clinical pair."""
    if not any(records[role] is not None for role in ("frontal", "lateral")):
        return
    selected = {
        "ct": {
            "_object": ct_scan,
            "instances": [{"path": str(path.absolute())}
                          for path in getattr(ct_scan, "_used_dicom_paths", [])],
        },
    }
    for role in ("frontal", "lateral"):
        record = records[role]
        selected[role] = {
            "clinical": record is not None,
            "instances": ([{"path": record["path"],
                            "respiratory_evidence": record.get("respiratory_evidence", {})}]
                          if record is not None else []),
        }
    respiratory = audit_selected_exams(selected)
    respiratory["comparisons"] = {
        role: compare_respiratory_states(respiratory["ct"], respiratory[role])
        for role in ("frontal", "lateral") if records[role] is not None
    }
    ct_record["respiratory_audit"] = respiratory
    ct_record["temporal_summary"] = respiratory["ct"].pop("temporal_summary")


PHASE_TAGS = {
    "StartingRespiratoryPhase": "(0020,9247)",
    "EndingRespiratoryPhase": "(0020,9249)",
}
PERCENTAGE_TAGS = {"NominalPercentageOfRespiratoryPhase": "(0020,9245)"}
AUXILIARY_TAGS = {
    "StartingRespiratoryAmplitude": "(0020,9246)",
    "EndingRespiratoryAmplitude": "(0020,9248)",
    "RespiratoryMotionCompensationTechnique": "(0018,9170)",
    "RespiratorySignalSource": "(0018,9171)",
    "RespiratoryTriggerType": "(0020,9250)",
    "RespiratoryTriggerDelayThreshold": "(0020,9256)",
    "RespiratoryIntervalTime": "(0020,9254)",
    "NominalRespiratoryTriggerDelayTime": "(0020,9255)",
    "ActualRespiratoryTriggerDelayTime": "(0020,9257)",
}
TEXT_FIELDS = ("SeriesDescription", "ProtocolName", "StudyDescription", "ImageComments")
_TEXT_PATTERNS = {
    "inspiration": re.compile(r"\b(?:inspiration|inspiratory|inspiracao|inspiratoria|inpiration|inhale|inhalation)\b"),
    "expiration": re.compile(r"\b(?:expiration|expiratory|expiracao|expiratoria|exhale|exhalation)\b"),
    "technique_only": re.compile(r"\b(?:breath[ -]?hold|apneia|gating)\b"),
    "4d_context": re.compile(r"\b(?:4d[ -]?ct|ct[ -]?4d|phaseimage|respiratory)\b"),
}


def _scalar(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _value(container: Any, keyword: str) -> Any:
    if isinstance(container, dict):
        return container.get(keyword)
    return getattr(container, keyword, None)


def _sequence(container: Any, keyword: str) -> list:
    value = _value(container, keyword)
    return list(value) if value is not None else []


def _walk(container: Any, location: str):
    """Yield top-level and nested synchronization sequence items with stable origins."""
    yield location, container
    for sequence_name in ("RespiratorySynchronizationSequence",):
        for index, item in enumerate(_sequence(container, sequence_name)):
            yield from _walk(item, f"{location}.{sequence_name}[{index}]")


def _tag_evidence(container, tags, location, *, unit=None):
    evidence = []
    for keyword, tag in tags.items():
        value = _value(container, keyword)
        if value is None or not str(value).strip():
            continue
        row = {"keyword": keyword, "tag": tag, "value": _scalar(value), "location": location}
        if unit is not None:
            row["unit"] = unit
        evidence.append(row)
    return evidence


def _structured_evidence(ds: Any) -> tuple[list[dict], list[dict]]:
    phase: list[dict] = []
    percentage: list[dict] = []
    auxiliary: list[dict] = []
    scopes = [("dataset", ds)]
    for keyword, label in (("SharedFunctionalGroupsSequence", "shared"), ("PerFrameFunctionalGroupsSequence", "frame")):
        for index, group in enumerate(_sequence(ds, keyword)):
            scopes.append((f"{label}[{index}]", group))
    for location, scope in scopes:
        for current_location, item in _walk(scope, location):
            phase.extend(_tag_evidence(item, PHASE_TAGS, current_location))
            percentage.extend(_tag_evidence(
                item, PERCENTAGE_TAGS, current_location,
                unit="nominal_percent_of_respiratory_interval",
            ))
            auxiliary.extend(_tag_evidence(item, AUXILIARY_TAGS, current_location))
    return phase, percentage, auxiliary


def _fold(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(char))


def _text_evidence(ds: Any) -> list[dict]:
    result = []
    for field in TEXT_FIELDS:
        raw = _value(ds, field)
        if raw is None:
            continue
        text = str(raw)
        folded = _fold(text)
        for label, pattern in _TEXT_PATTERNS.items():
            match = pattern.search(folded)
            if match:
                result.append({"field": field, "text": text, "indicator": label, "matched": match.group(0)})
        # Percent values remain literal textual evidence; never map them to a phase.
        percent = re.search(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%\s*([ap])?(?!\w)", folded)
        if percent and (_TEXT_PATTERNS["4d_context"].search(folded)
                        or re.search(r"\b(?:gated|gating)\b", folded)
                        or percent.group(2)):
            result.append({"field": field, "text": text, "indicator": "textual_percentage",
                           "value": percent.group(1), "suffix": percent.group(2),
                           "unit": "percent_literal"})
        index = re.search(r"\bphaseimage[_-]?(\d{1,3})\b", folded)
        if index:
            result.append({"field": field, "text": text, "indicator": "textual_phase_index", "value": int(index.group(1)), "unit": "index"})
    return result


def _text_state_evidence(textual: list[dict]) -> list[dict]:
    """Use one unambiguous state from the most acquisition-specific text field."""
    priorities = {"SeriesDescription": 0, "ImageComments": 1, "ProtocolName": 2, "StudyDescription": 3}
    grouped = {}
    for item in textual:
        if item["indicator"] in {"inspiration", "expiration"}:
            grouped.setdefault(item["field"], set()).add(item["indicator"])
    if not grouped:
        return []
    specific = [field for field in ("SeriesDescription", "ImageComments") if field in grouped]
    fields = specific or [min(grouped, key=priorities.get)]
    states = set().union(*(grouped[field] for field in fields))
    return [{"field": field, "states": sorted(grouped[field]),
             "status": "explicit" if len(states) == 1 else "ambiguous"} for field in fields]


def extract_respiratory_evidence(
    ds: Any,
    *,
    path: str | None = None,
    study_instance_uid: str | None = None,
    series_instance_uid: str | None = None,
    sop_instance_uid: str | None = None,
) -> dict:
    """Extract evidence from an already selected DICOM header/dataset only."""
    try:
        phase, percentage, auxiliary = _structured_evidence(ds)
        textual = _text_evidence(ds)
    except Exception as exc:
        return {
            "status": "unreadable",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "path": path,
            "study_instance_uid": study_instance_uid,
            "series_instance_uid": series_instance_uid,
            "sop_instance_uid": sop_instance_uid,
            "phase_evidence": [],
            "percentage_evidence": [],
            "auxiliary_evidence": [],
            "textual_evidence": [],
        }
    if phase or percentage:
        status = "explicit_dicom"
    elif any(item["indicator"] in {"inspiration", "expiration", "textual_percentage", "textual_phase_index"} for item in textual):
        status = "textual_indication"
    elif auxiliary or any(item["indicator"] in {"technique_only", "4d_context"} for item in textual):
        status = "technique_only"
    else:
        status = "unavailable"
    phase_values = {}
    for item in (*phase, *percentage):
        phase_values.setdefault(item["keyword"], set()).add(str(item["value"]))
    textual_states = _text_state_evidence(textual)
    text_states = set(textual_states[0]["states"]) if textual_states and textual_states[0]["status"] == "explicit" else set()
    explicit_states = {str(item["value"]).casefold() for item in phase
                       if item["keyword"] in {"StartingRespiratoryPhase", "EndingRespiratoryPhase"}
                       and str(item["value"]).casefold() in {"inspiration", "expiration"}}
    return {
        "status": status,
        "multiple_phase_values": any(len(values) > 1 for values in phase_values.values()),
        "conflicting_textual_states": bool(textual_states and textual_states[0]["status"] == "ambiguous"),
        "conflicting_sources": len(explicit_states) == 1 and len(text_states) == 1 and explicit_states != text_states,
        "phase_evidence": phase,
        "percentage_evidence": percentage,
        "auxiliary_evidence": auxiliary,
        "textual_evidence": textual,
        "textual_state_evidence": textual_states,
        "path": path,
        "study_instance_uid": study_instance_uid,
        "series_instance_uid": series_instance_uid,
        "sop_instance_uid": sop_instance_uid,
    }
