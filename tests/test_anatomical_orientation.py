import numpy as np
import pytest

from lib.dicom import (
    _axis_transform,
    _ct_orientation_audit,
    _reorient_array,
    _xray_orientation_audit,
    _xray_orientation_transform,
)


def test_axis_transform_reorders_and_flips_axes_with_anisotropic_spacing():
    source_directions_lps = np.diag([1.0, -1.0, -1.0])
    target_directions_lps = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )

    transform = _axis_transform(source_directions_lps, target_directions_lps)

    assert transform == ((1, 0, 2), (True, False, False))
    assert tuple(np.array((0.7, 0.8, 2.5))[list(transform[0])]) == (0.8, 0.7, 2.5)


def test_reorient_array_applies_permutation_and_flip_without_changing_values():
    array = np.arange(24).reshape(2, 3, 4)

    transformed = _reorient_array(array, ((1, 0, 2), (True, False, False)))

    expected = np.flip(np.transpose(array, (1, 0, 2)), axis=0)
    np.testing.assert_array_equal(transformed, expected)
    assert transformed.shape == (3, 2, 4)


def test_axis_transform_keeps_already_canonical_axes_unchanged():
    canonical = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )

    assert _axis_transform(canonical, canonical) == (
        (0, 1, 2),
        (False, False, False),
    )


@pytest.mark.parametrize(
    "directions",
    [
        np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.5]]),
    ],
)
def test_axis_transform_rejects_ambiguous_or_non_cardinal_axes(directions):
    target = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])

    assert _axis_transform(directions, target) is None


@pytest.mark.parametrize(
    ("view", "patient_orientation"),
    [("frontal", ["L", "F"]), ("lateral", ["P", "F"])],
)
def test_xray_orientation_keeps_conforming_patient_directions(view, patient_orientation):
    assert _xray_orientation_transform(patient_orientation, None, view) == (
        (0, 1),
        (False, False),
    )


def test_xray_orientation_calculates_quarter_turn_from_patient_orientation():
    transform = _xray_orientation_transform(["F", "L"], None, "frontal")

    assert transform == ((1, 0), (False, False))


def test_xray_orientation_rejects_conflicting_metadata_and_acquisition_view():
    canonical_iop = [1, 0, 0, 0, 0, -1]

    assert _xray_orientation_transform(
        ["R", "F"], canonical_iop, "frontal", "AP"
    ) is None
    assert _xray_orientation_transform(
        ["L", "F"], None, "frontal", "LL"
    ) is None


def test_xray_orientation_uses_image_orientation_when_patient_orientation_absent():
    assert _xray_orientation_transform(
        None, [1, 0, 0, 0, 0, -1], "frontal", "AP"
    ) == ((0, 1), (False, False))


@pytest.mark.parametrize(
    "pose_case",
    [
        ("frontal", np.pi, (-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ("lateral", 3 * np.pi / 2, (0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    ],
)
def test_drr_poses_preserve_intrinsics_and_match_canonical_axis_convention(
    monkeypatch, pose_case
):
    view, theta, source_axis, row_axis, column_axis = pose_case
    import torch
    from lib.process.drr import DRRGenerator

    captured = {}

    def capture(**kwargs):
        captured.update(kwargs)
        return torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]])

    monkeypatch.setattr(DRRGenerator, "_generate_raw_drr", staticmethod(capture))
    generator = object.__new__(DRRGenerator)
    generator.volume = np.zeros((4, 5, 6))
    generator.spacing = np.array((0.7, 1.1, 2.3))
    generator.orientation_audit = {}
    generator.orientation_status = "already_conforming"

    generator.generate_drr_from_string(view)

    assert captured["theta"] == pytest.approx(theta)
    assert captured["phi"] == pytest.approx(0)
    assert captured["gamma"] == pytest.approx(np.pi / 2)
    assert captured["spacing"] is generator.spacing
    assert captured["sdr"] == pytest.approx(300)
    assert captured["height"] == 200
    from diffdrr.detector import Rxyz

    angles = torch.tensor([[captured[key] for key in ("theta", "phi", "gamma")]])
    rotation = Rxyz(angles, "diffdrr")[0].numpy()
    np.testing.assert_allclose(rotation, np.column_stack((source_axis, row_axis, column_axis)), atol=1e-6)


def test_drr_generator_uses_spacing_of_processed_volume(monkeypatch):
    from types import SimpleNamespace
    import lib.process.drr as drr_module

    volume = np.zeros((4, 5, 6), dtype=np.float32)
    scan = SimpleNamespace(
        dicom=object(),
        spacing=(0.7, 0.8, 2.5),
        processed_spacing=(1.2, 1.0, 0.9),
        get_array=lambda: volume,
    )

    from unittest.mock import Mock
    processor = SimpleNamespace(array=volume, _normalize=Mock())
    monkeypatch.setattr(drr_module, "CTProcessor", lambda array, scan: processor)
    monkeypatch.setattr(
        drr_module.DRRGenerator,
        "generate_drr_from_string",
        lambda self, view: np.zeros((256, 256)),
    )

    generator = drr_module.DRRGenerator(scan)

    np.testing.assert_array_equal(generator.spacing, scan.processed_spacing)


def test_ct_resample_spacing_matches_actual_aligned_grid():
    from types import SimpleNamespace
    from lib.process.preprocess import CTProcessor

    processor = object.__new__(CTProcessor)
    processor.array = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    processor.spacing = (2.0, 3.0, 4.0)
    processor.scan = SimpleNamespace(spacing=processor.spacing)

    processor._resample(target_spacing=1.0)

    assert processor.array.shape == (6, 12, 20)
    np.testing.assert_allclose(
        processor.spacing,
        (2 * 2 / 5, 3 * 3 / 11, 4 * 4 / 19),
    )


def test_ct_processor_reorients_volume_and_spacing_together():
    from types import SimpleNamespace
    from lib.process.preprocess import CTProcessor

    source = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    transform = ((1, 0, 2), (True, False, False))
    scan = SimpleNamespace(
        dicom=SimpleNamespace(pixel_spacing=(0.7, 0.8), slope=1, intercept=0),
        spacing=(0.7, 0.8, 2.5),
        _input_spacing=lambda: (0.7, 0.8, 2.5),
        orientation_transform=lambda: transform,
    )
    processor = CTProcessor(source, scan)
    processor._segment_body = lambda: None
    processor._resample = lambda: None
    processor._crop = lambda: None
    processor._transform_to_lidc_format = lambda: None

    result = processor.process()

    np.testing.assert_array_equal(result, _reorient_array(source, transform))
    assert processor.spacing == (0.8, 0.7, 2.5)


def test_ct_scan_uses_affine_and_effective_slice_order_for_orientation():
    from lib.dicom import CTScanDirectory

    scan = object.__new__(CTScanDirectory)
    scan._used_dicom_geometry = [
        {
            "orientation": [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            "position": [0.0, 0.0, 1.0],
            "pixel_spacing": [0.7, 0.8],
        },
        {
            "orientation": [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            "position": [0.0, 0.0, 0.0],
            "pixel_spacing": [0.7, 0.8],
        },
    ]
    assert scan.orientation_transform() == ((1, 0, 2), (True, False, False))


def test_ct_scan_rejects_irregular_positions_for_orientation_correction():
    from lib.dicom import CTScanDirectory

    scan = object.__new__(CTScanDirectory)
    geometry = {
        "orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "pixel_spacing": [0.7, 0.8],
    }
    scan._used_dicom_geometry = [
        {**geometry, "position": [0.0, 0.0, 2.0]},
        {**geometry, "position": [0.0, 0.0, 1.0]},
        {**geometry, "position": [0.0, 0.0, -1.0]},
    ]

    assert scan.orientation_transform() is None


def test_ct_spacing_uses_the_effective_stacked_slice_geometry():
    from lib.dicom import CTScanDirectory

    scan = object.__new__(CTScanDirectory)
    scan._used_dicom_geometry = [
        {
            "orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "position": [0.0, 0.0, z],
            "pixel_spacing": [0.7, 0.8],
        }
        for z in (4.0, 2.0, 0.0)
    ]

    spacing = scan._input_spacing()

    assert spacing == (0.7, 0.8, 2.0)


def test_xray_orientation_falls_back_when_only_view_position_is_known():
    assert _xray_orientation_transform(None, None, None, "AP") is None
    assert _xray_orientation_transform(["L", "F"], None, "frontal", "RAO") is None


def test_xray_orientation_audit_serializes_dicom_multivalues():
    import json
    from pydicom.dataset import Dataset

    header = Dataset()
    header.PatientOrientation = ["R", "F"]
    header.ImageOrientationPatient = [-1, 0, 0, 0, 0, -1]
    audit = _xray_orientation_audit(header, "frontal", ((0, 1), (False, True)))

    identified = json.loads(json.dumps(audit))["identified_orientation"]
    assert identified["PatientOrientation"] == ["R", "F"]
    assert identified["ImageOrientationPatient"] == [-1, 0, 0, 0, 0, -1]


def test_ct_orientation_rejects_regular_but_tilted_slice_positions():
    from lib.dicom import CTScanDirectory

    scan = object.__new__(CTScanDirectory)
    scan._used_dicom_geometry = [
        {"orientation": [1, 0, 0, 0, 1, 0], "pixel_spacing": [0.7, 0.8],
         "position": [0.02 * z, 0, z]}
        for z in (2, 1, 0)
    ]

    assert scan.orientation_transform() is None


def test_orientation_audits_distinguish_confirmed_identity_from_missing_evidence():
    missing_xray = _xray_orientation_audit({}, "frontal", None)
    canonical_transform = ((0, 1), (False, False))
    canonical_xray = _xray_orientation_audit(
        {"PatientOrientation": ["L", "F"]}, "frontal", canonical_transform
    )
    geometry = [
        {
            "orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "position": [0.0, 0.0, z],
            "pixel_spacing": [0.7, 0.8],
        }
        for z in (1.0, 0.0)
    ]
    canonical_ct = _ct_orientation_audit(
        geometry, "FFS", (tuple(range(3)), (False, False, False))
    )

    assert missing_xray["status"] == "not_corrected_missing_metadata"
    assert canonical_xray["status"] == "already_conforming"
    assert canonical_ct["status"] == "already_conforming"
    assert canonical_ct["patient_position"] == "FFS"


def test_ct_orientation_audit_marks_present_but_invalid_geometry():
    invalid_geometry = [
        {
            "orientation": None,
            "position": [0.0, 0.0, 1.0],
            "pixel_spacing": [0.7, 0.8],
            "orientation_present": True,
            "position_present": True,
            "pixel_spacing_present": True,
        }
    ]

    assert _ct_orientation_audit(invalid_geometry, None, None)["status"] == (
        "not_corrected_invalid_metadata"
    )


def test_xray_processor_applies_metadata_transform_before_preserving_output_size(
    monkeypatch,
):
    from types import SimpleNamespace
    from lib.process.preprocess import XRayProcessor

    image = np.arange(6, dtype=np.float32).reshape(2, 3)
    seen = {}
    resize = __import__("cv2").resize

    def capture_resize(array, size):
        seen["array"] = array.copy()
        return resize(array, size)

    monkeypatch.setattr("lib.process.preprocess.cv2.resize", capture_resize)
    processor = XRayProcessor(
        image,
        SimpleNamespace(
            photometric=None,
            header={"PatientOrientation": ["F", "L"]},
            view_type="frontal",
            view_position=None,
        ),
    )
    processor.orientation_transform = ((1, 0), (False, False))

    result = processor.process()

    np.testing.assert_array_equal(seen["array"], image.T)
    assert result.shape == (256, 256)
