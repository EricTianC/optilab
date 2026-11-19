"""Hardware device contracts, data models, BMP codec, and setup.npz calibration interop.

Designed from experimental LCOS-SLM + monochrome camera workflows (Hamamatsu X15213 + MindVision / slmsuite) to provide a cross-platform (Linux & Windows)
device abstraction layer for both in-process drivers and out-of-process HTTP workers.

Coordinate & shape conventions:
- ``resolution`` is always ``(width_px, height_px) = (nx, ny)``.
- 2D image/phase NumPy arrays always have ``shape == (height_px, width_px) == (ny, nx)``
  in row-major order (row = y / j, col = x / i).
- ``roi_px`` is ``(x0, y0, width, height)`` in sensor pixel coordinates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
import numpy as np


class SaturationError(RuntimeError):
    """Raised when the target signal ROI saturates and physical optical attenuation is required."""

    def __init__(
        self,
        message: str,
        *,
        peak_adu: float,
        max_adu: int,
        exposure_ms: float,
        roi_px: tuple[int, int, int, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.peak_adu = float(peak_adu)
        self.max_adu = int(max_adu)
        self.exposure_ms = float(exposure_ms)
        self.roi_px = roi_px


def decode_grayscale_bmp(source: bytes | str | Path) -> np.ndarray:
    """Decode an uncompressed 8-bit grayscale or identity-palette BMP into a (ny, nx) uint8 array.

    Compatible with Hamamatsu vendor correction patterns (e.g. CAL_SLM_780nm.bmp)
    without requiring Pillow or OpenCV.
    """
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    else:
        raw = bytes(source)

    if len(raw) < 54 or raw[:2] != b"BM":
        raise ValueError("Invalid BMP file: missing 'BM' signature or header too short.")

    bf_off_bits = struct.unpack_from("<I", raw, 10)[0]
    bi_size, width, height_signed, planes, bit_count, compression = struct.unpack_from(
        "<IiiHHII", raw, 14
    )[:6]
    if bi_size < 40 or planes != 1 or bit_count != 8 or compression != 0:
        raise ValueError(
            f"Unsupported BMP format (biSize={bi_size}, bitCount={bit_count}, compression={compression}); "
            "expected uncompressed 8-bit grayscale BMP."
        )
    if width <= 0 or height_signed == 0:
        raise ValueError(f"Invalid BMP dimensions ({width}x{height_signed}).")

    top_down = height_signed < 0
    height = abs(int(height_signed))

    # Validate grayscale palette if present between DIB header and pixel array
    palette_offset = 14 + bi_size
    if bf_off_bits >= palette_offset + 256 * 4:
        pal = np.frombuffer(raw, dtype=np.uint8, count=256 * 4, offset=palette_offset).reshape(256, 4)
        if not (np.array_equal(pal[:, 0], pal[:, 1]) and np.array_equal(pal[:, 1], pal[:, 2])):
            raise ValueError("BMP palette is not grayscale (R, G, B entries differ).")
        lut = pal[:, 0]
    else:
        lut = None

    row_stride = ((width + 3) // 4) * 4
    expected_bytes = row_stride * height
    if len(raw) < bf_off_bits + expected_bytes:
        raise ValueError(
            f"Truncated BMP pixel data: expected {bf_off_bits + expected_bytes} bytes, got {len(raw)}."
        )

    buf = np.frombuffer(raw, dtype=np.uint8, count=expected_bytes, offset=bf_off_bits).reshape(
        height, row_stride
    )
    img = buf[:, :width].copy()
    if not top_down:
        img = img[::-1, :].copy()
    if lut is not None:
        img = lut[img]
    return img


def encode_grayscale_bmp(levels: np.ndarray, bit_depth: int = 8) -> bytes:
    """Encode a 2D integer array (ny, nx) into a standard 8-bit grayscale BMP with 256-entry palette."""
    arr = np.asarray(levels, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("BMP encoding requires a non-empty 2D array.")
    if bit_depth != 8:
        max_in = float((1 << max(2, min(16, int(bit_depth)))) - 1)
        arr = np.round((arr / max(max_in, 1.0)) * 255.0)
    u8 = np.clip(arr, 0, 255).astype(np.uint8)
    height, width = u8.shape
    row_stride = ((width + 3) // 4) * 4
    padded = np.zeros((height, row_stride), dtype=np.uint8)
    padded[:, :width] = u8[::-1, :]  # bottom-up standard BMP row order
    pixel_bytes = padded.tobytes(order="C")

    palette = b"".join(bytes((i, i, i, 0)) for i in range(256))
    bf_off_bits = 14 + 40 + len(palette)
    file_size = bf_off_bits + len(pixel_bytes)

    file_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, bf_off_bits)
    dib_header = struct.pack(
        "<IiiHHIIiiII",
        40,
        width,
        height,
        1,
        8,
        0,
        len(pixel_bytes),
        2835,
        2835,
        256,
        256,
    )
    return file_header + dib_header + palette + pixel_bytes


def _resize_nearest_or_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = arr.shape
    if (in_h, in_w) == (out_h, out_w):
        return arr.astype(np.float64, copy=False)
    if in_h == 1 and in_w == 1:
        return np.full((out_h, out_w), float(arr[0, 0]), dtype=np.float64)
    ys = np.linspace(0.0, max(in_h - 1, 0), out_h)
    xs = np.linspace(0.0, max(in_w - 1, 0), out_w)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    return (
        (1.0 - wy) * (1.0 - wx) * arr[y0[:, None], x0[None, :]]
        + (1.0 - wy) * wx * arr[y0[:, None], x1[None, :]]
        + wy * (1.0 - wx) * arr[y1[:, None], x0[None, :]]
        + wy * wx * arr[y1[:, None], x1[None, :]]
    )


@dataclass
class SLMDeviceInfo:
    """Metadata and current state of an SLM hardware adapter."""

    driver_name: str
    serial_number: str = "SIM-SLM"
    resolution: tuple[int, int] = (1272, 1024)  # (width_px, height_px) = (nx, ny)
    pixel_pitch_um: tuple[float, float] = (12.5, 12.5)
    bit_depth: int = 8
    wavelength_nm: float = 780.0
    v_2pi: int | None = None
    settle_time_ms: float = 80.0
    active_slot: int = 0
    has_base_correction: bool = False
    base_correction_label: str = ""
    supports_readback: bool = False
    supports_slots: bool = False
    temperature_c: tuple[float, float] | None = None
    is_open: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        """Return 2D NumPy array shape ``(height_px, width_px) = (ny, nx)``."""
        return (int(self.resolution[1]), int(self.resolution[0]))

    @property
    def max_level(self) -> int:
        return (1 << max(2, min(16, int(self.bit_depth)))) - 1

    @property
    def effective_v_2pi(self) -> int:
        if self.v_2pi is not None and self.v_2pi > 0:
            return min(int(self.v_2pi), self.max_level)
        return self.max_level

    def to_dict(self) -> dict[str, Any]:
        return {
            "driver_name": self.driver_name,
            "serial_number": self.serial_number,
            "resolution": [int(self.resolution[0]), int(self.resolution[1])],
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "pixel_pitch_um": [float(self.pixel_pitch_um[0]), float(self.pixel_pitch_um[1])],
            "bit_depth": int(self.bit_depth),
            "wavelength_nm": float(self.wavelength_nm),
            "v_2pi": int(self.effective_v_2pi),
            "settle_time_ms": float(self.settle_time_ms),
            "active_slot": int(self.active_slot),
            "has_base_correction": bool(self.has_base_correction),
            "base_correction_label": self.base_correction_label,
            "supports_readback": bool(self.supports_readback),
            "supports_slots": bool(self.supports_slots),
            "temperature_c": list(self.temperature_c) if self.temperature_c is not None else None,
            "is_open": bool(self.is_open),
            "extra": dict(self.extra),
        }


@dataclass
class SLMAppliedState:
    """Receipt returned after writing a pattern to an SLM hardware adapter."""

    revision: int
    shape: tuple[int, int]
    slot: int
    settled: bool
    settle_time_ms: float
    applied_at: str
    readback_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": int(self.revision),
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "slot": int(self.slot),
            "settled": bool(self.settled),
            "settle_time_ms": float(self.settle_time_ms),
            "applied_at": self.applied_at,
            "readback_verified": self.readback_verified,
        }


@dataclass
class CameraDeviceInfo:
    """Metadata and current configuration of a camera hardware adapter."""

    driver_name: str
    serial_number: str = "SIM-CAM"
    sensor_resolution: tuple[int, int] = (4608, 3456)  # (width_px, height_px) = (nx, ny)
    pixel_pitch_um: tuple[float, float] = (1.34, 1.34)
    bit_depth: int = 8
    exposure_ms: float = 0.03
    analog_gain: float = 1.0
    digital_gain: float = 1.0
    auto_exposure: bool = False
    gamma: float | None = None
    roi_px: tuple[int, int, int, int] | None = None  # (x0, y0, width, height)
    frames_to_average: int = 1
    has_dark_frame: bool = False
    dark_frame_exposure_ms: float | None = None
    is_open: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def sensor_shape(self) -> tuple[int, int]:
        """Full sensor NumPy shape ``(height_px, width_px) = (ny, nx)``."""
        return (int(self.sensor_resolution[1]), int(self.sensor_resolution[0]))

    @property
    def active_shape(self) -> tuple[int, int]:
        """Active capture shape ``(height_px, width_px)`` accounting for ``roi_px``."""
        if self.roi_px is not None:
            return (int(self.roi_px[3]), int(self.roi_px[2]))
        return self.sensor_shape

    @property
    def max_adu(self) -> int:
        return (1 << max(6, min(16, int(self.bit_depth)))) - 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "driver_name": self.driver_name,
            "serial_number": self.serial_number,
            "sensor_resolution": [int(self.sensor_resolution[0]), int(self.sensor_resolution[1])],
            "sensor_shape": [int(self.sensor_shape[0]), int(self.sensor_shape[1])],
            "active_shape": [int(self.active_shape[0]), int(self.active_shape[1])],
            "pixel_pitch_um": [float(self.pixel_pitch_um[0]), float(self.pixel_pitch_um[1])],
            "bit_depth": int(self.bit_depth),
            "max_adu": int(self.max_adu),
            "exposure_ms": float(self.exposure_ms),
            "analog_gain": float(self.analog_gain),
            "digital_gain": float(self.digital_gain),
            "auto_exposure": bool(self.auto_exposure),
            "gamma": float(self.gamma) if self.gamma is not None else None,
            "roi_px": list(self.roi_px) if self.roi_px is not None else None,
            "frames_to_average": int(self.frames_to_average),
            "has_dark_frame": bool(self.has_dark_frame),
            "dark_frame_exposure_ms": self.dark_frame_exposure_ms,
            "is_open": bool(self.is_open),
            "extra": dict(self.extra),
        }


@dataclass
class CapturedFrameBatch:
    """Multi-frame camera capture result with unaveraged raw peak and temporal noise statistics."""

    mean_adu: np.ndarray
    adu_u16: np.ndarray
    temporal_std_adu: np.ndarray | None
    temporal_noise_median: float
    raw_peak_adu: int
    saturated_pixels: int
    is_saturated: bool
    frames_averaged: int
    bit_depth: int
    exposure_ms: float
    analog_gain: float
    roi_px: tuple[int, int, int, int] | None
    dark_subtracted: bool
    applied_slm_revision: int | None
    captured_at: str

    @property
    def max_adu(self) -> int:
        return (1 << max(6, min(16, int(self.bit_depth)))) - 1

    def to_summary_dict(self) -> dict[str, Any]:
        h, w = self.adu_u16.shape
        return {
            "width": int(w),
            "height": int(h),
            "bit_depth": int(self.bit_depth),
            "max_adu": int(self.max_adu),
            "raw_peak_adu": int(self.raw_peak_adu),
            "mean_peak_adu": float(np.max(self.mean_adu)) if self.mean_adu.size else 0.0,
            "saturated_pixels": int(self.saturated_pixels),
            "is_saturated": bool(self.is_saturated),
            "frames_averaged": int(self.frames_averaged),
            "temporal_noise_median": round(float(self.temporal_noise_median), 4),
            "exposure_ms": float(self.exposure_ms),
            "analog_gain": float(self.analog_gain),
            "roi_px": list(self.roi_px) if self.roi_px is not None else None,
            "dark_subtracted": bool(self.dark_subtracted),
            "applied_slm_revision": self.applied_slm_revision,
            "captured_at": self.captured_at,
        }


@dataclass
class CameraSLMCalibration:
    """Fourier & coordinate calibration between SLM and Camera (compatible with slmsuite setup.npz).

    In slmsuite's FourierSLM convention:
    - ``kxy`` is the normalized deflection angle ``(dx_focal / f, dy_focal / f)`` (radians in paraxial limit).
    - Camera pixel position ``(col_i, row_j) = fourier_M @ kxy + fourier_b``.
    - ``phase_correction_rad`` is the static backplane + defocus wavefront correction (shape ``slm_shape``).
    - ``attenuation_phase_rad`` is an optional diffraction-attenuation grating/mask kept separate from
      ``phase_correction_rad`` so physical attenuation changes never corrupt wavefront calibration.
    """

    slm_shape: tuple[int, int] = (1024, 1272)  # (ny, nx)
    camera_shape: tuple[int, int] = (3456, 4608)  # (ny, nx)
    slm_pitch_um: tuple[float, float] = (12.5, 12.5)
    camera_pitch_um: tuple[float, float] = (1.34, 1.34)
    wavelength_nm: float = 780.0
    focal_length_mm: float = 100.0
    beam_radius_mm: float = 1.862  # 1/e^2 intensity radius; field amplitude is exp(-r^2/w^2)
    beam_center_mm: tuple[float, float] = (0.0, 0.0)
    focus_coefficient: float = 0.0
    fourier_M: np.ndarray | None = None  # shape (2, 2): maps kxy (rad) -> camera (col_i, row_j)
    fourier_b: np.ndarray | None = None  # shape (2,): zero-order camera pixel (col_i0, row_j0)
    mapping_residual_px: float | None = None
    signal_roi_px: tuple[int, int, int, int] | None = None  # (x0, y0, w, h) excluding 0th order
    phase_correction_rad: np.ndarray | None = None  # shape (ny, nx)
    attenuation_phase_rad: np.ndarray | None = None  # shape (ny, nx)
    analog_gain: float | None = None
    digital_gain: tuple[float, ...] | None = None
    gamma: float | None = None
    exposure_ms: float | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def validate_devices(
        self,
        slm_info: SLMDeviceInfo | None = None,
        cam_info: CameraDeviceInfo | None = None,
    ) -> None:
        """Verify that attached hardware dimensions and pixel pitches match this saved calibration."""
        if slm_info is not None:
            if tuple(slm_info.shape) != tuple(self.slm_shape):
                raise ValueError(
                    f"SLM shape {slm_info.shape} does not match calibration slm_shape {self.slm_shape}; "
                    "re-calibrate before running closed-loop feedback."
                )
            if not np.allclose(slm_info.pixel_pitch_um, self.slm_pitch_um, rtol=1e-3, atol=1e-3):
                raise ValueError(
                    f"SLM pixel pitch {slm_info.pixel_pitch_um} um does not match calibration {self.slm_pitch_um} um."
                )
        if cam_info is not None:
            if tuple(cam_info.sensor_shape) != tuple(self.camera_shape):
                raise ValueError(
                    f"Camera sensor shape {cam_info.sensor_shape} does not match calibration camera_shape {self.camera_shape}."
                )
            if not np.allclose(cam_info.pixel_pitch_um, self.camera_pitch_um, rtol=1e-3, atol=1e-3):
                raise ValueError(
                    f"Camera pixel pitch {cam_info.pixel_pitch_um} um does not match calibration {self.camera_pitch_um} um."
                )

    def tilt_mrad_to_camera_ij(self, tx_mrad: float, ty_mrad: float) -> tuple[float, float]:
        """Convert SLM grating deflection angles (tx_mrad, ty_mrad) to camera pixel (col_i, row_j)."""
        if self.fourier_M is None or self.fourier_b is None:
            raise ValueError("Fourier affine calibration (M, b) is not loaded.")
        kxy = np.array([tx_mrad * 1e-3, ty_mrad * 1e-3], dtype=np.float64)
        ij = np.asarray(self.fourier_M, dtype=np.float64) @ kxy + np.asarray(self.fourier_b, dtype=np.float64)
        return (float(ij[0]), float(ij[1]))

    def camera_ij_to_tilt_mrad(self, col_i: float, row_j: float) -> tuple[float, float]:
        """Convert camera pixel coordinates (col_i, row_j) to SLM grating deflection (tx_mrad, ty_mrad)."""
        if self.fourier_M is None or self.fourier_b is None:
            raise ValueError("Fourier affine calibration (M, b) is not loaded.")
        delta = np.array([col_i, row_j], dtype=np.float64) - np.asarray(self.fourier_b, dtype=np.float64)
        kxy = np.linalg.pinv(np.asarray(self.fourier_M, dtype=np.float64), rcond=1e-6) @ delta
        return (float(kxy[0] * 1000.0), float(kxy[1] * 1000.0))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "slm_shape": [int(self.slm_shape[0]), int(self.slm_shape[1])],
            "slm_resolution": [int(self.slm_shape[1]), int(self.slm_shape[0])],
            "camera_shape": [int(self.camera_shape[0]), int(self.camera_shape[1])],
            "camera_resolution": [int(self.camera_shape[1]), int(self.camera_shape[0])],
            "slm_pitch_um": [float(self.slm_pitch_um[0]), float(self.slm_pitch_um[1])],
            "camera_pitch_um": [float(self.camera_pitch_um[0]), float(self.camera_pitch_um[1])],
            "wavelength_nm": float(self.wavelength_nm),
            "focal_length_mm": float(self.focal_length_mm),
            "beam_radius_mm": float(self.beam_radius_mm),
            "beam_center_mm": [float(self.beam_center_mm[0]), float(self.beam_center_mm[1])],
            "focus_coefficient": float(self.focus_coefficient),
            "fourier_M": self.fourier_M.tolist() if self.fourier_M is not None else None,
            "fourier_b": self.fourier_b.tolist() if self.fourier_b is not None else None,
            "mapping_residual_px": self.mapping_residual_px,
            "signal_roi_px": list(self.signal_roi_px) if self.signal_roi_px is not None else None,
            "has_phase_correction": self.phase_correction_rad is not None,
            "has_attenuation_phase": bool(
                self.attenuation_phase_rad is not None and np.any(np.abs(self.attenuation_phase_rad) > 1e-9)
            ),
            "analog_gain": self.analog_gain,
            "digital_gain": list(self.digital_gain) if self.digital_gain is not None else None,
            "gamma": self.gamma,
            "exposure_ms": self.exposure_ms,
        }

    @classmethod
    def load_npz(cls, path: str | Path) -> "CameraSLMCalibration":
        """Load calibration from a setup.npz archive (compatible with slmsuite FourierSLM calibration)."""
        p = Path(path)
        with np.load(p, allow_pickle=False) as data:
            files = set(data.files)
            slm_shape_arr = data["slm_shape"] if "slm_shape" in files else np.array([1024, 1272])
            cam_shape_arr = data["camera_shape"] if "camera_shape" in files else np.array([3456, 4608])
            slm_pitch = data["slm_pitch_um"] if "slm_pitch_um" in files else np.array([12.5, 12.5])
            cam_pitch = data["camera_pitch_um"] if "camera_pitch_um" in files else np.array([1.34, 1.34])
            wav_um = float(data["wavelength_um"]) if "wavelength_um" in files else 0.78

            focal_mm = 100.0
            beam_r_mm = 1.862
            beam_c_mm: tuple[float, float] = (0.0, 0.0)
            extra: dict[str, Any] = {}
            if "config_json" in files:
                try:
                    cfg = json.loads(str(data["config_json"].item()))
                    extra["config_json"] = cfg
                    focal_mm = float(cfg.get("focal_length_mm", focal_mm))
                    beam_r_mm = float(cfg.get("beam_radius_mm", beam_r_mm))
                    bc = cfg.get("beam_center_mm", [0.0, 0.0])
                    if isinstance(bc, list) and len(bc) == 2:
                        beam_c_mm = (float(bc[0]), float(bc[1]))
                except Exception:
                    pass
            if "spec_json" in files:
                try:
                    extra["spec_json"] = json.loads(str(data["spec_json"].item()))
                except Exception:
                    pass

            M = np.array(data["M"], dtype=np.float64) if "M" in files else None
            b = np.array(data["b"], dtype=np.float64) if "b" in files else None
            # Apply mapping_update_A / mapping_update_translation if stored in setup.npz
            if M is not None and b is not None and "mapping_update_A" in files and "mapping_update_translation" in files:
                extra["mapping_update_A"] = np.array(data["mapping_update_A"], dtype=np.float64).tolist()
                extra["mapping_update_translation"] = np.array(
                    data["mapping_update_translation"], dtype=np.float64
                ).tolist()

            phase_corr = (
                np.array(data["base_phase_correction"], dtype=np.float32)
                if "base_phase_correction" in files
                else (
                    np.array(data["phase_correction"], dtype=np.float32)
                    if "phase_correction" in files
                    else None
                )
            )
            atten_phase = (
                np.array(data["attenuation_phase"], dtype=np.float32)
                if "attenuation_phase" in files
                else None
            )
            exp_ms = float(data["exposure_s"]) * 1000.0 if "exposure_s" in files else None
            dig_gain = (
                tuple(float(v) for v in np.asarray(data["digital_gain"]).ravel())
                if "digital_gain" in files
                else None
            )
            roi_px: tuple[int, int, int, int] | None = None
            if "signal_roi_px" in files:
                r = np.asarray(data["signal_roi_px"]).ravel()
                if r.size == 4:
                    roi_px = (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

            return cls(
                slm_shape=(int(slm_shape_arr[0]), int(slm_shape_arr[1])),
                camera_shape=(int(cam_shape_arr[0]), int(cam_shape_arr[1])),
                slm_pitch_um=(float(slm_pitch[0]), float(slm_pitch[1])),
                camera_pitch_um=(float(cam_pitch[0]), float(cam_pitch[1])),
                wavelength_nm=round(wav_um * 1000.0, 4),
                focal_length_mm=focal_mm,
                beam_radius_mm=beam_r_mm,
                beam_center_mm=beam_c_mm,
                focus_coefficient=float(data["focus_coefficient"]) if "focus_coefficient" in files else 0.0,
                fourier_M=M,
                fourier_b=b,
                mapping_residual_px=float(data["mapping_residual_px"]) if "mapping_residual_px" in files else None,
                signal_roi_px=roi_px,
                phase_correction_rad=phase_corr,
                attenuation_phase_rad=atten_phase,
                analog_gain=float(data["analog_gain"]) if "analog_gain" in files else None,
                digital_gain=dig_gain,
                gamma=float(data["gamma"]) if "gamma" in files else None,
                exposure_ms=exp_ms,
                extra_meta=extra,
            )

    def save_npz(self, path: str | Path) -> Path:
        """Save calibration to a setup.npz archive compatible with slmsuite FourierSLM scripts."""
        p = Path(path)
        payload: dict[str, Any] = {
            "slm_shape": np.array(self.slm_shape, dtype=np.int64),
            "camera_shape": np.array(self.camera_shape, dtype=np.int64),
            "slm_pitch_um": np.array(self.slm_pitch_um, dtype=np.float64),
            "camera_pitch_um": np.array(self.camera_pitch_um, dtype=np.float64),
            "wavelength_um": np.array(self.wavelength_nm * 1e-3, dtype=np.float64),
            "focus_coefficient": np.array(self.focus_coefficient, dtype=np.float64),
        }
        if self.fourier_M is not None:
            payload["M"] = np.asarray(self.fourier_M, dtype=np.float64)
        if self.fourier_b is not None:
            payload["b"] = np.asarray(self.fourier_b, dtype=np.float64)
        if self.mapping_residual_px is not None:
            payload["mapping_residual_px"] = np.array(self.mapping_residual_px, dtype=np.float64)
        if self.phase_correction_rad is not None:
            payload["phase_correction"] = np.asarray(self.phase_correction_rad, dtype=np.float32)
            payload["base_phase_correction"] = np.asarray(self.phase_correction_rad, dtype=np.float32)
        if self.attenuation_phase_rad is not None:
            payload["attenuation_phase"] = np.asarray(self.attenuation_phase_rad, dtype=np.float32)
        if self.signal_roi_px is not None:
            payload["signal_roi_px"] = np.array(self.signal_roi_px, dtype=np.int64)
        if self.analog_gain is not None:
            payload["analog_gain"] = np.array(int(round(self.analog_gain)), dtype=np.int64)
        if self.digital_gain is not None:
            payload["digital_gain"] = np.array([int(round(v)) for v in self.digital_gain], dtype=np.int64)
        if self.gamma is not None:
            payload["gamma"] = np.array(int(round(self.gamma)), dtype=np.int64)
        if self.exposure_ms is not None:
            payload["exposure_s"] = np.array(self.exposure_ms * 1e-3, dtype=np.float64)
        cfg = dict(self.extra_meta.get("config_json") or {})
        cfg.setdefault("focal_length_mm", self.focal_length_mm)
        cfg.setdefault("beam_radius_mm", self.beam_radius_mm)
        cfg.setdefault("beam_center_mm", list(self.beam_center_mm))
        payload["config_json"] = np.array(json.dumps(cfg))
        np.savez(p, **payload)
        return p


class SLMHardwareAdapter(ABC):
    """Abstract base class for physical or virtual SLM hardware controllers.

    Subclasses only need to implement:
    - ``_open_hw()``
    - ``_close_hw()``
    - ``_write_gray_hw(levels: np.ndarray, slot: int) -> None``
    And optionally:
    - ``_readback_gray_hw() -> np.ndarray | None``
    - ``_select_slot_hw(slot: int) -> None``
    - ``_read_temperature_hw() -> tuple[float, float] | None``
    """

    def __init__(
        self,
        *,
        driver_name: str = "generic_slm",
        serial_number: str = "SLM-001",
        resolution: tuple[int, int] = (1272, 1024),
        pixel_pitch_um: tuple[float, float] = (12.5, 12.5),
        bit_depth: int = 8,
        wavelength_nm: float = 780.0,
        v_2pi: int | None = None,
        settle_time_ms: float = 80.0,
        supports_readback: bool = False,
        supports_slots: bool = False,
    ) -> None:
        self._info = SLMDeviceInfo(
            driver_name=driver_name,
            serial_number=serial_number,
            resolution=(int(resolution[0]), int(resolution[1])),
            pixel_pitch_um=(float(pixel_pitch_um[0]), float(pixel_pitch_um[1])),
            bit_depth=int(bit_depth),
            wavelength_nm=float(wavelength_nm),
            v_2pi=v_2pi,
            settle_time_ms=max(0.0, float(settle_time_ms)),
            supports_readback=supports_readback,
            supports_slots=supports_slots,
        )
        self._base_correction_rad: np.ndarray | None = None
        self._last_gray_levels: np.ndarray | None = None
        self._revision: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self._info.shape

    @property
    def resolution(self) -> tuple[int, int]:
        return self._info.resolution

    @property
    def revision(self) -> int:
        return self._revision

    def get_info(self) -> SLMDeviceInfo:
        temp = self._read_temperature_hw() if self._info.is_open else None
        if temp is not None:
            self._info.temperature_c = temp
        self._info.has_base_correction = self._base_correction_rad is not None
        return self._info

    def open(self) -> SLMDeviceInfo:
        if not self._info.is_open:
            self._open_hw()
            self._info.is_open = True
        return self.get_info()

    def close(self) -> None:
        if self._info.is_open:
            try:
                self._close_hw()
            finally:
                self._info.is_open = False

    def __enter__(self) -> "SLMHardwareAdapter":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def set_base_correction(self, correction_rad: np.ndarray | None, *, label: str = "custom_correction") -> None:
        """Set or clear the static backplane/wavefront phase correction map (in radians)."""
        if correction_rad is None:
            self._base_correction_rad = None
            self._info.has_base_correction = False
            self._info.base_correction_label = ""
            return
        arr = np.asarray(correction_rad, dtype=np.float64)
        if arr.ndim != 2 or not np.all(np.isfinite(arr)):
            raise ValueError("base_correction_rad must be a finite 2D array in radians.")
        ny, nx = self.shape
        if arr.shape != (ny, nx):
            arr = _resize_nearest_or_bilinear(arr, ny, nx)
        self._base_correction_rad = arr.astype(np.float64, copy=True)
        self._info.has_base_correction = True
        self._info.base_correction_label = str(label)

    def get_base_correction(self) -> np.ndarray | None:
        return None if self._base_correction_rad is None else self._base_correction_rad.copy()

    def load_vendor_correction_bmp(
        self,
        path: str | Path,
        *,
        v_2pi: int | None = None,
    ) -> np.ndarray:
        """Load an 8-bit grayscale vendor correction BMP (e.g. CAL_SLM_780nm.bmp) as base correction."""
        p = Path(path)
        u8 = decode_grayscale_bmp(p)
        denom = float(v_2pi if (v_2pi is not None and v_2pi > 0) else (self._info.effective_v_2pi + 1))
        corr_rad = (u8.astype(np.float64) / max(denom, 1.0)) * (2.0 * math.pi)
        self.set_base_correction(corr_rad, label=p.name)
        return self._base_correction_rad  # type: ignore[return-value]

    def phase_rad_to_gray(
        self,
        phase_rad: np.ndarray,
        *,
        include_correction: bool = True,
    ) -> np.ndarray:
        """Convert continuous phase (rad) into hardware gray levels ``[0, max_level]`` of shape ``(ny, nx)``."""
        arr = np.asarray(phase_rad, dtype=np.float64)
        if arr.ndim != 2 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("phase_rad must be a finite, non-empty 2D array.")
        ny, nx = self.shape
        if arr.shape != (ny, nx):
            arr = _resize_nearest_or_bilinear(arr, ny, nx)
        if include_correction and self._base_correction_rad is not None:
            arr = arr + self._base_correction_rad
        wrapped = np.mod(arr, 2.0 * math.pi)
        v2pi = float(self._info.effective_v_2pi)
        max_lvl = self._info.max_level
        quant = np.clip(np.round((wrapped / (2.0 * math.pi)) * v2pi), 0, max_lvl)
        dtype = np.uint8 if self._info.bit_depth <= 8 else np.uint16
        return quant.astype(dtype)

    def set_phase_rad(
        self,
        phase_rad: np.ndarray,
        *,
        settle: bool = True,
        slot: int = 0,
        include_correction: bool = True,
        verify_readback: bool = False,
    ) -> SLMAppliedState:
        """Quantize phase (plus optional base correction) and upload to the SLM."""
        gray = self.phase_rad_to_gray(phase_rad, include_correction=include_correction)
        return self.set_gray_levels(
            gray,
            settle=settle,
            slot=slot,
            verify_readback=verify_readback,
        )

    def set_gray_levels(
        self,
        levels: np.ndarray,
        *,
        settle: bool = True,
        slot: int = 0,
        verify_readback: bool = False,
    ) -> SLMAppliedState:
        """Upload raw quantized gray levels ``(ny, nx)`` to the SLM."""
        if not self._info.is_open:
            self.open()
        arr = np.asarray(levels)
        ny, nx = self.shape
        if arr.shape != (ny, nx):
            arr = np.round(_resize_nearest_or_bilinear(arr.astype(np.float64), ny, nx))
        dtype = np.uint8 if self._info.bit_depth <= 8 else np.uint16
        clean = np.clip(arr, 0, self._info.max_level).astype(dtype, copy=False)

        self._write_gray_hw(clean, int(slot))
        self._info.active_slot = int(slot)
        self._last_gray_levels = clean.copy()
        self._revision += 1

        readback_ok: bool | None = None
        if verify_readback and self._info.supports_readback:
            rb = self.readback_display()
            readback_ok = bool(rb is not None and np.array_equal(rb, clean))

        settled = False
        if settle and self._info.settle_time_ms > 0.0:
            time.sleep(self._info.settle_time_ms * 1e-3)
            settled = True
        elif settle:
            settled = True

        return SLMAppliedState(
            revision=self._revision,
            shape=(ny, nx),
            slot=int(slot),
            settled=settled,
            settle_time_ms=self._info.settle_time_ms if settled else 0.0,
            applied_at=datetime.now(timezone.utc).isoformat(),
            readback_verified=readback_ok,
        )

    def readback_display(self) -> np.ndarray | None:
        if not self._info.is_open:
            self.open()
        rb = self._readback_gray_hw()
        if rb is not None:
            return rb
        return None if self._last_gray_levels is None else self._last_gray_levels.copy()

    def select_slot(self, slot: int, *, settle: bool = True) -> None:
        if not self._info.is_open:
            self.open()
        self._select_slot_hw(int(slot))
        self._info.active_slot = int(slot)
        self._revision += 1
        if settle and self._info.settle_time_ms > 0.0:
            time.sleep(self._info.settle_time_ms * 1e-3)

    @abstractmethod
    def _open_hw(self) -> None:
        """Open hardware transport."""

    @abstractmethod
    def _close_hw(self) -> None:
        """Close hardware transport and release handle."""

    @abstractmethod
    def _write_gray_hw(self, levels: np.ndarray, slot: int) -> None:
        """Write a (ny, nx) uint8/uint16 array to hardware slot and display it."""

    def _readback_gray_hw(self) -> np.ndarray | None:
        return None

    def _select_slot_hw(self, slot: int) -> None:
        raise NotImplementedError(f"SLM driver '{self._info.driver_name}' does not support slot switching.")

    def _read_temperature_hw(self) -> tuple[float, float] | None:
        return None


class CameraHardwareAdapter(ABC):
    """Abstract base class for physical or virtual monochrome camera controllers.

    Subclasses only need to implement:
    - ``_open_hw()``
    - ``_close_hw()``
    - ``_flush_hw()``
    - ``_configure_hw(...)``
    - ``_grab_single_frame_hw() -> np.ndarray``
    """

    def __init__(
        self,
        *,
        driver_name: str = "generic_camera",
        serial_number: str = "CAM-001",
        sensor_resolution: tuple[int, int] = (4608, 3456),
        pixel_pitch_um: tuple[float, float] = (1.34, 1.34),
        bit_depth: int = 8,
        exposure_ms: float = 0.03,
        analog_gain: float = 1.0,
        digital_gain: float = 1.0,
        gamma: float | None = None,
    ) -> None:
        self._info = CameraDeviceInfo(
            driver_name=driver_name,
            serial_number=serial_number,
            sensor_resolution=(int(sensor_resolution[0]), int(sensor_resolution[1])),
            pixel_pitch_um=(float(pixel_pitch_um[0]), float(pixel_pitch_um[1])),
            bit_depth=int(bit_depth),
            exposure_ms=float(exposure_ms),
            analog_gain=float(analog_gain),
            digital_gain=float(digital_gain),
            auto_exposure=False,
            gamma=gamma,
        )
        self._dark_frame: np.ndarray | None = None
        self._dark_meta: tuple[float, float, float] | None = None  # (exposure_ms, analog_gain, digital_gain)

    def get_info(self) -> CameraDeviceInfo:
        self._info.has_dark_frame = self._dark_frame is not None
        self._info.dark_frame_exposure_ms = self._dark_meta[0] if self._dark_meta is not None else None
        return self._info

    def open(self) -> CameraDeviceInfo:
        if not self._info.is_open:
            self._open_hw()
            self._info.is_open = True
        return self.get_info()

    def close(self) -> None:
        if self._info.is_open:
            try:
                self._close_hw()
            finally:
                self._info.is_open = False

    def __enter__(self) -> "CameraHardwareAdapter":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def flush(self) -> None:
        if not self._info.is_open:
            self.open()
        self._flush_hw()

    def configure(
        self,
        *,
        exposure_ms: float | None = None,
        analog_gain: float | None = None,
        digital_gain: float | None = None,
        auto_exposure: bool | None = None,
        gamma: float | None = None,
        roi_px: tuple[int, int, int, int] | None = None,
        clear_roi: bool = False,
        frames_to_average: int | None = None,
    ) -> CameraDeviceInfo:
        if not self._info.is_open:
            self.open()
        if exposure_ms is not None:
            if not np.isfinite(exposure_ms) or exposure_ms <= 0.0:
                raise ValueError("exposure_ms must be finite and positive.")
        if analog_gain is not None and (not np.isfinite(analog_gain) or analog_gain <= 0.0):
            raise ValueError("analog_gain must be finite and positive.")
        if digital_gain is not None and (not np.isfinite(digital_gain) or digital_gain <= 0.0):
            raise ValueError("digital_gain must be finite and positive.")

        next_roi = self._info.roi_px
        if clear_roi:
            next_roi = None
        elif roi_px is not None:
            x0, y0, rw, rh = (int(roi_px[0]), int(roi_px[1]), int(roi_px[2]), int(roi_px[3]))
            sw, sh = self._info.sensor_resolution
            if x0 < 0 or y0 < 0 or rw < 4 or rh < 4 or x0 + rw > sw or y0 + rh > sh:
                raise ValueError(
                    f"ROI (x0={x0}, y0={y0}, w={rw}, h={rh}) is outside sensor bounds ({sw}x{sh})."
                )
            next_roi = (x0, y0, rw, rh)

        if frames_to_average is not None:
            self._info.frames_to_average = max(1, min(64, int(frames_to_average)))

        self._configure_hw(
            exposure_ms=exposure_ms,
            analog_gain=analog_gain,
            digital_gain=digital_gain,
            auto_exposure=False if auto_exposure is None else bool(auto_exposure),
            gamma=gamma,
            roi_px=next_roi,
        )
        if exposure_ms is not None:
            self._info.exposure_ms = float(exposure_ms)
        if analog_gain is not None:
            self._info.analog_gain = float(analog_gain)
        if digital_gain is not None:
            self._info.digital_gain = float(digital_gain)
        if auto_exposure is not None:
            self._info.auto_exposure = bool(auto_exposure)
        if gamma is not None:
            self._info.gamma = float(gamma)
        self._info.roi_px = next_roi
        return self.get_info()

    def _crop_roi(
        self, frame: np.ndarray, roi_px: tuple[int, int, int, int] | None
    ) -> np.ndarray:
        if roi_px is None:
            return frame
        x0, y0, rw, rh = roi_px
        # If the underlying driver already cropped in hardware, shape matches (rh, rw)
        if frame.shape == (rh, rw):
            return frame
        return frame[y0 : y0 + rh, x0 : x0 + rw]

    def capture(
        self,
        *,
        frames: int | None = None,
        flush_first: bool = True,
        roi_px: tuple[int, int, int, int] | None = None,
        subtract_dark: bool = False,
        applied_slm_revision: int | None = None,
    ) -> CapturedFrameBatch:
        """Flush stale buffer, grab N frames, and compute mean, temporal noise, and true raw peak."""
        if not self._info.is_open:
            self.open()
        n_frames = max(1, int(frames if frames is not None else self._info.frames_to_average))
        active_roi = roi_px if roi_px is not None else self._info.roi_px
        if active_roi is not None:
            x0, y0, rw, rh = (int(active_roi[0]), int(active_roi[1]), int(active_roi[2]), int(active_roi[3]))
            sw, sh = self._info.sensor_resolution
            if x0 < 0 or y0 < 0 or rw < 4 or rh < 4 or x0 + rw > sw or y0 + rh > sh:
                raise ValueError(f"Capture ROI {active_roi} exceeds sensor ({sw}x{sh}).")
            active_roi = (x0, y0, rw, rh)

        if flush_first:
            self._flush_hw()

        max_adu = self._info.max_adu
        sat_thresh = int(math.ceil(0.99 * max_adu))
        acc_sum: np.ndarray | None = None
        acc_sq: np.ndarray | None = None
        raw_peak = 0
        sat_mask: np.ndarray | None = None

        for _ in range(n_frames):
            raw_full = np.asarray(self._grab_single_frame_hw())
            if raw_full.ndim != 2 or not np.all(np.isfinite(raw_full)):
                raise ValueError("Camera driver returned a non-2D or non-finite frame.")
            cropped = self._crop_roi(raw_full, active_roi)
            frame_peak = int(np.max(cropped))
            if frame_peak > raw_peak:
                raw_peak = frame_peak
            frame_sat = cropped >= sat_thresh
            sat_mask = frame_sat if sat_mask is None else (sat_mask | frame_sat)
            f64 = cropped.astype(np.float64)
            if acc_sum is None:
                acc_sum = f64
                acc_sq = f64 * f64 if n_frames >= 2 else None
            else:
                acc_sum = acc_sum + f64
                if acc_sq is not None:
                    acc_sq = acc_sq + f64 * f64

        assert acc_sum is not None
        mean_frame = acc_sum / float(n_frames)
        temporal_std: np.ndarray | None = None
        noise_med = 0.0
        if n_frames >= 2 and acc_sq is not None:
            # Temporal standard error of the mean across frames (matching top_hat_array.capture_with_noise)
            variance = np.maximum(0.0, acc_sq / float(n_frames) - mean_frame * mean_frame)
            temporal_std = np.sqrt(variance / float(n_frames - 1)).astype(np.float32)
            noise_med = float(np.median(temporal_std))

        dark_used = False
        if subtract_dark and self._dark_frame is not None:
            if self._dark_meta is not None:
                d_exp, d_ag, d_dg = self._dark_meta
                if (
                    not math.isclose(d_exp, self._info.exposure_ms, rel_tol=1e-2, abs_tol=1e-6)
                    or not math.isclose(d_ag, self._info.analog_gain, rel_tol=1e-2, abs_tol=1e-6)
                    or not math.isclose(d_dg, self._info.digital_gain, rel_tol=1e-2, abs_tol=1e-6)
                ):
                    raise RuntimeError(
                        f"Dark frame exposure/gain ({d_exp} ms, gain={d_ag}) does not match current "
                        f"camera settings ({self._info.exposure_ms} ms, gain={self._info.analog_gain}); "
                        "re-capture dark frame before subtracting."
                    )
            dark_crop = self._crop_roi(self._dark_frame, active_roi)
            if dark_crop.shape != mean_frame.shape:
                raise ValueError(
                    f"Dark frame shape {dark_crop.shape} does not match capture shape {mean_frame.shape}."
                )
            mean_frame = mean_frame - dark_crop
            dark_used = True

        adu_u16 = np.clip(np.round(mean_frame), 0, max_adu).astype(np.uint16)
        sat_count = int(np.count_nonzero(sat_mask)) if sat_mask is not None else 0

        return CapturedFrameBatch(
            mean_adu=mean_frame,
            adu_u16=adu_u16,
            temporal_std_adu=temporal_std,
            temporal_noise_median=noise_med,
            raw_peak_adu=raw_peak,
            saturated_pixels=sat_count,
            is_saturated=bool(raw_peak >= sat_thresh or sat_count > 0),
            frames_averaged=n_frames,
            bit_depth=self._info.bit_depth,
            exposure_ms=self._info.exposure_ms,
            analog_gain=self._info.analog_gain,
            roi_px=active_roi,
            dark_subtracted=dark_used,
            applied_slm_revision=applied_slm_revision,
            captured_at=datetime.now(timezone.utc).isoformat(),
        )

    def capture_dark_frame(self, *, frames: int = 5) -> np.ndarray:
        """Capture and store a full-frame dark reference at the current exposure and gain."""
        batch = self.capture(frames=max(1, int(frames)), flush_first=True, roi_px=None, subtract_dark=False)
        self._dark_frame = batch.mean_adu.copy()
        self._dark_meta = (self._info.exposure_ms, self._info.analog_gain, self._info.digital_gain)
        self._info.has_dark_frame = True
        self._info.dark_frame_exposure_ms = self._info.exposure_ms
        return self._dark_frame.copy()

    def clear_dark_frame(self) -> None:
        self._dark_frame = None
        self._dark_meta = None
        self._info.has_dark_frame = False
        self._info.dark_frame_exposure_ms = None

    def auto_expose_roi(
        self,
        *,
        roi_px: tuple[int, int, int, int] | None = None,
        target_fraction: tuple[float, float] = (0.10, 0.65),
        initial_ms: float | None = None,
        min_ms: float = 0.001,
        max_ms: float = 100.0,
        frames: int = 2,
    ) -> dict[str, Any]:
        """Find a positive unsaturated exposure in the signal ROI (ignoring off-ROI zero-order light).

        Ported from ``uniform_array.expose()``. Raises :class:`SaturationError` if the signal ROI
        still saturates at ``min_ms``, instructing the operator/Agent to add physical ND attenuation.
        """
        if not (0.0 < min_ms <= max_ms):
            raise ValueError("Require 0 < min_ms <= max_ms.")
        low_frac, high_frac = float(target_fraction[0]), float(target_fraction[1])
        if not (0.01 <= low_frac < high_frac <= 0.95):
            raise ValueError("target_fraction must satisfy 0.01 <= low < high <= 0.95.")

        requested_ms = float(np.clip(initial_ms if initial_ms is not None else self._info.exposure_ms, min_ms, max_ms))
        full_scale = float(self._info.max_adu)
        aim_frac = 0.5 * (low_frac + high_frac)
        previous_ms: float | None = None

        for step in range(16):
            self.configure(exposure_ms=requested_ms, auto_exposure=False)
            actual_ms = float(self._info.exposure_ms)
            if not np.isfinite(actual_ms) or actual_ms <= 0.0:
                raise RuntimeError("Camera reports non-positive exposure_ms; check driver exposure limits.")

            batch = self.capture(frames=max(1, int(frames)), flush_first=True, roi_px=roi_px, subtract_dark=False)
            peak = float(batch.raw_peak_adu)
            fraction = peak / max(full_scale, 1.0)

            if low_frac <= fraction <= high_frac:
                return {
                    "converged": True,
                    "iterations": step + 1,
                    "exposure_ms": actual_ms,
                    "raw_peak_adu": int(batch.raw_peak_adu),
                    "max_adu": int(full_scale),
                    "fill_fraction": round(fraction, 4),
                    "roi_px": list(batch.roi_px) if batch.roi_px is not None else None,
                }

            at_floor = actual_ms <= min_ms * (1.0 + 1e-3)
            at_ceil = actual_ms >= max_ms * (1.0 - 1e-3)
            stalled = previous_ms is not None and math.isclose(actual_ms, previous_ms, rel_tol=1e-3, abs_tol=1e-6)

            if (fraction > high_frac and (at_floor or stalled)):
                raise SaturationError(
                    f"Signal ROI still saturates or exceeds target at minimum exposure {actual_ms:g} ms "
                    f"(peak={batch.raw_peak_adu}/{int(full_scale)}). Add physical ND attenuation or lower "
                    "laser power; do not run closed-loop feedback on clipped images.",
                    peak_adu=peak,
                    max_adu=int(full_scale),
                    exposure_ms=actual_ms,
                    roi_px=batch.roi_px,
                )
            if (fraction < low_frac and (at_ceil or stalled)):
                raise RuntimeError(
                    f"Signal ROI too dark even at maximum exposure {actual_ms:g} ms "
                    f"(peak={batch.raw_peak_adu}/{int(full_scale)}). Check beam alignment or increase max_ms."
                )

            previous_ms = actual_ms
            scale = aim_frac / max(fraction, 1.0 / full_scale)
            requested_ms = float(np.clip(actual_ms * scale, min_ms, max_ms))

        raise RuntimeError("Could not converge to an unsaturated exposure within 16 steps.")

    @abstractmethod
    def _open_hw(self) -> None:
        """Open camera hardware handle."""

    @abstractmethod
    def _close_hw(self) -> None:
        """Close camera hardware handle."""

    @abstractmethod
    def _flush_hw(self) -> None:
        """Flush queued frames from driver buffer."""

    @abstractmethod
    def _configure_hw(
        self,
        *,
        exposure_ms: float | None = None,
        analog_gain: float | None = None,
        digital_gain: float | None = None,
        auto_exposure: bool = False,
        gamma: float | None = None,
        roi_px: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Apply camera exposure/gain/ROI parameters to hardware."""

    @abstractmethod
    def _grab_single_frame_hw(self) -> np.ndarray:
        """Grab a single raw monochrome 2D frame from hardware."""
