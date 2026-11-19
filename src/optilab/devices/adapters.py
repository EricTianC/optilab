"""Pluggable SLM and Camera hardware adapters for Linux and Windows rigs.

Includes:
1. ``InMemoryMockSLMAdapter`` & ``InMemoryMockCameraAdapter``: deterministic coupled
   hardware simulator (with DDR slots, readback, temperature, exposure scaling, dark offset,
   temporal noise, and off-axis zero-order saturation simulation).
2. ``SlmsuiteSLMAdapter`` & ``SlmsuiteCameraAdapter``: wraps any ``slmsuite`` SLM/Camera
   (including ``slmsuite_hamamatsu.Hamamatsu(device="E:")`` on Windows or ``/dev/sdb`` on Linux,
   and ``MindVision`` / ``Thorlabs`` / ``Basler`` / ``FLIR`` / ``OpenCV`` cameras).
3. ``CallableSLMAdapter`` & ``CallableCameraAdapter``: lightweight function-hook wrappers
   so an AI Agent on a Windows machine can adapt any vendor DLL/SDK in ~20 lines of Python.
4. Dynamic driver registry (``create_slm_adapter``, ``create_camera_adapter``) supporting
   built-in driver names and ``"my_module:factory_fn"`` import specs.
"""

from __future__ import annotations

import importlib
import math
from typing import Any, Callable
import numpy as np

from optilab.devices.contracts import (
    CameraDeviceInfo,
    CameraHardwareAdapter,
    SLMDeviceInfo,
    SLMHardwareAdapter,
)

SLMFactoryFn = Callable[..., SLMHardwareAdapter]
CameraFactoryFn = Callable[..., CameraHardwareAdapter]

_SLM_DRIVER_REGISTRY: dict[str, SLMFactoryFn] = {}
_CAMERA_DRIVER_REGISTRY: dict[str, CameraFactoryFn] = {}


def register_slm_driver(name: str, factory: SLMFactoryFn) -> None:
    """Register a named SLM hardware adapter factory."""
    _SLM_DRIVER_REGISTRY[name.strip().lower()] = factory


def register_camera_driver(name: str, factory: CameraFactoryFn) -> None:
    """Register a named Camera hardware adapter factory."""
    _CAMERA_DRIVER_REGISTRY[name.strip().lower()] = factory


class InMemoryMockSLMAdapter(SLMHardwareAdapter):
    """In-memory SLM hardware simulator with DDR frame slots, readback, and temperature."""

    def __init__(
        self,
        *,
        serial_number: str = "SIM-SLM-MOCK",
        resolution: tuple[int, int] = (1272, 1024),
        pixel_pitch_um: tuple[float, float] = (12.5, 12.5),
        bit_depth: int = 8,
        wavelength_nm: float = 780.0,
        v_2pi: int | None = None,
        settle_time_ms: float = 0.0,
        num_slots: int = 16,
    ) -> None:
        super().__init__(
            driver_name="mock_slm",
            serial_number=serial_number,
            resolution=resolution,
            pixel_pitch_um=pixel_pitch_um,
            bit_depth=bit_depth,
            wavelength_nm=wavelength_nm,
            v_2pi=v_2pi,
            settle_time_ms=settle_time_ms,
            supports_readback=True,
            supports_slots=True,
        )
        self._num_slots = max(2, int(num_slots))
        self._slots: dict[int, np.ndarray] = {}
        self._initial_display: np.ndarray | None = None

    def _open_hw(self) -> None:
        ny, nx = self.shape
        dtype = np.uint8 if self._info.bit_depth <= 8 else np.uint16
        zero = np.zeros((ny, nx), dtype=dtype)
        self._slots.setdefault(0, zero.copy())
        self._initial_display = self._slots[0].copy()
        self._info.extra["mode"] = "USB_MOCK"

    def _close_hw(self) -> None:
        pass

    def _write_gray_hw(self, levels: np.ndarray, slot: int) -> None:
        if not (0 <= slot < self._num_slots):
            raise ValueError(f"Mock SLM slot must be in [0, {self._num_slots - 1}], got {slot}.")
        self._slots[int(slot)] = np.array(levels, copy=True)

    def _readback_gray_hw(self) -> np.ndarray | None:
        slot = self._info.active_slot
        if slot in self._slots:
            return self._slots[slot].copy()
        return None

    def _select_slot_hw(self, slot: int) -> None:
        if not (0 <= slot < self._num_slots):
            raise ValueError(f"Mock SLM slot must be in [0, {self._num_slots - 1}], got {slot}.")
        if slot not in self._slots:
            ny, nx = self.shape
            dtype = np.uint8 if self._info.bit_depth <= 8 else np.uint16
            self._slots[slot] = np.zeros((ny, nx), dtype=dtype)

    def _read_temperature_hw(self) -> tuple[float, float] | None:
        return (26.5, 31.2)

    def estimate_blazed_tilt_mrad(self) -> tuple[float, float]:
        """Estimate effective linear grating tilt (tx_mrad, ty_mrad) from current display for mock coupling."""
        disp = self.readback_display()
        if disp is None or disp.size == 0:
            return (0.0, 0.0)
        v2pi = float(max(self._info.effective_v_2pi, 1))
        phi = (disp.astype(np.float64) / v2pi) * (2.0 * math.pi)
        if self._base_correction_rad is not None and self._base_correction_rad.shape == phi.shape:
            phi = phi - self._base_correction_rad
        phasor = np.exp(1j * phi)
        # Complex phase difference along x (cols) and y (rows)
        dx_rad = float(np.angle(np.mean(phasor[:, 1:] * np.conj(phasor[:, :-1]))))
        dy_rad = float(np.angle(np.mean(phasor[1:, :] * np.conj(phasor[:-1, :]))))
        wavelength_um = self._info.wavelength_nm * 1e-3
        px_um, py_um = self._info.pixel_pitch_um
        k_um = 2.0 * math.pi / max(wavelength_um, 1e-4)
        tx_mrad = (dx_rad / (k_um * max(px_um, 1e-3))) * 1000.0
        ty_mrad = (dy_rad / (k_um * max(py_um, 1e-3))) * 1000.0
        return (tx_mrad, ty_mrad)


class InMemoryMockCameraAdapter(CameraHardwareAdapter):
    """In-memory camera hardware simulator with exposure scaling, dark pedestal, shot/read noise,
    optional bright zero-order spot, and optional coupling to an ``InMemoryMockSLMAdapter``.
    """

    def __init__(
        self,
        *,
        serial_number: str = "SIM-CAM-MOCK",
        sensor_resolution: tuple[int, int] = (512, 512),
        pixel_pitch_um: tuple[float, float] = (3.45, 3.45),
        bit_depth: int = 8,
        exposure_ms: float = 0.03,
        analog_gain: float = 1.0,
        dark_pedestal_adu: float = 4.0,
        read_noise_adu: float = 1.2,
        signal_flux_adu_per_ms: float = 3500.0,
        zero_order_flux_adu_per_ms: float = 80000.0,
        zero_order_offset_px: tuple[float, float] = (-110.0, -90.0),
        signal_offset_px: tuple[float, float] = (40.0, 25.0),
        focal_length_mm: float = 100.0,
        coupled_slm: InMemoryMockSLMAdapter | None = None,
        custom_frame_generator: Callable[[CameraDeviceInfo], np.ndarray] | None = None,
        seed: int = 2026,
    ) -> None:
        super().__init__(
            driver_name="mock_camera",
            serial_number=serial_number,
            sensor_resolution=sensor_resolution,
            pixel_pitch_um=pixel_pitch_um,
            bit_depth=bit_depth,
            exposure_ms=exposure_ms,
            analog_gain=analog_gain,
        )
        self.dark_pedestal_adu = float(dark_pedestal_adu)
        self.read_noise_adu = float(read_noise_adu)
        self.signal_flux_adu_per_ms = float(signal_flux_adu_per_ms)
        self.zero_order_flux_adu_per_ms = float(zero_order_flux_adu_per_ms)
        self.zero_order_offset_px = (float(zero_order_offset_px[0]), float(zero_order_offset_px[1]))
        self.signal_offset_px = (float(signal_offset_px[0]), float(signal_offset_px[1]))
        self.focal_length_mm = float(focal_length_mm)
        self.coupled_slm = coupled_slm
        self.custom_frame_generator = custom_frame_generator
        self.shutter_open: bool = True
        self._rng = np.random.default_rng(seed)
        self._flush_count: int = 0

    def _open_hw(self) -> None:
        pass

    def _close_hw(self) -> None:
        pass

    def _flush_hw(self) -> None:
        self._flush_count += 1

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
        pass

    def _grab_single_frame_hw(self) -> np.ndarray:
        if self.custom_frame_generator is not None:
            return self.custom_frame_generator(self._info)

        ny, nx = self._info.sensor_shape
        max_adu = self._info.max_adu
        gain_product = self._info.analog_gain * self._info.digital_gain
        frame = np.full((ny, nx), self.dark_pedestal_adu, dtype=np.float64)

        if self.shutter_open:
            yy, xx = np.indices((ny, nx), dtype=np.float64)
            cx0 = 0.5 * (nx - 1)
            cy0 = 0.5 * (ny - 1)

            # Unmodulated 0th-order spot (can be bright enough to saturate full frame while signal ROI is unsaturated)
            if self.zero_order_flux_adu_per_ms > 0.0:
                zx = cx0 + self.zero_order_offset_px[0]
                zy = cy0 + self.zero_order_offset_px[1]
                z_peak = self.zero_order_flux_adu_per_ms * self._info.exposure_ms * gain_product
                r2_z = ((xx - zx) ** 2 + (yy - zy) ** 2) / (5.5 ** 2)
                frame += z_peak * np.exp(-2.0 * r2_z)

            # First-order diffracted signal spot shifted by SLM grating tilt if coupled
            sx = cx0 + self.signal_offset_px[0]
            sy = cy0 + self.signal_offset_px[1]
            if self.coupled_slm is not None:
                tx_mrad, ty_mrad = self.coupled_slm.estimate_blazed_tilt_mrad()
                pitch_x_mm = max(self._info.pixel_pitch_um[0] * 1e-3, 1e-6)
                pitch_y_mm = max(self._info.pixel_pitch_um[1] * 1e-3, 1e-6)
                sx += (self.focal_length_mm * (tx_mrad * 1e-3)) / pitch_x_mm
                sy += (self.focal_length_mm * (ty_mrad * 1e-3)) / pitch_y_mm

            s_peak = self.signal_flux_adu_per_ms * self._info.exposure_ms * gain_product
            r2_s = ((xx - sx) ** 2 + (yy - sy) ** 2) / (7.5 ** 2)
            frame += s_peak * np.exp(-2.0 * r2_s)

        if self.read_noise_adu > 0.0:
            frame += self._rng.normal(0.0, self.read_noise_adu, size=frame.shape)

        dtype = np.uint8 if self._info.bit_depth <= 8 else np.uint16
        return np.clip(np.round(frame), 0, max_adu).astype(dtype)


class CallableSLMAdapter(SLMHardwareAdapter):
    """Wrap arbitrary Python functions (e.g. Windows ctypes DLL calls) into an ``SLMHardwareAdapter``."""

    def __init__(
        self,
        *,
        write_gray_fn: Callable[[np.ndarray, int], None],
        readback_gray_fn: Callable[[], np.ndarray | None] | None = None,
        select_slot_fn: Callable[[int], None] | None = None,
        read_temp_fn: Callable[[], tuple[float, float] | None] | None = None,
        open_fn: Callable[[], None] | None = None,
        close_fn: Callable[[], None] | None = None,
        driver_name: str = "callable_slm",
        serial_number: str = "CUSTOM-SLM",
        resolution: tuple[int, int] = (1272, 1024),
        pixel_pitch_um: tuple[float, float] = (12.5, 12.5),
        bit_depth: int = 8,
        wavelength_nm: float = 780.0,
        v_2pi: int | None = None,
        settle_time_ms: float = 80.0,
    ) -> None:
        super().__init__(
            driver_name=driver_name,
            serial_number=serial_number,
            resolution=resolution,
            pixel_pitch_um=pixel_pitch_um,
            bit_depth=bit_depth,
            wavelength_nm=wavelength_nm,
            v_2pi=v_2pi,
            settle_time_ms=settle_time_ms,
            supports_readback=readback_gray_fn is not None,
            supports_slots=select_slot_fn is not None,
        )
        self._write_fn = write_gray_fn
        self._readback_fn = readback_gray_fn
        self._slot_fn = select_slot_fn
        self._temp_fn = read_temp_fn
        self._open_fn = open_fn
        self._close_fn = close_fn

    def _open_hw(self) -> None:
        if self._open_fn is not None:
            self._open_fn()

    def _close_hw(self) -> None:
        if self._close_fn is not None:
            self._close_fn()

    def _write_gray_hw(self, levels: np.ndarray, slot: int) -> None:
        self._write_fn(levels, slot)

    def _readback_gray_hw(self) -> np.ndarray | None:
        return self._readback_fn() if self._readback_fn is not None else None

    def _select_slot_hw(self, slot: int) -> None:
        if self._slot_fn is None:
            super()._select_slot_hw(slot)
        else:
            self._slot_fn(slot)

    def _read_temperature_hw(self) -> tuple[float, float] | None:
        return self._temp_fn() if self._temp_fn is not None else None


class CallableCameraAdapter(CameraHardwareAdapter):
    """Wrap arbitrary Python camera functions (e.g. Windows SDK / ctypes / PySpin) into a ``CameraHardwareAdapter``."""

    def __init__(
        self,
        *,
        grab_frame_fn: Callable[[], np.ndarray],
        set_exposure_ms_fn: Callable[[float], float | None] | None = None,
        set_gain_fn: Callable[[float], None] | None = None,
        flush_fn: Callable[[], None] | None = None,
        open_fn: Callable[[], None] | None = None,
        close_fn: Callable[[], None] | None = None,
        driver_name: str = "callable_camera",
        serial_number: str = "CUSTOM-CAM",
        sensor_resolution: tuple[int, int] = (4608, 3456),
        pixel_pitch_um: tuple[float, float] = (1.34, 1.34),
        bit_depth: int = 8,
        exposure_ms: float = 0.03,
        analog_gain: float = 1.0,
    ) -> None:
        super().__init__(
            driver_name=driver_name,
            serial_number=serial_number,
            sensor_resolution=sensor_resolution,
            pixel_pitch_um=pixel_pitch_um,
            bit_depth=bit_depth,
            exposure_ms=exposure_ms,
            analog_gain=analog_gain,
        )
        self._grab_fn = grab_frame_fn
        self._exp_fn = set_exposure_ms_fn
        self._gain_fn = set_gain_fn
        self._flush_fn = flush_fn
        self._open_fn = open_fn
        self._close_fn = close_fn

    def _open_hw(self) -> None:
        if self._open_fn is not None:
            self._open_fn()

    def _close_hw(self) -> None:
        if self._close_fn is not None:
            self._close_fn()

    def _flush_hw(self) -> None:
        if self._flush_fn is not None:
            self._flush_fn()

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
        if exposure_ms is not None and self._exp_fn is not None:
            actual = self._exp_fn(float(exposure_ms))
            if actual is not None and np.isfinite(actual) and actual > 0.0:
                self._info.exposure_ms = float(actual)
        if analog_gain is not None and self._gain_fn is not None:
            self._gain_fn(float(analog_gain))

    def _grab_single_frame_hw(self) -> np.ndarray:
        return self._grab_fn()


class SlmsuiteSLMAdapter(SLMHardwareAdapter):
    """Adapter wrapping any ``slmsuite.hardware.slms.slm.SLM`` instance (including ``slmsuite_hamamatsu.Hamamatsu``)."""

    def __init__(
        self,
        slm_obj: Any,
        *,
        driver_name: str = "slmsuite_slm",
        v_2pi: int | None = None,
        settle_time_ms: float = 80.0,
    ) -> None:
        shape = tuple(int(v) for v in getattr(slm_obj, "shape", (1024, 1272)))
        res = (shape[1], shape[0])  # (width=nx, height=ny)
        pitch = getattr(slm_obj, "pitch_um", (12.5, 12.5))
        pitch_pair = (float(pitch[0]), float(pitch[1])) if hasattr(pitch, "__len__") else (float(pitch), float(pitch))
        bitdepth = int(getattr(slm_obj, "bitdepth", 8))
        wav_um = float(getattr(slm_obj, "wav_um", 0.78))
        serial = str(getattr(slm_obj, "serial_number", "") or getattr(slm_obj, "name", "SLMSUITE-SLM"))

        super().__init__(
            driver_name=driver_name,
            serial_number=serial,
            resolution=res,
            pixel_pitch_um=pitch_pair,
            bit_depth=bitdepth,
            wavelength_nm=round(wav_um * 1000.0, 4),
            v_2pi=v_2pi,
            settle_time_ms=settle_time_ms,
            supports_readback=hasattr(slm_obj, "get_display"),
            supports_slots=hasattr(slm_obj, "set_slot_number"),
        )
        self._slm = slm_obj
        self._info.is_open = True
        if hasattr(slm_obj, "get_mode"):
            try:
                mode_val = int(slm_obj.get_mode())
                self._info.extra["mode"] = "USB" if mode_val == 1 else "DVI"
            except Exception:
                pass
        # If slmsuite object already holds a source["phase"] correction, sync it
        src_dict = getattr(slm_obj, "source", None)
        if isinstance(src_dict, dict) and src_dict.get("phase") is not None:
            try:
                self.set_base_correction(np.asarray(src_dict["phase"], dtype=np.float64), label="slmsuite_source_phase")
            except Exception:
                pass

    def _open_hw(self) -> None:
        pass

    def _close_hw(self) -> None:
        close_fn = getattr(self._slm, "close", None)
        if callable(close_fn):
            close_fn()

    def _write_gray_hw(self, levels: np.ndarray, slot: int) -> None:
        # Prefer direct hardware hook _set_phase_hw(levels, slot_number=slot) for exact uint8 write
        if hasattr(self._slm, "_set_phase_hw"):
            try:
                self._slm._set_phase_hw(levels, slot_number=slot)
                return
            except TypeError:
                self._slm._set_phase_hw(levels)
                return
        # Fallback to slmsuite public set_phase (converting gray levels back to [0, 2pi) radians)
        v2pi = float(max(self._info.effective_v_2pi, 1))
        phase_rad = (levels.astype(np.float64) / v2pi) * (2.0 * math.pi)
        self._slm.set_phase(phase_rad, settle=False)

    def _readback_gray_hw(self) -> np.ndarray | None:
        if hasattr(self._slm, "get_display"):
            return np.asarray(self._slm.get_display())
        if hasattr(self._slm, "display") and self._slm.display is not None:
            return np.asarray(self._slm.display)
        return None

    def _select_slot_hw(self, slot: int) -> None:
        if hasattr(self._slm, "set_slot_number"):
            self._slm.set_slot_number(int(slot))
        else:
            super()._select_slot_hw(slot)

    def _read_temperature_hw(self) -> tuple[float, float] | None:
        if hasattr(self._slm, "get_temperature"):
            try:
                t = self._slm.get_temperature()
                return (float(t[0]), float(t[1]))
            except Exception:
                return None
        return None


class SlmsuiteCameraAdapter(CameraHardwareAdapter):
    """Adapter wrapping any ``slmsuite.hardware.cameras.camera.Camera`` instance (e.g. ``MindVision``)."""

    def __init__(
        self,
        cam_obj: Any,
        *,
        driver_name: str = "slmsuite_camera",
    ) -> None:
        shape = tuple(int(v) for v in getattr(cam_obj, "shape", (3456, 4608)))
        res = (shape[1], shape[0])  # (width=nx, height=ny)
        pitch = getattr(cam_obj, "pitch_um", None)
        if pitch is not None and hasattr(pitch, "__len__") and len(pitch) >= 2 and pitch[0] is not None:
            pitch_pair = (float(pitch[0]), float(pitch[1]))
        else:
            pitch_pair = (3.45, 3.45)
        bitdepth = int(getattr(cam_obj, "bitdepth", 8))
        serial = str(getattr(cam_obj, "name", "SLMSUITE-CAM"))
        exp_ms = 0.03
        if hasattr(cam_obj, "get_exposure"):
            try:
                # slmsuite uses seconds!
                exp_s = float(cam_obj.get_exposure())
                if np.isfinite(exp_s) and exp_s > 0.0:
                    exp_ms = exp_s * 1000.0
            except Exception:
                pass

        super().__init__(
            driver_name=driver_name,
            serial_number=serial,
            sensor_resolution=res,
            pixel_pitch_um=pitch_pair,
            bit_depth=bitdepth,
            exposure_ms=exp_ms,
        )
        self._cam = cam_obj
        self._info.is_open = True

    def _open_hw(self) -> None:
        pass

    def _close_hw(self) -> None:
        close_fn = getattr(self._cam, "close", None)
        if callable(close_fn):
            close_fn()

    def _flush_hw(self) -> None:
        flush_fn = getattr(self._cam, "flush", None)
        if callable(flush_fn):
            flush_fn()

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
        # If MindVision mvsdk handle is present, lock auto-exposure and apply analog/digital/gamma settings
        handle = getattr(self._cam, "handle", None)
        if handle is not None:
            try:
                import mvsdk  # type: ignore[import-not-found]

                mvsdk.CameraSetAeState(handle, 1 if auto_exposure else 0)
                if analog_gain is not None:
                    mvsdk.CameraSetAnalogGain(handle, int(round(analog_gain)))
                if digital_gain is not None:
                    dg = int(round(digital_gain))
                    mvsdk.CameraSetGain(handle, dg, dg, dg)
                if gamma is not None:
                    mvsdk.CameraSetGamma(handle, int(round(gamma)))
            except Exception:
                pass

        if exposure_ms is not None and hasattr(self._cam, "set_exposure"):
            # Convert ms -> seconds for slmsuite
            self._cam.set_exposure(float(exposure_ms) * 1e-3)
            if hasattr(self._cam, "get_exposure"):
                try:
                    actual_s = float(self._cam.get_exposure())
                    if np.isfinite(actual_s) and actual_s > 0.0:
                        self._info.exposure_ms = actual_s * 1000.0
                except Exception:
                    pass

    def _grab_single_frame_hw(self) -> np.ndarray:
        return np.asarray(self._cam.get_image())


def _create_hamamatsu_slm(**kwargs: Any) -> SLMHardwareAdapter:
    """Built-in factory for Hamamatsu LCOS-SLM on Windows (device='E:') or Linux (device='/dev/sdb')."""
    v_2pi = kwargs.pop("v_2pi", None)
    settle_time_ms = float(kwargs.pop("settle_time_ms", 80.0))
    wav_nm = float(kwargs.pop("wavelength_nm", 780.0))
    kwargs.setdefault("wav_um", wav_nm * 1e-3)
    kwargs.setdefault("gpu", False)

    mod = None
    for mod_name in ("slmsuite_hamamatsu", "slmsuite_hamamatsu_linux"):
        try:
            mod = importlib.import_module(mod_name)
            break
        except ImportError:
            continue
    if mod is None:
        from slmsuite.hardware.slms.hamamatsu import Hamamatsu as VendorHamamatsu  # type: ignore[import-not-found]

        slm_obj = VendorHamamatsu(**kwargs)
        return SlmsuiteSLMAdapter(slm_obj, driver_name="slmsuite_hamamatsu_dll", v_2pi=v_2pi, settle_time_ms=settle_time_ms)

    slm_obj = mod.Hamamatsu(**kwargs)
    return SlmsuiteSLMAdapter(slm_obj, driver_name="slmsuite_hamamatsu_native", v_2pi=v_2pi, settle_time_ms=settle_time_ms)


def _create_mindvision_camera(**kwargs: Any) -> CameraHardwareAdapter:
    """Built-in factory for MindVision USB3 camera via slmsuite."""
    from slmsuite.hardware.cameras.mindvision import MindVision  # type: ignore[import-not-found]

    cam_obj = MindVision(**kwargs)
    return SlmsuiteCameraAdapter(cam_obj, driver_name="slmsuite_mindvision")


register_slm_driver("mock", lambda **kw: InMemoryMockSLMAdapter(**kw))
register_slm_driver("hamamatsu", _create_hamamatsu_slm)
register_slm_driver("slmsuite_hamamatsu", _create_hamamatsu_slm)

register_camera_driver("mock", lambda **kw: InMemoryMockCameraAdapter(**kw))
register_camera_driver("mindvision", _create_mindvision_camera)
register_camera_driver("slmsuite_mindvision", _create_mindvision_camera)


def _load_callable_from_spec(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(
            f"Unknown driver spec '{spec}'. Use a registered name ({sorted(_SLM_DRIVER_REGISTRY)} / "
            f"{sorted(_CAMERA_DRIVER_REGISTRY)}) or 'module.path:factory_fn'."
        )
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name.strip())
    fn = getattr(mod, attr_name.strip(), None)
    if not callable(fn):
        raise ValueError(f"Driver factory '{spec}' is not callable.")
    return fn


def create_slm_adapter(spec: str = "mock", **kwargs: Any) -> SLMHardwareAdapter:
    """Instantiate an ``SLMHardwareAdapter`` by registered name or ``'module:factory'`` spec."""
    key = spec.strip().lower()
    if key in _SLM_DRIVER_REGISTRY:
        adapter = _SLM_DRIVER_REGISTRY[key](**kwargs)
    else:
        fn = _load_callable_from_spec(spec)
        obj = fn(**kwargs)
        adapter = obj if isinstance(obj, SLMHardwareAdapter) else SlmsuiteSLMAdapter(obj)
    adapter.open()
    return adapter


def create_camera_adapter(spec: str = "mock", **kwargs: Any) -> CameraHardwareAdapter:
    """Instantiate a ``CameraHardwareAdapter`` by registered name or ``'module:factory'`` spec."""
    key = spec.strip().lower()
    if key in _CAMERA_DRIVER_REGISTRY:
        adapter = _CAMERA_DRIVER_REGISTRY[key](**kwargs)
    else:
        fn = _load_callable_from_spec(spec)
        obj = fn(**kwargs)
        adapter = obj if isinstance(obj, CameraHardwareAdapter) else SlmsuiteCameraAdapter(obj)
    adapter.open()
    return adapter
