"""Programmable optical device controllers, hardware adapters, and stream bridge."""

from optilab.devices.adapters import (
    CallableCameraAdapter,
    CallableSLMAdapter,
    InMemoryMockCameraAdapter,
    InMemoryMockSLMAdapter,
    SlmsuiteCameraAdapter,
    SlmsuiteSLMAdapter,
    create_camera_adapter,
    create_slm_adapter,
    register_camera_driver,
    register_slm_driver,
)
from optilab.devices.bridge import HardwareBridgeManager, HardwareMode
from optilab.devices.contracts import (
    CameraDeviceInfo,
    CameraHardwareAdapter,
    CameraSLMCalibration,
    CapturedFrameBatch,
    SLMAppliedState,
    SLMDeviceInfo,
    SLMHardwareAdapter,
    SaturationError,
    decode_grayscale_bmp,
    encode_grayscale_bmp,
)
from optilab.devices.selftest import run_hardware_selftest, selftest_from_specs
from optilab.devices.slm import (
    SLMDevice,
    SLMGeometryMode,
    SLMModulationMode,
    encode_grayscale_png,
    make_phase_layer,
    synthesize_slm_pattern,
)
from optilab.devices.worker import HardwareStreamWorker

__all__ = [
    "CallableCameraAdapter",
    "CallableSLMAdapter",
    "CameraDeviceInfo",
    "CameraHardwareAdapter",
    "CameraSLMCalibration",
    "CapturedFrameBatch",
    "HardwareBridgeManager",
    "HardwareMode",
    "HardwareStreamWorker",
    "InMemoryMockCameraAdapter",
    "InMemoryMockSLMAdapter",
    "SLMAppliedState",
    "SLMDevice",
    "SLMDeviceInfo",
    "SLMGeometryMode",
    "SLMHardwareAdapter",
    "SLMModulationMode",
    "SaturationError",
    "SlmsuiteCameraAdapter",
    "SlmsuiteSLMAdapter",
    "create_camera_adapter",
    "create_slm_adapter",
    "decode_grayscale_bmp",
    "encode_grayscale_bmp",
    "encode_grayscale_png",
    "make_phase_layer",
    "register_camera_driver",
    "register_slm_driver",
    "run_hardware_selftest",
    "selftest_from_specs",
    "synthesize_slm_pattern",
]
