"""Programmable optical device controllers (SLM)."""

from optilab.devices.bridge import HardwareBridgeManager, HardwareMode
from optilab.devices.slm import (
    SLMDevice,
    SLMGeometryMode,
    SLMModulationMode,
    encode_grayscale_png,
    make_phase_layer,
    synthesize_slm_pattern,
)

__all__ = [
    "SLMDevice",
    "HardwareBridgeManager",
    "HardwareMode",
    "SLMGeometryMode",
    "SLMModulationMode",
    "encode_grayscale_png",
    "make_phase_layer",
    "synthesize_slm_pattern",
]
