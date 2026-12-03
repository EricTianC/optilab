"""Shared collaborative project session, atomic mutations, Undo/Redo stack, and Agent merit/sensitivity."""

from __future__ import annotations

import base64
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any
import uuid
import numpy as np
from scipy.optimize import least_squares
import torch

from optilab.api.facility import (
    RevisionConflictError,
    TransactionOpError,
    apply_ir_ops_to_draft,
    build_session_digest,
    compute_project_diff,
)
from optilab.cad.alignment import display_escaped_rays, plan_alignment
from optilab.cad.constraints import (
    AxialDistanceConstraint,
    CoaxialConstraint,
    EscapedRay,
    InstrumentNode,
    LENS_FOCAL_DEFAULTS_MM,
    LENS_KINDS,
    LensKind,
    MirrorReflectionConstraint,
    OpticalBenchAssembly,
    POLARIZATION_KINDS,
    PolarizationKind,
    PositionPinConstraint,
    TablePlaneConstraint,
    make_aperture,
    make_beamsplitter,
    make_camera,
    make_laser_source,
    make_mirror,
    make_polarization_optic,
    make_slm,
    make_thin_lens,
)
from optilab.sim.tolerance import (
    _extract_branch_chain,
    _trace_perturbed_trial,
    DEFAULT_ERROR_SPEC,
    analyze_workbench_tolerance,
    normalize_error_spec,
)
from optilab.sim.camera_sim import simulate_camera_capture
from optilab.devices.bridge import HardwareBridgeManager, HardwareMode
from optilab.devices.selftest import run_hardware_selftest, selftest_from_specs
from optilab.evals import (
    EvalContext,
    execute_evaluator,
    list_evaluators as list_toolbox_evaluators,
    load_evaluator,
    register_evaluator_source,
    resolve_eval_dir,
    selftest_evaluator as run_evaluator_selftest,
    unregister_evaluator as unregister_toolbox_evaluator,
)
from optilab.devices.slm import (
    SLMDevice,
    encode_grayscale_png,
    make_phase_layer,
    synthesize_slm_pattern,
)
from optilab.core.se3 import Pose6D
from optilab.sim.gaussian import propagate_gaussian_workbench, waist_offset_mm
from optilab.twin.triage import analyze_alignment_triage
from optilab.sim.diffraction import WavefieldGrid
from optilab.twin.bench_twin import (
    build_target_intensity_tensor,
    compile_bench_wavefront,
    optimize_slm_to_target,
)


def _inline_port_specs() -> list[dict[str, Any]]:
    return [
        {"name": "in", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]},
        {"name": "out", "local_position": [0, 0, 0], "local_direction": [1, 0, 0]},
    ]


def _lens_registry_entry(kind: LensKind, label: str, short_tag: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "label": label,
        "short_tag": short_tag,
        "category": "Refractive",
        "ports": _inline_port_specs(),
        "default_params": {"focal_length_mm": LENS_FOCAL_DEFAULTS_MM[kind], "aperture_radius_mm": 12.7},
        "param_fields": [
            {"key": "focal_length_mm", "label": "焦距 f", "unit": "mm", "step": 10.0, "min": -1000.0, "max": 2000.0, "disallow_zero": True},
            {"key": "aperture_radius_mm", "label": "通光半径", "unit": "mm", "step": 1.0, "min": 2.0, "max": 50.0, "disallow_zero": True},
        ],
        "footprint_mm": {"length": 8.0, "width": 28.0},
    }


def _polarization_registry_entry(kind: PolarizationKind, label: str, short_tag: str) -> dict[str, Any]:
    is_polarizer = kind == "polarizer"
    defaults = {"aperture_radius_mm": 12.7, "axis_angle_deg": 0.0}
    if is_polarizer:
        defaults["extinction_ratio"] = 0.0
        effect_field = {"key": "extinction_ratio", "label": "漏光功率比", "unit": "", "step": 0.001, "min": 0.0, "max": 1.0}
    else:
        defaults["retardance_deg"] = 180.0 if kind == "half_wave_plate" else 90.0
        effect_field = {"key": "retardance_deg", "label": "慢轴相位延迟", "unit": "°", "step": 1.0, "min": -720.0, "max": 720.0}
    return {
        "kind": kind,
        "label": label,
        "short_tag": short_tag,
        "category": "Polarization",
        "ports": _inline_port_specs(),
        "default_params": defaults,
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "通光半径", "unit": "mm", "step": 1.0, "min": 0.1, "max": 50.0, "disallow_zero": True},
            {"key": "axis_angle_deg", "label": "透光轴" if is_polarizer else "快轴", "unit": "°", "step": 1.0, "min": -180.0, "max": 180.0},
            effect_field,
        ],
        "footprint_mm": {"length": 8.0, "width": 28.0},
    }


COMPONENT_REGISTRY: list[dict[str, Any]] = [
    {
        "kind": "laser",
        "label": "激光器 (Laser)",
        "short_tag": "LASER",
        "category": "Sources",
        "ports": [{"name": "out", "local_position": [0, 0, 0], "local_direction": [1, 0, 0]}],
        "default_params": {
            "wavelength_nm": 632.8, "waist_radius_mm": 0.5, "m2": 1.0, "power_mw": 10.0,
            "polarization_angle_deg": 0.0, "polarization_phase_deg": 0.0,
        },
        "param_fields": [
            {"key": "wavelength_nm", "label": "波长 λ", "unit": "nm", "step": 10.0, "min": 200.0, "max": 2000.0, "disallow_zero": True},
            {"key": "waist_radius_mm", "label": "束腰 w₀", "unit": "mm", "step": 0.0001, "min": 0.0001, "max": 10.0, "disallow_zero": True},
            {"key": "m2", "label": "光束质量 M²", "unit": "", "step": 0.05, "min": 1.0, "max": 5.0, "disallow_zero": True},
            {"key": "power_mw", "label": "光功率 P", "unit": "mW", "step": 1.0, "min": 0.001, "max": 100000.0, "disallow_zero": True},
            {"key": "polarization_angle_deg", "label": "偏振振幅角", "unit": "°", "step": 1.0, "min": -180.0, "max": 180.0},
            {"key": "polarization_phase_deg", "label": "偏振相位差", "unit": "°", "step": 1.0, "min": -360.0, "max": 360.0},
        ],
        "footprint_mm": {"length": 46.0, "width": 24.0},
    },
    _lens_registry_entry("lens", "薄透镜 (Thin Lens)", "LENS"),
    _lens_registry_entry("collimator", "准直器 (Collimator)", "COLL"),
    _lens_registry_entry("collector", "收光器 (Collector)", "COLLECT"),
    {
        "kind": "camera",
        "label": "相机 (Camera)",
        "short_tag": "CAM",
        "category": "Detectors",
        "ports": [{"name": "in", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]}],
        "default_params": {
            "aperture_radius_mm": 5.0,
            "sensor_width_mm": 10.0,
            "sensor_height_mm": 10.0,
            "pixel_pitch_um": 3.45,
            "bit_depth": 12.0,
            "exposure_ms": 0.12,
            "quantum_efficiency": 0.55,
            "nd_od": 4.0,
            "dark_current_e_per_s": 2.0,
            "exposure_gain": 1.0,
            "read_noise_e": 3.0,
            "full_well_ke": 10.0,
            "binning": 1.0,
        },
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "靶面半径", "unit": "mm", "step": 0.5, "min": 1.0, "max": 25.0, "disallow_zero": True},
            {"key": "sensor_width_mm", "label": "芯片宽 W", "unit": "mm", "step": 0.5, "min": 0.5, "max": 50.0, "disallow_zero": True},
            {"key": "sensor_height_mm", "label": "芯片高 H", "unit": "mm", "step": 0.5, "min": 0.5, "max": 50.0, "disallow_zero": True},
            {"key": "pixel_pitch_um", "label": "像元尺寸", "unit": "μm", "step": 0.5, "min": 0.5, "max": 30.0, "disallow_zero": True},
            {"key": "exposure_gain", "label": "曝光增益", "unit": "×", "step": 0.1, "min": 0.01, "max": 20.0, "disallow_zero": True},
            {"key": "exposure_ms", "label": "曝光时间", "unit": "ms", "step": 0.05, "min": 0.001, "max": 10000.0, "disallow_zero": True},
            {"key": "quantum_efficiency", "label": "量子效率 QE", "unit": "", "step": 0.05, "min": 0.01, "max": 1.0, "disallow_zero": True},
            {"key": "nd_od", "label": "衰减片 OD", "unit": "OD", "step": 0.5, "min": 0.0, "max": 8.0, "disallow_zero": False},
            {"key": "dark_current_e_per_s", "label": "暗电流", "unit": "e⁻/s", "step": 0.5, "min": 0.0, "max": 1000.0, "disallow_zero": False},
            {"key": "bit_depth", "label": "ADC 位深", "unit": "bit", "step": 2.0, "min": 6.0, "max": 16.0, "disallow_zero": True},
            {"key": "read_noise_e", "label": "读出噪声", "unit": "e⁻", "step": 0.5, "min": 0.0, "max": 100.0, "disallow_zero": False},
            {"key": "full_well_ke", "label": "满阱容量", "unit": "ke⁻", "step": 1.0, "min": 0.5, "max": 200.0, "disallow_zero": True},
            {"key": "binning", "label": "像素合并", "unit": "×", "step": 1.0, "min": 1.0, "max": 4.0, "disallow_zero": True},
        ],
        "footprint_mm": {"length": 24.0, "width": 24.0},
    },
    {
        "kind": "mirror",
        "label": "平面反射镜 (Mirror)",
        "short_tag": "MIR",
        "category": "Reflective",
        "ports": [{"name": "normal", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]}],
        "default_params": {
            "aperture_radius_mm": 12.7,
            "reflectance_s": 1.0, "reflectance_p": 1.0, "phase_s_deg": 0.0, "phase_p_deg": 180.0,
        },
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "镜面半径", "unit": "mm", "step": 1.0, "min": 2.0, "max": 50.0, "disallow_zero": True},
            {"key": "reflectance_s", "label": "s 功率反射率", "unit": "", "step": 0.01, "min": 0.0, "max": 1.0},
            {"key": "reflectance_p", "label": "p 功率反射率", "unit": "", "step": 0.01, "min": 0.0, "max": 1.0},
            {"key": "phase_s_deg", "label": "s 反射相位", "unit": "°", "step": 1.0, "min": -360.0, "max": 360.0},
            {"key": "phase_p_deg", "label": "p 反射相位", "unit": "°", "step": 1.0, "min": -360.0, "max": 360.0},
        ],
        "footprint_mm": {"length": 8.0, "width": 28.0},
    },
    {
        "kind": "slm",
        "label": "空间光调制器 (SLM)",
        "short_tag": "SLM",
        "category": "Modulators",
        "ports": [
            {"name": "in", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]},
            {"name": "out", "local_position": [0, 0, 0], "local_direction": [1, 0, 0]},
        ],
        "default_params": {
            "aperture_radius_mm": 8.0,
            "pixel_pitch_um": 8.0,
            "bit_depth": 8.0,
            "fill_factor": 0.92,
            "crosstalk_sigma_px": 0.45,
            "max_phase_rad": round(2.0 * math.pi, 4),
            "res_x": 512.0,
            "res_y": 512.0,
            "polarization_selective": 0.0,
            "modulation_axis_deg": 0.0,
        },
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "有效半径", "unit": "mm", "step": 0.5, "min": 1.0, "max": 25.0, "disallow_zero": True},
            {"key": "pixel_pitch_um", "label": "像素间距", "unit": "μm", "step": 0.5, "min": 1.0, "max": 50.0, "disallow_zero": True},
            {"key": "bit_depth", "label": "量化位数", "unit": "bit", "step": 2.0, "min": 2.0, "max": 16.0, "disallow_zero": True},
            {"key": "fill_factor", "label": "填充因子", "unit": "", "step": 0.02, "min": 0.1, "max": 1.0, "disallow_zero": True},
            {"key": "crosstalk_sigma_px", "label": "串扰核 σ", "unit": "px", "step": 0.05, "min": 0.0, "max": 3.0, "disallow_zero": False},
            {"key": "max_phase_rad", "label": "最大相移 (2π≈6.283)", "unit": "rad", "step": 0.2, "min": 0.5, "max": 12.6, "disallow_zero": True},
            {"key": "res_x", "label": "芯片宽 X", "unit": "px", "step": 64.0, "min": 32.0, "max": 4096.0, "disallow_zero": True},
            {"key": "res_y", "label": "芯片高 Y", "unit": "px", "step": 64.0, "min": 32.0, "max": 4096.0, "disallow_zero": True},
            {"key": "polarization_selective", "label": "偏振选择 (0 关闭 / 1 开启)", "unit": "", "step": 1.0, "min": 0.0, "max": 1.0},
            {"key": "modulation_axis_deg", "label": "调制轴 (相对局部横轴)", "unit": "°", "step": 1.0, "min": -180.0, "max": 180.0},
        ],
        "footprint_mm": {"length": 12.0, "width": 24.0},
    },
    {
        "kind": "aperture",
        "label": "光阑 (Aperture)",
        "short_tag": "AP",
        "category": "Modulators",
        "ports": [
            {"name": "in", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]},
            {"name": "out", "local_position": [0, 0, 0], "local_direction": [1, 0, 0]},
        ],
        "default_params": {"aperture_radius_mm": 5.0, "width_mm": 10.0, "height_mm": 10.0},
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "通光半径", "unit": "mm", "step": 0.5, "min": 0.2, "max": 50.0, "disallow_zero": True},
            {"key": "width_mm", "label": "矩形宽 W", "unit": "mm", "step": 0.5, "min": 0.2, "max": 100.0, "disallow_zero": True},
            {"key": "height_mm", "label": "矩形高 H", "unit": "mm", "step": 0.5, "min": 0.2, "max": 100.0, "disallow_zero": True},
        ],
        "footprint_mm": {"length": 6.0, "width": 24.0},
    },
    {
        "kind": "beamsplitter",
        "label": "分光镜 (Beamsplitter)",
        "short_tag": "BS",
        "category": "Reflective",
        "ports": [
            {"name": "normal", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]},
        ],
        "default_params": {"aperture_radius_mm": 12.7, "split_ratio": 0.5},
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "有效半径", "unit": "mm", "step": 1.0, "min": 2.0, "max": 50.0, "disallow_zero": True},
            {"key": "split_ratio", "label": "反射比 R", "unit": "", "step": 0.05, "min": 0.0, "max": 1.0, "disallow_zero": False},
        ],
        "footprint_mm": {"length": 10.0, "width": 28.0},
    },
    _polarization_registry_entry("polarizer", "线偏振片 (Polarizer)", "POL"),
    _polarization_registry_entry("half_wave_plate", "半波片 (HWP)", "HWP"),
    _polarization_registry_entry("quarter_wave_plate", "四分之一波片 (QWP)", "QWP"),
]

REGISTRY_BY_KIND: dict[str, dict[str, Any]] = {item["kind"]: item for item in COMPONENT_REGISTRY}
VALID_WORKFLOW_STAGES: tuple[str, ...] = ("design", "align", "live")
_FROZEN_STAGE_ERROR = (
    "Nominal CAD geometry and constraints are frozen outside 'design' stage; "
    "switch workflow_stage to 'design' first."
)


def _normalize_workflow_stage(raw: Any) -> str:
    if isinstance(raw, str) and raw in VALID_WORKFLOW_STAGES:
        return raw
    return "design"


def make_empty_project(name: str = "未命名光路", bench: dict[str, Any] | None = None) -> dict[str, Any]:
    default_bench = {
        "widthMm": 1200,
        "heightMm": 900,
        "gridPitchMm": 25.0,
        "postHeightMm": 100.0,
        "unitSystem": "metric",
    }
    if bench:
        default_bench.update(bench)
    return {
        "version": "1.0",
        "workflow_stage": "design",
        "name": name,
        "bench": default_bench,
        "nodes": [],
        "constraints": [],
    }


def make_default_project(name: str = "激光-透镜-相机准直聚焦实例", bench: dict[str, Any] | None = None) -> dict[str, Any]:
    proj = make_empty_project(name=name, bench=bench)
    post_h = float(proj["bench"]["postHeightMm"])
    proj["nodes"] = [
        {
            "id": "laser1",
            "kind": "laser",
            "pose": {"x": -200.0, "y": 0.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": 0.0},
            "fixed": True,
            "params": dict(REGISTRY_BY_KIND["laser"]["default_params"]),
        },
        {
            "id": "lens1",
            "kind": "lens",
            "pose": {"x": -50.0, "y": 0.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": 0.0},
            "fixed": False,
            "params": dict(REGISTRY_BY_KIND["lens"]["default_params"]),
        },
        {
            "id": "cam1",
            "kind": "camera",
            "pose": {"x": 150.0, "y": 0.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": 0.0},
            "fixed": False,
            "params": dict(REGISTRY_BY_KIND["camera"]["default_params"]),
        },
    ]
    proj["constraints"] = [
        {"id": "c1", "enabled": True, "type": "table_plane", "node_id": "lens1", "height_mm": post_h},
        {"id": "c2", "enabled": True, "type": "table_plane", "node_id": "cam1", "height_mm": post_h},
        {"id": "c3", "enabled": True, "type": "coaxial", "node_a": "laser1", "port_a": "out", "node_b": "lens1", "port_b": "in"},
        {"id": "c4", "enabled": True, "type": "axial_distance", "node_a": "laser1", "port_a": "out", "node_b": "lens1", "port_b": "in", "distance_mm": 150.0},
        {"id": "c5", "enabled": True, "type": "coaxial", "node_a": "lens1", "port_a": "out", "node_b": "cam1", "port_b": "in"},
        {"id": "c6", "enabled": True, "type": "axial_distance", "node_a": "lens1", "port_a": "out", "node_b": "cam1", "port_b": "in", "distance_mm": 200.0},
    ]
    return proj


def make_4f_folded_project(name: str = "4f 折转成像系统", bench: dict[str, Any] | None = None) -> dict[str, Any]:
    proj = make_empty_project(name=name, bench=bench)
    post_h = float(proj["bench"]["postHeightMm"])
    l1_params = dict(REGISTRY_BY_KIND["lens"]["default_params"])
    l1_params["focal_length_mm"] = 100.0
    l2_params = dict(REGISTRY_BY_KIND["lens"]["default_params"])
    l2_params["focal_length_mm"] = 150.0
    proj["nodes"] = [
        {"id": "laser1", "kind": "laser", "pose": {"x": -100.0, "y": -50.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": 0.0}, "fixed": True, "params": dict(REGISTRY_BY_KIND["laser"]["default_params"])},
        {"id": "m1", "kind": "mirror", "pose": {"x": 50.0, "y": -50.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": -math.pi / 4.0}, "fixed": False, "params": dict(REGISTRY_BY_KIND["mirror"]["default_params"])},
        {"id": "l1", "kind": "lens", "pose": {"x": 50.0, "y": 50.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": math.pi / 2.0}, "fixed": False, "params": l1_params},
        {"id": "l2", "kind": "lens", "pose": {"x": 50.0, "y": 300.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": math.pi / 2.0}, "fixed": False, "params": l2_params},
        {"id": "cam1", "kind": "camera", "pose": {"x": 50.0, "y": 450.0, "z": post_h, "rx": 0.0, "ry": 0.0, "rz": math.pi / 2.0}, "fixed": False, "params": dict(REGISTRY_BY_KIND["camera"]["default_params"])},
    ]
    proj["constraints"] = [
        {"id": "c1", "enabled": True, "type": "table_plane", "node_id": "m1", "height_mm": post_h},
        {"id": "c2", "enabled": True, "type": "table_plane", "node_id": "l1", "height_mm": post_h},
        {"id": "c3", "enabled": True, "type": "table_plane", "node_id": "l2", "height_mm": post_h},
        {"id": "c4", "enabled": True, "type": "table_plane", "node_id": "cam1", "height_mm": post_h},
        {"id": "c5", "enabled": True, "type": "mirror_reflection", "in_node": "laser1", "in_port": "out", "mirror_node": "m1", "mirror_port": "normal", "out_node": "l1", "out_port": "in", "bend_angle_deg": 90.0},
        {"id": "c6", "enabled": True, "type": "axial_distance", "node_a": "laser1", "port_a": "out", "node_b": "m1", "port_b": "normal", "distance_mm": 150.0},
        {"id": "c7", "enabled": True, "type": "axial_distance", "node_a": "m1", "port_a": "normal", "node_b": "l1", "port_b": "in", "distance_mm": 100.0},
        {"id": "c8", "enabled": True, "type": "coaxial", "node_a": "l1", "port_a": "out", "node_b": "l2", "port_b": "in"},
        {"id": "c9", "enabled": True, "type": "axial_distance", "node_a": "l1", "port_a": "out", "node_b": "l2", "port_b": "in", "distance_mm": 250.0},
        {"id": "c10", "enabled": True, "type": "coaxial", "node_a": "l2", "port_a": "out", "node_b": "cam1", "port_b": "in"},
        {"id": "c11", "enabled": True, "type": "axial_distance", "node_a": "l2", "port_a": "out", "node_b": "cam1", "port_b": "in", "distance_mm": 150.0},
    ]
    return proj


def _slugify_project_id(name: str) -> str:
    ascii_slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    short_uid = uuid.uuid4().hex[:6]
    return f"{ascii_slug[:24]}-{short_uid}" if ascii_slug else f"optilab-{short_uid}"


def validate_node_param(kind: str, key: str, value: float) -> float:
    if kind not in REGISTRY_BY_KIND:
        raise ValueError(f"Unsupported component kind '{kind}'.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Parameter '{key}' must be finite.")
    if kind == "slm" and key == "polarization_selective" and val not in (0.0, 1.0):
        raise ValueError("SLM polarization_selective must be 0 (off) or 1 (on).")
    fields = {f["key"]: f for f in REGISTRY_BY_KIND[kind]["param_fields"]}
    if key in fields:
        spec = fields[key]
        if spec.get("disallow_zero") and abs(val) < 1e-6:
            raise ValueError(f"Parameter '{key}' for '{kind}' cannot be zero.")
        if spec.get("min") is not None and val < float(spec["min"]):
            raise ValueError(f"Parameter '{key}'={val} is below minimum {spec['min']}.")
        if spec.get("max") is not None and val > float(spec["max"]):
            raise ValueError(f"Parameter '{key}'={val} exceeds maximum {spec['max']}.")
    return val


def normalize_constraint_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Strip irrelevant/null fields and validate canonical per-type constraint payload."""
    ctype = raw.get("type")
    out: dict[str, Any] = {}
    if raw.get("id"):
        out["id"] = str(raw["id"])
    out["type"] = ctype
    out["enabled"] = bool(raw.get("enabled", True))
    weight = float(raw.get("weight", 1.0))
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("weight must be a positive finite number.")

    if ctype == "table_plane":
        if not raw.get("node_id"):
            raise ValueError("table_plane constraint requires node_id.")
        height_mm = float(raw.get("height_mm", 100.0))
        if not math.isfinite(height_mm):
            raise ValueError("height_mm must be finite.")
        out["node_id"] = str(raw["node_id"])
        out["height_mm"] = height_mm
        snap = raw.get("snap_grid_mm")
        if snap is not None:
            snap_val = float(snap)
            if not math.isfinite(snap_val) or snap_val <= 0.0:
                raise ValueError("snap_grid_mm must be > 0.")
            out["snap_grid_mm"] = snap_val
    elif ctype == "position_pin":
        if not raw.get("node_id"):
            raise ValueError("position_pin constraint requires node_id.")
        if raw.get("x_mm") is None or raw.get("y_mm") is None:
            raise ValueError("position_pin constraint requires x_mm and y_mm.")
        x_mm, y_mm = float(raw["x_mm"]), float(raw["y_mm"])
        if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
            raise ValueError("position_pin coordinates must be finite.")
        out["node_id"] = str(raw["node_id"])
        out["x_mm"] = x_mm
        out["y_mm"] = y_mm
        if raw.get("z_mm") is not None:
            z_mm = float(raw["z_mm"])
            if not math.isfinite(z_mm):
                raise ValueError("position_pin z_mm must be finite.")
            out["z_mm"] = z_mm
    elif ctype == "coaxial":
        for req in ("node_a", "port_a", "node_b", "port_b"):
            if not raw.get(req):
                raise ValueError(f"coaxial constraint requires {req}.")
        out["node_a"] = str(raw["node_a"])
        out["port_a"] = str(raw["port_a"])
        out["node_b"] = str(raw["node_b"])
        out["port_b"] = str(raw["port_b"])
        if not bool(raw.get("anti_parallel", True)):
            out["anti_parallel"] = False
    elif ctype == "axial_distance":
        for req in ("node_a", "port_a", "node_b", "port_b"):
            if not raw.get(req):
                raise ValueError(f"axial_distance constraint requires {req}.")
        if raw.get("distance_mm") is None:
            raise ValueError("axial_distance constraint requires distance_mm.")
        dist = float(raw["distance_mm"])
        if not math.isfinite(dist) or dist <= 0.0:
            raise ValueError("distance_mm must be > 0.")
        out["node_a"] = str(raw["node_a"])
        out["port_a"] = str(raw["port_a"])
        out["node_b"] = str(raw["node_b"])
        out["port_b"] = str(raw["port_b"])
        out["distance_mm"] = dist
    elif ctype == "mirror_reflection":
        for req in ("in_node", "in_port", "mirror_node", "mirror_port", "out_node", "out_port"):
            if not raw.get(req):
                raise ValueError(f"mirror_reflection constraint requires {req}.")
        out["in_node"] = str(raw["in_node"])
        out["in_port"] = str(raw["in_port"])
        out["mirror_node"] = str(raw["mirror_node"])
        out["mirror_port"] = str(raw["mirror_port"])
        out["out_node"] = str(raw["out_node"])
        out["out_port"] = str(raw["out_port"])
        if raw.get("bend_angle_deg") is not None:
            bend = float(raw["bend_angle_deg"])
            if not math.isfinite(bend) or not (0.0 < bend < 180.0):
                raise ValueError("bend_angle_deg must be in (0, 180).")
            out["bend_angle_deg"] = bend
    else:
        raise ValueError(f"Unsupported constraint type: {ctype}")

    if abs(weight - 1.0) > 1e-12:
        out["weight"] = weight
    return out


def build_assembly_from_dicts(
    nodes: list[dict[str, Any]],
    constraints: list[dict[str, Any]],
) -> OpticalBenchAssembly:
    assembly = OpticalBenchAssembly()
    for ns in nodes:
        p_dict = ns.get("pose", {})
        pose = Pose6D(
            x=float(p_dict.get("x", 0.0)),
            y=float(p_dict.get("y", 0.0)),
            z=float(p_dict.get("z", 100.0)),
            rx=float(p_dict.get("rx", 0.0)),
            ry=float(p_dict.get("ry", 0.0)),
            rz=float(p_dict.get("rz", 0.0)),
        )
        kind = ns["kind"]
        p = {k: validate_node_param(kind, k, v) for k, v in ns.get("params", {}).items()}
        nid = ns["id"]
        fixed = bool(ns.get("fixed", False))

        if kind == "laser":
            node: InstrumentNode = make_laser_source(
                nid,
                pose=pose,
                fixed=fixed,
                wavelength_nm=p.get("wavelength_nm", 632.8),
                waist_radius_mm=p.get("waist_radius_mm", 0.5),
                m2=p.get("m2", 1.0),
                power_mw=p.get("power_mw", 10.0),
                polarization_angle_deg=p.get("polarization_angle_deg", 0.0),
                polarization_phase_deg=p.get("polarization_phase_deg", 0.0),
            )
        elif kind in LENS_KINDS:
            node = make_thin_lens(
                nid,
                focal_length_mm=p.get("focal_length_mm"),
                aperture_radius_mm=p.get("aperture_radius_mm", 12.7),
                pose=pose,
                fixed=fixed,
                kind=kind,
            )
        elif kind == "mirror":
            node = make_mirror(
                nid,
                aperture_radius_mm=p.get("aperture_radius_mm", 12.7),
                roc_mm=p.get("roc_mm", float("inf")),
                pose=pose,
                fixed=fixed,
                reflectance_s=p.get("reflectance_s", 1.0),
                reflectance_p=p.get("reflectance_p", 1.0),
                phase_s_deg=p.get("phase_s_deg", 0.0),
                phase_p_deg=p.get("phase_p_deg", 180.0),
            )
        elif kind == "slm":
            geom_mode = ns.get("geometry_mode")
            mod_mode = ns.get("modulation_mode")
            if geom_mode is None:
                geom_mode = "transmissive"
            if mod_mode is None:
                mod_mode = "phase"
            if geom_mode not in ("transmissive", "reflective"):
                raise ValueError(f"Invalid SLM geometry_mode '{geom_mode}'.")
            if mod_mode not in ("phase", "amplitude"):
                raise ValueError(f"Invalid SLM modulation_mode '{mod_mode}'.")
            node = make_slm(
                nid,
                aperture_radius_mm=p.get("aperture_radius_mm", 8.0),
                pixel_pitch_um=p.get("pixel_pitch_um", 8.0),
                pose=pose,
                fixed=fixed,
                geometry_mode=geom_mode,
                modulation_mode=mod_mode,
                phase_layers=ns.get("phase_layers", []),
                polarization_selective=p.get("polarization_selective", 0.0),
                modulation_axis_deg=p.get("modulation_axis_deg", 0.0),
            )
        elif kind == "camera":
            node = make_camera(
                nid,
                sensor_radius_mm=p.get("aperture_radius_mm", 5.0),
                pixel_pitch_um=p.get("pixel_pitch_um", 3.45),
                pose=pose,
                fixed=fixed,
            )
        elif kind == "aperture":
            ap_shape = ns.get("aperture_shape", "circular")
            node = make_aperture(
                nid,
                aperture_radius_mm=p.get("aperture_radius_mm", 5.0),
                shape=ap_shape if ap_shape in ("circular", "rectangular") else "circular",
                width_mm=p.get("width_mm", 10.0),
                height_mm=p.get("height_mm", 10.0),
                pose=pose,
                fixed=fixed,
            )
        elif kind == "beamsplitter":
            node = make_beamsplitter(
                nid,
                aperture_radius_mm=p.get("aperture_radius_mm", 12.7),
                split_ratio=p.get("split_ratio", 0.5),
                pose=pose,
                fixed=fixed,
            )
        elif kind in POLARIZATION_KINDS:
            node = make_polarization_optic(
                nid,
                kind,
                aperture_radius_mm=p.get("aperture_radius_mm", 12.7),
                axis_angle_deg=p.get("axis_angle_deg", 0.0),
                pose=pose,
                fixed=fixed,
                extinction_ratio=p.get("extinction_ratio", 0.0),
                retardance_deg=p.get("retardance_deg"),
            )
        else:
            raise ValueError(f"Unsupported instrument kind: {kind}")
        node.params.update(p)
        assembly.add_node(node)

    for cs in constraints:
        if not cs.get("enabled", True):
            continue
        ctype = cs["type"]
        w = float(cs.get("weight", 1.0))
        if ctype == "table_plane":
            assembly.add_constraint(
                TablePlaneConstraint(
                    node_id=cs["node_id"],
                    height_mm=float(cs.get("height_mm", 100.0)),
                    snap_grid_mm=cs.get("snap_grid_mm"),
                    weight=w,
                )
            )
        elif ctype == "position_pin":
            if cs.get("x_mm") is None or cs.get("y_mm") is None:
                raise ValueError("position_pin constraint requires x_mm and y_mm")
            assembly.add_constraint(
                PositionPinConstraint(
                    node_id=cs["node_id"],
                    x_mm=float(cs["x_mm"]),
                    y_mm=float(cs["y_mm"]),
                    z_mm=float(cs["z_mm"]) if cs.get("z_mm") is not None else None,
                    weight=w,
                )
            )
        elif ctype == "coaxial":
            assembly.add_constraint(
                CoaxialConstraint(
                    node_a=cs["node_a"],
                    port_a=cs["port_a"],
                    node_b=cs["node_b"],
                    port_b=cs["port_b"],
                    anti_parallel=bool(cs.get("anti_parallel", True)),
                    weight=w,
                )
            )
        elif ctype == "axial_distance":
            if cs.get("distance_mm") is None:
                raise ValueError("axial_distance constraint requires distance_mm")
            assembly.add_constraint(
                AxialDistanceConstraint(
                    node_a=cs["node_a"],
                    port_a=cs["port_a"],
                    node_b=cs["node_b"],
                    port_b=cs["port_b"],
                    distance_mm=float(cs["distance_mm"]),
                    weight=w,
                )
            )
        elif ctype == "mirror_reflection":
            assembly.add_constraint(
                MirrorReflectionConstraint(
                    in_node=cs["in_node"],
                    in_port=cs["in_port"],
                    mirror_node=cs["mirror_node"],
                    mirror_port=cs["mirror_port"],
                    out_node=cs["out_node"],
                    out_port=cs["out_port"],
                    bend_angle_deg=cs.get("bend_angle_deg"),
                    weight=w,
                )
            )
        else:
            raise ValueError(f"Unsupported constraint type: {ctype}")
    return assembly


def _solve_or_freeze_assembly(proj: dict[str, Any]) -> tuple[OpticalBenchAssembly, dict[str, Any]]:
    assembly = build_assembly_from_dicts(proj["nodes"], proj["constraints"])
    stage = _normalize_workflow_stage(proj.get("workflow_stage", "design"))
    if stage == "design":
        rep = assembly.solve_constraints()
        return assembly, {**rep.to_dict(), "geometry_frozen": False}
    return (
        assembly,
        {
            "converged": True,
            "iterations": 0,
            "max_residual": 0.0,
            "rms_residual": 0.0,
            "dof_total": 0,
            "jacobian_rank": 0,
            "dof_remaining": 0,
            "conflicting_constraints": [],
            "unconstrained_modes": [],
            "poses": {nid: n.pose.to_dict() for nid, n in assembly.nodes.items()},
            "geometry_frozen": True,
        },
    )


def compute_bom_items(project: dict[str, Any]) -> list[dict[str, Any]]:
    pitch = max(float(project.get("bench", {}).get("gridPitchMm", 25.0)), 1.0)
    items: list[dict[str, Any]] = []
    for n in project["nodes"]:
        p = n["pose"]
        x, y, z, rz = float(p["x"]), float(p["y"]), float(p["z"]), float(p["rz"])
        hx = round(x / pitch)
        hy = round(y / pitch)
        items.append(
            {
                "id": n["id"],
                "kind": n["kind"],
                "x_mm": round(x, 4),
                "y_mm": round(y, 4),
                "z_mm": round(z, 4),
                "rz_deg": round(math.degrees(rz), 3),
                "nearest_hole_index": [hx, hy],
                "nearest_hole_mm": [round(hx * pitch, 2), round(hy * pitch, 2)],
                "hole_offset_mm": [round(x - hx * pitch, 3), round(y - hy * pitch, 3)],
                "params": copy.deepcopy(n.get("params", {})),
            }
        )
    return items


class SharedProjectSession:
    """Thread-safe shared OpticalProject session with Undo/Redo and automatic solve+simulate."""

    def __init__(self, max_history: int = 60, storage_dir: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self._max_history = max_history
        env_data_dir = os.environ.get("OPTILAB_DATA_DIR")
        if storage_dir is not None:
            resolved_dir = Path(storage_dir)
        elif env_data_dir and env_data_dir.strip():
            resolved_dir = Path(env_data_dir.strip())
        else:
            resolved_dir = Path(".optilab_projects")
        self._storage_dir = resolved_dir
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._project_id: str = "laser-lens-camera"
        self._project: dict[str, Any] = make_default_project()
        self._past: list[tuple[str, dict[str, Any]]] = []
        self._future: list[tuple[str, dict[str, Any]]] = []
        self._revision: int = 1
        self._last_action: str = "init"
        self._max_revision_log: int = 200
        self._revision_log: list[dict[str, Any]] = []
        self._solve_report: dict[str, Any] | None = None
        self._segments: list[dict[str, Any]] = []
        self._tolerance_report: dict[str, Any] | None = None
        self._camera_preview: dict[str, Any] | None = None
        self._camera_frame_cache: dict[str, tuple[Any, int]] = {}
        self._slm_previews: dict[str, dict[str, Any]] = {}
        self._gaussian_result: dict[str, Any] | None = None
        self._triage_report: dict[str, Any] | None = None
        self._hardware = HardwareBridgeManager()
        self._human_escalation: dict[str, Any] | None = None
        self._recompute_locked()
        self._record_revision_locked("init")

    @property
    def storage_dir(self) -> Path:
        return self._storage_dir

    def _record_revision_locked(self, action_label: str) -> None:
        self._revision_log.append(
            {
                "revision": self._revision,
                "project_id": self._project_id,
                "action": action_label,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "project": copy.deepcopy(self._project),
                "human_escalation": copy.deepcopy(self._human_escalation),
            }
        )
        if len(self._revision_log) > self._max_revision_log:
            self._revision_log.pop(0)

    def _bump_revision_locked(self, action_label: str) -> None:
        self._revision += 1
        self._last_action = action_label
        self._record_revision_locked(action_label)

    def _project_file(self, project_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", project_id)
        if not safe_id:
            raise ValueError("Invalid project_id.")
        return self._storage_dir / f"{safe_id}.optilab.json"

    def _save_to_disk_locked(self) -> None:
        path = self._project_file(self._project_id)
        record = {
            "project_id": self._project_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **self._project,
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    def _list_projects_locked(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in sorted(self._storage_dir.glob("*.optilab.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                pid = str(data.get("project_id") or p.name.replace(".optilab.json", ""))
                items.append(
                    {
                        "project_id": pid,
                        "name": str(data.get("name", pid)),
                        "updated_at": str(data.get("updated_at", "")),
                        "node_count": len(data.get("nodes", [])),
                        "constraint_count": len(data.get("constraints", [])),
                        "is_active": pid == self._project_id,
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda item: (not item["is_active"], item["updated_at"]), reverse=False)
        return items

    def _recompute_locked(self) -> None:
        assembly, solve_dict = _solve_or_freeze_assembly(self._project)
        if not solve_dict["geometry_frozen"]:
            solved_poses = solve_dict["poses"]
            for n in self._project["nodes"]:
                if n["id"] in solved_poses:
                    n["pose"] = solved_poses[n["id"]]

        has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
        escaped_rays: list[EscapedRay] = []
        segments = assembly.trace_optical_axis(escaped_rays=escaped_rays) if has_laser else []
        self._solve_report = solve_dict
        self._segments = [s.to_dict() for s in segments]
        self._escaped_rays = display_escaped_rays(escaped_rays, self._project["bench"])

        if segments:
            gauss = propagate_gaussian_workbench(assembly, sample_points_per_segment=28)
            self._gaussian_result = gauss.to_dict()
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            self._tolerance_report = analyze_workbench_tolerance(
                assembly, error_specs, num_trials=120, seed=42, sample_points_per_segment=12
            )
            self._camera_preview = simulate_camera_capture(
                assembly, error_specs, grid_size=64, seed=42
            )
            self._slm_previews = self._compute_slm_previews_locked(assembly, segments)
            self._triage_report = analyze_alignment_triage(assembly, error_specs)
        else:
            self._gaussian_result = None
            self._tolerance_report = None
            self._camera_preview = None
            self._slm_previews = self._compute_slm_previews_locked(assembly, [])
            self._triage_report = analyze_alignment_triage(assembly, {})

    def _compute_slm_previews_locked(
        self, assembly: OpticalBenchAssembly, segments: list[Any]
    ) -> dict[str, dict[str, Any]]:
        lasers = [n for n in assembly.nodes.values() if n.kind == "laser"]
        wavelength_nm = float(lasers[0].params.get("wavelength_nm", 632.8)) if lasers else 632.8
        inc_by_node = {s.to_node_id: float(s.incidence_angle_rad) for s in segments}
        out: dict[str, dict[str, Any]] = {}
        for n in self._project["nodes"]:
            if n["kind"] != "slm":
                continue
            nid = n["id"]
            p = n.get("params", {})
            out[nid] = synthesize_slm_pattern(
                n.get("phase_layers", []),
                nx=64,
                ny=64,
                pixel_pitch_um=float(p.get("pixel_pitch_um", 8.0)),
                wavelength_nm=wavelength_nm,
                bit_depth=int(round(float(p.get("bit_depth", 8.0)))),
                max_phase_rad=float(p.get("max_phase_rad", 2.0 * math.pi)),
                v_2pi=self._hardware.get_slm_v_2pi(nid),
                base_correction_rad=self._hardware.get_slm_base_correction(nid),
                modulation_mode=n.get("modulation_mode", "phase"),
                geometry_mode=n.get("geometry_mode", "transmissive"),
                incidence_angle_rad=inc_by_node.get(nid, 0.0),
            )
        return out
    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "project_id": self._project_id,
            "revision": self._revision,
            "last_action": self._last_action,
            "can_undo": len(self._past) > 0,
            "can_redo": len(self._future) > 0,
            "undo_count": len(self._past),
            "redo_count": len(self._future),
            "project": copy.deepcopy(self._project),
            "projects": self._list_projects_locked(),
            "solve_report": copy.deepcopy(self._solve_report),
            "segments": copy.deepcopy(self._segments),
            "escaped_rays": copy.deepcopy(self._escaped_rays),
            "gaussian_result": copy.deepcopy(self._gaussian_result),
            "tolerance_report": copy.deepcopy(self._tolerance_report),
            "camera_preview": copy.deepcopy(self._camera_preview),
            "slm_previews": copy.deepcopy(self._slm_previews),
            "bom_items": compute_bom_items(self._project),
            "triage_report": copy.deepcopy(self._triage_report),
            "hardware_status": self._hardware.get_status(),
            "human_escalation": copy.deepcopy(self._human_escalation),
        }

    def _apply_mutation(self, action_label: str, mutator: Any, record_history: bool = True) -> dict[str, Any]:
        with self._lock:
            prev_project = copy.deepcopy(self._project)
            draft = copy.deepcopy(self._project)
            mutator(draft)
            saved_project = self._project
            try:
                self._project = draft
                self._recompute_locked()
            except Exception:
                self._project = saved_project
                raise

            if record_history:
                self._past.append((action_label, prev_project))
                if len(self._past) > self._max_history:
                    self._past.pop(0)
                self._future.clear()
            self._bump_revision_locked(action_label)
            self._save_to_disk_locked()
            return self._snapshot_locked()

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def list_projects(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._list_projects_locked()

    def new_project(
        self,
        name: str = "未命名光路",
        template: str = "empty",
        bench: dict[str, Any] | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Project name cannot be empty.")
        if template == "empty":
            proj = make_empty_project(name=clean_name, bench=bench)
        elif template == "laser_lens_camera":
            proj = make_default_project(name=clean_name, bench=bench)
        elif template == "4f_folded":
            proj = make_4f_folded_project(name=clean_name, bench=bench)
        else:
            raise ValueError(f"Unknown project template '{template}'.")

        with self._lock:
            self._project_id = project_id or _slugify_project_id(clean_name)
            self._project = proj
            self._past.clear()
            self._future.clear()
            self._recompute_locked()
            self._bump_revision_locked(f"new_project:{self._project_id}")
            self._save_to_disk_locked()
            return self._snapshot_locked()

    def rename_project(self, name: str) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Project name cannot be empty.")

        def mutator(draft: dict[str, Any]) -> None:
            draft["name"] = clean_name

        return self._apply_mutation(f"rename_project:{clean_name}", mutator)

    def open_project(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            path = self._project_file(project_id)
            if not path.exists():
                raise KeyError(f"Saved project '{project_id}' not found.")
            raw = json.loads(path.read_text(encoding="utf-8"))
            self._project_id = project_id
            self._project = {
                "version": raw.get("version", "1.0"),
                "workflow_stage": _normalize_workflow_stage(raw.get("workflow_stage", "design")),
                "name": raw.get("name", project_id),
                "bench": raw["bench"],
                "nodes": raw["nodes"],
                "constraints": raw["constraints"],
            }
            self._past.clear()
            self._future.clear()
            self._recompute_locked()
            self._bump_revision_locked(f"open_project:{project_id}")
            return self._snapshot_locked()

    def duplicate_project(self, new_name: str | None = None) -> dict[str, Any]:
        with self._lock:
            target_name = (new_name or f"{self._project.get('name', '光路')} (副本)").strip()
            if not target_name:
                raise ValueError("Project name cannot be empty.")
            self._project_id = _slugify_project_id(target_name)
            self._project = copy.deepcopy(self._project)
            self._project["name"] = target_name
            self._past.clear()
            self._future.clear()
            self._bump_revision_locked(f"duplicate_project:{self._project_id}")
            self._save_to_disk_locked()
            return self._snapshot_locked()

    def delete_saved_project(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            if project_id == self._project_id:
                raise ValueError("Cannot delete the currently active project.")
            path = self._project_file(project_id)
            if not path.exists():
                raise KeyError(f"Saved project '{project_id}' not found.")
            path.unlink()
            self._bump_revision_locked(f"delete_project:{project_id}")
            return self._snapshot_locked()

    def replace_project(self, project_dict: dict[str, Any], record_history: bool = True, action_label: str = "replace_project") -> dict[str, Any]:
        if "nodes" not in project_dict or "constraints" not in project_dict:
            raise ValueError("Project payload must contain 'nodes' and 'constraints'.")
        def mutator(draft: dict[str, Any]) -> None:
            draft["version"] = project_dict.get("version", "1.0")
            draft["name"] = project_dict.get("name", "未命名光路")
            draft["workflow_stage"] = _normalize_workflow_stage(project_dict.get("workflow_stage", "design"))
            draft["bench"] = project_dict.get("bench", draft["bench"])
            draft["nodes"] = copy.deepcopy(project_dict["nodes"])
            norm_constraints: list[dict[str, Any]] = []
            seen_cids: set[str] = set()
            for idx, c in enumerate(project_dict["constraints"]):
                nc = normalize_constraint_dict(c)
                cid = nc.get("id")
                if not cid or cid in seen_cids:
                    cid = f"c_{idx + 1}_{uuid.uuid4().hex[:4]}"
                    nc["id"] = cid
                seen_cids.add(cid)
                norm_constraints.append(nc)
            draft["constraints"] = norm_constraints
        return self._apply_mutation(action_label, mutator, record_history=record_history)

    def set_workflow_stage(self, stage: str) -> dict[str, Any]:
        if stage not in VALID_WORKFLOW_STAGES:
            raise ValueError(f"Invalid workflow_stage '{stage}'. Must be one of {VALID_WORKFLOW_STAGES}.")

        def mutator(draft: dict[str, Any]) -> None:
            draft["workflow_stage"] = stage

        return self._apply_mutation(f"set_stage:{stage}", mutator)
    def add_node(
        self,
        kind: str,
        node_id: str | None = None,
        pose: dict[str, float] | None = None,
        fixed: bool = False,
        params: dict[str, float] | None = None,
        auto_table_plane: bool = True,
    ) -> dict[str, Any]:
        if kind not in REGISTRY_BY_KIND:
            raise ValueError(f"Unknown component kind '{kind}'.")

        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            existing_ids = {n["id"] for n in draft["nodes"]}
            if node_id:
                if node_id in existing_ids:
                    raise ValueError(f"Duplicate node_id '{node_id}'.")
                nid = node_id
            else:
                prefix = "cam" if kind == "camera" else "m" if kind == "mirror" else "ap" if kind == "aperture" else "bs" if kind == "beamsplitter" else kind
                idx = 1
                while f"{prefix}{idx}" in existing_ids:
                    idx += 1
                nid = f"{prefix}{idx}"

            merged_params = dict(REGISTRY_BY_KIND[kind]["default_params"])
            if params:
                for k, v in params.items():
                    merged_params[k] = validate_node_param(kind, k, float(v))

            post_h = float(draft.get("bench", {}).get("postHeightMm", 100.0))
            node_pose = {
                "x": 0.0,
                "y": 0.0,
                "z": post_h,
                "rx": 0.0,
                "ry": 0.0,
                "rz": 0.0,
            }
            if pose:
                for k in node_pose:
                    if k in pose and pose[k] is not None:
                        node_pose[k] = float(pose[k])

            new_node: dict[str, Any] = {
                "id": nid,
                "kind": kind,
                "pose": node_pose,
                "fixed": bool(fixed),
                "params": merged_params,
                "error_spec": dict(DEFAULT_ERROR_SPEC),
            }
            if kind == "slm":
                new_node["geometry_mode"] = "transmissive"
                new_node["modulation_mode"] = "phase"
                new_node["phase_layers"] = []
            draft["nodes"].append(new_node)
            if auto_table_plane:
                c_ids = {c["id"] for c in draft["constraints"]}
                cidx = 1
                while f"c_{cidx}" in c_ids:
                    cidx += 1
                draft["constraints"].append(
                    {
                        "id": f"c_{cidx}",
                        "enabled": True,
                        "type": "table_plane",
                        "node_id": nid,
                        "height_mm": post_h,
                    }
                )

        return self._apply_mutation(f"add_node:{kind}", mutator)

    def align_to_target(
        self, node_id: str, target_node_id: str, mode: str = "aim",
        branch_id: str | None = None, project_id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            if ((project_id is not None and project_id != self._project_id)
                    or (expected_revision is not None and expected_revision != self._revision)):
                raise ValueError("工程已切换或更新，请重新选择对准目标。")
            assembly = build_assembly_from_dicts(draft["nodes"], draft["constraints"])
            pose = plan_alignment(assembly, node_id, target_node_id, mode, branch_id)
            changed_id = node_id if mode == "aim" else target_node_id
            next(node for node in draft["nodes"] if node["id"] == changed_id)["pose"] = pose

        return self._apply_mutation(f"align:{mode}:{node_id}->{target_node_id}", mutator)

    def patch_node(
        self,
        node_id: str,
        pose: dict[str, float] | None = None,
        fixed: bool | None = None,
        params: dict[str, float] | None = None,
        error_spec: dict[str, float] | None = None,
        geometry_mode: str | None = None,
        modulation_mode: str | None = None,
        phase_layers: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            is_frozen = _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design"
            if is_frozen and (pose is not None or fixed is not None):
                raise ValueError(_FROZEN_STAGE_ERROR)
            node = next((n for n in draft["nodes"] if n["id"] == node_id), None)
            if node is None:
                raise KeyError(f"Unknown node_id '{node_id}'.")
            if fixed is not None:
                node["fixed"] = bool(fixed)
            if pose:
                for axis in ("x", "y", "z", "rx", "ry", "rz"):
                    if axis in pose and pose[axis] is not None:
                        node["pose"][axis] = float(pose[axis])
            if params:
                node_params = node.setdefault("params", {})
                for k, v in params.items():
                    node_params[k] = validate_node_param(node["kind"], k, float(v))
            if error_spec is not None:
                merged_err = dict(node.get("error_spec") or DEFAULT_ERROR_SPEC)
                merged_err.update(error_spec)
                node["error_spec"] = normalize_error_spec(merged_err)
            if node["kind"] == "slm":
                if geometry_mode is not None:
                    if geometry_mode not in ("transmissive", "reflective"):
                        raise ValueError(f"Invalid SLM geometry_mode '{geometry_mode}'.")
                    if node.get("geometry_mode", "transmissive") != geometry_mode:
                        if is_frozen:
                            raise ValueError(_FROZEN_STAGE_ERROR)
                        node["geometry_mode"] = geometry_mode
                        valid_ports = {"normal"} if geometry_mode == "reflective" else {"in", "out"}
                        kept: list[dict[str, Any]] = []
                        for c in draft["constraints"]:
                            if c.get("node_a") == node_id and c.get("port_a") not in valid_ports:
                                continue
                            if c.get("node_b") == node_id and c.get("port_b") not in valid_ports:
                                continue
                            if c.get("mirror_node") == node_id and c.get("mirror_port") not in valid_ports:
                                continue
                            if c.get("in_node") == node_id and c.get("in_port") not in valid_ports:
                                continue
                            if c.get("out_node") == node_id and c.get("out_port") not in valid_ports:
                                continue
                            kept.append(c)
                        draft["constraints"] = kept
                if modulation_mode is not None:
                    if modulation_mode not in ("phase", "amplitude"):
                        raise ValueError(f"Invalid SLM modulation_mode '{modulation_mode}'.")
                    node["modulation_mode"] = modulation_mode
                if phase_layers is not None:
                    node["phase_layers"] = copy.deepcopy(phase_layers)
                if geometry_mode is not None or modulation_mode is not None or phase_layers is not None:
                    self._hardware.bump_slm_revision()

        return self._apply_mutation(f"patch_node:{node_id}", mutator)

    def batch_patch_nodes(
        self,
        updates: list[dict[str, Any]],
        sync_position_pins: bool = True,
    ) -> dict[str, Any]:
        if not updates:
            return self.get_snapshot()

        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            node_map = {n["id"]: n for n in draft["nodes"]}
            updated_ids: set[str] = set()
            for item in updates:
                nid = str(item["id"])
                pose = item.get("pose") or {}
                node = node_map.get(nid)
                if node is None:
                    raise KeyError(f"Unknown node_id '{nid}'.")
                if node.get("fixed"):
                    continue
                for axis in ("x", "y", "z", "rx", "ry", "rz"):
                    if axis in pose and pose[axis] is not None:
                        val = float(pose[axis])
                        if not math.isfinite(val):
                            raise ValueError(f"Non-finite pose value for {nid}.{axis}.")
                        node["pose"][axis] = val
                updated_ids.add(nid)

            if sync_position_pins and updated_ids:
                for c in draft["constraints"]:
                    if c.get("type") == "position_pin" and c.get("enabled", True) and c.get("node_id") in updated_ids:
                        node = node_map[c["node_id"]]
                        c["x_mm"] = float(node["pose"]["x"])
                        c["y_mm"] = float(node["pose"]["y"])
                        if "z_mm" in c and c["z_mm"] is not None:
                            c["z_mm"] = float(node["pose"]["z"])

        return self._apply_mutation(f"batch_patch_nodes:{len(updates)}", mutator)

    def remove_nodes(self, node_ids: list[str]) -> dict[str, Any]:
        targets = {str(nid) for nid in node_ids if nid}
        if not targets:
            return self.get_snapshot()

        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            existing = {n["id"] for n in draft["nodes"]}
            missing = targets - existing
            if missing:
                raise KeyError(f"Unknown node_id(s): {', '.join(sorted(missing))}")
            draft["nodes"] = [n for n in draft["nodes"] if n["id"] not in targets]
            kept: list[dict[str, Any]] = []
            for c in draft["constraints"]:
                ctype = c["type"]
                if ctype in ("table_plane", "position_pin") and c.get("node_id") in targets:
                    continue
                if ctype == "mirror_reflection" and any(
                    c.get(k) in targets for k in ("in_node", "mirror_node", "out_node")
                ):
                    continue
                if ctype in ("coaxial", "axial_distance") and any(
                    c.get(k) in targets for k in ("node_a", "node_b")
                ):
                    continue
                kept.append(c)
            draft["constraints"] = kept

        return self._apply_mutation(f"remove_nodes:{len(targets)}", mutator)

    def patch_bench(
        self,
        width_mm: float | None = None,
        height_mm: float | None = None,
        grid_pitch_mm: float | None = None,
        post_height_mm: float | None = None,
        unit_system: str | None = None,
    ) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            is_frozen = _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design"
            bench = dict(draft.get("bench") or {})
            if width_mm is not None:
                val = float(width_mm)
                if not math.isfinite(val) or not (300.0 <= val <= 6000.0):
                    raise ValueError("Bench widthMm must be between 300 and 6000 mm.")
                bench["widthMm"] = val
            if height_mm is not None:
                val = float(height_mm)
                if not math.isfinite(val) or not (300.0 <= val <= 4000.0):
                    raise ValueError("Bench heightMm must be between 300 and 4000 mm.")
                bench["heightMm"] = val
            if grid_pitch_mm is not None:
                val = float(grid_pitch_mm)
                if not math.isfinite(val) or not (5.0 <= val <= 100.0):
                    raise ValueError("Bench gridPitchMm must be between 5 and 100 mm.")
                bench["gridPitchMm"] = val
            if post_height_mm is not None:
                if is_frozen:
                    raise ValueError(_FROZEN_STAGE_ERROR)
                val = float(post_height_mm)
                if not math.isfinite(val) or not (10.0 <= val <= 500.0):
                    raise ValueError("Bench postHeightMm must be between 10 and 500 mm.")
                bench["postHeightMm"] = val
            if unit_system is not None:
                if unit_system not in ("metric", "imperial"):
                    raise ValueError("Bench unitSystem must be 'metric' or 'imperial'.")
                bench["unitSystem"] = unit_system
            draft["bench"] = bench

        return self._apply_mutation("patch_bench", mutator)

    def remove_node(self, node_id: str) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            if not any(n["id"] == node_id for n in draft["nodes"]):
                raise KeyError(f"Unknown node_id '{node_id}'.")
            draft["nodes"] = [n for n in draft["nodes"] if n["id"] != node_id]
            kept: list[dict[str, Any]] = []
            for c in draft["constraints"]:
                ctype = c["type"]
                if ctype in ("table_plane", "position_pin") and c.get("node_id") == node_id:
                    continue
                if ctype == "mirror_reflection" and node_id in (
                    c.get("in_node"),
                    c.get("mirror_node"),
                    c.get("out_node"),
                ):
                    continue
                if ctype in ("coaxial", "axial_distance") and node_id in (
                    c.get("node_a"),
                    c.get("node_b"),
                ):
                    continue
                kept.append(c)
            draft["constraints"] = kept

        return self._apply_mutation(f"remove_node:{node_id}", mutator)

    def add_constraint(self, constraint: dict[str, Any]) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            c_copy = normalize_constraint_dict(constraint)
            existing_ids = {c["id"] for c in draft["constraints"]}
            if not c_copy.get("id"):
                idx = 1
                while f"c_{idx}" in existing_ids:
                    idx += 1
                c_copy["id"] = f"c_{idx}"
            elif c_copy["id"] in existing_ids:
                raise ValueError(f"Duplicate constraint id '{c_copy['id']}'.")
            draft["constraints"].append(c_copy)

        return self._apply_mutation(f"add_constraint:{constraint.get('type', '')}", mutator)

    def patch_constraint(
        self,
        constraint_id: str,
        enabled: bool | None = None,
        distance_mm: float | None = None,
        bend_angle_deg: float | None = None,
        clear_bend_angle: bool = False,
        height_mm: float | None = None,
        snap_grid_mm: float | None = None,
        clear_snap_grid: bool = False,
        x_mm: float | None = None,
        y_mm: float | None = None,
        z_mm: float | None = None,
        clear_z: bool = False,
        weight: float | None = None,
    ) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            idx = next((i for i, item in enumerate(draft["constraints"]) if item["id"] == constraint_id), None)
            if idx is None:
                raise KeyError(f"Unknown constraint_id '{constraint_id}'.")
            c = dict(draft["constraints"][idx])
            if enabled is not None:
                c["enabled"] = bool(enabled)
            if distance_mm is not None:
                if c["type"] != "axial_distance":
                    raise ValueError(f"Constraint '{constraint_id}' is not axial_distance.")
                c["distance_mm"] = float(distance_mm)
            if clear_bend_angle or bend_angle_deg is not None:
                if c["type"] != "mirror_reflection":
                    raise ValueError(f"Constraint '{constraint_id}' is not mirror_reflection.")
                if clear_bend_angle:
                    c.pop("bend_angle_deg", None)
                else:
                    c["bend_angle_deg"] = float(bend_angle_deg)
            if height_mm is not None or clear_snap_grid or snap_grid_mm is not None:
                if c["type"] != "table_plane":
                    raise ValueError(f"Constraint '{constraint_id}' is not table_plane.")
                if height_mm is not None:
                    c["height_mm"] = float(height_mm)
                if clear_snap_grid:
                    c.pop("snap_grid_mm", None)
                elif snap_grid_mm is not None:
                    c["snap_grid_mm"] = float(snap_grid_mm)
            if x_mm is not None or y_mm is not None or clear_z or z_mm is not None:
                if c["type"] != "position_pin":
                    raise ValueError(f"Constraint '{constraint_id}' is not position_pin.")
                if x_mm is not None:
                    c["x_mm"] = float(x_mm)
                if y_mm is not None:
                    c["y_mm"] = float(y_mm)
                if clear_z:
                    c.pop("z_mm", None)
                elif z_mm is not None:
                    c["z_mm"] = float(z_mm)
            if weight is not None:
                c["weight"] = float(weight)
            draft["constraints"][idx] = normalize_constraint_dict(c)

        return self._apply_mutation(f"patch_constraint:{constraint_id}", mutator)

    def remove_constraint(self, constraint_id: str) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            if _normalize_workflow_stage(draft.get("workflow_stage", "design")) != "design":
                raise ValueError(_FROZEN_STAGE_ERROR)
            if not any(c["id"] == constraint_id for c in draft["constraints"]):
                raise KeyError(f"Unknown constraint_id '{constraint_id}'.")
            draft["constraints"] = [c for c in draft["constraints"] if c["id"] != constraint_id]

        return self._apply_mutation(f"remove_constraint:{constraint_id}", mutator)

    def undo(self) -> dict[str, Any]:
        with self._lock:
            if not self._past:
                return self._snapshot_locked()
            label, prev_project = self._past.pop()
            self._future.insert(0, (label, copy.deepcopy(self._project)))
            self._project = copy.deepcopy(prev_project)
            self._recompute_locked()
            self._bump_revision_locked(f"undo:{label}")
            self._save_to_disk_locked()
            return self._snapshot_locked()

    def redo(self) -> dict[str, Any]:
        with self._lock:
            if not self._future:
                return self._snapshot_locked()
            label, next_project = self._future.pop(0)
            self._past.append((label, copy.deepcopy(self._project)))
            self._project = copy.deepcopy(next_project)
            self._recompute_locked()
            self._bump_revision_locked(f"redo:{label}")
            self._save_to_disk_locked()
            return self._snapshot_locked()

    def evaluate_merit_and_sensitivity(self, target_node_id: str | None = None) -> dict[str, Any]:
        """Return target beam metrics and first-order sensitivities w.r.t. tunable focal lengths & axial distances."""
        with self._lock:
            if not self._gaussian_result or not self._gaussian_result.get("component_reports"):
                return {
                    "has_beam": False,
                    "target_node_id": target_node_id,
                    "metrics": None,
                    "sensitivities": [],
                }

            reports = self._gaussian_result["component_reports"]
            target_rep = None
            if target_node_id:
                target_rep = next((r for r in reports if r["node_id"] == target_node_id), None)
                if target_rep is None:
                    raise KeyError(f"Target node '{target_node_id}' not reached by optical beam.")
            else:
                target_rep = reports[-1]

            tid = target_rep["node_id"]
            is_frozen = _normalize_workflow_stage(self._project.get("workflow_stage", "design")) != "design"
            w_nom = 0.5 * (target_rep["after"]["wx_mm"] + target_rep["after"]["wy_mm"])
            waist_off_nom = target_rep["after"]["waist_offset_x_mm"]

            def eval_for_project(proj: dict[str, Any]) -> tuple[float, float] | None:
                asm, _ = _solve_or_freeze_assembly(proj)
                segs = asm.trace_optical_axis()
                if not segs:
                    return None
                if is_frozen:
                    specs = {
                        node["id"]: normalize_error_spec(node.get("error_spec"))
                        for node in proj["nodes"]
                    }
                    tr = _trace_perturbed_trial(asm, specs, sample_points_per_segment=4, target_node_id=tid)
                    return (
                        0.5 * (tr.target_wx_mm + tr.target_wy_mm),
                        waist_offset_mm(tr.final_qx),
                    )
                g = propagate_gaussian_workbench(asm, sample_points_per_segment=5).to_dict()
                rep = next((r for r in g["component_reports"] if r["node_id"] == tid), None)
                if rep is None:
                    return None
                return (
                    0.5 * (rep["after"]["wx_mm"] + rep["after"]["wy_mm"]),
                    rep["after"]["waist_offset_x_mm"],
                )

            if is_frozen:
                base_eval = eval_for_project(self._project)
                if base_eval is not None:
                    w_nom, waist_off_nom = base_eval

            sensitivities: list[dict[str, Any]] = []
            # Sensitivity to lens focal lengths
            for idx, n in enumerate(self._project["nodes"]):
                if n["kind"] in LENS_KINDS:
                    f0 = float(n.get("params", {}).get("focal_length_mm", LENS_FOCAL_DEFAULTS_MM[n["kind"]]))
                    df = max(1.0, abs(f0) * 0.01)
                    p_plus = copy.deepcopy(self._project)
                    p_plus["nodes"][idx].setdefault("params", {})["focal_length_mm"] = f0 + df
                    res_p = eval_for_project(p_plus)
                    if res_p is not None:
                        sensitivities.append(
                            {
                                "target": f"node:{n['id']}.focal_length_mm",
                                "nominal_value": f0,
                                "unit": "mm",
                                "d_spot_radius_mm_per_unit": round((res_p[0] - w_nom) / df, 6),
                                "d_waist_offset_mm_per_unit": round((res_p[1] - waist_off_nom) / df, 6),
                            }
                        )

            if not is_frozen:
                # Sensitivity to enabled axial distances
                for idx, c in enumerate(self._project["constraints"]):
                    if c.get("enabled", True) and c["type"] == "axial_distance":
                        d0 = float(c["distance_mm"])
                        dd = 1.0
                        p_plus = copy.deepcopy(self._project)
                        p_plus["constraints"][idx]["distance_mm"] = d0 + dd
                        res_p = eval_for_project(p_plus)
                        if res_p is not None:
                            sensitivities.append(
                                {
                                    "target": f"constraint:{c['id']} ({c['node_a']}->{c['node_b']}).distance_mm",
                                    "nominal_value": d0,
                                    "unit": "mm",
                                    "d_spot_radius_mm_per_unit": round((res_p[0] - w_nom) / dd, 6),
                                    "d_waist_offset_mm_per_unit": round((res_p[1] - waist_off_nom) / dd, 6),
                                }
                            )
            else:
                base_asm, _ = _solve_or_freeze_assembly(self._project)
                chain = _extract_branch_chain(base_asm.trace_optical_axis(), target_node_id=tid)
                active_ids = {seg.to_node_id for seg in chain}
                dd = 0.5
                for idx, n in enumerate(self._project["nodes"]):
                    if n["kind"] != "laser" and n["id"] in active_ids:
                        err0 = normalize_error_spec(n.get("error_spec"))
                        dz0 = err0["dz_mm"]
                        p_plus = copy.deepcopy(self._project)
                        p_plus["nodes"][idx]["error_spec"] = {**err0, "dz_mm": dz0 + dd}
                        res_p = eval_for_project(p_plus)
                        if res_p is not None:
                            sensitivities.append(
                                {
                                    "target": f"node:{n['id']}.error_spec.dz_mm",
                                    "nominal_value": dz0,
                                    "unit": "mm",
                                    "d_spot_radius_mm_per_unit": round((res_p[0] - w_nom) / dd, 6),
                                    "d_waist_offset_mm_per_unit": round((res_p[1] - waist_off_nom) / dd, 6),
                                }
                            )
            return {
                "has_beam": True,
                "revision": self._revision,
                "target_node_id": tid,
                "converged": self._solve_report["converged"] if self._solve_report else False,
                "dof_remaining": self._solve_report["dof_remaining"] if self._solve_report else 0,
                "metrics": {
                    "wx_mm": target_rep["after"]["wx_mm"],
                    "wy_mm": target_rep["after"]["wy_mm"],
                    "spot_radius_avg_mm": w_nom,
                    "waist_x_mm": target_rep["after"]["waist_x_mm"],
                    "waist_offset_x_mm": waist_off_nom,
                    "power_transmission": target_rep["after"]["power_transmission"],
                    "power_mw": target_rep["after"].get("power_mw", 10.0),
                    "clipping_ratio": target_rep["clipping_ratio"],
                },
                "warnings": self._gaussian_result.get("warnings", []),
                "sensitivities": sensitivities,
            }

    def analyze_tolerance(self, num_trials: int = 200, seed: int = 42) -> dict[str, Any]:
        with self._lock:
            assembly, _ = _solve_or_freeze_assembly(self._project)
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            return analyze_workbench_tolerance(
                assembly, error_specs, num_trials=num_trials, seed=seed, sample_points_per_segment=12
            )

    def run_alignment_triage(self, target_node_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            assembly, _ = _solve_or_freeze_assembly(self._project)
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            return analyze_alignment_triage(
                assembly, error_specs, target_node_id=target_node_id
            )

    def apply_slm_triage_compensation(
        self,
        slm_node_id: str | None = None,
        target_node_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            assembly, _ = _solve_or_freeze_assembly(self._project)
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            report = analyze_alignment_triage(
                assembly, error_specs, target_node_id=target_node_id
            )
            budget = report.get("slm_budget")
            if budget is None:
                raise ValueError("No SLM in active optical path.")
            sid = str(budget["slm_node_id"])
            if slm_node_id is not None and slm_node_id != sid:
                raise ValueError(f"SLM '{slm_node_id}' is not the active upstream SLM ('{sid}').")
            if float(budget["budget_pct"]) > 100.0:
                raise ValueError(
                    "Required SLM deflection exceeds safe Nyquist blaze budget; perform manual coarse alignment first."
                )

            def mutator(draft: dict[str, Any]) -> None:
                node = next((n for n in draft["nodes"] if n["id"] == sid), None)
                if node is None:
                    raise KeyError(f"Unknown node_id '{sid}'.")
                existing = [
                    l
                    for l in (node.get("phase_layers") or [])
                    if l.get("id") not in ("triage_align_grating", "triage_align_lens")
                ]
                existing.append(
                    make_phase_layer(
                        "grating",
                        {"tx_mrad": float(budget["tx_mrad"]), "ty_mrad": float(budget["ty_mrad"])},
                        layer_id="triage_align_grating",
                    )
                )
                if budget.get("focal_length_mm") is not None:
                    existing.append(
                        make_phase_layer(
                            "lens",
                            {"focal_length_mm": float(budget["focal_length_mm"])},
                            layer_id="triage_align_lens",
                        )
                    )
                node["phase_layers"] = existing

            snap = self._apply_mutation(f"triage_compensate:{sid}", mutator)
            self._hardware.bump_slm_revision()
            snap["hardware_status"] = self._hardware.get_status()
            return snap

    def simulate_camera_frame(
        self,
        grid_size: int = 80,
        seed: int = 42,
        view_mode: str = "auto_roi",
        custom_fov_mm: float | None = None,
        roi_cx_mm: float = 0.0,
        roi_cy_mm: float = 0.0,
        physics_engine: str = "gaussian",
        target_node_id: str | None = None,
        woi_rect_mm: tuple[float, float, float, float] | None = None,
        downsample: int = 1,
        include_overview: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            assembly, _ = _solve_or_freeze_assembly(self._project)
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            mode = view_mode if view_mode in ("auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi") else "auto_roi"
            eng = "diffraction" if physics_engine == "diffraction" else "gaussian"
            res = simulate_camera_capture(
                assembly,
                error_specs,
                grid_size=grid_size,
                seed=seed,
                view_mode=mode,  # type: ignore[arg-type]
                custom_fov_mm=custom_fov_mm,
                roi_center_mm=(roi_cx_mm, roi_cy_mm),
                physics_engine=eng,  # type: ignore[arg-type]
                target_node_id=target_node_id,
                woi_rect_mm=woi_rect_mm,
                downsample=downsample,
                include_overview=include_overview,
                return_raw_array=True,
            )
            raw_arr = res.pop("_raw_adu", None)
            if raw_arr is not None and res.get("has_beam"):
                fid = uuid.uuid4().hex[:10]
                bit_d = int(res["sensor"]["bit_depth"])
                if len(self._camera_frame_cache) >= 4:
                    oldest = next(iter(self._camera_frame_cache))
                    self._camera_frame_cache.pop(oldest, None)
                self._camera_frame_cache[fid] = (raw_arr, bit_d)
                res["frame_id"] = fid
                res["raw_url"] = f"/api/v1/session/camera-sim/raw/{fid}"
                res["png_url"] = f"/api/v1/session/camera-sim/frame/{fid}.png"
            res["provenance"] = {
                "project_id": self._project_id,
                "revision": self._revision,
                "workflow_stage": _normalize_workflow_stage(self._project.get("workflow_stage", "design")),
                "slm_phase_revision": self._hardware.slm_phase_revision,
            }
            return res

    def get_cached_camera_frame(self, frame_id: str) -> tuple[Any, int]:
        with self._lock:
            item = self._camera_frame_cache.get(frame_id)
            if item is None:
                raise KeyError(f"Camera frame '{frame_id}' not found or expired.")
            return item
    def set_slm_layers(
        self,
        node_id: str,
        layers: list[dict[str, Any]],
        action_label: str | None = None,
    ) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            node = next((n for n in draft["nodes"] if n["id"] == node_id), None)
            if node is None:
                raise KeyError(f"Unknown node_id '{node_id}'.")
            if node["kind"] != "slm":
                raise ValueError(f"Node '{node_id}' is kind '{node['kind']}', not 'slm'.")
            node["phase_layers"] = copy.deepcopy(layers)

        snap = self._apply_mutation(action_label or f"slm_layers:{node_id}", mutator)
        self._hardware.bump_slm_revision()
        with self._lock:
            snap["hardware_status"] = self._hardware.get_status()
        return snap

    def get_slm(self, node_id: str) -> SLMDevice:
        """Return a programmable SLMDevice handle bound directly to this session."""
        with self._lock:
            node = next((n for n in self._project["nodes"] if n["id"] == node_id), None)
            if node is None:
                raise KeyError(f"Unknown node_id '{node_id}'.")
            if node["kind"] != "slm":
                raise ValueError(f"Node '{node_id}' is not an SLM.")

        def _get_node() -> dict[str, Any]:
            with self._lock:
                found = next((n for n in self._project["nodes"] if n["id"] == node_id), None)
                if found is None:
                    raise KeyError(f"SLM '{node_id}' no longer exists.")
                return copy.deepcopy(found)

        def _get_wl() -> float:
            with self._lock:
                lasers = [n for n in self._project["nodes"] if n["kind"] == "laser"]
                return float(lasers[0]["params"].get("wavelength_nm", 632.8)) if lasers else 632.8

        def _commit(layers: list[dict[str, Any]], label: str) -> dict[str, Any]:
            return self.set_slm_layers(node_id, layers, action_label=label)

        return SLMDevice(
            node_id=node_id,
            node_getter=_get_node,
            layers_committer=_commit,
            wavelength_getter=_get_wl,
        )

    def synthesize_slm_preview(self, node_id: str, nx: int = 128, ny: int = 128) -> dict[str, Any]:
        slm = self.get_slm(node_id)
        return slm.synthesize(
            nx=nx,
            ny=ny,
            base_correction_rad=self._hardware.get_slm_base_correction(node_id),
            v_2pi=self._hardware.get_slm_v_2pi(node_id),
        )

    def export_slm_png(self, node_id: str, width: int | None = None, height: int | None = None) -> bytes:
        slm = self.get_slm(node_id)
        return slm.export_png(
            width=width,
            height=height,
            base_correction_rad=self._hardware.get_slm_base_correction(node_id),
            v_2pi=self._hardware.get_slm_v_2pi(node_id),
        )

    def export_slm_bmp(self, node_id: str, width: int | None = None, height: int | None = None) -> bytes:
        slm = self.get_slm(node_id)
        return slm.export_bmp(
            width=width,
            height=height,
            base_correction_rad=self._hardware.get_slm_base_correction(node_id),
            v_2pi=self._hardware.get_slm_v_2pi(node_id),
        )

    def get_hardware_status(self) -> dict[str, Any]:
        with self._lock:
            return self._hardware.get_status()

    def configure_hardware_bridge(
        self,
        mode: HardwareMode,
        rig_seed: int = 2026,
        rig_truth_offsets: dict[str, dict[str, float]] | None = None,
        slm_driver_spec: str | None = None,
        camera_driver_spec: str | None = None,
        slm_driver_kwargs: dict[str, Any] | None = None,
        camera_driver_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            assembly, _ = _solve_or_freeze_assembly(self._project)
            self._hardware.configure(
                mode,
                rig_seed=rig_seed,
                rig_truth_offsets=rig_truth_offsets,
                assembly=assembly,
                slm_driver_spec=slm_driver_spec,
                camera_driver_spec=camera_driver_spec,
                slm_driver_kwargs=slm_driver_kwargs,
                camera_driver_kwargs=camera_driver_kwargs,
            )
            self._bump_revision_locked(f"hardware_config:{mode}")
            return self._snapshot_locked()

    def push_external_camera_frame(
        self,
        camera_node_id: str,
        adu_u16: np.ndarray,
        bit_depth: int = 8,
        exposure_ms: float | None = None,
        applied_slm_revision: int | None = None,
        frames_averaged: int = 1,
        raw_peak_adu: int | None = None,
        temporal_noise_std: float | None = None,
        analog_gain: float | None = None,
        roi_px: tuple[int, int, int, int] | list[int] | None = None,
        dark_subtracted: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            node = next((n for n in self._project["nodes"] if n["id"] == camera_node_id), None)
            if node is None:
                raise KeyError(f"Unknown camera node_id '{camera_node_id}'.")
            self._hardware.push_external_frame(
                camera_node_id,
                adu_u16,
                bit_depth=bit_depth,
                exposure_ms=exposure_ms,
                applied_slm_revision=applied_slm_revision,
                frames_averaged=frames_averaged,
                raw_peak_adu=raw_peak_adu,
                temporal_noise_std=temporal_noise_std,
                analog_gain=analog_gain,
                roi_px=roi_px,
                dark_subtracted=dark_subtracted,
            )
            self._bump_revision_locked(f"push_external_frame:{camera_node_id}")
            return self._snapshot_locked()

    def set_slm_hardware_correction(
        self,
        node_id: str,
        *,
        bmp_path: str | None = None,
        bmp_b64: str | None = None,
        phase_rad: list[list[float]] | np.ndarray | None = None,
        v_2pi: int | None = None,
        label: str | None = None,
        clear: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            node = next((n for n in self._project["nodes"] if n["id"] == node_id), None)
            if node is None:
                raise KeyError(f"Unknown SLM node_id '{node_id}'.")
            if node["kind"] != "slm":
                raise ValueError(f"Node '{node_id}' is not an SLM.")

            if clear:
                self._hardware.set_slm_base_correction(node_id, None, v_2pi=v_2pi)
            elif bmp_path is not None:
                self._hardware.load_slm_vendor_correction_bmp(
                    node_id,
                    bmp_path,
                    v_2pi=int(v_2pi or 255),
                    label=label,
                )
            elif bmp_b64 is not None:
                raw = base64.b64decode(bmp_b64, validate=True)
                self._hardware.load_slm_vendor_correction_bmp(
                    node_id,
                    raw,
                    v_2pi=int(v_2pi or 255),
                    label=label or "uploaded_vendor_bmp",
                )
            elif phase_rad is not None:
                self._hardware.set_slm_base_correction(
                    node_id,
                    np.asarray(phase_rad, dtype=np.float64),
                    label=label or "custom_phase_correction",
                    v_2pi=v_2pi,
                )
            elif v_2pi is not None:
                curr = self._hardware.get_slm_base_correction(node_id)
                self._hardware.set_slm_base_correction(
                    node_id,
                    curr,
                    label=label or "v_2pi_update",
                    v_2pi=v_2pi,
                )
            else:
                raise ValueError("Provide bmp_path, bmp_b64, phase_rad, v_2pi, or clear=True.")

            self._recompute_locked()
            self._bump_revision_locked(f"slm_hardware_correction:{node_id}")
            return self._snapshot_locked()

    def configure_hardware_camera(
        self,
        node_id: str | None = None,
        *,
        exposure_ms: float | None = None,
        analog_gain: float | None = None,
        digital_gain: float | None = None,
        auto_exposure: bool | None = False,
        gamma: float | None = None,
        roi_px: tuple[int, int, int, int] | list[int] | None = None,
        clear_roi: bool = False,
        frames_to_average: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            cam_ad = self._hardware.get_camera_adapter(node_id)
            if cam_ad is None:
                raise RuntimeError("No local camera driver attached; switch hardware mode to 'local_driver' first.")
            roi_tuple = (
                (int(roi_px[0]), int(roi_px[1]), int(roi_px[2]), int(roi_px[3]))
                if roi_px is not None and len(roi_px) == 4
                else None
            )
            info = cam_ad.configure(
                exposure_ms=exposure_ms,
                analog_gain=analog_gain,
                digital_gain=digital_gain,
                auto_exposure=auto_exposure,
                gamma=gamma,
                roi_px=roi_tuple,
                clear_roi=clear_roi,
                frames_to_average=frames_to_average,
            )
            self._bump_revision_locked("configure_hardware_camera")
            return {"camera_info": info.to_dict(), "snapshot": self._snapshot_locked()}

    def auto_expose_hardware_camera(
        self,
        node_id: str | None = None,
        *,
        roi_px: tuple[int, int, int, int] | list[int] | None = None,
        target_min_fraction: float = 0.10,
        target_max_fraction: float = 0.65,
        initial_ms: float | None = None,
        min_ms: float = 0.001,
        max_ms: float = 100.0,
        frames: int = 2,
    ) -> dict[str, Any]:
        with self._lock:
            cam_ad = self._hardware.get_camera_adapter(node_id)
            if cam_ad is None:
                raise RuntimeError("No local camera driver attached; switch hardware mode to 'local_driver' first.")
            roi_tuple = (
                (int(roi_px[0]), int(roi_px[1]), int(roi_px[2]), int(roi_px[3]))
                if roi_px is not None and len(roi_px) == 4
                else None
            )
            assembly, _ = _solve_or_freeze_assembly(self._project)
            self._hardware._sync_local_slm_to_assembly(assembly)
            res = cam_ad.auto_expose_roi(
                roi_px=roi_tuple,
                target_fraction=(float(target_min_fraction), float(target_max_fraction)),
                initial_ms=initial_ms,
                min_ms=float(min_ms),
                max_ms=float(max_ms),
                frames=int(frames),
            )
            self._bump_revision_locked("auto_expose_hardware_camera")
            res["snapshot"] = self._snapshot_locked()
            return res

    def capture_hardware_dark_frame(
        self,
        node_id: str | None = None,
        *,
        frames: int = 5,
        clear: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            cam_ad = self._hardware.get_camera_adapter(node_id)
            if cam_ad is None:
                raise RuntimeError("No local camera driver attached; switch hardware mode to 'local_driver' first.")
            if clear:
                cam_ad.clear_dark_frame()
                self._bump_revision_locked("clear_hardware_dark_frame")
                return {"has_dark_frame": False, "snapshot": self._snapshot_locked()}
            dark = cam_ad.capture_dark_frame(frames=frames)
            self._bump_revision_locked("capture_hardware_dark_frame")
            return {
                "has_dark_frame": True,
                "dark_mean_adu": round(float(np.mean(dark)), 4),
                "dark_std_adu": round(float(np.std(dark)), 4),
                "exposure_ms": cam_ad.get_info().exposure_ms,
                "snapshot": self._snapshot_locked(),
            }

    def load_hardware_calibration_npz(
        self,
        path: str,
        *,
        slm_node_id: str | None = None,
        sync_project_params: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            slm_node = (
                next((n for n in self._project["nodes"] if n["id"] == slm_node_id), None)
                if slm_node_id
                else next((n for n in self._project["nodes"] if n["kind"] == "slm"), None)
            )
            sid = slm_node["id"] if slm_node is not None else (slm_node_id or "slm1")
            cal = self._hardware.load_calibration_npz(path, slm_node_id=sid)

            if sync_project_params:
                for n in self._project["nodes"]:
                    if n["kind"] == "laser":
                        n["params"]["wavelength_nm"] = validate_node_param("laser", "wavelength_nm", cal.wavelength_nm)
                    elif n["kind"] == "slm" and n["id"] == sid:
                        ny_s, nx_s = cal.slm_shape
                        n["params"]["res_x"] = validate_node_param("slm", "res_x", float(nx_s))
                        n["params"]["res_y"] = validate_node_param("slm", "res_y", float(ny_s))
                        n["params"]["pixel_pitch_um"] = validate_node_param(
                            "slm", "pixel_pitch_um", float(cal.slm_pitch_um[0])
                        )
                    elif n["kind"] == "camera":
                        ny_c, nx_c = cal.camera_shape
                        px_c = float(cal.camera_pitch_um[0])
                        n["params"]["pixel_pitch_um"] = validate_node_param("camera", "pixel_pitch_um", px_c)
                        w_mm = round(nx_c * px_c * 1e-3, 3)
                        h_mm = round(ny_c * px_c * 1e-3, 3)
                        if 0.5 <= w_mm <= 50.0:
                            n["params"]["sensor_width_mm"] = w_mm
                        if 0.5 <= h_mm <= 50.0:
                            n["params"]["sensor_height_mm"] = h_mm

            self._recompute_locked()
            self._bump_revision_locked(f"load_calibration_npz:{Path(path).name}")
            return {
                "calibration": cal.to_summary_dict(),
                "snapshot": self._snapshot_locked(),
            }

    def capture_hardware_frame(
        self,
        grid_size: int = 80,
        seed: int = 42,
        view_mode: str = "auto_roi",
        custom_fov_mm: float | None = None,
        roi_cx_mm: float = 0.0,
        roi_cy_mm: float = 0.0,
        physics_engine: str = "gaussian",
        target_node_id: str | None = None,
        woi_rect_mm: tuple[float, float, float, float] | None = None,
        downsample: int = 1,
        include_overview: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            assembly, _ = _solve_or_freeze_assembly(self._project)
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            mode = (
                view_mode
                if view_mode in ("auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi")
                else "auto_roi"
            )
            eng = "diffraction" if physics_engine == "diffraction" else "gaussian"
            res = self._hardware.capture_frame(
                assembly,
                error_specs,
                grid_size=grid_size,
                seed=seed,
                view_mode=mode,  # type: ignore[arg-type]
                custom_fov_mm=custom_fov_mm,
                roi_center_mm=(roi_cx_mm, roi_cy_mm),
                physics_engine=eng,  # type: ignore[arg-type]
                target_node_id=target_node_id,
                woi_rect_mm=woi_rect_mm,
                downsample=downsample,
                include_overview=include_overview,
                return_raw_array=True,
            )
            raw_arr = res.pop("_raw_adu", None)
            if raw_arr is not None and res.get("has_beam"):
                fid = uuid.uuid4().hex[:10]
                bit_d = int(res["sensor"]["bit_depth"])
                if len(self._camera_frame_cache) >= 4:
                    oldest = next(iter(self._camera_frame_cache))
                    self._camera_frame_cache.pop(oldest, None)
                self._camera_frame_cache[fid] = (raw_arr, bit_d)
                res["frame_id"] = fid
                res["raw_url"] = f"/api/v1/session/camera-sim/raw/{fid}"
                res["png_url"] = f"/api/v1/session/camera-sim/frame/{fid}.png"
            res["provenance"] = {
                "project_id": self._project_id,
                "revision": self._revision,
                "workflow_stage": _normalize_workflow_stage(self._project.get("workflow_stage", "design")),
                "slm_phase_revision": self._hardware.slm_phase_revision,
            }
            return res

    def get_active_slm_pattern(
        self,
        node_id: str,
        nx: int = 128,
        ny: int = 128,
        *,
        native: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            slm = self.get_slm(node_id)
            node = next((n for n in self._project["nodes"] if n["id"] == node_id), None)
            if node is None:
                raise KeyError(f"Unknown SLM node_id '{node_id}'.")
            if native:
                p = node.get("params", {})
                nx = max(32, min(4096, int(round(float(p.get("res_x", 512.0))))))
                ny = max(32, min(4096, int(round(float(p.get("res_y", 512.0))))))
            include_lists = (nx * ny) <= 262144
            synth = slm.synthesize(
                nx=nx,
                ny=ny,
                base_correction_rad=self._hardware.get_slm_base_correction(node_id),
                v_2pi=self._hardware.get_slm_v_2pi(node_id),
                include_arrays=include_lists,
                return_numpy=True,
            )
            q_arr = np.asarray(synth.pop("_quantized_levels"), dtype=np.uint8)
            synth.pop("_wrapped_rad", None)
            synth.pop("_unwrapped_rad", None)
            synth["quantized_u8_b64"] = base64.b64encode(q_arr.tobytes(order="C")).decode("ascii")
            synth["slm_phase_revision"] = self._hardware.slm_phase_revision
            synth["png_url"] = f"/api/v1/session/slm/{node_id}/export.png"
            synth["bmp_url"] = f"/api/v1/session/slm/{node_id}/export.bmp"
            return synth

    def post_human_escalation(
        self,
        title: str,
        reason: str,
        node_id: str | None = None,
        knob_instruction: str = "",
        severity: str = "critical",
    ) -> dict[str, Any]:
        clean_title = title.strip()
        clean_reason = reason.strip()
        if not clean_title or not clean_reason:
            raise ValueError("Escalation title and reason cannot be empty.")
        sev = severity if severity in ("critical", "warning", "info") else "critical"
        with self._lock:
            self._human_escalation = {
                "title": clean_title,
                "reason": clean_reason,
                "node_id": node_id,
                "knob_instruction": knob_instruction.strip(),
                "severity": sev,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._bump_revision_locked("post_human_escalation")
            return self._snapshot_locked()

    def clear_human_escalation(self) -> dict[str, Any]:
        with self._lock:
            self._human_escalation = None
            self._bump_revision_locked("clear_human_escalation")
            return self._snapshot_locked()

    def calibrate_as_built_from_probes(
        self,
        slm_node_id: str | None = None,
        camera_node_id: str | None = None,
        infer_node_id: str | None = None,
        probe_tilt_mrad: float = 1.5,
        probe_defocus_diopter: float = 0.0015,
        commit: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self._hardware.mode == "external_stream":
                raise RuntimeError(
                    "Automatic 5-frame probe sweep requires synchronous SLM->Camera trigger; "
                    "in external_stream mode, step SLM probes externally or run in virtual_rig/twin_sim mode."
                )
            assembly, _ = _solve_or_freeze_assembly(self._project)
            all_segments = assembly.trace_optical_axis()
            if not all_segments:
                raise ValueError("Optical bench has no active beam path.")
            reached = {s.to_node_id for s in all_segments}
            if camera_node_id is not None:
                if camera_node_id not in assembly.nodes:
                    raise KeyError(f"Unknown camera_node_id '{camera_node_id}'.")
                if camera_node_id not in reached:
                    raise ValueError(f"Camera '{camera_node_id}' is not reached by optical beam.")
                cam_id = camera_node_id
            else:
                cam_seg = next(
                    (s for s in all_segments if assembly.nodes[s.to_node_id].kind == "camera"),
                    None,
                )
                cam_id = cam_seg.to_node_id if cam_seg is not None else all_segments[-1].to_node_id

            chain = _extract_branch_chain(all_segments, target_node_id=cam_id)
            chain_ids = [s.to_node_id for s in chain]

            if slm_node_id is not None:
                if slm_node_id not in assembly.nodes:
                    raise KeyError(f"Unknown slm_node_id '{slm_node_id}'.")
                if assembly.nodes[slm_node_id].kind != "slm":
                    raise ValueError(f"Node '{slm_node_id}' is not an SLM.")
                if slm_node_id not in chain_ids:
                    raise ValueError(f"SLM '{slm_node_id}' is not in path to '{cam_id}'.")
                sid = slm_node_id
            else:
                sid_cand = next((nid for nid in chain_ids if assembly.nodes[nid].kind == "slm"), None)
                if sid_cand is None:
                    raise ValueError("No SLM found in active optical path.")
                sid = sid_cand

            slm_pos = chain_ids.index(sid)
            if infer_node_id is not None:
                if infer_node_id not in assembly.nodes:
                    raise KeyError(f"Unknown infer_node_id '{infer_node_id}'.")
                infer_id = infer_node_id
            else:
                downstream_lens = next(
                    (nid for nid in chain_ids[slm_pos + 1 :] if assembly.nodes[nid].kind in LENS_KINDS),
                    None,
                )
                infer_id = downstream_lens if downstream_lens is not None else sid

            current_error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }

            defocus_f = (
                1.0 / probe_defocus_diopter
                if abs(probe_defocus_diopter) >= 1e-6
                else 1e6
            )
            probe_defs: list[list[dict[str, Any]]] = [
                [],
                [make_phase_layer("grating", {"tx_mrad": float(probe_tilt_mrad), "ty_mrad": 0.0}, layer_id="_probe_tx_p")],
                [make_phase_layer("grating", {"tx_mrad": -float(probe_tilt_mrad), "ty_mrad": 0.0}, layer_id="_probe_tx_m")],
                [make_phase_layer("grating", {"tx_mrad": 0.0, "ty_mrad": float(probe_tilt_mrad)}, layer_id="_probe_ty_p")],
                [make_phase_layer("lens", {"focal_length_mm": float(defocus_f)}, layer_id="_probe_defocus")],
            ]

            probe_assemblies: list[OpticalBenchAssembly] = []
            measured_vec_list: list[np.ndarray] = []
            orig_slm_layers = copy.deepcopy(assembly.nodes[sid].meta.get("phase_layers", []))
            for idx, extra_layers in enumerate(probe_defs):
                p_asm = copy.deepcopy(assembly)
                p_asm.nodes[sid].meta["phase_layers"] = orig_slm_layers + extra_layers
                probe_assemblies.append(p_asm)
                frame = self._hardware.capture_frame(
                    p_asm,
                    current_error_specs,
                    grid_size=96,
                    seed=42 + idx,
                    view_mode="auto_roi",
                    physics_engine="gaussian",
                    target_node_id=cam_id,
                )
                if not frame.get("has_beam"):
                    raise RuntimeError(f"Hardware frame capture failed during probe #{idx + 1}.")
                m = frame["measured"]
                measured_vec_list.append(
                    np.array(
                        [float(m["cx_mm"]), float(m["cy_mm"]), float(m["wx_mm"]), float(m["wy_mm"])],
                        dtype=np.float64,
                    )
                )

            m0, m_txp, m_txm, m_typ, _ = measured_vec_list
            j_col0 = (m_txp[:2] - m_txm[:2]) / (2.0 * max(abs(probe_tilt_mrad), 1e-6))
            j_col1 = (m_typ[:2] - m0[:2]) / max(abs(probe_tilt_mrad), 1e-6)
            empirical_jac = [
                [round(float(j_col0[0]), 5), round(float(j_col1[0]), 5)],
                [round(float(j_col0[1]), 5), round(float(j_col1[1]), 5)],
            ]

            is_slm_fallback = assembly.nodes[infer_id].kind == "slm"
            init_err = current_error_specs[infer_id]

            def _centroid_rms(specs_map: dict[str, dict[str, float]]) -> float:
                sq_errs: list[float] = []
                for p_asm, mv in zip(probe_assemblies, measured_vec_list):
                    tr = _trace_perturbed_trial(
                        p_asm,
                        specs_map,
                        sample_points_per_segment=4,
                        target_node_id=cam_id,
                    )
                    sq_errs.append((tr.target_cx_mm - mv[0]) ** 2 + (tr.target_cy_mm - mv[1]) ** 2)
                return math.sqrt(sum(sq_errs) / max(len(sq_errs), 1))

            residual_before = _centroid_rms(current_error_specs)

            if is_slm_fallback:
                x0 = np.array(
                    [
                        init_err["dx_mm"],
                        init_err["dy_mm"],
                        init_err["tilt_x_mrad"],
                        init_err["tilt_y_mrad"],
                    ],
                    dtype=np.float64,
                )
                lb = np.array([-5.0, -5.0, -25.0, -25.0], dtype=np.float64)
                ub = np.array([5.0, 5.0, 25.0, 25.0], dtype=np.float64)

                def _res_fn(vec: np.ndarray) -> np.ndarray:
                    trial = copy.deepcopy(current_error_specs)
                    trial[infer_id]["dx_mm"] = float(vec[0])
                    trial[infer_id]["dy_mm"] = float(vec[1])
                    trial[infer_id]["tilt_x_mrad"] = float(vec[2])
                    trial[infer_id]["tilt_y_mrad"] = float(vec[3])
                    res_parts: list[float] = []
                    for p_asm, mv in zip(probe_assemblies, measured_vec_list):
                        tr = _trace_perturbed_trial(
                            p_asm, trial, sample_points_per_segment=4, target_node_id=cam_id
                        )
                        res_parts.extend(
                            [
                                tr.target_cx_mm - mv[0],
                                tr.target_cy_mm - mv[1],
                                0.5 * (tr.target_wx_mm - mv[2]),
                                0.5 * (tr.target_wy_mm - mv[3]),
                            ]
                        )
                    return np.asarray(res_parts, dtype=np.float64)

                opt = least_squares(_res_fn, np.clip(x0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), xtol=1e-6, ftol=1e-6)
                inferred_offset = {
                    "dx_mm": round(float(opt.x[0]), 5),
                    "dy_mm": round(float(opt.x[1]), 5),
                    "tilt_x_mrad": round(float(opt.x[2]), 5),
                    "tilt_y_mrad": round(float(opt.x[3]), 5),
                }
            else:
                x0 = np.array(
                    [init_err["dx_mm"], init_err["dy_mm"], init_err["dz_mm"]],
                    dtype=np.float64,
                )
                lb = np.array([-5.0, -5.0, -30.0], dtype=np.float64)
                ub = np.array([5.0, 5.0, 30.0], dtype=np.float64)

                def _res_fn(vec: np.ndarray) -> np.ndarray:
                    trial = copy.deepcopy(current_error_specs)
                    trial[infer_id]["dx_mm"] = float(vec[0])
                    trial[infer_id]["dy_mm"] = float(vec[1])
                    trial[infer_id]["dz_mm"] = float(vec[2])
                    res_parts: list[float] = []
                    for p_asm, mv in zip(probe_assemblies, measured_vec_list):
                        tr = _trace_perturbed_trial(
                            p_asm, trial, sample_points_per_segment=4, target_node_id=cam_id
                        )
                        res_parts.extend(
                            [
                                tr.target_cx_mm - mv[0],
                                tr.target_cy_mm - mv[1],
                                0.5 * (tr.target_wx_mm - mv[2]),
                                0.5 * (tr.target_wy_mm - mv[3]),
                            ]
                        )
                    return np.asarray(res_parts, dtype=np.float64)

                opt = least_squares(_res_fn, np.clip(x0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), xtol=1e-6, ftol=1e-6)
                inferred_offset = {
                    "dx_mm": round(float(opt.x[0]), 5),
                    "dy_mm": round(float(opt.x[1]), 5),
                    "dz_mm": round(float(opt.x[2]), 5),
                }

            fitted_specs = copy.deepcopy(current_error_specs)
            fitted_specs[infer_id].update(inferred_offset)
            residual_after = _centroid_rms(fitted_specs)

            if commit:
                def mutator(draft: dict[str, Any]) -> None:
                    node = next((n for n in draft["nodes"] if n["id"] == infer_id), None)
                    if node is None:
                        raise KeyError(f"Unknown node_id '{infer_id}'.")
                    merged = normalize_error_spec(node.get("error_spec"))
                    merged.update(inferred_offset)
                    node["error_spec"] = normalize_error_spec(merged)

                snapshot = self._apply_mutation(f"calibrate_as_built:{infer_id}", mutator)
            else:
                snapshot = self._snapshot_locked()

            return {
                "slm_node_id": sid,
                "camera_node_id": cam_id,
                "infer_node_id": infer_id,
                "inferred_offset": inferred_offset,
                "empirical_jacobian_mm_per_mrad": empirical_jac,
                "residual_before_mm": round(residual_before, 5),
                "residual_after_mm": round(residual_after, 5),
                "committed": bool(commit),
                "snapshot": snapshot,
            }

    def synthesize_slm_for_target(
        self,
        target_spec: dict[str, Any],
        slm_node_id: str | None = None,
        camera_node_id: str | None = None,
        steps: int = 45,
        lr: float = 0.32,
        grid_size: int = 96,
        commit: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            nx = max(32, min(256, int(grid_size)))
            assembly, _ = _solve_or_freeze_assembly(self._project)
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }

            # First check nominal trace without SLM layers to detect large chief-ray decenter in scaled_frft
            clean_asm = copy.deepcopy(assembly)
            for n in clean_asm.nodes.values():
                if n.kind == "slm":
                    n.meta["phase_layers"] = []
            compiled = compile_bench_wavefront(
                clean_asm,
                error_specs=error_specs,
                nx=nx,
                target_node_id=camera_node_id,
                include_slm_layers=False,
            )
            if not compiled.slm_node_ids:
                raise ValueError("Optical bench has no SLM in its traced path.")
            sid = slm_node_id or compiled.slm_node_ids[0]
            if sid not in compiled.slm_node_ids:
                raise KeyError(f"SLM '{sid}' is not in active optical path ({compiled.slm_node_ids}).")

            with torch.no_grad():
                _ = compiled.forward(deterministic_camera=True)

            tr_err = _trace_perturbed_trial(
                clean_asm,
                error_specs,
                sample_points_per_segment=4,
                target_node_id=compiled.target_node_id,
            )
            nom_spot_mm = 0.5 * (tr_err.target_wx_mm + tr_err.target_wy_mm)

            carrier_layer: dict[str, Any] | None = None
            if compiled.propagation_mode == "scaled_frft":
                # In scaled_frft, center chief ray via closed-form carrier grating if decentered
                tr_nom = _trace_perturbed_trial(
                    clean_asm,
                    {},
                    sample_points_per_segment=4,
                    target_node_id=compiled.target_node_id,
                )
                dx_tgt = tr_err.target_cx_mm - tr_nom.target_cx_mm
                dy_tgt = tr_err.target_cy_mm - tr_nom.target_cy_mm
                out_fov_mm = compiled.last_output_dx_mm * nx
                if math.hypot(dx_tgt, dy_tgt) > 0.25 * max(out_fov_mm, 1e-4):
                    d_th = 0.5
                    slm_n = clean_asm.nodes[sid]
                    slm_n.meta["phase_layers"] = [make_phase_layer("grating", {"tx_mrad": d_th, "ty_mrad": 0.0})]
                    tr_x = _trace_perturbed_trial(clean_asm, error_specs, sample_points_per_segment=4, target_node_id=compiled.target_node_id)
                    slm_n.meta["phase_layers"] = [make_phase_layer("grating", {"tx_mrad": 0.0, "ty_mrad": d_th})]
                    tr_y = _trace_perturbed_trial(clean_asm, error_specs, sample_points_per_segment=4, target_node_id=compiled.target_node_id)
                    M = np.array(
                        [
                            [(tr_x.target_cx_mm - tr_err.target_cx_mm) / d_th, (tr_y.target_cx_mm - tr_err.target_cx_mm) / d_th],
                            [(tr_x.target_cy_mm - tr_err.target_cy_mm) / d_th, (tr_y.target_cy_mm - tr_err.target_cy_mm) / d_th],
                        ],
                        dtype=np.float64,
                    )
                    d_ang = -np.linalg.pinv(M, rcond=1e-4) @ np.array([dx_tgt, dy_tgt], dtype=np.float64)
                    carrier_layer = make_phase_layer(
                        "grating",
                        {"tx_mrad": round(float(d_ang[0]), 4), "ty_mrad": round(float(d_ang[1]), 4)},
                        layer_id="synthesized_carrier_grating",
                    )
                    slm_n.meta["phase_layers"] = [carrier_layer]
                    compiled = compile_bench_wavefront(
                        clean_asm,
                        error_specs=error_specs,
                        nx=nx,
                        target_node_id=camera_node_id,
                        include_slm_layers=True,
                    )
                    with torch.no_grad():
                        _ = compiled.forward(deterministic_camera=True)

            if compiled.propagation_mode == "scaled_frft":
                target_grid = WavefieldGrid(
                    nx=compiled.grid.nx,
                    ny=compiled.grid.ny,
                    dx_um=max(compiled.last_output_dx_mm * 1000.0, 0.2),
                    wavelength_nm=compiled.grid.wavelength_nm,
                    device=compiled.grid.device,
                    dtype=compiled.grid.dtype,
                )
            else:
                target_grid = compiled.grid

            target_tensor = build_target_intensity_tensor(
                target_grid, target_spec, nominal_spot_mm=nom_spot_mm
            )
            opt_res = optimize_slm_to_target(
                compiled,
                slm_node_id=sid,
                target_intensity=target_tensor,
                steps=steps,
                lr=lr,
            )

            # Compute target-region uniformity CV where applicable
            kind = str(target_spec.get("kind", "diffraction_limited_spot"))
            uniformity_cv: float | None = None
            final_int = opt_res.final_intensity
            X_np = target_grid.X.T.detach().cpu().numpy()
            Y_np = target_grid.Y.T.detach().cpu().numpy()
            cx_t = float(target_spec.get("center_x_mm", 0.0))
            cy_t = float(target_spec.get("center_y_mm", 0.0))
            w_eff = max(float(nom_spot_mm), 1.8 * target_grid.dx_um * 1e-3)
            if kind == "spot_array":
                rows = max(1, min(16, int(target_spec.get("rows", 3))))
                cols = max(1, min(16, int(target_spec.get("cols", 3))))
                default_pitch = max(0.08, 4.5 * w_eff)
                span_n = max(rows - 1, cols - 1, 1)
                if target_grid.Lx_mm < 2.2 * span_n * default_pitch:
                    default_pitch = min(default_pitch, (0.32 * target_grid.Lx_mm) / span_n)
                pitch_mm = max(float(target_spec.get("pitch_mm", default_pitch)), 1e-4)
                peaks: list[float] = []
                r_search = max(0.35 * pitch_mm, 1.5 * target_grid.dx_mm)
                for r_idx in range(rows):
                    yi = cy_t + (r_idx - 0.5 * (rows - 1)) * pitch_mm
                    for c_idx in range(cols):
                        xj = cx_t + (c_idx - 0.5 * (cols - 1)) * pitch_mm
                        mask = ((X_np - xj) ** 2 + (Y_np - yi) ** 2) <= r_search ** 2
                        if np.any(mask):
                            peaks.append(float(np.max(final_int[mask])))
                if len(peaks) >= 2 and np.mean(peaks) > 1e-12:
                    uniformity_cv = float(np.std(peaks) / np.mean(peaks))
            elif kind == "top_hat":
                default_r = max(0.08, 3.5 * w_eff)
                if target_grid.Lx_mm < 2.5 * default_r:
                    default_r = min(default_r, 0.32 * target_grid.Lx_mm)
                rad = max(float(target_spec.get("radius_mm", default_r)), 1e-4)
                mask = ((X_np - cx_t) ** 2 + (Y_np - cy_t) ** 2) <= (0.7 * rad) ** 2
                if np.any(mask):
                    vals = final_int[mask]
                    if np.mean(vals) > 1e-12:
                        uniformity_cv = float(np.std(vals) / np.mean(vals))

            if commit:
                if carrier_layer is not None:
                    self.set_slm_layers(sid, [carrier_layer], action_label=f"synthesize_carrier:{sid}")
                    self.get_slm(sid).set_phase(
                        opt_res.optimized_phase_rad,
                        wrap=False,
                        layer_id="synthesized_target",
                        replace=False,
                        label=f"synthesize:{kind}",
                    )
                else:
                    self.get_slm(sid).set_phase(
                        opt_res.optimized_phase_rad,
                        wrap=False,
                        layer_id="synthesized_target",
                        replace=True,
                        label=f"synthesize:{kind}",
                    )

            verif = self.capture_hardware_frame(
                target_node_id=compiled.target_node_id,
                physics_engine="diffraction",
                grid_size=nx,
            )

            return {
                "slm_node_id": sid,
                "target_node_id": compiled.target_node_id,
                "target_spec": copy.deepcopy(target_spec),
                "initial_strehl": round(float(opt_res.initial_strehl), 5),
                "final_strehl": round(float(opt_res.final_strehl), 5),
                "target_pcc": round(float(opt_res.target_pcc), 5),
                "uniformity_cv": round(uniformity_cv, 5) if uniformity_cv is not None else None,
                "verification_measured": verif.get("measured"),
                "snapshot": self.get_snapshot(),
            }

    # ------------------------------------------------------------------
    # Harness-Agnostic Facility Primitives: Digest, Diff, Transaction IR, Selftest
    # ------------------------------------------------------------------

    def _build_digest_locked(self, target_node_id: str | None = None) -> dict[str, Any]:
        return build_session_digest(
            project_id=self._project_id,
            revision=self._revision,
            last_action=self._last_action,
            storage_dir=str(self._storage_dir),
            project=self._project,
            solve_report=self._solve_report,
            segments=self._segments,
            escaped_rays=self._escaped_rays,
            gaussian_result=self._gaussian_result,
            triage_report=self._triage_report,
            hardware_status=self._hardware.get_status(),
            human_escalation=self._human_escalation,
            target_node_id=target_node_id,
        )

    def get_digest(self, target_node_id: str | None = None) -> dict[str, Any]:
        """Return a compact stage-aware digest of the shared optical bench."""
        with self._lock:
            return self._build_digest_locked(target_node_id=target_node_id)

    def get_diff(self, since_revision: int) -> dict[str, Any]:
        """Return a semantic diff from ``since_revision`` to the current session revision."""
        with self._lock:
            curr_entry = self._revision_log[-1]
            if since_revision >= self._revision:
                return compute_project_diff(curr_entry, curr_entry, [], truncated=False)

            base_idx = next(
                (i for i, item in enumerate(self._revision_log) if item["revision"] == since_revision),
                None,
            )
            truncated = False
            if base_idx is None:
                base_idx = 0
                truncated = True
            base_entry = self._revision_log[base_idx]
            actions = [
                {
                    "revision": item["revision"],
                    "action": item["action"],
                    "timestamp": item["timestamp"],
                }
                for item in self._revision_log[base_idx + 1 :]
            ]
            return compute_project_diff(base_entry, curr_entry, actions, truncated=truncated)

    def apply_transaction(
        self,
        ops: list[dict[str, Any]],
        *,
        dry_run: bool = False,
        expected_revision: int | None = None,
        expected_project_id: str | None = None,
        action_label: str | None = None,
        include_snapshot: bool = False,
    ) -> dict[str, Any]:
        """Atomically validate and (unless ``dry_run=True``) apply a batch of typed Bench IR operations."""
        if not isinstance(ops, list):
            raise TransactionOpError(
                op_index=0, op="<batch>", code="invalid_payload", detail="'ops' must be a list of operations."
            )
        with self._lock:
            if expected_project_id is not None and expected_project_id != self._project_id:
                raise RevisionConflictError(
                    expected_revision=expected_revision if expected_revision is not None else self._revision,
                    current_revision=self._revision,
                    project_id=self._project_id,
                    expected_project_id=expected_project_id,
                )
            if expected_revision is not None and int(expected_revision) != self._revision:
                raise RevisionConflictError(
                    expected_revision=int(expected_revision),
                    current_revision=self._revision,
                    project_id=self._project_id,
                )

            base_rev = self._revision
            draft = copy.deepcopy(self._project)
            slm_touched = apply_ir_ops_to_draft(
                draft,
                ops,
                registry_by_kind=REGISTRY_BY_KIND,
                valid_workflow_stages=VALID_WORKFLOW_STAGES,
                frozen_stage_error=_FROZEN_STAGE_ERROR,
                default_error_spec=DEFAULT_ERROR_SPEC,
                normalize_workflow_stage_fn=_normalize_workflow_stage,
                validate_node_param_fn=validate_node_param,
                normalize_error_spec_fn=normalize_error_spec,
                normalize_constraint_fn=normalize_constraint_dict,
                build_assembly_fn=build_assembly_from_dicts,
                plan_alignment_fn=plan_alignment,
                analyze_triage_fn=analyze_alignment_triage,
                make_phase_layer_fn=make_phase_layer,
            )

            # Evaluate draft physics & geometry before committing (or return directly in dry_run)
            assembly, solve_dict = _solve_or_freeze_assembly(draft)
            if not solve_dict["geometry_frozen"]:
                solved_poses = solve_dict["poses"]
                for n in draft["nodes"]:
                    if n["id"] in solved_poses:
                        n["pose"] = solved_poses[n["id"]]

            base_entry = {
                "revision": base_rev,
                "project_id": self._project_id,
                "project": self._project,
                "human_escalation": self._human_escalation,
            }
            draft_entry = {
                "revision": base_rev if dry_run else base_rev + 1,
                "project_id": self._project_id,
                "project": draft,
                "human_escalation": self._human_escalation,
            }
            tx_diff = compute_project_diff(base_entry, draft_entry, [], truncated=False)

            if dry_run:
                has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
                escaped_objs: list[EscapedRay] = []
                seg_objs = assembly.trace_optical_axis(escaped_rays=escaped_objs) if has_laser else []
                segs = [s.to_dict() for s in seg_objs]
                esc = display_escaped_rays(escaped_objs, draft["bench"])
                error_specs = {
                    n["id"]: normalize_error_spec(n.get("error_spec"))
                    for n in draft["nodes"]
                }
                gauss_dict = (
                    propagate_gaussian_workbench(assembly, sample_points_per_segment=12).to_dict()
                    if seg_objs
                    else None
                )
                triage_dict = analyze_alignment_triage(assembly, error_specs if seg_objs else {})
                digest = build_session_digest(
                    project_id=self._project_id,
                    revision=base_rev,
                    last_action="dry_run",
                    storage_dir=str(self._storage_dir),
                    project=draft,
                    solve_report=solve_dict,
                    segments=segs,
                    escaped_rays=esc,
                    gaussian_result=gauss_dict,
                    triage_report=triage_dict,
                    hardware_status=self._hardware.get_status(),
                    human_escalation=self._human_escalation,
                )
                return {
                    "applied": False,
                    "dry_run": True,
                    "ops_count": len(ops),
                    "base_revision": base_rev,
                    "revision": base_rev,
                    "diff": tx_diff,
                    "digest": digest,
                }

            label = action_label or f"apply_tx:{len(ops)}"

            def _commit_mutator(target_draft: dict[str, Any]) -> None:
                target_draft.clear()
                target_draft.update(copy.deepcopy(draft))

            snap = self._apply_mutation(label, _commit_mutator, record_history=True)
            if slm_touched:
                self._hardware.bump_slm_revision()
                snap["hardware_status"] = self._hardware.get_status()

            out: dict[str, Any] = {
                "applied": True,
                "dry_run": False,
                "ops_count": len(ops),
                "base_revision": base_rev,
                "revision": self._revision,
                "diff": tx_diff,
                "digest": self._build_digest_locked(),
            }
            if include_snapshot:
                out["snapshot"] = snap
            return out

    def run_hardware_selftest(
        self,
        *,
        slm_driver_spec: str | None = None,
        camera_driver_spec: str | None = None,
        slm_driver_kwargs: dict[str, Any] | None = None,
        camera_driver_kwargs: dict[str, Any] | None = None,
        live_smoke: bool = False,
        smoke_tilt_mrad: float = 2.0,
        smoke_roi_px: tuple[int, int, int, int] | list[int] | None = None,
    ) -> dict[str, Any]:
        """Run executable hardware contract checks against driver specs or active local_driver adapters."""
        roi_tuple = (
            (int(smoke_roi_px[0]), int(smoke_roi_px[1]), int(smoke_roi_px[2]), int(smoke_roi_px[3]))
            if smoke_roi_px is not None and len(smoke_roi_px) == 4
            else None
        )
        if slm_driver_spec or camera_driver_spec:
            return selftest_from_specs(
                slm_spec=slm_driver_spec,
                camera_spec=camera_driver_spec,
                slm_kwargs=slm_driver_kwargs,
                camera_kwargs=camera_driver_kwargs,
                live_smoke=live_smoke,
                smoke_tilt_mrad=smoke_tilt_mrad,
                smoke_roi_px=roi_tuple,
            )
        with self._lock:
            slm_ad = self._hardware.get_slm_adapter()
            cam_ad = self._hardware.get_camera_adapter()
            if slm_ad is None and cam_ad is None:
                raise RuntimeError(
                    "No local hardware driver attached; pass slm_driver_spec/camera_driver_spec "
                    "or configure local_driver mode first."
                )
            return run_hardware_selftest(
                slm=slm_ad,
                camera=cam_ad,
                live_smoke=live_smoke,
                smoke_tilt_mrad=smoke_tilt_mrad,
                smoke_roi_px=roi_tuple,
            )

    # ------------------------------------------------------------------
    # Pluggable Read-Only Evaluator Toolbox (`C_toolbox`, T1-T4)
    # ------------------------------------------------------------------

    @property
    def eval_dir(self) -> Path:
        return resolve_eval_dir(self._storage_dir)

    def _build_eval_context_locked(self) -> EvalContext:
        proj_copy = copy.deepcopy(self._project)
        hw_status = copy.deepcopy(self._hardware.get_status())
        provenance = {
            "project_id": self._project_id,
            "revision": self._revision,
            "workflow_stage": _normalize_workflow_stage(proj_copy.get("workflow_stage", "design")),
            "slm_phase_revision": hw_status.get("slm_phase_revision", 1),
        }
        return EvalContext(
            project=proj_copy,
            solve_report=copy.deepcopy(self._solve_report or {}),
            segments=copy.deepcopy(self._segments),
            escaped_rays=copy.deepcopy(self._escaped_rays),
            gaussian_result=copy.deepcopy(self._gaussian_result),
            triage_report=copy.deepcopy(self._triage_report),
            hardware_status=hw_status,
            human_escalation=copy.deepcopy(self._human_escalation),
            provenance=provenance,
        )

    def list_evaluators(self) -> dict[str, Any]:
        ed = self.eval_dir
        return {"eval_dir": str(ed), "evaluators": list_toolbox_evaluators(eval_dir=ed)}

    def run_evaluator(
        self,
        evaluator_spec: str,
        *,
        params: dict[str, Any] | None = None,
        as_gate: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            ctx = self._build_eval_context_locked()
            ed = self.eval_dir
        ev, source = load_evaluator(evaluator_spec, eval_dir=ed)
        return execute_evaluator(ev, ctx, params=params, source=source, as_gate=as_gate)

    def selftest_evaluator(
        self,
        evaluator_spec: str,
        *,
        require_selftest: bool = False,
    ) -> dict[str, Any]:
        return run_evaluator_selftest(evaluator_spec, eval_dir=self.eval_dir, require_selftest=require_selftest)

    def register_evaluator(self, *, source_code: str, overwrite: bool = False) -> dict[str, Any]:
        return register_evaluator_source(source_code=source_code, eval_dir=self.eval_dir, overwrite=overwrite)

    def unregister_evaluator(self, name: str) -> dict[str, Any]:
        return unregister_toolbox_evaluator(name, eval_dir=self.eval_dir)
