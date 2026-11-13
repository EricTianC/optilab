"""Shared collaborative project session, atomic mutations, Undo/Redo stack, and Agent merit/sensitivity."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
from typing import Any
import uuid

from optilab.cad.constraints import (
    AxialDistanceConstraint,
    CoaxialConstraint,
    InstrumentNode,
    MirrorReflectionConstraint,
    OpticalBenchAssembly,
    TablePlaneConstraint,
    make_camera,
    make_laser_source,
    make_mirror,
    make_slm,
    make_thin_lens,
)
from optilab.sim.tolerance import (
    DEFAULT_ERROR_SPEC,
    analyze_workbench_tolerance,
    normalize_error_spec,
)
from optilab.sim.camera_sim import simulate_camera_capture
from optilab.core.se3 import Pose6D
from optilab.sim.gaussian import propagate_gaussian_workbench


COMPONENT_REGISTRY: list[dict[str, Any]] = [
    {
        "kind": "laser",
        "label": "激光器 (Laser)",
        "short_tag": "LASER",
        "category": "Sources",
        "ports": [{"name": "out", "local_position": [0, 0, 0], "local_direction": [1, 0, 0]}],
        "default_params": {"wavelength_nm": 632.8, "waist_radius_mm": 0.5, "m2": 1.0},
        "param_fields": [
            {"key": "wavelength_nm", "label": "波长 λ", "unit": "nm", "step": 10.0, "min": 200.0, "max": 2000.0, "disallow_zero": True},
            {"key": "waist_radius_mm", "label": "束腰 w₀", "unit": "mm", "step": 0.05, "min": 0.05, "max": 10.0, "disallow_zero": True},
            {"key": "m2", "label": "光束质量 M²", "unit": "", "step": 0.05, "min": 1.0, "max": 5.0, "disallow_zero": True},
        ],
        "footprint_mm": {"length": 46.0, "width": 24.0},
    },
    {
        "kind": "lens",
        "label": "薄透镜 (Thin Lens)",
        "short_tag": "LENS",
        "category": "Refractive",
        "ports": [
            {"name": "in", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]},
            {"name": "out", "local_position": [0, 0, 0], "local_direction": [1, 0, 0]},
        ],
        "default_params": {"focal_length_mm": 100.0, "aperture_radius_mm": 12.7},
        "param_fields": [
            {"key": "focal_length_mm", "label": "焦距 f", "unit": "mm", "step": 10.0, "min": -1000.0, "max": 2000.0, "disallow_zero": True},
            {"key": "aperture_radius_mm", "label": "通光半径", "unit": "mm", "step": 1.0, "min": 2.0, "max": 50.0, "disallow_zero": True},
        ],
        "footprint_mm": {"length": 8.0, "width": 28.0},
    },
    {
        "kind": "camera",
        "label": "相机 (Camera)",
        "short_tag": "CAM",
        "category": "Detectors",
        "ports": [{"name": "in", "local_position": [0, 0, 0], "local_direction": [-1, 0, 0]}],
        "default_params": {
            "aperture_radius_mm": 5.0,
            "pixel_pitch_um": 3.45,
            "bit_depth": 12.0,
            "exposure_gain": 1.0,
            "read_noise_e": 3.0,
            "full_well_ke": 10.0,
            "binning": 1.0,
        },
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "靶面半径", "unit": "mm", "step": 0.5, "min": 1.0, "max": 25.0, "disallow_zero": True},
            {"key": "pixel_pitch_um", "label": "像元尺寸", "unit": "μm", "step": 0.5, "min": 0.5, "max": 30.0, "disallow_zero": True},
            {"key": "exposure_gain", "label": "曝光增益", "unit": "×", "step": 0.1, "min": 0.01, "max": 20.0, "disallow_zero": True},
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
        "default_params": {"aperture_radius_mm": 12.7},
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "镜面半径", "unit": "mm", "step": 1.0, "min": 2.0, "max": 50.0, "disallow_zero": True},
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
        "default_params": {"aperture_radius_mm": 8.0, "pixel_pitch_um": 8.0},
        "param_fields": [
            {"key": "aperture_radius_mm", "label": "有效半径", "unit": "mm", "step": 0.5, "min": 2.0, "max": 20.0, "disallow_zero": True},
            {"key": "pixel_pitch_um", "label": "像素间距", "unit": "μm", "step": 1.0, "min": 3.0, "max": 40.0, "disallow_zero": True},
        ],
        "footprint_mm": {"length": 12.0, "width": 24.0},
    },
]

REGISTRY_BY_KIND: dict[str, dict[str, Any]] = {item["kind"]: item for item in COMPONENT_REGISTRY}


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
        p = {k: float(v) for k, v in ns.get("params", {}).items()}
        kind = ns["kind"]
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
            )
        elif kind == "lens":
            node = make_thin_lens(
                nid,
                focal_length_mm=p.get("focal_length_mm", 100.0),
                aperture_radius_mm=p.get("aperture_radius_mm", 12.7),
                pose=pose,
                fixed=fixed,
            )
        elif kind == "mirror":
            node = make_mirror(
                nid,
                aperture_radius_mm=p.get("aperture_radius_mm", 12.7),
                roc_mm=p.get("roc_mm", float("inf")),
                pose=pose,
                fixed=fixed,
            )
        elif kind == "slm":
            node = make_slm(
                nid,
                aperture_radius_mm=p.get("aperture_radius_mm", 8.0),
                pixel_pitch_um=p.get("pixel_pitch_um", 8.0),
                pose=pose,
                fixed=fixed,
            )
        elif kind == "camera":
            node = make_camera(
                nid,
                sensor_radius_mm=p.get("aperture_radius_mm", 5.0),
                pixel_pitch_um=p.get("pixel_pitch_um", 3.45),
                pose=pose,
                fixed=fixed,
            )
        else:
            raise ValueError(f"Unsupported instrument kind: {kind}")

        for k, v in p.items():
            validate_node_param(kind, k, v)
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
        self._storage_dir = Path(storage_dir) if storage_dir is not None else Path(".optilab_projects")
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._project_id: str = "laser-lens-camera"
        self._project: dict[str, Any] = make_default_project()
        self._past: list[tuple[str, dict[str, Any]]] = []
        self._future: list[tuple[str, dict[str, Any]]] = []
        self._revision: int = 1
        self._last_action: str = "init"
        self._solve_report: dict[str, Any] | None = None
        self._segments: list[dict[str, Any]] = []
        self._tolerance_report: dict[str, Any] | None = None
        self._camera_preview: dict[str, Any] | None = None
        self._gaussian_result: dict[str, Any] | None = None
        self._recompute_locked()
        self._save_to_disk_locked()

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
        assembly = build_assembly_from_dicts(self._project["nodes"], self._project["constraints"])
        report = assembly.solve_constraints()
        solved_poses = report.to_dict()["poses"]
        for n in self._project["nodes"]:
            if n["id"] in solved_poses:
                n["pose"] = solved_poses[n["id"]]

        has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
        segments = assembly.trace_optical_axis() if has_laser else []
        self._solve_report = report.to_dict()
        self._segments = [s.to_dict() for s in segments]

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
        else:
            self._gaussian_result = None
            self._tolerance_report = None
            self._camera_preview = None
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
            "gaussian_result": copy.deepcopy(self._gaussian_result),
            "tolerance_report": copy.deepcopy(self._tolerance_report),
            "camera_preview": copy.deepcopy(self._camera_preview),
            "bom_items": compute_bom_items(self._project),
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
            self._revision += 1
            self._last_action = action_label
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
            self._revision += 1
            self._last_action = f"new_project:{self._project_id}"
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
                "name": raw.get("name", project_id),
                "bench": raw["bench"],
                "nodes": raw["nodes"],
                "constraints": raw["constraints"],
            }
            self._past.clear()
            self._future.clear()
            self._recompute_locked()
            self._revision += 1
            self._last_action = f"open_project:{project_id}"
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
            self._revision += 1
            self._last_action = f"duplicate_project:{self._project_id}"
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
            self._revision += 1
            self._last_action = f"delete_project:{project_id}"
            return self._snapshot_locked()

    def replace_project(self, project_dict: dict[str, Any], record_history: bool = True, action_label: str = "replace_project") -> dict[str, Any]:
        if "nodes" not in project_dict or "constraints" not in project_dict:
            raise ValueError("Project payload must contain 'nodes' and 'constraints'.")
        def mutator(draft: dict[str, Any]) -> None:
            draft["version"] = project_dict.get("version", "1.0")
            draft["name"] = project_dict.get("name", "未命名光路")
            draft["bench"] = project_dict.get("bench", draft["bench"])
            draft["nodes"] = copy.deepcopy(project_dict["nodes"])
            draft["constraints"] = copy.deepcopy(project_dict["constraints"])
        return self._apply_mutation(action_label, mutator, record_history=record_history)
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
            existing_ids = {n["id"] for n in draft["nodes"]}
            if node_id:
                if node_id in existing_ids:
                    raise ValueError(f"Duplicate node_id '{node_id}'.")
                nid = node_id
            else:
                prefix = "cam" if kind == "camera" else "m" if kind == "mirror" else kind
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

            draft["nodes"].append(
                {
                    "id": nid,
                    "kind": kind,
                    "pose": node_pose,
                    "fixed": bool(fixed),
                    "params": merged_params,
                    "error_spec": dict(DEFAULT_ERROR_SPEC),
                }
            )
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

    def patch_node(
        self,
        node_id: str,
        pose: dict[str, float] | None = None,
        fixed: bool | None = None,
        params: dict[str, float] | None = None,
        error_spec: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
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
                for k, v in params.items():
                    node["params"][k] = validate_node_param(node["kind"], k, float(v))
            if error_spec is not None:
                merged_err = dict(node.get("error_spec") or DEFAULT_ERROR_SPEC)
                merged_err.update(error_spec)
                node["error_spec"] = normalize_error_spec(merged_err)

        return self._apply_mutation(f"patch_node:{node_id}", mutator)
    def remove_node(self, node_id: str) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            if not any(n["id"] == node_id for n in draft["nodes"]):
                raise KeyError(f"Unknown node_id '{node_id}'.")
            draft["nodes"] = [n for n in draft["nodes"] if n["id"] != node_id]
            kept: list[dict[str, Any]] = []
            for c in draft["constraints"]:
                ctype = c["type"]
                if ctype == "table_plane" and c.get("node_id") == node_id:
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
            c_copy = copy.deepcopy(constraint)
            existing_ids = {c["id"] for c in draft["constraints"]}
            if not c_copy.get("id"):
                idx = 1
                while f"c_{idx}" in existing_ids:
                    idx += 1
                c_copy["id"] = f"c_{idx}"
            elif c_copy["id"] in existing_ids:
                raise ValueError(f"Duplicate constraint id '{c_copy['id']}'.")
            c_copy.setdefault("enabled", True)
            draft["constraints"].append(c_copy)

        return self._apply_mutation(f"add_constraint:{constraint.get('type', '')}", mutator)

    def patch_constraint(
        self,
        constraint_id: str,
        enabled: bool | None = None,
        distance_mm: float | None = None,
        bend_angle_deg: float | None = None,
        weight: float | None = None,
    ) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
            c = next((item for item in draft["constraints"] if item["id"] == constraint_id), None)
            if c is None:
                raise KeyError(f"Unknown constraint_id '{constraint_id}'.")
            if enabled is not None:
                c["enabled"] = bool(enabled)
            if distance_mm is not None:
                if c["type"] != "axial_distance":
                    raise ValueError(f"Constraint '{constraint_id}' is not axial_distance.")
                val = float(distance_mm)
                if not math.isfinite(val) or val <= 0.0:
                    raise ValueError("distance_mm must be > 0.")
                c["distance_mm"] = val
            if bend_angle_deg is not None and c["type"] == "mirror_reflection":
                c["bend_angle_deg"] = float(bend_angle_deg)
            if weight is not None:
                c["weight"] = float(weight)

        return self._apply_mutation(f"patch_constraint:{constraint_id}", mutator)

    def remove_constraint(self, constraint_id: str) -> dict[str, Any]:
        def mutator(draft: dict[str, Any]) -> None:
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
            self._revision += 1
            self._last_action = f"undo:{label}"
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
            self._revision += 1
            self._last_action = f"redo:{label}"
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
            w_nom = 0.5 * (target_rep["after"]["wx_mm"] + target_rep["after"]["wy_mm"])
            waist_off_nom = target_rep["after"]["waist_offset_x_mm"]

            def eval_for_project(proj: dict[str, Any]) -> tuple[float, float] | None:
                asm = build_assembly_from_dicts(proj["nodes"], proj["constraints"])
                asm.solve_constraints()
                segs = asm.trace_optical_axis()
                if not segs:
                    return None
                g = propagate_gaussian_workbench(asm, sample_points_per_segment=5).to_dict()
                rep = next((r for r in g["component_reports"] if r["node_id"] == tid), None)
                if rep is None:
                    return None
                return (
                    0.5 * (rep["after"]["wx_mm"] + rep["after"]["wy_mm"]),
                    rep["after"]["waist_offset_x_mm"],
                )

            sensitivities: list[dict[str, Any]] = []
            # Sensitivity to lens focal lengths
            for idx, n in enumerate(self._project["nodes"]):
                if n["kind"] == "lens":
                    f0 = float(n["params"].get("focal_length_mm", 100.0))
                    df = max(1.0, abs(f0) * 0.01)
                    p_plus = copy.deepcopy(self._project)
                    p_plus["nodes"][idx]["params"]["focal_length_mm"] = f0 + df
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
                    "clipping_ratio": target_rep["clipping_ratio"],
                },
                "warnings": self._gaussian_result.get("warnings", []),
                "sensitivities": sensitivities,
            }

    def analyze_tolerance(self, num_trials: int = 200, seed: int = 42) -> dict[str, Any]:
        with self._lock:
            assembly = build_assembly_from_dicts(self._project["nodes"], self._project["constraints"])
            assembly.solve_constraints()
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            return analyze_workbench_tolerance(
                assembly, error_specs, num_trials=num_trials, seed=seed, sample_points_per_segment=12
            )

    def simulate_camera_frame(self, grid_size: int = 80, seed: int = 42) -> dict[str, Any]:
        with self._lock:
            assembly = build_assembly_from_dicts(self._project["nodes"], self._project["constraints"])
            assembly.solve_constraints()
            error_specs = {
                n["id"]: normalize_error_spec(n.get("error_spec"))
                for n in self._project["nodes"]
            }
            return simulate_camera_capture(
                assembly, error_specs, grid_size=grid_size, seed=seed
            )
