"""Pluggable read-only evaluator toolbox (`C_toolbox`) for OptiLab.

Implements Facility Contract v0.1 Section 6 (`T1`-`T4`):
- T1: Strictly read-only isolation (evaluators receive deep-copied snapshots, never mutate session)
- T2: Uniform JSON output envelope with provenance (`project_id`, `revision`, `slm_phase_revision`)
- T3: Explicit trust boundary (`deterministic: bool`, `advisory_only`, non-deterministic gates rejected)
- T4: Self-tested ratchet registry (`selftest` -> `register` -> `list` / `run` / `unregister`)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import Any, Callable
import zlib

import numpy as np

from optilab.devices.contracts import decode_grayscale_bmp


_VALID_EVAL_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_VALID_SEVERITIES = ("info", "warning", "error")


def _canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_finite_json(obj: Any, *, field_name: str) -> Any:
    try:
        json.dumps(obj, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Evaluator output '{field_name}' must be finite JSON-serializable: {exc}") from exc
    return obj


def decode_grayscale_png(raw_bytes: bytes) -> np.ndarray:
    """Decode an 8-bit or 16-bit grayscale (color type 0) PNG without external dependencies."""
    if len(raw_bytes) < 24 or raw_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a valid PNG file.")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []
    while pos + 8 <= len(raw_bytes):
        length, ctype = struct.unpack(">I4s", raw_bytes[pos : pos + 8])
        pos += 8
        chunk = raw_bytes[pos : pos + length]
        pos += length + 4  # skip CRC
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if comp != 0 or filt != 0 or interlace != 0:
                raise ValueError("Unsupported interlaced or non-standard PNG encoding.")
            if color_type != 0 or bit_depth not in (8, 16):
                raise ValueError(
                    f"Only 8-bit/16-bit grayscale PNG is supported (got color_type={color_type}, bit_depth={bit_depth})."
                )
        elif ctype == b"IDAT":
            idat_chunks.append(chunk)
        elif ctype == b"IEND":
            break
    if width <= 0 or height <= 0 or not idat_chunks:
        raise ValueError("Malformed PNG: missing IHDR or IDAT.")

    bpp = 1 if bit_depth == 8 else 2
    stride = width * bpp
    decomp = zlib.decompress(b"".join(idat_chunks))
    expected_len = height * (1 + stride)
    if len(decomp) != expected_len:
        raise ValueError(f"Unexpected PNG scanline buffer size ({len(decomp)} != {expected_len}).")

    rows = np.zeros((height, stride), dtype=np.uint8)
    for y in range(height):
        row_start = y * (1 + stride)
        ftype = decomp[row_start]
        src = np.frombuffer(decomp, dtype=np.uint8, count=stride, offset=row_start + 1).astype(np.int32)
        prev = rows[y - 1].astype(np.int32) if y > 0 else np.zeros(stride, dtype=np.int32)
        if ftype == 0:
            rec = src
        elif ftype == 1:
            rec = src.copy()
            for i in range(bpp, stride):
                rec[i] = (rec[i] + rec[i - bpp]) & 0xFF
        elif ftype == 2:
            rec = (src + prev) & 0xFF
        elif ftype == 3:
            rec = src.copy()
            for i in range(stride):
                left = rec[i - bpp] if i >= bpp else 0
                rec[i] = (rec[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            rec = src.copy()
            for i in range(stride):
                a = rec[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                rec[i] = (rec[i] + pr) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {ftype}.")
        rows[y] = rec.astype(np.uint8)

    if bit_depth == 8:
        return rows.reshape((height, width))
    return np.frombuffer(rows.tobytes(), dtype=">u2").reshape((height, width)).astype(np.uint16)


def load_image_2d(path: str | Path) -> np.ndarray:
    """Load a 2D grayscale image or array from `.npy`, `.bmp`, or `.png`."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        arr = np.load(p, allow_pickle=False)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array in '{p}', got shape {arr.shape}.")
        return np.asarray(arr, dtype=np.float64)
    if suf == ".bmp":
        return np.asarray(decode_grayscale_bmp(p.read_bytes()), dtype=np.float64)
    if suf == ".png":
        return np.asarray(decode_grayscale_png(p.read_bytes()), dtype=np.float64)
    raise ValueError(f"Unsupported image extension '{suf}' (supported: .npy, .bmp, .png).")


@dataclass
class EvalContext:
    """Read-only snapshot passed to pluggable evaluators (`C_toolbox`)."""

    project: dict[str, Any]
    solve_report: dict[str, Any]
    segments: list[dict[str, Any]]
    escaped_rays: list[dict[str, Any]]
    gaussian_result: dict[str, Any] | None
    triage_report: dict[str, Any] | None
    hardware_status: dict[str, Any]
    human_escalation: dict[str, Any] | None
    provenance: dict[str, Any]
    _simulate_camera_fn: Callable[..., dict[str, Any]] | None = None

    def capture_simulated_frame(
        self,
        *,
        physics_engine: str = "gaussian",
        grid_size: int = 64,
        seed: int = 42,
        view_mode: str = "auto_roi",
        target_node_id: str | None = None,
    ) -> dict[str, Any]:
        """Run a read-only simulated camera capture on this snapshot (never mutates session)."""
        if self._simulate_camera_fn is not None:
            return self._simulate_camera_fn(
                physics_engine=physics_engine,
                grid_size=grid_size,
                seed=seed,
                view_mode=view_mode,
                target_node_id=target_node_id,
            )
        from optilab.api.session import _solve_or_freeze_assembly
        from optilab.sim.camera_sim import simulate_camera_capture
        from optilab.sim.tolerance import normalize_error_spec

        assembly, _ = _solve_or_freeze_assembly(copy.deepcopy(self.project))
        error_specs = {
            n["id"]: normalize_error_spec(n.get("error_spec"))
            for n in self.project.get("nodes", [])
        }
        eng = "diffraction" if physics_engine == "diffraction" else "gaussian"
        mode = view_mode if view_mode in ("auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi") else "auto_roi"
        return simulate_camera_capture(
            assembly,
            error_specs,
            grid_size=grid_size,
            seed=seed,
            view_mode=mode,  # type: ignore[arg-type]
            physics_engine=eng,  # type: ignore[arg-type]
            target_node_id=target_node_id,
            return_raw_array=True,
        )

    def load_image_2d(self, path: str | Path) -> np.ndarray:
        """Load a 2D grayscale image/array from `.npy`, `.bmp`, or `.png`."""
        return load_image_2d(path)

    def state_fingerprint(self) -> str:
        """Deterministic hash of the read-only state fields for mutation detection."""
        return _canonical_json_sha256(
            {
                "project": self.project,
                "solve_report": self.solve_report,
                "segments": self.segments,
                "escaped_rays": self.escaped_rays,
                "triage_report": self.triage_report,
                "hardware_status": self.hardware_status,
                "human_escalation": self.human_escalation,
                "provenance": self.provenance,
            }
        )

    @classmethod
    def make_fixture(
        cls,
        *,
        template: str = "laser_lens_camera",
        project: dict[str, Any] | None = None,
    ) -> EvalContext:
        """Build a canonical deterministic optical bench fixture for evaluator self-tests.

        Pass ``project`` for a custom bench dict, or ``template="laser_lens_camera"|"4f_folded"``.
        """
        from optilab.api.session import _solve_or_freeze_assembly, make_4f_folded_project, make_default_project
        from optilab.cad.alignment import display_escaped_rays
        from optilab.sim.gaussian import propagate_gaussian_workbench
        from optilab.sim.tolerance import normalize_error_spec
        from optilab.twin.triage import analyze_alignment_triage

        if project is not None:
            proj = copy.deepcopy(project)
        elif template == "4f_folded":
            proj = make_4f_folded_project()
        else:
            proj = make_default_project()
        assembly, solve_dict = _solve_or_freeze_assembly(proj)
        escaped_objs: list[Any] = []
        seg_objs = assembly.trace_optical_axis(escaped_rays=escaped_objs)
        segs = [s.to_dict() for s in seg_objs]
        esc = display_escaped_rays(escaped_objs, proj.get("bench") or {})
        gauss = propagate_gaussian_workbench(assembly, sample_points_per_segment=12).to_dict() if seg_objs else None
        err_specs = {n["id"]: normalize_error_spec(n.get("error_spec")) for n in proj["nodes"]}
        triage = analyze_alignment_triage(assembly, err_specs)
        hw_status = {"mode": "twin_sim", "slm_phase_revision": 1, "calibration": None}
        return cls(
            project=copy.deepcopy(proj),
            solve_report=copy.deepcopy(solve_dict),
            segments=copy.deepcopy(segs),
            escaped_rays=copy.deepcopy(esc),
            gaussian_result=copy.deepcopy(gauss),
            triage_report=copy.deepcopy(triage),
            hardware_status=hw_status,
            human_escalation=None,
            provenance={
                "project_id": "fixture_default",
                "revision": 1,
                "workflow_stage": proj.get("workflow_stage", "design"),
                "slm_phase_revision": 1,
            },
        )


@dataclass(frozen=True)
class Evaluator:
    """Pluggable read-only evaluator specification."""

    name: str
    version: str
    description: str
    deterministic: bool
    evaluate_fn: Callable[[EvalContext, dict[str, Any]], dict[str, Any]]
    selftest_fn: Callable[[], Any] | None = None

    def to_meta(self, *, source: str) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "deterministic": bool(self.deterministic),
            "advisory_only": not bool(self.deterministic),
            "source": source,
            "has_selftest": self.selftest_fn is not None,
        }


# ----------------------------------------------------------------------
# Built-In Deterministic Evaluators
# ----------------------------------------------------------------------


def _eval_bench_integrity(ctx: EvalContext, params: dict[str, Any]) -> dict[str, Any]:
    solve = ctx.solve_report or {}
    converged = bool(solve.get("converged", True))
    dof_remaining = int(solve.get("dof_remaining", 0))
    dof_total = int(solve.get("dof_total", 0))
    conflicts = list(solve.get("conflicting_constraints") or [])
    escaped_count = len(ctx.escaped_rays or [])
    has_beam = len(ctx.segments or []) > 0
    max_clip_limit = float(params.get("max_clipping_loss", 0.02))
    max_dof = params.get("max_dof")
    require_beam = bool(params.get("require_beam", True))

    clearances = (ctx.triage_report or {}).get("surface_clearances") or []
    max_clip = max((float(c.get("clipping_loss", 0.0)) for c in clearances), default=0.0)
    worst_clip_node = (
        max(clearances, key=lambda c: float(c.get("clipping_loss", 0.0))).get("node_id")
        if clearances
        else None
    )

    findings: list[dict[str, Any]] = []
    if not converged:
        findings.append(
            {
                "severity": "error",
                "code": "solve_not_converged",
                "node_id": None,
                "message": f"SE(3) constraint solver did not converge (max_residual={solve.get('max_residual')}).",
            }
        )
    if conflicts:
        findings.append(
            {
                "severity": "error",
                "code": "conflicting_constraints",
                "node_id": None,
                "message": f"{len(conflicts)} conflicting constraint(s): {conflicts[:4]}",
            }
        )
    if require_beam and not has_beam:
        findings.append(
            {
                "severity": "error",
                "code": "no_active_beam",
                "node_id": None,
                "message": "No active optical beam traced on bench.",
            }
        )
    if escaped_count > 0:
        findings.append(
            {
                "severity": "error",
                "code": "escaped_rays",
                "node_id": ctx.escaped_rays[0].get("from_node_id"),
                "message": f"{escaped_count} escaped ray(s) miss downstream optics.",
            }
        )
    if max_clip > max_clip_limit:
        findings.append(
            {
                "severity": "error",
                "code": "aperture_clipping",
                "node_id": worst_clip_node,
                "message": f"Aperture clipping {100.0 * max_clip:.2f}% at '{worst_clip_node}' exceeds {100.0 * max_clip_limit:.2f}%.",
            }
        )
    if max_dof is not None and dof_remaining > int(max_dof):
        findings.append(
            {
                "severity": "error",
                "code": "underconstrained",
                "node_id": None,
                "message": f"dof_remaining={dof_remaining} exceeds max_dof={int(max_dof)}.",
            }
        )
    elif dof_remaining > 0 and ctx.provenance.get("workflow_stage") == "design":
        findings.append(
            {
                "severity": "warning",
                "code": "underconstrained_design",
                "node_id": None,
                "message": f"Design bench has {dof_remaining}/{dof_total} unconstrained DoF remaining.",
            }
        )
    if ctx.human_escalation is not None:
        sev = "error" if ctx.human_escalation.get("severity") == "critical" else "warning"
        findings.append(
            {
                "severity": sev,
                "code": "human_escalation_active",
                "node_id": ctx.human_escalation.get("node_id"),
                "message": f"Active human escalation: {ctx.human_escalation.get('title')}",
            }
        )

    passed = not any(f["severity"] == "error" for f in findings)
    return {
        "passed": passed,
        "summary": (
            f"Bench integrity {'PASS' if passed else 'FAIL'} "
            f"(converged={converged}, dof={dof_remaining}/{dof_total}, escaped={escaped_count}, max_clip={100.0 * max_clip:.2f}%)"
        ),
        "metrics": {
            "converged": converged,
            "dof_remaining": dof_remaining,
            "dof_total": dof_total,
            "conflicting_constraint_count": len(conflicts),
            "has_beam": has_beam,
            "segment_count": len(ctx.segments or []),
            "escaped_ray_count": escaped_count,
            "max_clipping_loss": round(max_clip, 6),
        },
        "findings": findings,
        "artifacts": [],
    }


def _selftest_bench_integrity() -> None:
    ctx = EvalContext.make_fixture()
    res = _eval_bench_integrity(ctx, {})
    assert res["passed"] is True
    assert res["metrics"]["converged"] is True


def _eval_beam_merit(ctx: EvalContext, params: dict[str, Any]) -> dict[str, Any]:
    target_node_id = params.get("target_node_id")
    gauss = ctx.gaussian_result or {}
    reports = gauss.get("component_reports") or []
    if not reports:
        return {
            "passed": False,
            "summary": "No active optical beam reaching any component.",
            "metrics": {"has_beam": False},
            "findings": [
                {
                    "severity": "error",
                    "code": "no_active_beam",
                    "node_id": target_node_id,
                    "message": "No Gaussian beam propagation report available.",
                }
            ],
            "artifacts": [],
        }

    chosen = None
    if target_node_id:
        chosen = next((r for r in reports if r.get("node_id") == target_node_id), None)
        if chosen is None:
            return {
                "passed": False,
                "summary": f"Target node '{target_node_id}' is not reached by the optical beam.",
                "metrics": {"has_beam": True, "target_reached": False},
                "findings": [
                    {
                        "severity": "error",
                        "code": "target_not_reached",
                        "node_id": str(target_node_id),
                        "message": f"Beam does not reach target node '{target_node_id}'.",
                    }
                ],
                "artifacts": [],
            }
    else:
        chosen = next((r for r in reversed(reports) if r.get("kind") == "camera"), reports[-1])

    after = chosen.get("after") or chosen.get("before") or {}
    wx = float(after.get("wx_mm", 0.0))
    wy = float(after.get("wy_mm", 0.0))
    w_avg = 0.5 * (wx + wy)
    waist_off = float(after.get("waist_offset_x_mm", 0.0))
    trans = float(after.get("power_transmission", chosen.get("element_transmission", 1.0)))
    power_mw = float(after.get("power_mw", 0.0))
    clip_ratio = float(chosen.get("clipping_ratio", 0.0))
    tid = str(chosen.get("node_id"))

    findings: list[dict[str, Any]] = []
    if params.get("max_spot_radius_mm") is not None and w_avg > float(params["max_spot_radius_mm"]):
        findings.append(
            {
                "severity": "error",
                "code": "spot_too_large",
                "node_id": tid,
                "message": f"Average spot radius {w_avg:.4f} mm exceeds max_spot_radius_mm={float(params['max_spot_radius_mm']):.4f} mm.",
            }
        )
    if params.get("min_transmission") is not None and trans < float(params["min_transmission"]):
        findings.append(
            {
                "severity": "error",
                "code": "low_transmission",
                "node_id": tid,
                "message": f"Power transmission {trans:.4f} below min_transmission={float(params['min_transmission']):.4f}.",
            }
        )
    if params.get("max_waist_offset_mm") is not None and abs(waist_off) > float(params["max_waist_offset_mm"]):
        findings.append(
            {
                "severity": "error",
                "code": "waist_offset_exceeded",
                "node_id": tid,
                "message": f"|waist_offset|={abs(waist_off):.4f} mm exceeds max_waist_offset_mm={float(params['max_waist_offset_mm']):.4f} mm.",
            }
        )
    if params.get("max_clipping_ratio") is not None and clip_ratio > float(params["max_clipping_ratio"]):
        findings.append(
            {
                "severity": "error",
                "code": "clipping_ratio_exceeded",
                "node_id": tid,
                "message": f"clipping_ratio={clip_ratio:.4f} exceeds max_clipping_ratio={float(params['max_clipping_ratio']):.4f}.",
            }
        )

    passed = not any(f["severity"] == "error" for f in findings)
    return {
        "passed": passed,
        "summary": (
            f"Beam merit at {tid}: w_avg={w_avg:.4f}mm, waist_off={waist_off:.3f}mm, "
            f"T={trans:.4f}, P={power_mw:.3f}mW"
        ),
        "metrics": {
            "target_node_id": tid,
            "wx_mm": round(wx, 6),
            "wy_mm": round(wy, 6),
            "spot_radius_avg_mm": round(w_avg, 6),
            "waist_offset_x_mm": round(waist_off, 5),
            "power_transmission": round(trans, 6),
            "power_mw": round(power_mw, 5),
            "clipping_ratio": round(clip_ratio, 6),
        },
        "findings": findings,
        "artifacts": [],
    }


def _selftest_beam_merit() -> None:
    ctx = EvalContext.make_fixture()
    res = _eval_beam_merit(ctx, {"min_transmission": 0.5})
    assert res["passed"] is True
    assert res["metrics"]["spot_radius_avg_mm"] > 0.0


def _eval_alignment_readiness(ctx: EvalContext, params: dict[str, Any]) -> dict[str, Any]:
    triage = ctx.triage_report or {}
    summary = triage.get("summary") or {}
    human_must = int(summary.get("human_must_count", 0))
    slm_budget = triage.get("slm_budget")
    max_budget_pct = float(params.get("max_budget_pct", 100.0))
    stage = str(ctx.provenance.get("workflow_stage", "design"))
    hw = ctx.hardware_status or {}

    findings: list[dict[str, Any]] = []
    if human_must > 0:
        findings.append(
            {
                "severity": "error",
                "code": "human_must_adjust",
                "node_id": None,
                "message": f"Alignment triage reports {human_must} item(s) requiring manual physical adjustment.",
            }
        )
    budget_pct: float | None = None
    if slm_budget is not None:
        budget_pct = float(slm_budget.get("budget_pct", 0.0))
        if budget_pct > max_budget_pct:
            findings.append(
                {
                    "severity": "error",
                    "code": "slm_budget_exceeded",
                    "node_id": slm_budget.get("slm_node_id"),
                    "message": f"SLM Nyquist blaze budget {budget_pct:.1f}% exceeds {max_budget_pct:.1f}%.",
                }
            )
    if ctx.human_escalation is not None:
        findings.append(
            {
                "severity": "error",
                "code": "human_escalation_active",
                "node_id": ctx.human_escalation.get("node_id"),
                "message": f"Human escalation unresolved: {ctx.human_escalation.get('title')}",
            }
        )
    if stage == "live" and hw.get("mode") == "external_stream":
        ext_cams = hw.get("external_cameras") or {}
        if not ext_cams:
            findings.append(
                {
                    "severity": "error",
                    "code": "external_stream_no_frame",
                    "node_id": None,
                    "message": "Live external_stream mode has received no camera frames.",
                }
            )
        else:
            unsynced = [cid for cid, info in ext_cams.items() if not info.get("is_synced_to_slm")]
            if unsynced:
                findings.append(
                    {
                        "severity": "error",
                        "code": "external_stream_unsynced",
                        "node_id": unsynced[0],
                        "message": f"External camera(s) not synced to SLM phase revision: {', '.join(unsynced)}",
                    }
                )

    passed = not any(f["severity"] == "error" for f in findings)
    return {
        "passed": passed,
        "summary": (
            f"Alignment readiness {'PASS' if passed else 'FAIL'} "
            f"(status={triage.get('overall_status', 'unknown')}, human_must={human_must}, "
            f"slm_budget_pct={budget_pct})"
        ),
        "metrics": {
            "overall_status": triage.get("overall_status", "unknown"),
            "human_must_count": human_must,
            "slm_absorbable_count": int(summary.get("slm_absorbable_count", 0)),
            "twin_absorbable_count": int(summary.get("twin_absorbable_count", 0)),
            "slm_budget_pct": round(budget_pct, 3) if budget_pct is not None else None,
            "has_active_escalation": ctx.human_escalation is not None,
            "hardware_mode": hw.get("mode", "twin_sim"),
        },
        "findings": findings,
        "artifacts": [],
    }


def _selftest_alignment_readiness() -> None:
    ctx = EvalContext.make_fixture()
    res = _eval_alignment_readiness(ctx, {})
    assert res["passed"] is True


def _eval_spot_array_uniformity(ctx: EvalContext, params: dict[str, Any]) -> dict[str, Any]:
    image_path = params.get("image_path")
    rows = max(1, int(params.get("rows", 1)))
    cols = max(1, int(params.get("cols", 1)))
    max_cv = float(params.get("max_cv", 0.25))
    allow_saturation = bool(params.get("allow_saturation", False))
    bit_depth = int(params.get("bit_depth", 12))
    artifacts: list[str] = []

    if image_path:
        arr = ctx.load_image_2d(image_path)
        artifacts.append(str(Path(image_path).expanduser().resolve()))
        max_adu = float(params.get("max_adu", (1 << (8 if str(image_path).lower().endswith((".png", ".bmp")) else bit_depth)) - 1))
        source_label = "file"
    else:
        grid_size = max(16, min(256, int(params.get("grid_size", 64))))
        engine = str(params.get("physics_engine", "gaussian"))
        seed = int(params.get("seed", 42))
        frame = ctx.capture_simulated_frame(
            physics_engine=engine,
            grid_size=grid_size,
            seed=seed,
            view_mode=str(params.get("view_mode", "auto_roi")),
            target_node_id=params.get("target_node_id"),
        )
        if not frame.get("has_beam") or frame.get("_raw_adu") is None:
            return {
                "passed": False,
                "summary": "Cannot evaluate spot uniformity: no simulated beam frame.",
                "metrics": {"has_beam": False},
                "findings": [
                    {
                        "severity": "error",
                        "code": "no_camera_frame",
                        "node_id": params.get("target_node_id"),
                        "message": "Simulated camera capture produced no active beam.",
                    }
                ],
                "artifacts": [],
            }
        arr = np.asarray(frame["_raw_adu"], dtype=np.float64)
        max_adu = float((frame.get("sensor") or {}).get("max_adu", 4095.0))
        source_label = f"sim:{engine}"

    ny, nx = arr.shape
    peak = float(np.max(arr))
    bg = float(np.percentile(arr, 15.0))
    sat_thresh = 0.99 * max_adu
    sat_px = int(np.sum(arr >= sat_thresh))
    sat_frac = float(sat_px / max(1, arr.size))
    p2b = float(peak / max(bg, 1.0))

    # Partition into rows x cols cells and measure cell peak uniformity
    cell_peaks: list[float] = []
    y_edges = np.linspace(0, ny, rows + 1, dtype=int)
    x_edges = np.linspace(0, nx, cols + 1, dtype=int)
    for r in range(rows):
        for c in range(cols):
            cell = arr[y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]]
            if cell.size > 0:
                cell_peaks.append(float(np.max(cell)))

    mean_peak = float(np.mean(cell_peaks)) if cell_peaks else 0.0
    cv = float(np.std(cell_peaks) / mean_peak) if len(cell_peaks) >= 2 and mean_peak > 1e-12 else 0.0
    min_to_max = float(min(cell_peaks) / max(cell_peaks)) if cell_peaks and max(cell_peaks) > 1e-12 else 0.0

    findings: list[dict[str, Any]] = []
    if not allow_saturation and sat_px > 0:
        findings.append(
            {
                "severity": "error",
                "code": "frame_saturated",
                "node_id": params.get("target_node_id"),
                "message": f"Frame has {sat_px} saturated pixel(s) (peak={peak:.1f}/{max_adu:.1f} ADU).",
            }
        )
    if (rows * cols) > 1 and cv > max_cv:
        findings.append(
            {
                "severity": "error",
                "code": "uniformity_cv_exceeded",
                "node_id": params.get("target_node_id"),
                "message": f"Spot array uniformity CV={cv:.4f} exceeds max_cv={max_cv:.4f}.",
            }
        )
    if p2b < float(params.get("min_peak_to_bg", 2.0)):
        findings.append(
            {
                "severity": "error",
                "code": "low_contrast",
                "node_id": params.get("target_node_id"),
                "message": f"Peak-to-background ratio {p2b:.2f} below minimum threshold.",
            }
        )

    passed = not any(f["severity"] == "error" for f in findings)
    return {
        "passed": passed,
        "summary": (
            f"Spot uniformity ({source_label}, {rows}x{cols}): peak={peak:.1f}/{max_adu:.0f} ADU, "
            f"sat={sat_px}px, p2b={p2b:.1f}, cv={cv:.4f}"
        ),
        "metrics": {
            "source": source_label,
            "shape_ny_nx": [int(ny), int(nx)],
            "rows": rows,
            "cols": cols,
            "peak_adu": round(peak, 3),
            "max_adu": round(max_adu, 3),
            "background_p15_adu": round(bg, 3),
            "peak_to_background": round(p2b, 4),
            "saturated_pixels": sat_px,
            "saturated_fraction": round(sat_frac, 6),
            "uniformity_cv": round(cv, 6),
            "min_to_max_ratio": round(min_to_max, 6),
        },
        "findings": findings,
        "artifacts": artifacts,
    }


def _selftest_spot_array_uniformity() -> None:
    ctx = EvalContext.make_fixture()
    res = _eval_spot_array_uniformity(ctx, {"grid_size": 32, "rows": 1, "cols": 1})
    assert res["metrics"]["peak_adu"] > 0.0
    assert res["metrics"]["shape_ny_nx"] == [32, 32]


BUILTIN_EVALUATORS: dict[str, Evaluator] = {
    "bench_integrity": Evaluator(
        name="bench_integrity",
        version="1.0.0",
        description="Verify SE(3) solver convergence, DoF, escaped rays, aperture clipping (<2%), and escalations.",
        deterministic=True,
        evaluate_fn=_eval_bench_integrity,
        selftest_fn=_selftest_bench_integrity,
    ),
    "beam_merit": Evaluator(
        name="beam_merit",
        version="1.0.0",
        description="Evaluate target Gaussian spot radius, waist offset, power transmission, and clipping against thresholds.",
        deterministic=True,
        evaluate_fn=_eval_beam_merit,
        selftest_fn=_selftest_beam_merit,
    ),
    "alignment_readiness": Evaluator(
        name="alignment_readiness",
        version="1.0.0",
        description="Verify 4-tier alignment triage, SLM Nyquist blaze budget, escalation clearance, and live stream sync.",
        deterministic=True,
        evaluate_fn=_eval_alignment_readiness,
        selftest_fn=_selftest_alignment_readiness,
    ),
    "spot_array_uniformity": Evaluator(
        name="spot_array_uniformity",
        version="1.0.0",
        description="Evaluate 2D camera frame (simulated or saved .png/.bmp/.npy) for saturation, contrast, and multi-spot uniformity CV.",
        deterministic=True,
        evaluate_fn=_eval_spot_array_uniformity,
        selftest_fn=_selftest_spot_array_uniformity,
    ),
}


# ----------------------------------------------------------------------
# Dynamic Loading, Validation, Self-Test Ratchet & Registry
# ----------------------------------------------------------------------


def resolve_eval_dir(storage_dir: str | Path | None = None) -> Path:
    env_dir = os.environ.get("OPTILAB_EVAL_DIR")
    if env_dir and env_dir.strip():
        p = Path(env_dir.strip()).expanduser().resolve()
    elif storage_dir is not None:
        p = Path(storage_dir).expanduser().resolve() / "evaluators"
    else:
        data_dir = os.environ.get("OPTILAB_DATA_DIR")
        base = Path(data_dir).expanduser().resolve() if data_dir else (Path.cwd() / ".optilab_projects")
        p = base / "evaluators"
    return p


def _extract_evaluator_from_module(mod: Any, attr_name: str | None, origin: str) -> Evaluator:
    obj: Any
    if attr_name:
        if not hasattr(mod, attr_name):
            raise ValueError(f"Module '{origin}' has no attribute '{attr_name}'.")
        obj = getattr(mod, attr_name)
    elif hasattr(mod, "EVALUATOR"):
        obj = getattr(mod, "EVALUATOR")
    elif hasattr(mod, "get_evaluator"):
        obj = getattr(mod, "get_evaluator")
    else:
        raise ValueError(
            f"Evaluator module '{origin}' must expose `EVALUATOR` or `get_evaluator()` (or pass `path:attr`)."
        )
    if callable(obj) and not isinstance(obj, Evaluator):
        obj = obj()
    if not isinstance(obj, Evaluator):
        raise ValueError(f"Loaded object from '{origin}' is {type(obj).__name__}, expected `optilab.evals.Evaluator`.")
    return obj


def _load_evaluator_from_file(file_path: Path, attr_name: str | None = None) -> Evaluator:
    resolved = file_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Evaluator file not found: {resolved}")
    mod_tag = f"_optilab_eval_{hashlib.sha1(str(resolved).encode('utf-8')).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(mod_tag, str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module from '{resolved}'.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return _extract_evaluator_from_module(mod, attr_name, str(resolved))


def load_evaluator(spec: str, *, eval_dir: Path | None = None) -> tuple[Evaluator, str]:
    """Load an evaluator by built-in name, registered name, `.py` file path, or `module:attr` spec."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Evaluator spec/name cannot be empty.")

    if raw in BUILTIN_EVALUATORS:
        return BUILTIN_EVALUATORS[raw], "builtin"

    if eval_dir is not None and _VALID_EVAL_NAME_RE.match(raw):
        reg_file = eval_dir / f"{raw}.py"
        if reg_file.is_file():
            return _load_evaluator_from_file(reg_file), f"registered:{reg_file.name}"

    # Support `/path/to/file.py` or `/path/to/file.py:attr` (careful with Windows `C:\...`)
    file_part = raw
    attr_part: str | None = None
    if ":" in raw:
        left, right = raw.rsplit(":", 1)
        if left.endswith(".py") or Path(left).expanduser().is_file():
            file_part, attr_part = left, right
        elif not raw.endswith(".py") and not Path(raw).expanduser().is_file():
            # Python `pkg.module:attr` spec
            mod = importlib.import_module(left)
            return _extract_evaluator_from_module(mod, right, raw), f"module:{raw}"

    cand_path = Path(file_part).expanduser()
    if file_part.endswith(".py") or cand_path.is_file():
        return _load_evaluator_from_file(cand_path, attr_part), f"file:{cand_path.resolve()}"

    raise KeyError(
        f"Unknown evaluator '{raw}'. Run `optilab eval list` or pass a `.py` file path / `module:attr` spec."
    )


def list_evaluators(*, eval_dir: Path | None = None) -> list[dict[str, Any]]:
    """List all built-in and registered pluggable evaluators."""
    items: list[dict[str, Any]] = [ev.to_meta(source="builtin") for ev in BUILTIN_EVALUATORS.values()]
    if eval_dir is not None and eval_dir.is_dir():
        for py_file in sorted(eval_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            try:
                ev = _load_evaluator_from_file(py_file)
                items.append(ev.to_meta(source=f"registered:{py_file.name}"))
            except Exception as exc:
                items.append(
                    {
                        "name": py_file.stem,
                        "version": "invalid",
                        "description": f"Failed to load registered evaluator: {exc}",
                        "deterministic": False,
                        "advisory_only": True,
                        "source": f"registered:{py_file.name}",
                        "has_selftest": False,
                        "load_error": str(exc),
                    }
                )
    return items


def _normalize_envelope(
    raw: Any,
    *,
    ev: Evaluator,
    source: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Evaluator '{ev.name}' must return a dict, got {type(raw).__name__}.")
    passed = raw.get("passed")
    if passed is not None and not isinstance(passed, bool):
        raise ValueError(f"Evaluator '{ev.name}' returned non-bool 'passed': {passed!r}.")
    summary = str(raw.get("summary") or f"{ev.name} completed")
    metrics = raw.get("metrics")
    if metrics is None:
        metrics = {}
    if not isinstance(metrics, dict):
        raise ValueError(f"Evaluator '{ev.name}' returned non-dict 'metrics'.")
    _validate_finite_json(metrics, field_name="metrics")

    raw_findings = raw.get("findings") or []
    if not isinstance(raw_findings, list):
        raise ValueError(f"Evaluator '{ev.name}' returned non-list 'findings'.")
    findings: list[dict[str, Any]] = []
    for item in raw_findings:
        if not isinstance(item, dict):
            raise ValueError(f"Each finding in '{ev.name}' must be a dict.")
        sev = str(item.get("severity", "info")).lower()
        if sev not in _VALID_SEVERITIES:
            raise ValueError(f"Invalid finding severity '{sev}' (must be one of {_VALID_SEVERITIES}).")
        findings.append(
            {
                "severity": sev,
                "code": str(item.get("code") or "finding"),
                "node_id": item.get("node_id"),
                "message": str(item.get("message") or ""),
            }
        )

    raw_artifacts = raw.get("artifacts") or []
    if not isinstance(raw_artifacts, list) or not all(isinstance(a, str) for a in raw_artifacts):
        raise ValueError(f"Evaluator '{ev.name}' 'artifacts' must be a list of file path strings.")

    return {
        "evaluator": ev.name,
        "version": ev.version,
        "description": ev.description,
        "source": source,
        "deterministic": bool(ev.deterministic),
        "advisory_only": not bool(ev.deterministic),
        "provenance": copy.deepcopy(provenance),
        "passed": passed,
        "summary": summary,
        "metrics": copy.deepcopy(metrics),
        "findings": findings,
        "artifacts": list(raw_artifacts),
    }


def execute_evaluator(
    ev: Evaluator,
    ctx: EvalContext,
    *,
    params: dict[str, Any] | None = None,
    source: str = "inline",
    as_gate: bool = False,
) -> dict[str, Any]:
    """Execute a pluggable evaluator under strict T1-T3 contract checks."""
    if as_gate and not ev.deterministic:
        raise ValueError(
            f"Evaluator '{ev.name}' is non-deterministic (advisory_only=True) and cannot be used as a deterministic gate."
        )
    if params is not None and not isinstance(params, dict):
        raise ValueError("Evaluator 'params' must be a JSON object.")

    # T1: Deep-copy read-only context before handing to plugin
    iso_ctx = EvalContext(
        project=copy.deepcopy(ctx.project),
        solve_report=copy.deepcopy(ctx.solve_report),
        segments=copy.deepcopy(ctx.segments),
        escaped_rays=copy.deepcopy(ctx.escaped_rays),
        gaussian_result=copy.deepcopy(ctx.gaussian_result),
        triage_report=copy.deepcopy(ctx.triage_report),
        hardware_status=copy.deepcopy(ctx.hardware_status),
        human_escalation=copy.deepcopy(ctx.human_escalation),
        provenance=copy.deepcopy(ctx.provenance),
        _simulate_camera_fn=ctx._simulate_camera_fn,
    )
    before_hash = iso_ctx.state_fingerprint()
    raw = ev.evaluate_fn(iso_ctx, copy.deepcopy(params or {}))
    after_hash = iso_ctx.state_fingerprint()
    if before_hash != after_hash:
        raise ValueError(f"Read-only contract violation (T1): evaluator '{ev.name}' mutated EvalContext.")

    return _normalize_envelope(raw, ev=ev, source=source, provenance=ctx.provenance)


def selftest_evaluator(
    spec_or_ev: str | Evaluator,
    *,
    eval_dir: Path | None = None,
    require_selftest: bool = False,
) -> dict[str, Any]:
    """Run executable `C_toolbox` contract verification on an evaluator (`T1`-`T4`)."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str, *, severity: str = "error") -> None:
        checks.append({"name": name, "passed": bool(passed), "severity": severity, "detail": detail})

    try:
        if isinstance(spec_or_ev, Evaluator):
            ev, source = spec_or_ev, "inline"
        else:
            ev, source = load_evaluator(spec_or_ev, eval_dir=eval_dir)
    except Exception as exc:
        _add("load_evaluator", False, f"Failed to load evaluator: {exc}")
        return {
            "ok": False,
            "evaluator": str(spec_or_ev),
            "passed": 0,
            "failed": 1,
            "summary": f"Evaluator selftest FAILED (0/1): {exc}",
            "checks": checks,
        }

    # 1. Metadata contract
    meta_ok = (
        isinstance(ev.name, str)
        and bool(_VALID_EVAL_NAME_RE.match(ev.name))
        and isinstance(ev.version, str)
        and bool(ev.version.strip())
        and isinstance(ev.deterministic, bool)
        and callable(ev.evaluate_fn)
    )
    _add(
        "metadata_contract",
        meta_ok,
        (
            f"name='{ev.name}', version='{ev.version}', deterministic={ev.deterministic}"
            if meta_ok
            else f"Invalid metadata (name='{ev.name}', version='{ev.version}', deterministic={ev.deterministic!r})."
        ),
    )

    # 2. Author fixture selftest (T4)
    if ev.selftest_fn is None:
        if require_selftest:
            _add("author_selftest", False, "Registration requires a deterministic `selftest_fn` fixture check (T4).")
        else:
            _add("author_selftest", True, "No custom selftest_fn provided (ad-hoc run allowed; required for register).", severity="warning")
    else:
        try:
            st_res = ev.selftest_fn()
            if st_res is False:
                _add("author_selftest", False, "selftest_fn returned False.")
            else:
                _add("author_selftest", True, "Custom selftest_fn passed.")
        except Exception as exc:
            _add("author_selftest", False, f"selftest_fn raised {type(exc).__name__}: {exc}")

    # 3 & 4. Read-only isolation (T1) + Envelope schema (T2)
    fixture_ctx = EvalContext.make_fixture()
    env1: dict[str, Any] | None = None
    try:
        env1 = execute_evaluator(ev, fixture_ctx, params={}, source=source, as_gate=False)
        _add("read_only_and_envelope", True, f"Read-only check & envelope valid (passed={env1['passed']}, metrics={len(env1['metrics'])}).")
    except Exception as exc:
        _add("read_only_and_envelope", False, str(exc))

    # 5. Determinism repeatability (T3)
    if env1 is not None:
        if ev.deterministic:
            try:
                env2 = execute_evaluator(ev, EvalContext.make_fixture(), params={}, source=source, as_gate=False)
                same = (
                    env1["passed"] == env2["passed"]
                    and env1["metrics"] == env2["metrics"]
                    and env1["findings"] == env2["findings"]
                )
                _add(
                    "determinism_repeatability",
                    same,
                    "Two runs on identical fixture produced byte-identical metrics and findings."
                    if same
                    else "Evaluator marked deterministic=True produced different results across two identical runs!",
                )
            except Exception as exc:
                _add("determinism_repeatability", False, f"Second run failed: {exc}")
        else:
            _add(
                "determinism_repeatability",
                True,
                "Evaluator marked deterministic=False (advisory_only=True; blocked from --gate usage).",
                severity="warning",
            )

    failed = sum(1 for c in checks if not c["passed"])
    passed_cnt = len(checks) - failed
    ok = failed == 0
    return {
        "ok": ok,
        "evaluator": ev.name,
        "version": ev.version,
        "deterministic": bool(ev.deterministic),
        "advisory_only": not bool(ev.deterministic),
        "source": source,
        "passed": passed_cnt,
        "failed": failed,
        "summary": f"Evaluator '{ev.name}' selftest {'PASSED' if ok else 'FAILED'} ({passed_cnt}/{len(checks)})",
        "checks": checks,
    }


def register_evaluator_source(
    *,
    source_code: str,
    eval_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate an evaluator script via selftest ratchet (T4) and install into `eval_dir`."""
    if not source_code or not source_code.strip():
        raise ValueError("Evaluator source_code cannot be empty.")
    with tempfile.TemporaryDirectory(prefix="optilab_eval_reg_") as td:
        tmp_py = Path(td) / "candidate_eval.py"
        tmp_py.write_text(source_code, encoding="utf-8")
        st = selftest_evaluator(str(tmp_py), eval_dir=eval_dir, require_selftest=True)
        if not st["ok"]:
            raise ValueError(f"Evaluator failed selftest gate and was NOT registered: {st['summary']}")
        ev, _ = load_evaluator(str(tmp_py), eval_dir=eval_dir)

    if ev.name in BUILTIN_EVALUATORS:
        raise ValueError(f"Cannot override built-in evaluator '{ev.name}'. Choose a distinct name.")

    eval_dir.mkdir(parents=True, exist_ok=True)
    target_path = eval_dir / f"{ev.name}.py"
    if target_path.exists() and not overwrite:
        raise ValueError(f"Evaluator '{ev.name}' is already registered ({target_path}). Pass overwrite=True to replace.")
    target_path.write_text(source_code, encoding="utf-8")
    return {
        "registered": True,
        "evaluator": ev.to_meta(source=f"registered:{target_path.name}"),
        "path": str(target_path),
        "selftest": st,
    }


def unregister_evaluator(name: str, *, eval_dir: Path) -> dict[str, Any]:
    clean = name.strip()
    if clean in BUILTIN_EVALUATORS:
        raise ValueError(f"Cannot unregister built-in evaluator '{clean}'.")
    if not _VALID_EVAL_NAME_RE.match(clean):
        raise ValueError(f"Invalid evaluator name '{clean}'.")
    target = eval_dir / f"{clean}.py"
    if not target.is_file():
        raise KeyError(f"Registered evaluator '{clean}' not found in {eval_dir}.")
    target.unlink()
    return {"unregistered": True, "name": clean}
