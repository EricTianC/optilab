"""FastAPI REST, WebSocket, and MCP server for OptiLab CAD & collaborative Agents."""

from __future__ import annotations

import gzip
import base64
import json
import math
import os
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field
import numpy as np
import torch

from optilab import __version__
from optilab.api.agent_docs import DOC_TOPICS, get_topic_doc, render_join_markdown
from optilab.api.facility import RevisionConflictError, TransactionOpError
from optilab.api.session import (
    COMPONENT_REGISTRY,
    SharedProjectSession,
    build_assembly_from_dicts,
    compute_bom_items,
)
from optilab.cad.alignment import display_escaped_rays
from optilab.cad.constraints import EscapedRay, InstrumentKind
from optilab.devices.contracts import SaturationError
from optilab.sim.gaussian import propagate_gaussian_workbench

app = FastAPI(title="OptiLab CAD & Collaborative Agent API", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WebSocketHub:
    """Broadcasts live SessionSnapshot updates to connected frontend/Agent WebSockets."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    async def broadcast(self, snapshot: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        payload = {"type": "session_snapshot", "data": snapshot}
        for ws in list(self._connections):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections.discard(ws)


session = SharedProjectSession()
ws_hub = WebSocketHub()


class PoseModel(BaseModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 100.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0


class NodeSpec(BaseModel):
    id: str
    kind: InstrumentKind
    pose: PoseModel = Field(default_factory=PoseModel)
    fixed: bool = False
    params: dict[str, float] = Field(default_factory=dict)
    error_spec: dict[str, float] | None = None
    geometry_mode: Literal["transmissive", "reflective"] | None = None
    modulation_mode: Literal["phase", "amplitude"] | None = None
    phase_layers: list[dict[str, Any]] | None = None


class _BaseConstraintSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str | None = None
    enabled: bool = True
    weight: float = 1.0


class TablePlaneConstraintSpec(_BaseConstraintSpec):
    type: Literal["table_plane"]
    node_id: str
    height_mm: float = 100.0
    snap_grid_mm: float | None = None


class PositionPinConstraintSpec(_BaseConstraintSpec):
    type: Literal["position_pin"]
    node_id: str
    x_mm: float
    y_mm: float
    z_mm: float | None = None


class CoaxialConstraintSpec(_BaseConstraintSpec):
    type: Literal["coaxial"]
    node_a: str
    port_a: str
    node_b: str
    port_b: str
    anti_parallel: bool = True


class AxialDistanceConstraintSpec(_BaseConstraintSpec):
    type: Literal["axial_distance"]
    node_a: str
    port_a: str
    node_b: str
    port_b: str
    distance_mm: float


class MirrorReflectionConstraintSpec(_BaseConstraintSpec):
    type: Literal["mirror_reflection"]
    in_node: str
    in_port: str
    mirror_node: str
    mirror_port: str
    out_node: str
    out_port: str
    bend_angle_deg: float | None = None


ConstraintSpec = Annotated[
    Union[
        TablePlaneConstraintSpec,
        PositionPinConstraintSpec,
        CoaxialConstraintSpec,
        AxialDistanceConstraintSpec,
        MirrorReflectionConstraintSpec,
    ],
    Field(discriminator="type"),
]


class CADSolveRequest(BaseModel):
    nodes: list[NodeSpec]
    constraints: list[ConstraintSpec]
    trace_source_id: str | None = None
    tol: float = 1e-9
    max_nfev: int = 500


class GaussianSimRequest(BaseModel):
    nodes: list[NodeSpec]
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    solve_first: bool = False
    sample_points_per_segment: int = 25
    source_id: str | None = None


class BOMExportRequest(BaseModel):
    nodes: list[NodeSpec]
    grid_pitch_mm: float = 25.0


class SessionProjectPutRequest(BaseModel):
    version: str = "1.0"
    workflow_stage: Literal["design", "align", "live"] = "design"
    name: str = "Optical Bench Project"
    bench: dict[str, Any] = Field(
        default_factory=lambda: {
            "widthMm": 1200,
            "heightMm": 900,
            "gridPitchMm": 25.0,
            "postHeightMm": 100.0,
            "unitSystem": "metric",
        }
    )
    nodes: list[NodeSpec]
    constraints: list[ConstraintSpec]
    record_history: bool = True
    action_label: str = "update_project"



class WorkflowStagePatchRequest(BaseModel):
    stage: Literal["design", "align", "live"]


class TriageCompensateRequest(BaseModel):
    slm_node_id: str | None = None
    target_node_id: str | None = None



class HardwareConfigRequest(BaseModel):
    mode: Literal["twin_sim", "virtual_rig", "local_driver", "external_stream"]
    rig_seed: int = 2026
    rig_truth_offsets: dict[str, dict[str, float]] | None = None
    slm_driver_spec: str | None = None
    camera_driver_spec: str | None = None
    slm_driver_kwargs: dict[str, Any] | None = None
    camera_driver_kwargs: dict[str, Any] | None = None


class ExternalFramePushRequest(BaseModel):
    width: int
    height: int
    bit_depth: int = 8
    adu_u16_b64: str
    exposure_ms: float | None = None
    applied_slm_revision: int | None = None
    frames_averaged: int = 1
    raw_peak_adu: int | None = None
    temporal_noise_std: float | None = None
    analog_gain: float | None = None
    roi_px: list[int] | None = None
    dark_subtracted: bool = False


class SLMHardwareCorrectionRequest(BaseModel):
    bmp_path: str | None = None
    bmp_b64: str | None = None
    phase_rad: list[list[float]] | None = None
    v_2pi: int | None = None
    label: str | None = None
    clear: bool = False


class HardwareCameraConfigRequest(BaseModel):
    node_id: str | None = None
    exposure_ms: float | None = None
    analog_gain: float | None = None
    digital_gain: float | None = None
    auto_exposure: bool | None = False
    gamma: float | None = None
    roi_px: list[int] | None = None
    clear_roi: bool = False
    frames_to_average: int | None = None


class HardwareCameraAutoExposeRequest(BaseModel):
    node_id: str | None = None
    roi_px: list[int] | None = None
    target_min_fraction: float = 0.10
    target_max_fraction: float = 0.65
    initial_ms: float | None = None
    min_ms: float = 0.001
    max_ms: float = 100.0
    frames: int = 2


class HardwareCameraDarkFrameRequest(BaseModel):
    node_id: str | None = None
    frames: int = 5
    clear: bool = False


class LoadCalibrationNpzRequest(BaseModel):
    path: str
    slm_node_id: str | None = None
    sync_project_params: bool = False


class CalibrateProbesRequest(BaseModel):
    slm_node_id: str | None = None
    camera_node_id: str | None = None
    infer_node_id: str | None = None
    probe_tilt_mrad: float = 1.5
    probe_defocus_diopter: float = 0.0015
    commit: bool = True


class SynthesizeTargetRequest(BaseModel):
    target_spec: dict[str, Any] = Field(
        default_factory=lambda: {"kind": "diffraction_limited_spot"}
    )
    slm_node_id: str | None = None
    camera_node_id: str | None = None
    steps: int = 45
    lr: float = 0.32
    grid_size: int = 96
    commit: bool = True


class HumanEscalationRequest(BaseModel):
    title: str
    reason: str
    node_id: str | None = None
    knob_instruction: str = ""
    severity: Literal["critical", "warning", "info"] = "critical"
class SessionNodeAddRequest(BaseModel):
    kind: InstrumentKind
    id: str | None = None
    pose: dict[str, float] | None = None
    fixed: bool = False
    params: dict[str, float] | None = None
    auto_table_plane: bool = True


class NewProjectRequest(BaseModel):
    name: str = "未命名光路"
    template: Literal["empty", "laser_lens_camera", "4f_folded"] = "empty"
    bench: dict[str, Any] | None = None


class RenameProjectRequest(BaseModel):
    name: str


class DuplicateProjectRequest(BaseModel):
    name: str | None = None


class SessionNodePatchRequest(BaseModel):
    pose: dict[str, float] | None = None
    fixed: bool | None = None
    params: dict[str, float] | None = None
    error_spec: dict[str, float] | None = None
    geometry_mode: Literal["transmissive", "reflective"] | None = None
    modulation_mode: Literal["phase", "amplitude"] | None = None
    phase_layers: list[dict[str, Any]] | None = None


class BatchNodePoseItem(BaseModel):
    id: str
    pose: dict[str, float]


class SessionBatchNodesPatchRequest(BaseModel):
    updates: list[BatchNodePoseItem]
    sync_position_pins: bool = True


class SessionBatchNodesDeleteRequest(BaseModel):
    node_ids: list[str]


class SessionBenchPatchRequest(BaseModel):
    widthMm: float | None = None
    heightMm: float | None = None
    gridPitchMm: float | None = None
    postHeightMm: float | None = None
    unitSystem: Literal["metric", "imperial"] | None = None


class AlignToTargetRequest(BaseModel):
    node_id: str
    target_node_id: str
    mode: Literal["aim", "place_target"] = "aim"
    branch_id: str | None = None
    project_id: str | None = None
    expected_revision: int | None = None


class SLMSetPhaseRequest(BaseModel):
    phase: list[list[float]]
    wrap: bool = True
    layer_id: str = "custom"
    replace: bool = True
    label: str = "set_phase"


class SLMSetLayersRequest(BaseModel):
    layers: list[dict[str, Any]]


class SessionConstraintPatchRequest(BaseModel):
    enabled: bool | None = None
    distance_mm: float | None = None
    bend_angle_deg: float | None = None
    height_mm: float | None = None
    snap_grid_mm: float | None = None
    x_mm: float | None = None
    y_mm: float | None = None
    z_mm: float | None = None
    weight: float | None = None


class BenchTransactionRequest(BaseModel):
    ops: list[dict[str, Any]]
    dry_run: bool = False
    expected_revision: int | None = None
    expected_project_id: str | None = None
    action_label: str | None = None
    include_snapshot: bool = False


class HardwareSelftestRequest(BaseModel):
    slm_driver_spec: str | None = None
    camera_driver_spec: str | None = None
    slm_driver_kwargs: dict[str, Any] | None = None
    camera_driver_kwargs: dict[str, Any] | None = None
    live_smoke: bool = False
    smoke_tilt_mrad: float = 2.0
    smoke_roi_px: list[int] | None = None


class EvalRunRequest(BaseModel):
    evaluator: str
    params: dict[str, Any] = Field(default_factory=dict)
    as_gate: bool = False


class EvalSelftestRequest(BaseModel):
    evaluator: str
    require_selftest: bool = False


class EvalRegisterRequest(BaseModel):
    source_code: str
    overwrite: bool = False


def _resolve_static_ui_dir() -> Path | None:
    if os.environ.get("OPTILAB_SERVE_UI", "1").strip().lower() in ("0", "false", "no"):
        return None
    env_dir = os.environ.get("OPTILAB_STATIC_DIR")
    candidates: list[Path] = []
    if env_dir and env_dir.strip():
        candidates.append(Path(env_dir.strip()))
    here = Path(__file__).resolve()
    if len(here.parents) >= 4:
        candidates.append(here.parents[3] / "frontend" / "dist")
    candidates.append(Path.cwd() / "frontend" / "dist")
    for cand in candidates:
        if (cand / "index.html").is_file():
            return cand.resolve()
    return None


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    ui_dir = _resolve_static_ui_dir()
    return {
        "status": "ok",
        "version": __version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "storage_dir": str(session.storage_dir),
        "ui_served": ui_dir is not None,
    }


@app.get("/JOIN.md", response_class=PlainTextResponse)
@app.get("/JOIN.txt", response_class=PlainTextResponse)
def join_markdown(request: Request) -> PlainTextResponse:
    base_url = str(request.base_url).rstrip("/")
    ui_url = base_url if _resolve_static_ui_dir() is not None else None
    return PlainTextResponse(
        content=render_join_markdown(api_url=base_url, ui_url=ui_url),
        media_type="text/markdown; charset=utf-8",
    )


@app.get("/api/v1/docs")
def list_agent_docs() -> dict[str, Any]:
    return {"topics": list(DOC_TOPICS), "join_url": "/JOIN.md"}


@app.get("/api/v1/docs/{topic}", response_class=PlainTextResponse)
def get_agent_doc(topic: str) -> PlainTextResponse:
    try:
        content = get_topic_doc(topic)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PlainTextResponse(content=content, media_type="text/markdown; charset=utf-8")


@app.get("/api/v1/registry")
def get_registry() -> dict[str, Any]:
    return {"components": COMPONENT_REGISTRY}


@app.post("/api/v1/project/export-bom")
def export_bom(req: BOMExportRequest) -> dict[str, Any]:
    items = compute_bom_items(
        {
            "bench": {"gridPitchMm": req.grid_pitch_mm},
            "nodes": [n.model_dump() for n in req.nodes],
        }
    )
    return {"grid_pitch_mm": max(req.grid_pitch_mm, 1.0), "items": items}


# ----------------------------------------------------------------------
# Stateless CAD & Simulation Endpoints (backward-compatible)
# ----------------------------------------------------------------------

@app.post("/api/v1/cad/solve")
def solve_cad(req: CADSolveRequest) -> dict[str, Any]:
    try:
        assembly = build_assembly_from_dicts(
            [n.model_dump() for n in req.nodes],
            [c.model_dump() for c in req.constraints],
        )
        report = assembly.solve_constraints(tol=req.tol, max_nfev=req.max_nfev)
        has_laser = any(n.kind == "laser" for n in assembly.nodes.values())
        escaped_rays: list[EscapedRay] = []
        segments = (
            assembly.trace_optical_axis(source_id=req.trace_source_id, escaped_rays=escaped_rays)
            if has_laser
            else []
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "report": report.to_dict(),
        "segments": [s.to_dict() for s in segments],
        "escaped_rays": display_escaped_rays(escaped_rays, {}),
    }


@app.post("/api/v1/sim/gaussian")
def sim_gaussian(req: GaussianSimRequest) -> dict[str, Any]:
    try:
        assembly = build_assembly_from_dicts(
            [n.model_dump() for n in req.nodes],
            [c.model_dump() for c in req.constraints],
        )
        if req.solve_first and req.constraints:
            assembly.solve_constraints()
        result = propagate_gaussian_workbench(
            assembly,
            sample_points_per_segment=req.sample_points_per_segment,
            source_id=req.source_id,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict()


# ----------------------------------------------------------------------
# Collaborative Shared Session & Real-time WebSocket Sync
# ----------------------------------------------------------------------

@app.get("/api/v1/session")
def get_session() -> dict[str, Any]:
    return session.get_snapshot()


@app.get("/api/v1/session/digest")
def get_session_digest(target_node_id: str | None = None) -> dict[str, Any]:
    return session.get_digest(target_node_id=target_node_id)


@app.get("/api/v1/session/diff")
def get_session_diff(since_revision: int) -> dict[str, Any]:
    return session.get_diff(since_revision=since_revision)


@app.post("/api/v1/session/apply")
async def session_apply_transaction(req: BenchTransactionRequest) -> dict[str, Any]:
    try:
        res = session.apply_transaction(
            req.ops,
            dry_run=req.dry_run,
            expected_revision=req.expected_revision,
            expected_project_id=req.expected_project_id,
            action_label=req.action_label,
            include_snapshot=req.include_snapshot,
        )
    except RevisionConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.to_detail()) from exc
    except TransactionOpError as exc:
        status = 404 if exc.code == "not_found" else 400
        raise HTTPException(status_code=status, detail=exc.to_detail()) from exc
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not req.dry_run:
        bcast = res.get("snapshot") if isinstance(res.get("snapshot"), dict) else session.get_snapshot()
        await ws_hub.broadcast(bcast)
    return res


@app.get("/api/v1/projects")
def list_projects() -> dict[str, Any]:
    return {"projects": session.list_projects()}


@app.post("/api/v1/projects/new")
async def create_new_project(req: NewProjectRequest) -> dict[str, Any]:
    try:
        snap = session.new_project(name=req.name, template=req.template, bench=req.bench)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/projects/{project_id}/open")
async def open_saved_project(project_id: str) -> dict[str, Any]:
    try:
        snap = session.open_project(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/projects/duplicate")
async def duplicate_current_project(req: DuplicateProjectRequest) -> dict[str, Any]:
    try:
        snap = session.duplicate_project(new_name=req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.delete("/api/v1/projects/{project_id}")
async def delete_saved_project(project_id: str) -> dict[str, Any]:
    try:
        snap = session.delete_saved_project(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.patch("/api/v1/session/project/rename")
async def rename_session_project(req: RenameProjectRequest) -> dict[str, Any]:
    try:
        snap = session.rename_project(req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.put("/api/v1/session/project")
async def put_session_project(req: SessionProjectPutRequest) -> dict[str, Any]:
    try:
        snap = session.replace_project(
            {
                "version": req.version,
                "workflow_stage": req.workflow_stage,
                "name": req.name,
                "bench": req.bench,
                "nodes": [n.model_dump(exclude_none=True) for n in req.nodes],
                "constraints": [c.model_dump(exclude_none=True) for c in req.constraints],
            },
            record_history=req.record_history,
            action_label=req.action_label,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.patch("/api/v1/session/stage")
async def patch_session_stage(req: WorkflowStagePatchRequest) -> dict[str, Any]:
    try:
        snap = session.set_workflow_stage(req.stage)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/session/nodes")
async def session_add_node(req: SessionNodeAddRequest) -> dict[str, Any]:
    try:
        snap = session.add_node(
            kind=req.kind,
            node_id=req.id,
            pose=req.pose,
            fixed=req.fixed,
            params=req.params,
            auto_table_plane=req.auto_table_plane,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.patch("/api/v1/session/bench")
async def session_patch_bench(req: SessionBenchPatchRequest) -> dict[str, Any]:
    try:
        snap = session.patch_bench(
            width_mm=req.widthMm,
            height_mm=req.heightMm,
            grid_pitch_mm=req.gridPitchMm,
            post_height_mm=req.postHeightMm,
            unit_system=req.unitSystem,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.patch("/api/v1/session/nodes/batch")
async def session_batch_patch_nodes(req: SessionBatchNodesPatchRequest) -> dict[str, Any]:
    try:
        snap = session.batch_patch_nodes(
            updates=[item.model_dump() for item in req.updates],
            sync_position_pins=req.sync_position_pins,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/session/nodes/batch-delete")
async def session_batch_delete_nodes(req: SessionBatchNodesDeleteRequest) -> dict[str, Any]:
    try:
        snap = session.remove_nodes(req.node_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.patch("/api/v1/session/nodes/{node_id}")
async def session_patch_node(node_id: str, req: SessionNodePatchRequest) -> dict[str, Any]:
    try:
        snap = session.patch_node(
            node_id=node_id,
            pose=req.pose,
            fixed=req.fixed,
            params=req.params,
            error_spec=req.error_spec,
            geometry_mode=req.geometry_mode,
            modulation_mode=req.modulation_mode,
            phase_layers=req.phase_layers,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/session/align")
async def session_align_to_target(req: AlignToTargetRequest) -> dict[str, Any]:
    try:
        snap = session.align_to_target(**req.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.delete("/api/v1/session/nodes/{node_id}")
async def session_delete_node(node_id: str) -> dict[str, Any]:
    try:
        snap = session.remove_node(node_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/session/constraints")
async def session_add_constraint(req: ConstraintSpec) -> dict[str, Any]:
    try:
        snap = session.add_constraint(req.model_dump(exclude_none=True))
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.patch("/api/v1/session/constraints/{constraint_id}")
async def session_patch_constraint(
    constraint_id: str, req: SessionConstraintPatchRequest
) -> dict[str, Any]:
    try:
        snap = session.patch_constraint(
            constraint_id=constraint_id,
            enabled=req.enabled,
            distance_mm=req.distance_mm,
            bend_angle_deg=req.bend_angle_deg,
            clear_bend_angle=("bend_angle_deg" in req.model_fields_set and req.bend_angle_deg is None),
            height_mm=req.height_mm,
            snap_grid_mm=req.snap_grid_mm,
            clear_snap_grid=("snap_grid_mm" in req.model_fields_set and req.snap_grid_mm is None),
            x_mm=req.x_mm,
            y_mm=req.y_mm,
            z_mm=req.z_mm,
            clear_z=("z_mm" in req.model_fields_set and req.z_mm is None),
            weight=req.weight,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.delete("/api/v1/session/constraints/{constraint_id}")
async def session_delete_constraint(constraint_id: str) -> dict[str, Any]:
    try:
        snap = session.remove_constraint(constraint_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/session/undo")
async def session_undo() -> dict[str, Any]:
    snap = session.undo()
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/session/redo")
async def session_redo() -> dict[str, Any]:
    snap = session.redo()
    await ws_hub.broadcast(snap)
    return snap


@app.get("/api/v1/session/evaluate")
def session_evaluate(target_node_id: str | None = None) -> dict[str, Any]:
    try:
        return session.evaluate_merit_and_sensitivity(target_node_id=target_node_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc



@app.get("/api/v1/session/triage")
def session_triage(target_node_id: str | None = None) -> dict[str, Any]:
    try:
        return session.run_alignment_triage(target_node_id=target_node_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/session/triage/compensate")
async def session_triage_compensate(req: TriageCompensateRequest | None = None) -> dict[str, Any]:
    try:
        snap = session.apply_slm_triage_compensation(
            slm_node_id=req.slm_node_id if req else None,
            target_node_id=req.target_node_id if req else None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.get("/api/v1/session/tolerance")
def session_tolerance(num_trials: int = 200, seed: int = 42) -> dict[str, Any]:
    return session.analyze_tolerance(num_trials=num_trials, seed=seed)


@app.get("/api/v1/session/camera-sim")
def session_camera_sim(
    grid_size: int = 80,
    seed: int = 42,
    view_mode: Literal["auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi"] = "auto_roi",
    custom_fov_mm: float | None = None,
    roi_cx_mm: float = 0.0,
    roi_cy_mm: float = 0.0,
    physics_engine: Literal["gaussian", "diffraction"] = "gaussian",
    target_node_id: str | None = None,
    woi_x0_mm: float | None = None,
    woi_y0_mm: float | None = None,
    woi_x1_mm: float | None = None,
    woi_y1_mm: float | None = None,
    downsample: int = 1,
    include_overview: bool = False,
) -> dict[str, Any]:
    woi_rect = (
        (woi_x0_mm, woi_y0_mm, woi_x1_mm, woi_y1_mm)
        if (woi_x0_mm is not None and woi_y0_mm is not None and woi_x1_mm is not None and woi_y1_mm is not None)
        else None
    )
    try:
        return session.simulate_camera_frame(
            grid_size=grid_size,
            seed=seed,
            view_mode=view_mode,
            custom_fov_mm=custom_fov_mm,
            roi_cx_mm=roi_cx_mm,
            roi_cy_mm=roi_cy_mm,
            physics_engine=physics_engine,
            target_node_id=target_node_id,
            woi_rect_mm=woi_rect,
            downsample=downsample,
            include_overview=include_overview,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/session/camera-sim/raw/{frame_id}")
def session_camera_raw(frame_id: str) -> Response:
    try:
        arr, bit_depth = session.get_cached_camera_frame(frame_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    ny, nx = arr.shape
    max_adu = (1 << bit_depth) - 1
    gz = gzip.compress(arr.astype("<u2").tobytes(), compresslevel=1)
    return Response(
        content=gz,
        media_type="application/octet-stream",
        headers={
            "Content-Encoding": "gzip",
            "X-Grid-Nx": str(nx),
            "X-Grid-Ny": str(ny),
            "X-Max-Adu": str(max_adu),
        },
    )


@app.get("/api/v1/session/camera-sim/frame/{frame_id}.png")
def session_camera_png(frame_id: str) -> Response:
    from optilab.devices.slm import encode_grayscale_png

    try:
        arr, bit_depth = session.get_cached_camera_frame(frame_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    png_bytes = encode_grayscale_png(arr, bit_depth=bit_depth)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="camera_{frame_id}.png"'},
    )
@app.get("/api/v1/session/slm/{node_id}/preview")
def session_slm_preview(node_id: str, nx: int = 128, ny: int = 128) -> dict[str, Any]:
    try:
        return session.synthesize_slm_preview(node_id, nx=nx, ny=ny)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/session/slm/{node_id}/set-phase")
async def session_slm_set_phase(node_id: str, req: SLMSetPhaseRequest) -> dict[str, Any]:
    try:
        slm = session.get_slm(node_id)
        slm.set_phase(
            req.phase,
            wrap=req.wrap,
            layer_id=req.layer_id,
            replace=req.replace,
            label=req.label,
        )
        snap = session.get_snapshot()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.put("/api/v1/session/slm/{node_id}/layers")
async def session_slm_set_layers(node_id: str, req: SLMSetLayersRequest) -> dict[str, Any]:
    try:
        snap = session.set_slm_layers(node_id, req.layers)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.get("/api/v1/session/slm/{node_id}/export.png")
def session_slm_export_png(
    node_id: str, width: int | None = None, height: int | None = None
) -> Response:
    try:
        png_bytes = session.export_slm_png(node_id, width=width, height=height)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{node_id}.png"'},
    )


@app.get("/api/v1/session/slm/{node_id}/export.bmp")
def session_slm_export_bmp(
    node_id: str, width: int | None = None, height: int | None = None
) -> Response:
    try:
        bmp_bytes = session.export_slm_bmp(node_id, width=width, height=height)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=bmp_bytes,
        media_type="image/bmp",
        headers={"Content-Disposition": f'attachment; filename="{node_id}.bmp"'},
    )


@app.get("/api/v1/hardware/status")
def hardware_status() -> dict[str, Any]:
    return session.get_hardware_status()


@app.post("/api/v1/hardware/config")
async def hardware_config(req: HardwareConfigRequest) -> dict[str, Any]:
    try:
        snap = session.configure_hardware_bridge(
            mode=req.mode,
            rig_seed=req.rig_seed,
            rig_truth_offsets=req.rig_truth_offsets,
            slm_driver_spec=req.slm_driver_spec,
            camera_driver_spec=req.camera_driver_spec,
            slm_driver_kwargs=req.slm_driver_kwargs,
            camera_driver_kwargs=req.camera_driver_kwargs,
        )
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.get("/api/v1/hardware/capture")
def hardware_capture(
    grid_size: int = 80,
    seed: int = 42,
    view_mode: Literal["auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi"] = "auto_roi",
    custom_fov_mm: float | None = None,
    roi_cx_mm: float = 0.0,
    roi_cy_mm: float = 0.0,
    physics_engine: Literal["gaussian", "diffraction"] = "gaussian",
    target_node_id: str | None = None,
    woi_x0_mm: float | None = None,
    woi_y0_mm: float | None = None,
    woi_x1_mm: float | None = None,
    woi_y1_mm: float | None = None,
    downsample: int = 1,
    include_overview: bool = False,
) -> dict[str, Any]:
    woi_rect = (
        (woi_x0_mm, woi_y0_mm, woi_x1_mm, woi_y1_mm)
        if (woi_x0_mm is not None and woi_y0_mm is not None and woi_x1_mm is not None and woi_y1_mm is not None)
        else None
    )
    try:
        return session.capture_hardware_frame(
            grid_size=grid_size,
            seed=seed,
            view_mode=view_mode,
            custom_fov_mm=custom_fov_mm,
            roi_cx_mm=roi_cx_mm,
            roi_cy_mm=roi_cy_mm,
            physics_engine=physics_engine,
            target_node_id=target_node_id,
            woi_rect_mm=woi_rect,
            downsample=downsample,
            include_overview=include_overview,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/hardware/slm/{node_id}/active-pattern")
def hardware_slm_active_pattern(
    node_id: str,
    nx: int = 128,
    ny: int = 128,
    native: bool = False,
) -> dict[str, Any]:
    try:
        return session.get_active_slm_pattern(node_id, nx=nx, ny=ny, native=native)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/hardware/slm/{node_id}/correction")
async def hardware_slm_set_correction(node_id: str, req: SLMHardwareCorrectionRequest) -> dict[str, Any]:
    try:
        snap = session.set_slm_hardware_correction(
            node_id,
            bmp_path=req.bmp_path,
            bmp_b64=req.bmp_b64,
            phase_rad=req.phase_rad,
            v_2pi=req.v_2pi,
            label=req.label,
            clear=req.clear,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/hardware/camera/configure")
async def hardware_camera_configure(req: HardwareCameraConfigRequest) -> dict[str, Any]:
    try:
        res = session.configure_hardware_camera(
            node_id=req.node_id,
            exposure_ms=req.exposure_ms,
            analog_gain=req.analog_gain,
            digital_gain=req.digital_gain,
            auto_exposure=req.auto_exposure,
            gamma=req.gamma,
            roi_px=req.roi_px,
            clear_roi=req.clear_roi,
            frames_to_average=req.frames_to_average,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res.get("snapshot"):
        await ws_hub.broadcast(res["snapshot"])
    return res


@app.post("/api/v1/hardware/camera/auto-expose")
async def hardware_camera_auto_expose(req: HardwareCameraAutoExposeRequest) -> dict[str, Any]:
    try:
        res = session.auto_expose_hardware_camera(
            node_id=req.node_id,
            roi_px=req.roi_px,
            target_min_fraction=req.target_min_fraction,
            target_max_fraction=req.target_max_fraction,
            initial_ms=req.initial_ms,
            min_ms=req.min_ms,
            max_ms=req.max_ms,
            frames=req.frames,
        )
    except SaturationError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "saturation_error",
                "message": str(exc),
                "peak_adu": exc.peak_adu,
                "max_adu": exc.max_adu,
                "exposure_ms": exc.exposure_ms,
                "roi_px": list(exc.roi_px) if exc.roi_px is not None else None,
            },
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res.get("snapshot"):
        await ws_hub.broadcast(res["snapshot"])
    return res


@app.post("/api/v1/hardware/selftest")
def hardware_selftest(req: HardwareSelftestRequest | None = None) -> dict[str, Any]:
    body = req or HardwareSelftestRequest()
    try:
        return session.run_hardware_selftest(
            slm_driver_spec=body.slm_driver_spec,
            camera_driver_spec=body.camera_driver_spec,
            slm_driver_kwargs=body.slm_driver_kwargs,
            camera_driver_kwargs=body.camera_driver_kwargs,
            live_smoke=body.live_smoke,
            smoke_tilt_mrad=body.smoke_tilt_mrad,
            smoke_roi_px=body.smoke_roi_px,
        )
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/v1/hardware/camera/dark-frame")
async def hardware_camera_dark_frame(req: HardwareCameraDarkFrameRequest) -> dict[str, Any]:
    try:
        res = session.capture_hardware_dark_frame(
            node_id=req.node_id,
            frames=req.frames,
            clear=req.clear,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res.get("snapshot"):
        await ws_hub.broadcast(res["snapshot"])
    return res


@app.post("/api/v1/hardware/calibration/load-npz")
async def hardware_load_calibration_npz(req: LoadCalibrationNpzRequest) -> dict[str, Any]:
    try:
        res = session.load_hardware_calibration_npz(
            path=req.path,
            slm_node_id=req.slm_node_id,
            sync_project_params=req.sync_project_params,
        )
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res.get("snapshot"):
        await ws_hub.broadcast(res["snapshot"])
    return res


@app.post("/api/v1/hardware/camera/{node_id}/push-frame")
async def hardware_camera_push_frame(node_id: str, req: ExternalFramePushRequest) -> dict[str, Any]:
    if req.width < 8 or req.height < 8 or req.width > 8192 or req.height > 8192:
        raise HTTPException(status_code=400, detail="Frame dimensions must be within [8, 8192].")
    try:
        raw_bytes = base64.b64decode(req.adu_u16_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc
    expected_bytes = req.width * req.height * 2
    if len(raw_bytes) != expected_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected_bytes} bytes for {req.width}x{req.height} uint16, got {len(raw_bytes)}.",
        )
    arr = np.frombuffer(raw_bytes, dtype="<u2").reshape((req.height, req.width))
    try:
        snap = session.push_external_camera_frame(
            camera_node_id=node_id,
            adu_u16=arr,
            bit_depth=req.bit_depth,
            exposure_ms=req.exposure_ms,
            applied_slm_revision=req.applied_slm_revision,
            frames_averaged=req.frames_averaged,
            raw_peak_adu=req.raw_peak_adu,
            temporal_noise_std=req.temporal_noise_std,
            analog_gain=req.analog_gain,
            roi_px=req.roi_px,
            dark_subtracted=req.dark_subtracted,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.post("/api/v1/session/calibrate-probes")
async def session_calibrate_probes(req: CalibrateProbesRequest | None = None) -> dict[str, Any]:
    body = req or CalibrateProbesRequest()
    try:
        res = session.calibrate_as_built_from_probes(
            slm_node_id=body.slm_node_id,
            camera_node_id=body.camera_node_id,
            infer_node_id=body.infer_node_id,
            probe_tilt_mrad=body.probe_tilt_mrad,
            probe_defocus_diopter=body.probe_defocus_diopter,
            commit=body.commit,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res.get("snapshot"):
        await ws_hub.broadcast(res["snapshot"])
    return res


@app.post("/api/v1/session/synthesize-target")
async def session_synthesize_target(req: SynthesizeTargetRequest | None = None) -> dict[str, Any]:
    body = req or SynthesizeTargetRequest()
    try:
        res = session.synthesize_slm_for_target(
            target_spec=body.target_spec,
            slm_node_id=body.slm_node_id,
            camera_node_id=body.camera_node_id,
            steps=body.steps,
            lr=body.lr,
            grid_size=body.grid_size,
            commit=body.commit,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res.get("snapshot"):
        await ws_hub.broadcast(res["snapshot"])
    return res


@app.post("/api/v1/session/escalation")
async def session_post_escalation(req: HumanEscalationRequest) -> dict[str, Any]:
    try:
        snap = session.post_human_escalation(
            title=req.title,
            reason=req.reason,
            node_id=req.node_id,
            knob_instruction=req.knob_instruction,
            severity=req.severity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await ws_hub.broadcast(snap)
    return snap


@app.delete("/api/v1/session/escalation")
async def session_clear_escalation() -> dict[str, Any]:
    snap = session.clear_human_escalation()
    await ws_hub.broadcast(snap)
    return snap


# ----------------------------------------------------------------------
# Pluggable Read-Only Evaluator Toolbox (`C_toolbox`, T1-T4)
# ----------------------------------------------------------------------


@app.get("/api/v1/evals")
def api_list_evaluators() -> dict[str, Any]:
    return session.list_evaluators()


@app.post("/api/v1/evals/run")
def api_run_evaluator(req: EvalRunRequest) -> dict[str, Any]:
    try:
        return session.run_evaluator(req.evaluator, params=req.params, as_gate=req.as_gate)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/evals/selftest")
def api_selftest_evaluator(req: EvalSelftestRequest) -> dict[str, Any]:
    return session.selftest_evaluator(req.evaluator, require_selftest=req.require_selftest)


@app.post("/api/v1/evals/register")
def api_register_evaluator(req: EvalRegisterRequest) -> dict[str, Any]:
    try:
        return session.register_evaluator(source_code=req.source_code, overwrite=req.overwrite)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/v1/evals/{name}")
def api_unregister_evaluator(name: str) -> dict[str, Any]:
    try:
        return session.unregister_evaluator(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/api/v1/session/ws")
async def session_websocket(ws: WebSocket) -> None:
    await ws_hub.connect(ws)
    try:
        await ws.send_json({"type": "session_snapshot", "data": session.get_snapshot()})
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        ws_hub.disconnect(ws)
    except Exception:
        ws_hub.disconnect(ws)


# ----------------------------------------------------------------------
# MCP (Model Context Protocol) JSON-RPC 2.0 HTTP Endpoint for Agents
# ----------------------------------------------------------------------

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_component_registry",
        "description": "List available optical component kinds, ports, default params, and physical parameter bounds.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_bench_state",
        "description": "Get full current optical bench project (nodes, constraints, solved poses, beam segments, Gaussian results, BOM). Prefer get_bench_digest for compact summaries.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_bench_digest",
        "description": "Get a compact, stage-aware optical bench digest (revision, solve/DoF, nodes, constraints, beam/escaped rays, triage, hardware sync, warnings).",
        "inputSchema": {
            "type": "object",
            "properties": {"target_node_id": {"type": "string"}},
        },
    },
    {
        "name": "get_bench_diff",
        "description": "Get semantic diff of bench edits made since since_revision (e.g. concurrent human UI edits).",
        "inputSchema": {
            "type": "object",
            "required": ["since_revision"],
            "properties": {"since_revision": {"type": "integer"}},
        },
    },
    {
        "name": "apply_bench_transaction",
        "description": "Atomically validate and optionally apply a closed list of Bench IR ops (supports dry_run=true pre-validation and expected_revision optimistic lock).",
        "inputSchema": BenchTransactionRequest.model_json_schema(),
    },
    {
        "name": "add_component",
        "description": "Instantiate and place an optical component from the component registry onto the shared optical bench.",
        "inputSchema": {
            "type": "object",
            "required": ["kind"],
            "properties": {
                "kind": {"type": "string", "enum": list(get_args(InstrumentKind))},
                "id": {"type": "string"},
                "pose": {"type": "object"},
                "fixed": {"type": "boolean"},
                "params": {"type": "object", "additionalProperties": {"type": "number"}},
                "auto_table_plane": {"type": "boolean"},
            },
        },
    },
    {
        "name": "patch_component",
        "description": "Update pose, fixed flag, or optical physical parameters (e.g. focal_length_mm, wavelength_nm, waist_radius_mm) of an existing component and broadcast live to the UI.",
        "inputSchema": {
            "type": "object",
            "required": ["node_id"],
            "properties": {
                "node_id": {"type": "string"},
                "pose": {"type": "object"},
                "fixed": {"type": "boolean"},
                "params": {"type": "object", "additionalProperties": {"type": "number"}},
                "error_spec": {"type": "object"},
                "geometry_mode": {"type": "string", "enum": ["transmissive", "reflective"]},
                "modulation_mode": {"type": "string", "enum": ["phase", "amplitude"]},
                "phase_layers": {"type": "array"},
            },
        },
    },
    {
        "name": "align_to_target",
        "description": "In design stage, aim a laser or reflector at a target, or place a target on a selected outgoing branch. Keeps existing constraints and SLM settings.",
        "inputSchema": AlignToTargetRequest.model_json_schema(),
    },
    {
        "name": "remove_component",
        "description": "Remove an optical component and its attached constraints from the shared bench.",
        "inputSchema": {
            "type": "object",
            "required": ["node_id"],
            "properties": {"node_id": {"type": "string"}},
        },
    },
    {
        "name": "add_constraint",
        "description": "Add a descriptive geometric constraint (table_plane, position_pin, coaxial, axial_distance, mirror_reflection) and solve. For mirror_reflection, bend_angle_deg = 180 - 2 * incidence_angle_deg.",
        "inputSchema": {
            "type": "object",
            "required": ["type"],
            "properties": {
                "type": {"type": "string", "enum": ["table_plane", "position_pin", "coaxial", "axial_distance", "mirror_reflection"]},
                "node_id": {"type": "string"},
                "height_mm": {"type": "number"},
                "snap_grid_mm": {"type": "number"},
                "x_mm": {"type": "number"},
                "y_mm": {"type": "number"},
                "z_mm": {"type": "number"},
                "node_a": {"type": "string"},
                "port_a": {"type": "string"},
                "node_b": {"type": "string"},
                "port_b": {"type": "string"},
                "anti_parallel": {"type": "boolean"},
                "distance_mm": {"type": "number"},
                "in_node": {"type": "string"},
                "in_port": {"type": "string"},
                "mirror_node": {"type": "string"},
                "mirror_port": {"type": "string"},
                "out_node": {"type": "string"},
                "out_port": {"type": "string"},
                "bend_angle_deg": {"type": "number"},
                "weight": {"type": "number"},
            },
        },
    },
    {
        "name": "patch_constraint",
        "description": "Enable/suppress a constraint or update its geometric parameters (distance_mm, bend_angle_deg, height_mm, snap_grid_mm, x_mm/y_mm/z_mm). Pass null for bend_angle_deg, snap_grid_mm, or z_mm to clear.",
        "inputSchema": {
            "type": "object",
            "required": ["constraint_id"],
            "properties": {
                "constraint_id": {"type": "string"},
                "enabled": {"type": "boolean"},
                "distance_mm": {"type": "number"},
                "bend_angle_deg": {"type": ["number", "null"]},
                "height_mm": {"type": "number"},
                "snap_grid_mm": {"type": ["number", "null"]},
                "x_mm": {"type": "number"},
                "y_mm": {"type": "number"},
                "z_mm": {"type": ["number", "null"]},
                "weight": {"type": "number"},
            },
        },
    },
    {
        "name": "remove_constraint",
        "description": "Delete a geometric constraint by ID.",
        "inputSchema": {
            "type": "object",
            "required": ["constraint_id"],
            "properties": {"constraint_id": {"type": "string"}},
        },
    },
    {
        "name": "evaluate_beam_merit",
        "description": "Evaluate target detector/component spot radius, waist offset, transmission, and first-order sensitivities d(spot)/d(param).",
        "inputSchema": {
            "type": "object",
            "properties": {"target_node_id": {"type": "string"}},
        },
    },
    {
        "name": "analyze_tolerance",
        "description": "Run augmented ABCD tolerance sensitivity ranking (Tornado) and Monte Carlo spot diagram across the current bench.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "num_trials": {"type": "integer"},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": "simulate_camera_frame",
        "description": "Simulate 2D camera sensor ADU frame in 'auto_roi', 'full_sensor', or 'custom_fov' mode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "grid_size": {"type": "integer"},
                "seed": {"type": "integer"},
                "view_mode": {"type": "string", "enum": ["auto_roi", "full_sensor", "pixel_1to1", "custom_fov"]},
                "custom_fov_mm": {"type": "number"},
                "roi_cx_mm": {"type": "number"},
                "roi_cy_mm": {"type": "number"},
                "physics_engine": {"type": "string", "enum": ["gaussian", "diffraction"]},
                "target_node_id": {"type": "string"},
            },
        },
    },
    {
        "name": "slm_get_preview",
        "description": "Synthesize and return current SLM phase/amplitude pattern, slice, and effective tilt/focal power.",
        "inputSchema": {
            "type": "object",
            "required": ["node_id"],
            "properties": {
                "node_id": {"type": "string"},
                "nx": {"type": "integer"},
                "ny": {"type": "integer"},
            },
        },
    },
    {
        "name": "slm_set_phase",
        "description": "Programmatically load a 2D phase array directly onto an SLM (equivalent to slm.set_phase()) and sync UI.",
        "inputSchema": {
            "type": "object",
            "required": ["node_id", "phase"],
            "properties": {
                "node_id": {"type": "string"},
                "phase": {"type": "array"},
                "wrap": {"type": "boolean"},
                "layer_id": {"type": "string"},
                "replace": {"type": "boolean"},
                "label": {"type": "string"},
            },
        },
    },
    {
        "name": "slm_set_layers",
        "description": "Replace the SLM PhaseLayer stack (grating, lens, vortex, zernike, custom) and recompute beam.",
        "inputSchema": {
            "type": "object",
            "required": ["node_id", "layers"],
            "properties": {
                "node_id": {"type": "string"},
                "layers": {"type": "array"},
            },
        },
    },
    {
        "name": "undo",
        "description": "Undo the latest optical bench edit and sync UI.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "redo",
        "description": "Redo a previously undone optical bench edit and sync UI.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_projects",
        "description": "List all saved optical bench projects on disk.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "create_new_project",
        "description": "Create a new named optical bench project from 'empty', 'laser_lens_camera', or '4f_folded' template.",
        "inputSchema": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {"type": "string"},
                "template": {"type": "string", "enum": ["empty", "laser_lens_camera", "4f_folded"]},
                "bench": {"type": "object"},
            },
        },
    },
    {
        "name": "rename_project",
        "description": "Rename the active optical bench project.",
        "inputSchema": {
            "type": "object",
            "required": ["name"],
            "properties": {"name": {"type": "string"}},
        },
    },
    {
        "name": "open_project",
        "description": "Open a previously saved project by project_id.",
        "inputSchema": {
            "type": "object",
            "required": ["project_id"],
            "properties": {"project_id": {"type": "string"}},
        },
    },
    {
        "name": "set_workflow_stage",
        "description": "Switch the non-destructive Lightroom-style workflow stage ('design' | 'align' | 'live'). Outside 'design', nominal CAD poses and constraints are frozen.",
        "inputSchema": {
            "type": "object",
            "required": ["stage"],
            "properties": {
                "stage": {"type": "string", "enum": ["design", "align", "live"]},
            },
        },
    },
    {
        "name": "get_alignment_triage",
        "description": "Compute physical alignment triage separating human_must_adjust (clipping / out-of-budget), slm_absorbable, twin_absorbable, and benign components.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_node_id": {"type": "string"},
            },
        },
    },
    {
        "name": "apply_slm_alignment_compensation",
        "description": "Apply closed-form grating/lens phase layers onto the active SLM to absorb residual beam decenter and defocus within Nyquist blaze budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slm_node_id": {"type": "string"},
                "target_node_id": {"type": "string"},
            },
        },
    },
    {
        "name": "configure_hardware_bridge",
        "description": "Configure live hardware stream mode: 'twin_sim', 'virtual_rig' (hidden ground-truth offsets), 'local_driver' (in-process SLM/Camera hardware adapters), or 'external_stream' (HTTP camera frames).",
        "inputSchema": {
            "type": "object",
            "required": ["mode"],
            "properties": {
                "mode": {"type": "string", "enum": ["twin_sim", "virtual_rig", "local_driver", "external_stream"]},
                "rig_seed": {"type": "integer"},
                "rig_truth_offsets": {"type": "object"},
                "slm_driver_spec": {"type": "string"},
                "camera_driver_spec": {"type": "string"},
                "slm_driver_kwargs": {"type": "object"},
                "camera_driver_kwargs": {"type": "object"},
            },
        },
    },
    {
        "name": "set_slm_hardware_correction",
        "description": "Load or clear an SLM static base phase correction map (from vendor 8-bit grayscale BMP, 2D radians array, or v_2pi LUT calibration).",
        "inputSchema": {
            "type": "object",
            "required": ["node_id"],
            "properties": {
                "node_id": {"type": "string"},
                "bmp_path": {"type": "string"},
                "bmp_b64": {"type": "string"},
                "phase_rad": {"type": "array"},
                "v_2pi": {"type": "integer"},
                "label": {"type": "string"},
                "clear": {"type": "boolean"},
            },
        },
    },
    {
        "name": "configure_hardware_camera",
        "description": "Configure in-process local_driver camera exposure_ms, analog_gain, digital_gain, auto_exposure=False, ROI (x0,y0,w,h), and frames_to_average.",
        "inputSchema": HardwareCameraConfigRequest.model_json_schema(),
    },
    {
        "name": "auto_expose_hardware_camera",
        "description": "Run ROI-aware safe auto-exposure on the active local_driver camera (ignoring off-ROI zero-order saturation and raising SaturationError if physical ND attenuation is needed).",
        "inputSchema": HardwareCameraAutoExposeRequest.model_json_schema(),
    },
    {
        "name": "capture_hardware_dark_frame",
        "description": "Capture or clear a dark reference frame on the active local_driver camera at the current exposure and gain.",
        "inputSchema": HardwareCameraDarkFrameRequest.model_json_schema(),
    },
    {
        "name": "load_hardware_calibration_npz",
        "description": "Load a setup.npz SLM-Camera Fourier & wavefront calibration archive (M, b, phase_correction, wavelength, pitches).",
        "inputSchema": LoadCalibrationNpzRequest.model_json_schema(),
    },
    {
        "name": "capture_hardware_frame",
        "description": "Capture a 2D camera frame from the configured hardware bridge (twin_sim, virtual_rig, or external_stream).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "grid_size": {"type": "integer"},
                "view_mode": {"type": "string", "enum": ["auto_roi", "full_sensor", "pixel_1to1", "custom_fov", "woi"]},
                "physics_engine": {"type": "string", "enum": ["gaussian", "diffraction"]},
                "target_node_id": {"type": "string"},
            },
        },
    },
    {
        "name": "calibrate_as_built_from_probes",
        "description": "Run a 5-frame SLM-Cam probe sweep to invert empirical Jacobian and as-built static offsets (dx_mm, dy_mm, dz_mm) into error_spec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slm_node_id": {"type": "string"},
                "camera_node_id": {"type": "string"},
                "infer_node_id": {"type": "string"},
                "probe_tilt_mrad": {"type": "number"},
                "probe_defocus_diopter": {"type": "number"},
                "commit": {"type": "boolean"},
            },
        },
    },
    {
        "name": "synthesize_slm_for_target",
        "description": "Optimize SLM phase pattern on the calibrated as-built bench twin for a target intensity (diffraction_limited_spot, spot_array, top_hat, vortex_ring).",
        "inputSchema": {
            "type": "object",
            "required": ["target_spec"],
            "properties": {
                "target_spec": {"type": "object"},
                "slm_node_id": {"type": "string"},
                "camera_node_id": {"type": "string"},
                "steps": {"type": "integer"},
                "lr": {"type": "number"},
                "grid_size": {"type": "integer"},
                "commit": {"type": "boolean"},
            },
        },
    },
    {
        "name": "request_human_intervention",
        "description": "Raise an explicit human-in-the-loop alignment escalation banner in the UI with physical knob instructions.",
        "inputSchema": {
            "type": "object",
            "required": ["title", "reason"],
            "properties": {
                "title": {"type": "string"},
                "reason": {"type": "string"},
                "node_id": {"type": "string"},
                "knob_instruction": {"type": "string"},
                "severity": {"type": "string", "enum": ["critical", "warning", "info"]},
            },
        },
    },
    {
        "name": "clear_human_intervention",
        "description": "Clear the active human-in-the-loop alignment escalation banner.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_hardware_selftest",
        "description": "Run executable SLM/Camera hardware contract checks (shape, quantization, base correction, auto_exposure=False, dark-frame lock, optional live grating smoke test).",
        "inputSchema": HardwareSelftestRequest.model_json_schema(),
    },
    {
        "name": "list_evaluators",
        "description": "List built-in and registered pluggable read-only evaluators (`C_toolbox`).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_evaluator",
        "description": "Execute a read-only evaluator against the active bench snapshot with provenance (`project_id`, `revision`, `slm_phase_revision`).",
        "inputSchema": EvalRunRequest.model_json_schema(),
    },
]


class MCPRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: int | str | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


@app.post("/api/v1/mcp")
async def mcp_endpoint(req: MCPRequest) -> dict[str, Any]:
    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req.id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req.id, "error": {"code": code, "message": message}}

    if req.method == "initialize":
        return ok(
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "optilab-cad-mcp", "version": __version__},
            }
        )
    if req.method == "notifications/initialized":
        return ok({})
    if req.method == "tools/list":
        return ok({"tools": MCP_TOOLS})
    if req.method != "tools/call":
        return err(-32601, f"Unknown MCP method '{req.method}'.")

    tool_name = req.params.get("name")
    args = req.params.get("arguments") or {}
    mutated = False
    try:
        if tool_name == "list_component_registry":
            data: Any = {"components": COMPONENT_REGISTRY}
        elif tool_name == "get_bench_state":
            data = session.get_snapshot()
        elif tool_name == "get_bench_digest":
            data = session.get_digest(target_node_id=args.get("target_node_id"))
        elif tool_name == "get_bench_diff":
            data = session.get_diff(since_revision=int(args["since_revision"]))
        elif tool_name == "apply_bench_transaction":
            tx_req = BenchTransactionRequest.model_validate(args)
            data = session.apply_transaction(
                tx_req.ops,
                dry_run=tx_req.dry_run,
                expected_revision=tx_req.expected_revision,
                expected_project_id=tx_req.expected_project_id,
                action_label=tx_req.action_label,
                include_snapshot=tx_req.include_snapshot,
            )
            mutated = not tx_req.dry_run
        elif tool_name == "add_component":
            add_req = SessionNodeAddRequest.model_validate(args)
            data = session.add_node(
                kind=add_req.kind,
                node_id=add_req.id,
                pose=add_req.pose,
                fixed=add_req.fixed,
                params=add_req.params,
                auto_table_plane=add_req.auto_table_plane,
            )
            mutated = True
        elif tool_name == "patch_component":
            patch = SessionNodePatchRequest.model_validate(args)
            data = session.patch_node(node_id=args["node_id"], **patch.model_dump())
            mutated = True
        elif tool_name == "align_to_target":
            data = session.align_to_target(**AlignToTargetRequest.model_validate(args).model_dump())
            mutated = True
        elif tool_name == "remove_component":
            data = session.remove_node(args["node_id"])
            mutated = True
        elif tool_name == "add_constraint":
            data = session.add_constraint(args)
            mutated = True
        elif tool_name == "patch_constraint":
            data = session.patch_constraint(
                constraint_id=args["constraint_id"],
                enabled=args.get("enabled"),
                distance_mm=args.get("distance_mm"),
                bend_angle_deg=args.get("bend_angle_deg"),
                clear_bend_angle=("bend_angle_deg" in args and args["bend_angle_deg"] is None),
                height_mm=args.get("height_mm"),
                snap_grid_mm=args.get("snap_grid_mm"),
                clear_snap_grid=("snap_grid_mm" in args and args["snap_grid_mm"] is None),
                x_mm=args.get("x_mm"),
                y_mm=args.get("y_mm"),
                z_mm=args.get("z_mm"),
                clear_z=("z_mm" in args and args["z_mm"] is None),
                weight=args.get("weight"),
            )
            mutated = True
        elif tool_name == "remove_constraint":
            data = session.remove_constraint(args["constraint_id"])
            mutated = True
        elif tool_name == "evaluate_beam_merit":
            data = session.evaluate_merit_and_sensitivity(target_node_id=args.get("target_node_id"))
        elif tool_name == "analyze_tolerance":
            data = session.analyze_tolerance(
                num_trials=int(args.get("num_trials", 200)),
                seed=int(args.get("seed", 42)),
            )
        elif tool_name == "simulate_camera_frame":
            data = session.simulate_camera_frame(
                grid_size=int(args.get("grid_size", 80)),
                seed=int(args.get("seed", 42)),
                view_mode=str(args.get("view_mode", "auto_roi")),
                custom_fov_mm=args.get("custom_fov_mm"),
                roi_cx_mm=float(args.get("roi_cx_mm", 0.0)),
                roi_cy_mm=float(args.get("roi_cy_mm", 0.0)),
                physics_engine=str(args.get("physics_engine", "gaussian")),
                target_node_id=args.get("target_node_id"),
            )
        elif tool_name == "slm_get_preview":
            data = session.synthesize_slm_preview(
                node_id=args["node_id"],
                nx=int(args.get("nx", 128)),
                ny=int(args.get("ny", 128)),
            )
        elif tool_name == "slm_set_phase":
            slm = session.get_slm(args["node_id"])
            slm.set_phase(
                args["phase"],
                wrap=bool(args.get("wrap", True)),
                layer_id=str(args.get("layer_id", "custom")),
                replace=bool(args.get("replace", True)),
                label=str(args.get("label", "mcp_set_phase")),
            )
            data = session.get_snapshot()
            mutated = True
        elif tool_name == "slm_set_layers":
            data = session.set_slm_layers(args["node_id"], args["layers"])
            mutated = True
        elif tool_name == "undo":
            data = session.undo()
            mutated = True
        elif tool_name == "redo":
            data = session.redo()
            mutated = True
        elif tool_name == "list_projects":
            data = {"projects": session.list_projects()}
        elif tool_name == "create_new_project":
            data = session.new_project(
                name=args["name"],
                template=args.get("template", "empty"),
                bench=args.get("bench"),
            )
            mutated = True
        elif tool_name == "rename_project":
            data = session.rename_project(name=args["name"])
            mutated = True
        elif tool_name == "open_project":
            data = session.open_project(project_id=args["project_id"])
            mutated = True
        elif tool_name == "set_workflow_stage":
            data = session.set_workflow_stage(stage=args["stage"])
            mutated = True
        elif tool_name == "get_alignment_triage":
            data = session.run_alignment_triage(target_node_id=args.get("target_node_id"))
        elif tool_name == "apply_slm_alignment_compensation":
            data = session.apply_slm_triage_compensation(
                slm_node_id=args.get("slm_node_id"),
                target_node_id=args.get("target_node_id"),
            )
            mutated = True
        elif tool_name == "configure_hardware_bridge":
            data = session.configure_hardware_bridge(
                mode=args["mode"],
                rig_seed=int(args.get("rig_seed", 2026)),
                rig_truth_offsets=args.get("rig_truth_offsets"),
                slm_driver_spec=args.get("slm_driver_spec"),
                camera_driver_spec=args.get("camera_driver_spec"),
                slm_driver_kwargs=args.get("slm_driver_kwargs"),
                camera_driver_kwargs=args.get("camera_driver_kwargs"),
            )
            mutated = True
        elif tool_name == "set_slm_hardware_correction":
            data = session.set_slm_hardware_correction(
                node_id=args["node_id"],
                bmp_path=args.get("bmp_path"),
                bmp_b64=args.get("bmp_b64"),
                phase_rad=args.get("phase_rad"),
                v_2pi=args.get("v_2pi"),
                label=args.get("label"),
                clear=bool(args.get("clear", False)),
            )
            mutated = True
        elif tool_name == "configure_hardware_camera":
            data = session.configure_hardware_camera(
                **HardwareCameraConfigRequest.model_validate(args).model_dump()
            )
            mutated = True
        elif tool_name == "auto_expose_hardware_camera":
            data = session.auto_expose_hardware_camera(
                **HardwareCameraAutoExposeRequest.model_validate(args).model_dump()
            )
            mutated = True
        elif tool_name == "capture_hardware_dark_frame":
            data = session.capture_hardware_dark_frame(
                **HardwareCameraDarkFrameRequest.model_validate(args).model_dump()
            )
            mutated = True
        elif tool_name == "load_hardware_calibration_npz":
            data = session.load_hardware_calibration_npz(
                **LoadCalibrationNpzRequest.model_validate(args).model_dump()
            )
            mutated = True
        elif tool_name == "capture_hardware_frame":
            data = session.capture_hardware_frame(
                grid_size=int(args.get("grid_size", 80)),
                view_mode=str(args.get("view_mode", "auto_roi")),
                physics_engine=str(args.get("physics_engine", "gaussian")),
                target_node_id=args.get("target_node_id"),
            )
        elif tool_name == "calibrate_as_built_from_probes":
            data = session.calibrate_as_built_from_probes(
                slm_node_id=args.get("slm_node_id"),
                camera_node_id=args.get("camera_node_id"),
                infer_node_id=args.get("infer_node_id"),
                probe_tilt_mrad=float(args.get("probe_tilt_mrad", 1.5)),
                probe_defocus_diopter=float(args.get("probe_defocus_diopter", 0.0015)),
                commit=bool(args.get("commit", True)),
            )
            mutated = True
        elif tool_name == "synthesize_slm_for_target":
            data = session.synthesize_slm_for_target(
                target_spec=args.get("target_spec") or {"kind": "diffraction_limited_spot"},
                slm_node_id=args.get("slm_node_id"),
                camera_node_id=args.get("camera_node_id"),
                steps=int(args.get("steps", 45)),
                lr=float(args.get("lr", 0.32)),
                grid_size=int(args.get("grid_size", 96)),
                commit=bool(args.get("commit", True)),
            )
            mutated = True
        elif tool_name == "request_human_intervention":
            data = session.post_human_escalation(
                title=args["title"],
                reason=args["reason"],
                node_id=args.get("node_id"),
                knob_instruction=args.get("knob_instruction", ""),
                severity=args.get("severity", "critical"),
            )
            mutated = True
        elif tool_name == "clear_human_intervention":
            data = session.clear_human_escalation()
            mutated = True
        elif tool_name == "run_hardware_selftest":
            st_req = HardwareSelftestRequest.model_validate(args)
            data = session.run_hardware_selftest(
                slm_driver_spec=st_req.slm_driver_spec,
                camera_driver_spec=st_req.camera_driver_spec,
                slm_driver_kwargs=st_req.slm_driver_kwargs,
                camera_driver_kwargs=st_req.camera_driver_kwargs,
                live_smoke=st_req.live_smoke,
                smoke_tilt_mrad=st_req.smoke_tilt_mrad,
                smoke_roi_px=st_req.smoke_roi_px,
            )
        elif tool_name == "list_evaluators":
            data = session.list_evaluators()
        elif tool_name == "run_evaluator":
            ev_req = EvalRunRequest.model_validate(args)
            data = session.run_evaluator(ev_req.evaluator, params=ev_req.params, as_gate=ev_req.as_gate)
        else:
            return err(-32602, f"Unknown tool '{tool_name}'.")
    except (KeyError, ValueError, RuntimeError) as exc:
        return ok(
            {
                "isError": True,
                "content": [{"type": "text", "text": str(exc)}],
            }
        )

    if mutated and isinstance(data, dict):
        bcast = (
            data.get("snapshot")
            if isinstance(data.get("snapshot"), dict)
            else (data if "project" in data else session.get_snapshot())
        )
        await ws_hub.broadcast(bcast)
    return ok({"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]})


# ----------------------------------------------------------------------
# Optional Single-Port Static Web UI Serving (for one-prompt deployments)
# ----------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_root_or_discovery() -> Any:
    ui_dir = _resolve_static_ui_dir()
    if ui_dir is not None:
        return FileResponse(ui_dir / "index.html")
    return {
        "service": "optilab",
        "version": __version__,
        "ui_served": False,
        "join_url": "/JOIN.md",
        "health_url": "/api/v1/health",
        "hint": "Build frontend (`npm --prefix frontend run build`) for single-port UI, or run Vite dev server.",
    }


@app.get("/{full_path:path}", include_in_schema=False)
def serve_static_ui_asset(full_path: str) -> Any:
    if full_path.startswith("api/") or full_path == "api":
        raise HTTPException(status_code=404, detail=f"Unknown API route '/{full_path}'.")
    ui_dir = _resolve_static_ui_dir()
    if ui_dir is None:
        raise HTTPException(status_code=404, detail="Not found.")
    candidate = (ui_dir / full_path).resolve()
    if candidate.is_file() and candidate.is_relative_to(ui_dir):
        return FileResponse(candidate)
    return FileResponse(ui_dir / "index.html")
