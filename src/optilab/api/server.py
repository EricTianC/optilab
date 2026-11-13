"""FastAPI REST, WebSocket, and MCP server for OptiLab CAD & collaborative Agents."""

from __future__ import annotations

import json
import math
from typing import Any, Literal
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch

from optilab import __version__
from optilab.api.session import (
    COMPONENT_REGISTRY,
    SharedProjectSession,
    build_assembly_from_dicts,
    compute_bom_items,
)
from optilab.sim.diffraction import WavefieldGrid
from optilab.sim.gaussian import propagate_gaussian_workbench
from optilab.twin.slm_camera import (
    AlignmentErrorConfig,
    CameraSensorModel,
    SLMCameraOptimizer,
    SLMHardwareModel,
)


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
    kind: Literal["laser", "lens", "mirror", "slm", "camera"]
    pose: PoseModel = Field(default_factory=PoseModel)
    fixed: bool = False
    params: dict[str, float] = Field(default_factory=dict)
    error_spec: dict[str, float] | None = None


class ConstraintSpec(BaseModel):
    id: str | None = None
    type: Literal["table_plane", "coaxial", "axial_distance", "mirror_reflection"]
    enabled: bool = True
    node_id: str | None = None
    height_mm: float = 100.0
    snap_grid_mm: float | None = None
    node_a: str | None = None
    port_a: str | None = None
    node_b: str | None = None
    port_b: str | None = None
    anti_parallel: bool = True
    distance_mm: float | None = None
    in_node: str | None = None
    in_port: str | None = None
    mirror_node: str | None = None
    mirror_port: str | None = None
    out_node: str | None = None
    out_port: str | None = None
    bend_angle_deg: float | None = None
    weight: float = 1.0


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


class SLMOptimizeRequest(BaseModel):
    nx: int = 96
    ny: int = 96
    dx_um: float = 25.0
    wavelength_nm: float = 632.8
    target_mode: Literal["single_spot", "dual_spot", "vortex"] = "single_spot"
    bit_depth: int = 8
    fill_factor: float = 0.92
    crosstalk_sigma_px: float = 0.45
    lens_decenter_x_mm: float = 0.4
    lens_decenter_y_mm: float = -0.3
    lens_defocus_mm: float = 4.0
    zernike_coeffs_rad: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 1.0, 1.4, -0.7, 0.0, 0.5, 0.9]
    )
    steps: int = 60
    lr: float = 0.25


class SessionProjectPutRequest(BaseModel):
    version: str = "1.0"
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


class SessionNodeAddRequest(BaseModel):
    kind: Literal["laser", "lens", "mirror", "slm", "camera"]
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


class SessionConstraintPatchRequest(BaseModel):
    enabled: bool | None = None
    distance_mm: float | None = None
    bend_angle_deg: float | None = None
    weight: float | None = None


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }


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
        segments = assembly.trace_optical_axis(source_id=req.trace_source_id) if has_laser else []
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "report": report.to_dict(),
        "segments": [s.to_dict() for s in segments],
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


@app.post("/api/v1/twin/optimize-slm")
def optimize_slm(req: SLMOptimizeRequest) -> dict[str, Any]:
    grid = WavefieldGrid(
        nx=req.nx,
        ny=req.ny,
        dx_um=req.dx_um,
        wavelength_nm=req.wavelength_nm,
    )
    slm = SLMHardwareModel(
        nx=req.nx,
        ny=req.ny,
        pixel_pitch_um=req.dx_um,
        bit_depth=req.bit_depth,
        fill_factor=req.fill_factor,
        crosstalk_sigma_px=req.crosstalk_sigma_px,
    )
    cam = CameraSensorModel(nx=req.nx, ny=req.ny, pixel_pitch_um=req.dx_um)
    err_cfg = AlignmentErrorConfig(
        lens_decenter_x_mm=req.lens_decenter_x_mm,
        lens_decenter_y_mm=req.lens_decenter_y_mm,
        lens_defocus_mm=req.lens_defocus_mm,
        zernike_coeffs_rad=req.zernike_coeffs_rad,
    )
    opt = SLMCameraOptimizer(grid=grid, slm=slm, camera=cam, error_config=err_cfg)

    ideal = opt.ideal_reference_intensity()
    ideal_peak = float(torch.max(ideal).item())
    if req.target_mode == "single_spot":
        target = ideal
    elif req.target_mode == "dual_spot":
        w_spot = 0.068
        r1 = (grid.X + 0.25) ** 2 + grid.Y ** 2
        r2 = (grid.X - 0.25) ** 2 + grid.Y ** 2
        target = 0.5 * ideal_peak * (torch.exp(-2.0 * r1 / (w_spot ** 2)) + torch.exp(-2.0 * r2 / (w_spot ** 2)))
    else:
        r2 = grid.X ** 2 + grid.Y ** 2
        w_v = 0.12
        ring = (2.0 * r2 / (w_v ** 2)) * torch.exp(-2.0 * r2 / (w_v ** 2))
        target = ideal_peak * (ring / (torch.max(ring) + 1e-30))

    res = opt.optimize_wavefront_compensation(
        target_intensity=target,
        steps=req.steps,
        lr=req.lr,
    )
    payload = res.to_dict()
    payload["target_mode"] = req.target_mode
    stride = max(1, req.nx // 64)
    payload["heatmaps"] = {
        "initial_intensity": res.initial_intensity[::stride, ::stride].tolist(),
        "final_intensity": res.final_intensity[::stride, ::stride].tolist(),
        "ideal_intensity": res.ideal_intensity[::stride, ::stride].tolist(),
        "optimized_phase_rad": res.optimized_phase_rad[::stride, ::stride].tolist(),
    }
    return payload


# ----------------------------------------------------------------------
# Collaborative Shared Session & Real-time WebSocket Sync
# ----------------------------------------------------------------------

@app.get("/api/v1/session")
def get_session() -> dict[str, Any]:
    return session.get_snapshot()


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
                "name": req.name,
                "bench": req.bench,
                "nodes": [n.model_dump() for n in req.nodes],
                "constraints": [c.model_dump() for c in req.constraints],
            },
            record_history=req.record_history,
            action_label=req.action_label,
        )
    except (KeyError, ValueError) as exc:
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


@app.patch("/api/v1/session/nodes/{node_id}")
async def session_patch_node(node_id: str, req: SessionNodePatchRequest) -> dict[str, Any]:
    try:
        snap = session.patch_node(
            node_id=node_id,
            pose=req.pose,
            fixed=req.fixed,
            params=req.params,
            error_spec=req.error_spec,
        )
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
        snap = session.add_constraint(req.model_dump())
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



@app.get("/api/v1/session/tolerance")
def session_tolerance(num_trials: int = 200, seed: int = 42) -> dict[str, Any]:
    return session.analyze_tolerance(num_trials=num_trials, seed=seed)


@app.get("/api/v1/session/camera-sim")
def session_camera_sim(grid_size: int = 80, seed: int = 42) -> dict[str, Any]:
    return session.simulate_camera_frame(grid_size=grid_size, seed=seed)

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
        "description": "Get full current optical bench project (nodes, constraints, solved poses, beam segments, Gaussian results, BOM).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "add_component",
        "description": "Instantiate and place an optical component (laser, lens, camera, mirror, slm) onto the shared optical bench.",
        "inputSchema": {
            "type": "object",
            "required": ["kind"],
            "properties": {
                "kind": {"type": "string", "enum": ["laser", "lens", "camera", "mirror", "slm"]},
                "id": {"type": "string"},
                "pose": {"type": "object"},
                "fixed": {"type": "boolean"},
                "params": {"type": "object"},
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
                "params": {"type": "object"},
                "error_spec": {"type": "object"},
            },
        },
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
        "description": "Add a geometric constraint (coaxial, axial_distance, mirror_reflection, table_plane) and solve.",
        "inputSchema": {
            "type": "object",
            "required": ["type"],
            "properties": {
                "type": {"type": "string", "enum": ["table_plane", "coaxial", "axial_distance", "mirror_reflection"]},
                "node_id": {"type": "string"},
                "node_a": {"type": "string"},
                "port_a": {"type": "string"},
                "node_b": {"type": "string"},
                "port_b": {"type": "string"},
                "distance_mm": {"type": "number"},
                "in_node": {"type": "string"},
                "in_port": {"type": "string"},
                "mirror_node": {"type": "string"},
                "mirror_port": {"type": "string"},
                "out_node": {"type": "string"},
                "out_port": {"type": "string"},
                "bend_angle_deg": {"type": "number"},
            },
        },
    },
    {
        "name": "patch_constraint",
        "description": "Enable/suppress a constraint or update axial_distance target distance_mm.",
        "inputSchema": {
            "type": "object",
            "required": ["constraint_id"],
            "properties": {
                "constraint_id": {"type": "string"},
                "enabled": {"type": "boolean"},
                "distance_mm": {"type": "number"},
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
        "description": "Simulate 2D camera sensor ADU frame (shot noise, readout noise, ADC saturation, pixel sampling) and return measurement bias metrics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "grid_size": {"type": "integer"},
                "seed": {"type": "integer"},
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
        elif tool_name == "add_component":
            data = session.add_node(
                kind=args["kind"],
                node_id=args.get("id"),
                pose=args.get("pose"),
                fixed=bool(args.get("fixed", False)),
                params=args.get("params"),
                auto_table_plane=bool(args.get("auto_table_plane", True)),
            )
            mutated = True
        elif tool_name == "patch_component":
            data = session.patch_node(
                node_id=args["node_id"],
                pose=args.get("pose"),
                fixed=args.get("fixed"),
                params=args.get("params"),
                error_spec=args.get("error_spec"),
            )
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
            )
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
        else:
            return err(-32602, f"Unknown tool '{tool_name}'.")
    except (KeyError, ValueError) as exc:
        return ok(
            {
                "isError": True,
                "content": [{"type": "text", "text": str(exc)}],
            }
        )

    if mutated and isinstance(data, dict):
        await ws_hub.broadcast(data)

    return ok({"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]})
