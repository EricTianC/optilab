import { create } from "zustand";
import { cloneProject } from "../domain/commands";
import { createNodeFromRegistry } from "../domain/registry";
import type {
  AlignmentTriageReportDTO,
  AnalysisTab,
  BeamSamplePointDTO,
  BOMItemDTO,
  CameraPhysicsEngine,
  CameraPreviewDTO,
  CameraRawFrame,
  CameraViewMode,
  ConstraintSolveReportDTO,
  ErrorSpecDTO,
  EscapedRayDTO,
  GaussianComponentReportDTO,
  HardwareMode,
  HardwareStatusDTO,
  HumanEscalationDTO,
  InstrumentKind,
  InteractionTool,
  OpticalProject,
  OpticalSegmentDTO,
  Pose6D,
  PhaseLayerDTO,
  ProbeCalibrationResultDTO,
  ProjectTemplateId,
  SavedProjectSummaryDTO,
  SLMGeometryMode,
  SLMModulationMode,
  SLMPreviewDTO,
  ToleranceReportDTO,
  TargetSynthesisResultDTO,
  ViewMode,
  WorkflowStage,
} from "../domain/types";

export function makeLaserLensCameraPreset(): OpticalProject {
  return {
    version: "1.0",
    name: "激光-透镜-相机准直聚焦实例",
    bench: {
      widthMm: 1200,
      heightMm: 900,
      gridPitchMm: 25.0,
      postHeightMm: 100.0,
      unitSystem: "metric",
    },
    nodes: [
      createNodeFromRegistry("laser", "laser1", { x: -200, y: 0, z: 100, rz: 0 }, true),
      createNodeFromRegistry("lens", "lens1", { x: -50, y: 0, z: 100, rz: 0 }, false),
      createNodeFromRegistry("camera", "cam1", { x: 150, y: 0, z: 100, rz: 0 }, false),
    ],
    constraints: [
      { id: "c1", enabled: true, type: "table_plane", node_id: "lens1", height_mm: 100 },
      { id: "c2", enabled: true, type: "table_plane", node_id: "cam1", height_mm: 100 },
      { id: "c3", enabled: true, type: "coaxial", node_a: "laser1", port_a: "out", node_b: "lens1", port_b: "in" },
      { id: "c4", enabled: true, type: "axial_distance", node_a: "laser1", port_a: "out", node_b: "lens1", port_b: "in", distance_mm: 150 },
      { id: "c5", enabled: true, type: "coaxial", node_a: "lens1", port_a: "out", node_b: "cam1", port_b: "in" },
      { id: "c6", enabled: true, type: "axial_distance", node_a: "lens1", port_a: "out", node_b: "cam1", port_b: "in", distance_mm: 200 },
    ],
  };
}

interface SessionSnapshotDTO {
  project_id: string;
  revision: number;
  last_action: string;
  can_undo: boolean;
  can_redo: boolean;
  undo_count: number;
  redo_count: number;
  project: OpticalProject;
  projects: SavedProjectSummaryDTO[];
  solve_report: ConstraintSolveReportDTO | null;
  segments: OpticalSegmentDTO[];
  escaped_rays: EscapedRayDTO[];
  gaussian_result: {
    samples: BeamSamplePointDTO[];
    component_reports: GaussianComponentReportDTO[];
    warnings: string[];
  } | null;
  tolerance_report: ToleranceReportDTO | null;
  camera_preview: CameraPreviewDTO | null;
  slm_previews: Record<string, SLMPreviewDTO>;
  bom_items: BOMItemDTO[];
  triage_report?: AlignmentTriageReportDTO | null;
  hardware_status?: HardwareStatusDTO | null;
  human_escalation?: HumanEscalationDTO | null;
}

interface DragSnapshot {
  nodeId: string;
  before: OpticalProject;
}

interface WorkbenchState {
  projectId: string;
  workflowStage: WorkflowStage;
  project: OpticalProject;
  savedProjects: SavedProjectSummaryDTO[];
  revision: number;
  undoCount: number;
  redoCount: number;
  wsConnected: boolean;
  dragSnapshot: DragSnapshot | null;

  activeTool: InteractionTool;
  placingKind: InstrumentKind | null;
  viewMode: ViewMode;
  drawerOpen: boolean;
  analysisTab: AnalysisTab;
  snapToGrid: boolean;
  showMechanicalFootprint: boolean;
  showToleranceBand: boolean;

  selectedNodeId: string | null;
  selectedConstraintId: string | null;

  segments: OpticalSegmentDTO[];
  escapedRays: EscapedRayDTO[];
  beamSamples: BeamSamplePointDTO[];
  componentReports: GaussianComponentReportDTO[];
  bomItems: BOMItemDTO[];
  simWarnings: string[];
  solveReport: ConstraintSolveReportDTO | null;
  toleranceReport: ToleranceReportDTO | null;
  cameraPreview: CameraPreviewDTO | null;
  cameraRawFrame: CameraRawFrame | null;
  cameraViewMode: CameraViewMode;
  cameraPhysicsEngine: CameraPhysicsEngine;
  cameraTargetNodeId: string | null;
  cameraWoiRectMm: [number, number, number, number] | null;
  cameraDownsample: number;
  cameraCustomFovMm: number;
  cameraGridSize: number;
  cameraSimLoading: boolean;
  cameraWorkloadPending: boolean;
  slmPreviews: Record<string, SLMPreviewDTO>;
  triageReport: AlignmentTriageReportDTO | null;
  hardwareStatus: HardwareStatusDTO | null;
  humanEscalation: HumanEscalationDTO | null;
  lastCalibrationResult: ProbeCalibrationResultDTO | null;
  lastSynthesisResult: TargetSynthesisResultDTO | null;
  operatorRunning: boolean;
  apiBaseUrl: string;
  isSolving: boolean;
  errorMsg: string | null;
  connectSessionWs: () => void;
  setTool: (tool: InteractionTool, placingKind?: InstrumentKind | null) => void;
  setViewMode: (mode: ViewMode) => void;
  setDrawerOpen: (open: boolean) => void;
  setAnalysisTab: (tab: AnalysisTab) => void;
  setSnapToGrid: (snap: boolean) => void;
  setShowMechanicalFootprint: (show: boolean) => void;
  setShowToleranceBand: (show: boolean) => void;
  selectNode: (id: string | null) => void;
  selectConstraint: (id: string | null) => void;

  undo: () => void;
  redo: () => void;
  createNewProject: (name: string, template: ProjectTemplateId, gridPitchMm?: number) => void;
  renameProject: (name: string) => void;
  openSavedProject: (projectId: string) => void;
  duplicateProject: (newName?: string) => void;
  deleteSavedProject: (projectId: string) => void;
  importProjectJson: (raw: string) => void;
  placeComponent: (kind: InstrumentKind, x: number, y: number) => void;
  removeComponent: (id: string) => void;
  beginNodeDrag: (id: string) => void;
  previewNodeDrag: (id: string, x: number, y: number) => void;
  commitNodeDrag: () => void;

  updateNodePose: (id: string, pose: Partial<Pose6D>) => void;
  alignToTarget: (nodeId: string, targetId: string, mode: "aim" | "place_target", branchId?: string) => Promise<void>;
  updateNodeFixed: (id: string, fixed: boolean) => void;
  updateNodeParam: (id: string, key: string, value: number) => void;
  updateNodeErrorSpec: (id: string, errorSpec: Partial<ErrorSpecDTO>) => void;
  addCoaxialConstraint: (nodeA: string, portA: string, nodeB: string, portB: string) => void;
  addAxialDistanceConstraint: (nodeA: string, portA: string, nodeB: string, portB: string, distanceMm: number) => void;
  addMirrorReflectionConstraint: (
    inNode: string,
    inPort: string,
    mirrorNode: string,
    mirrorPort: string,
    outNode: string,
    outPort: string,
    bendAngleDeg?: number | null
  ) => void;
  updateConstraintDistance: (constraintId: string, distanceMm: number) => void;
  updateConstraintBendAngle: (constraintId: string, bendAngleDeg: number | null) => void;
  toggleConstraintEnabled: (constraintId: string) => void;
  removeConstraint: (constraintId: string) => void;

  solveAndSimulate: () => Promise<void>;
  resampleCameraFrame: (seed?: number) => Promise<void>;
  setCameraSimOptions: (opts: {
    viewMode?: CameraViewMode;
    physicsEngine?: CameraPhysicsEngine;
    targetNodeId?: string | null;
    woiRectMm?: [number, number, number, number] | null;
    downsample?: number;
    customFovMm?: number;
    gridSize?: number;
    forceRun?: boolean;
  }) => Promise<void>;
  updateSlmConfig: (
    id: string,
    patch: {
      geometry_mode?: SLMGeometryMode;
      modulation_mode?: SLMModulationMode;
      phase_layers?: PhaseLayerDTO[];
    }
  ) => void;
  setSlmPhaseArray: (id: string, phase: number[][], label?: string) => void;
  setWorkflowStage: (stage: WorkflowStage) => Promise<void>;
  applyTriageCompensation: (slmNodeId?: string) => Promise<void>;
  configureHardwareBridge: (mode: HardwareMode, rigSeed?: number) => Promise<void>;
  runProbeCalibration: (inferNodeId?: string) => Promise<void>;
  runTargetSynthesis: (targetSpec: Record<string, unknown>) => Promise<void>;
  postHumanEscalation: (payload: {
    title: string;
    reason: string;
    node_id?: string | null;
    knob_instruction?: string;
    severity?: "critical" | "warning" | "info";
  }) => Promise<void>;
  clearHumanEscalation: () => Promise<void>;
}

let activeWs: WebSocket | null = null;
let reconnectTimer: number | null = null;
let cameraReqSeq = 0;
function computeLocalBom(project: OpticalProject): BOMItemDTO[] {
  const pitch = Math.max(project.bench.gridPitchMm, 1);
  return project.nodes.map((n) => {
    const hx = Math.round(n.pose.x / pitch);
    const hy = Math.round(n.pose.y / pitch);
    return {
      id: n.id,
      kind: n.kind,
      x_mm: Number(n.pose.x.toFixed(3)),
      y_mm: Number(n.pose.y.toFixed(3)),
      z_mm: Number(n.pose.z.toFixed(3)),
      rz_deg: Number(((n.pose.rz * 180) / Math.PI).toFixed(2)),
      nearest_hole_index: [hx, hy],
      nearest_hole_mm: [Number((hx * pitch).toFixed(2)), Number((hy * pitch).toFixed(2))],
      hole_offset_mm: [
        Number((n.pose.x - hx * pitch).toFixed(3)),
        Number((n.pose.y - hy * pitch).toFixed(3)),
      ],
    };
  });
}

const initialProject = makeLaserLensCameraPreset();

export const useOpticalBenchStore = create<WorkbenchState>((set, get) => {
  const applySnapshot = (snap: SessionSnapshotDTO) => {
    const { selectedNodeId, selectedConstraintId, dragSnapshot, cameraTargetNodeId, projectId } = get();
    if (dragSnapshot) return;
    const nextPid = snap.project_id ?? "laser-lens-camera";
    const switchedProject = nextPid !== projectId;
    const nodeStillExists = selectedNodeId && snap.project.nodes.some((n) => n.id === selectedNodeId);
    const cStillExists =
      selectedConstraintId && snap.project.constraints.some((c) => c.id === selectedConstraintId);
    const targetStillExists =
      !switchedProject && cameraTargetNodeId && snap.project.nodes.some((n) => n.id === cameraTargetNodeId);
    const nextTargetId = targetStillExists ? cameraTargetNodeId : null;
    const hasSegments = (snap.segments ?? []).length > 0;

    let nextDownsample = get().cameraDownsample;
    const nextWoi = switchedProject ? null : get().cameraWoiRectMm;
    if (switchedProject && snap.camera_preview?.sensor) {
      const s = snap.camera_preview.sensor;
      nextDownsample = Math.max(1, Math.ceil(Math.max(s.sensor_res_x, s.sensor_res_y) / 96));
    }

    set({
      projectId: nextPid,
      workflowStage: snap.project.workflow_stage ?? "design",
      project: snap.project,
      savedProjects: snap.projects ?? [],
      revision: snap.revision,
      undoCount: snap.undo_count,
      redoCount: snap.redo_count,
      solveReport: snap.solve_report,
      toleranceReport: snap.tolerance_report ?? null,
      cameraPreview: hasSegments ? get().cameraPreview : null,
      cameraRawFrame: hasSegments ? get().cameraRawFrame : null,
      cameraTargetNodeId: nextTargetId,
      cameraWoiRectMm: nextWoi,
      cameraDownsample: nextDownsample,
      slmPreviews: snap.slm_previews ?? {},
      segments: snap.segments ?? [],
      escapedRays: snap.escaped_rays ?? [],
      beamSamples: snap.gaussian_result?.samples ?? [],
      componentReports: snap.gaussian_result?.component_reports ?? [],
      simWarnings: snap.gaussian_result?.warnings ?? [],
      bomItems: snap.bom_items ?? computeLocalBom(snap.project),
      selectedNodeId: nodeStillExists ? selectedNodeId : (snap.project.nodes[0]?.id ?? null),
      selectedConstraintId: cStillExists ? selectedConstraintId : null,
      triageReport: snap.triage_report ?? null,
      hardwareStatus: snap.hardware_status ?? null,
      humanEscalation: snap.human_escalation ?? null,
      errorMsg: null,
    });
    if (hasSegments && !get().cameraWorkloadPending) {
      void get().resampleCameraFrame(42);
    }
  };

  const sessionRequest = async (path: string, method: string, body?: unknown, throwOnError = false) => {
    const { apiBaseUrl } = get();
    set({ isSolving: true, errorMsg: null });
    try {
      const resp = await fetch(`${apiBaseUrl}${path}`, {
        method,
        headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
      if (!resp.ok) {
        let detail = await resp.text();
        try {
          const parsed = JSON.parse(detail) as { detail?: string };
          if (parsed.detail) detail = parsed.detail;
        } catch {
          // keep text
        }
        throw new Error(detail);
      }
      const snap = (await resp.json()) as SessionSnapshotDTO;
      applySnapshot(snap);
    } catch (err) {
      set({ errorMsg: err instanceof Error ? err.message : String(err) });
      if (throwOnError) throw err;
    } finally {
      set({ isSolving: false });
    }
  };

  return {
    projectId: "laser-lens-camera",
    workflowStage: "design",
    project: initialProject,
    savedProjects: [],
    revision: 1,
    undoCount: 0,
    redoCount: 0,
    wsConnected: false,
    dragSnapshot: null,

    activeTool: "select",
    placingKind: null,
    viewMode: "2d",
    drawerOpen: true,
    analysisTab: "profile",
    snapToGrid: true,
    showMechanicalFootprint: true,
    showToleranceBand: false,

    selectedNodeId: "lens1",
    selectedConstraintId: null,

    segments: [],
    escapedRays: [],
    beamSamples: [],
    componentReports: [],
    bomItems: computeLocalBom(initialProject),
    simWarnings: [],
    solveReport: null,
    toleranceReport: null,
    cameraPreview: null,
    cameraRawFrame: null,
    cameraViewMode: "woi",
    cameraPhysicsEngine: "gaussian",
    cameraTargetNodeId: null,
    cameraWoiRectMm: null,
    cameraDownsample: 32,
    cameraCustomFovMm: 2.0,
    cameraGridSize: 96,
    cameraSimLoading: false,
    cameraWorkloadPending: false,
    slmPreviews: {},
    triageReport: null,
    hardwareStatus: null,
    humanEscalation: null,
    lastCalibrationResult: null,
    lastSynthesisResult: null,
    operatorRunning: false,
    apiBaseUrl: "",
    isSolving: false,
    errorMsg: null,

    connectSessionWs: () => {
      if (activeWs && (activeWs.readyState === WebSocket.OPEN || activeWs.readyState === WebSocket.CONNECTING)) {
        return;
      }
      // Hydrate initial session state immediately over REST too
      void sessionRequest("/api/v1/session", "GET");

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${proto}//${window.location.host}/api/v1/session/ws`;
      const ws = new WebSocket(wsUrl);
      activeWs = ws;

      ws.onopen = () => {
        set({ wsConnected: true });
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data as string) as { type: string; data?: SessionSnapshotDTO };
          if (msg.type === "session_snapshot" && msg.data) {
            applySnapshot(msg.data);
          }
        } catch {
          // ignore ping/non-json frames
        }
      };
      ws.onclose = () => {
        set({ wsConnected: false });
        if (activeWs === ws) activeWs = null;
        if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
        reconnectTimer = window.setTimeout(() => {
          get().connectSessionWs();
        }, 2000);
      };
    },

    setTool: (tool, placingKind = null) => set({ activeTool: tool, placingKind }),
    setViewMode: (viewMode) => set({ viewMode }),
    setDrawerOpen: (drawerOpen) => set({ drawerOpen }),
    setAnalysisTab: (analysisTab) => set({ analysisTab, drawerOpen: true }),
    setSnapToGrid: (snapToGrid) => set({ snapToGrid }),
    setShowMechanicalFootprint: (showMechanicalFootprint) => set({ showMechanicalFootprint }),
    setShowToleranceBand: (showToleranceBand) => set({ showToleranceBand }),

    selectNode: (selectedNodeId) =>
      set({ selectedNodeId, selectedConstraintId: selectedNodeId ? null : get().selectedConstraintId }),
    selectConstraint: (selectedConstraintId) =>
      set({ selectedConstraintId, selectedNodeId: selectedConstraintId ? null : get().selectedNodeId }),

    undo: () => {
      void sessionRequest("/api/v1/session/undo", "POST");
    },

    redo: () => {
      void sessionRequest("/api/v1/session/redo", "POST");
    },

    createNewProject: (name, template, gridPitchMm = 25.0) => {
      void sessionRequest("/api/v1/projects/new", "POST", {
        name,
        template,
        bench: {
          widthMm: 1200,
          heightMm: 900,
          gridPitchMm,
          postHeightMm: 100.0,
          unitSystem: gridPitchMm === 25.4 ? "imperial" : "metric",
        },
      });
    },

    renameProject: (name) => {
      const clean = name.trim();
      if (!clean) return;
      void sessionRequest("/api/v1/session/project/rename", "PATCH", { name: clean });
    },

    openSavedProject: (projectId) => {
      void sessionRequest(`/api/v1/projects/${encodeURIComponent(projectId)}/open`, "POST");
    },

    duplicateProject: (newName) => {
      void sessionRequest("/api/v1/projects/duplicate", "POST", { name: newName ?? null });
    },

    deleteSavedProject: (projectId) => {
      void sessionRequest(`/api/v1/projects/${encodeURIComponent(projectId)}`, "DELETE");
    },

    importProjectJson: (raw) => {
      try {
        const parsed = JSON.parse(raw) as OpticalProject;
        if (!parsed.nodes || !parsed.constraints || !parsed.bench) {
          throw new Error("无效的 .optilab.json 工程结构");
        }
        void sessionRequest("/api/v1/session/project", "PUT", {
          ...parsed,
          record_history: true,
          action_label: "import_project",
        });
      } catch (err) {
        set({ errorMsg: err instanceof Error ? err.message : String(err) });
      }
    },

    placeComponent: (kind, x, y) => {
      const { project, snapToGrid } = get();
      const pitch = project.bench.gridPitchMm;
      const px = snapToGrid ? Math.round(x / pitch) * pitch : x;
      const py = snapToGrid ? Math.round(y / pitch) * pitch : y;
      set({ activeTool: "select", placingKind: null });
      void sessionRequest("/api/v1/session/nodes", "POST", {
        kind,
        pose: { x: px, y: py, z: project.bench.postHeightMm },
        fixed: false,
        auto_table_plane: true,
      });
    },

    removeComponent: (id) => {
      void sessionRequest(`/api/v1/session/nodes/${encodeURIComponent(id)}`, "DELETE");
    },

    beginNodeDrag: (id) => {
      const { project } = get();
      if (get().workflowStage !== "design") return;
      const node = project.nodes.find((n) => n.id === id);
      if (!node || node.fixed) return;
      set({ dragSnapshot: { nodeId: id, before: cloneProject(project) } });
    },

    previewNodeDrag: (id, x, y) => {
      const { project, snapToGrid, dragSnapshot } = get();
      if (!dragSnapshot || dragSnapshot.nodeId !== id) return;
      const pitch = project.bench.gridPitchMm;
      const nx = snapToGrid ? Math.round(x / pitch) * pitch : x;
      const ny = snapToGrid ? Math.round(y / pitch) * pitch : y;
      const updatedNodes = project.nodes.map((n) =>
        n.id === id ? { ...n, pose: { ...n.pose, x: nx, y: ny } } : n
      );
      const nextProject = { ...project, nodes: updatedNodes };
      set({ project: nextProject, bomItems: computeLocalBom(nextProject) });
    },

    commitNodeDrag: () => {
      const { dragSnapshot, project } = get();
      if (!dragSnapshot) return;
      const prevNode = dragSnapshot.before.nodes.find((n) => n.id === dragSnapshot.nodeId);
      const currNode = project.nodes.find((n) => n.id === dragSnapshot.nodeId);
      set({ dragSnapshot: null });
      if (!prevNode || !currNode) return;
      const moved =
        Math.abs(prevNode.pose.x - currNode.pose.x) > 1e-4 ||
        Math.abs(prevNode.pose.y - currNode.pose.y) > 1e-4;
      if (!moved) return;
      void sessionRequest(`/api/v1/session/nodes/${encodeURIComponent(currNode.id)}`, "PATCH", {
        pose: { x: currNode.pose.x, y: currNode.pose.y },
      });
    },

    alignToTarget: (nodeId, targetId, mode, branchId) => {
      const { projectId, revision } = get();
      return sessionRequest("/api/v1/session/align", "POST", {
        node_id: nodeId,
        target_node_id: targetId,
        mode,
        branch_id: branchId,
        project_id: projectId,
        expected_revision: revision,
      }, true);
    },

    updateNodePose: (id, pose) => {
      set((state) => ({
        project: {
          ...state.project,
          nodes: state.project.nodes.map((n) =>
            n.id === id ? { ...n, pose: { ...n.pose, ...pose } } : n
          ),
        },
      }));
      void sessionRequest(`/api/v1/session/nodes/${encodeURIComponent(id)}`, "PATCH", { pose });
    },

    updateNodeFixed: (id, fixed) => {
      set((state) => ({
        project: {
          ...state.project,
          nodes: state.project.nodes.map((n) => (n.id === id ? { ...n, fixed } : n)),
        },
      }));
      void sessionRequest(`/api/v1/session/nodes/${encodeURIComponent(id)}`, "PATCH", { fixed });
    },

    updateNodeParam: (id, key, value) => {
      set((state) => ({
        project: {
          ...state.project,
          nodes: state.project.nodes.map((n) =>
            n.id === id ? { ...n, params: { ...n.params, [key]: value } } : n
          ),
        },
      }));
      void sessionRequest(`/api/v1/session/nodes/${encodeURIComponent(id)}`, "PATCH", {
        params: { [key]: value },
      });
    },

    updateNodeErrorSpec: (id, errorSpec) => {
      set((state) => ({
        project: {
          ...state.project,
          nodes: state.project.nodes.map((n) =>
            n.id === id ? { ...n, error_spec: { ...(n.error_spec ?? {}), ...errorSpec } } : n
          ),
        },
      }));
      void sessionRequest(`/api/v1/session/nodes/${encodeURIComponent(id)}`, "PATCH", {
        error_spec: errorSpec,
      });
    },

    resampleCameraFrame: async (seed = Math.floor(Math.random() * 100000)) => {
      const {
        apiBaseUrl,
        cameraViewMode,
        cameraPhysicsEngine,
        cameraTargetNodeId,
        cameraWoiRectMm,
        cameraDownsample,
        cameraCustomFovMm,
        cameraGridSize,
      } = get();
      const reqId = ++cameraReqSeq;
      set({ cameraSimLoading: true, cameraWorkloadPending: false });
      try {
        const params = new URLSearchParams({
          grid_size: String(cameraGridSize),
          seed: String(seed),
          view_mode: cameraViewMode,
          physics_engine: cameraPhysicsEngine,
          include_overview: "true",
          downsample: String(cameraDownsample),
        });
        if (cameraViewMode === "custom_fov") {
          params.set("custom_fov_mm", String(cameraCustomFovMm));
        }
        if (cameraViewMode === "woi" && cameraWoiRectMm) {
          params.set("woi_x0_mm", String(cameraWoiRectMm[0]));
          params.set("woi_y0_mm", String(cameraWoiRectMm[1]));
          params.set("woi_x1_mm", String(cameraWoiRectMm[2]));
          params.set("woi_y1_mm", String(cameraWoiRectMm[3]));
        }
        if (cameraTargetNodeId) {
          params.set("target_node_id", cameraTargetNodeId);
        }
        const { workflowStage, hardwareStatus } = get();
        const useHardwareCapture =
          workflowStage === "live" &&
          hardwareStatus?.mode !== undefined &&
          hardwareStatus.mode !== "twin_sim";
        const endpoint = useHardwareCapture ? "/api/v1/hardware/capture" : "/api/v1/session/camera-sim";
        const resp = await fetch(`${apiBaseUrl}${endpoint}?${params.toString()}`);
        if (!resp.ok) throw new Error(await resp.text());
        const data = (await resp.json()) as CameraPreviewDTO;
        if (reqId !== cameraReqSeq) return;

        let rawFrame: CameraRawFrame | null = null;
        if (data.is_large_frame && data.raw_url && data.frame_id && data.sensor) {
          const rawResp = await fetch(`${apiBaseUrl}${data.raw_url}`);
          if (rawResp.ok) {
            const buf = await rawResp.arrayBuffer();
            if (reqId !== cameraReqSeq) return;
            rawFrame = {
              frameId: data.frame_id,
              nx: data.sensor.grid_nx,
              ny: data.sensor.grid_ny,
              maxAdu: data.sensor.max_adu,
              data: new Uint16Array(buf),
            };
          }
        }
        if (reqId === cameraReqSeq) {
          set({ cameraPreview: data, cameraRawFrame: rawFrame, cameraSimLoading: false });
        }
      } catch (err) {
        if (reqId === cameraReqSeq) {
          set({
            cameraSimLoading: false,
            errorMsg: err instanceof Error ? err.message : String(err),
          });
        }
      }
    },

    setCameraSimOptions: async (opts) => {
      let nextWoi = opts.woiRectMm !== undefined ? opts.woiRectMm : get().cameraWoiRectMm;
      const nextDs = opts.downsample !== undefined ? opts.downsample : get().cameraDownsample;
      const nextMode = opts.viewMode ?? get().cameraViewMode;
      const prevTarget = get().cameraTargetNodeId;
      const nextTarget = opts.targetNodeId !== undefined ? opts.targetNodeId : prevTarget;

      if (nextTarget !== prevTarget) {
        nextWoi = null;
      }

      const sensor = get().cameraPreview?.sensor;
      let isHeavy = false;
      if (sensor && nextMode === "woi" && nextTarget === prevTarget) {
        const effMm = sensor.effective_pitch_um * 1e-3;
        const hw = 0.5 * sensor.sensor_width_mm;
        const hh = 0.5 * sensor.sensor_height_mm;
        const [x0, y0, x1, y1] = nextWoi ?? [-hw, -hh, hw, hh];
        const pxW = Math.max(1, Math.round(Math.abs(x1 - x0) / effMm));
        const pxH = Math.max(1, Math.round(Math.abs(y1 - y0) / effMm));
        const outNx = Math.max(1, Math.ceil(pxW / Math.max(1, nextDs)));
        const outNy = Math.max(1, Math.ceil(pxH / Math.max(1, nextDs)));
        isHeavy = outNx * outNy > 262_144;
      }

      set((state) => ({
        cameraViewMode: nextMode,
        cameraPhysicsEngine: opts.physicsEngine ?? state.cameraPhysicsEngine,
        cameraTargetNodeId: nextTarget,
        cameraWoiRectMm: nextWoi,
        cameraDownsample: nextDs,
        cameraCustomFovMm: opts.customFovMm ?? state.cameraCustomFovMm,
        cameraGridSize: opts.gridSize ?? state.cameraGridSize,
        cameraWorkloadPending: isHeavy && !opts.forceRun,
      }));

      if (!isHeavy || opts.forceRun) {
        await get().resampleCameraFrame(42);
      }
    },

    updateSlmConfig: (id, patch) => {
      set((state) => ({
        project: {
          ...state.project,
          nodes: state.project.nodes.map((n) => (n.id === id ? { ...n, ...patch } : n)),
        },
      }));
      void sessionRequest(`/api/v1/session/nodes/${encodeURIComponent(id)}`, "PATCH", patch);
    },

    setSlmPhaseArray: (id, phase, label = "uploaded_phase") => {
      void sessionRequest(`/api/v1/session/slm/${encodeURIComponent(id)}/set-phase`, "POST", {
        phase,
        wrap: true,
        layer_id: "custom",
        replace: false,
        label,
      });
    },
    addCoaxialConstraint: (nodeA, portA, nodeB, portB) => {
      const { project } = get();
      if (nodeA === nodeB) return;
      const exists = project.constraints.some(
        (c) =>
          c.type === "coaxial" &&
          ((c.node_a === nodeA && c.port_a === portA && c.node_b === nodeB && c.port_b === portB) ||
            (c.node_a === nodeB && c.port_a === portB && c.node_b === nodeA && c.port_b === portA))
      );
      if (exists) return;
      void sessionRequest("/api/v1/session/constraints", "POST", {
        type: "coaxial",
        enabled: true,
        node_a: nodeA,
        port_a: portA,
        node_b: nodeB,
        port_b: portB,
      });
    },

    addAxialDistanceConstraint: (nodeA, portA, nodeB, portB, distanceMm) => {
      if (nodeA === nodeB) return;
      void sessionRequest("/api/v1/session/constraints", "POST", {
        type: "axial_distance",
        enabled: true,
        node_a: nodeA,
        port_a: portA,
        node_b: nodeB,
        port_b: portB,
        distance_mm: Number(distanceMm.toFixed(2)),
      });
    },

    addMirrorReflectionConstraint: (
      inNode,
      inPort,
      mirrorNode,
      mirrorPort,
      outNode,
      outPort,
      bendAngleDeg = null
    ) => {
      if (inNode === mirrorNode || mirrorNode === outNode || inNode === outNode) return;
      void sessionRequest("/api/v1/session/constraints", "POST", {
        type: "mirror_reflection",
        enabled: true,
        in_node: inNode,
        in_port: inPort,
        mirror_node: mirrorNode,
        mirror_port: mirrorPort,
        out_node: outNode,
        out_port: outPort,
        bend_angle_deg: bendAngleDeg,
      });
    },

    updateConstraintDistance: (constraintId, distanceMm) => {
      void sessionRequest(`/api/v1/session/constraints/${encodeURIComponent(constraintId)}`, "PATCH", {
        distance_mm: distanceMm,
      });
    },

    updateConstraintBendAngle: (constraintId, bendAngleDeg) => {
      void sessionRequest(`/api/v1/session/constraints/${encodeURIComponent(constraintId)}`, "PATCH", {
        bend_angle_deg: bendAngleDeg,
      });
    },
    toggleConstraintEnabled: (constraintId) => {
      const c = get().project.constraints.find((item) => item.id === constraintId);
      if (!c) return;
      void sessionRequest(`/api/v1/session/constraints/${encodeURIComponent(constraintId)}`, "PATCH", {
        enabled: !c.enabled,
      });
    },

    removeConstraint: (constraintId) => {
      void sessionRequest(`/api/v1/session/constraints/${encodeURIComponent(constraintId)}`, "DELETE");
    },

    solveAndSimulate: async () => {
      const { project } = get();
      await sessionRequest("/api/v1/session/project", "PUT", {
        ...project,
        record_history: false,
        action_label: "solve_and_simulate",
      });
    },
    setWorkflowStage: async (stage) => {
      if (stage !== "design") {
        set({ activeTool: "select", placingKind: null });
      }
      await sessionRequest("/api/v1/session/stage", "PATCH", { stage });
    },

    applyTriageCompensation: async (slmNodeId) => {
      set({ operatorRunning: true, errorMsg: null });
      try {
        await sessionRequest("/api/v1/session/triage/compensate", "POST", {
          slm_node_id: slmNodeId ?? null,
        });
      } finally {
        set({ operatorRunning: false });
      }
    },

    configureHardwareBridge: async (mode, rigSeed = 2026) => {
      set({ operatorRunning: true, errorMsg: null });
      try {
        await sessionRequest("/api/v1/hardware/config", "POST", {
          mode,
          rig_seed: rigSeed,
        });
      } finally {
        set({ operatorRunning: false });
      }
    },

    runProbeCalibration: async (inferNodeId) => {
      const { apiBaseUrl } = get();
      set({ operatorRunning: true, errorMsg: null });
      try {
        const resp = await fetch(`${apiBaseUrl}/api/v1/session/calibrate-probes`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ infer_node_id: inferNodeId ?? null }),
        });
        if (!resp.ok) {
          let detail = await resp.text();
          try {
            const parsed = JSON.parse(detail) as { detail?: string };
            if (parsed.detail) detail = parsed.detail;
          } catch {
            // keep text
          }
          throw new Error(detail);
        }
        const res = (await resp.json()) as ProbeCalibrationResultDTO & { snapshot?: SessionSnapshotDTO };
        set({ lastCalibrationResult: res });
        if (res.snapshot) applySnapshot(res.snapshot);
      } catch (err) {
        set({ errorMsg: err instanceof Error ? err.message : String(err) });
      } finally {
        set({ operatorRunning: false });
      }
    },

    runTargetSynthesis: async (targetSpec) => {
      const { apiBaseUrl } = get();
      set({ operatorRunning: true, errorMsg: null });
      try {
        const resp = await fetch(`${apiBaseUrl}/api/v1/session/synthesize-target`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target_spec: targetSpec }),
        });
        if (!resp.ok) {
          let detail = await resp.text();
          try {
            const parsed = JSON.parse(detail) as { detail?: string };
            if (parsed.detail) detail = parsed.detail;
          } catch {
            // keep text
          }
          throw new Error(detail);
        }
        const res = (await resp.json()) as TargetSynthesisResultDTO & { snapshot?: SessionSnapshotDTO };
        set({ lastSynthesisResult: res });
        if (res.snapshot) applySnapshot(res.snapshot);
        await get().resampleCameraFrame(42);
      } catch (err) {
        set({ errorMsg: err instanceof Error ? err.message : String(err) });
      } finally {
        set({ operatorRunning: false });
      }
    },

    postHumanEscalation: async (payload) => {
      await sessionRequest("/api/v1/session/escalation", "POST", payload);
    },

    clearHumanEscalation: async () => {
      await sessionRequest("/api/v1/session/escalation", "DELETE");
    },
  };
});
