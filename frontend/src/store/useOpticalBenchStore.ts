import { create } from "zustand";
import { cloneProject } from "../domain/commands";
import { createNodeFromRegistry } from "../domain/registry";
import type {
  AnalysisTab,
  BeamSamplePointDTO,
  BOMItemDTO,
  CameraPreviewDTO,
  ConstraintSolveReportDTO,
  ErrorSpecDTO,
  GaussianComponentReportDTO,
  InstrumentKind,
  InteractionTool,
  OpticalProject,
  OpticalSegmentDTO,
  Pose6D,
  ProjectTemplateId,
  SavedProjectSummaryDTO,
  ToleranceReportDTO,
  ViewMode,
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

export function make4fFoldedPreset(): OpticalProject {
  const l1 = createNodeFromRegistry("lens", "l1", { x: 50, y: 50, z: 100, rz: Math.PI / 2 }, false);
  l1.params.focal_length_mm = 100;
  const l2 = createNodeFromRegistry("lens", "l2", { x: 50, y: 300, z: 100, rz: Math.PI / 2 }, false);
  l2.params.focal_length_mm = 150;
  return {
    version: "1.0",
    name: "4f 折转成像系统",
    bench: {
      widthMm: 1200,
      heightMm: 900,
      gridPitchMm: 25.0,
      postHeightMm: 100.0,
      unitSystem: "metric",
    },
    nodes: [
      createNodeFromRegistry("laser", "laser1", { x: -100, y: -50, z: 100, rz: 0 }, true),
      createNodeFromRegistry("mirror", "m1", { x: 50, y: -50, z: 100, rz: -Math.PI / 4 }, false),
      l1,
      l2,
      createNodeFromRegistry("camera", "cam1", { x: 50, y: 450, z: 100, rz: Math.PI / 2 }, false),
    ],
    constraints: [
      { id: "c1", enabled: true, type: "table_plane", node_id: "m1", height_mm: 100 },
      { id: "c2", enabled: true, type: "table_plane", node_id: "l1", height_mm: 100 },
      { id: "c3", enabled: true, type: "table_plane", node_id: "l2", height_mm: 100 },
      { id: "c4", enabled: true, type: "table_plane", node_id: "cam1", height_mm: 100 },
      {
        id: "c5",
        enabled: true,
        type: "mirror_reflection",
        in_node: "laser1",
        in_port: "out",
        mirror_node: "m1",
        mirror_port: "normal",
        out_node: "l1",
        out_port: "in",
        bend_angle_deg: 90,
      },
      { id: "c6", enabled: true, type: "axial_distance", node_a: "laser1", port_a: "out", node_b: "m1", port_b: "normal", distance_mm: 150 },
      { id: "c7", enabled: true, type: "axial_distance", node_a: "m1", port_a: "normal", node_b: "l1", port_b: "in", distance_mm: 100 },
      { id: "c8", enabled: true, type: "coaxial", node_a: "l1", port_a: "out", node_b: "l2", port_b: "in" },
      { id: "c9", enabled: true, type: "axial_distance", node_a: "l1", port_a: "out", node_b: "l2", port_b: "in", distance_mm: 250 },
      { id: "c10", enabled: true, type: "coaxial", node_a: "l2", port_a: "out", node_b: "cam1", port_b: "in" },
      { id: "c11", enabled: true, type: "axial_distance", node_a: "l2", port_a: "out", node_b: "cam1", port_b: "in", distance_mm: 150 },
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
  gaussian_result: {
    samples: BeamSamplePointDTO[];
    component_reports: GaussianComponentReportDTO[];
    warnings: string[];
  } | null;
  tolerance_report: ToleranceReportDTO | null;
  camera_preview: CameraPreviewDTO | null;
  bom_items: BOMItemDTO[];
}

interface DragSnapshot {
  nodeId: string;
  before: OpticalProject;
}

interface WorkbenchState {
  projectId: string;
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
  beamSamples: BeamSamplePointDTO[];
  componentReports: GaussianComponentReportDTO[];
  bomItems: BOMItemDTO[];
  simWarnings: string[];
  solveReport: ConstraintSolveReportDTO | null;
  toleranceReport: ToleranceReportDTO | null;
  cameraPreview: CameraPreviewDTO | null;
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
  loadPreset: (preset: "laser_lens_camera" | "4f_folded") => void;
  importProjectJson: (raw: string) => void;
  placeComponent: (kind: InstrumentKind, x: number, y: number) => void;
  removeComponent: (id: string) => void;
  beginNodeDrag: (id: string) => void;
  previewNodeDrag: (id: string, x: number, y: number) => void;
  commitNodeDrag: () => void;

  updateNodePose: (id: string, pose: Partial<Pose6D>) => void;
  updateNodeFixed: (id: string, fixed: boolean) => void;
  updateNodeParam: (id: string, key: string, value: number) => void;
  updateNodeErrorSpec: (id: string, errorSpec: Partial<ErrorSpecDTO>) => void;
  addCoaxialConstraint: (nodeA: string, portA: string, nodeB: string, portB: string) => void;
  addAxialDistanceConstraint: (nodeA: string, portA: string, nodeB: string, portB: string, distanceMm: number) => void;
  updateConstraintDistance: (constraintId: string, distanceMm: number) => void;
  toggleConstraintEnabled: (constraintId: string) => void;
  removeConstraint: (constraintId: string) => void;

  solveAndSimulate: () => Promise<void>;
  resampleCameraFrame: (seed?: number) => Promise<void>;
}

let activeWs: WebSocket | null = null;
let reconnectTimer: number | null = null;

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
    const { selectedNodeId, selectedConstraintId, dragSnapshot } = get();
    // Avoid clobbering active mid-drag preview
    if (dragSnapshot) return;
    const nodeStillExists = selectedNodeId && snap.project.nodes.some((n) => n.id === selectedNodeId);
    const cStillExists =
      selectedConstraintId && snap.project.constraints.some((c) => c.id === selectedConstraintId);

    set({
      projectId: snap.project_id ?? "laser-lens-camera",
      project: snap.project,
      savedProjects: snap.projects ?? [],
      revision: snap.revision,
      undoCount: snap.undo_count,
      solveReport: snap.solve_report,
      toleranceReport: snap.tolerance_report ?? null,
      cameraPreview: snap.camera_preview ?? null,
      segments: snap.segments ?? [],
      beamSamples: snap.gaussian_result?.samples ?? [],
      componentReports: snap.gaussian_result?.component_reports ?? [],
      simWarnings: snap.gaussian_result?.warnings ?? [],
      bomItems: snap.bom_items ?? computeLocalBom(snap.project),
      selectedConstraintId: cStillExists ? selectedConstraintId : null,
      errorMsg: null,
    });
  };

  const sessionRequest = async (path: string, method: string, body?: unknown) => {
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
    } finally {
      set({ isSolving: false });
    }
  };

  return {
    projectId: "laser-lens-camera",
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
    beamSamples: [],
    componentReports: [],
    bomItems: computeLocalBom(initialProject),
    simWarnings: [],
    solveReport: null,
    toleranceReport: null,
    cameraPreview: null,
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

    loadPreset: (preset) => {
      const next = preset === "laser_lens_camera" ? makeLaserLensCameraPreset() : make4fFoldedPreset();
      void sessionRequest("/api/v1/session/project", "PUT", {
        ...next,
        record_history: true,
        action_label: `load_preset:${preset}`,
      });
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
      const { apiBaseUrl } = get();
      try {
        const resp = await fetch(`${apiBaseUrl}/api/v1/session/camera-sim?grid_size=64&seed=${seed}`);
        if (!resp.ok) throw new Error(await resp.text());
        const data = (await resp.json()) as CameraPreviewDTO;
        set({ cameraPreview: data });
      } catch (err) {
        set({ errorMsg: err instanceof Error ? err.message : String(err) });
      }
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

    updateConstraintDistance: (constraintId, distanceMm) => {
      void sessionRequest(`/api/v1/session/constraints/${encodeURIComponent(constraintId)}`, "PATCH", {
        distance_mm: distanceMm,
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
  };
});
