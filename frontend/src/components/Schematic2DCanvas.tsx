import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { COMPONENT_REGISTRY, getNodePorts, getWorldPort2D } from "../domain/registry";
import { wavelengthToColor, type ConstraintSpecDTO, type InstrumentNodeDTO } from "../domain/types";
import { useTheme } from "../hooks/useTheme";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";
import { IconCoaxial, IconDimension, IconFitView, IconReflect, IconSelect } from "./Icons";
import {
  SWISS_STROKE,
  estimateTextWidthPx,
  getSecondaryNodeTag,
  getSwissPalette,
  renderSwissSymbol,
} from "./Schematic2DSymbols";

interface Camera2D {
  x: number; // world mm at center
  y: number; // world mm at center
  scale: number; // px per mm
}

interface PendingPortPick {
  nodeId: string;
  portName: string;
  x: number;
  y: number;
}

type BenchResizeEdge = "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw";

type DragOperation =
  | {
      kind: "pan";
      pointerId: number;
      startX: number;
      startY: number;
      camX: number;
      camY: number;
      moved: boolean;
      rightClickTarget?: { type: "node"; nodeId: string } | { type: "canvas" };
    }
  | {
      kind: "marquee";
      pointerId: number;
      startSx: number;
      startSy: number;
      currSx: number;
      currSy: number;
      additive: boolean;
      moved: boolean;
    }
  | {
      kind: "translate";
      pointerId: number;
      anchorId: string;
      offsetX: number;
      offsetY: number;
      movableIds: string[];
      startClientX: number;
      startClientY: number;
      moved: boolean;
      narrowOnClickId?: string;
      singlePinned: boolean;
      skippedFixedCount: number;
    }
  | {
      kind: "rotate";
      pointerId: number;
      centerX: number;
      centerY: number;
      startAngleRad: number;
      movableIds: string[];
      currentDeltaDeg: number;
    }
  | {
      kind: "bench_resize";
      pointerId: number;
      edge: BenchResizeEdge;
      widthMm: number;
      heightMm: number;
    }
  | {
      kind: "dim_offset";
      pointerId: number;
      constraintId: string;
      midX: number;
      midY: number;
      nx: number;
      ny: number;
    }
  | {
      kind: "fixed_click";
      pointerId: number;
      startClientX: number;
      startClientY: number;
      notified: boolean;
    };

type ContextTarget =
  | { type: "node"; nodeId: string }
  | { type: "multi"; nodeIds: string[] }
  | { type: "canvas" };

const MIN_SCALE = 0.15;
const MAX_SCALE = 10.0;

function edgeCursor(edge: BenchResizeEdge): string {
  if (edge === "e" || edge === "w") return "ew-resize";
  if (edge === "n" || edge === "s") return "ns-resize";
  if (edge === "ne" || edge === "sw") return "nesw-resize";
  return "nwse-resize";
}

export const Schematic2DCanvas: React.FC = () => {
  const {
    workflowStage,
    project,
    activeTool,
    placingKind,
    snapToGrid,
    showMechanicalFootprint,
    showToleranceBand,
    selectedNodeIds,
    selectedConstraintId,
    segments,
    escapedRays,
    beamSamples,
    solveReport,
    toleranceReport,
    triageReport,
    selectNode,
    selectNodes,
    toggleNodeSelection,
    selectConstraint,
    placeComponent,
    removeComponents,
    beginNodesDrag,
    previewNodesTranslate,
    previewNodesRotate,
    commitNodesTransform,
    rotateSelectedNodes,
    updateNodeFixed,
    addPositionPinConstraint,
    removeConstraint,
    addCoaxialConstraint,
    addAxialDistanceConstraint,
    addMirrorReflectionConstraint,
    updateConstraintDistance,
    previewBenchResize,
    updateBench,
    setTool,
    setSnapToGrid,
    setShowMechanicalFootprint,
  } = useOpticalBenchStore();

  const isDesignStage = workflowStage === "design";
  const { isDark } = useTheme();
  const pal = useMemo(() => getSwissPalette(isDark), [isDark]);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const dofPopoverRef = useRef<HTMLDivElement | null>(null);
  const ctxAnchorRef = useRef<HTMLSpanElement | null>(null);
  const ctxMenuRef = useRef<HTMLDivElement | null>(null);
  const ctxGroupRef = useRef<HTMLDivElement | null>(null);
  const skipNextPendingClearRef = useRef(false);
  const dofPopoverId = useId();
  const ctxMenuId = useId();

  const [size, setSize] = useState({ width: 800, height: 540 });
  const [cam, setCam] = useState<Camera2D>({ x: 0, y: 0, scale: 1.45 });
  const camRef = useRef(cam);
  camRef.current = cam;
  const sizeRef = useRef(size);
  sizeRef.current = size;

  const [dragOp, setDragOp] = useState<DragOperation | null>(null);
  const [spacePanning, setSpacePanning] = useState(false);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [hoveredEdge, setHoveredEdge] = useState<BenchResizeEdge | null>(null);
  const [pendingPorts, setPendingPorts] = useState<PendingPortPick[]>([]);
  const [hoveredPort, setHoveredPort] = useState<{ nodeId: string; portName: string } | null>(null);
  const [cursorWorld, setCursorWorld] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [placeAngleDeg, setPlaceAngleDeg] = useState<number>(0);
  const [dimOffsets, setDimOffsets] = useState<Record<string, number>>({});
  const [ctxTarget, setCtxTarget] = useState<ContextTarget>({ type: "canvas" });
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const [editingDim, setEditingDim] = useState<{
    constraintId: string;
    screenX: number;
    screenY: number;
    value: string;
  } | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => {
      setToastMsg(null);
      toastTimerRef.current = null;
    }, 2400);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (skipNextPendingClearRef.current) {
      skipNextPendingClearRef.current = false;
      return;
    }
    setPendingPorts([]);
  }, [activeTool]);

  useEffect(() => {
    setPlaceAngleDeg(0);
  }, [placingKind]);

  // Observe container dimensions
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(100, Math.floor(entry.contentRect.width));
        const h = Math.max(100, Math.floor(entry.contentRect.height));
        setSize({ width: w, height: h });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Native focusgroup fallback (context-menu + menu guidance): ONLY install when native focusGroup is missing
  useEffect(() => {
    const group = ctxGroupRef.current;
    if (!group) return;
    if ("focusGroup" in HTMLElement.prototype) return;

    group.setAttribute("role", "menu");
    const syncRoles = () => {
      group.querySelectorAll("button:not([role])").forEach((item) => {
        item.setAttribute("role", "menuitem");
      });
    };
    syncRoles();
    const mo = new MutationObserver(syncRoles);
    mo.observe(group, { childList: true });

    const onKeyDown = (event: KeyboardEvent) => {
      if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
      const items = Array.from(group.querySelectorAll("button")).filter(
        (item) => !item.disabled && item.getAttribute("aria-disabled") !== "true"
      );
      if (items.length === 0) return;
      const current = items.indexOf(document.activeElement as HTMLButtonElement);
      const next =
        event.key === "Home"
          ? 0
          : event.key === "End"
            ? items.length - 1
            : ((current < 0 ? 0 : current) + (event.key === "ArrowUp" ? -1 : 1) + items.length) % items.length;
      event.preventDefault();
      event.stopImmediatePropagation();
      items[next].focus({ preventScroll: true });
    };
    group.addEventListener("keydown", onKeyDown, true);
    return () => {
      mo.disconnect();
      group.removeEventListener("keydown", onKeyDown, true);
    };
  }, []);

  // Focus first enabled item when context menu opens via popover toggle
  useEffect(() => {
    const menu = ctxMenuRef.current;
    if (!menu) return;
    const onToggle = (ev: Event) => {
      const te = ev as ToggleEvent;
      if (te.newState === "open") {
        const first = menu.querySelector<HTMLButtonElement>("button:not(:disabled)");
        first?.focus({ preventScroll: true });
      }
    };
    menu.addEventListener("toggle", onToggle);
    return () => menu.removeEventListener("toggle", onToggle);
  }, []);

  const hideContextMenu = useCallback(() => {
    const menu = ctxMenuRef.current;
    if (!menu) return;
    try {
      if (menu.matches(":popover-open")) {
        menu.hidePopover();
      }
    } catch {
      menu.style.display = "none";
    }
  }, []);

  const openContextMenu = useCallback((clientX: number, clientY: number, target: ContextTarget) => {
    setCtxTarget(target);
    const menu = ctxMenuRef.current;
    const anchor = ctxAnchorRef.current;
    if (!menu || !anchor) return;

    const supportsAnchor =
      typeof CSS !== "undefined" &&
      CSS.supports("position-area: block-end") &&
      typeof ToggleEvent !== "undefined" &&
      "source" in ToggleEvent.prototype;

    if (supportsAnchor) {
      anchor.style.left = `${clientX}px`;
      anchor.style.top = `${clientY}px`;
      menu.style.removeProperty("left");
      menu.style.removeProperty("top");
      try {
        (menu as HTMLElement & { showPopover: (opts?: { source?: HTMLElement }) => void }).showPopover({
          source: anchor,
        });
      } catch {
        menu.showPopover?.();
      }
    } else {
      try {
        menu.showPopover?.();
      } catch {
        menu.style.display = "block";
      }
      const rect = menu.getBoundingClientRect();
      const mw = rect.width || 184;
      const mh = rect.height || 220;
      const clampedX = Math.max(8, Math.min(window.innerWidth - mw - 8, clientX));
      const clampedY = Math.max(8, Math.min(window.innerHeight - mh - 8, clientY));
      menu.style.left = `${clampedX}px`;
      menu.style.top = `${clampedY}px`;
    }
  }, []);

  const worldToScreen = useCallback(
    (wx: number, wy: number) => ({
      sx: size.width / 2 + (wx - cam.x) * cam.scale,
      sy: size.height / 2 - (wy - cam.y) * cam.scale,
    }),
    [size, cam]
  );

  const screenToWorld = useCallback(
    (sx: number, sy: number) => ({
      wx: cam.x + (sx - size.width / 2) / cam.scale,
      wy: cam.y - (sy - size.height / 2) / cam.scale,
    }),
    [size, cam]
  );

  const fitView = useCallback(() => {
    if (project.nodes.length === 0) {
      const spanX = project.bench.widthMm + 120;
      const spanY = project.bench.heightMm + 120;
      const nextScale = Math.min(
        2.0,
        Math.max(MIN_SCALE, Math.min((size.width - 60) / spanX, (size.height - 60) / spanY))
      );
      setCam({ x: 0, y: 0, scale: nextScale });
      return;
    }
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const n of project.nodes) {
      minX = Math.min(minX, n.pose.x - 65);
      maxX = Math.max(maxX, n.pose.x + 50);
      minY = Math.min(minY, n.pose.y - 80);
      maxY = Math.max(maxY, n.pose.y + 80);
    }
    for (const ray of escapedRays) {
      for (const [x, y] of [ray.start_mm, ray.end_mm]) {
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        minX = Math.min(minX, x);
        maxX = Math.max(maxX, x);
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
      }
    }
    const spanX = Math.max(120, maxX - minX);
    const spanY = Math.max(120, maxY - minY);
    const padW = Math.max(120, size.width - 80);
    const padH = Math.max(120, size.height - 80);
    const nextScale = Math.min(2.6, Math.max(MIN_SCALE, Math.min(padW / spanX, padH / spanY)));
    setCam({
      x: 0.5 * (minX + maxX),
      y: 0.5 * (minY + maxY),
      scale: nextScale,
    });
  }, [escapedRays, project.nodes, project.bench.widthMm, project.bench.heightMm, size.width, size.height]);

  const expandBenchToFitNodes = useCallback(() => {
    if (project.nodes.length === 0) return;
    const maxAbsX = Math.max(...project.nodes.map((n) => Math.abs(n.pose.x) + 150), project.bench.widthMm / 2);
    const maxAbsY = Math.max(...project.nodes.map((n) => Math.abs(n.pose.y) + 150), project.bench.heightMm / 2);
    const nextW = Math.min(6000, Math.max(600, Math.ceil((maxAbsX * 2) / 100) * 100));
    const nextH = Math.min(4000, Math.max(600, Math.ceil((maxAbsY * 2) / 100) * 100));
    updateBench({ widthMm: nextW, heightMm: nextH });
    showToast(`台面已扩展至 ${nextW} × ${nextH} mm`);
  }, [project.nodes, project.bench.widthMm, project.bench.heightMm, updateBench, showToast]);

  // Auto-fit when preset/project switches or viewport initializes
  const lastFitKeyRef = useRef<string>("");
  useEffect(() => {
    const key = `${project.name}:${size.width > 120 ? "ready" : "init"}`;
    if (size.width > 120 && lastFitKeyRef.current !== key) {
      lastFitKeyRef.current = key;
      fitView();
    }
  }, [project.name, size.width, fitView]);

  // Non-passive wheel zoom listener so trackpad pinch/scroll stays smooth and never scrolls the page
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const curCam = camRef.current;
      const curSize = sizeRef.current;
      const wx = curCam.x + (sx - curSize.width / 2) / curCam.scale;
      const wy = curCam.y - (sy - curSize.height / 2) / curCam.scale;
      const delta = Math.max(-180, Math.min(180, e.deltaY));
      const factor = Math.exp(-delta * (e.ctrlKey ? 0.005 : 0.0014));
      setCam((prev) => {
        const nextScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, prev.scale * factor));
        return {
          scale: nextScale,
          x: wx - (sx - curSize.width / 2) / nextScale,
          y: wy + (sy - curSize.height / 2) / nextScale,
        };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // Toggle position_pin helper for shortcut P and context menu
  const togglePinForNode = useCallback(
    (node: InstrumentNodeDTO) => {
      if (!isDesignStage || node.fixed) return;
      const existingPin = project.constraints.find(
        (c) => c.type === "position_pin" && c.node_id === node.id
      );
      if (existingPin) {
        removeConstraint(existingPin.id);
        showToast(`已取消 ${node.id} XY 钉住`);
      } else {
        addPositionPinConstraint(
          node.id,
          Number(node.pose.x.toFixed(3)),
          Number(node.pose.y.toFixed(3)),
          null
        );
        showToast(`已钉住 ${node.id} XY 位置`);
      }
    },
    [isDesignStage, project.constraints, removeConstraint, addPositionPinConstraint, showToast]
  );

  // Canvas keyboard shortcuts: F (fit), R (rotate / pre-rotate), P (pin), L (fix), Space (hold-to-pan)
  useEffect(() => {
    const isTyping = (t: EventTarget | null) => {
      const el = t as HTMLElement | null;
      return Boolean(
        el &&
          (el.tagName === "INPUT" ||
            el.tagName === "SELECT" ||
            el.tagName === "TEXTAREA" ||
            el.closest("[popover]:popover-open, dialog[open]"))
      );
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      const key = e.key.toLowerCase();
      if (e.code === "Space") {
        e.preventDefault();
        setSpacePanning(true);
        return;
      }
      if (key === "f" && !e.ctrlKey && !e.metaKey) {
        fitView();
      } else if (key === "r" && !e.ctrlKey && !e.metaKey && isDesignStage) {
        if (activeTool === "place" && placingKind) {
          e.preventDefault();
          setPlaceAngleDeg((prev) => (prev + (e.shiftKey ? 15 : 45)) % 360);
        } else if (selectedNodeIds.length > 0) {
          e.preventDefault();
          rotateSelectedNodes(e.shiftKey ? -15 : 15);
        }
      } else if (key === "p" && !e.ctrlKey && !e.metaKey && isDesignStage && selectedNodeIds.length === 1) {
        const node = project.nodes.find((n) => n.id === selectedNodeIds[0]);
        if (node) {
          e.preventDefault();
          togglePinForNode(node);
        }
      } else if (key === "l" && !e.ctrlKey && !e.metaKey && isDesignStage && selectedNodeIds.length === 1) {
        const node = project.nodes.find((n) => n.id === selectedNodeIds[0]);
        if (node) {
          e.preventDefault();
          updateNodeFixed(node.id, !node.fixed);
          showToast(node.fixed ? `已解锁 ${node.id}` : `已固定 ${node.id} 全部位姿`);
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        setSpacePanning(false);
      }
    };

    const onBlur = () => setSpacePanning(false);

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [
    fitView,
    isDesignStage,
    activeTool,
    placingKind,
    selectedNodeIds,
    rotateSelectedNodes,
    project.nodes,
    togglePinForNode,
    updateNodeFixed,
    showToast,
  ]);

  // Draw Canvas2D engineering breadboard, LOD grids, M6 holes, and millimeter ruler ticks
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(size.width * dpr);
    canvas.height = Math.floor(size.height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = pal.surround;
    ctx.fillRect(0, 0, size.width, size.height);

    const pitch = project.bench.gridPitchMm || 25;
    const halfW = project.bench.widthMm / 2;
    const halfH = project.bench.heightMm / 2;

    const tl = worldToScreen(-halfW, halfH);
    const br = worldToScreen(halfW, -halfH);
    const benchW = br.sx - tl.sx;
    const benchH = br.sy - tl.sy;

    ctx.save();
    ctx.beginPath();
    ctx.roundRect(tl.sx, tl.sy, benchW, benchH, 5);
    ctx.fillStyle = pal.bench;
    ctx.fill();
    ctx.clip();

    const minW = screenToWorld(0, size.height);
    const maxW = screenToWorld(size.width, 0);
    const xStart = Math.floor(Math.max(-halfW, minW.wx) / pitch) * pitch;
    const xEnd = Math.ceil(Math.min(halfW, maxW.wx) / pitch) * pitch;
    const yStart = Math.floor(Math.max(-halfH, minW.wy) / pitch) * pitch;
    const yEnd = Math.ceil(Math.min(halfH, maxW.wy) / pitch) * pitch;

    const align = (v: number) => Math.round(v) + 0.5;

    // High-zoom 5 mm sub-grid LOD
    if (cam.scale >= 3.0) {
      const subStep = pitch / 5;
      const sxStart = Math.floor(Math.max(-halfW, minW.wx) / subStep) * subStep;
      const sxEnd = Math.ceil(Math.min(halfW, maxW.wx) / subStep) * subStep;
      const syStart = Math.floor(Math.max(-halfH, minW.wy) / subStep) * subStep;
      const syEnd = Math.ceil(Math.min(halfH, maxW.wy) / subStep) * subStep;
      ctx.beginPath();
      ctx.strokeStyle = pal.subGrid;
      ctx.lineWidth = 1;
      for (let x = sxStart; x <= sxEnd; x += subStep) {
        const px = align(worldToScreen(x, 0).sx);
        ctx.moveTo(px, Math.max(0, tl.sy));
        ctx.lineTo(px, Math.min(size.height, br.sy));
      }
      for (let y = syStart; y <= syEnd; y += subStep) {
        const py = align(worldToScreen(0, y).sy);
        ctx.moveTo(Math.max(0, tl.sx), py);
        ctx.lineTo(Math.min(size.width, br.sx), py);
      }
      ctx.stroke();
    }

    // Minor grid lines (pitch = 25 mm)
    if (pitch * cam.scale >= 12) {
      ctx.beginPath();
      ctx.strokeStyle = pal.minorGrid;
      ctx.lineWidth = 1;
      for (let x = xStart; x <= xEnd; x += pitch) {
        const px = align(worldToScreen(x, 0).sx);
        ctx.moveTo(px, Math.max(0, tl.sy));
        ctx.lineTo(px, Math.min(size.height, br.sy));
      }
      for (let y = yStart; y <= yEnd; y += pitch) {
        const py = align(worldToScreen(0, y).sy);
        ctx.moveTo(Math.max(0, tl.sx), py);
        ctx.lineTo(Math.min(size.width, br.sx), py);
      }
      ctx.stroke();
    }

    // Major grid lines (100 mm, or 200 mm when zoomed way out)
    const majorMult = cam.scale < 0.35 ? 8 : 4;
    const major = pitch * majorMult;
    ctx.beginPath();
    ctx.strokeStyle = pal.majorGrid;
    ctx.lineWidth = 1;
    for (let x = Math.floor(xStart / major) * major; x <= xEnd; x += major) {
      const px = align(worldToScreen(x, 0).sx);
      ctx.moveTo(px, Math.max(0, tl.sy));
      ctx.lineTo(px, Math.min(size.height, br.sy));
    }
    for (let y = Math.floor(yStart / major) * major; y <= yEnd; y += major) {
      const py = align(worldToScreen(0, y).sy);
      ctx.moveTo(Math.max(0, tl.sx), py);
      ctx.lineTo(Math.min(size.width, br.sx), py);
    }
    ctx.stroke();

    // M6 tapped hole dots at pitch intersections (LOD: hide when zoomed out)
    if (pitch * cam.scale >= 15) {
      ctx.fillStyle = pal.holeDot;
      for (let x = xStart; x <= xEnd; x += pitch) {
        for (let y = yStart; y <= yEnd; y += pitch) {
          const p = worldToScreen(x, y);
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, 1.05, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Origin precision crosshair (0, 0)
    const orig = worldToScreen(0, 0);
    ctx.strokeStyle = pal.origin;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(align(orig.sx) - 9, align(orig.sy));
    ctx.lineTo(align(orig.sx) + 9, align(orig.sy));
    ctx.moveTo(align(orig.sx), align(orig.sy) - 9);
    ctx.lineTo(align(orig.sx), align(orig.sy) + 9);
    ctx.stroke();

    ctx.restore();

    // Bench plate crisp outline
    ctx.beginPath();
    ctx.roundRect(tl.sx, tl.sy, benchW, benchH, 5);
    ctx.strokeStyle =
      hoveredEdge || dragOp?.kind === "bench_resize" ? pal.benchBorderActive : pal.benchBorder;
    ctx.lineWidth = hoveredEdge || dragOp?.kind === "bench_resize" ? 1.6 : 1.15;
    ctx.stroke();

    // Millimeter Ruler Ticks outside top & left bench borders
    const rulerStep =
      cam.scale < 0.28 ? 500 : cam.scale < 0.55 ? 200 : cam.scale < 1.8 ? 100 : 50;
    ctx.font = '500 9.5px "JetBrains Mono Variable", "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = pal.rulerText;
    ctx.strokeStyle = pal.rulerTick;
    ctx.lineWidth = 1;

    if (tl.sy >= 14 && tl.sy <= size.height) {
      const rxStart = Math.ceil(-halfW / rulerStep) * rulerStep;
      const rxEnd = Math.floor(halfW / rulerStep) * rulerStep;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.beginPath();
      for (let x = rxStart; x <= rxEnd; x += rulerStep) {
        const sx = worldToScreen(x, 0).sx;
        if (sx < 16 || sx > size.width - 16) continue;
        const ax = align(sx);
        ctx.moveTo(ax, tl.sy - 4);
        ctx.lineTo(ax, tl.sy);
        ctx.fillText(`${x}`, sx, tl.sy - 6);
      }
      ctx.stroke();
    }

    if (tl.sx >= 26 && tl.sx <= size.width) {
      const ryStart = Math.ceil(-halfH / rulerStep) * rulerStep;
      const ryEnd = Math.floor(halfH / rulerStep) * rulerStep;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.beginPath();
      for (let y = ryStart; y <= ryEnd; y += rulerStep) {
        const sy = worldToScreen(0, y).sy;
        if (sy < 16 || sy > size.height - 16) continue;
        const ay = align(sy);
        ctx.moveTo(tl.sx - 4, ay);
        ctx.lineTo(tl.sx, ay);
        ctx.fillText(`${y}`, tl.sx - 6, sy);
      }
      ctx.stroke();
    }
  }, [size, cam, project.bench, worldToScreen, screenToWorld, pal, hoveredEdge, dragOp]);

  const laserNode = project.nodes.find((n) => n.kind === "laser");
  const beamColor = wavelengthToColor(laserNode?.params.wavelength_nm ?? 632.8);
  const detectedSegments = useMemo(() => {
    const cameraIds = new Set(project.nodes.filter((node) => node.kind === "camera").map((node) => node.id));
    return segments.filter((segment) => cameraIds.has(segment.to_node_id));
  }, [project.nodes, segments]);

  const outOfBoundsNodes = useMemo(() => {
    const halfW = project.bench.widthMm / 2;
    const halfH = project.bench.heightMm / 2;
    return project.nodes.filter(
      (n) => Math.abs(n.pose.x) > halfW - 10 || Math.abs(n.pose.y) > halfH - 10
    );
  }, [project.nodes, project.bench.widthMm, project.bench.heightMm]);

  const selectedSet = useMemo(() => new Set(selectedNodeIds), [selectedNodeIds]);

  const multiSelectionBox = useMemo(() => {
    if (selectedNodeIds.length < 2) return null;
    const nodes = project.nodes.filter((n) => selectedSet.has(n.id));
    if (nodes.length < 2) return null;
    let minSx = Infinity,
      maxSx = -Infinity,
      minSy = Infinity,
      maxSy = -Infinity;
    let sumX = 0,
      sumY = 0;
    const movableIds: string[] = [];
    for (const n of nodes) {
      const sp = worldToScreen(n.pose.x, n.pose.y);
      const r = Math.max(14, (n.params.aperture_radius_mm ?? 12.7) * cam.scale + 8);
      minSx = Math.min(minSx, sp.sx - r);
      maxSx = Math.max(maxSx, sp.sx + r);
      minSy = Math.min(minSy, sp.sy - r);
      maxSy = Math.max(maxSy, sp.sy + r);
      if (!n.fixed) {
        movableIds.push(n.id);
        sumX += n.pose.x;
        sumY += n.pose.y;
      }
    }
    const cx =
      movableIds.length > 0
        ? sumX / movableIds.length
        : nodes.reduce((a, b) => a + b.pose.x, 0) / nodes.length;
    const cy =
      movableIds.length > 0
        ? sumY / movableIds.length
        : nodes.reduce((a, b) => a + b.pose.y, 0) / nodes.length;
    return {
      minSx: minSx - 8,
      maxSx: maxSx + 8,
      minSy: minSy - 8,
      maxSy: maxSy + 8,
      centerX: cx,
      centerY: cy,
      movableIds,
    };
  }, [selectedNodeIds.length, project.nodes, selectedSet, worldToScreen, cam.scale]);

  const beamBranchPolygons = useMemo(() => {
    if (beamSamples.length < 2) return [] as Array<{ id: string; points: string }>;
    const groups: Array<{ branchId: string; items: typeof beamSamples }> = [];
    for (const s of beamSamples) {
      const bid = s.branch_id ?? "main";
      const last = groups[groups.length - 1];
      if (!last || last.branchId !== bid) {
        groups.push({ branchId: bid, items: [s] });
      } else {
        last.items.push(s);
      }
    }
    return groups
      .filter((g) => g.items.length >= 2)
      .map((g, gIdx) => {
        const topPts: string[] = [];
        const botPts: string[] = [];
        for (let i = 0; i < g.items.length; i++) {
          const s = g.items[i];
          const prev = g.items[Math.max(0, i - 1)];
          const next = g.items[Math.min(g.items.length - 1, i + 1)];
          let tx = next.position_mm[0] - prev.position_mm[0];
          let ty = next.position_mm[1] - prev.position_mm[1];
          const len = Math.hypot(tx, ty) || 1;
          tx /= len;
          ty /= len;
          const nx = -ty;
          const ny = tx;
          const rVis = Math.max(s.wx_mm * 3.5, 0.8);
          const pTop = worldToScreen(s.position_mm[0] + nx * rVis, s.position_mm[1] + ny * rVis);
          const pBot = worldToScreen(s.position_mm[0] - nx * rVis, s.position_mm[1] - ny * rVis);
          topPts.push(`${pTop.sx.toFixed(1)},${pTop.sy.toFixed(1)}`);
          botPts.unshift(`${pBot.sx.toFixed(1)},${pBot.sy.toFixed(1)}`);
        }
        return { id: `${g.branchId}_${gIdx}`, points: [...topPts, ...botPts].join(" ") };
      });
  }, [beamSamples, worldToScreen]);

  const tolerancePolygonPoints = useMemo(() => {
    if (!showToleranceBand || !toleranceReport || toleranceReport.envelope_3sigma.length < 2) {
      return "";
    }
    const env = toleranceReport.envelope_3sigma;
    const topPts: string[] = [];
    const botPts: string[] = [];
    for (let i = 0; i < env.length; i++) {
      const e = env[i];
      const [dx, dy] = e.direction;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;
      const rVis = Math.max((e.nominal_wx_mm + e.band_3sigma_mm) * 3.5, 1.2);
      const pTop = worldToScreen(e.position_mm[0] + nx * rVis, e.position_mm[1] + ny * rVis);
      const pBot = worldToScreen(e.position_mm[0] - nx * rVis, e.position_mm[1] - ny * rVis);
      topPts.push(`${pTop.sx.toFixed(1)},${pTop.sy.toFixed(1)}`);
      botPts.unshift(`${pBot.sx.toFixed(1)},${pBot.sy.toFixed(1)}`);
    }
    return [...topPts, ...botPts].join(" ");
  }, [showToleranceBand, toleranceReport, worldToScreen]);

  const getLocalCoords = (e: React.PointerEvent | React.MouseEvent) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return { sx: 0, sy: 0, wx: 0, wy: 0 };
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const { wx, wy } = screenToWorld(sx, sy);
    return { sx, sy, wx, wy };
  };

  const hitTestBenchEdge = useCallback(
    (sx: number, sy: number): BenchResizeEdge | null => {
      if (activeTool !== "select" || spacePanning) return null;
      const halfW = project.bench.widthMm / 2;
      const halfH = project.bench.heightMm / 2;
      const tl = worldToScreen(-halfW, halfH);
      const br = worldToScreen(halfW, -halfH);
      const tol = 8;
      const withinX = sx >= tl.sx - tol && sx <= br.sx + tol;
      const withinY = sy >= tl.sy - tol && sy <= br.sy + tol;
      if (!withinX || !withinY) return null;

      const nearL = Math.abs(sx - tl.sx) <= tol;
      const nearR = Math.abs(sx - br.sx) <= tol;
      const nearT = Math.abs(sy - tl.sy) <= tol;
      const nearB = Math.abs(sy - br.sy) <= tol;
      if (nearT && nearL) return "nw";
      if (nearT && nearR) return "ne";
      if (nearB && nearL) return "sw";
      if (nearB && nearR) return "se";
      if (nearL) return "w";
      if (nearR) return "e";
      if (nearT) return "n";
      if (nearB) return "s";
      return null;
    },
    [activeTool, spacePanning, project.bench.widthMm, project.bench.heightMm, worldToScreen]
  );

  const captureSvgPointer = (pointerId: number) => {
    try {
      svgRef.current?.setPointerCapture(pointerId);
    } catch {
      // ignore synthetic events without active pointer
    }
  };

  const releaseSvgPointer = (pointerId: number) => {
    try {
      if (svgRef.current?.hasPointerCapture(pointerId)) {
        svgRef.current.releasePointerCapture(pointerId);
      }
    } catch {
      // ignore
    }
  };

  const handleSvgPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    hideContextMenu();
    const { sx, sy, wx, wy } = getLocalCoords(e);

    if (e.button === 1 || e.button === 2 || (e.button === 0 && (spacePanning || e.altKey))) {
      e.preventDefault();
      captureSvgPointer(e.pointerId);
      setDragOp({
        kind: "pan",
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        camX: cam.x,
        camY: cam.y,
        moved: false,
        rightClickTarget: e.button === 2 ? { type: "canvas" } : undefined,
      });
      return;
    }

    if (e.button !== 0) return;

    if (activeTool === "place" && placingKind) {
      placeComponent(placingKind, wx, wy, (placeAngleDeg * Math.PI) / 180);
      return;
    }

    const edge = hitTestBenchEdge(sx, sy);
    if (edge) {
      e.preventDefault();
      captureSvgPointer(e.pointerId);
      setDragOp({
        kind: "bench_resize",
        pointerId: e.pointerId,
        edge,
        widthMm: project.bench.widthMm,
        heightMm: project.bench.heightMm,
      });
      return;
    }

    if (activeTool === "select") {
      captureSvgPointer(e.pointerId);
      setDragOp({
        kind: "marquee",
        pointerId: e.pointerId,
        startSx: sx,
        startSy: sy,
        currSx: sx,
        currSy: sy,
        additive: e.shiftKey,
        moved: false,
      });
    } else {
      setPendingPorts([]);
    }
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const { sx, sy, wx, wy } = getLocalCoords(e);
    setCursorWorld({ x: wx, y: wy });

    if (!dragOp) {
      setHoveredEdge(hitTestBenchEdge(sx, sy));
      return;
    }

    if (dragOp.kind === "pan") {
      const dxPx = e.clientX - dragOp.startX;
      const dyPx = e.clientY - dragOp.startY;
      const movedEnough = dragOp.moved || Math.hypot(dxPx, dyPx) > 4;
      if (movedEnough) {
        if (!dragOp.moved) {
          setDragOp({ ...dragOp, moved: true });
        }
        setCam((c) => ({
          ...c,
          x: dragOp.camX - dxPx / c.scale,
          y: dragOp.camY + dyPx / c.scale,
        }));
      }
      return;
    }

    if (dragOp.kind === "marquee") {
      const moved = dragOp.moved || Math.hypot(sx - dragOp.startSx, sy - dragOp.startSy) > 4;
      setDragOp({ ...dragOp, currSx: sx, currSy: sy, moved });
      return;
    }

    if (dragOp.kind === "fixed_click") {
      if (!dragOp.notified && Math.hypot(e.clientX - dragOp.startClientX, e.clientY - dragOp.startClientY) > 6) {
        setDragOp({ ...dragOp, notified: true });
        showToast("该元件已完全固定（右键或属性栏可解锁）");
      }
      return;
    }

    if (dragOp.kind === "translate") {
      const moved =
        dragOp.moved ||
        Math.hypot(e.clientX - dragOp.startClientX, e.clientY - dragOp.startClientY) > 3;
      if (moved && !dragOp.moved) {
        setDragOp({ ...dragOp, moved: true });
        if (dragOp.skippedFixedCount > 0) {
          showToast(`已跳过 ${dragOp.skippedFixedCount} 个固定元件`);
        }
      }
      if (moved) {
        previewNodesTranslate(dragOp.anchorId, wx - dragOp.offsetX, wy - dragOp.offsetY);
      }
      return;
    }

    if (dragOp.kind === "rotate") {
      const curAngle = Math.atan2(wy - dragOp.centerY, wx - dragOp.centerX);
      let rawDeg = ((curAngle - dragOp.startAngleRad) * 180) / Math.PI;
      const step = e.shiftKey ? 0.5 : 5;
      rawDeg = Math.round(rawDeg / step) * step;
      const snappedRad = (rawDeg * Math.PI) / 180;
      previewNodesRotate(dragOp.centerX, dragOp.centerY, snappedRad);
      if (rawDeg !== dragOp.currentDeltaDeg) {
        setDragOp({ ...dragOp, currentDeltaDeg: rawDeg });
      }
      return;
    }

    if (dragOp.kind === "bench_resize") {
      let nextW = dragOp.widthMm;
      let nextH = dragOp.heightMm;
      if (dragOp.edge.includes("e") || dragOp.edge.includes("w")) {
        nextW = Math.min(6000, Math.max(300, Math.round((Math.abs(wx) * 2) / 100) * 100));
      }
      if (dragOp.edge.includes("n") || dragOp.edge.includes("s")) {
        nextH = Math.min(4000, Math.max(300, Math.round((Math.abs(wy) * 2) / 100) * 100));
      }
      if (nextW !== dragOp.widthMm || nextH !== dragOp.heightMm) {
        previewBenchResize(nextW, nextH);
        setDragOp({ ...dragOp, widthMm: nextW, heightMm: nextH });
      }
      return;
    }

    if (dragOp.kind === "dim_offset") {
      const vx = sx - dragOp.midX;
      const vy = sy - dragOp.midY;
      const proj = vx * dragOp.nx + vy * dragOp.ny;
      const clamped = Math.max(-180, Math.min(180, Math.round(proj)));
      setDimOffsets((prev) => ({ ...prev, [dragOp.constraintId]: clamped }));
    }
  };

  const handleSvgPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragOp) return;
    releaseSvgPointer(dragOp.pointerId);

    if (dragOp.kind === "pan") {
      if (!dragOp.moved && dragOp.rightClickTarget) {
        if (dragOp.rightClickTarget.type === "node") {
          const nid = dragOp.rightClickTarget.nodeId;
          if (selectedNodeIds.length > 1 && selectedSet.has(nid)) {
            openContextMenu(e.clientX, e.clientY, { type: "multi", nodeIds: selectedNodeIds });
          } else {
            selectNode(nid);
            openContextMenu(e.clientX, e.clientY, { type: "node", nodeId: nid });
          }
        } else {
          openContextMenu(e.clientX, e.clientY, { type: "canvas" });
        }
      }
      setDragOp(null);
      return;
    }

    if (dragOp.kind === "marquee") {
      if (!dragOp.moved) {
        if (!dragOp.additive) {
          selectNode(null);
          selectConstraint(null);
          setPendingPorts([]);
        }
      } else {
        const minX = Math.min(dragOp.startSx, dragOp.currSx);
        const maxX = Math.max(dragOp.startSx, dragOp.currSx);
        const minY = Math.min(dragOp.startSy, dragOp.currSy);
        const maxY = Math.max(dragOp.startSy, dragOp.currSy);
        const crossing = dragOp.currSx < dragOp.startSx;

        const hits = project.nodes
          .filter((n) => {
            const sp = worldToScreen(n.pose.x, n.pose.y);
            if (!crossing) {
              return sp.sx >= minX && sp.sx <= maxX && sp.sy >= minY && sp.sy <= maxY;
            }
            const r = Math.max(10, (n.params.aperture_radius_mm ?? 12.7) * cam.scale);
            return sp.sx + r >= minX && sp.sx - r <= maxX && sp.sy + r >= minY && sp.sy - r <= maxY;
          })
          .map((n) => n.id);

        if (dragOp.additive) {
          selectNodes([...selectedNodeIds, ...hits]);
        } else {
          selectNodes(hits);
        }
      }
      setDragOp(null);
      return;
    }

    if (dragOp.kind === "translate") {
      if (!dragOp.moved) {
        commitNodesTransform(false);
        if (dragOp.narrowOnClickId) {
          selectNode(dragOp.narrowOnClickId);
        }
      } else {
        const multi = dragOp.movableIds.length > 1;
        commitNodesTransform(multi);
        if (!multi && dragOp.singlePinned) {
          showToast("已钉住 XY 位置（按 P 解锁，或框选多元件整体搬迁）");
        }
      }
      setDragOp(null);
      return;
    }

    if (dragOp.kind === "rotate") {
      commitNodesTransform(dragOp.movableIds.length > 1);
      setDragOp(null);
      return;
    }

    if (dragOp.kind === "bench_resize") {
      updateBench({ widthMm: dragOp.widthMm, heightMm: dragOp.heightMm });
      setDragOp(null);
      return;
    }

    setDragOp(null);
  };

  const handlePortPointerDown = (e: React.PointerEvent, node: InstrumentNodeDTO, portName: string) => {
    e.stopPropagation();
    if (e.button !== 0) return;
    const wp = getWorldPort2D(node, portName);
    if (!wp) return;
    const pick: PendingPortPick = { nodeId: node.id, portName, x: wp.x, y: wp.y };

    if (activeTool === "reflect") {
      if (pendingPorts.length === 0) {
        setPendingPorts([pick]);
      } else if (pendingPorts.length === 1) {
        if (pendingPorts[0].nodeId === node.id) return;
        setPendingPorts([pendingPorts[0], pick]);
      } else {
        const [p0, p1] = pendingPorts;
        if (node.id !== p1.nodeId && node.id !== p0.nodeId) {
          addMirrorReflectionConstraint(
            p0.nodeId,
            p0.portName,
            p1.nodeId,
            p1.portName,
            node.id,
            portName,
            null
          );
        }
        setPendingPorts([]);
        setTool("select");
      }
      return;
    }

    if (activeTool === "connect_coaxial" || activeTool === "dimension") {
      if (pendingPorts.length === 0) {
        setPendingPorts([pick]);
      } else {
        const p0 = pendingPorts[0];
        if (p0.nodeId !== node.id) {
          if (activeTool === "connect_coaxial") {
            addCoaxialConstraint(p0.nodeId, p0.portName, node.id, portName);
          } else {
            const dist = Math.hypot(wp.x - p0.x, wp.y - p0.y);
            addAxialDistanceConstraint(
              p0.nodeId,
              p0.portName,
              node.id,
              portName,
              Math.max(10, dist)
            );
          }
        }
        setPendingPorts([]);
        setTool("select");
      }
    }
  };

  const startRotationDrag = (
    e: React.PointerEvent,
    movableIds: string[],
    centerX: number,
    centerY: number
  ) => {
    if (!isDesignStage || e.button !== 0 || movableIds.length === 0) return;
    e.stopPropagation();
    e.preventDefault();
    const { wx, wy } = getLocalCoords(e);
    captureSvgPointer(e.pointerId);
    beginNodesDrag(movableIds, "rotate");
    setDragOp({
      kind: "rotate",
      pointerId: e.pointerId,
      centerX,
      centerY,
      startAngleRad: Math.atan2(wy - centerY, wx - centerX),
      movableIds,
      currentDeltaDeg: 0,
    });
  };

  const renderComponentSymbol = (node: InstrumentNodeDTO) => {
    const meta = COMPONENT_REGISTRY[node.kind];
    const isSelected = selectedSet.has(node.id);
    const isSingleSelected = isSelected && selectedNodeIds.length === 1;
    const isHovered = hoveredNodeId === node.id;
    const isConflict =
      solveReport && !solveReport.converged && solveReport.conflicting_constraints.some((s) => s.includes(node.id));
    const stroke = isConflict
      ? pal.danger
      : isSelected
        ? pal.accent
        : node.fixed
          ? pal.strokeFixed
          : pal.stroke;

    const pos = worldToScreen(node.pose.x, node.pose.y);
    const angleDeg = (-node.pose.rz * 180) / Math.PI;
    const s = cam.scale;
    const apR = node.params.aperture_radius_mm ?? 12.7;
    const rPx = Math.max(8, apR * s);
    const fpL = meta.footprintMm.length * s;
    const fpW = meta.footprintMm.width * s;
    const focalLength = node.params.focal_length_mm ?? meta.defaultParams.focal_length_mm;
    const es = node.error_spec;
    const deviation = isDesignStage ? 0 : Math.hypot(es?.dx_mm ?? 0, es?.dy_mm ?? 0, es?.dz_mm ?? 0);
    const hasPin = project.constraints.some(
      (c) => c.enabled && c.type === "position_pin" && c.node_id === node.id
    );

    const secondaryTag = cam.scale >= 0.55 ? getSecondaryNodeTag(node, hasPin, deviation) : "";
    const primaryW = estimateTextWidthPx(node.id, 10.5);
    const secondaryW = secondaryTag ? estimateTextWidthPx(secondaryTag, 9.5) + 6 : 0;
    const labelWidth = Math.max(44, primaryW + secondaryW + 14);

    const nodeCursor =
      spacePanning
        ? "grab"
        : activeTool !== "select"
          ? "crosshair"
          : !isDesignStage || node.fixed
            ? "pointer"
            : "move";

    const rotHandleDist = rPx + 22;
    const rotRad = -node.pose.rz - Math.PI / 2;
    const rotHx = Math.cos(rotRad) * rotHandleDist;
    const rotHy = Math.sin(rotRad) * rotHandleDist;
    const rzDeg = Math.round(((node.pose.rz * 180) / Math.PI + 360) % 360);

    return (
      <g
        key={node.id}
        transform={`translate(${pos.sx}, ${pos.sy})`}
        style={{ cursor: nodeCursor }}
        onPointerEnter={() => setHoveredNodeId(node.id)}
        onPointerLeave={() => setHoveredNodeId((prev) => (prev === node.id ? null : prev))}
        onPointerDown={(e) => {
          hideContextMenu();
          if (e.button === 2) {
            e.stopPropagation();
            e.preventDefault();
            captureSvgPointer(e.pointerId);
            setDragOp({
              kind: "pan",
              pointerId: e.pointerId,
              startX: e.clientX,
              startY: e.clientY,
              camX: cam.x,
              camY: cam.y,
              moved: false,
              rightClickTarget: { type: "node", nodeId: node.id },
            });
            return;
          }
          if (e.button !== 0 || activeTool !== "select" || spacePanning || e.altKey) return;
          e.stopPropagation();

          if (e.shiftKey) {
            toggleNodeSelection(node.id);
            return;
          }

          const keepMulti = selectedNodeIds.length > 1 && selectedSet.has(node.id);
          const targetIds = keepMulti ? selectedNodeIds : [node.id];
          if (!keepMulti) {
            selectNode(node.id);
          }

          if (!isDesignStage) return;

          const movableIds = targetIds.filter((id) => {
            const item = project.nodes.find((x) => x.id === id);
            return item && !item.fixed;
          });
          const skippedFixedCount = targetIds.length - movableIds.length;

          if (movableIds.length === 0) {
            captureSvgPointer(e.pointerId);
            setDragOp({
              kind: "fixed_click",
              pointerId: e.pointerId,
              startClientX: e.clientX,
              startClientY: e.clientY,
              notified: false,
            });
            return;
          }

          const { wx, wy } = getLocalCoords(e);
          const anchorId = movableIds.includes(node.id) ? node.id : movableIds[0];
          const anchorNode = project.nodes.find((x) => x.id === anchorId) ?? node;
          captureSvgPointer(e.pointerId);
          beginNodesDrag(movableIds, "translate");
          setDragOp({
            kind: "translate",
            pointerId: e.pointerId,
            anchorId,
            offsetX: wx - anchorNode.pose.x,
            offsetY: wy - anchorNode.pose.y,
            movableIds,
            startClientX: e.clientX,
            startClientY: e.clientY,
            moved: false,
            narrowOnClickId: keepMulti ? node.id : undefined,
            singlePinned: movableIds.length === 1 && hasPin,
            skippedFixedCount,
          });
        }}
      >
        <circle r={Math.max(14, rPx + 6)} fill="transparent" />

        {(isSelected || isHovered) && (
          <circle
            r={rPx + 8}
            fill={isSelected ? pal.accentSoft : "none"}
            stroke={pal.accent}
            strokeOpacity={isSelected ? 0.72 : 0.38}
            strokeWidth={isSelected ? SWISS_STROKE.base : SWISS_STROKE.hairline}
            strokeDasharray={isSelected ? "3.5 2.5" : undefined}
            pointerEvents="none"
          />
        )}

        <g transform={`rotate(${angleDeg})`}>
          {showMechanicalFootprint && (
            <rect
              x={node.kind === "laser" ? -fpL : -fpL / 2}
              y={-fpW / 2}
              width={fpL}
              height={fpW}
              rx={2}
              fill={pal.footprintBg}
              stroke={isSelected ? pal.accent : pal.footprintStroke}
              strokeDasharray="3 2"
              strokeWidth={SWISS_STROKE.hairline}
            />
          )}

          {renderSwissSymbol({
            kind: node.kind,
            apR,
            focalLengthMm: focalLength,
            geometryMode: node.geometry_mode,
            stroke,
            beamColor,
            scale: s,
            pal,
          })}
        </g>

        {isDesignStage && hasPin && !node.fixed && (
          <g aria-hidden="true" pointerEvents="none">
            <circle r={4.2} fill={pal.portFill} stroke={pal.pin} strokeWidth={1.4} />
            <circle r={1.6} fill={pal.pin} />
          </g>
        )}

        {!isDesignStage &&
          (() => {
            const sc = triageReport?.surface_clearances?.find((c) => c.node_id === node.id);
            if (!sc || sc.clipping_loss <= 0.02) return null;
            return (
              <circle
                r={Math.max(rPx, 10) + 7}
                fill="none"
                stroke={pal.danger}
                strokeWidth={SWISS_STROKE.alert}
                strokeDasharray="4 2"
                pointerEvents="none"
              />
            );
          })()}

        {isDesignStage && isSingleSelected && !node.fixed && activeTool === "select" && (
          <g
            style={{ cursor: "grab" }}
            onPointerDown={(e) => startRotationDrag(e, [node.id], node.pose.x, node.pose.y)}
          >
            <line
              x1={0}
              y1={0}
              x2={rotHx}
              y2={rotHy}
              stroke={pal.accent}
              strokeWidth={SWISS_STROKE.hairline}
              strokeDasharray="2.5 2"
              pointerEvents="none"
            />
            <circle cx={rotHx} cy={rotHy} r={11} fill="transparent" />
            <circle
              cx={rotHx}
              cy={rotHy}
              r={5.2}
              fill={pal.bench}
              stroke={pal.accent}
              strokeWidth={1.6}
            />
            <circle cx={rotHx} cy={rotHy} r={1.8} fill={pal.accent} pointerEvents="none" />
            <text
              x={rotHx + (rotHx >= 0 ? 9 : -9)}
              y={rotHy + 3}
              textAnchor={rotHx >= 0 ? "start" : "end"}
              fontFamily="var(--font-mono)"
              fontSize={9.5}
              fontWeight={600}
              fill={pal.accentText}
              pointerEvents="none"
            >
              {rzDeg}°
            </text>
          </g>
        )}

        <g transform={`translate(0, ${rPx + 15})`} pointerEvents="none">
          <rect
            x={-labelWidth / 2}
            y={-8.5}
            width={labelWidth}
            height={16}
            rx={8}
            fill={pal.labelBg}
            stroke={isSelected ? pal.accent : isHovered ? pal.labelBorder : "none"}
            strokeWidth={SWISS_STROKE.hairline}
          />
          <text
            textAnchor="middle"
            y={2.5}
            fontSize={10.5}
            fontWeight={isSelected ? 600 : 500}
            fill={isSelected ? pal.accentText : pal.labelText}
          >
            <tspan>{node.id}</tspan>
            {secondaryTag && (
              <tspan
                fontFamily="var(--font-mono)"
                fontSize={9.5}
                fontWeight={500}
                fill={isSelected ? pal.accentText : pal.labelMuted}
              >
                {" "}
                {secondaryTag}
              </tspan>
            )}
          </text>
        </g>
      </g>
    );
  };

  const renderSmartDimensions = (c: ConstraintSpecDTO, idx: number) => {
    if (c.type !== "axial_distance") return null;
    const nodeA = project.nodes.find((n) => n.id === c.node_a);
    const nodeB = project.nodes.find((n) => n.id === c.node_b);
    if (!nodeA || !nodeB) return null;
    const pa = getWorldPort2D(nodeA, c.port_a);
    const pb = getWorldPort2D(nodeB, c.port_b);
    if (!pa || !pb) return null;

    const p1 = worldToScreen(pa.x, pa.y);
    const p2 = worldToScreen(pb.x, pb.y);
    const dx = p2.sx - p1.sx;
    const dy = p2.sy - p1.sy;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const defaultOffset = (idx % 2 === 0 ? -1 : 1) * (40 + Math.floor(idx / 2) * 16);
    const offsetPx = dimOffsets[c.id] ?? defaultOffset;
    const d1 = { x: p1.sx + nx * offsetPx, y: p1.sy + ny * offsetPx };
    const d2 = { x: p2.sx + nx * offsetPx, y: p2.sy + ny * offsetPx };
    const mid = { x: (d1.x + d2.x) / 2, y: (d1.y + d2.y) / 2 };
    const baseMid = { x: (p1.sx + p2.sx) / 2, y: (p1.sy + p2.sy) / 2 };

    const isSelected = c.id === selectedConstraintId;
    const dimColor = !c.enabled ? pal.dimMuted : isSelected ? pal.accent : pal.dimText;
    const valStr = `${c.distance_mm.toFixed(1)} mm`;
    const pillW = Math.max(58, estimateTextWidthPx(valStr, 10) + 14);

    return (
      <g
        key={c.id || `dim_${idx}`}
        style={{ cursor: "ns-resize" }}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.stopPropagation();
          selectConstraint(c.id);
          captureSvgPointer(e.pointerId);
          setDragOp({
            kind: "dim_offset",
            pointerId: e.pointerId,
            constraintId: c.id,
            midX: baseMid.x,
            midY: baseMid.y,
            nx,
            ny,
          });
        }}
        onDoubleClick={(e) => {
          e.stopPropagation();
          setEditingDim({
            constraintId: c.id,
            screenX: mid.x,
            screenY: mid.y,
            value: String(c.distance_mm),
          });
        }}
      >
        <line
          x1={p1.sx}
          y1={p1.sy}
          x2={d1.x + nx * Math.sign(offsetPx || 1) * 4}
          y2={d1.y + ny * Math.sign(offsetPx || 1) * 4}
          stroke={pal.dimLine}
          strokeDasharray="2 2"
          strokeWidth={SWISS_STROKE.hairline}
        />
        <line
          x1={p2.sx}
          y1={p2.sy}
          x2={d2.x + nx * Math.sign(offsetPx || 1) * 4}
          y2={d2.y + ny * Math.sign(offsetPx || 1) * 4}
          stroke={pal.dimLine}
          strokeDasharray="2 2"
          strokeWidth={SWISS_STROKE.hairline}
        />
        <line x1={d1.x} y1={d1.y} x2={d2.x} y2={d2.y} stroke="transparent" strokeWidth={14} />
        <line
          x1={d1.x}
          y1={d1.y}
          x2={d2.x}
          y2={d2.y}
          stroke={dimColor}
          strokeWidth={isSelected ? SWISS_STROKE.emphasis : SWISS_STROKE.base}
          strokeDasharray={c.enabled ? undefined : "4 3"}
        />
        <circle cx={d1.x} cy={d1.y} r={2.2} fill={dimColor} />
        <circle cx={d2.x} cy={d2.y} r={2.2} fill={dimColor} />
        <rect
          x={mid.x - pillW / 2}
          y={mid.y - 9}
          width={pillW}
          height={18}
          rx={9}
          fill={pal.labelBg}
          stroke={isSelected ? pal.accent : pal.labelBorder}
          strokeWidth={SWISS_STROKE.hairline}
        />
        <text
          x={mid.x}
          y={mid.y + 3.2}
          textAnchor="middle"
          fontFamily="var(--font-mono)"
          fontSize={10}
          fontWeight={600}
          fill={dimColor}
        >
          {valStr}
        </text>
      </g>
    );
  };

  const ctxSingleNode =
    ctxTarget.type === "node"
      ? project.nodes.find((n) => n.id === ctxTarget.nodeId) ?? null
      : null;
  const ctxSinglePin = ctxSingleNode
    ? project.constraints.find((c) => c.type === "position_pin" && c.node_id === ctxSingleNode.id) ?? null
    : null;

  const svgCursor =
    dragOp?.kind === "pan"
      ? "grabbing"
      : dragOp?.kind === "bench_resize"
        ? edgeCursor(dragOp.edge)
        : spacePanning
          ? "grab"
          : hoveredEdge
            ? edgeCursor(hoveredEdge)
            : activeTool === "select"
              ? "default"
              : "crosshair";

  return (
    <div
      ref={containerRef}
      className="canvas-2d-viewport"
      style={{
        width: "100%",
        height: "100%",
        position: "relative",
        overflow: "hidden",
        background: "var(--canvas-bg)",
        userSelect: "none",
      }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <canvas
        ref={canvasRef}
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
      />

      <svg
        ref={svgRef}
        width={size.width}
        height={size.height}
        style={{ position: "absolute", inset: 0, display: "block", cursor: svgCursor, touchAction: "none" }}
        onPointerDown={handleSvgPointerDown}
        onPointerMove={handleSvgPointerMove}
        onPointerUp={handleSvgPointerUp}
      >
        {tolerancePolygonPoints && (
          <polygon
            points={tolerancePolygonPoints}
            fill={pal.warn}
            fillOpacity={0.18}
            stroke={pal.warn}
            strokeDasharray="3 2"
            strokeWidth={SWISS_STROKE.hairline}
            pointerEvents="none"
          />
        )}

        {beamBranchPolygons.map((poly) => (
          <polygon
            key={poly.id}
            points={poly.points}
            fill={beamColor}
            fillOpacity={pal.beamEnvelopeOpacity}
            pointerEvents="none"
          />
        ))}
        {segments.map((seg, i) => {
          const p1 = worldToScreen(seg.start_mm[0], seg.start_mm[1]);
          const p2 = worldToScreen(seg.end_mm[0], seg.end_mm[1]);
          const dx = p2.sx - p1.sx;
          const dy = p2.sy - p1.sy;
          const len = Math.hypot(dx, dy);
          const mx = (p1.sx + p2.sx) / 2;
          const my = (p1.sy + p2.sy) / 2;
          const ang = (Math.atan2(dy, dx) * 180) / Math.PI;
          return (
            <g key={i} pointerEvents="none">
              <line
                x1={p1.sx}
                y1={p1.sy}
                x2={p2.sx}
                y2={p2.sy}
                stroke={beamColor}
                strokeWidth={1.45}
                strokeOpacity={0.92}
              />
              {len >= 56 && (
                <path
                  d="M -4 -2.8 L 1.4 0 L -4 2.8"
                  transform={`translate(${mx.toFixed(1)} ${my.toFixed(1)}) rotate(${ang.toFixed(1)})`}
                  fill="none"
                  stroke={beamColor}
                  strokeWidth={1.35}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}
            </g>
          );
        })}

        {isDesignStage &&
          project.constraints.map((c, idx) => {
            if (c.type !== "coaxial") return null;
            const na = project.nodes.find((n) => n.id === c.node_a);
            const nb = project.nodes.find((n) => n.id === c.node_b);
            if (!na || !nb) return null;
            const pa = getWorldPort2D(na, c.port_a);
            const pb = getWorldPort2D(nb, c.port_b);
            if (!pa || !pb) return null;
            const s1 = worldToScreen(pa.x, pa.y);
            const s2 = worldToScreen(pb.x, pb.y);
            const isSel = c.id === selectedConstraintId;
            return (
              <g
                key={c.id || `coax_${idx}`}
                style={{ cursor: "pointer" }}
                onPointerDown={(e) => {
                  if (e.button !== 0) return;
                  e.stopPropagation();
                  selectConstraint(c.id);
                }}
              >
                <line x1={s1.sx} y1={s1.sy} x2={s2.sx} y2={s2.sy} stroke="transparent" strokeWidth={12} />
                <line
                  x1={s1.sx}
                  y1={s1.sy}
                  x2={s2.sx}
                  y2={s2.sy}
                  stroke={!c.enabled ? pal.coaxDisabled : isSel ? pal.accent : pal.coaxDefault}
                  strokeWidth={isSel ? SWISS_STROKE.emphasis : SWISS_STROKE.hairline}
                  strokeDasharray="5 4"
                />
              </g>
            );
          })}

        {isDesignStage &&
          project.constraints.map((c, idx) => {
            if (c.type !== "mirror_reflection") return null;
            const nIn = project.nodes.find((n) => n.id === c.in_node);
            const nMir = project.nodes.find((n) => n.id === c.mirror_node);
            const nOut = project.nodes.find((n) => n.id === c.out_node);
            if (!nIn || !nMir || !nOut) return null;
            const pIn = getWorldPort2D(nIn, c.in_port);
            const pMir = getWorldPort2D(nMir, c.mirror_port);
            const pOut = getWorldPort2D(nOut, c.out_port);
            if (!pIn || !pMir || !pOut) return null;
            const sIn = worldToScreen(pIn.x, pIn.y);
            const sMir = worldToScreen(pMir.x, pMir.y);
            const sOut = worldToScreen(pOut.x, pOut.y);
            const isSel = c.id === selectedConstraintId;
            const pts = `${sIn.sx},${sIn.sy} ${sMir.sx},${sMir.sy} ${sOut.sx},${sOut.sy}`;
            return (
              <g
                key={c.id || `refl_${idx}`}
                style={{ cursor: "pointer" }}
                onPointerDown={(e) => {
                  if (e.button !== 0) return;
                  e.stopPropagation();
                  selectConstraint(c.id);
                }}
              >
                <polyline fill="none" points={pts} stroke="transparent" strokeWidth={12} />
                <polyline
                  fill="none"
                  points={pts}
                  stroke={!c.enabled ? pal.coaxDisabled : isSel ? pal.accent : pal.warn}
                  strokeWidth={isSel ? SWISS_STROKE.emphasis : SWISS_STROKE.base}
                  strokeDasharray="6 3"
                />
              </g>
            );
          })}

        {isDesignStage && project.constraints.map((c, idx) => renderSmartDimensions(c, idx))}
        {project.nodes.map((n) => renderComponentSymbol(n))}

        {multiSelectionBox && (
          <g>
            <rect
              x={multiSelectionBox.minSx}
              y={multiSelectionBox.minSy}
              width={multiSelectionBox.maxSx - multiSelectionBox.minSx}
              height={multiSelectionBox.maxSy - multiSelectionBox.minSy}
              rx={5}
              fill={pal.accentSoft}
              fillOpacity={0.35}
              stroke={pal.accent}
              strokeWidth={SWISS_STROKE.hairline}
              strokeDasharray="4 3"
              pointerEvents="none"
            />
            {isDesignStage && multiSelectionBox.movableIds.length > 0 && activeTool === "select" && (
              <g
                style={{ cursor: "grab" }}
                onPointerDown={(e) =>
                  startRotationDrag(
                    e,
                    multiSelectionBox.movableIds,
                    multiSelectionBox.centerX,
                    multiSelectionBox.centerY
                  )
                }
              >
                <line
                  x1={(multiSelectionBox.minSx + multiSelectionBox.maxSx) / 2}
                  y1={multiSelectionBox.minSy}
                  x2={(multiSelectionBox.minSx + multiSelectionBox.maxSx) / 2}
                  y2={multiSelectionBox.minSy - 22}
                  stroke={pal.accent}
                  strokeWidth={SWISS_STROKE.hairline}
                  strokeDasharray="2.5 2"
                  pointerEvents="none"
                />
                <circle
                  cx={(multiSelectionBox.minSx + multiSelectionBox.maxSx) / 2}
                  cy={multiSelectionBox.minSy - 22}
                  r={11}
                  fill="transparent"
                />
                <circle
                  cx={(multiSelectionBox.minSx + multiSelectionBox.maxSx) / 2}
                  cy={multiSelectionBox.minSy - 22}
                  r={5.5}
                  fill={pal.bench}
                  stroke={pal.accent}
                  strokeWidth={1.6}
                />
                <circle
                  cx={(multiSelectionBox.minSx + multiSelectionBox.maxSx) / 2}
                  cy={multiSelectionBox.minSy - 22}
                  r={1.8}
                  fill={pal.accent}
                  pointerEvents="none"
                />
                {dragOp?.kind === "rotate" && (
                  <text
                    x={(multiSelectionBox.minSx + multiSelectionBox.maxSx) / 2 + 10}
                    y={multiSelectionBox.minSy - 19}
                    fontFamily="var(--font-mono)"
                    fontSize={10}
                    fontWeight={600}
                    fill={pal.accentText}
                    pointerEvents="none"
                  >
                    {dragOp.currentDeltaDeg > 0 ? `+${dragOp.currentDeltaDeg}°` : `${dragOp.currentDeltaDeg}°`}
                  </text>
                )}
              </g>
            )}
          </g>
        )}

        {escapedRays.map((ray) => {
          const p1 = worldToScreen(ray.start_mm[0], ray.start_mm[1]);
          const p2 = worldToScreen(ray.end_mm[0], ray.end_mm[1]);
          const dx = p2.sx - p1.sx;
          const dy = p2.sy - p1.sy;
          const vertical = Math.hypot(ray.direction[0], ray.direction[1]) < 1e-6;
          const arrowX = p1.sx + dx * 0.64;
          const arrowY = p1.sy + dy * 0.64;
          const head = Math.max(4, Math.min(8, Math.hypot(dx, dy) / 3));
          return (
            <g key={`escaped:${ray.from_node_id}:${ray.branch_id}`} pointerEvents="none">
              <line
                x1={p1.sx}
                y1={p1.sy}
                x2={p2.sx}
                y2={p2.sy}
                stroke={pal.warn}
                strokeWidth={1.6}
                strokeDasharray="7 5"
              />
              {vertical ? (
                <text
                  x={arrowX + 9}
                  y={arrowY + 4}
                  textAnchor="middle"
                  fontSize={12}
                  fill={pal.warn}
                  stroke={pal.haloStroke}
                  strokeWidth={3}
                  paintOrder="stroke"
                >
                  {ray.direction[2] > 0 ? "⊙" : "⊗"}
                </text>
              ) : (
                <path
                  d={`M ${-head} ${-head / 2} L 0 0 L ${-head} ${head / 2}`}
                  transform={`translate(${arrowX} ${arrowY}) rotate(${(Math.atan2(dy, dx) * 180) / Math.PI})`}
                  fill="none"
                  stroke={pal.warn}
                  strokeWidth={1.6}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}
              <text
                x={arrowX + (vertical ? 18 : 0)}
                y={arrowY - (vertical ? 0 : 10)}
                textAnchor={vertical ? "start" : "middle"}
                fontFamily="var(--font-mono)"
                fontSize={10}
                fontWeight={600}
                fill={pal.warn}
                stroke={pal.haloStroke}
                strokeWidth={3}
                paintOrder="stroke"
              >
                {ray.branch_id} · 逸出
              </text>
            </g>
          );
        })}

        {detectedSegments.map((segment, index) => {
          const pEnd = worldToScreen(segment.end_mm[0], segment.end_mm[1]);
          return (
            <g key={`detected:${index}`} pointerEvents="none">
              <circle
                cx={pEnd.sx}
                cy={pEnd.sy}
                r={5}
                fill="none"
                stroke={pal.ok}
                strokeWidth={1.3}
                strokeDasharray="2.5 1.5"
              />
            </g>
          );
        })}

        {isDesignStage &&
          project.nodes.map((node) => {
            const meta = COMPONENT_REGISTRY[node.kind];
            const portMode =
              activeTool === "connect_coaxial" || activeTool === "dimension" || activeTool === "reflect";
            return getNodePorts(node).map((pt) => {
              const wp = getWorldPort2D(node, pt.name);
              if (!wp) return null;
              const base = worldToScreen(wp.x, wp.y);
              const offsetPx = portMode ? 22 : 0;
              const hx = base.sx + wp.dx * offsetPx;
              const hy = base.sy - wp.dy * offsetPx;
              const isActive = pendingPorts.some((p) => p.nodeId === node.id && p.portName === pt.name);
              const isHovered = hoveredPort?.nodeId === node.id && hoveredPort?.portName === pt.name;
              return (
                <g
                  key={`${node.id}.${pt.name}`}
                  style={{ cursor: portMode ? "pointer" : "inherit" }}
                  onPointerEnter={() => {
                    if (portMode) setHoveredPort({ nodeId: node.id, portName: pt.name });
                  }}
                  onPointerLeave={() => {
                    if (isHovered) setHoveredPort(null);
                  }}
                  onPointerDown={(e) => handlePortPointerDown(e, node, pt.name)}
                >
                  {portMode && (
                    <line
                      x1={base.sx}
                      y1={base.sy}
                      x2={hx}
                      y2={hy}
                      stroke={isActive || isHovered ? pal.accent : pal.dimLine}
                      strokeWidth={SWISS_STROKE.base}
                    />
                  )}
                  {portMode && <circle cx={hx} cy={hy} r={14} fill="transparent" />}
                  <circle
                    cx={hx}
                    cy={hy}
                    r={portMode ? (isActive || isHovered ? 7 : 5.2) : 2.6}
                    fill={isActive ? pal.accent : isHovered ? pal.accentHover : pal.portFill}
                    stroke={isActive || isHovered || portMode ? pal.accent : meta.accentColor}
                    strokeWidth={portMode ? 1.8 : 1.2}
                  />
                  {portMode && (
                    <g transform={`translate(${hx}, ${hy + (pt.name === "in" ? -14 : 18)})`} pointerEvents="none">
                      <rect
                        x={isHovered ? -36 : -15}
                        y={-9}
                        width={isHovered ? 72 : 30}
                        height={15}
                        rx={7.5}
                        fill={isActive || isHovered ? pal.accent : pal.labelBg}
                        stroke={isActive || isHovered ? pal.accent : pal.labelBorder}
                        strokeWidth={SWISS_STROKE.hairline}
                      />
                      <text
                        textAnchor="middle"
                        y={2}
                        fontFamily="var(--font-mono)"
                        fontSize={9.5}
                        fontWeight={600}
                        fill={isActive || isHovered ? (isDark ? "#0a0e14" : "#ffffff") : pal.dimText}
                      >
                        {isHovered ? `${node.id}.${pt.name}` : `.${pt.name}`}
                      </text>
                    </g>
                  )}
                </g>
              );
            });
          })}

        {pendingPorts.length > 0 && (
          <polyline
            fill="none"
            pointerEvents="none"
            points={[
              ...pendingPorts.map((p) => {
                const sp = worldToScreen(p.x, p.y);
                return `${sp.sx},${sp.sy}`;
              }),
              `${worldToScreen(cursorWorld.x, cursorWorld.y).sx},${worldToScreen(cursorWorld.x, cursorWorld.y).sy}`,
            ].join(" ")}
            stroke={activeTool === "reflect" ? pal.warn : pal.accent}
            strokeWidth={1.6}
            strokeDasharray="4 3"
          />
        )}

        {activeTool === "place" &&
          placingKind &&
          (() => {
            const pitch = project.bench.gridPitchMm || 25;
            const gx = snapToGrid ? Math.round(cursorWorld.x / pitch) * pitch : cursorWorld.x;
            const gy = snapToGrid ? Math.round(cursorWorld.y / pitch) * pitch : cursorWorld.y;
            const sp = worldToScreen(gx, gy);
            const meta = COMPONENT_REGISTRY[placingKind];
            return (
              <g transform={`translate(${sp.sx}, ${sp.sy})`} opacity={0.72} pointerEvents="none">
                <g transform={`rotate(${-placeAngleDeg})`}>
                  <rect
                    x={(placingKind === "laser" ? -meta.footprintMm.length : -meta.footprintMm.length / 2) * cam.scale}
                    y={-meta.footprintMm.width * cam.scale * 0.5}
                    width={meta.footprintMm.length * cam.scale}
                    height={meta.footprintMm.width * cam.scale}
                    rx={2}
                    fill={pal.accentSoft}
                    stroke={pal.accent}
                    strokeWidth={SWISS_STROKE.hairline}
                    strokeDasharray="3 2"
                  />
                  {renderSwissSymbol({
                    kind: placingKind,
                    apR: meta.defaultParams.aperture_radius_mm ?? 12.7,
                    focalLengthMm: meta.defaultParams.focal_length_mm,
                    stroke: pal.accent,
                    beamColor,
                    scale: cam.scale,
                    pal,
                  })}
                </g>
                <text
                  y={Math.max(14, (meta.defaultParams.aperture_radius_mm ?? 12.7) * cam.scale) + 16}
                  textAnchor="middle"
                  fontFamily="var(--font-mono)"
                  fontSize={9.5}
                  fontWeight={600}
                  fill={pal.accentText}
                >
                  {placeAngleDeg}° · 按 R 旋转
                </text>
              </g>
            );
          })()}

        {dragOp?.kind === "marquee" &&
          dragOp.moved &&
          (() => {
            const x = Math.min(dragOp.startSx, dragOp.currSx);
            const y = Math.min(dragOp.startSy, dragOp.currSy);
            const w = Math.abs(dragOp.currSx - dragOp.startSx);
            const h = Math.abs(dragOp.currSy - dragOp.startSy);
            const crossing = dragOp.currSx < dragOp.startSx;
            return (
              <rect
                x={x}
                y={y}
                width={w}
                height={h}
                fill={crossing ? pal.okSoft : pal.accentSoft}
                stroke={crossing ? pal.ok : pal.accent}
                strokeWidth={SWISS_STROKE.base}
                strokeDasharray={crossing ? "4 3" : undefined}
                pointerEvents="none"
              />
            );
          })()}
      </svg>

      {editingDim && (
        <form
          style={{
            position: "absolute",
            left: editingDim.screenX - 42,
            top: editingDim.screenY - 14,
            zIndex: 20,
          }}
          onSubmit={(e) => {
            e.preventDefault();
            const val = Number(editingDim.value);
            if (Number.isFinite(val) && val > 0) {
              updateConstraintDistance(editingDim.constraintId, val);
            }
            setEditingDim(null);
          }}
        >
          <input
            autoFocus
            type="number"
            step={5}
            className="mono-num"
            value={editingDim.value}
            onChange={(e) => setEditingDim({ ...editingDim, value: e.target.value })}
            onBlur={() => setEditingDim(null)}
            style={{
              width: 84,
              padding: "2px 6px",
              fontSize: 12,
              fontWeight: 600,
              border: "2px solid var(--accent)",
              borderRadius: 5,
              background: "var(--surface)",
              color: "var(--text)",
              outline: "none",
              boxShadow: "var(--shadow-lg)",
            }}
          />
        </form>
      )}

      {/* Responsive Top HUD Bar */}
      <div className="canvas-2d-top-hud">
        {isDesignStage ? (
          <div role="toolbar" aria-label="2D CAD 工具" className="hud-island">
            {(
              [
                ["select", "选择", "V", IconSelect],
                ["connect_coaxial", "共轴", "W", IconCoaxial],
                ["dimension", "尺寸", "D", IconDimension],
                ["reflect", "反射", "M", IconReflect],
              ] as const
            ).map(([tool, label, keyCap, Icon]) => (
              <button
                key={tool}
                type="button"
                className="hud-tool-btn"
                data-active={activeTool === tool}
                onClick={() => setTool(tool)}
              >
                <Icon size={13} />
                <span>{label}</span>
                <kbd className="hud-kbd">{keyCap}</kbd>
              </button>
            ))}
          </div>
        ) : (
          <div />
        )}

        <div className="hud-island mono-num" style={{ gap: 6, padding: "3px 8px" }}>
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              fontSize: 11,
              color: "var(--text-secondary)",
              cursor: "pointer",
            }}
          >
            <input type="checkbox" checked={snapToGrid} onChange={(e) => setSnapToGrid(e.target.checked)} />
            <span className="hud-view-label" style={{ fontFamily: "var(--font-sans)" }}>
              吸附
            </span>
          </label>
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              fontSize: 11,
              color: "var(--text-secondary)",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={showMechanicalFootprint}
              onChange={(e) => setShowMechanicalFootprint(e.target.checked)}
            />
            <span className="hud-view-label" style={{ fontFamily: "var(--font-sans)" }}>
              外框
            </span>
          </label>
          <span className="topbar-divider" aria-hidden="true" />
          <button
            type="button"
            className="hud-tool-btn"
            style={{ height: 22, padding: "0 5px" }}
            onClick={fitView}
            aria-label="适配光路视野"
          >
            <IconFitView size={13} />
            <kbd className="hud-kbd">F</kbd>
          </button>
          <span className="topbar-divider" aria-hidden="true" />
          <span role="status" style={{ fontSize: 10.5, fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ color: "var(--ok)" }}>命中 {detectedSegments.length}</span>
            {escapedRays.length > 0 && (
              <span style={{ color: "var(--warn)" }}>· 逸出 {escapedRays.length}</span>
            )}
          </span>
        </div>
      </div>

      {toastMsg && (
        <div role="status" aria-live="polite" className="canvas-toast">
          {toastMsg}
        </div>
      )}

      {/* Bottom-left coordinate, zoom, bench size & auto-expand hint */}
      <div
        style={{
          position: "absolute",
          bottom: 10,
          left: 10,
          display: "inline-flex",
          alignItems: "center",
          gap: 6,
          maxWidth: "calc(100% - 210px)",
          zIndex: 6,
        }}
      >
        <div
          className="hud-pill mono-num"
          style={{
            overflow: "hidden",
            whiteSpace: "nowrap",
            pointerEvents: "none",
          }}
        >
          <span>
            ({cursorWorld.x.toFixed(1)}, {cursorWorld.y.toFixed(1)}) mm
          </span>
          <span style={{ color: "var(--border-strong)" }}>·</span>
          <span>{Math.round(cam.scale * 100)}%</span>
          <span style={{ color: "var(--border-strong)" }}>·</span>
          <span>
            {Math.round(project.bench.widthMm)}×{Math.round(project.bench.heightMm)}
          </span>
          {selectedNodeIds.length > 1 && (
            <>
              <span style={{ color: "var(--border-strong)" }}>·</span>
              <span style={{ color: "var(--accent-text)", fontWeight: 600 }}>
                已选 {selectedNodeIds.length}
              </span>
            </>
          )}
          {activeTool === "connect_coaxial" && (
            <span style={{ color: "var(--accent-text)", fontWeight: 600, fontFamily: "var(--font-sans)" }}>
              {pendingPorts[0] ? `${pendingPorts[0].nodeId}.${pendingPorts[0].portName} → 目标端口` : "点选起始端口"}
            </span>
          )}
          {activeTool === "dimension" && (
            <span style={{ color: "var(--accent-text)", fontWeight: 600, fontFamily: "var(--font-sans)" }}>
              {pendingPorts[0] ? `${pendingPorts[0].nodeId}.${pendingPorts[0].portName} → 目标端口` : "依次点选两端口"}
            </span>
          )}
          {activeTool === "reflect" && (
            <span style={{ color: "var(--warn)", fontWeight: 600, fontFamily: "var(--font-sans)" }}>
              {pendingPorts.length === 0
                ? "① 入射端口"
                : pendingPorts.length === 1
                  ? `② 反射面 (${pendingPorts[0].nodeId}→?)`
                  : `③ 下游端口 (${pendingPorts[0].nodeId}→${pendingPorts[1].nodeId}→?)`}
            </span>
          )}
        </div>

        {outOfBoundsNodes.length > 0 && (
          <button
            type="button"
            className="hud-pill"
            style={{
              cursor: "pointer",
              borderColor: "var(--warn-border)",
              color: "var(--warn)",
              fontWeight: 600,
              whiteSpace: "nowrap",
            }}
            onClick={expandBenchToFitNodes}
          >
            扩展台面以容纳 ({outOfBoundsNodes.length})
          </button>
        )}
      </div>

      {/* Bottom-right DoF status pill + native light-dismiss diagnostic popover */}
      {solveReport &&
        (!isDesignStage ? (
          <div
            className="dof-trigger"
            data-status={
              triageReport?.overall_status === "action_required"
                ? "error"
                : triageReport?.overall_status === "compensable"
                  ? "warn"
                  : "ok"
            }
            style={{ cursor: "default" }}
          >
            <span className="dof-trigger-dot" aria-hidden="true" />
            <span>
              位姿已锁定 ·{" "}
              {triageReport?.has_beam
                ? triageReport.overall_status === "action_required"
                  ? `必调 ${triageReport.summary.human_must_count}`
                  : triageReport.overall_status === "compensable"
                    ? `SLM可吸收 ${triageReport.summary.slm_absorbable_count}`
                    : "就绪"
                : "无光束"}
            </span>
          </div>
        ) : (
          <>
            <button
              type="button"
              popoverTarget={dofPopoverId}
              className="dof-trigger mono-num"
              data-status={
                !solveReport.converged ? "error" : solveReport.dof_remaining === 0 ? "ok" : "warn"
              }
            >
              <span className="dof-trigger-dot" aria-hidden="true" />
              <span style={{ fontFamily: "var(--font-sans)" }}>
                {!solveReport.converged
                  ? `冲突 · ${solveReport.conflicting_constraints.length}`
                  : solveReport.dof_remaining === 0
                    ? `完全约束 · 0/${solveReport.dof_total}`
                    : `欠约束 · ${solveReport.dof_remaining}/${solveReport.dof_total} DoF`}
              </span>
            </button>
            <div ref={dofPopoverRef} id={dofPopoverId} popover="auto" className="dof-popover">
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
                <strong style={{ fontSize: 11.5 }}>
                  {!solveReport.converged
                    ? "约束冲突"
                    : solveReport.dof_remaining === 0
                      ? "完全约束"
                      : `剩余 ${solveReport.dof_remaining} DoF`}
                </strong>
                <span className="pm-badge mono-num">残差 {solveReport.max_residual.toExponential(1)}</span>
              </div>
              {solveReport.conflicting_constraints.length > 0 ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 4, color: "var(--danger)", fontSize: 11 }}>
                  {solveReport.conflicting_constraints.map((msg, idx) => (
                    <div key={idx}>{msg}</div>
                  ))}
                </div>
              ) : (solveReport.unconstrained_modes?.length ?? 0) > 0 ? (
                <div
                  className="optilab-scroll"
                  style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 180, overflowY: "auto" }}
                >
                  {solveReport.unconstrained_modes!.map((mode, idx) => {
                    const targetNode = mode.node_ids.length === 1 ? mode.node_ids[0] : null;
                    return (
                      <button
                        key={`${mode.kind}_${idx}`}
                        type="button"
                        className="pm-dof-item"
                        disabled={!targetNode}
                        onClick={() => {
                          if (!targetNode) return;
                          selectNode(targetNode);
                          dofPopoverRef.current?.hidePopover?.();
                        }}
                      >
                        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {mode.label}
                        </span>
                        <span className="pm-badge mono-num">{mode.dof}</span>
                      </button>
                    );
                  })}
                </div>
              ) : solveReport.dof_remaining === 0 ? (
                <div style={{ fontSize: 11, color: "var(--ok)" }}>全部自由度已闭合。</div>
              ) : (
                <div style={{ fontSize: 11, color: "var(--warn)" }}>
                  尚余 {solveReport.dof_remaining} 个自由度未归因（若刚更新代码，请重启后端服务）。
                </div>
              )}
            </div>
          </>
        ))}

      {/* Cursor-anchored Native Popover Context Menu (context-menu + menu guidance) */}
      <span ref={ctxAnchorRef} className="menu-anchor" aria-hidden="true" />
      <div
        ref={ctxMenuRef}
        id={ctxMenuId}
        popover="auto"
        className="optilab-ctx-menu"
        onKeyDown={(e) => {
          if (e.key === "Tab") {
            hideContextMenu();
          }
        }}
      >
        <div className="optilab-ctx-menu-header">
          <span className="mono-num">
            {ctxTarget.type === "node" && ctxSingleNode
              ? `${ctxSingleNode.id} · ${Math.round(((ctxSingleNode.pose.rz * 180) / Math.PI + 360) % 360)}°`
              : ctxTarget.type === "multi"
                ? `已选 ${ctxTarget.nodeIds.length} 个元件`
                : `光学台 ${Math.round(project.bench.widthMm)}×${Math.round(project.bench.heightMm)}`}
          </span>
        </div>
        <div
          ref={ctxGroupRef}
          {...({ focusgroup: "menu nomemory" } as React.HTMLAttributes<HTMLDivElement>)}
          aria-label="画布快捷菜单"
          onPointerMove={(e) => {
            const btn = (e.target as HTMLElement | null)?.closest("button");
            if (btn && !btn.disabled && document.activeElement !== btn) {
              btn.focus({ preventScroll: true });
            }
          }}
        >
          {ctxTarget.type === "node" && ctxSingleNode ? (
            <>
              <button
                type="button"
                disabled={!isDesignStage || ctxSingleNode.fixed}
                onClick={() => {
                  rotateSelectedNodes(15, [ctxSingleNode.id]);
                  hideContextMenu();
                }}
              >
                <span>旋转 +15°</span>
                <span className="hint" aria-hidden="true">R</span>
              </button>
              <button
                type="button"
                disabled={!isDesignStage || ctxSingleNode.fixed}
                onClick={() => {
                  rotateSelectedNodes(-15, [ctxSingleNode.id]);
                  hideContextMenu();
                }}
              >
                <span>旋转 -15°</span>
                <span className="hint" aria-hidden="true">⇧R</span>
              </button>
              <button
                type="button"
                disabled={!isDesignStage || ctxSingleNode.fixed}
                onClick={() => {
                  rotateSelectedNodes(45, [ctxSingleNode.id]);
                  hideContextMenu();
                }}
              >
                <span>旋转 +45°</span>
              </button>
              <hr />
              <button
                type="button"
                role="menuitemcheckbox"
                aria-checked={Boolean(ctxSinglePin)}
                disabled={!isDesignStage || ctxSingleNode.fixed}
                onClick={() => {
                  togglePinForNode(ctxSingleNode);
                  hideContextMenu();
                }}
              >
                <span>XY 钉住位置</span>
                <span className="hint" aria-hidden="true">P</span>
              </button>
              <button
                type="button"
                role="menuitemcheckbox"
                aria-checked={ctxSingleNode.fixed}
                disabled={!isDesignStage}
                onClick={() => {
                  updateNodeFixed(ctxSingleNode.id, !ctxSingleNode.fixed);
                  hideContextMenu();
                }}
              >
                <span>固定全部位姿</span>
                <span className="hint" aria-hidden="true">L</span>
              </button>
              <button
                type="button"
                disabled={!isDesignStage}
                onClick={() => {
                  const ports = getNodePorts(ctxSingleNode);
                  const startPort = ports.find((p) => p.name === "out") ?? ports[0];
                  if (startPort) {
                    const wp = getWorldPort2D(ctxSingleNode, startPort.name);
                    if (wp) {
                      skipNextPendingClearRef.current = true;
                      setTool("connect_coaxial");
                      setPendingPorts([{ nodeId: ctxSingleNode.id, portName: startPort.name, x: wp.x, y: wp.y }]);
                    }
                  }
                  hideContextMenu();
                }}
              >
                <span>设为共轴起点</span>
                <span className="hint" aria-hidden="true">W</span>
              </button>
              <hr />
              <button
                type="button"
                data-danger="true"
                disabled={!isDesignStage}
                onClick={() => {
                  removeComponents([ctxSingleNode.id]);
                  hideContextMenu();
                }}
              >
                <span>删除元件</span>
                <span className="hint" aria-hidden="true">Del</span>
              </button>
            </>
          ) : ctxTarget.type === "multi" ? (
            <>
              <button
                type="button"
                disabled={!isDesignStage}
                onClick={() => {
                  rotateSelectedNodes(15, ctxTarget.nodeIds);
                  hideContextMenu();
                }}
              >
                <span>群组旋转 +15°</span>
                <span className="hint" aria-hidden="true">R</span>
              </button>
              <button
                type="button"
                disabled={!isDesignStage}
                onClick={() => {
                  rotateSelectedNodes(90, ctxTarget.nodeIds);
                  hideContextMenu();
                }}
              >
                <span>群组旋转 +90°</span>
              </button>
              <hr />
              <button
                type="button"
                data-danger="true"
                disabled={!isDesignStage}
                onClick={() => {
                  removeComponents(ctxTarget.nodeIds);
                  hideContextMenu();
                }}
              >
                <span>批量删除 ({ctxTarget.nodeIds.length})</span>
                <span className="hint" aria-hidden="true">Del</span>
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={() => {
                  fitView();
                  hideContextMenu();
                }}
              >
                <span>适配光路视野</span>
                <span className="hint" aria-hidden="true">F</span>
              </button>
              <button
                type="button"
                disabled={project.nodes.length === 0}
                onClick={() => {
                  expandBenchToFitNodes();
                  hideContextMenu();
                }}
              >
                <span>按元件扩展台面</span>
              </button>
              <hr />
              <button
                type="button"
                disabled={!isDesignStage || project.nodes.length === 0}
                onClick={() => {
                  selectNodes(project.nodes.map((n) => n.id));
                  hideContextMenu();
                }}
              >
                <span>全选所有元件</span>
                <span className="hint" aria-hidden="true">⌘A</span>
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
