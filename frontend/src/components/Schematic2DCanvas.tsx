import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { COMPONENT_REGISTRY, getNodePorts, getWorldPort2D, isLensKind, isPolarizationKind } from "../domain/registry";
import { wavelengthToColor, type ConstraintSpecDTO, type InstrumentNodeDTO } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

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

export const Schematic2DCanvas: React.FC = () => {
  const {
    workflowStage,
    project,
    activeTool,
    placingKind,
    snapToGrid,
    showMechanicalFootprint,
    showToleranceBand,
    selectedNodeId,
    selectedConstraintId,
    segments,
    escapedRays,
    beamSamples,
    solveReport,
    toleranceReport,
    triageReport,
    selectNode,
    selectConstraint,
    placeComponent,
    beginNodeDrag,
    previewNodeDrag,
    commitNodeDrag,
    addCoaxialConstraint,
    addAxialDistanceConstraint,
    addMirrorReflectionConstraint,
    updateConstraintDistance,
    setTool,
    setSnapToGrid,
    setShowMechanicalFootprint,
  } = useOpticalBenchStore();
  const isDesignStage = workflowStage === "design";

  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState({ width: 800, height: 540 });
  const [cam, setCam] = useState<Camera2D>({ x: 0, y: 0, scale: 1.55 });

  const [panState, setPanState] = useState<{
    startX: number;
    startY: number;
    camX: number;
    camY: number;
    isLeftCandidate?: boolean;
    moved?: boolean;
  } | null>(null);

  const [draggingNode, setDraggingNode] = useState<{
    id: string;
    offsetX: number;
    offsetY: number;
  } | null>(null);

  const [pendingPorts, setPendingPorts] = useState<PendingPortPick[]>([]);
  const [hoveredPort, setHoveredPort] = useState<{ nodeId: string; portName: string } | null>(null);
  const [cursorWorld, setCursorWorld] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  useEffect(() => {
    setPendingPorts([]);
  }, [activeTool]);

  const [editingDim, setEditingDim] = useState<{
    constraintId: string;
    screenX: number;
    screenY: number;
    value: string;
  } | null>(null);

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


  const fitView = useCallback(() => {
    if (project.nodes.length === 0) {
      setCam({ x: 0, y: 0, scale: 1.4 });
      return;
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of project.nodes) {
      minX = Math.min(minX, n.pose.x - 55);
      maxX = Math.max(maxX, n.pose.x + 40);
      minY = Math.min(minY, n.pose.y - 75);
      maxY = Math.max(maxY, n.pose.y + 75);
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
    const padW = Math.max(120, size.width - 70);
    const padH = Math.max(120, size.height - 70);
    const nextScale = Math.min(2.4, Math.max(escapedRays.length ? 0.35 : 0.45, Math.min(padW / spanX, padH / spanY)));
    setCam({
      x: 0.5 * (minX + maxX),
      y: 0.5 * (minY + maxY),
      scale: nextScale,
    });
  }, [escapedRays, project.nodes, size.width, size.height]);

  // Auto-fit when preset/project switches or viewport initializes
  const lastFitKeyRef = useRef<string>("");
  useEffect(() => {
    const key = `${project.name}:${size.width > 120 ? "ready" : "init"}`;
    if (size.width > 120 && lastFitKeyRef.current !== key) {
      lastFitKeyRef.current = key;
      fitView();
    }
  }, [project.name, size.width, fitView]);

  // Press 'F' to fit optical bench in view
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
      if (e.key.toLowerCase() === "f") {
        fitView();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fitView]);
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

  // Draw Canvas2D engineering grid & 25mm breadboard M6 holes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(size.width * dpr);
    canvas.height = Math.floor(size.height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Light engineering paper background
    ctx.fillStyle = "#f4f6f9";
    ctx.fillRect(0, 0, size.width, size.height);

    const pitch = project.bench.gridPitchMm || 25;
    const halfW = project.bench.widthMm / 2;
    const halfH = project.bench.heightMm / 2;

    // Bench plate background (#ffffff subtle elevation)
    const tl = worldToScreen(-halfW, halfH);
    const br = worldToScreen(halfW, -halfH);
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.5;
    ctx.fillRect(tl.sx, tl.sy, br.sx - tl.sx, br.sy - tl.sy);
    ctx.strokeRect(tl.sx, tl.sy, br.sx - tl.sx, br.sy - tl.sy);

    // Visible world bounds
    const minW = screenToWorld(0, size.height);
    const maxW = screenToWorld(size.width, 0);
    const xStart = Math.floor(Math.max(-halfW, minW.wx) / pitch) * pitch;
    const xEnd = Math.ceil(Math.min(halfW, maxW.wx) / pitch) * pitch;
    const yStart = Math.floor(Math.max(-halfH, minW.wy) / pitch) * pitch;
    const yEnd = Math.ceil(Math.min(halfH, maxW.wy) / pitch) * pitch;

    // Minor grid lines (25 mm)
    if (pitch * cam.scale >= 12) {
      ctx.beginPath();
      ctx.strokeStyle = "#eef2f6";
      ctx.lineWidth = 1;
      for (let x = xStart; x <= xEnd; x += pitch) {
        const p = worldToScreen(x, 0);
        ctx.moveTo(p.sx, Math.max(0, tl.sy));
        ctx.lineTo(p.sx, Math.min(size.height, br.sy));
      }
      for (let y = yStart; y <= yEnd; y += pitch) {
        const p = worldToScreen(0, y);
        ctx.moveTo(Math.max(0, tl.sx), p.sy);
        ctx.lineTo(Math.min(size.width, br.sx), p.sy);
      }
      ctx.stroke();
    }

    // Major grid lines (4 * pitch = 100 mm)
    const major = pitch * 4;
    ctx.beginPath();
    ctx.strokeStyle = "#dbe2ea";
    ctx.lineWidth = 1;
    for (let x = Math.floor(xStart / major) * major; x <= xEnd; x += major) {
      const p = worldToScreen(x, 0);
      ctx.moveTo(p.sx, Math.max(0, tl.sy));
      ctx.lineTo(p.sx, Math.min(size.height, br.sy));
    }
    for (let y = Math.floor(yStart / major) * major; y <= yEnd; y += major) {
      const p = worldToScreen(0, y);
      ctx.moveTo(Math.max(0, tl.sx), p.sy);
      ctx.lineTo(Math.min(size.width, br.sx), p.sy);
    }
    ctx.stroke();

    // M6 tapped hole dots at pitch intersections
    if (pitch * cam.scale >= 14) {
      ctx.fillStyle = "#cbd5e1";
      for (let x = xStart; x <= xEnd; x += pitch) {
        for (let y = yStart; y <= yEnd; y += pitch) {
          const p = worldToScreen(x, y);
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, 1.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Origin axes marker (0, 0)
    const orig = worldToScreen(0, 0);
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(orig.sx - 10, orig.sy);
    ctx.lineTo(orig.sx + 10, orig.sy);
    ctx.moveTo(orig.sx, orig.sy - 10);
    ctx.lineTo(orig.sx, orig.sy + 10);
    ctx.stroke();
  }, [size, cam, project.bench, worldToScreen, screenToWorld]);

  const laserNode = project.nodes.find((n) => n.kind === "laser");
  const beamColor = wavelengthToColor(laserNode?.params.wavelength_nm ?? 632.8);
  const detectedSegments = useMemo(() => {
    const cameraIds = new Set(project.nodes.filter((node) => node.kind === "camera").map((node) => node.id));
    return segments.filter((segment) => cameraIds.has(segment.to_node_id));
  }, [project.nodes, segments]);

  // Build 2D Gaussian beam envelope polygons grouped by optical branch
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
  // Build 3-sigma tolerance jitter envelope polygon when enabled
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
      // Match 3.5x visual scaling used by beamPolygonPoints
      const rVis = Math.max((e.nominal_wx_mm + e.band_3sigma_mm) * 3.5, 1.2);
      const pTop = worldToScreen(e.position_mm[0] + nx * rVis, e.position_mm[1] + ny * rVis);
      const pBot = worldToScreen(e.position_mm[0] - nx * rVis, e.position_mm[1] - ny * rVis);
      topPts.push(`${pTop.sx.toFixed(1)},${pTop.sy.toFixed(1)}`);
      botPts.unshift(`${pBot.sx.toFixed(1)},${pBot.sy.toFixed(1)}`);
    }
    return [...topPts, ...botPts].join(" ");
  }, [showToleranceBand, toleranceReport, worldToScreen]);

  const getLocalCoords = (e: React.MouseEvent) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return { sx: 0, sy: 0, wx: 0, wy: 0 };
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const { wx, wy } = screenToWorld(sx, sy);
    return { sx, sy, wx, wy };
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.button === 1 || e.button === 2 || e.altKey) {
      e.preventDefault();
      setPanState({ startX: e.clientX, startY: e.clientY, camX: cam.x, camY: cam.y });
      return;
    }
    if (e.button !== 0) return;

    const { wx, wy } = getLocalCoords(e);
    if (activeTool === "place" && placingKind) {
      placeComponent(placingKind, wx, wy);
      return;
    }
    // Left-click on empty bench: allow drag-to-pan, or clear selection on simple click
    setPanState({
      startX: e.clientX,
      startY: e.clientY,
      camX: cam.x,
      camY: cam.y,
      isLeftCandidate: true,
      moved: false,
    });
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const { wx, wy } = getLocalCoords(e);
    setCursorWorld({ x: wx, y: wy });

    if (panState) {
      const dxPx = e.clientX - panState.startX;
      const dyPx = e.clientY - panState.startY;
      const movedEnough = panState.moved || Math.hypot(dxPx, dyPx) > 4;
      if (movedEnough && !panState.moved) {
        setPanState({ ...panState, moved: true });
      }
      if (movedEnough) {
        setCam((c) => ({
          ...c,
          x: panState.camX - dxPx / c.scale,
          y: panState.camY + dyPx / c.scale,
        }));
      }
      return;
    }

    if (draggingNode) {
      previewNodeDrag(draggingNode.id, wx - draggingNode.offsetX, wy - draggingNode.offsetY);
    }
  };

  const handleMouseUp = () => {
    if (panState) {
      if (panState.isLeftCandidate && !panState.moved) {
        selectNode(null);
        selectConstraint(null);
        setPendingPorts([]);
      }
      setPanState(null);
    }
    if (draggingNode) {
      commitNodeDrag();
      setDraggingNode(null);
    }
  };

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const { sx, sy, wx, wy } = getLocalCoords(e);
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setCam((prev) => {
      const nextScale = Math.min(6.0, Math.max(0.35, prev.scale * factor));
      return {
        scale: nextScale,
        x: wx - (sx - size.width / 2) / nextScale,
        y: wy + (sy - size.height / 2) / nextScale,
      };
    });
  };

  const handlePortClick = (e: React.MouseEvent, node: InstrumentNodeDTO, portName: string) => {
    e.stopPropagation();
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
  const renderComponentSymbol = (node: InstrumentNodeDTO) => {
    const meta = COMPONENT_REGISTRY[node.kind];
    const isSelected = node.id === selectedNodeId;
    const isConflict =
      solveReport && !solveReport.converged && solveReport.conflicting_constraints.some((s) => s.includes(node.id));
    const stroke = isConflict
      ? "#dc2626"
      : isSelected
        ? "#2563eb"
        : node.fixed
          ? "#0f172a"
          : "#1e293b";

    const pos = worldToScreen(node.pose.x, node.pose.y);
    const angleDeg = (-node.pose.rz * 180) / Math.PI;
    const s = cam.scale;
    const apR = node.params.aperture_radius_mm ?? 12.7;
    const fpL = meta.footprintMm.length * s;
    const fpW = meta.footprintMm.width * s;
    const isLens = isLensKind(node.kind);
    const isPolarization = isPolarizationKind(node.kind);
    const focalLength = node.params.focal_length_mm ?? meta.defaultParams.focal_length_mm;
    const partSuffix =
      `${isPolarization ? ` · ${meta.shortTag}` : ""}${isLens ? ` f=${focalLength}` : ""}`;
    const es = node.error_spec;
    const deviation = isDesignStage ? 0 : Math.hypot(es?.dx_mm ?? 0, es?.dy_mm ?? 0, es?.dz_mm ?? 0);
    const label = `${node.id}${partSuffix}${node.fixed ? " [固]" : ""}${deviation > 1e-3 ? ` Δ${deviation.toFixed(2)}mm` : ""}`;
    const labelWidth = Math.max(72, 10 + label.length * 6.5);
    const plateHeight = Math.max(apR, 4) * s;

    return (
      <g
        key={node.id}
        transform={`translate(${pos.sx}, ${pos.sy})`}
        style={{ cursor: activeTool === "select" ? (node.fixed ? "pointer" : "move") : "crosshair" }}
        onMouseDown={(e) => {
          if (e.button !== 0 || activeTool !== "select") return;
          e.stopPropagation();
          selectNode(node.id);
          if (!node.fixed) {
            const { wx, wy } = getLocalCoords(e);
            beginNodeDrag(node.id);
            setDraggingNode({
              id: node.id,
              offsetX: wx - node.pose.x,
              offsetY: wy - node.pose.y,
            });
          }
        }}
      >
        <g transform={`rotate(${angleDeg})`}>
          {/* Mechanical 1:1 footprint outline */}
          {showMechanicalFootprint && (
            <rect
              x={node.kind === "laser" ? -fpL : -fpL / 2}
              y={-fpW / 2}
              width={fpL}
              height={fpW}
              rx={2}
              fill="rgba(255,255,255,0.72)"
              stroke={isSelected ? "#93c5fd" : "#cbd5e1"}
              strokeDasharray="3 2"
              strokeWidth={1}
            />
          )}

          {/* Selection halo */}
          {isSelected && (
            <rect
              x={(node.kind === "laser" ? -fpL : -fpL / 2) - 4}
              y={-fpW / 2 - 4}
              width={fpL + 8}
              height={fpW + 8}
              rx={4}
              fill="none"
              stroke="#2563eb"
              strokeWidth={1.5}
              strokeDasharray="4 2"
            />
          )}

          {/* Optical standard schematic symbols */}
          {node.kind === "laser" && (
            <g>
              <rect
                x={-44 * s}
                y={-10 * s}
                width={42 * s}
                height={20 * s}
                rx={2}
                fill="#ffffff"
                stroke={stroke}
                strokeWidth={1.8}
              />
              {/* Cavity diode schematic glyph */}
              <line x1={-34 * s} y1={0} x2={-10 * s} y2={0} stroke="#dc2626" strokeWidth={1.5} />
              <polygon
                points={`${-12 * s},${-4 * s} ${-4 * s},0 ${-12 * s},${4 * s}`}
                fill="#dc2626"
              />
              <rect x={-2 * s} y={-4 * s} width={3 * s} height={8 * s} fill={stroke} />
            </g>
          )}

          {isLens && (
            <g>
              {/* Biconvex lens schematic shape + double arrow */}
              <path
                d={`M 0 ${-apR * s} Q ${6 * s} 0 0 ${apR * s} Q ${-6 * s} 0 0 ${-apR * s} Z`}
                fill={meta.accentColor}
                fillOpacity={0.16}
                stroke={meta.accentColor}
                strokeWidth={1.6}
              />
              <line x1={0} y1={-apR * s} x2={0} y2={apR * s} stroke={stroke} strokeWidth={1.5} />
              {/* Top & bottom outward lens arrows */}
              <path
                d={`M ${-3 * s} ${-apR * s + 4 * s} L 0 ${-apR * s} L ${3 * s} ${-apR * s + 4 * s}`}
                fill="none"
                stroke={stroke}
                strokeWidth={1.5}
              />
              <path
                d={`M ${-3 * s} ${apR * s - 4 * s} L 0 ${apR * s} L ${3 * s} ${apR * s - 4 * s}`}
                fill="none"
                stroke={stroke}
                strokeWidth={1.5}
              />
              {node.kind === "collimator" && (
                <path
                  d={`M ${3 * s} ${-apR * s / 3} h ${7 * s} M ${3 * s} ${apR * s / 3} h ${7 * s}`}
                  fill="none"
                  stroke={meta.accentColor}
                  strokeWidth={1.5}
                />
              )}
              {node.kind === "collector" && (
                <path
                  d={`M ${3 * s} ${-apR * s / 3} L ${10 * s} 0 L ${3 * s} ${apR * s / 3}`}
                  fill="none"
                  stroke={meta.accentColor}
                  strokeWidth={1.5}
                />
              )}
            </g>
          )}

          {isPolarization && (
            <g>
              <rect
                x={-4 * s}
                y={-plateHeight}
                width={8 * s}
                height={2 * plateHeight}
                rx={1}
                fill={meta.accentColor}
                fillOpacity={0.18}
                stroke={meta.accentColor}
                strokeWidth={1.8}
              />
              {node.kind === "polarizer" ? (
                [-0.55, 0, 0.55].map((offset) => (
                  <line key={offset} x1={-3 * s} y1={(offset + 0.16) * plateHeight} x2={3 * s} y2={(offset - 0.16) * plateHeight} stroke={meta.accentColor} strokeWidth={1.5} />
                ))
              ) : (
                <text x={0} y={0} textAnchor="middle" dominantBaseline="central" fontSize={Math.max(8, 6 * s)} fontWeight={700} fill={meta.accentColor}>
                  {node.kind === "half_wave_plate" ? "½" : "¼"}
                </text>
              )}
            </g>
          )}

          {node.kind === "camera" && (
            <g>
              <rect
                x={0}
                y={-11 * s}
                width={22 * s}
                height={22 * s}
                rx={2}
                fill="#ffffff"
                stroke={stroke}
                strokeWidth={1.8}
              />
              {/* Sensor active plane on -x face */}
              <line x1={0} y1={-8 * s} x2={0} y2={8 * s} stroke="#16a34a" strokeWidth={3} />
              <line x1={5 * s} y1={-6 * s} x2={16 * s} y2={6 * s} stroke="#94a3b8" strokeWidth={1.2} />
              <line x1={5 * s} y1={6 * s} x2={16 * s} y2={-6 * s} stroke="#94a3b8" strokeWidth={1.2} />
            </g>
          )}

          {node.kind === "mirror" && (
            <g>
              <line x1={0} y1={-apR * s} x2={0} y2={apR * s} stroke="#d97706" strokeWidth={2.4} />
              {/* Hatch marks on non-reflective +x back side */}
              {[-0.8, -0.4, 0, 0.4, 0.8].map((frac, idx) => (
                <line
                  key={idx}
                  x1={0}
                  y1={frac * apR * s}
                  x2={4 * s}
                  y2={(frac - 0.18) * apR * s}
                  stroke="#64748b"
                  strokeWidth={1.2}
                />
              ))}
            </g>
          )}

          {node.kind === "slm" && (
            <g>
              {node.geometry_mode === "reflective" ? (
                <>
                  <line x1={0} y1={-apR * s} x2={0} y2={apR * s} stroke="#7c3aed" strokeWidth={2.6} />
                  {[-0.8, -0.4, 0, 0.4, 0.8].map((frac, idx) => (
                    <line
                      key={idx}
                      x1={0}
                      y1={frac * apR * s}
                      x2={4 * s}
                      y2={(frac - 0.18) * apR * s}
                      stroke="#7c3aed"
                      strokeWidth={1.2}
                    />
                  ))}
                </>
              ) : (
                <>
                  <rect
                    x={-4 * s}
                    y={-apR * s}
                    width={8 * s}
                    height={apR * 2 * s}
                    fill="rgba(124, 58, 237, 0.14)"
                    stroke="#7c3aed"
                    strokeWidth={1.6}
                  />
                  <line x1={0} y1={-apR * s} x2={0} y2={apR * s} stroke={stroke} strokeDasharray="2 2" strokeWidth={1.2} />
                </>
              )}
            </g>
          )}

          {node.kind === "beamsplitter" && (
            <g>
              <rect
                x={-2.5 * s}
                y={-apR * s}
                width={5 * s}
                height={apR * 2 * s}
                fill="rgba(56, 189, 248, 0.25)"
                stroke="#0284c7"
                strokeWidth={1.8}
              />
              <line x1={0} y1={-apR * s} x2={0} y2={apR * s} stroke="#0369a1" strokeDasharray="3 2" strokeWidth={1.4} />
            </g>
          )}

          {node.kind === "aperture" && (
            <g>
              <line x1={0} y1={-Math.max(apR + 8, 16) * s} x2={0} y2={-apR * s} stroke="#0f766e" strokeWidth={3} />
              <line x1={0} y1={apR * s} x2={0} y2={Math.max(apR + 8, 16) * s} stroke="#0f766e" strokeWidth={3} />
              <line x1={-3 * s} y1={-apR * s} x2={3 * s} y2={-apR * s} stroke="#0f766e" strokeWidth={1.8} />
              <line x1={-3 * s} y1={apR * s} x2={3 * s} y2={apR * s} stroke="#0f766e" strokeWidth={1.8} />
            </g>
          )}

        </g>

        {/* Crisp engineering schematic text tag (non-rotated for readability) */}
        {!isDesignStage && (() => {
          const sc = triageReport?.surface_clearances?.find((c) => c.node_id === node.id);
          if (!sc || sc.clipping_loss <= 0.02) return null;
          return (
            <circle
              r={Math.max(apR, 10) * s + 7}
              fill="none"
              stroke="#dc2626"
              strokeWidth={2}
              strokeDasharray="4 2"
            />
          );
        })()}
        <g transform={`translate(0, ${-Math.max(apR, 12) * s - 12})`}>
          <rect
            x={-labelWidth / 2}
            y={-12}
            width={labelWidth}
            height={17}
            rx={3}
            fill="rgba(255,255,255,0.92)"
            stroke={isSelected ? "#2563eb" : "#cbd5e1"}
            strokeWidth={1}
          />
          <text
            textAnchor="middle"
            y={0}
            fontSize={10.5}
            fontWeight={600}
            fill={isSelected ? "#1d4ed8" : "#0f172a"}
          >
            {label}
          </text>
        </g>
      </g>
    );
  };

  // Render SolidWorks-style Smart Dimensions for AxialDistanceConstraints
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
    // Perpendicular offset for dimension line (alternating heights slightly to prevent overlaps)
    const offsetPx = 42 + (idx % 2) * 18;
    const nx = -dy / len;
    const ny = dx / len;
    const d1 = { x: p1.sx + nx * offsetPx, y: p1.sy + ny * offsetPx };
    const d2 = { x: p2.sx + nx * offsetPx, y: p2.sy + ny * offsetPx };
    const mid = { x: (d1.x + d2.x) / 2, y: (d1.y + d2.y) / 2 };

    const isSelected = c.id === selectedConstraintId;
    const dimColor = !c.enabled ? "#94a3b8" : isSelected ? "#2563eb" : "#334155";

    return (
      <g
        key={c.id || `dim_${idx}`}
        style={{ cursor: "pointer" }}
        onMouseDown={(e) => {
          e.stopPropagation();
          selectConstraint(c.id);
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
        {/* Extension witness lines */}
        <line x1={p1.sx} y1={p1.sy} x2={d1.x + nx * 4} y2={d1.y + ny * 4} stroke="#94a3b8" strokeDasharray="2 2" strokeWidth={1} />
        <line x1={p2.sx} y1={p2.sy} x2={d2.x + nx * 4} y2={d2.y + ny * 4} stroke="#94a3b8" strokeDasharray="2 2" strokeWidth={1} />
        {/* Main dimension line */}
        <line
          x1={d1.x}
          y1={d1.y}
          x2={d2.x}
          y2={d2.y}
          stroke={dimColor}
          strokeWidth={isSelected ? 1.8 : 1.2}
          strokeDasharray={c.enabled ? undefined : "4 3"}
        />
        <circle cx={d1.x} cy={d1.y} r={2.5} fill={dimColor} />
        <circle cx={d2.x} cy={d2.y} r={2.5} fill={dimColor} />
        {/* Dimension value pill */}
        <rect
          x={mid.x - 32}
          y={mid.y - 10}
          width={64}
          height={18}
          rx={3}
          fill="#ffffff"
          stroke={isSelected ? "#2563eb" : "#cbd5e1"}
          strokeWidth={1.2}
        />
        <text
          x={mid.x}
          y={mid.y + 3}
          textAnchor="middle"
          fontSize={10.5}
          fontWeight={600}
          fill={dimColor}
        >
          {c.distance_mm.toFixed(1)} mm
        </text>
      </g>
    );
  };

  return (
    <div
      ref={containerRef}
      style={{
        width: "100%",
        height: "100%",
        position: "relative",
        overflow: "hidden",
        background: "#f4f6f9",
        userSelect: "none",
      }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <canvas
        ref={canvasRef}
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
      />

      <svg
        width={size.width}
        height={size.height}
        style={{ position: "absolute", inset: 0, display: "block" }}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onWheel={handleWheel}
      >
        {/* Optional 3-sigma tolerance envelope band */}
        {tolerancePolygonPoints && (
          <polygon points={tolerancePolygonPoints} fill="#f59e0b" fillOpacity={0.22} stroke="#d97706" strokeDasharray="3 2" strokeWidth={0.8} />
        )}

        {/* 2D Gaussian beam envelopes per branch */}
        {beamBranchPolygons.map((poly) => (
          <polygon key={poly.id} points={poly.points} fill={beamColor} fillOpacity={0.14} />
        ))}
        {segments.map((seg, i) => {
          const p1 = worldToScreen(seg.start_mm[0], seg.start_mm[1]);
          const p2 = worldToScreen(seg.end_mm[0], seg.end_mm[1]);
          return (
            <line
              key={i}
              x1={p1.sx}
              y1={p1.sy}
              x2={p2.sx}
              y2={p2.sy}
              stroke={beamColor}
              strokeWidth={1.8}
            />
          );
        })}

        {/* Coaxial constraint links (Design stage only) */}
        {isDesignStage && project.constraints.map((c, idx) => {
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
            <line
              key={c.id || `coax_${idx}`}
              x1={s1.sx}
              y1={s1.sy}
              x2={s2.sx}
              y2={s2.sy}
              stroke={!c.enabled ? "#cbd5e1" : isSel ? "#2563eb" : "#64748b"}
              strokeWidth={isSel ? 2 : 1}
              strokeDasharray="5 4"
              style={{ cursor: "pointer" }}
              onMouseDown={(e) => {
                e.stopPropagation();
                selectConstraint(c.id);
              }}
            />
          );
        })}

        {/* Mirror reflection constraint links (Design stage only) */}
        {isDesignStage && project.constraints.map((c, idx) => {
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
          return (
            <polyline
              key={c.id || `refl_${idx}`}
              fill="none"
              points={`${sIn.sx},${sIn.sy} ${sMir.sx},${sMir.sy} ${sOut.sx},${sOut.sy}`}
              stroke={!c.enabled ? "#cbd5e1" : isSel ? "#2563eb" : "#d97706"}
              strokeWidth={isSel ? 2.2 : 1.2}
              strokeDasharray="6 3"
              style={{ cursor: "pointer" }}
              onMouseDown={(e) => {
                e.stopPropagation();
                selectConstraint(c.id);
              }}
            />
          );
        })}

        {/* Smart Dimensions (Design stage only) */}
        {isDesignStage && project.constraints.map((c, idx) => renderSmartDimensions(c, idx))}
        {/* Optical Component Symbols */}
        {project.nodes.map((n) => renderComponentSymbol(n))}

        {/* Escaped branches are annotations, not traced segments or Gaussian samples. */}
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
              <line x1={p1.sx} y1={p1.sy} x2={p2.sx} y2={p2.sy} stroke="#b45309" strokeWidth={2} strokeDasharray="8 5" />
              {vertical ? (
                <text x={arrowX + 9} y={arrowY + 4} textAnchor="middle" fontSize={13} fill="#92400e" stroke="#ffffff" strokeWidth={3} paintOrder="stroke">
                  {ray.direction[2] > 0 ? "⊙" : "⊗"}
                </text>
              ) : (
                <path
                  d={`M ${-head} ${-head / 2} L 0 0 L ${-head} ${head / 2}`}
                  transform={`translate(${arrowX} ${arrowY}) rotate(${Math.atan2(dy, dx) * 180 / Math.PI})`}
                  fill="none" stroke="#b45309" strokeWidth={2}
                />
              )}
              <text x={arrowX + (vertical ? 18 : 0)} y={arrowY - (vertical ? 0 : 10)} textAnchor={vertical ? "start" : "middle"} fontSize={11} fontWeight={600} fill="#92400e" stroke="#ffffff" strokeWidth={3} paintOrder="stroke">
                {ray.branch_id} · 逸出
              </text>
            </g>
          );
        })}
        {detectedSegments.map((segment, index) => {
          const p1 = worldToScreen(segment.start_mm[0], segment.start_mm[1]);
          const p2 = worldToScreen(segment.end_mm[0], segment.end_mm[1]);
          return (
            <text key={`detected:${index}`} x={(p1.sx + p2.sx) / 2} y={(p1.sy + p2.sy) / 2 + 16}
              textAnchor="middle" fontSize={11} fontWeight={600} fill="#166534" stroke="#ffffff" strokeWidth={3} paintOrder="stroke" pointerEvents="none">
              {segment.branch_id ?? "main"} · 到达 {segment.to_node_id}
            </text>
          );
        })}

        {/* Dedicated Top-Most Port Picking Layer (Design stage only) */}
        {isDesignStage && project.nodes.map((node) => {
          const meta = COMPONENT_REGISTRY[node.kind];
          const portMode = activeTool === "connect_coaxial" || activeTool === "dimension" || activeTool === "reflect";
          return getNodePorts(node).map((pt) => {
            const wp = getWorldPort2D(node, pt.name);
            if (!wp) return null;
            const base = worldToScreen(wp.x, wp.y);
            const offsetPx = portMode ? 22 : 0;
            // Screen Y is inverted relative to world Y
            const hx = base.sx + wp.dx * offsetPx;
            const hy = base.sy - wp.dy * offsetPx;
            const isActive = pendingPorts.some((p) => p.nodeId === node.id && p.portName === pt.name);
            const isHovered = hoveredPort?.nodeId === node.id && hoveredPort?.portName === pt.name;
            return (
              <g
                key={`${node.id}.${pt.name}`}
                style={{ cursor: portMode ? "pointer" : "inherit" }}
                onMouseEnter={() => {
                  if (portMode) setHoveredPort({ nodeId: node.id, portName: pt.name });
                }}
                onMouseLeave={() => {
                  if (isHovered) setHoveredPort(null);
                }}
                onMouseDown={(e) => handlePortClick(e, node, pt.name)}
              >
                {portMode && (
                  <line
                    x1={base.sx}
                    y1={base.sy}
                    x2={hx}
                    y2={hy}
                    stroke={isActive || isHovered ? "#2563eb" : "#94a3b8"}
                    strokeWidth={1.5}
                  />
                )}
                {/* Generous invisible hit circle in W/D mode */}
                {portMode && <circle cx={hx} cy={hy} r={14} fill="transparent" />}
                <circle
                  cx={hx}
                  cy={hy}
                  r={portMode ? (isActive || isHovered ? 7.5 : 5.5) : 3.2}
                  fill={isActive ? "#2563eb" : isHovered ? "#dbeafe" : "#ffffff"}
                  stroke={isActive || isHovered || portMode ? "#2563eb" : meta.accentColor}
                  strokeWidth={portMode ? 2 : 1.5}
                />
                {portMode && (
                  <g transform={`translate(${hx}, ${hy + (pt.name === "in" ? -14 : 18)})`} pointerEvents="none">
                    <rect
                      x={isHovered ? -34 : -14}
                      y={-9}
                      width={isHovered ? 68 : 28}
                      height={14}
                      rx={3}
                      fill={isActive || isHovered ? "#1d4ed8" : "rgba(255,255,255,0.95)"}
                      stroke={isActive || isHovered ? "#1d4ed8" : "#cbd5e1"}
                      strokeWidth={1}
                    />
                    <text
                      textAnchor="middle"
                      y={1.5}
                      fontSize={9.5}
                      fontWeight={700}
                      fill={isActive || isHovered ? "#ffffff" : "#334155"}
                    >
                      {isHovered ? `${node.id}.${pt.name}` : `.${pt.name}`}
                    </text>
                  </g>
                )}
              </g>
            );
          });
        })}
        {/* Rubber-band preview when wiring ports */}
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
            stroke={activeTool === "reflect" ? "#d97706" : "#2563eb"}
            strokeWidth={1.8}
            strokeDasharray="4 3"
          />
        )}
        {/* Ghost footprint when placing new component */}
        {activeTool === "place" && placingKind && (
          <g
            transform={`translate(${
              worldToScreen(
                snapToGrid
                  ? Math.round(cursorWorld.x / project.bench.gridPitchMm) * project.bench.gridPitchMm
                  : cursorWorld.x,
                snapToGrid
                  ? Math.round(cursorWorld.y / project.bench.gridPitchMm) * project.bench.gridPitchMm
                  : cursorWorld.y
              ).sx
            }, ${
              worldToScreen(
                snapToGrid
                  ? Math.round(cursorWorld.x / project.bench.gridPitchMm) * project.bench.gridPitchMm
                  : cursorWorld.x,
                snapToGrid
                  ? Math.round(cursorWorld.y / project.bench.gridPitchMm) * project.bench.gridPitchMm
                  : cursorWorld.y
              ).sy
            })`}
            opacity={0.55}
            pointerEvents="none"
          >
            <rect
              x={-COMPONENT_REGISTRY[placingKind].footprintMm.length * cam.scale * 0.5}
              y={-COMPONENT_REGISTRY[placingKind].footprintMm.width * cam.scale * 0.5}
              width={COMPONENT_REGISTRY[placingKind].footprintMm.length * cam.scale}
              height={COMPONENT_REGISTRY[placingKind].footprintMm.width * cam.scale}
              fill="rgba(37, 99, 235, 0.12)"
              stroke="#2563eb"
              strokeDasharray="3 2"
            />
          </g>
        )}
      </svg>

      {/* Inline Smart Dimension Editor */}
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
            value={editingDim.value}
            onChange={(e) => setEditingDim({ ...editingDim, value: e.target.value })}
            onBlur={() => setEditingDim(null)}
            style={{
              width: 84,
              padding: "2px 6px",
              fontSize: 12,
              fontWeight: 600,
              border: "2px solid #2563eb",
              borderRadius: 4,
              background: "#ffffff",
              color: "#0f172a",
              outline: "none",
              boxShadow: "0 4px 12px rgba(15,23,42,0.15)",
            }}
          />
        </form>
      )}


      {activeTool === "reflect" && (
        <div
          style={{
            position: "absolute",
            top: 10,
            left: 10,
            padding: "4px 10px",
            borderRadius: 4,
            border: "1px solid #fcd34d",
            background: "rgba(255, 251, 235, 0.96)",
            color: "#92400e",
            fontSize: 11.5,
            fontWeight: 600,
            pointerEvents: "none",
          }}
        >
          {pendingPorts.length === 0
            ? "反射折转 (M)：① 点击上游入射端口 (如 laser1.out)"
            : pendingPorts.length === 1
              ? `反射折转 (M)：② 点击反射面端口 (如 m1.normal / slm1.normal) [已选 ${pendingPorts[0].nodeId}.${pendingPorts[0].portName}]`
              : `反射折转 (M)：③ 点击下游接收端口 (如 lens1.in / slm1.normal) [已选 → ${pendingPorts[1].nodeId}.${pendingPorts[1].portName}]`}
        </div>
      )}
      {/* Top-right 2D Canvas View Options */}
      <div
        style={{
          position: "absolute",
          top: 10,
          right: 10,
          display: "flex",
          alignItems: "center",
          gap: 8,
          padding: "3px 8px",
          borderRadius: 4,
          border: "1px solid #cbd5e1",
          background: "rgba(255, 255, 255, 0.92)",
          fontSize: 11,
          color: "#475569",
        }}
      >
        <label style={{ display: "flex", alignItems: "center", gap: 3, cursor: "pointer" }}>
          <input type="checkbox" checked={snapToGrid} onChange={(e) => setSnapToGrid(e.target.checked)} />
          <span>吸附</span>
        </label>
        <label style={{ display: "flex", alignItems: "center", gap: 3, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={showMechanicalFootprint}
            onChange={(e) => setShowMechanicalFootprint(e.target.checked)}
          />
          <span>外框</span>
        </label>
        <span style={{ color: "#cbd5e1" }}>|</span>
        <button
          onClick={fitView}
          title="适配光路居中视野 (F)"
          style={{
            border: "none",
            background: "transparent",
            padding: 0,
            color: "#1e293b",
            fontSize: 11,
            fontWeight: 600,
            cursor: "pointer",
          }}
        >
          适配 (F)
        </button>
      </div>

      <div
        role="status"
        title="琥珀色虚线表示该出射分支未命中下游元件"
        style={{
          position: "absolute",
          top: 44,
          right: 10,
          padding: "3px 8px",
          borderRadius: 4,
          border: "1px solid #cbd5e1",
          background: "rgba(255, 255, 255, 0.92)",
          fontSize: 11,
          color: "#475569",
        }}
      >
        <span style={{ color: "#166534" }}>到达相机 {detectedSegments.length}</span>
        {" · "}
        <span style={{ color: "#92400e" }}>出射逸出 {escapedRays.length}</span>
      </div>

      {/* Bottom-left coordinate & scale bar */}
      <div
        style={{
          position: "absolute",
          bottom: 10,
          left: 10,
          maxWidth: "calc(100% - 175px)",
          padding: "4px 10px",
          borderRadius: 4,
          background: "rgba(255, 255, 255, 0.92)",
          border: "1px solid #cbd5e1",
          fontSize: 11,
          color: "#475569",
          display: "flex",
          alignItems: "center",
          gap: 10,
          overflow: "hidden",
          whiteSpace: "nowrap",
          pointerEvents: "none",
        }}
      >
        <span>2D 原理图</span>
        <span>
          ({cursorWorld.x.toFixed(1)}, {cursorWorld.y.toFixed(1)}) mm
        </span>
        <span>孔距 {project.bench.gridPitchMm}mm</span>
        {activeTool === "connect_coaxial" && (
          <span style={{ color: "#2563eb", fontWeight: 600 }}>
            {pendingPorts[0] ? `已选 ${pendingPorts[0].nodeId}.${pendingPorts[0].portName}，点击目标端口` : "点击起始端口"}
          </span>
        )}
        {activeTool === "dimension" && (
          <span style={{ color: "#2563eb", fontWeight: 600 }}>
            {pendingPorts[0] ? `已选 ${pendingPorts[0].nodeId}.${pendingPorts[0].portName}，点击另一端口` : "依次点击两端口"}
          </span>
        )}
        {activeTool === "reflect" && (
          <span style={{ color: "#d97706", fontWeight: 600 }}>
            {pendingPorts.length === 0
              ? "① 点击入射端口"
              : pendingPorts.length === 1
                ? `② 点击反射面 (${pendingPorts[0].nodeId}→?)`
                : `③ 点击下游端口 (${pendingPorts[0].nodeId}→${pendingPorts[1].nodeId}→?)`}
          </span>
        )}
      </div>

      {/* Bottom-right DoF status badge */}
      {solveReport && (
        <div
          style={{
            position: "absolute",
            bottom: 10,
            right: 10,
            padding: "4px 10px",
            borderRadius: 4,
            background: "#ffffff",
            border: `1px solid ${solveReport.converged ? "#86efac" : "#fca5a5"}`,
            color: solveReport.converged ? "#15803d" : "#b91c1c",
            fontSize: 11,
            fontWeight: 600,
          }}
        >
          {!isDesignStage
            ? `名义位姿已锁定 · 分诊: ${
                triageReport?.has_beam
                  ? triageReport.overall_status === "action_required"
                    ? `必调 ${triageReport.summary.human_must_count}`
                    : triageReport.overall_status === "compensable"
                      ? `SLM可吸收 ${triageReport.summary.slm_absorbable_count}`
                      : "就绪"
                  : "无光束"
              }`
            : solveReport.converged
              ? solveReport.dof_remaining === 0
                ? `完全约束 · DoF 0/${solveReport.dof_total}`
                : `欠约束 · 剩余 ${solveReport.dof_remaining}/${solveReport.dof_total} DoF`
              : `过约束冲突 · 残差 ${solveReport.max_residual.toExponential(1)}`}
        </div>
      )}
    </div>
  );
};
