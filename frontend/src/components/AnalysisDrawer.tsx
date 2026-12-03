import React, { useEffect, useMemo, useRef, useState } from "react";
import type { CameraPreviewDTO, CameraRawFrame } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";
import { ModalDialog } from "./ModalDialog";

function aduToRgb(v: number, maxAdu: number, colormap: "gray" | "inferno"): [number, number, number] {
  if (v >= maxAdu) return [6, 182, 212];
  const denom = Math.max(maxAdu, 1);
  const t = Math.max(0, Math.min(1, v / denom));
  if (colormap === "gray") {
    const g = Math.round(t * 255);
    return [g, g, g];
  }
  return [
    Math.min(255, Math.round(255 * Math.pow(t, 0.55))),
    Math.min(255, Math.round(255 * Math.pow(t, 1.4))),
    Math.min(255, Math.round(255 * (0.25 * Math.sin(t * Math.PI) + Math.pow(t, 2.8)))),
  ];
}

const stokesPercent = new Intl.NumberFormat(undefined, { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });

function DetectorStokesReadout({ stokes }: { stokes: NonNullable<CameraPreviewDTO["stokes"]> }) {
  const { s0, s1, s2, s3, degree_of_polarization } = stokes;
  const relative = (stokesComponent: number) => s0 > 0 ? stokesPercent.format(stokesComponent / s0) : "—";
  return (
    <div className="tabular" style={{ marginTop: 5, paddingTop: 5, borderTop: "1px solid var(--border)", fontSize: 11, color: "var(--text-secondary)" }}>
      <strong style={{ color: "var(--text)" }}>Stokes</strong> · S₀={s0.toPrecision(4)} · S₁/S₀={relative(s1)} ·{" "}
      S₂/S₀={relative(s2)} · S₃/S₀={relative(s3)} · DoP={s0 > 0 ? stokesPercent.format(degree_of_polarization) : "—"}
    </div>
  );
}

function SensorAduCanvas({
  image,
  rawFrame,
  maxAdu,
  colormap,
  displaySize = 102,
  zoom = 1,
  pan = { x: 0.5, y: 0.5 },
  showGrid = false,
  showCrosshair = false,
  woiOverlay,
  onClick,
  onPanChange,
  onHoverPixel,
}: {
  image?: number[][] | null;
  rawFrame?: CameraRawFrame | null;
  maxAdu: number;
  colormap: "gray" | "inferno";
  displaySize?: number;
  zoom?: number;
  pan?: { x: number; y: number };
  showGrid?: boolean;
  showCrosshair?: boolean;
  woiOverlay?: { x0Frac: number; y0Frac: number; x1Frac: number; y1Frac: number } | null;
  onClick?: () => void;
  onPanChange?: (next: { x: number; y: number }) => void;
  onHoverPixel?: (info: { r: number; c: number; adu: number } | null) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragPanRef = useRef<{ sx: number; sy: number; px: number; py: number } | null>(null);

  const fullH = rawFrame ? rawFrame.ny : image ? image.length : 0;
  const fullW = rawFrame ? rawFrame.nx : image && fullH > 0 ? image[0].length : 0;

  const cropH = Math.max(4, Math.min(fullH, Math.round(fullH / Math.max(1, zoom))));
  const cropW = Math.max(4, Math.min(fullW, Math.round(fullW / Math.max(1, zoom))));
  const maxStartR = Math.max(0, fullH - cropH);
  const maxStartC = Math.max(0, fullW - cropW);
  const startR = Math.max(0, Math.min(maxStartR, Math.round(pan.y * fullH - cropH / 2)));
  const startC = Math.max(0, Math.min(maxStartC, Math.round(pan.x * fullW - cropW / 2)));

  const boxW = cropW >= cropH ? displaySize : Math.max(44, Math.round(displaySize * (cropW / Math.max(1, cropH))));
  const boxH = cropH >= cropW ? displaySize : Math.max(44, Math.round(displaySize * (cropH / Math.max(1, cropW))));

  // Downsample canvas rendering to at most displaySize*2 pixels using max-pool so tiny spots remain visible!
  const renderW = Math.min(cropW, Math.max(64, Math.round(boxW * 1.5)));
  const renderH = Math.min(cropH, Math.max(64, Math.round(boxH * 1.5)));

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || cropH === 0 || cropW === 0 || renderW === 0 || renderH === 0) return;
    canvas.width = renderW;
    canvas.height = renderH;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(renderW, renderH);
    const rawData = rawFrame?.data ?? null;

    for (let rr = 0; rr < renderH; rr++) {
      const r0 = startR + Math.floor((rr * cropH) / renderH);
      const r1 = Math.max(r0 + 1, startR + Math.floor(((rr + 1) * cropH) / renderH));
      for (let cc = 0; cc < renderW; cc++) {
        const c0 = startC + Math.floor((cc * cropW) / renderW);
        const c1 = Math.max(c0 + 1, startC + Math.floor(((cc + 1) * cropW) / renderW));
        let vMax = 0;
        if (rawData) {
          for (let r = r0; r < r1; r++) {
            const rowOff = r * fullW;
            for (let c = c0; c < c1; c++) {
              const v = rawData[rowOff + c];
              if (v > vMax) vMax = v;
            }
          }
        } else if (image) {
          for (let r = r0; r < r1; r++) {
            const row = image[r];
            for (let c = c0; c < c1; c++) {
              const v = row[c];
              if (v > vMax) vMax = v;
            }
          }
        }
        const [red, green, blue] = aduToRgb(vMax, maxAdu, colormap);
        const idx = (rr * renderW + cc) * 4;
        img.data[idx] = red;
        img.data[idx + 1] = green;
        img.data[idx + 2] = blue;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [image, rawFrame, maxAdu, colormap, fullW, cropH, cropW, startR, startC, renderW, renderH]);

  const readAdu = (r: number, c: number) => {
    if (rawFrame) return rawFrame.data[r * fullW + c] ?? 0;
    if (image && image[r]) return image[r][c] ?? 0;
    return 0;
  };

  return (
    <div
      style={{
        position: "relative",
        width: boxW,
        height: boxH,
        flexShrink: 0,
        borderRadius: 4,
        border: "1px solid #cbd5e1",
        overflow: "hidden",
        background: "#020617",
        cursor: onClick ? "zoom-in" : onPanChange && zoom > 1 ? "grab" : onHoverPixel ? "crosshair" : "default",
      }}
      onClick={onClick}
      onMouseDown={(e) => {
        if (onPanChange && zoom > 1) {
          dragPanRef.current = { sx: e.clientX, sy: e.clientY, px: pan.x, py: pan.y };
        }
      }}
      onMouseMove={(e) => {
        if (dragPanRef.current && onPanChange) {
          const dxFrac = (e.clientX - dragPanRef.current.sx) / Math.max(1, boxW * zoom);
          const dyFrac = (e.clientY - dragPanRef.current.sy) / Math.max(1, boxH * zoom);
          onPanChange({
            x: Math.max(0, Math.min(1, dragPanRef.current.px - dxFrac)),
            y: Math.max(0, Math.min(1, dragPanRef.current.py - dyFrac)),
          });
        }
        if (!onHoverPixel || cropH === 0 || cropW === 0) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const r = Math.min(fullH - 1, startR + Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * cropH)));
        const c = Math.min(fullW - 1, startC + Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * cropW)));
        onHoverPixel({ r, c, adu: readAdu(r, c) });
      }}
      onMouseUp={() => {
        dragPanRef.current = null;
      }}
      onMouseLeave={() => {
        dragPanRef.current = null;
        onHoverPixel?.(null);
      }}
    >
      <canvas
        ref={canvasRef}
        style={{
          width: "100%",
          height: "100%",
          display: "block",
          imageRendering: cropW <= boxW ? "pixelated" : "auto",
        }}
      />
      {showCrosshair && (
        <svg width={boxW} height={boxH} style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
          <line x1={boxW / 2} y1={0} x2={boxW / 2} y2={boxH} stroke="rgba(148,163,184,0.4)" strokeDasharray="3 3" strokeWidth={1} />
          <line x1={0} y1={boxH / 2} x2={boxW} y2={boxH / 2} stroke="rgba(148,163,184,0.4)" strokeDasharray="3 3" strokeWidth={1} />
        </svg>
      )}
      {woiOverlay && (
        <svg width={boxW} height={boxH} style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
          <rect
            x={woiOverlay.x0Frac * boxW}
            y={woiOverlay.y0Frac * boxH}
            width={Math.max(2, (woiOverlay.x1Frac - woiOverlay.x0Frac) * boxW)}
            height={Math.max(2, (woiOverlay.y1Frac - woiOverlay.y0Frac) * boxH)}
            fill="rgba(245, 158, 11, 0.14)"
            stroke="#f59e0b"
            strokeWidth={1.4}
          />
        </svg>
      )}
      {showGrid && cropW <= 64 && cropH <= 64 && (
        <svg width={boxW} height={boxH} style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
          {Array.from({ length: cropW - 1 }, (_, i) => {
            const p = ((i + 1) / cropW) * boxW;
            return <line key={`vx_${i}`} x1={p} y1={0} x2={p} y2={boxH} stroke="rgba(255,255,255,0.22)" strokeWidth={0.7} />;
          })}
          {Array.from({ length: cropH - 1 }, (_, i) => {
            const p = ((i + 1) / cropH) * boxH;
            return <line key={`hy_${i}`} x1={0} y1={p} x2={boxW} y2={p} stroke="rgba(255,255,255,0.22)" strokeWidth={0.7} />;
          })}
        </svg>
      )}
    </div>
  );
}

function OverviewWoiCanvas({
  overview,
  maxAdu,
  colormap,
  sensorW,
  sensorH,
  woiRectMm,
  displaySize = 210,
  onCommitWoi,
}: {
  overview: number[][];
  maxAdu: number;
  colormap: "gray" | "inferno";
  sensorW: number;
  sensorH: number;
  woiRectMm: [number, number, number, number] | null;
  displaySize?: number;
  onCommitWoi: (rect: [number, number, number, number]) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [dragBox, setDragBox] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const ovH = overview.length;
  const ovW = ovH > 0 ? overview[0].length : 0;
  const boxW = sensorW >= sensorH ? displaySize : Math.max(80, Math.round(displaySize * (sensorW / Math.max(1e-6, sensorH))));
  const boxH = sensorH >= sensorW ? displaySize : Math.max(80, Math.round(displaySize * (sensorH / Math.max(1e-6, sensorW))));

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || ovH === 0 || ovW === 0) return;
    canvas.width = ovW;
    canvas.height = ovH;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(ovW, ovH);
    for (let r = 0; r < ovH; r++) {
      for (let c = 0; c < ovW; c++) {
        const [red, green, blue] = aduToRgb(overview[r][c], maxAdu, colormap);
        const idx = (r * ovW + c) * 4;
        img.data[idx] = red;
        img.data[idx + 1] = green;
        img.data[idx + 2] = blue;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [overview, maxAdu, colormap, ovH, ovW]);

  const hw = 0.5 * sensorW;
  const hh = 0.5 * sensorH;
  const active = woiRectMm ?? [-hw, -hh, hw, hh];
  const curX0 = ((active[0] + hw) / sensorW) * boxW;
  const curX1 = ((active[2] + hw) / sensorW) * boxW;
  const curY0 = ((active[1] + hh) / sensorH) * boxH;
  const curY1 = ((active[3] + hh) / sensorH) * boxH;

  const fracToMm = (fx: number, fy: number): [number, number] => [
    -hw + Math.max(0, Math.min(1, fx)) * sensorW,
    -hh + Math.max(0, Math.min(1, fy)) * sensorH,
  ];

  return (
    <div
      style={{
        position: "relative",
        width: boxW,
        height: boxH,
        borderRadius: 4,
        border: "1px solid #cbd5e1",
        overflow: "hidden",
        background: "#020617",
        cursor: "crosshair",
        userSelect: "none",
      }}
      onMouseDown={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        const fx = (e.clientX - rect.left) / rect.width;
        const fy = (e.clientY - rect.top) / rect.height;
        setDragBox({ x0: fx, y0: fy, x1: fx, y1: fy });
      }}
      onMouseMove={(e) => {
        if (!dragBox) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        setDragBox((prev) => (prev ? { ...prev, x1: fx, y1: fy } : null));
      }}
      onMouseUp={() => {
        if (!dragBox) return;
        const fx0 = Math.min(dragBox.x0, dragBox.x1);
        const fx1 = Math.max(dragBox.x0, dragBox.x1);
        const fy0 = Math.min(dragBox.y0, dragBox.y1);
        const fy1 = Math.max(dragBox.y0, dragBox.y1);
        setDragBox(null);
        if ((fx1 - fx0) * boxW < 5 || (fy1 - fy0) * boxH < 5) return;
        const [x0, y0] = fracToMm(fx0, fy0);
        const [x1, y1] = fracToMm(fx1, fy1);
        onCommitWoi([x0, y0, x1, y1]);
      }}
      onMouseLeave={() => setDragBox(null)}
    >
      <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block" }} />
      <svg width={boxW} height={boxH} style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
        <line x1={boxW / 2} y1={0} x2={boxW / 2} y2={boxH} stroke="rgba(148,163,184,0.35)" strokeDasharray="3 3" strokeWidth={1} />
        <line x1={0} y1={boxH / 2} x2={boxW} y2={boxH / 2} stroke="rgba(148,163,184,0.35)" strokeDasharray="3 3" strokeWidth={1} />
        <rect
          x={Math.min(curX0, curX1)}
          y={Math.min(curY0, curY1)}
          width={Math.max(2, Math.abs(curX1 - curX0))}
          height={Math.max(2, Math.abs(curY1 - curY0))}
          fill="rgba(245, 158, 11, 0.14)"
          stroke="#f59e0b"
          strokeWidth={1.5}
        />
        {dragBox && (
          <rect
            x={Math.min(dragBox.x0, dragBox.x1) * boxW}
            y={Math.min(dragBox.y0, dragBox.y1) * boxH}
            width={Math.max(1, Math.abs(dragBox.x1 - dragBox.x0) * boxW)}
            height={Math.max(1, Math.abs(dragBox.y1 - dragBox.y0) * boxH)}
            fill="rgba(56, 189, 248, 0.18)"
            stroke="#38bdf8"
            strokeDasharray="3 2"
            strokeWidth={1.5}
          />
        )}
      </svg>
    </div>
  );
}

export const AnalysisDrawer: React.FC = () => {
  const {
    drawerOpen,
    analysisTab,
    beamSamples,
    componentReports,
    bomItems,
    toleranceReport,
    cameraPreview,
    cameraRawFrame,
    cameraPhysicsEngine,
    cameraTargetNodeId,
    cameraWoiRectMm,
    cameraDownsample,
    cameraSimLoading,
    cameraWorkloadPending,
    apiBaseUrl,
    showToleranceBand,
    setDrawerOpen,
    setAnalysisTab,
    setShowToleranceBand,
    selectNode,
    resampleCameraFrame,
    setCameraSimOptions,
  } = useOpticalBenchStore();
  const [camColormap, setCamColormap] = useState<"gray" | "inferno">("inferno");
  const [showCamZoomModal, setShowCamZoomModal] = useState(false);
  const [showPixelGrid, setShowPixelGrid] = useState(true);
  const [modalZoom, setModalZoom] = useState<number>(1);
  const [modalPan, setModalPan] = useState<{ x: number; y: number }>({ x: 0.5, y: 0.5 });
  const [hoverPixel, setHoverPixel] = useState<{ r: number; c: number; adu: number } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [drawerHeight, setDrawerHeight] = useState<number>(168);
  const [draggingDrawer, setDraggingDrawer] = useState(false);

  useEffect(() => {
    if (!draggingDrawer) return;
    const onMove = (e: PointerEvent) => {
      const next = Math.min(420, Math.max(120, window.innerHeight - e.clientY));
      setDrawerHeight(next);
    };
    const onUp = () => setDraggingDrawer(false);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingDrawer]);

  const woiWorkload = useMemo(() => {
    const s = cameraPreview?.sensor;
    if (!s) return { nx: 0, ny: 0, mp: 0, isHeavy: false, estSec: 0, maxDs: 64 };
    const effMm = s.effective_pitch_um * 1e-3;
    const hw = 0.5 * s.sensor_width_mm;
    const hh = 0.5 * s.sensor_height_mm;
    const [x0, y0, x1, y1] = cameraWoiRectMm ?? [-hw, -hh, hw, hh];
    const pxW = Math.max(1, Math.round(Math.abs(x1 - x0) / effMm));
    const pxH = Math.max(1, Math.round(Math.abs(y1 - y0) / effMm));
    const nx = Math.max(1, Math.ceil(pxW / Math.max(1, cameraDownsample)));
    const ny = Math.max(1, Math.ceil(pxH / Math.max(1, cameraDownsample)));
    const pixels = nx * ny;
    const maxDs = Math.max(8, Math.min(128, Math.ceil(Math.max(s.sensor_res_x, s.sensor_res_y) / 32)));
    return {
      nx,
      ny,
      mp: pixels / 1e6,
      isHeavy: pixels > 262_144,
      estSec: Math.max(0.2, (pixels / 16_000_000) * (cameraPhysicsEngine === "diffraction" ? 1.8 : 0.95)),
      maxDs,
    };
  }, [cameraPreview?.sensor, cameraWoiRectMm, cameraDownsample, cameraPhysicsEngine]);
  const probeTargets = useMemo(() => {
    const seen = new Set<string>();
    const list: Array<{ id: string; kind: string }> = [];
    for (const r of componentReports) {
      if (!seen.has(r.node_id)) {
        seen.add(r.node_id);
        list.push({ id: r.node_id, kind: r.kind });
      }
    }
    return list;
  }, [componentReports]);
  const extrema = useMemo(() => {
    if (beamSamples.length === 0) return null;
    let minIdx = 0;
    let maxIdx = 0;
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < beamSamples.length; i++) {
      const wAvg = 0.5 * (beamSamples[i].wx_mm + beamSamples[i].wy_mm);
      const wTop = Math.max(beamSamples[i].wx_mm, beamSamples[i].wy_mm);
      if (wAvg < minVal) {
        minVal = wAvg;
        minIdx = i;
      }
      if (wTop > maxVal) {
        maxVal = wTop;
        maxIdx = i;
      }
    }
    return {
      minSample: beamSamples[minIdx],
      maxSample: beamSamples[maxIdx],
      minVal,
      maxVal,
    };
  }, [beamSamples]);

  // Build SVG profile chart for w(z)
  const renderBeamProfileSvg = () => {
    if (beamSamples.length < 2) {
      return <div style={{ fontSize: 12, color: "var(--text-muted)", padding: 12 }}>暂无光束采样数据</div>;
    }
    const W = 760;
    const H = 108;
    const padL = 54;
    const padR = 46;
    const padT = 12;
    const padB = 22;
    const zMin = Math.min(...beamSamples.map((s) => s.z_mm));
    const zMax = Math.max(zMin + 1, ...beamSamples.map((s) => s.z_mm));
    const wMax = Math.max(
      0.5,
      ...beamSamples.map((s) => Math.max(s.wx_mm, s.wy_mm))
    ) * 1.15;

    const toX = (z: number) => padL + ((z - zMin) / (zMax - zMin)) * (W - padL - padR);
    const toY = (w: number) => H - padB - (w / wMax) * (H - padT - padB);

    const branchLines: Array<{ key: string; ptsX: string; ptsY: string }> = [];
    let currBid = beamSamples[0].branch_id ?? "main";
    let currGroup: typeof beamSamples = [];
    for (const s of beamSamples) {
      const bid = s.branch_id ?? "main";
      if (bid !== currBid && currGroup.length > 0) {
        branchLines.push({
          key: `${currBid}_${branchLines.length}`,
          ptsX: currGroup.map((pt) => `${toX(pt.z_mm).toFixed(1)},${toY(pt.wx_mm).toFixed(1)}`).join(" "),
          ptsY: currGroup.map((pt) => `${toX(pt.z_mm).toFixed(1)},${toY(pt.wy_mm).toFixed(1)}`).join(" "),
        });
        currGroup = [];
        currBid = bid;
      }
      currGroup.push(s);
    }
    if (currGroup.length > 0) {
      branchLines.push({
        key: `${currBid}_${branchLines.length}`,
        ptsX: currGroup.map((pt) => `${toX(pt.z_mm).toFixed(1)},${toY(pt.wx_mm).toFixed(1)}`).join(" "),
        ptsY: currGroup.map((pt) => `${toX(pt.z_mm).toFixed(1)},${toY(pt.wy_mm).toFixed(1)}`).join(" "),
      });
    }

    const hovered = hoverIdx !== null && beamSamples[hoverIdx] ? beamSamples[hoverIdx] : null;
    const hoverX = hovered ? toX(hovered.z_mm) : 0;
    const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
      const rect = svgRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const svgX = ((e.clientX - rect.left) / rect.width) * W;
      const targetZ = zMin + ((svgX - padL) / (W - padL - padR)) * (zMax - zMin);
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < beamSamples.length; i++) {
        const d = Math.abs(beamSamples[i].z_mm - targetZ);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      setHoverIdx(bestIdx);
    };

    return (
      <div style={{ position: "relative", width: "100%" }}>
        {/* Extrema readout strip */}
        {extrema && (
          <div
            className="tabular"
            style={{
              position: "absolute",
              top: 2,
              left: 60,
              display: "flex",
              gap: 8,
              fontSize: 10.5,
              pointerEvents: "none",
              zIndex: 2,
            }}
          >
            <span style={{ color: "var(--ok)", fontWeight: 600, background: "var(--surface-elevated)", padding: "0 5px", borderRadius: 3 }}>
              w_min={extrema.minVal.toFixed(4)} mm @ z={extrema.minSample.z_mm.toFixed(1)}
            </span>
            <span style={{ color: "var(--warn)", fontWeight: 600, background: "var(--surface-elevated)", padding: "0 5px", borderRadius: 3 }}>
              w_max={extrema.maxVal.toFixed(4)} mm @ z={extrema.maxSample.z_mm.toFixed(1)}
            </span>
          </div>
        )}

        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          style={{ width: "100%", height: 112, display: "block", cursor: "crosshair" }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="var(--surface-subtle)" stroke="var(--border-strong)" />
          <text x={padL - 6} y={padT + 8} textAnchor="end" fontSize={10} fill="var(--text-muted)">
            {wMax.toFixed(2)} mm
          </text>
          <text x={padL - 6} y={H - padB} textAnchor="end" fontSize={10} fill="var(--text-muted)">
            0.00
          </text>
          {/* Component vertical markers */}
          {componentReports.map((r, rIdx) => {
            const cx = toX(r.z_mm);
            return (
              <g key={`${r.node_id}_${rIdx}`}>
                <line x1={cx} y1={padT} x2={cx} y2={H - padB} stroke="var(--border-strong)" strokeDasharray="3 2" />
                <text x={cx} y={H - 8} textAnchor="middle" fontSize={10} fill="var(--text-secondary)">
                  {r.node_id} ({r.z_mm.toFixed(0)})
                </text>
              </g>
            );
          })}
          {branchLines.map((bl) => (
            <g key={bl.key}>
              <polyline fill="none" stroke="var(--danger)" strokeWidth={2} points={bl.ptsX} />
              <polyline fill="none" stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="4 2" points={bl.ptsY} />
            </g>
          ))}
          {extrema && (
            <>
              <circle
                cx={toX(extrema.minSample.z_mm)}
                cy={toY(extrema.minVal)}
                r={3.5}
                fill="var(--ok)"
                stroke="var(--surface)"
                strokeWidth={1.2}
              />
              <circle
                cx={toX(extrema.maxSample.z_mm)}
                cy={toY(extrema.maxVal)}
                r={3.5}
                fill="var(--warn)"
                stroke="var(--surface)"
                strokeWidth={1.2}
              />
            </>
          )}

          {/* Interactive hover crosshair */}
          {hovered && (
            <g pointerEvents="none">
              <line x1={hoverX} y1={padT} x2={hoverX} y2={H - padB} stroke="var(--text-muted)" strokeWidth={1} strokeDasharray="3 2" />
              <circle cx={hoverX} cy={toY(hovered.wx_mm)} r={3.8} fill="var(--danger)" stroke="var(--surface)" strokeWidth={1.2} />
              <circle cx={hoverX} cy={toY(hovered.wy_mm)} r={3.2} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1.2} />
            </g>
          )}

          <text x={W - padR - 8} y={padT + 14} textAnchor="end" fontSize={10} fill="var(--danger)">
            — wx(z) 子午
          </text>
          <text x={W - padR - 8} y={padT + 28} textAnchor="end" fontSize={10} fill="var(--accent)">
            -- wy(z) 弧矢
          </text>
        </svg>

        {/* Hover readout tooltip */}
        {hovered && (
          <div
            className="tabular"
            style={{
              position: "absolute",
              top: 22,
              ...(hoverX > W * 0.55 ? { left: "10%" } : { right: "9%" }),
              padding: "4px 8px",
              borderRadius: 5,
              background: "var(--surface)",
              border: "1px solid var(--border-strong)",
              color: "var(--text)",
              fontSize: 10.5,
              lineHeight: 1.45,
              pointerEvents: "none",
              boxShadow: "var(--shadow-sm)",
              zIndex: 5,
              whiteSpace: "nowrap",
            }}
          >
            <div style={{ fontWeight: 700, color: "var(--accent-text)" }}>z = {hovered.z_mm.toFixed(2)} mm</div>
            <div>
              wx = {hovered.wx_mm.toFixed(4)} mm · wy = {hovered.wy_mm.toFixed(4)} mm
            </div>
            <div style={{ color: "var(--text-secondary)" }}>
              R = {hovered.rx_mm === null ? "∞" : `${hovered.rx_mm.toFixed(1)} mm`} · Gouy = {hovered.gouy_phase_rad.toFixed(3)} rad
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      {drawerOpen && (
        <div
          className="splitter-h"
          data-dragging={draggingDrawer}
          onPointerDown={(e) => {
            e.preventDefault();
            setDraggingDrawer(true);
          }}
        />
      )}
      <section
        style={{
          height: drawerOpen ? drawerHeight : 32,
          flexShrink: 0,
          background: "var(--surface)",
          borderTop: "1px solid var(--border)",
          display: "flex",
          flexDirection: "column",
          transition: draggingDrawer ? "none" : "height 120ms ease",
        }}
      >
      {/* Drawer Header / Tabs */}
      <div
        style={{
          height: 32,
          padding: "0 10px",
          background: "var(--surface-subtle)",
          borderBottom: drawerOpen ? "1px solid var(--border)" : "none",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexShrink: 0,
        }}
      >
        <div className="segmented" style={{ border: "none", background: "transparent", padding: 0 }}>
          {(
            [
              ["profile", "光束 w(z)"],
              ["table", "端口表"],
              ["bom", "BOM 孔位"],
              ["tolerance", "公差"],
              ["camera", "相机成像"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className="segmented-item"
              data-active={analysisTab === id && drawerOpen}
              onClick={() => setAnalysisTab(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="ui-btn"
          style={{ height: 22, fontSize: 10.5 }}
          onClick={() => setDrawerOpen(!drawerOpen)}
        >
          {drawerOpen ? "收起 ▾" : "展开 ▴"}
        </button>
      </div>

      {/* Drawer Content */}
      {drawerOpen && (
        <div className="optilab-scroll" style={{ flex: 1, overflowY: "auto", padding: "8px 14px", background: "var(--surface)" }}>
          {analysisTab === "profile" && renderBeamProfileSvg()}

          {analysisTab === "table" && (
            <table className="optilab-table">
              <thead>
                <tr>
                  <th>元件</th>
                  <th>z (mm)</th>
                  <th>wx × wy (mm)</th>
                  <th>出射束腰 w₀ (mm)</th>
                  <th>焦距偏移 (mm)</th>
                  <th>光功率 (mW)</th>
                  <th>透过率</th>
                </tr>
              </thead>
              <tbody>
                {componentReports.map((r) => (
                  <tr key={r.node_id}>
                    <td style={{ fontWeight: 600 }}>{r.node_id}</td>
                    <td>{r.z_mm.toFixed(2)}</td>
                    <td>
                      {r.after.wx_mm.toFixed(4)} × {r.after.wy_mm.toFixed(4)}
                    </td>
                    <td>{r.after.waist_x_mm.toFixed(4)}</td>
                    <td>{r.after.waist_offset_x_mm.toFixed(2)}</td>
                    <td>{(r.after.power_mw ?? 10 * r.after.power_transmission).toFixed(3)}</td>
                    <td>{(r.after.power_transmission * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {analysisTab === "bom" && (
            <table className="optilab-table">
              <thead>
                <tr>
                  <th>元件</th>
                  <th>类型</th>
                  <th>绝对坐标 (X, Y, Z mm)</th>
                  <th>RZ</th>
                  <th>最近螺孔</th>
                  <th>偏差 (ΔX, ΔY)</th>
                </tr>
              </thead>
              <tbody>
                {bomItems.map((b) => (
                  <tr key={b.id}>
                    <td style={{ fontWeight: 600 }}>{b.id}</td>
                    <td style={{ color: "var(--text-secondary)" }}>{b.kind}</td>
                    <td>
                      ({b.x_mm.toFixed(2)}, {b.y_mm.toFixed(2)}, {b.z_mm.toFixed(1)})
                    </td>
                    <td>{b.rz_deg.toFixed(2)}°</td>
                    <td>
                      [{b.nearest_hole_index[0]}, {b.nearest_hole_index[1]}] ({b.nearest_hole_mm[0]}, {b.nearest_hole_mm[1]})
                    </td>
                    <td>
                      ({b.hole_offset_mm[0].toFixed(2)}, {b.hole_offset_mm[1].toFixed(2)}) mm
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {analysisTab === "tolerance" && (
            !toleranceReport || !toleranceReport.has_beam ? (
              <div style={{ fontSize: 12, color: "var(--text-muted)", padding: 12 }}>暂无有效光路公差数据</div>
            ) : (
              <div style={{ display: "flex", gap: 18, alignItems: "flex-start" }}>
                {/* Left: Tornado Sensitivity Ranking */}
                <div style={{ flex: 1, minWidth: 260 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                    <span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text)" }}>
                      敏感度排序 (1σ)
                    </span>
                    <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 11, color: "var(--text-secondary)", cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={showToleranceBand}
                        onChange={(e) => setShowToleranceBand(e.target.checked)}
                      />
                      <span>2D 叠加 3σ 包络</span>
                    </label>
                  </div>
                  <div className="tabular" style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    {toleranceReport.tornado_ranking.slice(0, 5).map((item, idx) => (
                      <button
                        key={item.node_id}
                        type="button"
                        onClick={() => selectNode(item.node_id)}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 8,
                          padding: 0,
                          border: "none",
                          background: "transparent",
                          fontSize: 11,
                          cursor: "pointer",
                          width: "100%",
                          textAlign: "left",
                        }}
                      >
                        <span style={{ width: 64, fontWeight: 600, color: idx === 0 ? "var(--danger)" : "var(--text)" }}>
                          {item.node_id}
                        </span>
                        <div style={{ flex: 1, height: 10, background: "var(--surface-subtle)", borderRadius: 3, overflow: "hidden" }}>
                          <div
                            style={{
                              width: `${Math.max(4, item.relative_score * 100)}%`,
                              height: "100%",
                              background: idx === 0 ? "var(--danger)" : "var(--accent)",
                            }}
                          />
                        </div>
                        <span style={{ width: 78, textAlign: "right", color: "var(--text-secondary)" }}>
                          {item.total_sensitivity_mm.toFixed(4)} mm
                        </span>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Right: Monte Carlo Camera Target Spot Diagram */}
                {toleranceReport.monte_carlo && (
                  <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
                    {(() => {
                      const mc = toleranceReport.monte_carlo;
                      const maxR = Math.max(
                        0.1,
                        toleranceReport.target_aperture_mm,
                        mc.p95_offset_mm * 1.35,
                        ...mc.spots.map((s) => Math.hypot(s.x_mm, s.y_mm))
                      );
                      const S = 104;
                      const c = S / 2;
                      const sc = (S * 0.42) / maxR;
                      const apRpx = toleranceReport.target_aperture_mm * sc;
                      const rmsRpx = mc.centroid_rms_mm * sc;
                      return (
                        <svg width={S} height={S} style={{ background: "var(--surface-subtle)", border: "1px solid var(--border-strong)", borderRadius: 5, flexShrink: 0 }}>
                          <line x1={0} y1={c} x2={S} y2={c} stroke="var(--border)" />
                          <line x1={c} y1={0} x2={c} y2={S} stroke="var(--border)" />
                          <circle cx={c} cy={c} r={apRpx} fill="none" stroke="var(--ok)" strokeDasharray="3 2" strokeWidth={1.2} />
                          <circle cx={c} cy={c} r={rmsRpx} fill="none" stroke="var(--warn)" strokeWidth={1.2} />
                          {mc.spots.slice(0, 100).map((sp, k) => (
                            <circle
                              key={k}
                              cx={c + sp.x_mm * sc}
                              cy={c - sp.y_mm * sc}
                              r={1.6}
                              fill="var(--accent)"
                              fillOpacity={0.6}
                            />
                          ))}
                          {toleranceReport.deterministic_bias && (
                            <circle
                              cx={c + toleranceReport.deterministic_bias.target_cx_mm * sc}
                              cy={c - toleranceReport.deterministic_bias.target_cy_mm * sc}
                              r={2.8}
                              fill="var(--danger)"
                            />
                          )}
                        </svg>
                      );
                    })()}
                    <div className="tabular" style={{ fontSize: 11, lineHeight: 1.55, color: "var(--text-secondary)" }}>
                      <div style={{ fontWeight: 700, color: "var(--text)" }}>
                        靶面落点 ({toleranceReport.target_node_id}, N={toleranceReport.monte_carlo.num_trials})
                      </div>
                      <div>质心 RMS: <strong style={{ color: "var(--text)" }}>{toleranceReport.monte_carlo.centroid_rms_mm.toFixed(4)} mm</strong></div>
                      <div>95% 偏移: {toleranceReport.monte_carlo.p95_offset_mm.toFixed(4)} mm</div>
                      <div>
                        光斑 w: {toleranceReport.monte_carlo.spot_radius_mean_mm.toFixed(4)} ± {toleranceReport.monte_carlo.spot_radius_std_mm.toFixed(4)} mm
                      </div>
                      <div style={{ color: toleranceReport.monte_carlo.within_aperture_rate >= 0.95 ? "var(--ok)" : "var(--danger)", fontWeight: 600 }}>
                        良率: {(toleranceReport.monte_carlo.within_aperture_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )
          )}

          {analysisTab === "camera" && (
            !cameraPreview || !cameraPreview.has_beam || (!cameraPreview.overview_adu && !cameraPreview.image_adu && !cameraRawFrame) || !cameraPreview.sensor || !cameraPreview.truth || !cameraPreview.measured || !cameraPreview.slice_x ? (
              <div style={{ fontSize: 12, color: "var(--text-muted)", padding: 12 }}>暂无到达探测器的有效光束</div>
            ) : (
              <div style={{ display: "flex", gap: 14, alignItems: "center" }}>
                <div style={{ position: "relative" }}>
                  {(() => {
                    const s = cameraPreview.sensor!;
                    const hw = 0.5 * s.sensor_width_mm;
                    const hh = 0.5 * s.sensor_height_mm;
                    const ovOverlay = cameraWoiRectMm
                      ? {
                          x0Frac: (Math.min(cameraWoiRectMm[0], cameraWoiRectMm[2]) + hw) / s.sensor_width_mm,
                          y0Frac: (Math.min(cameraWoiRectMm[1], cameraWoiRectMm[3]) + hh) / s.sensor_height_mm,
                          x1Frac: (Math.max(cameraWoiRectMm[0], cameraWoiRectMm[2]) + hw) / s.sensor_width_mm,
                          y1Frac: (Math.max(cameraWoiRectMm[1], cameraWoiRectMm[3]) + hh) / s.sensor_height_mm,
                        }
                      : null;
                    return (
                      <SensorAduCanvas
                        image={cameraPreview.overview_adu ?? cameraPreview.image_adu}
                        rawFrame={!cameraPreview.overview_adu && !cameraPreview.image_adu ? cameraRawFrame : null}
                        maxAdu={s.max_adu}
                        colormap={camColormap}
                        showCrosshair
                        woiOverlay={ovOverlay}
                        onClick={() => setShowCamZoomModal(true)}
                      />
                    );
                  })()}
                </div>

                {/* 1D Horizontal ADU Slice vs Ideal Gaussian */}
                {(() => {
                  const sl = cameraPreview.slice_x!;
                  const maxY = Math.max(cameraPreview.sensor!.max_adu * 1.05, ...sl.ideal_unclipped_adu);
                  const SW = 240;
                  const SH = 102;
                  const n = sl.adu.length;
                  const toSx = (i: number) => 6 + (i / Math.max(1, n - 1)) * (SW - 12);
                  const toSy = (v: number) => SH - 14 - (Math.min(v, maxY) / Math.max(maxY, 1)) * (SH - 24);
                  const aduPts = sl.adu.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                  const idealPts = sl.ideal_unclipped_adu.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                  const satY = toSy(cameraPreview.sensor!.max_adu);
                  return (
                    <svg width={SW} height={SH} style={{ background: "var(--surface-subtle)", border: "1px solid var(--border-strong)", borderRadius: 5, flexShrink: 0 }}>
                      <line x1={6} y1={satY} x2={SW - 6} y2={satY} stroke="#06b6d4" strokeDasharray="3 2" strokeWidth={1} />
                      <polyline fill="none" stroke="var(--text-muted)" strokeDasharray="3 2" strokeWidth={1.2} points={idealPts} />
                      <polyline fill="none" stroke="var(--accent)" strokeWidth={1.6} points={aduPts} />
                      <text x={8} y={12} fontSize={9.5} fill="var(--text-secondary)">
                        X 剖面 (饱和 {cameraPreview.sensor!.max_adu})
                      </text>
                      <text x={SW - 8} y={SH - 3} textAnchor="end" fontSize={9} fill="var(--text-muted)">
                        WOI {cameraPreview.sensor!.fov_x_mm.toFixed(2)}×{cameraPreview.sensor!.fov_y_mm.toFixed(2)} mm
                      </text>
                    </svg>
                  );
                })()}

                {/* Camera Sensor Diagnostics & View Controls */}
                <div className="tabular" style={{ flex: 1, fontSize: 11, lineHeight: 1.5, color: "var(--text-secondary)", minWidth: 260 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 4, flexWrap: "wrap" }}>
                    <select
                      aria-label="探测截面"
                      className="optilab-select"
                      value={cameraTargetNodeId ?? ""}
                      onChange={(e) =>
                        void setCameraSimOptions({ targetNodeId: e.target.value ? e.target.value : null })
                      }
                      style={{ width: "auto", height: 24, padding: "0 6px", fontWeight: 600, fontSize: 10.5 }}
                    >
                      <option value="">自动 ({cameraPreview.target_node_id})</option>
                      {probeTargets.map((t) => (
                        <option key={t.id} value={t.id}>
                          截面: {t.id} ({t.kind})
                        </option>
                      ))}
                    </select>
                    <div className="segmented segmented-stage">
                      {(
                        [
                          ["gaussian", "高斯"],
                          ["diffraction", "衍射"],
                        ] as const
                      ).map(([eng, label]) => (
                        <button
                          key={eng}
                          type="button"
                          className="segmented-item"
                          data-active={cameraPhysicsEngine === eng}
                          onClick={() => void setCameraSimOptions({ physicsEngine: eng })}
                          style={{ height: 20, fontSize: 10.5 }}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                    {cameraSimLoading && <span style={{ fontSize: 10, color: "var(--text-muted)" }}>计算中…</span>}
                    <button
                      type="button"
                      className="ui-btn"
                      data-active="true"
                      style={{ height: 24, fontSize: 10.5 }}
                      onClick={() => setShowCamZoomModal(true)}
                    >
                      放大 / WOI
                    </button>
                    <button
                      type="button"
                      className="ui-btn"
                      style={{ height: 24, fontSize: 10.5 }}
                      onClick={() => void resampleCameraFrame()}
                    >
                      重采样
                    </button>
                    <button
                      type="button"
                      className="ui-btn"
                      style={{ height: 24, fontSize: 10.5 }}
                      onClick={() => setCamColormap(camColormap === "inferno" ? "gray" : "inferno")}
                    >
                      {camColormap === "inferno" ? "灰度" : "伪彩"}
                    </button>
                  </div>
                  <div>
                    峰值 <strong style={{ color: "var(--text)" }}>{cameraPreview.measured.peak_adu}</strong>/{cameraPreview.sensor.max_adu} ADU · SNR{" "}
                    <strong style={{ color: "var(--text)" }}>{cameraPreview.measured.snr_db.toFixed(1)} dB</strong>
                    {cameraPreview.measured.measured_power_mw !== undefined && (
                      <>
                        {" "}
                        · 功率 <strong style={{ color: "var(--text)" }}>{cameraPreview.measured.measured_power_mw.toFixed(2)} mW</strong>
                      </>
                    )}
                    {cameraPreview.truth.off_sensor && (
                      <span style={{ color: "var(--danger)", fontWeight: 700, marginLeft: 6 }}>偏出靶面</span>
                    )}
                    {cameraPreview.measured.is_saturated && (
                      <span style={{ color: "#06b6d4", fontWeight: 700, marginLeft: 6 }}>
                        饱和 ({cameraPreview.measured.saturated_pixels} px)
                      </span>
                    )}
                    {cameraPreview.measured.under_sampled && (
                      <span style={{ color: "var(--danger)", fontWeight: 700, marginLeft: 6 }}>
                        欠采样 ({cameraPreview.truth.spot_diameter_px} px)
                      </span>
                    )}
                  </div>
                  <div>
                    中心 ({cameraPreview.truth.cx_mm.toFixed(3)}, {cameraPreview.truth.cy_mm.toFixed(3)}) mm · 真实 w={cameraPreview.truth.wx_mm.toFixed(4)} →{" "}
                    <strong style={{ color: "var(--text)" }}>测得 {cameraPreview.measured.wx_mm.toFixed(4)} mm</strong>
                  </div>
                  <div>
                    像元 {cameraPreview.sensor.effective_pitch_um} μm · {cameraPreview.sensor.grid_nx}×
                    {cameraPreview.sensor.grid_ny} ({cameraPreview.sensor.is_native_pixel_grid ? "1:1 等像素" : `${cameraPreview.woi?.downsample ?? cameraDownsample}×`}) · 光斑 {cameraPreview.truth.spot_diameter_px} px
                  </div>
                  {cameraPreview.stokes && <DetectorStokesReadout stokes={cameraPreview.stokes} />}
                </div>
              </div>
            )
          )}
        </div>
      )}
    </section>

      {/* Native <dialog> — Camera WOI & Equal-Pixel Magnifier */}
      {showCamZoomModal &&
        cameraPreview &&
        cameraPreview.has_beam &&
        cameraPreview.sensor &&
        cameraPreview.truth &&
        cameraPreview.measured &&
        cameraPreview.slice_x && (
          <ModalDialog
            open
            title={`${cameraPreview.is_camera ? "相机 WOI 检查" : "光场截面"} · ${cameraPreview.target_node_id}`}
            width={920}
            onClose={() => setShowCamZoomModal(false)}
            headerActions={
              <>
                <select
                  aria-label="弹窗探测截面"
                  className="optilab-select"
                  value={cameraTargetNodeId ?? ""}
                  onChange={(e) =>
                    void setCameraSimOptions({ targetNodeId: e.target.value ? e.target.value : null })
                  }
                  style={{ width: "auto", height: 26, fontSize: 11 }}
                >
                  <option value="">自动 ({cameraPreview.target_node_id})</option>
                  {probeTargets.map((t) => (
                    <option key={t.id} value={t.id}>
                      截面: {t.id}
                    </option>
                  ))}
                </select>
                <div className="segmented segmented-stage">
                  {(
                    [
                      ["gaussian", "高斯"],
                      ["diffraction", "衍射"],
                    ] as const
                  ).map(([eng, label]) => (
                    <button
                      key={eng}
                      type="button"
                      className="segmented-item"
                      data-active={cameraPhysicsEngine === eng}
                      onClick={() => void setCameraSimOptions({ physicsEngine: eng })}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="ui-btn"
                  onClick={() => setCamColormap(camColormap === "inferno" ? "gray" : "inferno")}
                >
                  {camColormap === "inferno" ? "灰度" : "伪彩"}
                </button>
                {cameraPreview.png_url && (
                  <a
                    href={`${apiBaseUrl}${cameraPreview.png_url}`}
                    download={`camera_${cameraPreview.frame_id ?? "frame"}.png`}
                    className="ui-btn"
                    data-active="true"
                    style={{ textDecoration: "none" }}
                  >
                    导出 PNG
                  </a>
                )}
                <button type="button" className="ui-btn" onClick={() => void resampleCameraFrame()}>
                  重采样
                </button>
              </>
            }
          >
            <div className="tabular" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: -4 }}>
              {cameraPreview.sensor.sensor_width_mm}×{cameraPreview.sensor.sensor_height_mm} mm ({cameraPreview.sensor.sensor_res_x}×
              {cameraPreview.sensor.sensor_res_y} px · {cameraPreview.sensor.effective_pitch_um} μm) · WOI{" "}
              {cameraPreview.sensor.fov_x_mm.toFixed(4)}×{cameraPreview.sensor.fov_y_mm.toFixed(4)} mm ·{" "}
              <strong style={{ color: cameraPreview.sensor.is_native_pixel_grid ? "var(--ok)" : "var(--warn)" }}>
                {cameraPreview.sensor.grid_nx}×{cameraPreview.sensor.grid_ny} px (
                {cameraPreview.sensor.is_native_pixel_grid
                  ? "1:1 原生"
                  : `${cameraPreview.woi?.downsample ?? cameraDownsample}× · ${cameraPreview.sensor.cell_pitch_um} μm`}
                )
              </strong>
            </div>

            {/* Modal Body: Left Overview+WOI+Downsample | Right Detail View + Slice */}
            <div style={{ display: "flex", gap: 16, alignItems: "flex-start" }}>
              {/* Left Column */}
              <div style={{ width: 224, flexShrink: 0, display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-secondary)" }}>
                  全靶面缩略图 (拖拽框选 WOI)
                </div>
                {cameraPreview.overview_adu ? (
                  <OverviewWoiCanvas
                    overview={cameraPreview.overview_adu}
                    maxAdu={cameraPreview.sensor.max_adu}
                    colormap={camColormap}
                    sensorW={cameraPreview.sensor.sensor_width_mm}
                    sensorH={cameraPreview.sensor.sensor_height_mm}
                    woiRectMm={cameraWoiRectMm}
                    displaySize={220}
                    onCommitWoi={(rect) => {
                      setModalZoom(1);
                      setModalPan({ x: 0.5, y: 0.5 });
                      void setCameraSimOptions({ viewMode: "woi", woiRectMm: rect });
                    }}
                  />
                ) : (
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>无缩略图</div>
                )}

                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
                  <button
                    type="button"
                    className="ui-btn"
                    style={{ fontSize: 10.5 }}
                    onClick={() => {
                      const autoDs = Math.max(1, Math.ceil(Math.max(cameraPreview.sensor!.sensor_res_x, cameraPreview.sensor!.sensor_res_y) / 96));
                      setModalZoom(1);
                      setModalPan({ x: 0.5, y: 0.5 });
                      void setCameraSimOptions({ viewMode: "woi", woiRectMm: null, downsample: autoDs });
                    }}
                  >
                    全靶面
                  </button>
                  <button
                    type="button"
                    className="ui-btn"
                    style={{ fontSize: 10.5 }}
                    onClick={() => {
                      const s = cameraPreview.sensor!;
                      const hw = s.sensor_width_mm * 0.25;
                      const hh = s.sensor_height_mm * 0.25;
                      setModalZoom(1);
                      setModalPan({ x: 0.5, y: 0.5 });
                      void setCameraSimOptions({ viewMode: "woi", woiRectMm: [-hw, -hh, hw, hh] });
                    }}
                  >
                    中心 1/4
                  </button>
                  <button
                    type="button"
                    className="ui-btn"
                    data-active="true"
                    style={{ fontSize: 10.5 }}
                    onClick={() => {
                      const s = cameraPreview.sensor!;
                      const t = cameraPreview.truth!;
                      const halfMm = 128 * s.effective_pitch_um * 1e-3;
                      setModalZoom(1);
                      setModalPan({ x: 0.5, y: 0.5 });
                      void setCameraSimOptions({
                        viewMode: "woi",
                        woiRectMm: [t.cx_mm - halfMm, t.cy_mm - halfMm, t.cx_mm + halfMm, t.cy_mm + halfMm],
                        downsample: 1,
                      });
                    }}
                  >
                    256px (1:1)
                  </button>
                  <button
                    type="button"
                    className="ui-btn"
                    data-active="true"
                    style={{ fontSize: 10.5 }}
                    onClick={() => {
                      const s = cameraPreview.sensor!;
                      const t = cameraPreview.truth!;
                      const halfMm = 32 * s.effective_pitch_um * 1e-3;
                      setModalZoom(1);
                      setModalPan({ x: 0.5, y: 0.5 });
                      void setCameraSimOptions({
                        viewMode: "woi",
                        woiRectMm: [t.cx_mm - halfMm, t.cy_mm - halfMm, t.cx_mm + halfMm, t.cy_mm + halfMm],
                        downsample: 1,
                      });
                    }}
                  >
                    64px (1:1)
                  </button>
                </div>

                {/* Downsample Stride Slider */}
                <div className="pm-card tabular" style={{ fontSize: 11, gap: 4 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600, color: "var(--text)" }}>
                    <span>降采样</span>
                    <span style={{ color: cameraDownsample === 1 ? "var(--ok)" : "var(--accent-text)" }}>
                      {cameraDownsample === 1 ? "1× (1:1)" : `${cameraDownsample}×`}
                    </span>
                  </div>
                  <input
                    aria-label="像素降采样滑块"
                    type="range"
                    min={1}
                    max={woiWorkload.maxDs}
                    step={1}
                    value={cameraDownsample}
                    onChange={(e) => {
                      const ds = parseInt(e.target.value, 10);
                      void setCameraSimOptions({ viewMode: "woi", downsample: ds });
                    }}
                    style={{ width: "100%" }}
                  />
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "var(--text-muted)" }}>
                    <span>1×</span>
                    <span>{woiWorkload.nx}×{woiWorkload.ny} px</span>
                    <span>{woiWorkload.maxDs}×</span>
                  </div>
                  {cameraPreview.woi && (
                    <div style={{ fontSize: 10, color: "var(--text-secondary)" }}>
                      X:[{cameraPreview.woi.px0}:{cameraPreview.woi.px1}] · Y:[{cameraPreview.woi.py0}:{cameraPreview.woi.py1}]
                    </div>
                  )}
                </div>
              </div>

              {/* Center Column */}
              <div style={{ display: "flex", flexDirection: "column", gap: 6, width: 340, flexShrink: 0, alignItems: "center" }}>
                {cameraWorkloadPending && (
                  <div
                    className="tabular"
                    style={{
                      width: "100%",
                      padding: "7px 9px",
                      borderRadius: 6,
                      border: "1px solid var(--warn-border)",
                      background: "var(--warn-soft)",
                      fontSize: 11,
                      color: "var(--warn)",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 8,
                    }}
                  >
                    <span>
                      高分帧 <strong>{woiWorkload.nx}×{woiWorkload.ny}</strong> ({woiWorkload.mp.toFixed(2)} MP)
                    </span>
                    <button
                      type="button"
                      onClick={() => void setCameraSimOptions({ viewMode: "woi", forceRun: true })}
                      style={{
                        padding: "4px 9px",
                        borderRadius: 4,
                        border: "none",
                        background: "#d97706",
                        color: "#ffffff",
                        fontWeight: 700,
                        fontSize: 11,
                        cursor: "pointer",
                        flexShrink: 0,
                      }}
                    >
                      生成
                    </button>
                  </div>
                )}

                <div style={{ display: "flex", width: "100%", justifyContent: "space-between", alignItems: "center", fontSize: 11 }}>
                  <div className="segmented segmented-stage">
                    {[1, 2, 4, 8].map((z) => (
                      <button
                        key={z}
                        type="button"
                        className="segmented-item tabular"
                        data-active={modalZoom === z}
                        style={{ height: 20, padding: "0 6px", fontSize: 10.5 }}
                        onClick={() => {
                          setModalZoom(z);
                          if (z === 1) setModalPan({ x: 0.5, y: 0.5 });
                        }}
                      >
                        {z}×
                      </button>
                    ))}
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10.5, color: "var(--text-secondary)", cursor: "pointer" }}>
                    <input type="checkbox" checked={showPixelGrid} onChange={(e) => setShowPixelGrid(e.target.checked)} />
                    <span>像元格线</span>
                  </label>
                </div>

                <SensorAduCanvas
                  image={cameraPreview.image_adu}
                  rawFrame={cameraRawFrame}
                  maxAdu={cameraPreview.sensor.max_adu}
                  colormap={camColormap}
                  displaySize={336}
                  zoom={modalZoom}
                  pan={modalPan}
                  onPanChange={setModalPan}
                  showGrid={showPixelGrid}
                  showCrosshair
                  onHoverPixel={setHoverPixel}
                />
                <div className="tabular" style={{ fontSize: 11, color: "var(--text-secondary)", minHeight: 18, width: "100%" }}>
                  {hoverPixel ? (
                    (() => {
                      const s = cameraPreview.sensor!;
                      const w = cameraPreview.woi;
                      const cellMm = s.cell_pitch_um * 1e-3;
                      const cellYMm = (s.cell_pitch_y_um ?? s.cell_pitch_um) * 1e-3;
                      const xMm = w
                        ? w.x0_mm + (hoverPixel.c + 0.5) * cellMm
                        : cameraPreview.slice_x!.coords_mm[hoverPixel.c] ?? 0;
                      const yMm = w
                        ? w.y0_mm + (hoverPixel.r + 0.5) * cellYMm
                        : cameraPreview.slice_x!.coords_y_mm?.[hoverPixel.r] ?? 0;
                      return (
                        <span>
                          [{hoverPixel.r}, {hoverPixel.c}] · ({xMm.toFixed(4)}, {yMm.toFixed(4)}) mm ·{" "}
                          <strong style={{ color: "var(--text)" }}>ADU {hoverPixel.adu}</strong>
                          {hoverPixel.adu >= s.max_adu && (
                            <span style={{ color: "#06b6d4", fontWeight: 700 }}> [饱和]</span>
                          )}
                        </span>
                      );
                    })()
                  ) : (
                    <span style={{ color: "var(--text-muted)" }}>
                      {modalZoom > 1 ? "拖拽平移 · 悬停读数" : "悬停读取坐标与 ADU"}
                    </span>
                  )}
                </div>
              </div>

              {/* Right Column */}
              <div style={{ flex: 1, minWidth: 260, display: "flex", flexDirection: "column", gap: 10 }}>
                {(() => {
                  const sl = cameraPreview.slice_x!;
                  const subAdu = sl.adu;
                  const subIdeal = sl.ideal_unclipped_adu;
                  const subCoords = sl.coords_mm;
                  const cropN = subAdu.length;
                  const maxY = Math.max(cameraPreview.sensor!.max_adu * 1.05, ...subIdeal);
                  const SW = 300;
                  const SH = 186;
                  const toSx = (i: number) => 10 + (i / Math.max(1, cropN - 1)) * (SW - 20);
                  const toSy = (v: number) => SH - 22 - (Math.min(v, maxY) / Math.max(maxY, 1)) * (SH - 38);
                  const aduPts = subAdu.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                  const idealPts = subIdeal.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                  const satY = toSy(cameraPreview.sensor!.max_adu);
                  return (
                    <svg width={SW} height={SH} style={{ background: "var(--surface-subtle)", border: "1px solid var(--border-strong)", borderRadius: 6 }}>
                      <line x1={10} y1={satY} x2={SW - 10} y2={satY} stroke="#06b6d4" strokeDasharray="4 2" strokeWidth={1.2} />
                      <polyline fill="none" stroke="var(--text-muted)" strokeDasharray="3 2" strokeWidth={1.4} points={idealPts} />
                      <polyline fill="none" stroke="var(--accent)" strokeWidth={2} points={aduPts} />
                      <text x={12} y={14} fontSize={10} fontWeight={600} fill="var(--text-secondary)">
                        X 剖面 (饱和 {cameraPreview.sensor!.max_adu})
                      </text>
                      <text x={12} y={SH - 6} fontSize={9.5} fill="var(--text-muted)">
                        {(subCoords[0] ?? 0).toFixed(3)} mm
                      </text>
                      <text x={SW - 12} y={SH - 6} textAnchor="end" fontSize={9.5} fill="var(--text-muted)">
                        {(subCoords[subCoords.length - 1] ?? 0).toFixed(3)} mm
                      </text>
                    </svg>
                  );
                })()}

                <div className="pm-card tabular" style={{ fontSize: 11.5, lineHeight: 1.6, color: "var(--text-secondary)", gap: 4 }}>
                  <div>
                    <strong style={{ color: "var(--text)" }}>光斑：</strong>({cameraPreview.truth.cx_mm.toFixed(4)}, {cameraPreview.truth.cy_mm.toFixed(4)}) mm · w=
                    {cameraPreview.truth.wx_mm.toFixed(4)}×{cameraPreview.truth.wy_mm.toFixed(4)} mm ·{" "}
                    <strong style={{ color: "var(--text)" }}>{cameraPreview.truth.spot_diameter_px} px</strong>
                  </div>
                  <div>
                    <strong style={{ color: "var(--text)" }}>ADU 测得：</strong>({cameraPreview.measured.cx_mm.toFixed(4)}, {cameraPreview.measured.cy_mm.toFixed(4)}) mm · w=
                    {cameraPreview.measured.wx_mm.toFixed(4)} mm · Δ{cameraPreview.measured.centroid_err_mm.toFixed(4)} mm
                  </div>
                  <div>
                    <strong style={{ color: "var(--text)" }}>信号：</strong>{cameraPreview.measured.peak_adu}/{cameraPreview.sensor.max_adu} ADU · SNR{" "}
                    {cameraPreview.measured.snr_db.toFixed(1)} dB
                    {cameraPreview.measured.measured_power_mw !== undefined && (
                      <>
                        {" "}
                        · <strong style={{ color: "var(--text)" }}>{cameraPreview.measured.measured_power_mw.toFixed(2)} mW</strong>
                        {cameraPreview.measured.peak_electrons !== undefined &&
                          ` (${cameraPreview.measured.peak_electrons.toFixed(0)} e⁻)`}
                      </>
                    )}
                    {cameraPreview.truth.off_sensor && (
                      <span style={{ color: "var(--danger)", fontWeight: 700, marginLeft: 6 }}>脱靶</span>
                    )}
                    {cameraPreview.measured.is_saturated && (
                      <span style={{ color: "#06b6d4", fontWeight: 700, marginLeft: 6 }}>
                        饱和 {cameraPreview.measured.saturated_pixels} px
                      </span>
                    )}
                    {cameraPreview.measured.under_sampled && (
                      <span style={{ color: "var(--danger)", fontWeight: 700, marginLeft: 6 }}>欠采样</span>
                    )}
                  </div>
                  {cameraPreview.warnings && cameraPreview.warnings.length > 0 && (
                    <div style={{ color: "var(--warn)", fontSize: 10.5 }}>{cameraPreview.warnings[0]}</div>
                  )}
                  {cameraPreview.stokes && <DetectorStokesReadout stokes={cameraPreview.stokes} />}
                </div>
              </div>
            </div>
          </ModalDialog>
        )}
    </>
  );
};
