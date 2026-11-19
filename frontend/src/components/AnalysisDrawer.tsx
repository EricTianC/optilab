import React, { useEffect, useMemo, useRef, useState } from "react";
import type { CameraPreviewDTO, CameraRawFrame } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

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
    <div style={{ marginTop: 6, paddingTop: 5, borderTop: "1px solid #e2e8f0", fontSize: 11, color: "#334155" }}>
      <div>
        <strong>Jones 积分 Stokes</strong> · S₀ = {s0.toPrecision(4)} · S₁/S₀ = {relative(s1)} ·{" "}
        S₂/S₀ = {relative(s2)} · S₃/S₀ = {relative(s3)} · 偏振度 {s0 > 0 ? stokesPercent.format(degree_of_polarization) : "—"}
      </div>
      <div style={{ fontSize: 10.5, color: "#64748b" }}>
        S₀ 以源功率归一化（相机衰减与读出前）。探测器横向基：e₁ 为局部 +Y，e₂ 与 e₁ 和探测面前向组成右手系；
        S₁ 为两轴强度之差，S₃ = +2 Im ∫ E₁*E₂。
      </div>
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
      return <div style={{ fontSize: 12, color: "#64748b", padding: 12 }}>暂无光束采样数据</div>;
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
            style={{
              position: "absolute",
              top: 2,
              left: 60,
              display: "flex",
              gap: 10,
              fontSize: 10.5,
              pointerEvents: "none",
              zIndex: 2,
            }}
          >
            <span style={{ color: "#15803d", fontWeight: 600, background: "rgba(255,255,255,0.88)", padding: "0 4px", borderRadius: 3 }}>
              极小 w_min={extrema.minVal.toFixed(4)} mm @ z={extrema.minSample.z_mm.toFixed(1)}
            </span>
            <span style={{ color: "#b45309", fontWeight: 600, background: "rgba(255,255,255,0.88)", padding: "0 4px", borderRadius: 3 }}>
              极大 w_max={extrema.maxVal.toFixed(4)} mm @ z={extrema.maxSample.z_mm.toFixed(1)}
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
          <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="#ffffff" stroke="#cbd5e1" />
          <text x={padL - 6} y={padT + 8} textAnchor="end" fontSize={10} fill="#64748b">
            {wMax.toFixed(2)} mm
          </text>
          <text x={padL - 6} y={H - padB} textAnchor="end" fontSize={10} fill="#64748b">
            0.00
          </text>
          {/* Component vertical markers */}
          {componentReports.map((r, rIdx) => {
            const cx = toX(r.z_mm);
            return (
              <g key={`${r.node_id}_${rIdx}`}>
                <line x1={cx} y1={padT} x2={cx} y2={H - padB} stroke="#cbd5e1" strokeDasharray="3 2" />
                <text x={cx} y={H - 8} textAnchor="middle" fontSize={10} fill="#334155">
                  {r.node_id} ({r.z_mm.toFixed(0)})
                </text>
              </g>
            );
          })}
          {branchLines.map((bl) => (
            <g key={bl.key}>
              <polyline fill="none" stroke="#dc2626" strokeWidth={2} points={bl.ptsX} />
              <polyline fill="none" stroke="#2563eb" strokeWidth={1.5} strokeDasharray="4 2" points={bl.ptsY} />
            </g>
          ))}
          {extrema && (
            <>
              <circle
                cx={toX(extrema.minSample.z_mm)}
                cy={toY(extrema.minVal)}
                r={3.5}
                fill="#16a34a"
                stroke="#ffffff"
                strokeWidth={1.2}
              />
              <circle
                cx={toX(extrema.maxSample.z_mm)}
                cy={toY(extrema.maxVal)}
                r={3.5}
                fill="#d97706"
                stroke="#ffffff"
                strokeWidth={1.2}
              />
            </>
          )}

          {/* Interactive hover crosshair */}
          {hovered && (
            <g pointerEvents="none">
              <line x1={hoverX} y1={padT} x2={hoverX} y2={H - padB} stroke="#475569" strokeWidth={1} strokeDasharray="3 2" />
              <circle cx={hoverX} cy={toY(hovered.wx_mm)} r={3.8} fill="#dc2626" stroke="#ffffff" strokeWidth={1.2} />
              <circle cx={hoverX} cy={toY(hovered.wy_mm)} r={3.2} fill="#2563eb" stroke="#ffffff" strokeWidth={1.2} />
            </g>
          )}

          <text x={W - padR - 8} y={padT + 14} textAnchor="end" fontSize={10} fill="#dc2626">
            — wx(z) 子午
          </text>
          <text x={W - padR - 8} y={padT + 28} textAnchor="end" fontSize={10} fill="#2563eb">
            -- wy(z) 弧矢
          </text>
        </svg>

        {/* Hover readout tooltip */}
        {hovered && (
          <div
            style={{
              position: "absolute",
              top: 22,
              ...(hoverX > W * 0.55 ? { left: "10%" } : { right: "9%" }),
              padding: "4px 8px",
              borderRadius: 4,
              background: "rgba(15, 23, 42, 0.9)",
              color: "#f8fafc",
              fontSize: 10.5,
              lineHeight: 1.45,
              pointerEvents: "none",
              boxShadow: "0 4px 10px rgba(15, 23, 42, 0.18)",
              zIndex: 5,
              whiteSpace: "nowrap",
            }}
          >
            <div style={{ fontWeight: 700, color: "#93c5fd" }}>z = {hovered.z_mm.toFixed(2)} mm</div>
            <div>
              wx = {hovered.wx_mm.toFixed(4)} mm · wy = {hovered.wy_mm.toFixed(4)} mm
            </div>
            <div style={{ color: "#cbd5e1" }}>
              曲率 R = {hovered.rx_mm === null ? "∞" : `${hovered.rx_mm.toFixed(1)} mm`} · Gouy = {hovered.gouy_phase_rad.toFixed(3)} rad
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      <section
        style={{
        height: drawerOpen ? 156 : 32,
        flexShrink: 0,
        background: "#ffffff",
        borderTop: "1px solid #cbd5e1",
        display: "flex",
        flexDirection: "column",
        transition: "height 120ms ease",
      }}
    >
      {/* Drawer Header / Tabs */}
      <div
        style={{
          height: 32,
          padding: "0 12px",
          background: "#f8fafc",
          borderBottom: drawerOpen ? "1px solid #e2e8f0" : "none",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexShrink: 0,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          {(
            [
              ["profile", "光束包络剖面 w(z)"],
              ["table", "元件端口光束表"],
              ["bom", "台面 BOM 孔位表"],
              ["tolerance", "公差灵敏度"],
              ["camera", "相机成像"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setAnalysisTab(id)}
              style={{
                padding: "4px 10px",
                borderRadius: 4,
                border: analysisTab === id && drawerOpen ? "1px solid #cbd5e1" : "1px solid transparent",
                background: analysisTab === id && drawerOpen ? "#ffffff" : "transparent",
                color: analysisTab === id && drawerOpen ? "#0f172a" : "#64748b",
                fontWeight: analysisTab === id && drawerOpen ? 600 : 500,
                fontSize: 11.5,
                cursor: "pointer",
              }}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          onClick={() => setDrawerOpen(!drawerOpen)}
          style={{
            padding: "2px 8px",
            borderRadius: 4,
            border: "1px solid #cbd5e1",
            background: "#ffffff",
            color: "#475569",
            fontSize: 11,
            cursor: "pointer",
          }}
        >
          {drawerOpen ? "收起面板 ▾" : "展开分析 ▴"}
        </button>
      </div>

      {/* Drawer Content */}
      {drawerOpen && (
        <div style={{ flex: 1, overflowY: "auto", padding: "8px 14px", background: "#ffffff" }}>
          {analysisTab === "profile" && renderBeamProfileSvg()}

          {analysisTab === "table" && (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11.5 }}>
              <thead>
                <tr style={{ background: "#f8fafc", color: "#475569", textAlign: "left" }}>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>元件</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>位置 z (mm)</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>wx × wy (mm)</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>出射束腰 w₀ (mm)</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>下游焦距位置 (mm)</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>光功率 (mW)</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>透过率</th>
                </tr>
              </thead>
              <tbody>
                {componentReports.map((r) => (
                  <tr key={r.node_id} style={{ borderBottom: "1px solid #f1f5f9" }}>
                    <td style={{ padding: "5px 8px", fontWeight: 600 }}>{r.node_id}</td>
                    <td style={{ padding: "5px 8px" }}>{r.z_mm.toFixed(2)}</td>
                    <td style={{ padding: "5px 8px" }}>
                      {r.after.wx_mm.toFixed(4)} × {r.after.wy_mm.toFixed(4)}
                    </td>
                    <td style={{ padding: "5px 8px" }}>{r.after.waist_x_mm.toFixed(4)}</td>
                    <td style={{ padding: "5px 8px" }}>{r.after.waist_offset_x_mm.toFixed(2)}</td>
                    <td style={{ padding: "5px 8px" }}>{(r.after.power_mw ?? 10 * r.after.power_transmission).toFixed(3)}</td>
                    <td style={{ padding: "5px 8px" }}>{(r.after.power_transmission * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {analysisTab === "bom" && (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11.5 }}>
              <thead>
                <tr style={{ background: "#f8fafc", color: "#475569", textAlign: "left" }}>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>元件 ID</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>类型</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>绝对坐标 (X, Y, Z mm)</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>航向角 RZ</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>最近螺孔索引</th>
                  <th style={{ padding: "5px 8px", borderBottom: "1px solid #e2e8f0" }}>孔位偏差 (ΔX, ΔY)</th>
                </tr>
              </thead>
              <tbody>
                {bomItems.map((b) => (
                  <tr key={b.id} style={{ borderBottom: "1px solid #f1f5f9" }}>
                    <td style={{ padding: "5px 8px", fontWeight: 600 }}>{b.id}</td>
                    <td style={{ padding: "5px 8px" }}>{b.kind}</td>
                    <td style={{ padding: "5px 8px" }}>
                      ({b.x_mm.toFixed(2)}, {b.y_mm.toFixed(2)}, {b.z_mm.toFixed(1)})
                    </td>
                    <td style={{ padding: "5px 8px" }}>{b.rz_deg.toFixed(2)}°</td>
                    <td style={{ padding: "5px 8px" }}>
                      Hole [{b.nearest_hole_index[0]}, {b.nearest_hole_index[1]}] ({b.nearest_hole_mm[0]}, {b.nearest_hole_mm[1]})
                    </td>
                    <td style={{ padding: "5px 8px" }}>
                      ({b.hole_offset_mm[0].toFixed(2)}, {b.hole_offset_mm[1].toFixed(2)}) mm
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {analysisTab === "tolerance" && (
            !toleranceReport || !toleranceReport.has_beam ? (
              <div style={{ fontSize: 12, color: "#64748b", padding: 12 }}>暂无有效光路公差数据</div>
            ) : (
              <div style={{ display: "flex", gap: 18, alignItems: "flex-start" }}>
                {/* Left: Tornado Sensitivity Ranking */}
                <div style={{ flex: 1, minWidth: 260 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                    <span style={{ fontSize: 11.5, fontWeight: 700, color: "#0f172a" }}>
                      敏感度排序 (Tornado · 1σ 影响)
                    </span>
                    <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 11, color: "#475569", cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={showToleranceBand}
                        onChange={(e) => setShowToleranceBand(e.target.checked)}
                      />
                      <span>2D 叠加 3σ 包络</span>
                    </label>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    {toleranceReport.tornado_ranking.slice(0, 5).map((item, idx) => (
                      <div
                        key={item.node_id}
                        onClick={() => selectNode(item.node_id)}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 8,
                          fontSize: 11,
                          cursor: "pointer",
                        }}
                      >
                        <span style={{ width: 64, fontWeight: 600, color: idx === 0 ? "#b91c1c" : "#334155" }}>
                          {item.node_id}
                        </span>
                        <div style={{ flex: 1, height: 12, background: "#f1f5f9", borderRadius: 3, overflow: "hidden" }}>
                          <div
                            style={{
                              width: `${Math.max(4, item.relative_score * 100)}%`,
                              height: "100%",
                              background: idx === 0 ? "#dc2626" : "#2563eb",
                            }}
                          />
                        </div>
                        <span style={{ width: 78, textAlign: "right", color: "#475569" }}>
                          {item.total_sensitivity_mm.toFixed(4)} mm
                        </span>
                      </div>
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
                        <svg width={S} height={S} style={{ background: "#f8fafc", border: "1px solid #cbd5e1", borderRadius: 4, flexShrink: 0 }}>
                          <line x1={0} y1={c} x2={S} y2={c} stroke="#e2e8f0" />
                          <line x1={c} y1={0} x2={c} y2={S} stroke="#e2e8f0" />
                          <circle cx={c} cy={c} r={apRpx} fill="none" stroke="#16a34a" strokeDasharray="3 2" strokeWidth={1.2} />
                          <circle cx={c} cy={c} r={rmsRpx} fill="none" stroke="#d97706" strokeWidth={1.2} />
                          {mc.spots.slice(0, 100).map((sp, k) => (
                            <circle
                              key={k}
                              cx={c + sp.x_mm * sc}
                              cy={c - sp.y_mm * sc}
                              r={1.6}
                              fill="#2563eb"
                              fillOpacity={0.55}
                            />
                          ))}
                          {toleranceReport.deterministic_bias && (
                            <circle
                              cx={c + toleranceReport.deterministic_bias.target_cx_mm * sc}
                              cy={c - toleranceReport.deterministic_bias.target_cy_mm * sc}
                              r={2.8}
                              fill="#dc2626"
                            />
                          )}
                        </svg>
                      );
                    })()}
                    <div style={{ fontSize: 11, lineHeight: 1.55, color: "#334155" }}>
                      <div style={{ fontWeight: 700, color: "#0f172a" }}>
                        靶面落点分布 ({toleranceReport.target_node_id}, N={toleranceReport.monte_carlo.num_trials})
                      </div>
                      <div>质心 RMS 漂移: <strong>{toleranceReport.monte_carlo.centroid_rms_mm.toFixed(4)} mm</strong></div>
                      <div>95% 偏移半径: {toleranceReport.monte_carlo.p95_offset_mm.toFixed(4)} mm</div>
                      <div>
                        平均光斑 w: {toleranceReport.monte_carlo.spot_radius_mean_mm.toFixed(4)} ± {toleranceReport.monte_carlo.spot_radius_std_mm.toFixed(4)} mm
                      </div>
                      <div style={{ color: toleranceReport.monte_carlo.within_aperture_rate >= 0.95 ? "#15803d" : "#b91c1c", fontWeight: 600 }}>
                        通光良率: {(toleranceReport.monte_carlo.within_aperture_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )
          )}

          {analysisTab === "camera" && (
            !cameraPreview || !cameraPreview.has_beam || (!cameraPreview.overview_adu && !cameraPreview.image_adu && !cameraRawFrame) || !cameraPreview.sensor || !cameraPreview.truth || !cameraPreview.measured || !cameraPreview.slice_x ? (
              <div style={{ fontSize: 12, color: "#64748b", padding: 12 }}>暂无到达探测器的有效光束</div>
            ) : (
              <div style={{ display: "flex", gap: 14, alignItems: "center" }}>
                <div title="点击打开 WOI 选区与等像素放大视图" style={{ position: "relative" }}>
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
                    <svg width={SW} height={SH} style={{ background: "#f8fafc", border: "1px solid #cbd5e1", borderRadius: 4, flexShrink: 0 }}>
                      <line x1={6} y1={satY} x2={SW - 6} y2={satY} stroke="#06b6d4" strokeDasharray="3 2" strokeWidth={1} />
                      <polyline fill="none" stroke="#94a3b8" strokeDasharray="3 2" strokeWidth={1.2} points={idealPts} />
                      <polyline fill="none" stroke="#2563eb" strokeWidth={1.6} points={aduPts} />
                      <text x={8} y={12} fontSize={9.5} fill="#475569">
                        X 剖面 (饱和={cameraPreview.sensor!.max_adu} ADU)
                      </text>
                      <text x={SW - 8} y={SH - 3} textAnchor="end" fontSize={9} fill="#64748b">
                        WOI {cameraPreview.sensor!.fov_x_mm.toFixed(2)}×{cameraPreview.sensor!.fov_y_mm.toFixed(2)} mm
                      </text>
                    </svg>
                  );
                })()}

                {/* Camera Sensor Diagnostics & View Controls */}
                <div style={{ flex: 1, fontSize: 11, lineHeight: 1.5, color: "#334155", minWidth: 260 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 4, flexWrap: "wrap" }}>
                    <select
                      aria-label="探测截面"
                      value={cameraTargetNodeId ?? ""}
                      onChange={(e) =>
                        void setCameraSimOptions({ targetNodeId: e.target.value ? e.target.value : null })
                      }
                      style={{
                        padding: "1px 5px",
                        borderRadius: 4,
                        border: "1px solid #cbd5e1",
                        background: "#ffffff",
                        color: "#0f172a",
                        fontWeight: 600,
                        fontSize: 10.5,
                      }}
                    >
                      <option value="">自动 ({cameraPreview.target_node_id})</option>
                      {probeTargets.map((t) => (
                        <option key={t.id} value={t.id}>
                          截面: {t.id} ({t.kind})
                        </option>
                      ))}
                    </select>
                    <div style={{ display: "inline-flex", border: "1px solid #cbd5e1", borderRadius: 4, overflow: "hidden" }}>
                      {(
                        [
                          ["gaussian", "高斯"],
                          ["diffraction", "衍射(Tier-3)"],
                        ] as const
                      ).map(([eng, label]) => (
                        <button
                          key={eng}
                          onClick={() => void setCameraSimOptions({ physicsEngine: eng })}
                          style={{
                            padding: "1px 7px",
                            border: "none",
                            background: cameraPhysicsEngine === eng ? "#0f172a" : "#ffffff",
                            color: cameraPhysicsEngine === eng ? "#ffffff" : "#475569",
                            fontSize: 10.5,
                            fontWeight: cameraPhysicsEngine === eng ? 600 : 400,
                            cursor: "pointer",
                          }}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                    {cameraSimLoading && <span style={{ fontSize: 10, color: "#64748b" }}>计算中...</span>}
                    <button
                      onClick={() => setShowCamZoomModal(true)}
                      style={{
                        padding: "1px 7px",
                        borderRadius: 4,
                        border: "1px solid #93c5fd",
                        background: "#eff6ff",
                        color: "#1d4ed8",
                        fontWeight: 600,
                        fontSize: 10.5,
                        cursor: "pointer",
                      }}
                    >
                      放大查看 / WOI
                    </button>
                    <button
                      onClick={() => void resampleCameraFrame()}
                      style={{
                        padding: "1px 7px",
                        borderRadius: 4,
                        border: "1px solid #cbd5e1",
                        background: "#f8fafc",
                        fontSize: 10.5,
                        cursor: "pointer",
                      }}
                    >
                      重采样
                    </button>
                    <button
                      onClick={() => setCamColormap(camColormap === "inferno" ? "gray" : "inferno")}
                      style={{
                        padding: "1px 7px",
                        borderRadius: 4,
                        border: "1px solid #cbd5e1",
                        background: "#f8fafc",
                        fontSize: 10.5,
                        cursor: "pointer",
                      }}
                    >
                      {camColormap === "inferno" ? "灰度" : "伪彩"}
                    </button>
                  </div>
                  <div>
                    峰值: <strong>{cameraPreview.measured.peak_adu}</strong> / {cameraPreview.sensor.max_adu} ADU · SNR{" "}
                    <strong>{cameraPreview.measured.snr_db.toFixed(1)} dB</strong>
                    {cameraPreview.measured.measured_power_mw !== undefined && (
                      <>
                        {" "}
                        · 测得功率 <strong>{cameraPreview.measured.measured_power_mw.toFixed(2)} mW</strong>
                      </>
                    )}
                    {cameraPreview.truth.off_sensor && (
                      <span style={{ color: "#dc2626", fontWeight: 700, marginLeft: 6 }}>光斑偏出靶面!</span>
                    )}
                    {cameraPreview.measured.is_saturated && (
                      <span style={{ color: "#0891b2", fontWeight: 700, marginLeft: 6 }}>
                        饱和截断 ({cameraPreview.measured.saturated_pixels} px)
                      </span>
                    )}
                    {cameraPreview.measured.under_sampled && (
                      <span style={{ color: "#dc2626", fontWeight: 700, marginLeft: 6 }}>
                        欠采样 ({cameraPreview.truth.spot_diameter_px} px)
                      </span>
                    )}
                  </div>
                  <div>
                    光斑中心: ({cameraPreview.truth.cx_mm.toFixed(3)}, {cameraPreview.truth.cy_mm.toFixed(3)}) mm · 真实 w ={" "}
                    {cameraPreview.truth.wx_mm.toFixed(4)} mm → <strong>二阶矩测得 {cameraPreview.measured.wx_mm.toFixed(4)} mm</strong>
                  </div>
                  <div>
                    物理像元 {cameraPreview.sensor.effective_pitch_um} μm · 视窗 {cameraPreview.sensor.grid_nx}×
                    {cameraPreview.sensor.grid_ny} (降采样 {cameraPreview.woi?.downsample ?? cameraDownsample}× ·{" "}
                    {cameraPreview.sensor.is_native_pixel_grid
                      ? "1:1 原生等像素"
                      : `每格 ${cameraPreview.sensor.cell_pitch_um} μm`}
                    ) · 光斑 {cameraPreview.truth.spot_diameter_px} px
                  </div>
                  {cameraPreview.stokes && <DetectorStokesReadout stokes={cameraPreview.stokes} />}
                </div>
              </div>
            )
          )}
        </div>
      )}
    </section>

      {/* Two-Tier WOI & Equal-Pixel Camera Magnifier Modal */}
      {showCamZoomModal &&
        cameraPreview &&
        cameraPreview.has_beam &&
        cameraPreview.sensor &&
        cameraPreview.truth &&
        cameraPreview.measured &&
        cameraPreview.slice_x && (
          <div
            style={{
              position: "fixed",
              inset: 0,
              background: "rgba(15, 23, 42, 0.45)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              zIndex: 60,
            }}
            onClick={() => setShowCamZoomModal(false)}
          >
            <div
              onClick={(e) => e.stopPropagation()}
              style={{
                width: 920,
                maxWidth: "96vw",
                maxHeight: "94vh",
                overflowY: "auto",
                background: "#ffffff",
                borderRadius: 8,
                border: "1px solid #cbd5e1",
                boxShadow: "0 20px 48px rgba(15, 23, 42, 0.22)",
                padding: 16,
                display: "flex",
                flexDirection: "column",
                gap: 12,
              }}
            >
              {/* Modal Header */}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <div>
                  <div style={{ fontSize: 14, fontWeight: 700, color: "#0f172a" }}>
                    {cameraPreview.is_camera ? "相机传感器 WOI 与等像素检查" : "光场截面 WOI 检查"} · {cameraPreview.target_node_id}
                  </div>
                  <div style={{ fontSize: 11, color: "#64748b" }}>
                    {cameraPreview.is_camera ? "物理芯片" : "通光截面"} {cameraPreview.sensor.sensor_width_mm}×
                    {cameraPreview.sensor.sensor_height_mm} mm ({cameraPreview.sensor.sensor_res_x}×
                    {cameraPreview.sensor.sensor_res_y} px · {cameraPreview.sensor.effective_pitch_um} μm) · WOI{" "}
                    {cameraPreview.sensor.fov_x_mm.toFixed(4)}×{cameraPreview.sensor.fov_y_mm.toFixed(4)} mm ·{" "}
                    <strong style={{ color: cameraPreview.sensor.is_native_pixel_grid ? "#16a34a" : "#d97706" }}>
                      {cameraPreview.sensor.grid_nx}×{cameraPreview.sensor.grid_ny} px (
                      {cameraPreview.sensor.is_native_pixel_grid
                        ? "1:1 原生等像素"
                        : `降采样 ${cameraPreview.woi?.downsample ?? cameraDownsample}× · ${cameraPreview.sensor.cell_pitch_um} μm`}
                      )
                    </strong>
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <select
                    aria-label="弹窗探测截面"
                    value={cameraTargetNodeId ?? ""}
                    onChange={(e) =>
                      void setCameraSimOptions({ targetNodeId: e.target.value ? e.target.value : null })
                    }
                    style={{ padding: "4px 6px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#ffffff", fontSize: 11.5 }}
                  >
                    <option value="">自动 ({cameraPreview.target_node_id})</option>
                    {probeTargets.map((t) => (
                      <option key={t.id} value={t.id}>
                        截面: {t.id}
                      </option>
                    ))}
                  </select>
                  <div style={{ display: "flex", border: "1px solid #cbd5e1", borderRadius: 4, overflow: "hidden" }}>
                    {(
                      [
                        ["gaussian", "高斯"],
                        ["diffraction", "衍射(Tier-3)"],
                      ] as const
                    ).map(([eng, label]) => (
                      <button
                        key={eng}
                        onClick={() => void setCameraSimOptions({ physicsEngine: eng })}
                        style={{
                          padding: "4px 9px",
                          border: "none",
                          background: cameraPhysicsEngine === eng ? "#0f172a" : "#ffffff",
                          color: cameraPhysicsEngine === eng ? "#ffffff" : "#334155",
                          fontSize: 11.5,
                          fontWeight: 600,
                          cursor: "pointer",
                        }}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <button
                    onClick={() => setCamColormap(camColormap === "inferno" ? "gray" : "inferno")}
                    style={{ padding: "4px 9px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#f8fafc", fontSize: 11.5, cursor: "pointer" }}
                  >
                    {camColormap === "inferno" ? "灰度" : "伪彩"}
                  </button>
                  {cameraPreview.png_url && (
                    <a
                      href={`${apiBaseUrl}${cameraPreview.png_url}`}
                      download={`camera_${cameraPreview.frame_id ?? "frame"}.png`}
                      style={{
                        padding: "4px 9px",
                        borderRadius: 4,
                        border: "1px solid #93c5fd",
                        background: "#eff6ff",
                        color: "#1d4ed8",
                        fontSize: 11.5,
                        fontWeight: 600,
                        textDecoration: "none",
                      }}
                    >
                      导出 PNG
                    </a>
                  )}
                  <button
                    onClick={() => void resampleCameraFrame()}
                    style={{ padding: "4px 9px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#f8fafc", fontSize: 11.5, cursor: "pointer" }}
                  >
                    重采样
                  </button>
                  <button
                    onClick={() => setShowCamZoomModal(false)}
                    style={{ padding: "4px 10px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#ffffff", fontSize: 11.5, fontWeight: 600, cursor: "pointer" }}
                  >
                    关闭
                  </button>
                </div>
              </div>

              {/* Modal Body: Left Overview+WOI+Downsample | Right Detail View + Slice */}
              <div style={{ display: "flex", gap: 16, alignItems: "flex-start" }}>
                {/* Left Column: Full-Sensor Overview + Drag-to-Select WOI + Downsample Slider */}
                <div style={{ width: 224, flexShrink: 0, display: "flex", flexDirection: "column", gap: 8 }}>
                  <div style={{ fontSize: 11.5, fontWeight: 700, color: "#0f172a" }}>
                    全靶面缩略图（拖拽框选 WOI）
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
                    <div style={{ fontSize: 11, color: "#94a3b8" }}>无缩略图</div>
                  )}

                  {/* Quick WOI Presets */}
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
                    <button
                      onClick={() => {
                        const autoDs = Math.max(1, Math.ceil(Math.max(cameraPreview.sensor!.sensor_res_x, cameraPreview.sensor!.sensor_res_y) / 96));
                        setModalZoom(1);
                        setModalPan({ x: 0.5, y: 0.5 });
                        void setCameraSimOptions({ viewMode: "woi", woiRectMm: null, downsample: autoDs });
                      }}
                      style={{ padding: "3px 6px", fontSize: 10.5, borderRadius: 4, border: "1px solid #cbd5e1", background: "#f8fafc", cursor: "pointer" }}
                    >
                      全靶面概览
                    </button>
                    <button
                      onClick={() => {
                        const s = cameraPreview.sensor!;
                        const hw = s.sensor_width_mm * 0.25;
                        const hh = s.sensor_height_mm * 0.25;
                        setModalZoom(1);
                        setModalPan({ x: 0.5, y: 0.5 });
                        void setCameraSimOptions({ viewMode: "woi", woiRectMm: [-hw, -hh, hw, hh] });
                      }}
                      style={{ padding: "3px 6px", fontSize: 10.5, borderRadius: 4, border: "1px solid #cbd5e1", background: "#f8fafc", cursor: "pointer" }}
                    >
                      中心 1/4
                    </button>
                    <button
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
                      style={{ padding: "3px 6px", fontSize: 10.5, borderRadius: 4, border: "1px solid #93c5fd", background: "#eff6ff", color: "#1d4ed8", fontWeight: 600, cursor: "pointer" }}
                    >
                      光斑 256px (1:1)
                    </button>
                    <button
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
                      style={{ padding: "3px 6px", fontSize: 10.5, borderRadius: 4, border: "1px solid #93c5fd", background: "#eff6ff", color: "#1d4ed8", fontWeight: 600, cursor: "pointer" }}
                    >
                      光斑 64px (1:1)
                    </button>
                  </div>

                  {/* Downsample Stride Slider */}
                  <div style={{ padding: 8, borderRadius: 6, background: "#f8fafc", border: "1px solid #e2e8f0", fontSize: 11 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600, color: "#0f172a", marginBottom: 4 }}>
                      <span>像素降采样步长</span>
                      <span style={{ color: cameraDownsample === 1 ? "#16a34a" : "#2563eb" }}>
                        {cameraDownsample === 1 ? "1× (等像素 1:1)" : `${cameraDownsample}×`}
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
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#64748b", marginTop: 2 }}>
                      <span>1× (最精细)</span>
                      <span>目标 {woiWorkload.nx}×{woiWorkload.ny} px</span>
                      <span>{woiWorkload.maxDs}×</span>
                    </div>
                    {cameraPreview.woi && (
                      <div style={{ fontSize: 10, color: "#475569", marginTop: 4 }}>
                        原像素坐标 X:[{cameraPreview.woi.px0}:{cameraPreview.woi.px1}] · Y:[{cameraPreview.woi.py0}:
                        {cameraPreview.woi.py1}]
                      </div>
                    )}
                  </div>
                </div>

                {/* Center Column: Active WOI Canvas + Zoom/Pan + Pixel Hover */}
                <div style={{ display: "flex", flexDirection: "column", gap: 6, width: 340, flexShrink: 0, alignItems: "center" }}>
                  {cameraWorkloadPending && (
                    <div
                      style={{
                        width: "100%",
                        padding: "8px 10px",
                        borderRadius: 6,
                        border: "1px solid #f59e0b",
                        background: "#fffbeb",
                        fontSize: 11,
                        color: "#92400e",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                      }}
                    >
                      <span>
                        待计算高分帧：<strong>{woiWorkload.nx}×{woiWorkload.ny}</strong> ({woiWorkload.mp.toFixed(2)} MP，预计 ~
                        {woiWorkload.estSec.toFixed(1)}s)
                      </span>
                      <button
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
                        生成高分帧
                      </button>
                    </div>
                  )}

                  <div style={{ display: "flex", width: "100%", justifyContent: "space-between", alignItems: "center", fontSize: 11 }}>
                    <div style={{ display: "flex", gap: 3, alignItems: "center" }}>
                      <span style={{ color: "#64748b" }}>视窗缩放:</span>
                      {[1, 2, 4, 8].map((z) => (
                        <button
                          key={z}
                          onClick={() => {
                            setModalZoom(z);
                            if (z === 1) setModalPan({ x: 0.5, y: 0.5 });
                          }}
                          style={{
                            padding: "1px 6px",
                            borderRadius: 3,
                            border: "1px solid #cbd5e1",
                            background: modalZoom === z ? "#0f172a" : "#ffffff",
                            color: modalZoom === z ? "#ffffff" : "#334155",
                            fontSize: 10.5,
                            cursor: "pointer",
                          }}
                        >
                          {z}×
                        </button>
                      ))}
                    </div>
                    <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10.5, color: "#475569", cursor: "pointer" }}>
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
                  <div style={{ fontSize: 11, color: "#334155", minHeight: 18, width: "100%" }}>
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
                            <strong>ADU = {hoverPixel.adu}</strong>
                            {hoverPixel.adu >= s.max_adu && (
                              <span style={{ color: "#0891b2", fontWeight: 700 }}> [饱和]</span>
                            )}
                          </span>
                        );
                      })()
                    ) : (
                      <span style={{ color: "#94a3b8" }}>
                        {modalZoom > 1 ? "拖拽平移视窗 · 悬停读取单像素 ADU" : "悬停查看靶面物理坐标 (mm) 与 ADU（青色=饱和）"}
                      </span>
                    )}
                  </div>
                </div>

                {/* Right Column: 1D Slice & Diagnostics */}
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
                      <svg width={SW} height={SH} style={{ background: "#f8fafc", border: "1px solid #cbd5e1", borderRadius: 4 }}>
                        <line x1={10} y1={satY} x2={SW - 10} y2={satY} stroke="#06b6d4" strokeDasharray="4 2" strokeWidth={1.2} />
                        <polyline fill="none" stroke="#94a3b8" strokeDasharray="3 2" strokeWidth={1.4} points={idealPts} />
                        <polyline fill="none" stroke="#2563eb" strokeWidth={2} points={aduPts} />
                        <text x={12} y={14} fontSize={10} fontWeight={600} fill="#334155">
                          过光斑中心 X 剖面 (饱和 {cameraPreview.sensor!.max_adu})
                        </text>
                        <text x={12} y={SH - 6} fontSize={9.5} fill="#64748b">
                          {(subCoords[0] ?? 0).toFixed(3)} mm
                        </text>
                        <text x={SW - 12} y={SH - 6} textAnchor="end" fontSize={9.5} fill="#64748b">
                          {(subCoords[subCoords.length - 1] ?? 0).toFixed(3)} mm
                        </text>
                      </svg>
                    );
                  })()}

                  <div style={{ padding: 10, borderRadius: 6, background: "#f8fafc", border: "1px solid #e2e8f0", fontSize: 11.5, lineHeight: 1.65, color: "#334155" }}>
                    <div>
                      <strong>光斑落点：</strong>({cameraPreview.truth.cx_mm.toFixed(4)}, {cameraPreview.truth.cy_mm.toFixed(4)}) mm · 真实 w ={" "}
                      {cameraPreview.truth.wx_mm.toFixed(4)} × {cameraPreview.truth.wy_mm.toFixed(4)} mm ·{" "}
                      <strong>{cameraPreview.truth.spot_diameter_px} px</strong>
                    </div>
                    <div>
                      <strong>ADU 质心与二阶矩：</strong>({cameraPreview.measured.cx_mm.toFixed(4)}, {cameraPreview.measured.cy_mm.toFixed(4)}) mm · w ={" "}
                      {cameraPreview.measured.wx_mm.toFixed(4)} mm · 偏差 {cameraPreview.measured.centroid_err_mm.toFixed(4)} mm
                    </div>
                    <div>
                      <strong>信号质量：</strong>峰值 {cameraPreview.measured.peak_adu} / {cameraPreview.sensor.max_adu} ADU · SNR{" "}
                      {cameraPreview.measured.snr_db.toFixed(1)} dB
                      {cameraPreview.measured.measured_power_mw !== undefined && (
                        <>
                          {" "}
                          · 实测功率 <strong>{cameraPreview.measured.measured_power_mw.toFixed(2)} mW</strong>
                          {cameraPreview.measured.peak_electrons !== undefined &&
                            ` (${cameraPreview.measured.peak_electrons.toFixed(0)} e⁻)`}
                        </>
                      )}
                      {cameraPreview.truth.off_sensor && (
                        <span style={{ color: "#dc2626", fontWeight: 700, marginLeft: 6 }}>光斑中心已脱靶!</span>
                      )}
                      {cameraPreview.measured.is_saturated && (
                        <span style={{ color: "#0891b2", fontWeight: 700, marginLeft: 6 }}>
                          饱和 {cameraPreview.measured.saturated_pixels} px
                        </span>
                      )}
                      {cameraPreview.measured.under_sampled && (
                        <span style={{ color: "#dc2626", fontWeight: 700, marginLeft: 6 }}>欠采样警告</span>
                      )}
                    </div>
                    {cameraPreview.warnings && cameraPreview.warnings.length > 0 && (
                      <div style={{ color: "#b45309", fontSize: 10.5, marginTop: 2 }}>{cameraPreview.warnings[0]}</div>
                    )}
                    {cameraPreview.stokes && <DetectorStokesReadout stokes={cameraPreview.stokes} />}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
    </>
  );
};
