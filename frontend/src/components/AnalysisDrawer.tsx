import React, { useEffect, useMemo, useRef, useState } from "react";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

function SensorAduCanvas({
  image,
  maxAdu,
  colormap,
  displaySize = 102,
  zoom = 1,
  showGrid = false,
  onClick,
  onHoverPixel,
}: {
  image: number[][];
  maxAdu: number;
  colormap: "gray" | "inferno";
  displaySize?: number;
  zoom?: 1 | 2 | 4;
  showGrid?: boolean;
  onClick?: () => void;
  onHoverPixel?: (info: { r: number; c: number; adu: number } | null) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fullH = image.length;
  const fullW = fullH > 0 ? image[0].length : 0;
  const cropH = Math.max(4, Math.floor(fullH / zoom));
  const cropW = Math.max(4, Math.floor(fullW / zoom));
  const startR = Math.floor((fullH - cropH) / 2);
  const startC = Math.floor((fullW - cropW) / 2);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || cropH === 0 || cropW === 0) return;
    canvas.width = cropW;
    canvas.height = cropH;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(cropW, cropH);
    const denom = Math.max(maxAdu, 1);
    for (let r = 0; r < cropH; r++) {
      for (let c = 0; c < cropW; c++) {
        const v = image[startR + r][startC + c];
        const idx = (r * cropW + c) * 4;
        if (v >= maxAdu) {
          img.data[idx] = 6;
          img.data[idx + 1] = 182;
          img.data[idx + 2] = 212;
        } else {
          const t = Math.max(0, Math.min(1, v / denom));
          if (colormap === "gray") {
            const g = Math.round(t * 255);
            img.data[idx] = g;
            img.data[idx + 1] = g;
            img.data[idx + 2] = g;
          } else {
            img.data[idx] = Math.min(255, Math.round(255 * Math.pow(t, 0.55)));
            img.data[idx + 1] = Math.min(255, Math.round(255 * Math.pow(t, 1.4)));
            img.data[idx + 2] = Math.min(255, Math.round(255 * (0.25 * Math.sin(t * Math.PI) + Math.pow(t, 2.8))));
          }
        }
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [image, maxAdu, colormap, cropH, cropW, startR, startC]);

  return (
    <div
      style={{
        position: "relative",
        width: displaySize,
        height: displaySize,
        flexShrink: 0,
        borderRadius: 4,
        border: "1px solid #cbd5e1",
        overflow: "hidden",
        cursor: onClick ? "zoom-in" : onHoverPixel ? "crosshair" : "default",
      }}
      onClick={onClick}
      onMouseMove={(e) => {
        if (!onHoverPixel || cropH === 0 || cropW === 0) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const r = Math.min(fullH - 1, startR + Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * cropH)));
        const c = Math.min(fullW - 1, startC + Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * cropW)));
        onHoverPixel({ r, c, adu: image[r][c] });
      }}
      onMouseLeave={() => onHoverPixel?.(null)}
    >
      <canvas
        ref={canvasRef}
        style={{
          width: "100%",
          height: "100%",
          display: "block",
          imageRendering: "pixelated",
        }}
      />
      {showGrid && zoom >= 2 && (
        <svg
          width={displaySize}
          height={displaySize}
          style={{ position: "absolute", inset: 0, pointerEvents: "none" }}
        >
          {Array.from({ length: cropW - 1 }, (_, i) => {
            const p = ((i + 1) / cropW) * displaySize;
            return (
              <g key={i}>
                <line x1={p} y1={0} x2={p} y2={displaySize} stroke="rgba(255,255,255,0.22)" strokeWidth={0.75} />
                <line x1={0} y1={p} x2={displaySize} y2={p} stroke="rgba(255,255,255,0.22)" strokeWidth={0.75} />
              </g>
            );
          })}
        </svg>
      )}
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
    showToleranceBand,
    setDrawerOpen,
    setAnalysisTab,
    setShowToleranceBand,
    selectNode,
    resampleCameraFrame,
  } = useOpticalBenchStore();
  const [camColormap, setCamColormap] = useState<"gray" | "inferno">("inferno");
  const [showCamZoomModal, setShowCamZoomModal] = useState(false);
  const [camZoomLevel, setCamZoomLevel] = useState<1 | 2 | 4>(2);
  const [showPixelGrid, setShowPixelGrid] = useState(true);
  const [hoverPixel, setHoverPixel] = useState<{ r: number; c: number; adu: number } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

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
    const zMin = beamSamples[0].z_mm;
    const zMax = Math.max(zMin + 1, beamSamples[beamSamples.length - 1].z_mm);
    const wMax = Math.max(
      0.5,
      ...beamSamples.map((s) => Math.max(s.wx_mm, s.wy_mm))
    ) * 1.15;

    const toX = (z: number) => padL + ((z - zMin) / (zMax - zMin)) * (W - padL - padR);
    const toY = (w: number) => H - padB - (w / wMax) * (H - padT - padB);

    const ptsX = beamSamples.map((s) => `${toX(s.z_mm).toFixed(1)},${toY(s.wx_mm).toFixed(1)}`).join(" ");
    const ptsY = beamSamples.map((s) => `${toX(s.z_mm).toFixed(1)},${toY(s.wy_mm).toFixed(1)}`).join(" ");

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
          {componentReports.map((r) => {
            const cx = toX(r.z_mm);
            return (
              <g key={r.node_id}>
                <line x1={cx} y1={padT} x2={cx} y2={H - padB} stroke="#cbd5e1" strokeDasharray="3 2" />
                <text x={cx} y={H - 8} textAnchor="middle" fontSize={10} fill="#334155">
                  {r.node_id} ({r.z_mm.toFixed(0)})
                </text>
              </g>
            );
          })}
          <polyline fill="none" stroke="#dc2626" strokeWidth={2} points={ptsX} />
          <polyline fill="none" stroke="#2563eb" strokeWidth={1.5} strokeDasharray="4 2" points={ptsY} />

          {/* Global min & max extrema markers */}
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
            !cameraPreview || !cameraPreview.has_beam || !cameraPreview.image_adu || !cameraPreview.sensor || !cameraPreview.truth || !cameraPreview.measured || !cameraPreview.slice_x ? (
              <div style={{ fontSize: 12, color: "#64748b", padding: 12 }}>暂无到达探测器的有效光束</div>
            ) : (
              <div style={{ display: "flex", gap: 14, alignItems: "center" }}>
                <div title="点击放大查看像素细节" style={{ position: "relative" }}>
                  <SensorAduCanvas
                    image={cameraPreview.image_adu}
                    maxAdu={cameraPreview.sensor.max_adu}
                    colormap={camColormap}
                    onClick={() => setShowCamZoomModal(true)}
                  />
                </div>

                {/* 1D Horizontal ADU Slice vs Ideal Gaussian */}
                {(() => {
                  const sl = cameraPreview.slice_x;
                  const maxY = Math.max(cameraPreview.sensor.max_adu * 1.05, ...sl.ideal_unclipped_adu);
                  const SW = 250;
                  const SH = 102;
                  const n = sl.adu.length;
                  const toSx = (i: number) => 6 + (i / Math.max(1, n - 1)) * (SW - 12);
                  const toSy = (v: number) => SH - 14 - (Math.min(v, maxY) / Math.max(maxY, 1)) * (SH - 24);
                  const aduPts = sl.adu.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                  const idealPts = sl.ideal_unclipped_adu.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                  const satY = toSy(cameraPreview.sensor.max_adu);
                  return (
                    <svg width={SW} height={SH} style={{ background: "#f8fafc", border: "1px solid #cbd5e1", borderRadius: 4, flexShrink: 0 }}>
                      <line x1={6} y1={satY} x2={SW - 6} y2={satY} stroke="#06b6d4" strokeDasharray="3 2" strokeWidth={1} />
                      <polyline fill="none" stroke="#94a3b8" strokeDasharray="3 2" strokeWidth={1.2} points={idealPts} />
                      <polyline fill="none" stroke="#2563eb" strokeWidth={1.6} points={aduPts} />
                      <text x={8} y={12} fontSize={9.5} fill="#475569">
                        X 中心剖面 (饱和线={cameraPreview.sensor.max_adu} ADU)
                      </text>
                      <text x={SW - 8} y={SH - 3} textAnchor="end" fontSize={9} fill="#64748b">
                        视场 {cameraPreview.sensor.fov_mm.toFixed(2)} mm
                      </text>
                    </svg>
                  );
                })()}

                {/* Camera Sensor Diagnostics */}
                <div style={{ flex: 1, fontSize: 11, lineHeight: 1.5, color: "#334155", minWidth: 230 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 3, flexWrap: "wrap" }}>
                    <strong style={{ color: "#0f172a" }}>
                      {cameraPreview.target_node_id} ({cameraPreview.sensor.bit_depth}-bit · {cameraPreview.sensor.effective_pitch_um} μm)
                    </strong>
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
                      放大查看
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
                      重采样噪声帧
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
                    峰值: <strong>{cameraPreview.measured.peak_adu}</strong> / {cameraPreview.sensor.max_adu} ADU · 信噪比{" "}
                    <strong>{cameraPreview.measured.snr_db.toFixed(1)} dB</strong>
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
                    真实 w = {cameraPreview.truth.wx_mm.toFixed(4)} mm →{" "}
                    <strong>ADU 二阶矩测得 {cameraPreview.measured.wx_mm.toFixed(4)} mm</strong>
                  </div>
                  <div>
                    光斑采样直径: {cameraPreview.truth.spot_diameter_px} px · ADU 质心误差: {cameraPreview.measured.centroid_err_mm.toFixed(4)} mm
                  </div>
                </div>
              </div>
            )
          )}

        </div>
      )}
    </section>

      {/* Camera Image Magnifier Modal */}
      {showCamZoomModal &&
        cameraPreview &&
        cameraPreview.has_beam &&
        cameraPreview.image_adu &&
        cameraPreview.sensor &&
        cameraPreview.truth &&
        cameraPreview.measured &&
        cameraPreview.slice_x && (
          <div
            style={{
              position: "fixed",
              inset: 0,
              background: "rgba(15, 23, 42, 0.42)",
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
                width: 720,
                maxWidth: "94vw",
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
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div>
                  <div style={{ fontSize: 14, fontWeight: 700, color: "#0f172a" }}>
                    相机传感器成像放大检查 · {cameraPreview.target_node_id}
                  </div>
                  <div style={{ fontSize: 11, color: "#64748b" }}>
                    {cameraPreview.sensor.bit_depth}-bit · 有效像元 {cameraPreview.sensor.effective_pitch_um} μm · 视场 {(cameraPreview.sensor.fov_mm / camZoomLevel).toFixed(4)} mm ({camZoomLevel}× 中心区域)
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <div style={{ display: "flex", border: "1px solid #cbd5e1", borderRadius: 4, overflow: "hidden" }}>
                    {([1, 2, 4] as const).map((z) => (
                      <button
                        key={z}
                        onClick={() => setCamZoomLevel(z)}
                        style={{
                          padding: "3px 9px",
                          border: "none",
                          background: camZoomLevel === z ? "#2563eb" : "#ffffff",
                          color: camZoomLevel === z ? "#ffffff" : "#334155",
                          fontSize: 11.5,
                          fontWeight: 600,
                          cursor: "pointer",
                        }}
                      >
                        {z}×
                      </button>
                    ))}
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 11.5, color: "#475569", cursor: "pointer" }}>
                    <input type="checkbox" checked={showPixelGrid} onChange={(e) => setShowPixelGrid(e.target.checked)} />
                    <span>网格</span>
                  </label>
                  <button
                    onClick={() => setCamColormap(camColormap === "inferno" ? "gray" : "inferno")}
                    style={{ padding: "4px 8px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#f8fafc", fontSize: 11.5, cursor: "pointer" }}
                  >
                    {camColormap === "inferno" ? "灰度" : "伪彩"}
                  </button>
                  <button
                    onClick={() => void resampleCameraFrame()}
                    style={{ padding: "4px 8px", borderRadius: 4, border: "1px solid #cbd5e1", background: "#f8fafc", fontSize: 11.5, cursor: "pointer" }}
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

              {/* Modal Body: Enlarged Pixel Canvas + Enlarged 1D Slice */}
              <div style={{ display: "flex", gap: 16, alignItems: "flex-start" }}>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <SensorAduCanvas
                    image={cameraPreview.image_adu}
                    maxAdu={cameraPreview.sensor.max_adu}
                    colormap={camColormap}
                    displaySize={320}
                    zoom={camZoomLevel}
                    showGrid={showPixelGrid}
                    onHoverPixel={setHoverPixel}
                  />
                  <div style={{ fontSize: 11, color: "#334155", height: 18 }}>
                    {hoverPixel ? (
                      <span>
                        像素 [{hoverPixel.r}, {hoverPixel.c}] · 位置 (
                        {((cameraPreview.slice_x.coords_mm[hoverPixel.c] ?? 0) * 1000).toFixed(1)},{" "}
                        {((cameraPreview.slice_x.coords_mm[hoverPixel.r] ?? 0) * 1000).toFixed(1)}) μm ·{" "}
                        <strong>ADU = {hoverPixel.adu}</strong>
                        {hoverPixel.adu >= cameraPreview.sensor.max_adu && (
                          <span style={{ color: "#0891b2", fontWeight: 700 }}> [饱和]</span>
                        )}
                      </span>
                    ) : (
                      <span style={{ color: "#94a3b8" }}>悬停图像查看单像元坐标与 ADU 值（青色为饱和像素）</span>
                    )}
                  </div>
                </div>

                <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 10 }}>
                  {(() => {
                    const sl = cameraPreview.slice_x;
                    const fullN = sl.adu.length;
                    const cropN = Math.max(4, Math.floor(fullN / camZoomLevel));
                    const s0 = Math.floor((fullN - cropN) / 2);
                    const subAdu = sl.adu.slice(s0, s0 + cropN);
                    const subIdeal = sl.ideal_unclipped_adu.slice(s0, s0 + cropN);
                    const subCoords = sl.coords_mm.slice(s0, s0 + cropN);
                    const maxY = Math.max(cameraPreview.sensor.max_adu * 1.05, ...subIdeal);
                    const SW = 340;
                    const SH = 186;
                    const toSx = (i: number) => 10 + (i / Math.max(1, cropN - 1)) * (SW - 20);
                    const toSy = (v: number) => SH - 22 - (Math.min(v, maxY) / Math.max(maxY, 1)) * (SH - 38);
                    const aduPts = subAdu.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                    const idealPts = subIdeal.map((v, i) => `${toSx(i).toFixed(1)},${toSy(v).toFixed(1)}`).join(" ");
                    const satY = toSy(cameraPreview.sensor.max_adu);
                    return (
                      <svg width={SW} height={SH} style={{ background: "#f8fafc", border: "1px solid #cbd5e1", borderRadius: 4 }}>
                        <line x1={10} y1={satY} x2={SW - 10} y2={satY} stroke="#06b6d4" strokeDasharray="4 2" strokeWidth={1.2} />
                        <polyline fill="none" stroke="#94a3b8" strokeDasharray="3 2" strokeWidth={1.4} points={idealPts} />
                        <polyline fill="none" stroke="#2563eb" strokeWidth={2} points={aduPts} />
                        {subAdu.map((v, i) => (
                          <circle
                            key={i}
                            cx={toSx(i)}
                            cy={toSy(v)}
                            r={camZoomLevel >= 4 ? 2.8 : 1.8}
                            fill={v >= cameraPreview.sensor!.max_adu ? "#06b6d4" : "#2563eb"}
                          />
                        ))}
                        <text x={12} y={14} fontSize={10.5} fontWeight={600} fill="#334155">
                          X 中心剖面 (蓝=ADU · 灰虚=理想高斯 · 青线=饱和 {cameraPreview.sensor.max_adu})
                        </text>
                        <text x={12} y={SH - 6} fontSize={9.5} fill="#64748b">
                          {((subCoords[0] ?? 0) * 1000).toFixed(1)} μm
                        </text>
                        <text x={SW - 12} y={SH - 6} textAnchor="end" fontSize={9.5} fill="#64748b">
                          {((subCoords[subCoords.length - 1] ?? 0) * 1000).toFixed(1)} μm
                        </text>
                      </svg>
                    );
                  })()}

                  <div style={{ padding: 10, borderRadius: 6, background: "#f8fafc", border: "1px solid #e2e8f0", fontSize: 11.5, lineHeight: 1.65, color: "#334155" }}>
                    <div>
                      <strong>真实物理光斑：</strong>wx = {cameraPreview.truth.wx_mm.toFixed(4)} mm · 采样直径{" "}
                      <strong>{cameraPreview.truth.spot_diameter_px} px</strong>
                    </div>
                    <div>
                      <strong>ADU 二阶矩测得：</strong>wx = {cameraPreview.measured.wx_mm.toFixed(4)} mm · 质心偏差 {cameraPreview.measured.centroid_err_mm.toFixed(4)} mm
                    </div>
                    <div>
                      <strong>信号质量：</strong>峰值 {cameraPreview.measured.peak_adu} / {cameraPreview.sensor.max_adu} ADU · SNR {cameraPreview.measured.snr_db.toFixed(1)} dB
                      {cameraPreview.measured.is_saturated && (
                        <span style={{ color: "#0891b2", fontWeight: 700, marginLeft: 6 }}>
                          饱和 {cameraPreview.measured.saturated_pixels} px
                        </span>
                      )}
                      {cameraPreview.measured.under_sampled && (
                        <span style={{ color: "#dc2626", fontWeight: 700, marginLeft: 6 }}>
                          欠采样警告
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
    </>
  );
};
