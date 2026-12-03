import React, { useEffect, useRef, useState } from "react";
import type { InstrumentNodeDTO, PhaseLayerDTO, PhaseLayerKind, SLMPreviewDTO } from "../domain/types";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";
import { ModalDialog } from "./ModalDialog";

function SLMPreviewCanvas({
  wrapped,
  mode,
  colormap,
  showGrid,
  onHover,
}: {
  wrapped: number[][];
  mode: "phase" | "amplitude";
  colormap: "gray" | "twilight";
  showGrid: boolean;
  onHover: (info: { r: number; c: number; val: number } | null) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const h = wrapped.length;
  const w = h > 0 ? wrapped[0].length : 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || h === 0 || w === 0) return;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(w, h);
    const span = mode === "amplitude" ? 1.0 : 2.0 * Math.PI;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const t = Math.max(0, Math.min(1, wrapped[r][c] / span));
        const idx = (r * w + c) * 4;
        if (colormap === "gray") {
          const g = Math.round(t * 255);
          img.data[idx] = g;
          img.data[idx + 1] = g;
          img.data[idx + 2] = g;
        } else {
          const hue = t * 6.0;
          const x = 1 - Math.abs((hue % 2) - 1);
          let rr = 0, gg = 0, bb = 0;
          if (hue < 1) { rr = 1; gg = x; }
          else if (hue < 2) { rr = x; gg = 1; }
          else if (hue < 3) { gg = 1; bb = x; }
          else if (hue < 4) { gg = x; bb = 1; }
          else if (hue < 5) { rr = x; bb = 1; }
          else { rr = 1; bb = x; }
          img.data[idx] = Math.round(rr * 225 + 15);
          img.data[idx + 1] = Math.round(gg * 225 + 15);
          img.data[idx + 2] = Math.round(bb * 225 + 15);
        }
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [wrapped, mode, colormap, h, w]);

  return (
    <div
      style={{
        position: "relative",
        width: 280,
        height: 280,
        borderRadius: 4,
        border: "1px solid #cbd5e1",
        overflow: "hidden",
        cursor: "crosshair",
      }}
      onMouseMove={(e) => {
        if (h === 0 || w === 0) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const r = Math.min(h - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * h)));
        const c = Math.min(w - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * w)));
        onHover({ r, c, val: wrapped[r][c] });
      }}
      onMouseLeave={() => onHover(null)}
    >
      <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block", imageRendering: "pixelated" }} />
      {showGrid && (
        <svg width={280} height={280} style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
          {[0.25, 0.5, 0.75].map((f, i) => (
            <g key={i}>
              <line x1={f * 280} y1={0} x2={f * 280} y2={280} stroke="rgba(255,255,255,0.28)" strokeDasharray="3 3" />
              <line x1={0} y1={f * 280} x2={280} y2={f * 280} stroke="rgba(255,255,255,0.28)" strokeDasharray="3 3" />
            </g>
          ))}
        </svg>
      )}
    </div>
  );
}

const LAYER_LABELS: Record<PhaseLayerKind, string> = {
  grating: "闪耀光栅",
  lens: "数字透镜",
  vortex: "涡旋相位",
  zernike: "Zernike 像差",
  custom: "自定义/导入图",
};

export const SLMPhaseModal: React.FC<{
  node: InstrumentNodeDTO;
  preview: SLMPreviewDTO | null;
  onClose: () => void;
}> = ({ node, preview, onClose }) => {
  const { updateSlmConfig, setSlmPhaseArray, apiBaseUrl } = useOpticalBenchStore();
  const layers: PhaseLayerDTO[] = node.phase_layers ?? [];
  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(layers[0]?.id ?? null);
  const [colormap, setColormap] = useState<"gray" | "twilight">("twilight");
  const [showGrid, setShowGrid] = useState(true);
  const [hoverInfo, setHoverInfo] = useState<{ r: number; c: number; val: number } | null>(null);
  const imgUploadRef = useRef<HTMLInputElement | null>(null);

  const selectedLayer = layers.find((l) => l.id === selectedLayerId) ?? layers[0] ?? null;

  const commitLayers = (next: PhaseLayerDTO[]) => {
    updateSlmConfig(node.id, { phase_layers: next });
  };

  const addLayer = (kind: PhaseLayerKind) => {
    const id = `${kind}_${Math.random().toString(36).slice(2, 6)}`;
    const defaults: Record<PhaseLayerKind, Record<string, unknown>> = {
      grating: { tx_mrad: 2.0, ty_mrad: 0.0 },
      lens: { focal_length_mm: 500.0 },
      vortex: { charge: 1, center_x_mm: 0.0, center_y_mm: 0.0 },
      zernike: { radius_mm: 4.0, coeffs_rad: [0, 0, 0, 0, 1.0, 0] },
      custom: { label: "flat", phase_grid: [[0]] },
    };
    const liveLayers =
      useOpticalBenchStore.getState().project.nodes.find((n) => n.id === node.id)?.phase_layers ??
      layers;
    const next = [...liveLayers, { id, kind, enabled: true, params: defaults[kind] }];
    setSelectedLayerId(id);
    commitLayers(next);
  };

  const updateLayerParam = (layerId: string, key: string, value: unknown) => {
    commitLayers(
      layers.map((l) => (l.id === layerId ? { ...l, params: { ...l.params, [key]: value } } : l))
    );
  };

  const handleUploadImage = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const size = 64;
        const c = document.createElement("canvas");
        c.width = size;
        c.height = size;
        const ctx = c.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(img, 0, 0, size, size);
        const data = ctx.getImageData(0, 0, size, size).data;
        const maxPhase = Number(node.params.max_phase_rad ?? 2 * Math.PI);
        const grid: number[][] = [];
        for (let r = 0; r < size; r++) {
          const row: number[] = [];
          for (let col = 0; col < size; col++) {
            const idx = (r * size + col) * 4;
            const luma = (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
            row.push(Number((luma * maxPhase).toFixed(4)));
          }
          grid.push(row);
        }
        setSlmPhaseArray(node.id, grid, file.name);
      };
      img.src = reader.result as string;
    };
    reader.readAsDataURL(file);
  };

  return (
    <ModalDialog
      open
      title={`SLM 相位编辑器 · ${node.id}`}
      width={820}
      onClose={onClose}
      headerActions={
        <>
          <button type="button" className="ui-btn" onClick={() => imgUploadRef.current?.click()}>
            导入灰度图
          </button>
          <input
            ref={imgUploadRef}
            type="file"
            accept="image/*"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleUploadImage(f);
              e.target.value = "";
            }}
          />
          <a
            href={`${apiBaseUrl}/api/v1/session/slm/${encodeURIComponent(node.id)}/export.png`}
            download={`${node.id}.png`}
            className="ui-btn"
            data-active="true"
            style={{ textDecoration: "none" }}
          >
            导出 1:1 PNG
          </a>
        </>
      }
    >
      <div className="tabular" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: -4 }}>
        {node.geometry_mode === "reflective" ? "反射式 LCoS" : "透射式"} ·{" "}
        {node.modulation_mode === "amplitude" ? "振幅 [0,1]" : "相位 [0,2π)"} ·{" "}
        {Math.round(node.params.res_x ?? 512)}×{Math.round(node.params.res_y ?? 512)} px ({node.params.pixel_pitch_um ?? 8} μm)
      </div>

      {/* 3-Column Body */}
      <div style={{ display: "flex", gap: 14, alignItems: "flex-start" }}>
        {/* Left: Layer Stack */}
        <div style={{ width: 220, display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-secondary)" }}>叠加图层 ({layers.length})</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
            {(["grating", "lens", "vortex", "zernike"] as const).map((k) => (
              <button
                key={k}
                type="button"
                className="ui-btn"
                onClick={() => addLayer(k)}
                style={{ justifyContent: "flex-start" }}
              >
                + {LAYER_LABELS[k]}
              </button>
            ))}
          </div>

          <div className="optilab-scroll" style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 220, overflowY: "auto" }}>
            {layers.length === 0 && (
              <div style={{ fontSize: 11, color: "var(--text-muted)", padding: 8, border: "1px dashed var(--border-strong)", borderRadius: 5 }}>
                暂无图层 (0 rad)
              </div>
            )}
            {layers.map((l) => {
              const isSel = selectedLayer?.id === l.id;
              return (
                <div
                  key={l.id}
                  className="constraint-row"
                  data-selected={isSel}
                  data-enabled={l.enabled}
                >
                  <input
                    type="checkbox"
                    aria-label={`启用图层 ${LAYER_LABELS[l.kind]}`}
                    checked={l.enabled}
                    onChange={() =>
                      commitLayers(layers.map((it) => (it.id === l.id ? { ...it, enabled: !it.enabled } : it)))
                    }
                  />
                  <button
                    type="button"
                    className="constraint-row-btn"
                    onClick={() => setSelectedLayerId(l.id)}
                  >
                    <span className="constraint-text">{LAYER_LABELS[l.kind]}</span>
                  </button>
                  <button
                    type="button"
                    aria-label="删除图层"
                    onClick={() => commitLayers(layers.filter((it) => it.id !== l.id))}
                    style={{ border: "none", background: "transparent", color: "var(--danger)", cursor: "pointer", fontSize: 11 }}
                  >
                    ✕
                  </button>
                </div>
              );
            })}
          </div>
        </div>

        {/* Center: 2D Synthesized Pattern + Hover Readout */}
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)" }}>合成包裹图 (64×64)</span>
            <div style={{ display: "flex", gap: 6, alignItems: "center", fontSize: 11 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 3, cursor: "pointer", color: "var(--text-secondary)" }}>
                <input type="checkbox" checked={showGrid} onChange={(e) => setShowGrid(e.target.checked)} />
                <span>网格</span>
              </label>
              <button
                type="button"
                className="ui-btn"
                style={{ height: 22 }}
                onClick={() => setColormap(colormap === "twilight" ? "gray" : "twilight")}
              >
                {colormap === "twilight" ? "灰度" : "相位色"}
              </button>
            </div>
          </div>
          {preview ? (
            <SLMPreviewCanvas
              wrapped={preview.wrapped_rad}
              mode={preview.modulation_mode}
              colormap={colormap}
              showGrid={showGrid}
              onHover={setHoverInfo}
            />
          ) : (
            <div style={{ width: 280, height: 280, background: "var(--surface-subtle)", border: "1px solid var(--border-strong)", borderRadius: 5 }} />
          )}
          <div className="tabular" style={{ fontSize: 11, color: "var(--text-secondary)", height: 18 }}>
            {hoverInfo && preview ? (
              <span>
                [{hoverInfo.r}, {hoverInfo.c}] ·{" "}
                <strong style={{ color: "var(--text)" }}>{hoverInfo.val.toFixed(3)} {preview.modulation_mode === "phase" ? "rad" : ""}</strong> · 灰阶{" "}
                {preview.quantized_levels[hoverInfo.r]?.[hoverInfo.c] ?? 0}/{preview.max_level}
              </span>
            ) : (
              <span style={{ color: "var(--text-muted)" }}>悬停读取单像元值</span>
            )}
          </div>
        </div>

        {/* Right: Selected Layer Parameters + 1D Slice */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="pm-card" style={{ minHeight: 130 }}>
            <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text)" }}>
              {selectedLayer ? LAYER_LABELS[selectedLayer.kind] : "图层参数"}
            </div>
            {selectedLayer?.kind === "grating" && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, fontSize: 11 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ color: "var(--text-muted)" }}>θx (mrad)</span>
                  <input
                    type="number"
                    step={0.5}
                    className="optilab-input tabular"
                    value={Number(selectedLayer.params.tx_mrad ?? 0)}
                    onChange={(e) => updateLayerParam(selectedLayer.id, "tx_mrad", Number(e.target.value))}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ color: "var(--text-muted)" }}>θy (mrad)</span>
                  <input
                    type="number"
                    step={0.5}
                    className="optilab-input tabular"
                    value={Number(selectedLayer.params.ty_mrad ?? 0)}
                    onChange={(e) => updateLayerParam(selectedLayer.id, "ty_mrad", Number(e.target.value))}
                  />
                </label>
              </div>
            )}
            {selectedLayer?.kind === "lens" && (
              <label style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11 }}>
                <span style={{ color: "var(--text-muted)" }}>f_SLM (mm)</span>
                <input
                  type="number"
                  step={50}
                  className="optilab-input tabular"
                  value={Number(selectedLayer.params.focal_length_mm ?? 500)}
                  onChange={(e) => updateLayerParam(selectedLayer.id, "focal_length_mm", Number(e.target.value))}
                />
              </label>
            )}
            {selectedLayer?.kind === "vortex" && (
              <label style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11 }}>
                <span style={{ color: "var(--text-muted)" }}>拓扑荷 ℓ</span>
                <input
                  type="number"
                  step={1}
                  className="optilab-input tabular"
                  value={Number(selectedLayer.params.charge ?? 1)}
                  onChange={(e) => updateLayerParam(selectedLayer.id, "charge", Number(e.target.value))}
                />
              </label>
            )}
            {selectedLayer?.kind === "zernike" && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, fontSize: 11 }}>
                {[
                  [4, "离焦 Z4 (rad)"],
                  [3, "斜像散 Z3 (rad)"],
                  [5, "直像散 Z5 (rad)"],
                  [8, "彗差 Z8 (rad)"],
                ].map(([idx, label]) => {
                  const coeffs = [...((selectedLayer.params.coeffs_rad as number[] | undefined) ?? [0, 0, 0, 0, 0, 0, 0, 0, 0])];
                  while (coeffs.length <= Number(idx)) coeffs.push(0);
                  return (
                    <label key={idx} style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                      <span style={{ color: "var(--text-muted)" }}>{label}</span>
                      <input
                        type="number"
                        step={0.2}
                        className="optilab-input tabular"
                        value={coeffs[Number(idx)] ?? 0}
                        onChange={(e) => {
                          coeffs[Number(idx)] = Number(e.target.value);
                          updateLayerParam(selectedLayer.id, "coeffs_rad", coeffs);
                        }}
                      />
                    </label>
                  );
                })}
              </div>
            )}
            {selectedLayer?.kind === "custom" && (
              <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                来源: <strong style={{ color: "var(--text)" }}>{String(selectedLayer.params.label ?? "custom_array")}</strong>
              </div>
            )}
          </div>

          {/* 1D X-Slice SVG */}
          {preview && (() => {
            const wr = preview.slice_x.wrapped_rad;
            const SW = 250;
            const SH = 110;
            const maxV = preview.modulation_mode === "amplitude" ? 1.0 : 2.0 * Math.PI;
            const pts = wr
              .map((v, i) => `${(8 + (i / Math.max(1, wr.length - 1)) * (SW - 16)).toFixed(1)},${(SH - 16 - (v / maxV) * (SH - 30)).toFixed(1)}`)
              .join(" ");
            return (
              <svg width={SW} height={SH} style={{ background: "var(--surface-subtle)", border: "1px solid var(--border)", borderRadius: 6 }}>
                <polyline fill="none" stroke="#8b5cf6" strokeWidth={1.6} points={pts} />
                <text x={8} y={13} fontSize={9.5} fill="var(--text-secondary)">
                  X 剖面 · 偏转 [{preview.effective_tilt_mrad[0]}, {preview.effective_tilt_mrad[1]}] mrad
                </text>
                <text x={8} y={SH - 4} fontSize={9} fill="var(--text-muted)">
                  等效焦距: {preview.effective_focal_mm === null ? "∞" : `${preview.effective_focal_mm} mm`}
                </text>
              </svg>
            );
          })()}
        </div>
      </div>
    </ModalDialog>
  );
};
