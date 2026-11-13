import React, { useEffect, useState } from "react";
import { describeConstraint } from "../domain/commands";
import { COMPONENT_REGISTRY } from "../domain/registry";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

const inputStyle: React.CSSProperties = {
  width: "100%",
  minWidth: 0,
  background: "#ffffff",
  border: "1px solid #cbd5e1",
  color: "#0f172a",
  borderRadius: 4,
  padding: "4px 6px",
  fontSize: 12,
};

function NumericDraftInput({
  value,
  step = 1,
  min,
  max,
  disallowZero = false,
  disabled = false,
  ariaLabel,
  style,
  onCommit,
}: {
  value: number;
  step?: number;
  min?: number;
  max?: number;
  disallowZero?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  style?: React.CSSProperties;
  onCommit: (nextValue: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  const [isFocused, setIsFocused] = useState(false);

  useEffect(() => {
    if (!isFocused) {
      setDraft(String(value));
    }
  }, [value, isFocused]);

  const commitDraft = () => {
    setIsFocused(false);
    const trimmed = draft.trim();
    if (trimmed === "" || trimmed === "-" || trimmed === ".") {
      setDraft(String(value));
      return;
    }
    const num = Number(trimmed);
    if (!Number.isFinite(num)) {
      setDraft(String(value));
      return;
    }
    if (disallowZero && Math.abs(num) < 1e-6) {
      setDraft(String(value));
      return;
    }
    if (min !== undefined && num < min) {
      setDraft(String(value));
      return;
    }
    if (max !== undefined && num > max) {
      setDraft(String(value));
      return;
    }
    if (num !== value) {
      onCommit(num);
    }
    setDraft(String(num));
  };

  return (
    <input
      aria-label={ariaLabel}
      type="number"
      step={step}
      min={min}
      max={max}
      disabled={disabled}
      value={draft}
      onFocus={() => setIsFocused(true)}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commitDraft}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          (e.currentTarget as HTMLInputElement).blur();
        } else if (e.key === "Escape") {
          setDraft(String(value));
          setIsFocused(false);
          (e.currentTarget as HTMLInputElement).blur();
        }
      }}
      style={style ?? inputStyle}
    />
  );
}

export const PropertyManager: React.FC = () => {
  const {
    project,
    selectedNodeId,
    selectedConstraintId,
    solveReport,
    updateNodePose,
    updateNodeFixed,
    updateNodeParam,
    updateNodeErrorSpec,
    removeComponent,
    updateConstraintDistance,
    toggleConstraintEnabled,
    removeConstraint,
  } = useOpticalBenchStore();

  const [show3dPose, setShow3dPose] = useState(false);
  const [showErrorModel, setShowErrorModel] = useState(false);
  const selectedNode = project.nodes.find((n) => n.id === selectedNodeId) ?? null;
  const selectedConstraint = project.constraints.find((c) => c.id === selectedConstraintId) ?? null;

  return (
    <aside
      style={{
        width: "clamp(195px, 20vw, 260px)",
        flexShrink: 0,
        background: "#ffffff",
        borderLeft: "1px solid #cbd5e1",
        display: "flex",
        flexDirection: "column",
        overflowY: "auto",
      }}
    >
      <div
        style={{
          padding: "8px 12px",
          borderBottom: "1px solid #e2e8f0",
          fontSize: 11,
          fontWeight: 700,
          color: "#475569",
          letterSpacing: "0.04em",
          textTransform: "uppercase",
          background: "#f8fafc",
        }}
      >
        PropertyManager · 属性检查器
      </div>

      {selectedNode ? (
        <div style={{ padding: 10, display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <div style={{ fontSize: 14, fontWeight: 700, color: "#0f172a" }}>{selectedNode.id}</div>
              <div style={{ fontSize: 11, color: "#64748b" }}>
                {COMPONENT_REGISTRY[selectedNode.kind].label}
              </div>
            </div>
            <button
              onClick={() => removeComponent(selectedNode.id)}
              style={{
                padding: "4px 8px",
                fontSize: 11,
                borderRadius: 4,
                border: "1px solid #fecaca",
                background: "#fef2f2",
                color: "#dc2626",
                cursor: "pointer",
              }}
            >
              删除
            </button>
          </div>

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              padding: "5px 8px",
              borderRadius: 4,
              background: "#f8fafc",
              border: "1px solid #e2e8f0",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={selectedNode.fixed}
              onChange={(e) => updateNodeFixed(selectedNode.id, e.target.checked)}
            />
            <span>固定基准位姿 (Fixed Ground)</span>
          </label>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <span style={{ fontSize: 11, fontWeight: 600, color: "#475569" }}>台面位姿 (2D)</span>
              <button
                type="button"
                onClick={() => setShow3dPose(!show3dPose)}
                style={{
                  border: "none",
                  background: "transparent",
                  padding: 0,
                  fontSize: 10.5,
                  color: "#64748b",
                  cursor: "pointer",
                }}
              >
                {show3dPose ? "▾ 收起 3D" : `▸ 3D Z=${selectedNode.pose.z.toFixed(0)}`}
              </button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5 }}>
              {(["x", "y"] as const).map((axis) => (
                <label key={axis} style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                  <span style={{ fontSize: 10.5, color: "#64748b" }}>{axis.toUpperCase()}</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-${axis}`}
                    ariaLabel={`${selectedNode.id}-${axis}`}
                    disabled={selectedNode.fixed}
                    value={Number(selectedNode.pose[axis].toFixed(2))}
                    onCommit={(num) => updateNodePose(selectedNode.id, { [axis]: num })}
                    style={{
                      ...inputStyle,
                      background: selectedNode.fixed ? "#f1f5f9" : "#ffffff",
                    }}
                  />
                </label>
              ))}
              <label style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                <span style={{ fontSize: 10.5, color: "#64748b" }}>RZ (°)</span>
                <NumericDraftInput
                  key={`${selectedNode.id}-rz`}
                  ariaLabel={`${selectedNode.id}-rz`}
                  disabled={selectedNode.fixed}
                  value={Number(((selectedNode.pose.rz * 180) / Math.PI).toFixed(2))}
                  onCommit={(deg) =>
                    updateNodePose(selectedNode.id, { rz: (deg * Math.PI) / 180 })
                  }
                  style={{
                    ...inputStyle,
                    background: selectedNode.fixed ? "#f1f5f9" : "#ffffff",
                  }}
                />
              </label>
            </div>
            {show3dPose && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5, marginTop: 6 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                  <span style={{ fontSize: 10.5, color: "#64748b" }}>Z (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-z`}
                    ariaLabel={`${selectedNode.id}-z`}
                    disabled={selectedNode.fixed}
                    value={Number(selectedNode.pose.z.toFixed(2))}
                    onCommit={(num) => updateNodePose(selectedNode.id, { z: num })}
                    style={{
                      ...inputStyle,
                      background: selectedNode.fixed ? "#f1f5f9" : "#ffffff",
                    }}
                  />
                </label>
                {(["rx", "ry"] as const).map((rot) => (
                  <label key={rot} style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                    <span style={{ fontSize: 10.5, color: "#64748b" }}>{rot.toUpperCase()} (°)</span>
                    <NumericDraftInput
                      key={`${selectedNode.id}-${rot}`}
                      ariaLabel={`${selectedNode.id}-${rot}`}
                      disabled={selectedNode.fixed}
                      value={Number(((selectedNode.pose[rot] * 180) / Math.PI).toFixed(2))}
                      onCommit={(deg) =>
                        updateNodePose(selectedNode.id, { [rot]: (deg * Math.PI) / 180 })
                      }
                      style={{
                        ...inputStyle,
                        background: selectedNode.fixed ? "#f1f5f9" : "#ffffff",
                      }}
                    />
                  </label>
                ))}
              </div>
            )}
          </div>

          <div>
            <div style={{ fontSize: 11, fontWeight: 600, color: "#475569", marginBottom: 4 }}>
              光学物理参数
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {COMPONENT_REGISTRY[selectedNode.kind].paramFields.map((f) => (
                <label key={f.key} style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 11, color: "#64748b" }}>
                    {f.label} {f.unit ? `(${f.unit})` : ""}
                  </span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-${f.key}`}
                    ariaLabel={`${selectedNode.id}-${f.key}`}
                    step={f.step}
                    min={f.min}
                    max={f.max}
                    disallowZero={
                      f.key === "focal_length_mm" ||
                      f.key === "wavelength_nm" ||
                      f.key === "waist_radius_mm" ||
                      f.key === "aperture_radius_mm" ||
                      f.key === "m2" ||
                      f.key === "exposure_gain" ||
                      f.key === "bit_depth" ||
                      f.key === "full_well_ke" ||
                      f.key === "binning"
                    }
                    value={
                      selectedNode.params[f.key] ??
                      COMPONENT_REGISTRY[selectedNode.kind].defaultParams[f.key] ??
                      0
                    }
                    onCommit={(num) => updateNodeParam(selectedNode.id, f.key, num)}
                  />
                </label>
              ))}
            </div>
          </div>

          <div style={{ borderTop: "1px solid #e2e8f0", paddingTop: 6 }}>
            <button
              type="button"
              onClick={() => setShowErrorModel(!showErrorModel)}
              style={{
                width: "100%",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                border: "none",
                background: "transparent",
                padding: "2px 0",
                fontSize: 11,
                fontWeight: 600,
                color: "#475569",
                cursor: "pointer",
              }}
            >
              <span>{showErrorModel ? "▾ 公差与误差模型" : "▸ 公差与误差模型"}</span>
              <span style={{ fontSize: 10, color: "#94a3b8" }}>
                ±{(selectedNode.error_spec?.pos_std_mm ?? 0.02).toFixed(2)}mm
              </span>
            </button>
            {showErrorModel && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5, marginTop: 5 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>位置公差 ±σ (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-pos_std`}
                    ariaLabel={`${selectedNode.id}-pos_std_mm`}
                    step={0.01}
                    min={0}
                    value={selectedNode.error_spec?.pos_std_mm ?? 0.02}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { pos_std_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>倾角公差 ±σ (mrad)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-tilt_std`}
                    ariaLabel={`${selectedNode.id}-tilt_std_mrad`}
                    step={0.1}
                    min={0}
                    value={selectedNode.error_spec?.tilt_std_mrad ?? 0.2}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { tilt_std_mrad: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>偏置 ΔX (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_dx`}
                    ariaLabel={`${selectedNode.id}-err_dx`}
                    step={0.05}
                    value={selectedNode.error_spec?.dx_mm ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { dx_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>偏置 ΔY (mm)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_dy`}
                    ariaLabel={`${selectedNode.id}-err_dy`}
                    step={0.05}
                    value={selectedNode.error_spec?.dy_mm ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { dy_mm: v })}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <span style={{ fontSize: 10, color: "#64748b" }}>倾斜 θx (mrad)</span>
                  <NumericDraftInput
                    key={`${selectedNode.id}-err_tx`}
                    ariaLabel={`${selectedNode.id}-err_tx`}
                    step={0.2}
                    value={selectedNode.error_spec?.tilt_x_mrad ?? 0}
                    onCommit={(v) => updateNodeErrorSpec(selectedNode.id, { tilt_x_mrad: v })}
                  />
                </label>
                {selectedNode.kind === "lens" && (
                  <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <span style={{ fontSize: 10, color: "#64748b" }}>焦距公差 (%)</span>
                    <NumericDraftInput
                      key={`${selectedNode.id}-foc_std`}
                      ariaLabel={`${selectedNode.id}-focal_rel_std`}
                      step={0.5}
                      min={0}
                      max={30}
                      value={Number(((selectedNode.error_spec?.focal_rel_std ?? 0.005) * 100).toFixed(2))}
                      onCommit={(pct) => updateNodeErrorSpec(selectedNode.id, { focal_rel_std: pct / 100 })}
                    />
                  </label>
                )}
              </div>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 4, paddingTop: 2 }}>
            <span style={{ fontSize: 11, fontWeight: 600, color: "#64748b", marginRight: 2 }}>端口:</span>
            {COMPONENT_REGISTRY[selectedNode.kind].ports.map((p) => (
              <span
                key={p.name}
                style={{
                  padding: "1px 6px",
                  borderRadius: 4,
                  background: "#f1f5f9",
                  border: "1px solid #cbd5e1",
                  fontSize: 10.5,
                  color: "#334155",
                }}
              >
                .{p.name}
              </span>
            ))}
          </div>
        </div>
      ) : selectedConstraint ? (
        <div style={{ padding: 12, display: "flex", flexDirection: "column", gap: 12 }}>
          <div>
            <div style={{ fontSize: 13, fontWeight: 700, color: "#0f172a" }}>约束 {selectedConstraint.id}</div>
            <div style={{ fontSize: 12, color: "#475569", marginTop: 4 }}>
              {describeConstraint(selectedConstraint)}
            </div>
          </div>

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              padding: "6px 8px",
              borderRadius: 4,
              background: "#f8fafc",
              border: "1px solid #e2e8f0",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={selectedConstraint.enabled}
              onChange={() => toggleConstraintEnabled(selectedConstraint.id)}
            />
            <span>启用此约束 (取消勾选以抑制)</span>
          </label>

          {selectedConstraint.type === "axial_distance" && (
            <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <span style={{ fontSize: 11, color: "#64748b" }}>目标轴向间距 (mm)</span>
              <NumericDraftInput
                key={`constraint-${selectedConstraint.id}-distance`}
                ariaLabel={`constraint-${selectedConstraint.id}-distance`}
                min={0.1}
                disallowZero
                value={selectedConstraint.distance_mm}
                onCommit={(v) => updateConstraintDistance(selectedConstraint.id, v)}
              />
            </label>
          )}

          <button
            onClick={() => removeConstraint(selectedConstraint.id)}
            style={{
              padding: "6px 10px",
              borderRadius: 4,
              border: "1px solid #fecaca",
              background: "#fef2f2",
              color: "#dc2626",
              fontSize: 12,
              cursor: "pointer",
            }}
          >
            删除该约束
          </button>
        </div>
      ) : (
        <div style={{ padding: 14, fontSize: 12, color: "#64748b", lineHeight: 1.6 }}>
          <div style={{ fontWeight: 600, color: "#334155", marginBottom: 6 }}>未选中对象</div>
          <div>点击画布或左侧设计树中的光学元件、尺寸标注或约束条目，可在此编辑精密参数。</div>
          {solveReport && (
            <div
              style={{
                marginTop: 14,
                padding: 10,
                borderRadius: 6,
                background: "#f8fafc",
                border: "1px solid #e2e8f0",
                fontSize: 11,
                color: "#334155",
              }}
            >
              <div style={{ fontWeight: 600, marginBottom: 4 }}>当前装配体求解摘要</div>
              <div>状态: {solveReport.converged ? "已收敛" : "存在冲突"}</div>
              <div>最大残差: {solveReport.max_residual.toExponential(2)}</div>
              <div>
                剩余自由度: {solveReport.dof_remaining} / {solveReport.dof_total}
              </div>
              {solveReport.conflicting_constraints.length > 0 && (
                <div style={{ color: "#dc2626", marginTop: 4 }}>
                  冲突: {solveReport.conflicting_constraints.join("; ")}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </aside>
  );
};
