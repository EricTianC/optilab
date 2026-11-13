import React, { useEffect, useRef, useState } from "react";
import { AnalysisDrawer } from "./components/AnalysisDrawer";
import { OpticalBenchCanvas } from "./components/OpticalBenchCanvas";
import { PropertyManager } from "./components/PropertyManager";
import { Schematic2DCanvas } from "./components/Schematic2DCanvas";
import { describeConstraint } from "./domain/commands";
import { COMPONENT_PALETTE_ORDER, COMPONENT_REGISTRY } from "./domain/registry";
import type { ProjectTemplateId } from "./domain/types";
import { useOpticalBenchStore } from "./store/useOpticalBenchStore";

const toolBtnStyle = (active: boolean): React.CSSProperties => ({
  padding: "4px 10px",
  borderRadius: 4,
  border: `1px solid ${active ? "#2563eb" : "#cbd5e1"}`,
  background: active ? "#eff6ff" : "#ffffff",
  color: active ? "#1d4ed8" : "#334155",
  fontWeight: active ? 600 : 500,
  fontSize: 11.5,
  cursor: "pointer",
  whiteSpace: "nowrap",
});

export default function App() {
  const {
    projectId,
    project,
    savedProjects,
    revision,
    undoCount,
    redoCount,
    wsConnected,
    activeTool,
    placingKind,
    viewMode,
    selectedNodeId,
    selectedConstraintId,
    isSolving,
    errorMsg,
    connectSessionWs,
    setTool,
    setViewMode,
    selectNode,
    selectConstraint,
    toggleConstraintEnabled,
    undo,
    redo,
    createNewProject,
    renameProject,
    openSavedProject,
    duplicateProject,
    deleteSavedProject,
    importProjectJson,
    solveAndSimulate,
  } = useOpticalBenchStore();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [editingName, setEditingName] = useState(false);
  const [nameDraft, setNameDraft] = useState(project.name);
  const [showNewModal, setShowNewModal] = useState(false);
  const [showProjectsModal, setShowProjectsModal] = useState(false);
  const [newProjName, setNewProjName] = useState("新建光路 1");
  const [newProjTemplate, setNewProjTemplate] = useState<ProjectTemplateId>("empty");
  const [newProjPitch, setNewProjPitch] = useState<number>(25.0);

  useEffect(() => {
    if (!editingName) setNameDraft(project.name);
  }, [project.name, editingName]);

  useEffect(() => {
    connectSessionWs();
  }, [connectSessionWs]);
  // Desktop CAD keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "SELECT" || target.tagName === "TEXTAREA")) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redo();
      } else if (e.key.toLowerCase() === "v") {
        setTool("select");
      } else if (e.key.toLowerCase() === "w") {
        setTool("connect_coaxial");
      } else if (e.key.toLowerCase() === "d") {
        setTool("dimension");
      } else if (e.key === "Escape") {
        setTool("select");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [undo, redo, setTool]);

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(project, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${project.name || "optilab-project"}.optilab.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", width: "100vw", height: "100vh", background: "#f4f6f9" }}>
      {/* Top Command Ribbon */}
      <header
        style={{
          minHeight: 44,
          padding: "5px 12px",
          background: "#ffffff",
          borderBottom: "1px solid #cbd5e1",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          flexShrink: 0,
        }}
      >
        {/* Left: Brand & File/History Actions */}
        {/* Left: Brand, Active Project Name (inline rename), New / Library, Undo/Redo */}
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontWeight: 700, fontSize: 13.5, color: "#0f172a" }}>OptiLab</span>
          <span
            title={wsConnected ? "已连接协作会话 (WebSocket 实时同步)" : "离线 / 重连中"}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              padding: "2px 6px",
              borderRadius: 10,
              fontSize: 10.5,
              fontWeight: 600,
              background: wsConnected ? "#f0fdf4" : "#fef2f2",
              color: wsConnected ? "#15803d" : "#b91c1c",
              border: `1px solid ${wsConnected ? "#bbf7d0" : "#fecaca"}`,
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: wsConnected ? "#16a34a" : "#dc2626",
              }}
            />
            #{revision}
          </span>

          {editingName ? (
            <input
              autoFocus
              aria-label="项目名称"
              value={nameDraft}
              onChange={(e) => setNameDraft(e.target.value)}
              onBlur={() => {
                setEditingName(false);
                if (nameDraft.trim() && nameDraft.trim() !== project.name) {
                  renameProject(nameDraft.trim());
                } else {
                  setNameDraft(project.name);
                }
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.currentTarget as HTMLInputElement).blur();
                if (e.key === "Escape") {
                  setNameDraft(project.name);
                  setEditingName(false);
                }
              }}
              style={{
                width: 170,
                padding: "3px 7px",
                borderRadius: 4,
                border: "1.5px solid #2563eb",
                fontSize: 12,
                fontWeight: 600,
                color: "#0f172a",
              }}
            />
          ) : (
            <button
              onClick={() => {
                setNameDraft(project.name);
                setEditingName(true);
              }}
              title="点击重命名当前光路工程"
              style={{
                maxWidth: 180,
                padding: "3px 8px",
                borderRadius: 4,
                border: "1px solid #cbd5e1",
                background: "#f8fafc",
                color: "#0f172a",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              {project.name} ✎
            </button>
          )}

          <button
            onClick={() => {
              setNewProjName(`光路工程 ${savedProjects.length + 1}`);
              setShowNewModal(true);
            }}
            style={toolBtnStyle(false)}
          >
            新建
          </button>
          <button onClick={() => setShowProjectsModal(true)} style={toolBtnStyle(false)}>
            项目 ({savedProjects.length || 1})
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              void file.text().then(importProjectJson);
              e.target.value = "";
            }}
          />
          <span style={{ color: "#cbd5e1" }}>|</span>
          <button onClick={undo} disabled={undoCount === 0} style={{ ...toolBtnStyle(false), opacity: undoCount ? 1 : 0.45 }}>
            撤销 ({undoCount})
          </button>
          <button onClick={redo} disabled={redoCount === 0} style={{ ...toolBtnStyle(false), opacity: redoCount ? 1 : 0.45 }}>
            重做
          </button>
        </div>

        {/* Center: CAD Interaction Tools */}
        <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
          <button onClick={() => setTool("select")} style={toolBtnStyle(activeTool === "select")}>
            选择 (V)
          </button>
          <button onClick={() => setTool("connect_coaxial")} style={toolBtnStyle(activeTool === "connect_coaxial")}>
            共轴连线 (W)
          </button>
          <button onClick={() => setTool("dimension")} style={toolBtnStyle(activeTool === "dimension")}>
            智能尺寸 (D)
          </button>
        </div>

        {/* Right: Compact View Switcher (2D primary + 3D preview) & Solve Action */}
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div style={{ display: "flex", border: "1px solid #cbd5e1", borderRadius: 4, overflow: "hidden" }}>
            {(
              [
                ["2d", "2D"],
                ["split", "2D+3D"],
                ["3d", "3D 预览"],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                onClick={() => setViewMode(mode)}
                style={{
                  padding: "4px 8px",
                  border: "none",
                  background: viewMode === mode ? "#2563eb" : "#ffffff",
                  color: viewMode === mode ? "#ffffff" : "#334155",
                  fontSize: 11,
                  fontWeight: viewMode === mode ? 600 : 500,
                  cursor: "pointer",
                }}
              >
                {label}
              </button>
            ))}
          </div>
          <button
            onClick={() => void solveAndSimulate()}
            disabled={isSolving}
            style={{
              padding: "5px 12px",
              borderRadius: 4,
              border: "none",
              background: "#0f172a",
              color: "#ffffff",
              fontWeight: 600,
              fontSize: 11.5,
              cursor: "pointer",
            }}
          >
            {isSolving ? "求解中..." : "求解 & 仿真"}
          </button>
        </div>
      </header>

      {errorMsg && (
        <div style={{ padding: "5px 14px", background: "#fef2f2", borderBottom: "1px solid #fecaca", color: "#b91c1c", fontSize: 12 }}>
          {errorMsg}
        </div>
      )}

      {/* Middle 3-Column Area */}
      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        {/* Left Dock: Component Palette + SolidWorks FeatureManager Tree */}
        <aside
          style={{
            width: "clamp(185px, 18vw, 240px)",
            flexShrink: 0,
            background: "#ffffff",
            borderRight: "1px solid #cbd5e1",
            display: "flex",
            flexDirection: "column",
            overflowY: "auto",
          }}
        >
          {/* Palette */}
          <div style={{ padding: "8px 10px", borderBottom: "1px solid #e2e8f0" }}>
            <div
              style={{
                fontSize: 11,
                fontWeight: 700,
                color: "#475569",
                marginBottom: 6,
                textTransform: "uppercase",
              }}
            >
              元件库 · 点击后放置于 2D 平台
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
              {COMPONENT_PALETTE_ORDER.map((kind) => {
                const meta = COMPONENT_REGISTRY[kind];
                const isPlacing = activeTool === "place" && placingKind === kind;
                return (
                  <button
                    key={kind}
                    onClick={() => setTool("place", kind)}
                    style={{
                      padding: "6px 6px",
                      borderRadius: 4,
                      border: `1px solid ${isPlacing ? "#2563eb" : "#cbd5e1"}`,
                      background: isPlacing ? "#eff6ff" : "#f8fafc",
                      color: isPlacing ? "#1d4ed8" : "#0f172a",
                      fontSize: 11,
                      fontWeight: 600,
                      textAlign: "left",
                      cursor: "pointer",
                      display: "flex",
                      alignItems: "center",
                      gap: 5,
                    }}
                  >
                    <span
                      style={{
                        width: 8,
                        height: 8,
                        borderRadius: "50%",
                        background: meta.accentColor,
                        flexShrink: 0,
                      }}
                    />
                    <span>{meta.shortTag}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* FeatureManager Tree: Nodes */}
          <div style={{ padding: "8px 10px", borderBottom: "1px solid #e2e8f0" }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 6 }}>
              装配体元件 ({project.nodes.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {project.nodes.map((n) => {
                const isSel = n.id === selectedNodeId;
                return (
                  <button
                    key={n.id}
                    onClick={() => selectNode(n.id)}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      padding: "4px 8px",
                      borderRadius: 4,
                      border: `1px solid ${isSel ? "#2563eb" : "transparent"}`,
                      background: isSel ? "#eff6ff" : "transparent",
                      color: isSel ? "#1d4ed8" : "#0f172a",
                      fontSize: 11.5,
                      cursor: "pointer",
                    }}
                  >
                    <span>
                      <strong>{n.id}</strong>{" "}
                      <span style={{ color: "#64748b", fontSize: 10.5 }}>({n.kind})</span>
                    </span>
                    <span style={{ fontSize: 10.5, color: "#64748b" }}>
                      {n.fixed ? "固定" : `${n.pose.x.toFixed(0)},${n.pose.y.toFixed(0)}`}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* FeatureManager Tree: Constraints */}
          <div style={{ padding: "8px 10px", flex: 1 }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 6 }}>
              几何配合约束 ({project.constraints.length})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {project.constraints.map((c) => {
                const isSel = c.id === selectedConstraintId;
                return (
                  <div
                    key={c.id}
                    onClick={() => selectConstraint(c.id)}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 6,
                      padding: "4px 6px",
                      borderRadius: 4,
                      border: `1px solid ${isSel ? "#2563eb" : "transparent"}`,
                      background: isSel ? "#eff6ff" : "transparent",
                      color: c.enabled ? "#0f172a" : "#94a3b8",
                      fontSize: 11,
                      cursor: "pointer",
                      textDecoration: c.enabled ? "none" : "line-through",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={c.enabled}
                      onClick={(e) => e.stopPropagation()}
                      onChange={() => toggleConstraintEnabled(c.id)}
                    />
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {describeConstraint(c)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </aside>

        {/* Center Main Viewport (2D Schematic / 3D Assembly / Split View) */}
        <main style={{ flex: 1, minWidth: 200, display: "flex", minHeight: 0 }}>
          {(viewMode === "2d" || viewMode === "split") && (
            <div
              style={{
                flex: 1,
                minWidth: 0,
                height: "100%",
                borderRight: viewMode === "split" ? "1px solid #cbd5e1" : "none",
              }}
            >
              <Schematic2DCanvas />
            </div>
          )}
          {(viewMode === "3d" || viewMode === "split") && (
            <div style={{ flex: 1, minWidth: 0, height: "100%" }}>
              <OpticalBenchCanvas />
            </div>
          )}
        </main>

        {/* Right Dock: PropertyManager */}
        <PropertyManager />
      </div>

      {/* Bottom Qucs-S Collapsible Analysis Drawer */}
      <AnalysisDrawer />

      {/* New Project Modal */}
      {showNewModal && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(15, 23, 42, 0.35)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 50,
          }}
          onClick={() => setShowNewModal(false)}
        >
          <form
            onClick={(e) => e.stopPropagation()}
            onSubmit={(e) => {
              e.preventDefault();
              const clean = newProjName.trim();
              if (!clean) return;
              createNewProject(clean, newProjTemplate, newProjPitch);
              setShowNewModal(false);
            }}
            style={{
              width: 380,
              background: "#ffffff",
              borderRadius: 8,
              border: "1px solid #cbd5e1",
              boxShadow: "0 16px 40px rgba(15, 23, 42, 0.18)",
              padding: 18,
              display: "flex",
              flexDirection: "column",
              gap: 12,
            }}
          >
            <div style={{ fontSize: 15, fontWeight: 700, color: "#0f172a" }}>新建光路工程</div>
            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
              <span style={{ color: "#475569", fontWeight: 600 }}>工程名称</span>
              <input
                autoFocus
                aria-label="新建工程名称"
                type="text"
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                style={{
                  padding: "6px 8px",
                  borderRadius: 4,
                  border: "1px solid #cbd5e1",
                  fontSize: 13,
                }}
              />
            </label>

            <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12 }}>
              <span style={{ color: "#475569", fontWeight: 600 }}>起始模板</span>
              {(
                [
                  ["empty", "空白光学平台 (从零放置仪器)"],
                  ["laser_lens_camera", "激光-透镜-相机聚焦模板"],
                  ["4f_folded", "4f 折转成像模板"],
                ] as const
              ).map(([tpl, label]) => (
                <label
                  key={tpl}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
                    padding: "6px 8px",
                    borderRadius: 4,
                    border: `1px solid ${newProjTemplate === tpl ? "#2563eb" : "#e2e8f0"}`,
                    background: newProjTemplate === tpl ? "#eff6ff" : "#f8fafc",
                    cursor: "pointer",
                  }}
                >
                  <input
                    type="radio"
                    name="proj_tpl"
                    checked={newProjTemplate === tpl}
                    onChange={() => setNewProjTemplate(tpl)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>

            <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
              <span style={{ color: "#475569", fontWeight: 600 }}>平台螺孔规范</span>
              <select
                value={newProjPitch}
                onChange={(e) => setNewProjPitch(Number(e.target.value))}
                style={{ padding: "5px 8px", borderRadius: 4, border: "1px solid #cbd5e1", fontSize: 12 }}
              >
                <option value={25}>公制 M6 螺孔阵列 (25.0 mm)</option>
                <option value={25.4}>英制 1/4-20 螺孔阵列 (25.4 mm / 1 inch)</option>
              </select>
            </label>

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
              <button type="button" onClick={() => setShowNewModal(false)} style={toolBtnStyle(false)}>
                取消
              </button>
              <button
                type="submit"
                style={{
                  padding: "5px 14px",
                  borderRadius: 4,
                  border: "none",
                  background: "#2563eb",
                  color: "#ffffff",
                  fontWeight: 600,
                  fontSize: 12,
                  cursor: "pointer",
                }}
              >
                创建工程
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Saved Projects Library Modal */}
      {showProjectsModal && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(15, 23, 42, 0.35)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 50,
          }}
          onClick={() => setShowProjectsModal(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: 520,
              maxHeight: "75vh",
              background: "#ffffff",
              borderRadius: 8,
              border: "1px solid #cbd5e1",
              boxShadow: "0 16px 40px rgba(15, 23, 42, 0.18)",
              padding: 16,
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div style={{ fontSize: 15, fontWeight: 700, color: "#0f172a" }}>光路工程库</div>
              <div style={{ display: "flex", gap: 6 }}>
                <button onClick={() => duplicateProject()} style={toolBtnStyle(false)}>
                  另存副本
                </button>
                <button onClick={handleExportJson} style={toolBtnStyle(false)}>
                  导出 JSON
                </button>
                <button onClick={() => fileInputRef.current?.click()} style={toolBtnStyle(false)}>
                  导入 JSON
                </button>
              </div>
            </div>

            <div style={{ overflowY: "auto", display: "flex", flexDirection: "column", gap: 6, maxHeight: 340 }}>
              {savedProjects.map((item) => {
                const isCur = item.project_id === projectId;
                return (
                  <div
                    key={item.project_id}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      padding: "8px 10px",
                      borderRadius: 6,
                      border: `1px solid ${isCur ? "#2563eb" : "#e2e8f0"}`,
                      background: isCur ? "#eff6ff" : "#f8fafc",
                    }}
                  >
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 600, color: "#0f172a" }}>
                        {item.name} {isCur && <span style={{ fontSize: 11, color: "#2563eb" }}>[当前]</span>}
                      </div>
                      <div style={{ fontSize: 11, color: "#64748b" }}>
                        ID: {item.project_id} · {item.node_count} 元件 · {item.constraint_count} 约束
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 6 }}>
                      {!isCur && (
                        <>
                          <button
                            onClick={() => {
                              openSavedProject(item.project_id);
                              setShowProjectsModal(false);
                            }}
                            style={toolBtnStyle(true)}
                          >
                            打开
                          </button>
                          <button
                            onClick={() => deleteSavedProject(item.project_id)}
                            style={{
                              padding: "4px 8px",
                              borderRadius: 4,
                              border: "1px solid #fecaca",
                              background: "#fef2f2",
                              color: "#dc2626",
                              fontSize: 11.5,
                              cursor: "pointer",
                            }}
                          >
                            删除
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button onClick={() => setShowProjectsModal(false)} style={toolBtnStyle(false)}>
                关闭
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
