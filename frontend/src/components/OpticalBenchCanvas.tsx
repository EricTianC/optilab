import React, { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { Grid, Html, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { COMPONENT_REGISTRY, isLensKind, isPolarizationKind } from "../domain/registry";
import { wavelengthToColor, type BeamSamplePointDTO, type EscapedRayDTO, type InstrumentNodeDTO, type OpticalSegmentDTO } from "../domain/types";
import { useTheme } from "../hooks/useTheme";
import { useOpticalBenchStore } from "../store/useOpticalBenchStore";

function InstrumentMesh({
  node,
  selected,
  isDark,
  onSelect,
}: {
  node: InstrumentNodeDTO;
  selected: boolean;
  isDark: boolean;
  onSelect: () => void;
}) {
  const meta = COMPONENT_REGISTRY[node.kind];
  const color = meta.accentColor;
  const position: [number, number, number] = [node.pose.x, node.pose.z, -node.pose.y];
  const euler = useMemo(() => {
    const m = new THREE.Matrix4();
    const rx = new THREE.Matrix4().makeRotationX(node.pose.rx);
    const ry = new THREE.Matrix4().makeRotationY(node.pose.rz);
    const rz = new THREE.Matrix4().makeRotationZ(-node.pose.ry);
    m.multiplyMatrices(ry, rz).multiply(rx);
    return new THREE.Euler().setFromRotationMatrix(m);
  }, [node.pose.rx, node.pose.ry, node.pose.rz]);

  const apR = node.params.aperture_radius_mm ?? 12.7;
  const isLens = isLensKind(node.kind);
  const isPolarization = isPolarizationKind(node.kind);
  const focalLength = node.params.focal_length_mm ?? meta.defaultParams.focal_length_mm;
  const axisRad = THREE.MathUtils.degToRad(node.params.axis_angle_deg ?? meta.defaultParams.axis_angle_deg ?? 0);
  const partSuffix =
    `${isPolarization ? ` · ${meta.shortTag}` : ""}${isLens ? ` f=${focalLength}` : ""}`;

  return (
    <group
      position={position}
      rotation={euler}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
    >
      {/* Stainless steel optical post & pedestal base */}
      <mesh position={[0, -node.pose.z / 2, 0]}>
        <cylinderGeometry args={[3.5, 3.5, node.pose.z, 16]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.65} roughness={0.35} />
      </mesh>
      <mesh position={[0, -node.pose.z + 2.5, 0]}>
        <cylinderGeometry args={[9.5, 9.5, 5, 20]} />
        <meshStandardMaterial color="#475569" metalness={0.5} roughness={0.45} />
      </mesh>

      {/* Optical body */}
      {isLens ? (
        <group>
          <mesh rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[apR, apR, 3.5, 36]} />
            <meshPhysicalMaterial color={node.kind === "lens" ? "#38bdf8" : color} transparent opacity={0.55} roughness={0.1} metalness={0.05} />
          </mesh>
          <mesh rotation={[0, Math.PI / 2, 0]}>
            <torusGeometry args={[apR + 1.5, 1.5, 12, 36]} />
            <meshStandardMaterial color={selected ? "#2563eb" : "#334155"} metalness={0.6} roughness={0.35} />
          </mesh>
          {node.kind !== "lens" && (
            <mesh rotation={[0, 0, Math.PI / 2]}>
              <cylinderGeometry args={[apR + 2, apR + 2, node.kind === "collimator" ? 8 : 6, 36, 1, true]} />
              <meshStandardMaterial color={selected ? "#2563eb" : color} side={THREE.DoubleSide} metalness={0.5} roughness={0.35} />
            </mesh>
          )}
        </group>
      ) : node.kind === "mirror" ? (
        <group>
          <mesh position={[1.5, 0, 0]}>
            <boxGeometry args={[3, apR * 2, apR * 2]} />
            <meshStandardMaterial color="#475569" metalness={0.5} roughness={0.4} />
          </mesh>
          <mesh position={[-0.2, 0, 0]}>
            <boxGeometry args={[0.8, apR * 1.9, apR * 1.9]} />
            <meshStandardMaterial color={selected ? "#2563eb" : "#eab308"} metalness={0.9} roughness={0.1} />
          </mesh>
        </group>
      ) : node.kind === "laser" ? (
        <group>
          <mesh position={[-22, 0, 0]}>
            <boxGeometry args={[44, 22, 22]} />
            <meshStandardMaterial color={selected ? "#1e40af" : "#334155"} metalness={0.45} roughness={0.4} />
          </mesh>
          <mesh position={[1, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[4, 4, 4, 16]} />
            <meshStandardMaterial color="#dc2626" />
          </mesh>
        </group>
      ) : node.kind === "slm" ? (
        <group>
          <mesh>
            <boxGeometry args={[6, 26, 30]} />
            <meshStandardMaterial color={selected ? "#2563eb" : "#4c1d95"} metalness={0.45} roughness={0.35} />
          </mesh>
          <mesh position={[-3.3, 0, 0]}>
            <boxGeometry args={[1.0, 18, 22]} />
            <meshStandardMaterial color="#a855f7" metalness={0.75} roughness={0.18} />
          </mesh>
        </group>
      ) : node.kind === "beamsplitter" ? (
        <group>
          <mesh>
            <boxGeometry args={[3.0, apR * 1.9, apR * 1.9]} />
            <meshPhysicalMaterial color="#38bdf8" transparent opacity={0.42} roughness={0.08} metalness={0.1} />
          </mesh>
          <mesh>
            <boxGeometry args={[3.4, apR * 2.0, 1.5]} />
            <meshStandardMaterial color={selected ? "#2563eb" : "#0284c7"} metalness={0.5} roughness={0.35} />
          </mesh>
        </group>
      ) : isPolarization ? (
        <group>
          <mesh rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[apR, apR, 2, 36]} />
            <meshPhysicalMaterial color={color} transparent opacity={node.kind === "polarizer" ? 0.7 : 0.45} roughness={0.15} />
          </mesh>
          <mesh rotation={[0, Math.PI / 2, 0]}>
            <torusGeometry args={[apR + 1.2, 1.2, 12, 36]} />
            <meshStandardMaterial color={selected ? "#2563eb" : color} metalness={0.6} roughness={0.35} />
          </mesh>
          {/* CAD +Y maps to scene -Z. Positive axis rotation about +X points toward CAD +Z. */}
          <group rotation={[axisRad, 0, 0]}>
            <mesh position={[-1.2, 0, 0]}>
              <boxGeometry args={[0.25, Math.min(0.45, apR * 0.32), apR * 1.65]} />
              <meshBasicMaterial color="#f8fafc" />
            </mesh>
            {node.kind === "polarizer" && [-0.45, 0.45].map((offset) => (
              <mesh key={offset} position={[-1.2, offset * apR, 0]}>
                <boxGeometry args={[0.25, Math.min(0.35, apR * 0.24), apR * 1.35]} />
                <meshBasicMaterial color="#f8fafc" />
              </mesh>
            ))}
            {node.kind === "quarter_wave_plate" && (
              <mesh position={[-1.2, 0, 0]}>
                <boxGeometry args={[0.16, apR * 1.2, Math.min(0.28, apR * 0.2)]} />
                <meshBasicMaterial color="#c7d2fe" />
              </mesh>
            )}
          </group>
        </group>
      ) : node.kind === "aperture" ? (
        <group>
          <mesh rotation={[0, Math.PI / 2, 0]}>
            <ringGeometry args={[Math.min(apR, 14), Math.max(apR + 5, 16), 32]} />
            <meshStandardMaterial color={selected ? "#2563eb" : "#0f766e"} side={THREE.DoubleSide} metalness={0.4} roughness={0.5} />
          </mesh>
        </group>
      ) : (
        <group>
          <mesh>
            <boxGeometry args={[18, 22, 22]} />
            <meshStandardMaterial color={selected ? "#2563eb" : color} metalness={0.35} roughness={0.4} />
          </mesh>
          <mesh position={[-9.5, 0, 0]}>
            <boxGeometry args={[1.5, 12, 12]} />
            <meshStandardMaterial color="#0f172a" roughness={0.2} />
          </mesh>
        </group>
      )}

      <LabelSprite
        text={`${node.id}${partSuffix}`}
        borderColor={selected ? (isDark ? "#38bdf8" : "#2563eb") : isDark ? "#334155" : "#94a3b8"}
        bg={selected ? (isDark ? "#132a3e" : "#eff6ff") : isDark ? "#12171f" : "#ffffff"}
        textColor={selected ? (isDark ? "#7dd3fc" : "#1d4ed8") : isDark ? "#e6edf6" : "#0f172a"}
        yOffset={apR + 15}
      />
    </group>
  );
}

function LabelSprite({
  text,
  borderColor,
  bg,
  textColor,
  yOffset,
}: {
  text: string;
  borderColor: string;
  bg: string;
  textColor: string;
  yOffset: number;
}) {
  const texture = useMemo(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.fillStyle = bg;
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.roundRect(4, 4, 248, 56, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = textColor;
      ctx.font = "bold 25px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, 128, 34, 230);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    return tex;
  }, [text, borderColor, bg, textColor]);

  return (
    <sprite position={[0, yOffset, 0]} scale={[44, 11, 1]}>
      <spriteMaterial map={texture} transparent depthTest={false} />
    </sprite>
  );
}

function GaussianBeamEnvelope({
  segments,
  samples,
  beamColor,
}: {
  segments: OpticalSegmentDTO[];
  samples: BeamSamplePointDTO[];
  beamColor: string;
}) {
  const segmentLines = useMemo(
    () =>
      segments.map((seg) => [
        [seg.start_mm[0], seg.start_mm[2], -seg.start_mm[1]] as [number, number, number],
        [seg.end_mm[0], seg.end_mm[2], -seg.end_mm[1]] as [number, number, number],
      ]),
    [segments]
  );
  const envelopeGeometry = useMemo(() => {
    if (samples.length < 2) return null;
    const radialSegs = 20;
    const positions: number[] = [];
    const indices: number[] = [];

    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      const p = new THREE.Vector3(s.position_mm[0], s.position_mm[2], -s.position_mm[1]);
      const prev = samples[Math.max(0, i - 1)];
      const next = samples[Math.min(samples.length - 1, i + 1)];
      const tangent = new THREE.Vector3(
        next.position_mm[0] - prev.position_mm[0],
        next.position_mm[2] - prev.position_mm[2],
        -(next.position_mm[1] - prev.position_mm[1])
      ).normalize();
      if (tangent.lengthSq() < 1e-8) tangent.set(1, 0, 0);

      const up = new THREE.Vector3(0, 1, 0);
      if (Math.abs(tangent.dot(up)) > 0.95) up.set(1, 0, 0);
      const binorm = new THREE.Vector3().crossVectors(tangent, up).normalize();
      const norm = new THREE.Vector3().crossVectors(binorm, tangent).normalize();

      const rx = Math.max(s.wx_mm * 4.0, 0.35);
      const ry = Math.max(s.wy_mm * 4.0, 0.35);

      for (let j = 0; j <= radialSegs; j++) {
        const theta = (2 * Math.PI * j) / radialSegs;
        const offset = new THREE.Vector3()
          .addScaledVector(binorm, rx * Math.cos(theta))
          .addScaledVector(norm, ry * Math.sin(theta));
        positions.push(p.x + offset.x, p.y + offset.y, p.z + offset.z);
      }
    }

    const ringStride = radialSegs + 1;
    for (let i = 0; i < samples.length - 1; i++) {
      const bCurr = samples[i].branch_id ?? "main";
      const bNext = samples[i + 1].branch_id ?? "main";
      if (bCurr !== bNext) continue;
      for (let j = 0; j < radialSegs; j++) {
        const a = i * ringStride + j;
        const b = (i + 1) * ringStride + j;
        const c = (i + 1) * ringStride + (j + 1);
        const d = i * ringStride + (j + 1);
        indices.push(a, b, d, b, c, d);
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geom.setIndex(indices);
    geom.computeVertexNormals();
    return geom;
  }, [samples]);

  return (
    <group>
      {segmentLines.map((pts, idx) => (
        <Line key={idx} points={pts} color={beamColor} lineWidth={2.2} />
      ))}
      {envelopeGeometry && (
        <mesh geometry={envelopeGeometry}>
          <meshBasicMaterial color={beamColor} transparent opacity={0.22} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
      )}
    </group>
  );
}

function BranchLabel({ position, escaped, children }: {
  position: THREE.Vector3 | [number, number, number];
  escaped?: boolean;
  children: React.ReactNode;
}) {
  return (
    <Html position={position} center zIndexRange={[2, 1]} style={{ pointerEvents: "none" }}>
      <div style={{
        transform: `translateY(${escaped ? -14 : 14}px)`,
        padding: "2px 6px",
        background: "var(--surface-elevated)",
        border: "1px solid var(--border-strong)",
        borderRadius: 4,
        color: escaped ? "var(--warn)" : "var(--ok)",
        fontSize: 10.5,
        fontWeight: 600,
        whiteSpace: "nowrap",
      }}>
        {children}
      </div>
    </Html>
  );
}

function EscapedRayTail({ ray }: { ray: EscapedRayDTO }) {
  const geometry = useMemo(() => {
    const start = new THREE.Vector3(ray.start_mm[0], ray.start_mm[2], -ray.start_mm[1]);
    const end = new THREE.Vector3(ray.end_mm[0], ray.end_mm[2], -ray.end_mm[1]);
    const direction = end.clone().sub(start);
    const length = direction.length();
    if (length < 1e-6) return null;
    direction.divideScalar(length);
    const headLength = Math.min(8, length * 0.2);
    const tip = start.clone().lerp(end, 0.64);
    return {
      start,
      end,
      tip,
      headLength,
      position: tip.clone().addScaledVector(direction, -headLength / 2),
      rotation: new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction),
    };
  }, [ray]);
  if (!geometry) return null;

  return (
    <group>
      <Line points={[geometry.start, geometry.end]} color="#b45309" lineWidth={2} dashed dashSize={8} gapSize={5} />
      <mesh position={geometry.position} quaternion={geometry.rotation}>
        <coneGeometry args={[geometry.headLength / 3, geometry.headLength, 12]} />
        <meshBasicMaterial color="#b45309" />
      </mesh>
      <BranchLabel position={geometry.tip} escaped>{ray.branch_id} · 逸出</BranchLabel>
    </group>
  );
}

export const OpticalBenchCanvas: React.FC = () => {
  const { project, segments, escapedRays, beamSamples, selectedNodeId, selectNode } = useOpticalBenchStore();
  const { isDark } = useTheme();
  const laserNode = project.nodes.find((n) => n.kind === "laser");
  const beamColor = wavelengthToColor(laserNode?.params.wavelength_nm ?? 632.8);
  const gridPitchMm = project.bench.gridPitchMm;
  const detectedSegments = useMemo(() => {
    const cameraIds = new Set(project.nodes.filter((node) => node.kind === "camera").map((node) => node.id));
    return segments.filter((segment) => cameraIds.has(segment.to_node_id));
  }, [project.nodes, segments]);

  const bgHex = isDark ? "#0b0f14" : "#edf1f5";
  const plateHex = isDark ? "#171d27" : "#dce3ec";

  return (
    <div style={{ width: "100%", height: "100%", background: bgHex, position: "relative" }}>
      <Canvas
        camera={{ position: [260, 260, 260], fov: 40, near: 1, far: 5000 }}
        onPointerMissed={() => selectNode(null)}
      >
        <color attach="background" args={[bgHex]} />
        <ambientLight intensity={isDark ? 0.55 : 0.9} />
        <directionalLight position={[300, 500, 250]} intensity={isDark ? 1.35 : 1.1} />
        <directionalLight position={[-250, 200, -250]} intensity={isDark ? 0.7 : 0.5} />

        {/* Machined / dark-anodized optical breadboard */}
        <mesh position={[0, -6, 0]}>
          <boxGeometry args={[project.bench.widthMm, 12, project.bench.heightMm]} />
          <meshStandardMaterial color={plateHex} metalness={isDark ? 0.45 : 0.2} roughness={isDark ? 0.5 : 0.65} />
        </mesh>
        <Grid
          position={[0, 0.2, 0]}
          args={[project.bench.widthMm, project.bench.heightMm]}
          cellSize={gridPitchMm}
          sectionSize={gridPitchMm * 4}
          cellColor={isDark ? "#232e40" : "#cbd5e1"}
          sectionColor={isDark ? "#384963" : "#94a3b8"}
          fadeDistance={2000}
        />

        {project.nodes.map((node) => (
          <InstrumentMesh
            key={node.id}
            node={node}
            selected={node.id === selectedNodeId}
            isDark={isDark}
            onSelect={() => selectNode(node.id)}
          />
        ))}
        <GaussianBeamEnvelope segments={segments} samples={beamSamples} beamColor={beamColor} />
        {escapedRays.map((ray) => (
          <EscapedRayTail key={`escaped:${ray.from_node_id}:${ray.branch_id}`} ray={ray} />
        ))}
        {detectedSegments.map((segment, index) => (
          <BranchLabel key={`detected:${index}`} position={[
            (segment.start_mm[0] + segment.end_mm[0]) / 2,
            (segment.start_mm[2] + segment.end_mm[2]) / 2,
            -(segment.start_mm[1] + segment.end_mm[1]) / 2,
          ]}>
            {segment.branch_id ?? "main"} · 到达 {segment.to_node_id}
          </BranchLabel>
        ))}
        <OrbitControls target={[0, 80, 0]} makeDefault />
      </Canvas>

      <div
        role="status"
        className="hud-pill tabular"
        style={{ position: "absolute", top: 10, right: 10, zIndex: 3, fontWeight: 600 }}
      >
        <span style={{ color: "var(--ok)" }}>命中 {detectedSegments.length}</span>
        {escapedRays.length > 0 && (
          <span style={{ color: "var(--warn)" }}>· 逸出 {escapedRays.length}</span>
        )}
      </div>

      <div
        className="hud-pill tabular"
        style={{ position: "absolute", bottom: 10, left: 10, pointerEvents: "none" }}
      >
        <span>3D 视口 · 螺孔 {gridPitchMm} mm · 包络 4×</span>
      </div>
    </div>
  );
};
