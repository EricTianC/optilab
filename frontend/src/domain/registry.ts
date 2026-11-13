import type { InstrumentKind, InstrumentNodeDTO, Pose6D } from "./types";

export interface PortTemplate {
  name: string;
  localPosition: [number, number, number];
  localDirection: [number, number, number];
}

export interface ParamFieldSchema {
  key: string;
  label: string;
  unit: string;
  step: number;
  min?: number;
  max?: number;
}

export interface ComponentMetadata {
  kind: InstrumentKind;
  label: string;
  shortTag: string;
  category: "Sources" | "Refractive" | "Detectors" | "Reflective" | "Modulators";
  accentColor: string;
  ports: PortTemplate[];
  defaultParams: Record<string, number>;
  paramFields: ParamFieldSchema[];
  footprintMm: { length: number; width: number };
}

export const COMPONENT_REGISTRY: Record<InstrumentKind, ComponentMetadata> = {
  laser: {
    kind: "laser",
    label: "激光器 (Laser)",
    shortTag: "LASER",
    category: "Sources",
    accentColor: "#dc2626",
    ports: [{ name: "out", localPosition: [0, 0, 0], localDirection: [1, 0, 0] }],
    defaultParams: { wavelength_nm: 632.8, waist_radius_mm: 0.5, m2: 1.0 },
    paramFields: [
      { key: "wavelength_nm", label: "波长 λ", unit: "nm", step: 10, min: 200, max: 2000 },
      { key: "waist_radius_mm", label: "束腰 w₀", unit: "mm", step: 0.05, min: 0.05, max: 10 },
      { key: "m2", label: "光束质量 M²", unit: "", step: 0.05, min: 1.0, max: 5.0 },
    ],
    footprintMm: { length: 46, width: 24 },
  },
  lens: {
    kind: "lens",
    label: "薄透镜 (Lens)",
    shortTag: "LENS",
    category: "Refractive",
    accentColor: "#0284c7",
    ports: [
      { name: "in", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] },
      { name: "out", localPosition: [0, 0, 0], localDirection: [1, 0, 0] },
    ],
    defaultParams: { focal_length_mm: 100.0, aperture_radius_mm: 12.7 },
    paramFields: [
      { key: "focal_length_mm", label: "焦距 f", unit: "mm", step: 10, min: -1000, max: 2000 },
      { key: "aperture_radius_mm", label: "通光半径", unit: "mm", step: 1, min: 2, max: 50 },
    ],
    footprintMm: { length: 8, width: 28 },
  },
  camera: {
    kind: "camera",
    label: "相机 (Camera)",
    shortTag: "CAM",
    category: "Detectors",
    accentColor: "#16a34a",
    ports: [{ name: "in", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] }],
    defaultParams: {
      aperture_radius_mm: 5.0,
      pixel_pitch_um: 3.45,
      exposure_gain: 1.0,
      bit_depth: 12.0,
      read_noise_e: 3.0,
      full_well_ke: 10.0,
      binning: 1.0,
    },
    paramFields: [
      { key: "aperture_radius_mm", label: "靶面半径", unit: "mm", step: 0.5, min: 1, max: 25 },
      { key: "pixel_pitch_um", label: "像元尺寸", unit: "μm", step: 0.5, min: 0.5, max: 30 },
      { key: "exposure_gain", label: "曝光增益", unit: "×", step: 0.1, min: 0.01, max: 20 },
      { key: "bit_depth", label: "ADC 位深", unit: "bit", step: 2, min: 6, max: 16 },
      { key: "read_noise_e", label: "读出噪声", unit: "e⁻", step: 0.5, min: 0, max: 100 },
      { key: "full_well_ke", label: "满阱容量", unit: "ke⁻", step: 1, min: 0.5, max: 200 },
      { key: "binning", label: "像素合并", unit: "×", step: 1, min: 1, max: 4 },
    ],
    footprintMm: { length: 24, width: 24 },
  },
  mirror: {
    kind: "mirror",
    label: "反射镜 (Mirror)",
    shortTag: "MIR",
    category: "Reflective",
    accentColor: "#d97706",
    ports: [{ name: "normal", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] }],
    defaultParams: { aperture_radius_mm: 12.7 },
    paramFields: [
      { key: "aperture_radius_mm", label: "镜面半径", unit: "mm", step: 1, min: 2, max: 50 },
    ],
    footprintMm: { length: 8, width: 28 },
  },
  slm: {
    kind: "slm",
    label: "空间光调制器 (SLM)",
    shortTag: "SLM",
    category: "Modulators",
    accentColor: "#7c3aed",
    ports: [
      { name: "in", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] },
      { name: "out", localPosition: [0, 0, 0], localDirection: [1, 0, 0] },
    ],
    defaultParams: { aperture_radius_mm: 8.0, pixel_pitch_um: 8.0 },
    paramFields: [
      { key: "aperture_radius_mm", label: "有效半径", unit: "mm", step: 0.5, min: 2, max: 20 },
      { key: "pixel_pitch_um", label: "像素间距", unit: "μm", step: 1, min: 3, max: 40 },
    ],
    footprintMm: { length: 12, width: 24 },
  },
};

export const COMPONENT_PALETTE_ORDER: InstrumentKind[] = [
  "laser",
  "lens",
  "camera",
  "mirror",
  "slm",
];

export function createNodeFromRegistry(
  kind: InstrumentKind,
  id: string,
  pose: Partial<Pose6D> = {},
  fixed = false
): InstrumentNodeDTO {
  const meta = COMPONENT_REGISTRY[kind];
  return {
    id,
    kind,
    pose: {
      x: pose.x ?? 0,
      y: pose.y ?? 0,
      z: pose.z ?? 100,
      rx: pose.rx ?? 0,
      ry: pose.ry ?? 0,
      rz: pose.rz ?? 0,
    },
    fixed,
    params: { ...meta.defaultParams },
  };
}

export function getWorldPort2D(
  node: InstrumentNodeDTO,
  portName: string
): { x: number; y: number; dx: number; dy: number } | null {
  const meta = COMPONENT_REGISTRY[node.kind];
  const tpl = meta.ports.find((p) => p.name === portName);
  if (!tpl) return null;
  const c = Math.cos(node.pose.rz);
  const s = Math.sin(node.pose.rz);
  const [lx, ly] = tpl.localPosition;
  const [dx0, dy0] = tpl.localDirection;
  return {
    x: node.pose.x + c * lx - s * ly,
    y: node.pose.y + s * lx + c * ly,
    dx: c * dx0 - s * dy0,
    dy: s * dx0 + c * dy0,
  };
}
