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
  control?: "checkbox";
  help?: string;
}

export interface ComponentMetadata {
  kind: InstrumentKind;
  label: string;
  shortTag: string;
  category: "Sources" | "Refractive" | "Detectors" | "Reflective" | "Modulators" | "Polarization";
  accentColor: string;
  ports: PortTemplate[];
  defaultParams: Record<string, number>;
  paramFields: ParamFieldSchema[];
  footprintMm: { length: number; width: number };
}

const STRAIGHT_THROUGH_PORTS: PortTemplate[] = [
  { name: "in", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] },
  { name: "out", localPosition: [0, 0, 0], localDirection: [1, 0, 0] },
];
const LENS_FIELDS: ParamFieldSchema[] = [
  { key: "focal_length_mm", label: "焦距 f", unit: "mm", step: 1, min: -1000, max: 2000 },
  { key: "aperture_radius_mm", label: "通光半径", unit: "mm", step: 0.1, min: 2, max: 50 },
];
const PLATE_APERTURE_FIELD: ParamFieldSchema = {
  key: "aperture_radius_mm", label: "通光半径", unit: "mm", step: 0.1, min: 0.1, max: 50,
};
const LOCAL_AXIS_HELP = "0° 沿局部 +Y 的横向投影；正角绕光束传播方向按右手定则旋转。";
const WAVE_PLATE_FIELDS: ParamFieldSchema[] = [
  PLATE_APERTURE_FIELD,
  { key: "axis_angle_deg", label: "快轴角度", unit: "°", step: 1, min: -180, max: 180, help: LOCAL_AXIS_HELP },
  { key: "retardance_deg", label: "慢轴相对快轴相位延迟", unit: "°", step: 1, min: -720, max: 720 },
];

export function isLensKind(kind: InstrumentKind): boolean {
  return kind === "lens" || kind === "collimator" || kind === "collector";
}

export function isPolarizationKind(kind: InstrumentKind): boolean {
  return kind === "polarizer" || kind === "half_wave_plate" || kind === "quarter_wave_plate";
}

export const COMPONENT_REGISTRY: Record<InstrumentKind, ComponentMetadata> = {
  laser: {
    kind: "laser",
    label: "激光器 (Laser)",
    shortTag: "LASER",
    category: "Sources",
    accentColor: "#dc2626",
    ports: [{ name: "out", localPosition: [0, 0, 0], localDirection: [1, 0, 0] }],
    defaultParams: {
      wavelength_nm: 632.8,
      waist_radius_mm: 0.5,
      m2: 1.0,
      power_mw: 10.0,
      polarization_angle_deg: 0,
      polarization_phase_deg: 0,
    },
    paramFields: [
      { key: "wavelength_nm", label: "波长 λ", unit: "nm", step: 10, min: 200, max: 2000 },
      { key: "waist_radius_mm", label: "束腰 w₀", unit: "mm", step: 0.0001, min: 0.0001, max: 10 },
      { key: "m2", label: "光束质量 M²", unit: "", step: 0.05, min: 1.0, max: 5.0 },
      { key: "power_mw", label: "光功率 P", unit: "mW", step: 1.0, min: 0.001, max: 100000 },
      { key: "polarization_angle_deg", label: "偏振振幅角 θ", unit: "°", step: 1, min: -180, max: 180, help: LOCAL_AXIS_HELP },
      { key: "polarization_phase_deg", label: "第二横向分量相对相位 δ", unit: "°", step: 1, min: -360, max: 360, help: "Jones 电场为 [cos θ, sin θ · exp(iδ)]；θ = 45°、δ = ±90° 时为圆偏振。" },
    ],
    footprintMm: { length: 46, width: 24 },
  },
  lens: {
    kind: "lens",
    label: "薄透镜 (Lens)",
    shortTag: "LENS",
    category: "Refractive",
    accentColor: "#0284c7",
    ports: STRAIGHT_THROUGH_PORTS,
    defaultParams: { focal_length_mm: 100.0, aperture_radius_mm: 12.7 },
    paramFields: LENS_FIELDS,
    footprintMm: { length: 8, width: 28 },
  },
  collimator: {
    kind: "collimator",
    label: "准直镜 (Collimator)",
    shortTag: "COLL",
    category: "Refractive",
    accentColor: "#0891b2",
    ports: STRAIGHT_THROUGH_PORTS,
    defaultParams: { focal_length_mm: 18, aperture_radius_mm: 12.7 },
    paramFields: LENS_FIELDS,
    footprintMm: { length: 8, width: 28 },
  },
  collector: {
    kind: "collector",
    label: "集光镜 (Collector)",
    shortTag: "COLLECT",
    category: "Refractive",
    accentColor: "#0369a1",
    ports: STRAIGHT_THROUGH_PORTS,
    defaultParams: { focal_length_mm: 50, aperture_radius_mm: 12.7 },
    paramFields: LENS_FIELDS,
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
      sensor_width_mm: 10.0,
      sensor_height_mm: 10.0,
      pixel_pitch_um: 3.45,
      exposure_ms: 0.12,
      quantum_efficiency: 0.55,
      nd_od: 4.0,
      dark_current_e_per_s: 2.0,
      exposure_gain: 1.0,
      bit_depth: 12.0,
      read_noise_e: 3.0,
      full_well_ke: 10.0,
      binning: 1.0,
    },
    paramFields: [
      { key: "aperture_radius_mm", label: "靶面半径", unit: "mm", step: 0.5, min: 1, max: 25 },
      { key: "sensor_width_mm", label: "芯片宽 W", unit: "mm", step: 0.5, min: 0.5, max: 50 },
      { key: "sensor_height_mm", label: "芯片高 H", unit: "mm", step: 0.5, min: 0.5, max: 50 },
      { key: "pixel_pitch_um", label: "像元尺寸", unit: "μm", step: 0.5, min: 0.5, max: 30 },
      { key: "exposure_ms", label: "曝光时间", unit: "ms", step: 0.05, min: 0.001, max: 10000 },
      { key: "quantum_efficiency", label: "量子效率 QE", unit: "", step: 0.05, min: 0.01, max: 1 },
      { key: "nd_od", label: "衰减片 OD", unit: "OD", step: 0.5, min: 0, max: 8 },
      { key: "dark_current_e_per_s", label: "暗电流", unit: "e⁻/s", step: 0.5, min: 0, max: 1000 },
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
    defaultParams: { aperture_radius_mm: 12.7, reflectance_s: 1, reflectance_p: 1, phase_s_deg: 0, phase_p_deg: 180 },
    paramFields: [
      { key: "aperture_radius_mm", label: "镜面半径", unit: "mm", step: 1, min: 2, max: 50 },
      { key: "reflectance_s", label: "s 强度反射率", unit: "", step: 0.01, min: 0, max: 1 },
      { key: "reflectance_p", label: "p 强度反射率", unit: "", step: 0.01, min: 0, max: 1 },
      { key: "phase_s_deg", label: "s 电场反射相位", unit: "°", step: 1, min: -360, max: 360 },
      { key: "phase_p_deg", label: "p 电场反射相位", unit: "°", step: 1, min: -360, max: 360, help: "默认 s/p 反射相位为理想反射约定，并非镀膜标定值。" },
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
    defaultParams: {
      aperture_radius_mm: 8.0,
      pixel_pitch_um: 8.0,
      bit_depth: 8.0,
      fill_factor: 0.92,
      crosstalk_sigma_px: 0.45,
      max_phase_rad: 6.2832,
      res_x: 512.0,
      res_y: 512.0,
      polarization_selective: 0,
      modulation_axis_deg: 0,
    },
    paramFields: [
      { key: "aperture_radius_mm", label: "有效半径", unit: "mm", step: 0.5, min: 1, max: 25 },
      { key: "pixel_pitch_um", label: "像素间距", unit: "μm", step: 0.5, min: 1, max: 50 },
      { key: "bit_depth", label: "量化位数", unit: "bit", step: 2, min: 2, max: 16 },
      { key: "fill_factor", label: "填充因子", unit: "", step: 0.02, min: 0.1, max: 1 },
      { key: "crosstalk_sigma_px", label: "串扰核 σ", unit: "px", step: 0.05, min: 0, max: 3 },
      { key: "max_phase_rad", label: "最大相移", unit: "rad", step: 0.2, min: 0.5, max: 12.6 },
      { key: "res_x", label: "芯片宽 X", unit: "px", step: 64, min: 32, max: 4096 },
      { key: "res_y", label: "芯片高 Y", unit: "px", step: 64, min: 32, max: 4096 },
      { key: "polarization_selective", label: "仅调制指定偏振轴", unit: "", step: 1, min: 0, max: 1, control: "checkbox" },
      { key: "modulation_axis_deg", label: "调制偏振轴", unit: "°", step: 1, min: -180, max: 180, help: `仅在启用偏振选择时生效。${LOCAL_AXIS_HELP}` },
    ],
    footprintMm: { length: 12, width: 24 },
  },
  polarizer: {
    kind: "polarizer",
    label: "线偏振片 (Polarizer)",
    shortTag: "POL",
    category: "Polarization",
    accentColor: "#db2777",
    ports: STRAIGHT_THROUGH_PORTS,
    defaultParams: { aperture_radius_mm: 12.7, axis_angle_deg: 0, extinction_ratio: 0 },
    paramFields: [
      PLATE_APERTURE_FIELD,
      { key: "axis_angle_deg", label: "透光轴角度", unit: "°", step: 1, min: -180, max: 180, help: LOCAL_AXIS_HELP },
      { key: "extinction_ratio", label: "正交轴漏光强度比", unit: "", step: 0.001, min: 0, max: 1, help: "相对于透光轴的强度透过率；0 为理想偏振片。" },
    ],
    footprintMm: { length: 8, width: 28 },
  },
  half_wave_plate: {
    kind: "half_wave_plate",
    label: "半波片 (λ/2)",
    shortTag: "HWP",
    category: "Polarization",
    accentColor: "#9333ea",
    ports: STRAIGHT_THROUGH_PORTS,
    defaultParams: { aperture_radius_mm: 12.7, axis_angle_deg: 0, retardance_deg: 180 },
    paramFields: WAVE_PLATE_FIELDS,
    footprintMm: { length: 8, width: 28 },
  },
  quarter_wave_plate: {
    kind: "quarter_wave_plate",
    label: "四分之一波片 (λ/4)",
    shortTag: "QWP",
    category: "Polarization",
    accentColor: "#4f46e5",
    ports: STRAIGHT_THROUGH_PORTS,
    defaultParams: { aperture_radius_mm: 12.7, axis_angle_deg: 0, retardance_deg: 90 },
    paramFields: WAVE_PLATE_FIELDS,
    footprintMm: { length: 8, width: 28 },
  },
  aperture: {
    kind: "aperture",
    label: "光阑 (Aperture)",
    shortTag: "AP",
    category: "Modulators",
    accentColor: "#0d9488",
    ports: [
      { name: "in", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] },
      { name: "out", localPosition: [0, 0, 0], localDirection: [1, 0, 0] },
    ],
    defaultParams: { aperture_radius_mm: 5.0, width_mm: 10.0, height_mm: 10.0 },
    paramFields: [
      { key: "aperture_radius_mm", label: "通光半径", unit: "mm", step: 0.5, min: 0.2, max: 50 },
      { key: "width_mm", label: "矩形宽 W", unit: "mm", step: 0.5, min: 0.2, max: 100 },
      { key: "height_mm", label: "矩形高 H", unit: "mm", step: 0.5, min: 0.2, max: 100 },
    ],
    footprintMm: { length: 6, width: 24 },
  },
  beamsplitter: {
    kind: "beamsplitter",
    label: "分光镜 (Beamsplitter)",
    shortTag: "BS",
    category: "Reflective",
    accentColor: "#0284c7",
    ports: [{ name: "normal", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] }],
    defaultParams: { aperture_radius_mm: 12.7, split_ratio: 0.5 },
    paramFields: [
      { key: "aperture_radius_mm", label: "有效半径", unit: "mm", step: 1, min: 2, max: 50 },
      { key: "split_ratio", label: "反射比 R", unit: "", step: 0.05, min: 0, max: 1 },
    ],
    footprintMm: { length: 10, width: 28 },
  },
};

export const COMPONENT_PALETTE_ORDER: InstrumentKind[] = [
  "laser",
  "lens",
  "camera",
  "mirror",
  "slm",
  "beamsplitter",
  "aperture",
  "collimator",
  "collector",
  "polarizer",
  "half_wave_plate",
  "quarter_wave_plate",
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

export function getNodePorts(node: InstrumentNodeDTO): PortTemplate[] {
  if (node.kind === "slm" && node.geometry_mode === "reflective") {
    return [{ name: "normal", localPosition: [0, 0, 0], localDirection: [-1, 0, 0] }];
  }
  return COMPONENT_REGISTRY[node.kind].ports;
}

export function getWorldPort2D(
  node: InstrumentNodeDTO,
  portName: string
): { x: number; y: number; dx: number; dy: number } | null {
  const tpl = getNodePorts(node).find((p) => p.name === portName);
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
