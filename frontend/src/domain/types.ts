export type InstrumentKind = "laser" | "lens" | "camera" | "mirror" | "slm";

export type InteractionTool = "select" | "connect_coaxial" | "dimension" | "place";
export type ViewMode = "2d" | "3d" | "split";
export type AnalysisTab = "profile" | "table" | "bom" | "tolerance" | "camera";
export type ProjectTemplateId = "empty" | "laser_lens_camera" | "4f_folded";

export interface SavedProjectSummaryDTO {
  project_id: string;
  name: string;
  updated_at: string;
  node_count: number;
  constraint_count: number;
  is_active: boolean;
}


export interface Pose6D {
  x: number;
  y: number;
  z: number;
  rx: number;
  ry: number;
  rz: number;
}

export interface ErrorSpecDTO {
  dx_mm?: number;
  dy_mm?: number;
  dz_mm?: number;
  tilt_x_mrad?: number;
  tilt_y_mrad?: number;
  pos_std_mm?: number;
  tilt_std_mrad?: number;
  focal_rel_std?: number;
}

export interface InstrumentNodeDTO {
  id: string;
  kind: InstrumentKind;
  pose: Pose6D;
  fixed: boolean;
  params: Record<string, number>;
  error_spec?: ErrorSpecDTO;
}

export interface ToleranceReportDTO {
  has_beam: boolean;
  target_node_id: string | null;
  target_aperture_mm: number;
  deterministic_bias: {
    target_cx_mm: number;
    target_cy_mm: number;
    target_wx_mm: number;
    target_wy_mm: number;
    within_aperture: boolean;
  } | null;
  tornado_ranking: Array<{
    node_id: string;
    kind: InstrumentKind;
    pos_std_mm: number;
    tilt_std_mrad: number;
    focal_rel_std: number;
    centroid_shift_rss_mm: number;
    spot_size_change_rss_mm: number;
    total_sensitivity_mm: number;
    relative_score: number;
  }>;
  monte_carlo: {
    num_trials: number;
    centroid_rms_mm: number;
    p95_offset_mm: number;
    spot_radius_mean_mm: number;
    spot_radius_std_mm: number;
    within_aperture_rate: number;
    spots: Array<{ x_mm: number; y_mm: number; w_mm: number }>;
  } | null;
  envelope_3sigma: Array<{
    z_mm: number;
    position_mm: [number, number, number];
    direction: [number, number];
    nominal_wx_mm: number;
    band_3sigma_mm: number;
  }>;
}

export interface CameraPreviewDTO {
  has_beam: boolean;
  target_node_id?: string;
  is_camera?: boolean;
  sensor?: {
    aperture_radius_mm: number;
    pixel_pitch_um: number;
    effective_pitch_um: number;
    binning: number;
    bit_depth: number;
    max_adu: number;
    exposure_gain: number;
    read_noise_e: number;
    full_well_ke: number;
    fov_mm: number;
    grid_size: number;
    pixel_stride: number;
  };
  truth?: {
    cx_mm: number;
    cy_mm: number;
    wx_mm: number;
    wy_mm: number;
    spot_diameter_px: number;
  };
  measured?: {
    cx_mm: number;
    cy_mm: number;
    centroid_err_mm: number;
    wx_mm: number;
    wy_mm: number;
    peak_adu: number;
    saturated_pixels: number;
    is_saturated: boolean;
    under_sampled: boolean;
    snr_db: number;
  };
  image_adu?: number[][];
  slice_x?: {
    coords_mm: number[];
    adu: number[];
    ideal_unclipped_adu: number[];
  };
}

export type ConstraintSpecDTO =
  | {
      id: string;
      enabled: boolean;
      type: "table_plane";
      node_id: string;
      height_mm: number;
      snap_grid_mm?: number | null;
      weight?: number;
    }
  | {
      id: string;
      enabled: boolean;
      type: "coaxial";
      node_a: string;
      port_a: string;
      node_b: string;
      port_b: string;
      anti_parallel?: boolean;
      weight?: number;
    }
  | {
      id: string;
      enabled: boolean;
      type: "axial_distance";
      node_a: string;
      port_a: string;
      node_b: string;
      port_b: string;
      distance_mm: number;
      weight?: number;
    }
  | {
      id: string;
      enabled: boolean;
      type: "mirror_reflection";
      in_node: string;
      in_port: string;
      mirror_node: string;
      mirror_port: string;
      out_node: string;
      out_port: string;
      bend_angle_deg?: number | null;
      weight?: number;
    };

export interface BenchSpec {
  widthMm: number;
  heightMm: number;
  gridPitchMm: number;
  postHeightMm: number;
  unitSystem: "metric" | "imperial";
}

export interface OpticalProject {
  version: string;
  name: string;
  bench: BenchSpec;
  nodes: InstrumentNodeDTO[];
  constraints: ConstraintSpecDTO[];
}

export interface OpticalSegmentDTO {
  from_node_id: string;
  from_port: string;
  to_node_id: string;
  to_port: string;
  start_mm: [number, number, number];
  end_mm: [number, number, number];
  direction: [number, number, number];
  length_mm: number;
  incidence_angle_rad: number;
}

export interface BeamSamplePointDTO {
  z_mm: number;
  position_mm: [number, number, number];
  wx_mm: number;
  wy_mm: number;
  rx_mm: number | null;
  ry_mm: number | null;
  gouy_phase_rad: number;
  power_transmission: number;
}

export interface GaussianComponentReportDTO {
  node_id: string;
  kind: InstrumentKind;
  z_mm: number;
  aperture_radius_mm: number;
  clipping_ratio: number;
  element_transmission: number;
  after: {
    wx_mm: number;
    wy_mm: number;
    waist_x_mm: number;
    waist_offset_x_mm: number;
    rayleigh_x_mm: number;
    gouy_phase_rad: number;
    power_transmission: number;
  };
}

export interface ConstraintSolveReportDTO {
  converged: boolean;
  iterations: number;
  max_residual: number;
  rms_residual: number;
  dof_total: number;
  jacobian_rank: number;
  dof_remaining: number;
  conflicting_constraints: string[];
  poses: Record<string, Pose6D>;
}

export interface BOMItemDTO {
  id: string;
  kind: InstrumentKind;
  x_mm: number;
  y_mm: number;
  z_mm: number;
  rz_deg: number;
  nearest_hole_index: [number, number];
  nearest_hole_mm: [number, number];
  hole_offset_mm: [number, number];
}

export function wavelengthToColor(wavelengthNm: number): string {
  if (wavelengthNm < 450) return "#6366f1";
  if (wavelengthNm < 495) return "#0284c7";
  if (wavelengthNm < 570) return "#16a34a";
  if (wavelengthNm < 595) return "#ca8a04";
  if (wavelengthNm <= 700) return "#dc2626";
  return "#991b1b";
}
