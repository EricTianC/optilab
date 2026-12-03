export type InstrumentKind =
  | "laser"
  | "lens"
  | "collimator"
  | "collector"
  | "camera"
  | "mirror"
  | "slm"
  | "aperture"
  | "beamsplitter"
  | "polarizer"
  | "half_wave_plate"
  | "quarter_wave_plate";

export type InteractionTool = "select" | "connect_coaxial" | "dimension" | "reflect" | "place";
export type ViewMode = "2d" | "3d" | "split";
export type AnalysisTab = "profile" | "table" | "bom" | "tolerance" | "camera";
export type ProjectTemplateId = "empty" | "laser_lens_camera" | "4f_folded";
export type WorkflowStage = "design" | "align" | "live";
export type HardwareMode = "twin_sim" | "virtual_rig" | "local_driver" | "external_stream";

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
  focal_rel?: number;
  pos_std_mm?: number;
  tilt_std_mrad?: number;
  focal_rel_std?: number;
}

export type SLMGeometryMode = "transmissive" | "reflective";
export type SLMModulationMode = "phase" | "amplitude";
export type PhaseLayerKind = "grating" | "lens" | "zernike" | "vortex" | "custom";

export interface PhaseLayerDTO {
  id: string;
  kind: PhaseLayerKind;
  enabled: boolean;
  params: Record<string, unknown>;
}

export interface SLMPreviewDTO {
  nx: number;
  ny: number;
  pixel_pitch_um: number;
  fov_x_mm: number;
  fov_y_mm: number;
  bit_depth: number;
  max_level: number;
  max_phase_rad: number;
  modulation_mode: SLMModulationMode;
  geometry_mode: SLMGeometryMode;
  effective_tilt_mrad: [number, number];
  effective_focal_mm: number | null;
  wrapped_rad: number[][];
  quantized_levels: number[][];
  slice_x: {
    coords_mm: number[];
    wrapped_rad: number[];
    unwrapped_rad: number[];
  };
}

export interface InstrumentNodeDTO {
  id: string;
  kind: InstrumentKind;
  pose: Pose6D;
  fixed: boolean;
  params: Record<string, number>;
  error_spec?: ErrorSpecDTO;
  geometry_mode?: SLMGeometryMode;
  modulation_mode?: SLMModulationMode;
  phase_layers?: PhaseLayerDTO[];
  aperture_shape?: "circular" | "rectangular";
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

export type CameraViewMode = "auto_roi" | "full_sensor" | "pixel_1to1" | "custom_fov" | "woi";
export type CameraPhysicsEngine = "gaussian" | "diffraction";

export interface CameraRawFrame {
  frameId: string;
  nx: number;
  ny: number;
  maxAdu: number;
  data: Uint16Array;
}

export interface CameraPreviewDTO {
  has_beam: boolean;
  target_node_id?: string;
  is_camera?: boolean;
  view_mode?: CameraViewMode;
  physics_engine?: CameraPhysicsEngine;
  warnings?: string[];
  is_large_frame?: boolean;
  frame_id?: string;
  raw_url?: string;
  png_url?: string;
  stokes?: {
    s0: number;
    s1: number;
    s2: number;
    s3: number;
    degree_of_polarization: number;
  };
  woi?: {
    x0_mm: number;
    y0_mm: number;
    x1_mm: number;
    y1_mm: number;
    px0: number;
    py0: number;
    px1: number;
    py1: number;
    downsample: number;
  };
  sensor?: {
    aperture_radius_mm?: number;
    sensor_width_mm: number;
    sensor_height_mm: number;
    sensor_res_x: number;
    sensor_res_y: number;
    pixel_pitch_um: number;
    effective_pitch_um: number;
    binning: number;
    bit_depth: number;
    max_adu: number;
    exposure_gain: number;
    read_noise_e: number;
    exposure_ms?: number;
    quantum_efficiency?: number;
    nd_od?: number;
    dark_current_e_per_s?: number;
    full_well_ke: number;
    fov_mm: number;
    fov_x_mm: number;
    fov_y_mm: number;
    grid_size: number;
    grid_nx: number;
    grid_ny: number;
    cell_pitch_um: number;
    cell_pitch_y_um: number;
    pixels_per_cell: number;
    is_native_pixel_grid: boolean;
    pixel_stride: number;
  };
  truth?: {
    cx_mm: number;
    cy_mm: number;
    wx_mm: number;
    wy_mm: number;
    spot_diameter_px: number;
    off_sensor?: boolean;
    incident_power_mw?: number;
    peak_irradiance_mw_per_mm2?: number;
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
    peak_electrons?: number;
    measured_power_mw?: number;
    measured_peak_irradiance_mw_per_mm2?: number;
  };
  image_adu?: number[][] | null;
  overview_adu?: number[][] | null;
  slice_x?: {
    coords_mm: number[];
    coords_y_mm?: number[];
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
      type: "position_pin";
      node_id: string;
      x_mm: number;
      y_mm: number;
      z_mm?: number | null;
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
  workflow_stage?: WorkflowStage;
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
  branch_id?: string;
  branch_power?: number;
  parent_segment_index?: number | null;
}

/** Display-only continuation of a traced branch with no downstream hit. */
export interface EscapedRayDTO {
  from_node_id: string;
  branch_id: string;
  branch_power: number;
  parent_segment_index: number | null;
  start_mm: [number, number, number];
  end_mm: [number, number, number];
  direction: [number, number, number];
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
  branch_id?: string;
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
    power_mw?: number;
  };
}

export interface UnconstrainedModeDTO {
  kind: "rigid_body" | "node_free" | "coupled";
  dof: number;
  node_ids: string[];
  label: string;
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
  unconstrained_modes?: UnconstrainedModeDTO[];
  poses: Record<string, Pose6D>;
  geometry_frozen?: boolean;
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

export interface SurfaceClearanceDTO {
  node_id: string;
  kind: InstrumentKind;
  rx_mm: number;
  ry_mm: number;
  wx_mm: number;
  wy_mm: number;
  transmission: number;
  clipping_loss: number;
}

export interface SLMBudgetDTO {
  slm_node_id: string;
  theta_nyq_mrad: number;
  max_safe_blaze_mrad: number;
  edge_slope_mrad: number;
  budget_pct: number;
  tx_mrad: number;
  ty_mrad: number;
  focal_length_mm: number | null;
}

export interface AlignmentTriageItemDTO {
  node_id: string;
  category: "human_must_adjust" | "slm_absorbable" | "twin_absorbable" | "benign";
  severity: "critical" | "warning" | "info" | "ok";
  message: string;
  clipping_loss?: number;
  target_offset_mm?: number;
  recommended_knob?: string;
  recommended_delta?: number;
  unit?: string;
  compensation?: {
    slm_node_id: string;
    tx_mrad: number;
    ty_mrad: number;
    focal_length_mm: number | null;
    budget_pct: number;
  };
}

export interface AlignmentTriageReportDTO {
  has_beam: boolean;
  target_node_id: string | null;
  overall_status: "no_beam" | "action_required" | "compensable" | "ready";
  summary: {
    human_must_count: number;
    slm_absorbable_count: number;
    twin_absorbable_count: number;
    benign_count: number;
  };
  slm_budget: SLMBudgetDTO | null;
  surface_clearances: SurfaceClearanceDTO[];
  items: AlignmentTriageItemDTO[];
}

export interface HardwareStatusDTO {
  mode: HardwareMode;
  rig_seed: number;
  rig_configured: boolean;
  slm_phase_revision: number;
  slm_corrections?: Record<
    string,
    {
      label: string;
      shape: [number, number];
      v_2pi: number | null;
    }
  >;
  local_drivers?: {
    slms: Record<string, { driver_name: string; serial_number: string; resolution: [number, number]; is_open: boolean }>;
    cameras: Record<string, { driver_name: string; serial_number: string; sensor_resolution: [number, number]; exposure_ms: number; has_dark_frame: boolean; is_open: boolean }>;
  };
  calibration?: {
    slm_shape: [number, number];
    camera_shape: [number, number];
    wavelength_nm: number;
    mapping_residual_px: number | null;
    has_phase_correction: boolean;
  } | null;
  external_cameras: Record<
    string,
    {
      width: number;
      height: number;
      bit_depth: number;
      frame_seq: number;
      slm_phase_revision: number;
      applied_slm_revision?: number | null;
      is_synced_to_slm?: boolean;
      frames_averaged?: number;
      raw_peak_adu?: number | null;
      exposure_ms: number | null;
      updated_at: string;
    }
  >;
}

export interface HumanEscalationDTO {
  title: string;
  reason: string;
  node_id: string | null;
  knob_instruction: string;
  severity: "critical" | "warning" | "info";
  created_at: string;
}

export interface ProbeCalibrationResultDTO {
  slm_node_id: string;
  camera_node_id: string;
  infer_node_id: string;
  inferred_offset: Record<string, number>;
  empirical_jacobian_mm_per_mrad: number[][];
  residual_before_mm: number;
  residual_after_mm: number;
  committed: boolean;
}

export interface TargetSynthesisResultDTO {
  slm_node_id: string;
  target_node_id: string;
  target_spec: Record<string, unknown>;
  initial_strehl: number;
  final_strehl: number;
  target_pcc: number;
  uniformity_cv: number | null;
  verification_measured?: {
    cx_mm: number;
    cy_mm: number;
    wx_mm: number;
    wy_mm: number;
    peak_adu: number;
    snr_db: number;
  } | null;
}

export function wavelengthToColor(wavelengthNm: number): string {
  if (wavelengthNm < 450) return "#6366f1";
  if (wavelengthNm < 495) return "#0284c7";
  if (wavelengthNm < 570) return "#16a34a";
  if (wavelengthNm < 595) return "#ca8a04";
  if (wavelengthNm <= 700) return "#dc2626";
  return "#991b1b";
}
