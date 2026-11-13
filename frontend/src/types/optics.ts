export type InstrumentKind = "laser" | "lens" | "mirror" | "slm" | "camera";

export interface Pose6D {
  x: number;
  y: number;
  z: number;
  rx: number;
  ry: number;
  rz: number;
}

export interface InstrumentNodeDTO {
  id: string;
  kind: InstrumentKind;
  pose: Pose6D;
  fixed: boolean;
  params: Record<string, number>;
}

export type ConstraintSpecDTO =
  | {
      type: "table_plane";
      node_id: string;
      height_mm: number;
      snap_grid_mm?: number | null;
      weight?: number;
    }
  | {
      type: "coaxial";
      node_a: string;
      port_a: string;
      node_b: string;
      port_b: string;
      anti_parallel?: boolean;
      weight?: number;
    }
  | {
      type: "axial_distance";
      node_a: string;
      port_a: string;
      node_b: string;
      port_b: string;
      distance_mm: number;
      weight?: number;
    }
  | {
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

export interface GaussianSimResultDTO {
  wavelength_nm: number;
  segments: OpticalSegmentDTO[];
  samples: BeamSamplePointDTO[];
  component_reports: GaussianComponentReportDTO[];
  warnings: string[];
  final_state: {
    z_mm: number;
    wx_mm: number;
    wy_mm: number;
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

export interface SLMOptimizeResponseDTO {
  target_mode: "single_spot" | "dual_spot" | "vortex";
  initial_strehl: number;
  final_strehl: number;
  strehl_gain: number;
  target_pcc: number;
  loss_history: number[];
  strehl_history: number[];
  heatmaps: {
    initial_intensity: number[][];
    final_intensity: number[][];
    ideal_intensity: number[][];
    optimized_phase_rad: number[][];
  };
}
