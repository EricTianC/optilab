"""Tier-3 Differentiable Optical Bench Twin: topology DAG compiler, SLM/Camera hardware models & optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal
import numpy as np
import torch
import torch.nn.functional as F

from optilab.cad.constraints import OpticalBenchAssembly
from optilab.sim.diffraction import (
    ApertureOp,
    CustomWavefrontOp,
    FreeSpaceBLASMOp,
    ThinLensOp,
    WavefieldGrid,
    WavefrontOperator,
    apply_zernike_aberration,
    compute_intensity_metrics,
    pilot_frft_2d,
    synthesize_phase_layers_torch,
)
from optilab.sim.gaussian import abcd_propagate_q, complex_q_from_waist, propagate_gaussian_workbench
from optilab.sim.tolerance import _trace_perturbed_trial, normalize_error_spec


def default_torch_device(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    return "cuda" if torch.cuda.is_available() else "cpu"


def _gaussian_kernel_2d(
    sigma_px: float, kernel_size: int, dtype: torch.dtype, device: str
) -> torch.Tensor:
    half = (kernel_size - 1) / 2.0
    coords = torch.arange(kernel_size, dtype=dtype, device=device) - half
    g1 = torch.exp(-0.5 * (coords / max(sigma_px, 1e-6)) ** 2)
    g1 = g1 / torch.sum(g1)
    return torch.outer(g1, g1).unsqueeze(0).unsqueeze(0)


@dataclass
class SLMHardwareModel:
    """Differentiable SLM hardware model: STE bit quantization, LUT nonlinearity, fill factor, zero-order leakage, and crosstalk."""

    nx: int
    ny: int
    pixel_pitch_um: float = 8.0
    bit_depth: int = 8
    fill_factor: float = 0.92
    crosstalk_sigma_px: float = 0.45
    lut_nonlinearity: float = 0.0
    max_phase_rad: float = 2.0 * math.pi
    modulation_mode: Literal["phase", "amplitude", "complex"] = "phase"
    zero_order_leakage: bool = False

    def forward(
        self,
        phase_param: torch.Tensor,
        grid: WavefieldGrid,
        amplitude_param: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convert continuous phase (and optional amplitude) tensor into complex SLM modulation mask."""
        phi = phase_param.to(device=grid.device, dtype=grid.dtype)
        if phi.shape != (grid.nx, grid.ny):
            phi = F.interpolate(
                phi.unsqueeze(0).unsqueeze(0),
                size=(grid.nx, grid.ny),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

        two_pi = 2.0 * math.pi
        span = max(float(self.max_phase_rad), 1e-4)

        if self.modulation_mode == "amplitude":
            # Smoothly map scalar control field to [0, 1] transmittance/reflectance
            if amplitude_param is not None:
                amp_raw = torch.clamp(amplitude_param.to(device=grid.device, dtype=grid.dtype), 0.0, 1.0)
                if amp_raw.shape != (grid.nx, grid.ny):
                    amp_raw = F.interpolate(
                        amp_raw.unsqueeze(0).unsqueeze(0),
                        size=(grid.nx, grid.ny),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
            else:
                amp_raw = torch.clamp(0.5 * (1.0 + torch.cos(phi)), 0.0, 1.0)
            if 0 < self.bit_depth < 16:
                levels = float((1 << self.bit_depth) - 1)
                q_hard = torch.round(amp_raw * levels) / levels
                amp_q = amp_raw + (q_hard - amp_raw).detach()
            else:
                amp_q = amp_raw
            active_mask = amp_q.to(grid.complex_dtype)
        else:
            phi_wrapped = torch.remainder(phi, span)
            if self.lut_nonlinearity != 0.0:
                phi_wrapped = phi_wrapped + self.lut_nonlinearity * torch.sin(phi_wrapped)

            if 0 < self.bit_depth < 16:
                levels = float(1 << self.bit_depth)
                step = span / levels
                phi_quant_hard = torch.round(phi_wrapped / step) * step
                phi_q = phi_wrapped + (phi_quant_hard - phi_wrapped).detach()
            else:
                phi_q = phi_wrapped

            if self.crosstalk_sigma_px > 0.0:
                ksize = max(3, int(2 * math.ceil(2.5 * self.crosstalk_sigma_px) + 1))
                kernel = _gaussian_kernel_2d(
                    self.crosstalk_sigma_px,
                    kernel_size=ksize,
                    dtype=phi_q.dtype,
                    device=str(phi_q.device),
                )
                phi_eff = F.conv2d(
                    phi_q.unsqueeze(0).unsqueeze(0),
                    kernel,
                    padding=ksize // 2,
                )[0, 0]
            else:
                phi_eff = phi_q

            if amplitude_param is not None and self.modulation_mode == "complex":
                a_t = torch.clamp(amplitude_param.to(device=grid.device, dtype=grid.dtype), 0.0, 1.0)
                if a_t.shape != (grid.nx, grid.ny):
                    a_t = F.interpolate(
                        a_t.unsqueeze(0).unsqueeze(0),
                        size=(grid.nx, grid.ny),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                active_mask = a_t * torch.exp(1j * phi_eff)
            else:
                active_mask = torch.exp(1j * phi_eff)

        ff = max(0.0, min(1.0, float(self.fill_factor)))
        if self.zero_order_leakage and ff < 1.0:
            # Active pixel area modulates light; inter-pixel dead space contributes unmodulated zero-order reflection
            return ff * active_mask + (1.0 - ff)
        return math.sqrt(ff) * active_mask


@dataclass
class CameraSensorModel:
    """2D CMOS/CCD camera sensor model with optional shot noise, readout noise, and bit-depth clipping."""

    nx: int
    ny: int
    pixel_pitch_um: float = 25.0
    read_noise_std: float = 0.0
    shot_noise_scale: float = 0.0
    bit_depth: int = 12

    def forward(self, u_field: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        """Measure optical intensity |U|^2 with optional sensor resampling and noise."""
        intensity = (u_field.real ** 2) + (u_field.imag ** 2)
        if intensity.shape != (self.nx, self.ny):
            intensity = F.interpolate(
                intensity.unsqueeze(0).unsqueeze(0),
                size=(self.nx, self.ny),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

        if deterministic:
            return intensity

        noisy = intensity
        if self.shot_noise_scale > 0.0:
            counts = torch.clamp(noisy * self.shot_noise_scale, min=0.0)
            noisy = torch.poisson(counts) / self.shot_noise_scale
        if self.read_noise_std > 0.0:
            noisy = noisy + torch.randn_like(noisy) * self.read_noise_std
        return torch.clamp(noisy, min=0.0)


@dataclass
class OptimizationResult:
    """Metrics and waveforms produced by Tier-3 SLM + Camera closed-loop optimization."""

    initial_strehl: float
    final_strehl: float
    strehl_gain: float
    target_pcc: float
    loss_history: list[float]
    strehl_history: list[float]
    optimized_phase_rad: np.ndarray
    initial_intensity: np.ndarray
    final_intensity: np.ndarray
    ideal_intensity: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_strehl": float(self.initial_strehl),
            "final_strehl": float(self.final_strehl),
            "strehl_gain": float(self.strehl_gain),
            "target_pcc": float(self.target_pcc),
            "loss_history": [float(v) for v in self.loss_history],
            "strehl_history": [float(v) for v in self.strehl_history],
            "optimized_phase_shape": list(self.optimized_phase_rad.shape),
            "final_intensity_max": float(np.max(self.final_intensity)),
            "ideal_intensity_max": float(np.max(self.ideal_intensity)),
        }


def _pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a_flat = a.reshape(-1) - torch.mean(a)
    b_flat = b.reshape(-1) - torch.mean(b)
    denom = torch.sqrt(torch.sum(a_flat ** 2) * torch.sum(b_flat ** 2) + 1e-30)
    return float((torch.sum(a_flat * b_flat) / denom).item())


@dataclass
class _CompiledStage:
    seg_idx: int
    parent_seg_idx: int | None
    from_node_id: str
    node_id: str
    kind: str
    distance_mm: float
    direction: np.ndarray
    from_axis_world: np.ndarray
    to_axis_world: np.ndarray
    dz_err_mm: float
    dx_err_mm: float
    dy_err_mm: float
    branch_id: str
    branch_power: float
    parent_branch_power: float
    op: WavefrontOperator | None
    slm_hw: SLMHardwareModel | None = None
    slm_layers: list[dict[str, Any]] = field(default_factory=list)
    slm_geometry_mode: str = "transmissive"
    incidence_angle_rad: float = 0.0
    aperture_radius_mm: float | None = None
    aperture_shape: str = "circular"
    aperture_width_mm: float | None = None
    aperture_height_mm: float | None = None
    focal_length_mm: float | None = None
    cos_incidence: float = 1.0
    zernike_coeffs: list[float] = field(default_factory=list)
    zernike_radius_mm: float = 1.0


@dataclass
class CompiledBenchWavefront:
    """Compiled Tier-3 PyTorch differentiable wavefield graph for any OpticalBenchAssembly."""

    assembly: OpticalBenchAssembly
    grid: WavefieldGrid
    u_source: torch.Tensor
    stages: list[_CompiledStage]
    slm_node_ids: list[str]
    target_node_id: str
    camera: CameraSensorModel
    sampling_warnings: list[str] = field(default_factory=list)
    sensor_width_mm: float = 10.0
    sensor_height_mm: float = 10.0
    propagation_mode: Literal["bl_asm", "scaled_frft"] = "bl_asm"
    waist_mm: float = 0.6
    pilot_half_norm: float = 6.0
    error_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_output_dx_mm: float = 0.025
    last_output_dy_mm: float = 0.025
    last_output_cx_mm: float = 0.0
    last_output_cy_mm: float = 0.0
    last_output_nx: int = 128
    last_output_ny: int = 128

    def _forward_bl_asm(
        self,
        target_node_id: str,
        slm_phase_overrides: dict[str, torch.Tensor] | None = None,
        custom_ops: dict[str, WavefrontOperator] | None = None,
        perturbation_overrides: dict[str, dict[str, torch.Tensor | float]] | None = None,
    ) -> torch.Tensor:
        slm_ov = slm_phase_overrides or {}
        c_ops = custom_ops or {}
        p_ov = perturbation_overrides or {}

        k = 2.0 * math.pi / self.grid.wavelength_mm
        fields_after: dict[int, torch.Tensor] = {}
        opl_rad_after: dict[int, torch.Tensor | float] = {}
        arrivals: list[torch.Tensor] = []

        for st in self.stages:
            if st.parent_seg_idx is None:
                u_in = self.u_source
                opl_in: torch.Tensor | float = 0.0
            else:
                u_in = fields_after[st.parent_seg_idx]
                opl_in = opl_rad_after[st.parent_seg_idx]

            split_amp = math.sqrt(max(0.0, st.branch_power / max(st.parent_branch_power, 1e-12)))
            if split_amp != 1.0:
                u_in = u_in * split_amp

            ov_from = p_ov.get(st.from_node_id, {})
            ov_to = p_ov.get(st.node_id, {})
            dz_from = ov_from.get("dz_mm", 0.0)
            dz_to = ov_to.get("dz_mm", st.dz_err_mm)
            proj_from = float(np.dot(st.from_axis_world, st.direction))
            proj_to = float(np.dot(st.to_axis_world, st.direction))
            delta_dz = (dz_to * proj_to) - (dz_from * proj_from)
            dist = delta_dz + st.distance_mm if isinstance(delta_dz, torch.Tensor) else st.distance_mm + float(delta_dz)

            u = FreeSpaceBLASMOp(distance_mm=dist).forward(u_in, self.grid)
            if isinstance(dist, torch.Tensor):
                seg_phase = torch.remainder(k * dist, 2.0 * math.pi)
                opl_curr: torch.Tensor | float = opl_in + seg_phase
            else:
                seg_phase_f = (k * float(dist)) % (2.0 * math.pi)
                opl_curr = (opl_in + seg_phase_f) if isinstance(opl_in, torch.Tensor) else ((float(opl_in) + seg_phase_f) % (2.0 * math.pi))

            if st.node_id == target_node_id:
                u_det = u
                if st.kind == "camera" and st.aperture_radius_mm is not None:
                    u_det = ApertureOp(radius_mm=st.aperture_radius_mm).forward(u_det, self.grid)
                elif st.kind == "aperture":
                    u_det = ApertureOp(
                        radius_mm=None if st.aperture_shape == "rectangular" else st.aperture_radius_mm,
                        width_mm=st.aperture_width_mm if st.aperture_shape == "rectangular" else None,
                        height_mm=st.aperture_height_mm if st.aperture_shape == "rectangular" else None,
                        decenter_mm=(ov_to.get("dx_mm", st.dx_err_mm), ov_to.get("dy_mm", st.dy_err_mm)),
                    ).forward(u_det, self.grid)
                phase_t = opl_curr if isinstance(opl_curr, torch.Tensor) else torch.tensor(opl_curr, device=self.grid.device, dtype=self.grid.dtype)
                arrivals.append(u_det * torch.exp(1j * phase_t))

            if st.node_id in c_ops:
                u_out = c_ops[st.node_id].forward(u, self.grid)
            elif st.kind == "slm" and st.slm_hw is not None:
                if st.node_id in slm_ov:
                    phi = slm_ov[st.node_id]
                else:
                    phi = synthesize_phase_layers_torch(
                        st.slm_layers,
                        self.grid,
                        geometry_mode=st.slm_geometry_mode,
                        incidence_angle_rad=st.incidence_angle_rad,
                    )
                u_out = u * st.slm_hw.forward(phi, self.grid)
                if st.aperture_radius_mm is not None:
                    u_out = ApertureOp(radius_mm=st.aperture_radius_mm).forward(u_out, self.grid)
            elif st.op is not None:
                if isinstance(st.op, ThinLensOp) and ov_to:
                    dx = ov_to.get("dx_mm", st.op.decenter_mm[0])
                    dy = ov_to.get("dy_mm", st.op.decenter_mm[1])
                    tx = ov_to.get("tilt_x_rad", st.op.tilt_rad[0])
                    ty = ov_to.get("tilt_y_rad", st.op.tilt_rad[1])
                    f_rel = ov_to.get("focal_rel_err", 0.0)
                    f_val = st.op.focal_length_mm * (1.0 + f_rel) if isinstance(f_rel, torch.Tensor) else float(st.op.focal_length_mm) * (1.0 + float(f_rel))
                    u_out = ThinLensOp(
                        focal_length_mm=f_val,
                        decenter_mm=(dx, dy),
                        tilt_rad=(tx, ty),
                        aperture_radius_mm=st.op.aperture_radius_mm,
                        cos_incidence=st.op.cos_incidence,
                    ).forward(u, self.grid)
                else:
                    u_out = st.op.forward(u, self.grid)
            else:
                u_out = u

            z_ov = ov_to.get("zernike_coeffs")
            if z_ov is not None:
                z_t = z_ov if isinstance(z_ov, torch.Tensor) else torch.tensor(z_ov, device=self.grid.device, dtype=self.grid.dtype)
                if z_t.numel() > 0:
                    u_out = apply_zernike_aberration(u_out, self.grid, z_t, radius_mm=st.zernike_radius_mm)
            elif st.zernike_coeffs:
                z_t = torch.tensor(st.zernike_coeffs, device=self.grid.device, dtype=self.grid.dtype)
                u_out = apply_zernike_aberration(u_out, self.grid, z_t, radius_mm=st.zernike_radius_mm)

            fields_after[st.seg_idx] = u_out
            opl_rad_after[st.seg_idx] = opl_curr

        if not arrivals:
            last_idx = self.stages[-1].seg_idx
            out_f = fields_after[last_idx]
        elif len(arrivals) == 1:
            out_f = arrivals[0]
        else:
            out_f = torch.stack(arrivals, dim=0).sum(dim=0)

        self.last_output_dx_mm = self.grid.dx_mm
        self.last_output_dy_mm = self.grid.dy_mm
        self.last_output_cx_mm = 0.0
        self.last_output_cy_mm = 0.0
        self.last_output_nx = self.grid.nx
        self.last_output_ny = self.grid.ny
        return out_f

    def _forward_scaled_frft(
        self,
        target_node_id: str,
        slm_phase_overrides: dict[str, torch.Tensor] | None = None,
        custom_ops: dict[str, WavefrontOperator] | None = None,
    ) -> torch.Tensor:
        """Pilot-beam Scaled 3-Regime FrFT propagation for large-zoom/high-NA benches (no lens aliasing)."""
        n = self.grid.nx
        hn = self.pilot_half_norm
        dx_n = (2.0 * hn) / n
        x_1d = (torch.arange(n, dtype=self.grid.dtype, device=self.grid.device) - 0.5 * (n - 1)) * dx_n
        Xn, Yn = torch.meshgrid(x_1d, x_1d, indexing="ij")
        u_norm = torch.exp(-(Xn ** 2 + Yn ** 2)).to(self.grid.complex_dtype)
        norm_pow = torch.sqrt(torch.sum(torch.abs(u_norm) ** 2) + 1e-30)
        u_norm = u_norm / norm_pow

        lam_mm = self.grid.wavelength_mm
        q0 = complex_q_from_waist(self.waist_mm, 0.0, lam_mm)
        qx, qy = q0, q0

        trace = _trace_perturbed_trial(
            self.assembly,
            self.error_specs,
            sample_points_per_segment=2,
            target_node_id=target_node_id,
        )
        chain_seg_set = {(s.from_node_id, s.to_node_id, s.branch_id) for s in trace.chain_segments}
        chain_stages = [s for s in self.stages if (s.from_node_id, s.node_id, s.branch_id) in chain_seg_set]
        if not chain_stages:
            chain_stages = self.stages

        def _w_q(q: complex) -> float:
            inv_im = (1.0 / q).imag
            return math.sqrt(lam_mm / (math.pi * max(-inv_im, 1e-18)))

        def _dpsi(q1: complex, dist: float) -> float:
            ratio_conj = 1.0 + dist / q1.conjugate()
            ang = math.atan2(ratio_conj.imag, ratio_conj.real)
            if ang < 0.0:
                ang += 2.0 * math.pi
            return min(max(ang, 0.0), math.pi)

        slm_ov = slm_phase_overrides or {}
        c_ops = custom_ops or {}
        prev_dz = 0.0
        cx_out, cy_out = 0.0, 0.0
        wx_out, wy_out = self.waist_mm, self.waist_mm

        for idx, st in enumerate(chain_stages):
            dist = max(1e-3, st.distance_mm + st.dz_err_mm - prev_dz)
            prev_dz = st.dz_err_mm
            split_amp = math.sqrt(max(0.0, st.branch_power / max(st.parent_branch_power, 1e-12)))
            if split_amp != 1.0:
                u_norm = u_norm * split_amp

            dpsi_x = _dpsi(qx, dist)
            dpsi_y = _dpsi(qy, dist)
            u_norm = pilot_frft_2d(u_norm, hn, dpsi_x, dpsi_y)
            qx = abcd_propagate_q(qx, 1.0, dist, 0.0, 1.0)
            qy = abcd_propagate_q(qy, 1.0, dist, 0.0, 1.0)
            wx_curr = _w_q(qx)
            wy_curr = _w_q(qy)
            cx_curr = trace.stage_cx_mm[idx] if idx < len(trace.stage_cx_mm) else 0.0
            cy_curr = trace.stage_cy_mm[idx] if idx < len(trace.stage_cy_mm) else 0.0
            X_phys = cx_curr + wx_curr * Xn
            Y_phys = cy_curr + wy_curr * Yn

            if st.node_id == target_node_id:
                if st.aperture_radius_mm is not None:
                    if st.aperture_shape == "rectangular" and st.aperture_width_mm and st.aperture_height_mm:
                        ap_m = ((torch.abs(X_phys) <= 0.5 * st.aperture_width_mm) & (torch.abs(Y_phys) <= 0.5 * st.aperture_height_mm)).to(self.grid.dtype)
                    else:
                        ap_m = ((X_phys ** 2 + Y_phys ** 2) <= st.aperture_radius_mm ** 2).to(self.grid.dtype)
                    u_norm = u_norm * ap_m
                cx_out, cy_out = cx_curr, cy_curr
                wx_out, wy_out = wx_curr, wy_curr
                break

            if st.node_id in c_ops:
                u_norm = c_ops[st.node_id].forward(u_norm, self.grid)
                continue

            if st.kind == "lens" and st.focal_length_mm is not None:
                if st.aperture_radius_mm is not None:
                    dx_ap = X_phys - st.dx_err_mm
                    dy_ap = Y_phys - st.dy_err_mm
                    u_norm = u_norm * ((dx_ap ** 2 + dy_ap ** 2) <= st.aperture_radius_mm ** 2).to(self.grid.dtype)
                ft = st.focal_length_mm * st.cos_incidence
                fs = st.focal_length_mm / st.cos_incidence
                qx = abcd_propagate_q(qx, 1.0, 0.0, -1.0 / ft, 1.0)
                qy = abcd_propagate_q(qy, 1.0, 0.0, -1.0 / fs, 1.0)
            elif st.kind == "mirror" and st.focal_length_mm is not None:
                if st.aperture_radius_mm is not None:
                    u_norm = u_norm * (((X_phys - st.dx_err_mm) ** 2 + (Y_phys - st.dy_err_mm) ** 2) <= st.aperture_radius_mm ** 2).to(self.grid.dtype)
                ft = st.focal_length_mm * st.cos_incidence
                fs = st.focal_length_mm / st.cos_incidence
                qx = abcd_propagate_q(qx, 1.0, 0.0, -1.0 / ft, 1.0)
                qy = abcd_propagate_q(qy, 1.0, 0.0, -1.0 / fs, 1.0)
            elif st.kind == "slm" and st.slm_hw is not None:
                if st.node_id in slm_ov:
                    phi = slm_ov[st.node_id]
                else:
                    non_quad = [l for l in st.slm_layers if l.get("kind") not in ("lens", "grating")]
                    phi = synthesize_phase_layers_torch(
                        non_quad,
                        self.grid,
                        geometry_mode=st.slm_geometry_mode,
                        incidence_angle_rad=st.incidence_angle_rad,
                        X_phys=X_phys,
                        Y_phys=Y_phys,
                        exclude_lens=True,
                    )
                u_norm = u_norm * st.slm_hw.forward(phi, self.grid)
                if st.aperture_radius_mm is not None:
                    u_norm = u_norm * ((X_phys ** 2 + Y_phys ** 2) <= st.aperture_radius_mm ** 2).to(self.grid.dtype)
                diopter = 0.0
                for l in st.slm_layers:
                    if l.get("enabled", True) and l.get("kind") == "lens":
                        f_slm = float(l.get("params", {}).get("focal_length_mm", 500.0))
                        if abs(f_slm) >= 1e-3:
                            diopter += 1.0 / f_slm
                if abs(diopter) > 1e-9:
                    cos_t = max(0.2, abs(math.cos(st.incidence_angle_rad))) if st.slm_geometry_mode == "reflective" else 1.0
                    qx = abcd_propagate_q(qx, 1.0, 0.0, -diopter / cos_t, 1.0)
                    qy = abcd_propagate_q(qy, 1.0, 0.0, -diopter * cos_t, 1.0)
            elif st.aperture_radius_mm is not None:
                dx_ap = X_phys - st.dx_err_mm
                dy_ap = Y_phys - st.dy_err_mm
                if st.aperture_shape == "rectangular" and st.aperture_width_mm and st.aperture_height_mm:
                    ap_m = ((torch.abs(dx_ap) <= 0.5 * st.aperture_width_mm) & (torch.abs(dy_ap) <= 0.5 * st.aperture_height_mm)).to(self.grid.dtype)
                else:
                    ap_m = ((dx_ap ** 2 + dy_ap ** 2) <= st.aperture_radius_mm ** 2).to(self.grid.dtype)
                u_norm = u_norm * ap_m

            if st.zernike_coeffs:
                z_t = torch.tensor(st.zernike_coeffs, device=self.grid.device, dtype=self.grid.dtype)
                u_norm = apply_zernike_aberration(
                    u_norm,
                    self.grid,
                    z_t,
                    radius_mm=max(wx_curr, wy_curr, 0.5),
                    X_phys=X_phys - st.dx_err_mm,
                    Y_phys=Y_phys - st.dy_err_mm,
                )

        self.last_output_dx_mm = wx_out * dx_n
        self.last_output_dy_mm = wy_out * dx_n
        self.last_output_cx_mm = cx_out
        self.last_output_cy_mm = cy_out
        self.last_output_nx = n
        self.last_output_ny = n
        return u_norm

    def forward_field(
        self,
        slm_phase_overrides: dict[str, torch.Tensor] | None = None,
        custom_ops: dict[str, WavefrontOperator] | None = None,
        perturbation_overrides: dict[str, dict[str, torch.Tensor | float]] | None = None,
        target_node_id: str | None = None,
    ) -> torch.Tensor:
        """Propagate complex wavefield through compiled optical bench DAG up to `target_node_id`."""
        tid = target_node_id or self.target_node_id
        if self.propagation_mode == "scaled_frft" and not perturbation_overrides:
            return self._forward_scaled_frft(
                target_node_id=tid,
                slm_phase_overrides=slm_phase_overrides,
                custom_ops=custom_ops,
            )
        return self._forward_bl_asm(
            target_node_id=tid,
            slm_phase_overrides=slm_phase_overrides,
            custom_ops=custom_ops,
            perturbation_overrides=perturbation_overrides,
        )

    def forward(
        self,
        slm_phase_overrides: dict[str, torch.Tensor] | None = None,
        custom_ops: dict[str, WavefrontOperator] | None = None,
        perturbation_overrides: dict[str, dict[str, torch.Tensor | float]] | None = None,
        deterministic_camera: bool = True,
        target_node_id: str | None = None,
    ) -> torch.Tensor:
        """Return 2D detector intensity |U_cam|^2 (resampled onto camera model if needed)."""
        u_cam = self.forward_field(
            slm_phase_overrides=slm_phase_overrides,
            custom_ops=custom_ops,
            perturbation_overrides=perturbation_overrides,
            target_node_id=target_node_id,
        )
        return self.camera.forward(u_cam, deterministic=deterministic_camera)

    def sample_intensity_on_coords(
        self,
        coords_x_mm: np.ndarray,
        coords_y_mm: np.ndarray,
        slm_phase_overrides: dict[str, torch.Tensor] | None = None,
        custom_ops: dict[str, WavefrontOperator] | None = None,
        target_node_id: str | None = None,
        step_x_mm: float | None = None,
        step_y_mm: float | None = None,
        preserve_subpixel_peak: bool = True,
    ) -> np.ndarray:
        """Sample Tier-3 physical intensity onto arbitrary detector (coords_y, coords_x) grid in mm."""
        with torch.no_grad():
            u_cam = self.forward_field(
                slm_phase_overrides=slm_phase_overrides,
                custom_ops=custom_ops,
                target_node_id=target_node_id,
            )
            intensity = (u_cam.real ** 2) + (u_cam.imag ** 2)
            dx_out = max(self.last_output_dx_mm, 1e-9)
            dy_out = max(self.last_output_dy_mm, 1e-9)
            irradiance = intensity / (dx_out * dy_out)
            inp = irradiance.T.unsqueeze(0).unsqueeze(0)

            half_span_x = max(0.5 * (self.last_output_nx - 1) * dx_out, 1e-9)
            half_span_y = max(0.5 * (self.last_output_ny - 1) * dy_out, 1e-9)
            cx_rel = coords_x_mm - self.last_output_cx_mm
            cy_rel = coords_y_mm - self.last_output_cy_mm

            if preserve_subpixel_peak and step_x_mm is not None and step_y_mm is not None and (
                step_x_mm > 1.5 * dx_out or step_y_mm > 1.5 * dy_out
            ):
                hx = max(0.0, 0.5 * step_x_mm - 0.5 * dx_out)
                hy = max(0.0, 0.5 * step_y_mm - 0.5 * dy_out)
                cx_eval = np.clip(self.last_output_cx_mm, coords_x_mm - hx, coords_x_mm + hx)
                cy_eval = np.clip(self.last_output_cy_mm, coords_y_mm - hy, coords_y_mm + hy)
                cx_rel = cx_eval - self.last_output_cx_mm
                cy_rel = cy_eval - self.last_output_cy_mm

            gx = torch.tensor(cx_rel / half_span_x, device=self.grid.device, dtype=self.grid.dtype)
            gy = torch.tensor(cy_rel / half_span_y, device=self.grid.device, dtype=self.grid.dtype)
            gY, gX = torch.meshgrid(gy, gx, indexing="ij")
            sample_grid = torch.stack([gX, gY], dim=-1).unsqueeze(0)
            sampled = F.grid_sample(
                inp,
                sample_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )[0, 0]
            return sampled.detach().cpu().numpy().astype(np.float64)

    def ideal_reference_intensity(self) -> torch.Tensor:
        """Compute ideal diffraction-limited detector intensity (zero error_spec, flat SLM)."""
        clean = compile_bench_wavefront(
            self.assembly,
            error_specs=None,
            nx=self.grid.nx,
            dx_um=self.grid.dx_um,
            device=self.grid.device,
            dtype=self.grid.dtype,
            include_slm_layers=False,
            target_node_id=self.target_node_id,
        )
        with torch.no_grad():
            return clean.forward(deterministic_camera=True)


def compile_bench_wavefront(
    assembly: OpticalBenchAssembly,
    error_specs: dict[str, dict[str, Any]] | None = None,
    *,
    nx: int = 128,
    dx_um: float | None = None,
    device: str = "auto",
    dtype: torch.dtype | None = None,
    source_id: str | None = None,
    target_node_id: str | None = None,
    include_slm_layers: bool = True,
    zero_order_leakage: bool = False,
) -> CompiledBenchWavefront:
    """Compile any solved OpticalBenchAssembly into a Tier-3 differentiable PyTorch wave-optics DAG."""
    dev = default_torch_device(device)
    dt = dtype if dtype is not None else (torch.float32 if dev == "cuda" else torch.float64)

    segments = assembly.trace_optical_axis(source_id=source_id)
    if not segments:
        raise ValueError("Cannot compile Tier-3 wavefront: optical bench has no valid ray path from laser.")

    src_node = assembly.nodes[segments[0].from_node_id]
    wavelength_nm = float(src_node.params.get("wavelength_nm", 632.8))
    waist_mm = max(float(src_node.params.get("waist_radius_mm", 0.6)), 1e-3)

    gauss = propagate_gaussian_workbench(assembly, sample_points_per_segment=4, source_id=source_id)
    max_w = max([waist_mm] + [max(s.wx_mm, s.wy_mm) for s in gauss.samples])
    f_vals = []
    for seg in segments:
        n = assembly.nodes[seg.to_node_id]
        if n.kind == "lens":
            f_vals.append(abs(float(n.params.get("focal_length_mm", 100.0))))
        elif n.kind == "mirror":
            roc = float(n.params.get("roc_mm", float("inf")))
            if math.isfinite(roc) and abs(roc) > 1e-9:
                f_vals.append(0.5 * abs(roc))

    if dx_um is None:
        lx_target_mm = max(4.2 * max_w, 0.8)
        chosen_dx_um = max(1.0, (lx_target_mm * 1000.0) / max(nx, 32))
    else:
        chosen_dx_um = float(dx_um)

    grid = WavefieldGrid(
        nx=nx,
        ny=nx,
        dx_um=chosen_dx_um,
        wavelength_nm=wavelength_nm,
        device=dev,
        dtype=dt,
    )

    has_bs = any(assembly.nodes[s.to_node_id].kind == "beamsplitter" for s in segments)
    prop_mode: Literal["bl_asm", "scaled_frft"] = "bl_asm"
    warnings: list[str] = []
    if f_vals:
        f_min = max(min(f_vals), 1e-3)
        max_phase_step = (2.0 * math.pi * max_w / (grid.wavelength_mm * f_min)) * grid.dx_mm
        if max_phase_step > math.pi:
            if dx_um is None and not has_bs:
                prop_mode = "scaled_frft"
            else:
                warnings.append(
                    f"Tier-3 单网格奈奎斯特提示: 最大光斑 w={max_w:.2f} mm / 最短焦距 f={f_min:.1f} mm "
                    f"在 dx={chosen_dx_um:.1f} μm 下透镜边缘相位步长 {max_phase_step:.1f} rad > π。"
                )

    resolved_target_id = target_node_id
    if resolved_target_id is None:
        cam_seg = next((s for s in segments if assembly.nodes[s.to_node_id].kind == "camera"), None)
        resolved_target_id = cam_seg.to_node_id if cam_seg is not None else segments[-1].to_node_id

    specs = error_specs or {}
    stages: list[_CompiledStage] = []
    slm_ids: list[str] = []

    def _axis_world(node_id: str, port_hint: str) -> np.ndarray:
        node = assembly.nodes[node_id]
        if "out" in node.ports:
            return node.world_port_direction("out")
        if "normal" in node.ports:
            return -node.world_port_direction("normal")
        return -node.world_port_direction(port_hint)

    for seg_idx, seg in enumerate(segments):
        to_node = assembly.nodes[seg.to_node_id]
        raw_es = specs.get(to_node.id) or {}
        es = normalize_error_spec(raw_es)
        dx_e = float(es.get("dx_mm", 0.0))
        dy_e = float(es.get("dy_mm", 0.0))
        dz_e = float(es.get("dz_mm", 0.0))
        tx_e = float(es.get("tilt_x_mrad", 0.0)) * 1e-3
        ty_e = float(es.get("tilt_y_mrad", 0.0)) * 1e-3
        f_rel = float(raw_es.get("focal_rel", raw_es.get("focal_rel_err", 0.0)))

        if isinstance(raw_es.get("zernike_coeffs_rad"), (list, tuple)):
            z_coeffs = [float(v) for v in raw_es["zernike_coeffs_rad"]]
        else:
            z_coeffs = [
                0.0,
                0.0,
                0.0,
                float(raw_es.get("zernike_oblique_astig_rad", 0.0)),
                float(raw_es.get("zernike_defocus_rad", 0.0)),
                float(raw_es.get("zernike_vertical_astig_rad", 0.0)),
            ]
        has_z = any(abs(v) > 0.0 for v in z_coeffs)
        ap_r = float(to_node.params.get("aperture_radius_mm", float("inf")))
        ap_opt = ap_r if math.isfinite(ap_r) else None
        ap_shape = str(to_node.meta.get("aperture_shape", "circular"))
        ap_w = float(to_node.params.get("width_mm", 2.0 * ap_r)) if ap_shape == "rectangular" else None
        ap_h = float(to_node.params.get("height_mm", 2.0 * ap_r)) if ap_shape == "rectangular" else None

        op: WavefrontOperator | None = None
        slm_hw: SLMHardwareModel | None = None
        slm_layers: list[dict[str, Any]] = []
        slm_geom = "transmissive"
        f_eff_val: float | None = None
        cos_t_val = 1.0

        if to_node.kind == "lens":
            f_eff_val = float(to_node.params.get("focal_length_mm", 100.0)) * (1.0 + f_rel)
            cos_t_val = max(0.1, abs(math.cos(seg.incidence_angle_rad)))
            op = ThinLensOp(
                focal_length_mm=f_eff_val,
                decenter_mm=(dx_e, dy_e),
                tilt_rad=(tx_e, ty_e),
                aperture_radius_mm=ap_opt,
                cos_incidence=cos_t_val,
            )
        elif to_node.kind == "mirror":
            roc = float(to_node.params.get("roc_mm", float("inf")))
            cos_t_val = max(0.1, abs(math.cos(seg.incidence_angle_rad)))
            if math.isfinite(roc) and abs(roc) > 1e-9:
                f_eff_val = 0.5 * roc * (1.0 + f_rel)
                op = ThinLensOp(
                    focal_length_mm=f_eff_val,
                    decenter_mm=(dx_e, dy_e),
                    tilt_rad=(2.0 * tx_e, 2.0 * ty_e),
                    aperture_radius_mm=ap_opt,
                    cos_incidence=cos_t_val,
                )
            else:
                if abs(tx_e) > 0.0 or abs(ty_e) > 0.0:
                    k = 2.0 * math.pi / grid.wavelength_mm
                    tilt_mask = torch.exp(1j * k * (2.0 * tx_e * grid.X + 2.0 * ty_e * grid.Y))
                    op = CustomWavefrontOp(spatial_mask=tilt_mask, name=f"mirror_tilt:{to_node.id}")
                elif ap_opt is not None:
                    op = ApertureOp(radius_mm=ap_opt, decenter_mm=(dx_e, dy_e))
        elif to_node.kind == "beamsplitter":
            has_refl_child = any(
                s.parent_segment_index == seg_idx and (s.branch_id == "R" or s.branch_id.endswith(".R"))
                for s in segments
            )
            if has_refl_child and (abs(tx_e) > 0.0 or abs(ty_e) > 0.0):
                k = 2.0 * math.pi / grid.wavelength_mm
                tilt_mask = torch.exp(1j * k * (2.0 * tx_e * grid.X + 2.0 * ty_e * grid.Y))
                op = CustomWavefrontOp(spatial_mask=tilt_mask, name=f"bs_tilt:{to_node.id}")
            elif ap_opt is not None:
                op = ApertureOp(radius_mm=ap_opt)
        elif to_node.kind == "slm":
            if to_node.id not in slm_ids:
                slm_ids.append(to_node.id)
            p = to_node.params
            slm_geom = str(to_node.meta.get("geometry_mode", "transmissive"))
            mod_mode = str(to_node.meta.get("modulation_mode", "phase"))
            slm_layers = list(to_node.meta.get("phase_layers", [])) if include_slm_layers else []
            slm_hw = SLMHardwareModel(
                nx=nx,
                ny=nx,
                pixel_pitch_um=float(p.get("pixel_pitch_um", grid.dx_um)),
                bit_depth=int(round(float(p.get("bit_depth", 8.0)))),
                fill_factor=float(p.get("fill_factor", 0.92)),
                crosstalk_sigma_px=float(p.get("crosstalk_sigma_px", 0.45)),
                max_phase_rad=float(p.get("max_phase_rad", 2.0 * math.pi)),
                modulation_mode="amplitude" if mod_mode == "amplitude" else "phase",
                zero_order_leakage=zero_order_leakage,
            )
        elif to_node.kind == "aperture":
            op = ApertureOp(
                radius_mm=None if ap_shape == "rectangular" else ap_opt,
                width_mm=ap_w,
                height_mm=ap_h,
                decenter_mm=(dx_e, dy_e),
            )
        elif to_node.kind == "camera" and ap_opt is not None:
            op = ApertureOp(radius_mm=ap_opt)

        parent_pow = segments[seg.parent_segment_index].branch_power if seg.parent_segment_index is not None else 1.0
        stages.append(
            _CompiledStage(
                seg_idx=seg_idx,
                parent_seg_idx=seg.parent_segment_index,
                from_node_id=seg.from_node_id,
                node_id=to_node.id,
                kind=to_node.kind,
                distance_mm=float(seg.length_mm),
                direction=seg.direction.copy(),
                from_axis_world=_axis_world(seg.from_node_id, seg.from_port),
                to_axis_world=_axis_world(to_node.id, seg.to_port),
                dz_err_mm=dz_e,
                dx_err_mm=dx_e,
                dy_err_mm=dy_e,
                branch_id=seg.branch_id,
                branch_power=float(seg.branch_power),
                parent_branch_power=float(parent_pow),
                op=op,
                slm_hw=slm_hw,
                slm_layers=slm_layers,
                slm_geometry_mode=slm_geom,
                incidence_angle_rad=float(seg.incidence_angle_rad),
                aperture_radius_mm=ap_opt,
                aperture_shape=ap_shape,
                aperture_width_mm=ap_w,
                aperture_height_mm=ap_h,
                focal_length_mm=f_eff_val,
                cos_incidence=cos_t_val,
                zernike_coeffs=z_coeffs if has_z else [],
                zernike_radius_mm=max(1.2 * waist_mm, 0.5),
            )
        )

    target_node = assembly.nodes[resolved_target_id]
    ap_def = float(target_node.params.get("aperture_radius_mm", 5.0))
    sw_mm = float(target_node.params.get("sensor_width_mm", 2.0 * ap_def))
    sh_mm = float(target_node.params.get("sensor_height_mm", 2.0 * ap_def))
    cam_pitch = float(target_node.params.get("pixel_pitch_um", grid.dx_um))
    cam_bits = int(round(float(target_node.params.get("bit_depth", 12.0))))
    cam = CameraSensorModel(nx=nx, ny=nx, pixel_pitch_um=cam_pitch, bit_depth=cam_bits)

    u_source = grid.make_gaussian_beam(waist_radius_mm=waist_mm)
    return CompiledBenchWavefront(
        assembly=assembly,
        grid=grid,
        u_source=u_source,
        stages=stages,
        slm_node_ids=slm_ids,
        target_node_id=resolved_target_id,
        camera=cam,
        sampling_warnings=warnings,
        sensor_width_mm=sw_mm,
        sensor_height_mm=sh_mm,
        propagation_mode=prop_mode,
        waist_mm=waist_mm,
        error_specs=specs,
    )


def build_target_intensity_tensor(
    grid: WavefieldGrid,
    target_spec: dict[str, Any],
    nominal_spot_mm: float,
) -> torch.Tensor:
    """Build normalized 2D target intensity tensor on `grid` for structured SLM synthesis."""
    kind = str(target_spec.get("kind", "diffraction_limited_spot"))
    cx = float(target_spec.get("center_x_mm", 0.0))
    cy = float(target_spec.get("center_y_mm", 0.0))
    w = max(float(nominal_spot_mm), 1.8 * grid.dx_um * 1e-3)

    if kind == "diffraction_limited_spot":
        out = torch.exp(-2.0 * (((grid.X - cx) ** 2 + (grid.Y - cy) ** 2) / (w ** 2)))
        return out / (torch.max(out) + 1e-30)

    if kind == "spot_array":
        rows = max(1, min(16, int(target_spec.get("rows", 3))))
        cols = max(1, min(16, int(target_spec.get("cols", 3))))
        default_pitch = max(0.08, 4.5 * w)
        span_n = max(rows - 1, cols - 1, 1)
        if grid.Lx_mm < 2.2 * span_n * default_pitch:
            default_pitch = min(default_pitch, (0.32 * grid.Lx_mm) / span_n)
        pitch_mm = max(float(target_spec.get("pitch_mm", default_pitch)), 1e-4)
        out = torch.zeros_like(grid.X, dtype=grid.dtype)
        for r_idx in range(rows):
            y_i = cy + (r_idx - 0.5 * (rows - 1)) * pitch_mm
            for c_idx in range(cols):
                x_j = cx + (c_idx - 0.5 * (cols - 1)) * pitch_mm
                out = out + torch.exp(
                    -2.0 * (((grid.X - x_j) ** 2 + (grid.Y - y_i) ** 2) / (w ** 2))
                )
        return out / (torch.max(out) + 1e-30)

    if kind == "top_hat":
        default_r = max(0.08, 3.5 * w)
        if grid.Lx_mm < 2.5 * default_r:
            default_r = min(default_r, 0.32 * grid.Lx_mm)
        radius_mm = max(float(target_spec.get("radius_mm", default_r)), 1e-4)
        r = torch.sqrt((grid.X - cx) ** 2 + (grid.Y - cy) ** 2)
        out = torch.exp(-((r / radius_mm) ** 8))
        return out / (torch.max(out) + 1e-30)

    if kind == "vortex_ring":
        charge = max(1, min(8, int(target_spec.get("charge", 1))))
        default_r = max(0.06, 2.4 * w)
        if grid.Lx_mm < 2.8 * default_r:
            default_r = min(default_r, 0.28 * grid.Lx_mm)
        radius_mm = max(float(target_spec.get("radius_mm", default_r)), 1e-4)
        r = torch.sqrt((grid.X - cx) ** 2 + (grid.Y - cy) ** 2)
        out = ((r / radius_mm) ** (2 * charge)) * torch.exp(-2.0 * ((r / radius_mm) ** 2))
        return out / (torch.max(out) + 1e-30)

    raise ValueError(f"Unsupported target_spec kind '{kind}'.")


def optimize_slm_to_target(
    compiled: CompiledBenchWavefront,
    *,
    slm_node_id: str | None = None,
    target_intensity: torch.Tensor | None = None,
    steps: int = 80,
    lr: float = 0.35,
    tv_weight: float = 1e-4,
) -> OptimizationResult:
    """Optimize an active SLM phase pattern on a compiled optical bench DAG toward a 2D target intensity."""
    if not compiled.slm_node_ids:
        raise ValueError("Optical bench does not contain any SLM node in its traced path.")
    sid = slm_node_id or compiled.slm_node_ids[0]
    if sid not in compiled.slm_node_ids:
        raise KeyError(f"SLM '{sid}' is not in the traced optical path ({compiled.slm_node_ids}).")

    grid = compiled.grid
    ideal = compiled.ideal_reference_intensity()
    ideal_peak = float(torch.max(ideal).item())
    target = ideal if target_intensity is None else target_intensity.to(device=grid.device, dtype=grid.dtype)
    target_norm = target / (torch.max(target) + 1e-30)

    # Initialize from current SLM PhaseLayers (or pi flat)
    st_slm = next(s for s in compiled.stages if s.node_id == sid)
    if st_slm.slm_layers:
        init_phi = synthesize_phase_layers_torch(
            st_slm.slm_layers,
            grid,
            geometry_mode=st_slm.slm_geometry_mode,
            incidence_angle_rad=st_slm.incidence_angle_rad,
        )
    else:
        init_phi = torch.full((grid.nx, grid.ny), math.pi, dtype=grid.dtype, device=grid.device)

    phase_param = init_phi.detach().clone().requires_grad_(True)

    target_peak_idx = int(torch.argmax(target).item())
    target_flat_norm = target.reshape(1, -1)

    with torch.no_grad():
        init_int = compiled.forward(slm_phase_overrides={sid: phase_param}, deterministic_camera=True)
        if target_intensity is None:
            init_strehl = float((init_int.reshape(-1)[target_peak_idx] / max(ideal_peak, 1e-30)).item())
        else:
            init_strehl = float((torch.max(init_int) / max(ideal_peak, 1e-30)).item())
    optimizer = torch.optim.Adam([phase_param], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=0.04 * lr)
    loss_history: list[float] = []
    strehl_history: list[float] = []

    def _blur_2d(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
        ksize = max(3, int(2 * math.ceil(2.0 * sigma_px) + 1))
        kern = _gaussian_kernel_2d(sigma_px, ksize, dtype=x.dtype, device=str(x.device))
        return F.conv2d(x.unsqueeze(0).unsqueeze(0), kern, padding=ksize // 2)[0, 0]

    for step_idx in range(steps):
        optimizer.zero_grad()
        pred = compiled.forward(slm_phase_overrides={sid: phase_param}, deterministic_camera=True)
        pred_norm = pred / max(ideal_peak, 1e-30)
        t_energy = torch.sum(target_norm ** 2) + 1e-12
        rel_l2_fine = torch.sum((pred_norm - target_norm) ** 2) / t_energy
        cos_loss = 0.25 * (1.0 - F.cosine_similarity(pred.reshape(1, -1), target_flat_norm, eps=1e-12).mean())
        blur_sigma = 5.0 if step_idx < steps // 3 else 2.0
        b_pred = _blur_2d(pred_norm, blur_sigma)
        b_targ = _blur_2d(target_norm, blur_sigma)
        rel_l2_coarse = torch.sum((b_pred - b_targ) ** 2) / (torch.sum(b_targ ** 2) + 1e-12)

        p_sum = torch.sum(pred) + 1e-30
        t_sum = torch.sum(target) + 1e-30
        p_cx = torch.sum(pred * grid.X) / p_sum
        p_cy = torch.sum(pred * grid.Y) / p_sum
        t_cx = torch.sum(target * grid.X) / t_sum
        t_cy = torch.sum(target * grid.Y) / t_sum
        centroid_loss = ((p_cx - t_cx) ** 2 + (p_cy - t_cy) ** 2) / max((0.25 * grid.Lx_mm) ** 2, 1e-6)

        dx_phi = phase_param[1:, :] - phase_param[:-1, :]
        dy_phi = phase_param[:, 1:] - phase_param[:, :-1]
        smooth_loss = torch.mean(1.0 - torch.cos(dx_phi)) + torch.mean(1.0 - torch.cos(dy_phi))

        loss = rel_l2_fine + 0.5 * rel_l2_coarse + cos_loss + 0.5 * centroid_loss + tv_weight * smooth_loss
        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            loss_history.append(float(loss.item()))
            if target_intensity is None:
                strehl_history.append(float((pred.reshape(-1)[target_peak_idx] / max(ideal_peak, 1e-30)).item()))
            else:
                strehl_history.append(float((torch.max(pred) / max(ideal_peak, 1e-30)).item()))

    with torch.no_grad():
        final_int = compiled.forward(slm_phase_overrides={sid: phase_param}, deterministic_camera=True)
        if target_intensity is None:
            final_strehl = float((final_int.reshape(-1)[target_peak_idx] / max(ideal_peak, 1e-30)).item())
        else:
            final_strehl = float((torch.max(final_int) / max(ideal_peak, 1e-30)).item())
        pcc = _pearson_corr(final_int, target)
        opt_phase_wrapped = torch.remainder(phase_param, 2.0 * math.pi)

    return OptimizationResult(
        initial_strehl=init_strehl,
        final_strehl=final_strehl,
        strehl_gain=final_strehl / max(init_strehl, 1e-8),
        target_pcc=pcc,
        loss_history=loss_history,
        strehl_history=strehl_history,
        # Transpose from (nx, ny) [X, Y] to standard image (ny, nx) [row=y, col=x] for SLMDevice.set_phase()
        optimized_phase_rad=opt_phase_wrapped.detach().T.cpu().numpy(),
        initial_intensity=init_int.detach().T.cpu().numpy(),
        final_intensity=final_int.detach().T.cpu().numpy(),
        ideal_intensity=ideal.detach().T.cpu().numpy(),
    )


def infer_alignment_errors_from_camera(
    compiled: CompiledBenchWavefront,
    target_node_id: str,
    probe_slm_phases: list[torch.Tensor],
    measured_intensities: list[torch.Tensor],
    *,
    slm_node_id: str | None = None,
    steps: int = 80,
    lr: float = 0.03,
) -> dict[str, float]:
    """Phase-diversity system identification: infer lens decenter & defocus from camera frames."""
    if len(measured_intensities) != len(probe_slm_phases) or not measured_intensities:
        raise ValueError("measured_intensities and probe_slm_phases must be non-empty and equal length.")

    sid = slm_node_id or compiled.slm_node_ids[0]
    grid = compiled.grid
    probes = [p.to(device=grid.device, dtype=grid.dtype) for p in probe_slm_phases]
    meas = [m.to(device=grid.device, dtype=grid.dtype) for m in measured_intensities]

    dx_est = torch.tensor(0.0, dtype=grid.dtype, device=grid.device, requires_grad=True)
    dy_est = torch.tensor(0.0, dtype=grid.dtype, device=grid.device, requires_grad=True)
    dz_est = torch.tensor(0.0, dtype=grid.dtype, device=grid.device, requires_grad=True)

    optimizer = torch.optim.Adam([
        {"params": [dx_est, dy_est], "lr": lr},
        {"params": [dz_est], "lr": lr * 6.0},
    ])

    def _blur_2d(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
        ksize = max(3, int(2 * math.ceil(2.0 * sigma_px) + 1))
        kern = _gaussian_kernel_2d(sigma_px, ksize, dtype=x.dtype, device=str(x.device))
        return F.conv2d(x.unsqueeze(0).unsqueeze(0), kern, padding=ksize // 2)[0, 0]

    for _ in range(steps):
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0, dtype=grid.dtype, device=grid.device)
        for m_int, p_phase in zip(meas, probes):
            pred = compiled.forward(
                slm_phase_overrides={sid: p_phase},
                perturbation_overrides={target_node_id: {"dx_mm": dx_est, "dy_mm": dy_est, "dz_mm": dz_est}},
                deterministic_camera=True,
            )
            p_norm = pred / (torch.sum(pred) + 1e-30)
            m_norm = m_int / (torch.sum(m_int) + 1e-30)
            p_b = _blur_2d(p_norm, 7.0)
            m_b = _blur_2d(m_norm, 7.0)
            total_loss = total_loss + F.mse_loss(p_norm, m_norm) + 2.0 * F.mse_loss(p_b, m_b)
        total_loss.backward()
        optimizer.step()

    return {
        "decenter_x_mm": float(dx_est.item()),
        "decenter_y_mm": float(dy_est.item()),
        "defocus_mm": float(dz_est.item()),
    }
