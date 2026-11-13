"""SLM & Camera hardware twin models and end-to-end differentiable wavefront optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

from optilab.sim.diffraction import (
    WavefieldGrid,
    angular_spectrum_propagate,
    apply_thin_lens,
    apply_zernike_aberration,
)


def _gaussian_kernel_2d(sigma_px: float, kernel_size: int = 5, dtype: torch.dtype = torch.float64, device: str = "cpu") -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=dtype, device=device) - 0.5 * (kernel_size - 1)
    gx = torch.exp(-0.5 * (coords / max(sigma_px, 1e-6)) ** 2)
    kernel = torch.outer(gx, gx)
    kernel = kernel / torch.sum(kernel)
    return kernel.view(1, 1, kernel_size, kernel_size)


@dataclass
class SLMHardwareModel:
    """Liquid-crystal SLM physical model with STE bit-quantization, LUT nonlinearity, fill factor, and fringing crosstalk."""

    nx: int
    ny: int
    pixel_pitch_um: float = 25.0
    bit_depth: int = 8
    fill_factor: float = 0.92
    crosstalk_sigma_px: float = 0.45
    lut_nonlinearity: float = 0.0

    def forward(self, phase_param: torch.Tensor, grid: WavefieldGrid) -> torch.Tensor:
        """Convert unconstrained phase parameter tensor into complex SLM modulation mask."""
        phi = phase_param
        if phi.shape != (grid.nx, grid.ny):
            phi = F.interpolate(
                phi.unsqueeze(0).unsqueeze(0),
                size=(grid.nx, grid.ny),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

        # Wrap smoothly into [0, 2pi)
        two_pi = 2.0 * math.pi
        phi_wrapped = torch.remainder(phi, two_pi)

        if self.lut_nonlinearity != 0.0:
            phi_wrapped = phi_wrapped + self.lut_nonlinearity * torch.sin(phi_wrapped)

        # Straight-Through Estimator (STE) phase quantization to 2^bit_depth levels
        if self.bit_depth > 0 and self.bit_depth < 16:
            levels = float(1 << self.bit_depth)
            step = two_pi / levels
            phi_quant_hard = torch.round(phi_wrapped / step) * step
            phi_q = phi_wrapped + (phi_quant_hard - phi_wrapped).detach()
        else:
            phi_q = phi_wrapped

        # Pixel fringing-field crosstalk convolution
        if self.crosstalk_sigma_px > 0.0:
            ksize = max(3, int(2 * math.ceil(2.5 * self.crosstalk_sigma_px) + 1))
            kernel = _gaussian_kernel_2d(
                self.crosstalk_sigma_px,
                kernel_size=ksize,
                dtype=phi_q.dtype,
                device=str(phi_q.device),
            )
            pad = ksize // 2
            phi_eff = F.conv2d(
                phi_q.unsqueeze(0).unsqueeze(0),
                kernel,
                padding=pad,
            )[0, 0]
        else:
            phi_eff = phi_q

        amp = math.sqrt(max(0.0, min(1.0, self.fill_factor)))
        return amp * torch.exp(1j * phi_eff)


@dataclass
class CameraSensorModel:
    """2D CMOS/CCD camera sensor model with photon shot noise, readout noise, and ADC clipping."""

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
class AlignmentErrorConfig:
    """Upstream optical bench perturbation & aberration configuration."""

    lens_decenter_x_mm: float = 0.4
    lens_decenter_y_mm: float = -0.3
    lens_defocus_mm: float = 4.0
    lens_tilt_x_rad: float = 0.0
    lens_tilt_y_rad: float = 0.0
    zernike_coeffs_rad: list[float] = field(
        default_factory=lambda: [0.0, 0.0, 0.0, 1.0, 1.4, -0.7, 0.0, 0.5, 0.9]
    )


@dataclass
class OptimizationResult:
    """Metrics and waveforms produced by SLM + Camera closed-loop optimization."""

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


class SLMCameraOptimizer:
    """End-to-end differentiable optical bench twin: Laser -> Perturbed Relay -> SLM -> Lens -> Camera."""

    def __init__(
        self,
        grid: WavefieldGrid | None = None,
        slm: SLMHardwareModel | None = None,
        camera: CameraSensorModel | None = None,
        relay_focal_mm: float = 200.0,
        focus_focal_mm: float = 200.0,
        slm_to_focus_mm: float = 20.0,
        beam_waist_mm: float = 0.60,
        error_config: AlignmentErrorConfig | None = None,
    ) -> None:
        self.grid = grid or WavefieldGrid(nx=128, ny=128, dx_um=25.0, wavelength_nm=632.8)
        self.slm = slm or SLMHardwareModel(
            nx=self.grid.nx,
            ny=self.grid.ny,
            pixel_pitch_um=self.grid.dx_um,
            bit_depth=8,
            fill_factor=0.92,
            crosstalk_sigma_px=0.45,
        )
        self.camera = camera or CameraSensorModel(
            nx=self.grid.nx,
            ny=self.grid.ny,
            pixel_pitch_um=self.grid.dx_um,
        )
        self.relay_focal_mm = float(relay_focal_mm)
        self.focus_focal_mm = float(focus_focal_mm)
        self.slm_to_focus_mm = float(slm_to_focus_mm)
        self.beam_waist_mm = float(beam_waist_mm)
        self.error_config = error_config or AlignmentErrorConfig()
        self.u_source = self.grid.make_gaussian_beam(waist_radius_mm=self.beam_waist_mm)

    def forward_optical_bench(
        self,
        slm_phase_param: torch.Tensor,
        decenter_x_mm: float | torch.Tensor = 0.0,
        decenter_y_mm: float | torch.Tensor = 0.0,
        defocus_mm: float | torch.Tensor = 0.0,
        tilt_x_rad: float | torch.Tensor = 0.0,
        tilt_y_rad: float | torch.Tensor = 0.0,
        zernike_coeffs: torch.Tensor | None = None,
        deterministic_camera: bool = True,
    ) -> torch.Tensor:
        """Simulate full optical train and return camera intensity distribution."""
        dx_t = decenter_x_mm if isinstance(decenter_x_mm, torch.Tensor) else torch.tensor(decenter_x_mm, dtype=self.grid.dtype, device=self.grid.device)
        dy_t = decenter_y_mm if isinstance(decenter_y_mm, torch.Tensor) else torch.tensor(decenter_y_mm, dtype=self.grid.dtype, device=self.grid.device)
        dz_t = defocus_mm if isinstance(defocus_mm, torch.Tensor) else torch.tensor(defocus_mm, dtype=self.grid.dtype, device=self.grid.device)
        tx_t = tilt_x_rad if isinstance(tilt_x_rad, torch.Tensor) else torch.tensor(tilt_x_rad, dtype=self.grid.dtype, device=self.grid.device)
        ty_t = tilt_y_rad if isinstance(tilt_y_rad, torch.Tensor) else torch.tensor(tilt_y_rad, dtype=self.grid.dtype, device=self.grid.device)

        u = self.u_source
        k = 2.0 * math.pi / self.grid.wavelength_mm
        decenter_phase = -(k / (2.0 * self.relay_focal_mm)) * (
            -2.0 * dx_t * self.grid.X - 2.0 * dy_t * self.grid.Y + dx_t ** 2 + dy_t ** 2
        )
        tilt_phase = k * (tx_t * self.grid.X + ty_t * self.grid.Y)
        u = u * torch.exp(1j * (decenter_phase + tilt_phase))

        if zernike_coeffs is not None and zernike_coeffs.numel() > 0:
            u = apply_zernike_aberration(
                u,
                self.grid,
                zernike_coeffs,
                radius_mm=1.6 * self.beam_waist_mm,
            )

        slm_mask = self.slm.forward(slm_phase_param, self.grid)
        u = u * slm_mask

        u = angular_spectrum_propagate(u, self.grid, distance_mm=self.slm_to_focus_mm)
        u = apply_thin_lens(u, self.grid, focal_length_mm=self.focus_focal_mm)

        u_cam = angular_spectrum_propagate(
            u, self.grid, distance_mm=self.focus_focal_mm + dz_t
        )
        return self.camera.forward(u_cam, deterministic=deterministic_camera)

    def ideal_reference_intensity(self) -> torch.Tensor:
        """Compute diffraction-limited ideal camera spot intensity (zero error, flat SLM)."""
        flat_slm = torch.full(
            (self.slm.nx, self.slm.ny),
            math.pi,
            dtype=self.grid.dtype,
            device=self.grid.device,
        )
        with torch.no_grad():
            return self.forward_optical_bench(flat_slm)

    def _precompute_upstream_and_propagators(
        self,
        decenter_x_mm: float,
        decenter_y_mm: float,
        defocus_mm: float,
        tilt_x_rad: float,
        tilt_y_rad: float,
        zernike_coeffs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute static incident field on SLM and static ASM+lens propagators for fast optimization."""
        u = self.u_source
        k = 2.0 * math.pi / self.grid.wavelength_mm
        decenter_phase = -(k / (2.0 * self.relay_focal_mm)) * (
            -2.0 * decenter_x_mm * self.grid.X
            - 2.0 * decenter_y_mm * self.grid.Y
            + decenter_x_mm ** 2
            + decenter_y_mm ** 2
        )
        tilt_phase = k * (tilt_x_rad * self.grid.X + tilt_y_rad * self.grid.Y)
        u = u * torch.exp(1j * (decenter_phase + tilt_phase))
        if zernike_coeffs is not None and zernike_coeffs.numel() > 0:
            u = apply_zernike_aberration(
                u, self.grid, zernike_coeffs, radius_mm=1.6 * self.beam_waist_mm
            )

        def _asm_H(dist_mm: float) -> torch.Tensor:
            inv_lam2 = 1.0 / (self.grid.wavelength_mm ** 2)
            f_sq = self.grid.FX ** 2 + self.grid.FY ** 2
            evan = (f_sq < inv_lam2).to(self.grid.dtype)
            kz = 2.0 * math.pi * torch.sqrt(torch.clamp(inv_lam2 - f_sq, min=0.0))
            dfx = 1.0 / self.grid.Lx_mm
            dfy = 1.0 / self.grid.Ly_mm
            fx_lim = 1.0 / (self.grid.wavelength_mm * math.sqrt((2.0 * dfx * abs(dist_mm)) ** 2 + 1.0))
            fy_lim = 1.0 / (self.grid.wavelength_mm * math.sqrt((2.0 * dfy * abs(dist_mm)) ** 2 + 1.0))
            bl = ((torch.abs(self.grid.FX) <= fx_lim) & (torch.abs(self.grid.FY) <= fy_lim)).to(self.grid.dtype)
            return torch.exp(1j * kz * dist_mm) * evan * bl

        H1 = _asm_H(self.slm_to_focus_mm)
        lens_phase = -(math.pi / (self.grid.wavelength_mm * self.focus_focal_mm)) * (
            self.grid.X ** 2 + self.grid.Y ** 2
        )
        lens_mask = torch.exp(1j * lens_phase)
        H2 = _asm_H(self.focus_focal_mm + defocus_mm)
        return u, H1 * 1.0, lens_mask, H2

    def optimize_wavefront_compensation(
        self,
        target_intensity: torch.Tensor | None = None,
        steps: int = 80,
        lr: float = 0.35,
        tv_weight: float = 1e-4,
    ) -> OptimizationResult:
        """Optimize SLM phase pattern via PyTorch Autograd to compensate misalignment & aberrations."""
        ideal_int = self.ideal_reference_intensity()
        target = ideal_int if target_intensity is None else target_intensity.to(
            dtype=self.grid.dtype, device=self.grid.device
        )
        ideal_peak = float(torch.max(ideal_int).item())

        zern_t = torch.tensor(
            self.error_config.zernike_coeffs_rad,
            dtype=self.grid.dtype,
            device=self.grid.device,
        )
        u_inc, H1, lens_mask, H2 = self._precompute_upstream_and_propagators(
            decenter_x_mm=self.error_config.lens_decenter_x_mm,
            decenter_y_mm=self.error_config.lens_decenter_y_mm,
            defocus_mm=self.error_config.lens_defocus_mm,
            tilt_x_rad=self.error_config.lens_tilt_x_rad,
            tilt_y_rad=self.error_config.lens_tilt_y_rad,
            zernike_coeffs=zern_t,
        )

        def run_fast(phase_param: torch.Tensor) -> torch.Tensor:
            slm_mask = self.slm.forward(phase_param, self.grid)
            u_slm = u_inc * slm_mask
            u_lens = torch.fft.ifft2(torch.fft.fft2(u_slm) * H1) * lens_mask
            u_cam = torch.fft.ifft2(torch.fft.fft2(u_lens) * H2)
            return self.camera.forward(u_cam, deterministic=True)

        phase_param = torch.full(
            (self.slm.nx, self.slm.ny),
            math.pi,
            dtype=self.grid.dtype,
            device=self.grid.device,
            requires_grad=True,
        )

        with torch.no_grad():
            init_int = run_fast(phase_param)
            target_peak_idx = int(torch.argmax(target).item())
            init_at_target = float(init_int.reshape(-1)[target_peak_idx].item())
            init_strehl = min(float(torch.max(init_int).item()), init_at_target) / max(ideal_peak, 1e-30)
            init_peak_strehl = float(torch.max(init_int).item()) / max(ideal_peak, 1e-30)
            initial_strehl = min(init_strehl, init_peak_strehl)

        target_norm = target / (torch.sum(target) + 1e-30)
        target_cx = torch.sum(target_norm * self.grid.X)
        target_cy = torch.sum(target_norm * self.grid.Y)
        target_scaled = target / (torch.max(target) + 1e-30)

        optimizer = torch.optim.Adam([phase_param], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, steps), eta_min=lr * 0.05
        )
        loss_history: list[float] = []
        strehl_history: list[float] = []

        blur_kernel = _gaussian_kernel_2d(
            sigma_px=6.0, kernel_size=19, dtype=self.grid.dtype, device=str(self.grid.device)
        )
        target_blur = F.conv2d(target_scaled.unsqueeze(0).unsqueeze(0), blur_kernel, padding=9)[0, 0]

        for _ in range(steps):
            optimizer.zero_grad()
            cam_int = run_fast(phase_param)
            cam_scaled = cam_int / (ideal_peak + 1e-30)
            cam_norm = cam_int / (torch.sum(cam_int) + 1e-30)

            mse_fine = F.mse_loss(cam_scaled, target_scaled)
            cam_blur = F.conv2d(cam_scaled.unsqueeze(0).unsqueeze(0), blur_kernel, padding=9)[0, 0]
            mse_coarse = F.mse_loss(cam_blur, target_blur)

            cx = torch.sum(cam_norm * self.grid.X)
            cy = torch.sum(cam_norm * self.grid.Y)
            centroid_loss = (cx - target_cx) ** 2 + (cy - target_cy) ** 2

            overlap_loss = 1.0 - torch.sum(cam_scaled * target_scaled) / (
                torch.sum(target_scaled ** 2) + 1e-30
            )
            # Second-order smoothness preserves linear prism tilt needed for decenter correction
            lap_x = phase_param[2:, :] - 2.0 * phase_param[1:-1, :] + phase_param[:-2, :]
            lap_y = phase_param[:, 2:] - 2.0 * phase_param[:, 1:-1] + phase_param[:, :-2]
            smooth_loss = torch.mean(torch.abs(lap_x)) + torch.mean(torch.abs(lap_y))

            loss = (
                12.0 * mse_fine
                + 20.0 * mse_coarse
                + 2.0 * centroid_loss
                + 0.8 * overlap_loss
                + tv_weight * smooth_loss
            )
            loss.backward()
            optimizer.step()
            scheduler.step()

            loss_history.append(float(loss.item()))
            with torch.no_grad():
                at_target = float(cam_int.reshape(-1)[target_peak_idx].item())
                strehl_history.append(at_target / max(ideal_peak, 1e-30))

        with torch.no_grad():
            final_int = run_fast(phase_param)
            final_at_target = float(final_int.reshape(-1)[target_peak_idx].item())
            final_strehl = final_at_target / max(ideal_peak, 1e-30)
            pcc = _pearson_corr(final_int, target)

        return OptimizationResult(
            initial_strehl=initial_strehl,
            final_strehl=final_strehl,
            strehl_gain=final_strehl / max(initial_strehl, 1e-9),
            target_pcc=pcc,
            loss_history=loss_history,
            strehl_history=strehl_history,
            optimized_phase_rad=torch.remainder(phase_param.detach(), 2.0 * math.pi).cpu().numpy(),
            initial_intensity=init_int.detach().cpu().numpy(),
            final_intensity=final_int.detach().cpu().numpy(),
            ideal_intensity=ideal_int.detach().cpu().numpy(),
        )

    def calibrate_alignment_errors_from_camera(
        self,
        measured_intensities: list[torch.Tensor],
        probe_slm_phases: list[torch.Tensor],
        steps: int = 80,
        lr: float = 0.03,
    ) -> dict[str, float]:
        """Phase-diversity system identification: infer unknown lens decenter & defocus from camera frames."""
        if len(measured_intensities) != len(probe_slm_phases) or not measured_intensities:
            raise ValueError("measured_intensities and probe_slm_phases must be non-empty and equal length.")

        meas = [m.to(dtype=self.grid.dtype, device=self.grid.device) for m in measured_intensities]
        probes = [p.to(dtype=self.grid.dtype, device=self.grid.device) for p in probe_slm_phases]

        dx_est = torch.tensor(0.0, dtype=self.grid.dtype, device=self.grid.device, requires_grad=True)
        dy_est = torch.tensor(0.0, dtype=self.grid.dtype, device=self.grid.device, requires_grad=True)
        dz_est = torch.tensor(0.0, dtype=self.grid.dtype, device=self.grid.device, requires_grad=True)
        z3_est = torch.tensor(0.0, dtype=self.grid.dtype, device=self.grid.device, requires_grad=True)
        z5_est = torch.tensor(0.0, dtype=self.grid.dtype, device=self.grid.device, requires_grad=True)

        optimizer = torch.optim.Adam([
            {"params": [dx_est, dy_est], "lr": lr},
            {"params": [dz_est], "lr": lr * 6.0},
            {"params": [z3_est, z5_est], "lr": lr * 2.0},
        ])

        blur_kernel = _gaussian_kernel_2d(
            sigma_px=5.0, kernel_size=15, dtype=self.grid.dtype, device=str(self.grid.device)
        )
        meas_norm_max = max(float(torch.max(m).item()) for m in meas) + 1e-30
        meas_blur = [
            F.conv2d((m / meas_norm_max).unsqueeze(0).unsqueeze(0), blur_kernel, padding=7)[0, 0]
            for m in meas
        ]

        zero_mode = torch.tensor(0.0, dtype=self.grid.dtype, device=self.grid.device)
        for _ in range(steps):
            optimizer.zero_grad()
            total_loss = torch.tensor(0.0, dtype=self.grid.dtype, device=self.grid.device)
            zern_vec = torch.stack([
                zero_mode,
                zero_mode,
                zero_mode,
                z3_est,
                zero_mode,
                z5_est,
            ])
            for probe, m_target, m_blur in zip(probes, meas, meas_blur):
                pred = self.forward_optical_bench(
                    probe,
                    decenter_x_mm=dx_est,
                    decenter_y_mm=dy_est,
                    defocus_mm=dz_est,
                    zernike_coeffs=zern_vec,
                )
                pred_s = pred / meas_norm_max
                target_s = m_target / meas_norm_max
                pred_b = F.conv2d(pred_s.unsqueeze(0).unsqueeze(0), blur_kernel, padding=7)[0, 0]

                p_norm = pred / (torch.sum(pred) + 1e-30)
                t_norm = m_target / (torch.sum(m_target) + 1e-30)
                dcx = torch.sum(p_norm * self.grid.X) - torch.sum(t_norm * self.grid.X)
                dcy = torch.sum(p_norm * self.grid.Y) - torch.sum(t_norm * self.grid.Y)

                total_loss = (
                    total_loss
                    + F.mse_loss(pred_s, target_s)
                    + 5.0 * F.mse_loss(pred_b, m_blur)
                    + 2.0 * (dcx ** 2 + dcy ** 2)
                )
            total_loss.backward()
            optimizer.step()

        return {
            "decenter_x_mm": float(dx_est.item()),
            "decenter_y_mm": float(dy_est.item()),
            "defocus_mm": float(dz_est.item()),
            "zernike_oblique_astig_rad": float(z3_est.item()),
            "zernike_vertical_astig_rad": float(z5_est.item()),
        }
