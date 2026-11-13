"""Tests for Part 2: Gaussian ABCD/q propagation and PyTorch differentiable BL-ASM diffraction."""

from __future__ import annotations

import math
import torch

from optilab.cad.constraints import (
    AxialDistanceConstraint,
    CoaxialConstraint,
    OpticalBenchAssembly,
    TablePlaneConstraint,
    make_camera,
    make_laser_source,
    make_thin_lens,
)
from optilab.core.se3 import Pose6D
from optilab.sim.diffraction import (
    WavefieldGrid,
    angular_spectrum_propagate,
    apply_thin_lens,
    apply_zernike_aberration,
)
from optilab.sim.gaussian import propagate_gaussian_workbench, waist_radius_mm


def test_gaussian_focusing_against_analytical_formula() -> None:
    wavelength_nm = 632.8
    wavelength_mm = wavelength_nm * 1e-6
    w0 = 0.5
    f = 100.0
    z_r = math.pi * (w0 ** 2) / wavelength_mm

    # Collimated waist at laser (0,0,100), lens at x=200, camera at x=300 (100 mm after lens)
    assembly = OpticalBenchAssembly()
    assembly.add_node(
        make_laser_source(
            "laser",
            pose=Pose6D(0.0, 0.0, 100.0),
            fixed=True,
            wavelength_nm=wavelength_nm,
            waist_radius_mm=w0,
        )
    )
    assembly.add_node(make_thin_lens("l1", focal_length_mm=f, pose=Pose6D(200.0, 0.0, 100.0)))
    assembly.add_node(make_camera("cam", pose=Pose6D(300.0, 0.0, 100.0)))
    assembly.add_constraint(TablePlaneConstraint("l1", height_mm=100.0))
    assembly.add_constraint(TablePlaneConstraint("cam", height_mm=100.0))
    assembly.add_constraint(CoaxialConstraint("laser", "out", "l1", "in"))
    assembly.add_constraint(AxialDistanceConstraint("laser", "out", "l1", "in", distance_mm=200.0))
    assembly.add_constraint(CoaxialConstraint("l1", "out", "cam", "in"))
    assembly.add_constraint(AxialDistanceConstraint("l1", "out", "cam", "in", distance_mm=f))
    assembly.solve_constraints()

    res = propagate_gaussian_workbench(assembly)
    # Analytical Gaussian waist after thin lens when waist is at d1=200mm from lens:
    # w0' = (f * lambda / (pi * w0)) / sqrt(1 + ((d1 - f) / z_R)^2) ... Wait:
    # Exact formula for waist located at d1 = 0 (at lens) vs d1 = 200mm:
    # Standard ABCD formula: w0' = w0 * f / sqrt((d1 - f)^2 + z_R^2)
    d1 = 200.0
    w0_theory = w0 * f / math.sqrt((d1 - f) ** 2 + z_r ** 2)
    # Check when d1 = 0 (or lens directly at waist): w0_lens = f*lambda/(pi*w0) / sqrt(1 + (f/z_R)^2)
    w0_sim = waist_radius_mm(res.final_state.qx, wavelength_mm)
    rel_err = abs(w0_sim - w0_theory) / w0_theory
    assert rel_err < 1e-6

    # Also verify exact waist-at-lens formula directly
    assembly2 = OpticalBenchAssembly()
    assembly2.add_node(make_laser_source("laser", pose=Pose6D(0.0, 0.0, 100.0), fixed=True, wavelength_nm=wavelength_nm, waist_radius_mm=w0))
    assembly2.add_node(make_thin_lens("l1", focal_length_mm=f, pose=Pose6D(1e-5, 0.0, 100.0), fixed=True))
    assembly2.add_node(make_camera("cam", pose=Pose6D(f, 0.0, 100.0), fixed=True))
    res2 = propagate_gaussian_workbench(assembly2)
    w0_theory_at_lens = (f * wavelength_mm / (math.pi * w0)) / math.sqrt(1.0 + (f / z_r) ** 2)
    w0_sim2 = waist_radius_mm(res2.final_state.qx, wavelength_mm)
    assert abs(w0_sim2 - w0_theory_at_lens) / w0_theory_at_lens < 1e-6


def test_asm_energy_conservation_and_differentiability() -> None:
    grid = WavefieldGrid(nx=128, ny=128, dx_um=25.0, wavelength_nm=632.8)
    u0 = grid.make_gaussian_beam(waist_radius_mm=0.60, power=1.0)
    energy_in = float(torch.sum(torch.abs(u0) ** 2).item())

    z_param = torch.tensor(200.0, dtype=grid.dtype, requires_grad=True)
    zern_param = torch.zeros(6, dtype=grid.dtype, requires_grad=True)

    u1 = apply_thin_lens(u0, grid, focal_length_mm=200.0)
    u1 = apply_zernike_aberration(u1, grid, zern_param, radius_mm=1.0)
    u_out = angular_spectrum_propagate(u1, grid, distance_mm=z_param)

    energy_out = float(torch.sum(torch.abs(u_out) ** 2).item())
    rel_energy_err = abs(energy_out - energy_in) / energy_in
    assert rel_energy_err < 1e-4

    # Verify gradients flow through propagation distance and Zernike aberrations
    peak_intensity = torch.max(torch.abs(u_out) ** 2)
    peak_intensity.backward()
    assert z_param.grad is not None and torch.isfinite(z_param.grad)
    assert zern_param.grad is not None and torch.all(torch.isfinite(zern_param.grad))
