# Copyright 2026, Vinothan N. Manoharan
#
# This file is part of the pymie Python package.
#
# This package is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This package is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License along with
# this package. If not, see <https://www.gnu.org/licenses/>.
"""Tests for the xmie module.

The functions in xmie call the functions in mie. These tests check that the
inputs are converted correctly and that the functions in mie are called exactly
as specified. The tests in test_mie.py check the physics.

Parts of this module were written with assistance from Claude Opus 5.5.
"""
import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_equal

from .. import (Quantity, LENGTH_UNIT, Coord, Attr, mie, xmie, UNPOLARIZED,
                X_POLARIZED)
from .. import (cross_sections, efficiencies, differential_cross_section,
                scattering_amplitudes, integrated_cross_section)


WAVELENGTH = Quantity(np.array([450.0, 550.0, 650.0]), "nm")
RADIUS = Quantity(np.array([100.0, 200.0, 300.0, 400.0]), "nm")
# dispersive particle index, one value per wavelength
N_PARTICLE = xr.DataArray([1.60 + 0.01j, 1.59 + 0.01j, 1.58 + 0.01j],
                          dims=Coord.WAVELEN)
N_MATRIX = 1.33


class TestMXK():
    """Tests conversion of physical inputs to the index ratio and size
    parameter."""

    def test_values(self):
        # make sure _mxk() returns values in the correct units
        m, x, k = xmie._mxk(WAVELENGTH, RADIUS, N_PARTICLE, N_MATRIX)
        assert m.dims == x.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.LAYER)
        m_np = mie.m(N_PARTICLE.values[:, np.newaxis], N_MATRIX)
        x_np = mie.x(WAVELENGTH, N_MATRIX, RADIUS[:, np.newaxis])
        assert_equal(m.isel({Coord.RADIUS: 0}).values, m_np)
        # x is computed in standard units and in a different order from
        # mie.x(), so the two can differ by a few roundings
        assert_allclose(x.values, x_np, rtol=4*np.finfo(float).eps)
        assert_allclose(k.values,
                        2*np.pi*N_MATRIX/WAVELENGTH.to(LENGTH_UNIT).magnitude)

    def test_plain_numbers(self):
        # plain numbers are taken to be in standard units
        m, x, _ = xmie._mxk(0.5, 0.1, 1.59, 1.33)
        _, x_q, _ = xmie._mxk(Quantity(0.5, LENGTH_UNIT),
                              Quantity(0.1, LENGTH_UNIT), 1.59, 1.33)
        assert_equal(x.values, x_q.values)

    def test_layers(self):
        # trailing axis of radius specified as 2D array should become layer
        # dimension in DataArray
        radius = Quantity(np.array([[100.0, 120.0]]), "nm")
        n_particle = xr.DataArray([1.59, 1.45], dims=Coord.LAYER)
        m, x, _ = xmie._mxk(Quantity(633.0, "nm"), radius, n_particle,
                            1.33)
        assert m.sizes[Coord.LAYER] == x.sizes[Coord.LAYER] == 2
        assert_equal(m.squeeze().values, [1.59/1.33, 1.45/1.33])

    def test_index_coordinates(self):
        # a 1D index along a new dimension gets its values as coordinates
        n_particle = xr.DataArray([1.4, 1.5, 1.6], dims="n_particle")
        m, _, _ = xmie._mxk(WAVELENGTH, RADIUS, n_particle, N_MATRIX)
        assert_equal(m["n_particle"].values, [1.4, 1.5, 1.6])
        # but not along wavelength
        m, _, _ = xmie._mxk(WAVELENGTH, RADIUS, N_PARTICLE, N_MATRIX)
        assert_allclose(m[Coord.WAVELEN].values, [0.45, 0.55, 0.65])

    def test_index_as_array(self):
        # the dimensions of a plain array would be ambiguous
        with pytest.raises(TypeError):
            xmie._mxk(WAVELENGTH, RADIUS, np.array([1.5, 1.6, 1.7]),
                      N_MATRIX)

    def test_matrix_index_over_layers(self):
        # matrix with a layer dimension should raise an exception
        n_matrix = xr.DataArray([1.33, 1.34], dims=Coord.LAYER)
        with pytest.raises(ValueError):
            xmie._mxk(WAVELENGTH, RADIUS, 1.59, n_matrix)

    def test_wrong_number_of_wavelengths(self):
        # exception should be raised when the number of wavelengths in
        # n_particle doesn't match the number of wavelengths passed
        n_particle = xr.DataArray([1.5, 1.6], dims=Coord.WAVELEN)
        with pytest.raises(ValueError):
            xmie._mxk(WAVELENGTH, RADIUS, n_particle, N_MATRIX)


def mie_inputs():
    """m, x, and k for the test inputs, computed with mie.m() and mie.x().

    The leading axes of x are (radius, wavelength), as in the outputs of xmie.
    The lengths are converted to standard units first, so that the results are
    the same as those of xmie._mxk() to the last bit."""
    wavelength = WAVELENGTH.to(LENGTH_UNIT)
    x = mie.x(wavelength, N_MATRIX, RADIUS.to(LENGTH_UNIT)[:, np.newaxis])
    m = mie.m(N_PARTICLE.values[:, np.newaxis], N_MATRIX)
    k = 2*np.pi*N_MATRIX/wavelength.magnitude
    return m, x, k


def test_cross_sections():
    """Tests that cross_sections() calls mie.calc_cross_sections() as
    specified and labels the output."""
    cs = cross_sections(WAVELENGTH, RADIUS, N_PARTICLE, N_MATRIX)
    m, x, k = mie_inputs()
    expected = mie.calc_cross_sections(m, x)
    for var, e in zip(["cscat", "cext", "cabs", "cback"], expected[:4]):
        assert cs[var].dims == (Coord.RADIUS, Coord.WAVELEN)
        assert_equal(cs[var].values, e/np.abs(k)**2)
        assert cs[var].attrs["units"] == f"{LENGTH_UNIT**2:~P}"
        assert cs[var].attrs[Attr.LENGTH_UNIT] == LENGTH_UNIT
        assert "long_name" in cs[var].attrs
    assert_equal(cs["g"].values, expected[4])
    assert "units" not in cs["g"].attrs

    # coordinates in standard units and as given
    assert_allclose(cs[Coord.WAVELEN].values, [0.45, 0.55, 0.65])
    assert_equal(cs[Coord.WAVELEN_USER].values, WAVELENGTH.magnitude)
    assert_equal(cs[Coord.RADIUS_USER].values, RADIUS.magnitude)


def test_efficiencies():
    """Tests that efficiencies() calls mie.calc_efficiencies() as specified
    and labels the output."""
    qs = efficiencies(WAVELENGTH, RADIUS, N_PARTICLE, N_MATRIX)
    m, x, _ = mie_inputs()
    expected = mie.calc_efficiencies(m, x)
    for var, e in zip(["qscat", "qext", "qback"], expected):
        assert qs[var].dims == (Coord.RADIUS, Coord.WAVELEN)
        assert_equal(qs[var].values, e)
        assert "long_name" in qs[var].attrs


def test_scalar_inputs():
    """A single wavelength and radius give a Dataset with dims of length 1.
    """
    cs = cross_sections(Quantity(633.0, "nm"), Quantity(500.0, "nm"), 1.59,
                        1.33)
    assert cs["cscat"].dims == (Coord.RADIUS, Coord.WAVELEN)
    assert cs["cscat"].shape == (1, 1)


def test_index_dimension():
    """A calculation over a range of indices has the index as a dimension
    and coordinate, after radius and wavelength."""
    n_particle = xr.DataArray(np.linspace(1.35, 2.0, 5), dims="n_particle")
    qs = efficiencies(Quantity(633.0, "nm"), RADIUS, n_particle, 1.33)
    assert qs["qext"].dims == (Coord.RADIUS, Coord.WAVELEN, "n_particle")
    assert_equal(qs["n_particle"].values, n_particle.values)


def test_layered_particles():
    """Cross sections of layered particles should be labeled by the outer
    radius."""
    core = np.array([50.0, 100.0, 150.0])
    radius = Quantity(np.stack([core, core + 20], axis=-1), "nm")
    n_particle = xr.DataArray([1.59, 1.45], dims=Coord.LAYER)
    cs = cross_sections(Quantity(633.0, "nm"), radius, n_particle, 1.33)
    assert cs["cscat"].dims == (Coord.RADIUS, Coord.WAVELEN)
    assert_equal(cs[Coord.RADIUS_USER].values, core + 20)


THETA = Quantity(np.linspace(10.0, 170.0, 9), "deg")


def test_differential_cross_section():
    """Tests that differential_cross_section() calls mie.calc_ang_scat() as
    specified and labels the output."""
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         N_MATRIX, THETA)
    assert diff_cs.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.THETAIDX,
                            Coord.POL)
    assert_equal(diff_cs[Coord.POL].values, ["par", "perp", "total"])
    m, x, k = mie_inputs()
    thetas = THETA.to("rad").magnitude
    expected = (mie.calc_ang_scat(m, x, thetas)
                / np.abs(k[:, np.newaxis, np.newaxis])**2)
    channels = diff_cs.sel({Coord.POL: ["par", "perp"]})
    assert_equal(channels.values, expected)
    assert_equal(diff_cs.sel({Coord.POL: "total"}).values,
                 channels.sum(Coord.POL).values)
    assert diff_cs.attrs["units"] == f"{LENGTH_UNIT**2:~P}/sr"
    assert diff_cs.attrs[Attr.LENGTH_UNIT] == LENGTH_UNIT

    # angle coordinates in radians and degrees
    assert_allclose(diff_cs[Coord.THETA].values, thetas)
    assert_allclose(diff_cs[Coord.THETA_DEGREE].values, THETA.magnitude)


def test_differential_cross_section_phi():
    """Tests the theta-phi grid and the polarization of the incident light."""
    phi = Quantity(np.linspace(0.0, 360.0, 7), "deg")
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         N_MATRIX, THETA, phi=phi,
                                         polarization=X_POLARIZED)
    assert diff_cs.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.THETAIDX,
                            Coord.PHIIDX, Coord.POL)
    m, x, k = mie_inputs()
    expected = (mie.calc_ang_scat(m, x, THETA.to("rad").magnitude,
                                  phis=phi.to("rad").magnitude,
                                  polarization=X_POLARIZED)
                / np.abs(k[:, np.newaxis, np.newaxis, np.newaxis])**2)
    channels = diff_cs.sel({Coord.POL: ["par", "perp"]})
    assert_equal(channels.values, expected)
    assert_allclose(diff_cs[Coord.PHI_DEGREE].values, phi.magnitude)


def test_differential_cross_section_distance():
    """Tests that the distance is passed to mie.calc_ang_scat() as kd, which
    attenuates the intensity in an absorbing matrix."""
    n_matrix = 1.33 + 0.001j
    distance = Quantity(10.0, "um")
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         n_matrix, THETA, distance=distance)
    wavelength = WAVELENGTH.to(LENGTH_UNIT)
    x = mie.x(wavelength, n_matrix, RADIUS.to(LENGTH_UNIT)[:, np.newaxis])
    m = mie.m(N_PARTICLE.values[:, np.newaxis], n_matrix)
    k = 2*np.pi*n_matrix/wavelength.magnitude
    kd = k*distance.to(LENGTH_UNIT).magnitude
    expected = (mie.calc_ang_scat(m, x, THETA.to("rad").magnitude, kd=kd)
                / np.abs(k[:, np.newaxis, np.newaxis])**2)
    assert_equal(diff_cs.sel({Coord.POL: ["par", "perp"]}).values, expected)


def test_scattering_amplitudes():
    """Tests that scattering_amplitudes() calls
    mie.amplitude_scattering_matrix() as specified, with S2 as the parallel
    channel and S1 as the perpendicular channel."""
    amplitudes = scattering_amplitudes(WAVELENGTH, RADIUS, N_PARTICLE,
                                       N_MATRIX, THETA)
    assert amplitudes.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.THETAIDX,
                               Coord.POL)
    m, x, _ = mie_inputs()
    s1, s2 = mie.amplitude_scattering_matrix(m, x, THETA.to("rad").magnitude)
    assert_equal(amplitudes.sel({Coord.POL: "par"}).values, s2)
    assert_equal(amplitudes.sel({Coord.POL: "perp"}).values, s1)


def test_angles_in_radians():
    """Tests that plain numbers for angles are taken to be in radians."""
    thetas = THETA.to("rad").magnitude
    diff_cs_q = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                           N_MATRIX, THETA)
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         N_MATRIX, thetas)
    assert_equal(diff_cs.values, diff_cs_q.values)


def test_integrated_cross_section():
    """Tests that integrated_cross_section() calls mie.integrate_intensity()
    as specified and labels the output."""
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         N_MATRIX, THETA)
    assert diff_cs.attrs[Attr.INCIDENT_POLARIZATION] == UNPOLARIZED
    cs = integrated_cross_section(diff_cs)
    assert cs.dims == (Coord.RADIUS, Coord.WAVELEN)
    m, x, k = mie_inputs()
    thetas = THETA.to("rad").magnitude
    dscat = (mie.calc_ang_scat(m, x, thetas)
             / np.abs(k[:, np.newaxis, np.newaxis])**2)
    expected = mie.integrate_intensity(dscat, thetas, polarization=UNPOLARIZED)
    assert_equal(cs.values, expected)
    # without a distance, there is no kd to pass
    assert Coord.KD not in diff_cs.coords
    assert cs.attrs["units"] == f"{LENGTH_UNIT**2:~P}"
    assert cs.attrs[Attr.LENGTH_UNIT] == LENGTH_UNIT
    assert "long_name" in cs.attrs

    # the incident polarization attribute is kept when the differential cross
    # section is multiplied by another array, so the product can be integrated
    cosines = np.cos(diff_cs[Coord.THETA])
    expected = mie.integrate_intensity(dscat*np.cos(thetas)[:, np.newaxis],
                                       thetas, polarization=UNPOLARIZED)
    assert_equal(integrated_cross_section(diff_cs*cosines).values, expected)

    # range of azimuthal angles
    cs = integrated_cross_section(diff_cs, phi_min=Quantity(30.0, "deg"),
                                  phi_max=Quantity(90.0, "deg"))
    expected = mie.integrate_intensity(dscat, thetas,
                                       polarization=UNPOLARIZED,
                                       phi_min=np.pi/6, phi_max=np.pi/2)
    assert_equal(cs.values, expected)


def test_integrated_cross_section_phi():
    """Tests integration over a grid of theta and phi for polarized light."""
    phis = np.linspace(0.0, 2*np.pi, 7)
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         N_MATRIX, THETA, phi=phis,
                                         polarization=X_POLARIZED)
    cs = integrated_cross_section(diff_cs)
    m, x, k = mie_inputs()
    thetas = THETA.to("rad").magnitude
    dscat = (mie.calc_ang_scat(m, x, thetas, phis=phis,
                               polarization=X_POLARIZED)
             / np.abs(k[:, np.newaxis, np.newaxis, np.newaxis])**2)
    expected = mie.integrate_intensity(dscat, thetas, phis=phis,
                                       polarization=X_POLARIZED)
    assert_equal(cs.values, expected)


def test_integrated_cross_section_distance():
    """Tests that the kd of the differential cross section is passed to
    mie.integrate_intensity()."""
    n_matrix = 1.33 + 0.001j
    distance = Quantity(10.0, "um")
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         n_matrix, THETA, distance=distance)
    cs = integrated_cross_section(diff_cs)
    wavelength = WAVELENGTH.to(LENGTH_UNIT)
    x = mie.x(wavelength, n_matrix, RADIUS.to(LENGTH_UNIT)[:, np.newaxis])
    m = mie.m(N_PARTICLE.values[:, np.newaxis], n_matrix)
    k = 2*np.pi*n_matrix/wavelength.magnitude
    kd = k*distance.to(LENGTH_UNIT).magnitude
    assert diff_cs[Coord.KD].dims == (Coord.WAVELEN,)
    assert_equal(diff_cs[Coord.KD].values, kd)

    thetas = THETA.to("rad").magnitude
    dscat = (mie.calc_ang_scat(m, x, thetas, kd=kd)
             / np.abs(k[:, np.newaxis, np.newaxis])**2)
    expected = mie.integrate_intensity(dscat, thetas, kd=kd,
                                       polarization=UNPOLARIZED)
    assert_equal(cs.values, expected)


def test_integrated_cross_section_no_polarization():
    """A DataArray without the incident polarization attribute raises
    ValueError."""
    diff_cs = differential_cross_section(WAVELENGTH, RADIUS, N_PARTICLE,
                                         N_MATRIX, THETA)
    with pytest.raises(ValueError):
        integrated_cross_section(diff_cs.drop_attrs())
