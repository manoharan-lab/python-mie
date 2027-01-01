# Copyright 2026-2027, Vinothan N. Manoharan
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


class TestInputs():
    """Tests conversion of physical inputs to the index ratio and size
    parameter."""

    wavelength = Quantity(np.array([450.0, 550.0, 650.0]), "nm")
    radius = Quantity(np.array([100.0, 200.0, 300.0, 400.0]), "nm")
    # dispersive particle index, one value per wavelength
    n_particle = xr.DataArray([1.60 + 0.01j, 1.59 + 0.01j, 1.58 + 0.01j],
                              dims=Coord.WAVELEN)
    n_matrix = 1.33

    def test_values(self):
        # make sure _mxk() returns values in the correct units
        m, x, k = xmie._mxk(self.wavelength, self.radius, self.n_particle,
                            self.n_matrix)
        assert m.dims == x.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.LAYER)
        m_np = mie.m(self.n_particle.values[:, np.newaxis], self.n_matrix)
        x_np = mie.x(self.wavelength, self.n_matrix,
                     self.radius[:, np.newaxis])
        assert_equal(m.isel({Coord.RADIUS: 0}).values, m_np)
        # x is computed in standard units and in a different order from
        # mie.x(), so the two can differ by a few roundings
        assert_allclose(x.values, x_np, rtol=4*np.finfo(float).eps)
        wavelength = self.wavelength.to(LENGTH_UNIT).magnitude
        assert_allclose(k.values, 2*np.pi*self.n_matrix/wavelength)

    def test_plain_numbers(self):
        # plain numbers are taken to be in standard units
        m, x, _ = xmie._mxk(0.5, 0.1, 1.59, 1.33)
        _, x_q, _ = xmie._mxk(Quantity(0.5, LENGTH_UNIT),
                              Quantity(0.1, LENGTH_UNIT), 1.59, 1.33)
        assert_equal(x.values, x_q.values)

    def test_radius_as_dataarray(self):
        # a DataArray radius is taken to be in standard units, and without a
        # layer dimension it is the radius of a homogeneous sphere
        radius = xr.DataArray(self.radius.to(LENGTH_UNIT).magnitude,
                              dims="size_index")
        _, x, _ = xmie._mxk(self.wavelength, radius, self.n_particle,
                            self.n_matrix)
        assert x.dims == ("size_index", Coord.WAVELEN, Coord.LAYER)
        _, x_q, _ = xmie._mxk(self.wavelength, self.radius, self.n_particle,
                              self.n_matrix)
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
        m, _, _ = xmie._mxk(self.wavelength, self.radius, n_particle,
                            self.n_matrix)
        assert_equal(m["n_particle"].values, [1.4, 1.5, 1.6])
        # but not along wavelength
        m, _, _ = xmie._mxk(self.wavelength, self.radius, self.n_particle,
                            self.n_matrix)
        assert_allclose(m[Coord.WAVELEN].values, [0.45, 0.55, 0.65])

    def test_index_as_array(self):
        # the dimensions of a plain array would be ambiguous
        with pytest.raises(TypeError):
            xmie._mxk(self.wavelength, self.radius,
                      np.array([1.5, 1.6, 1.7]), self.n_matrix)

    def test_matrix_index_over_layers(self):
        # matrix with a layer dimension should raise an exception
        n_matrix = xr.DataArray([1.33, 1.34], dims=Coord.LAYER)
        with pytest.raises(ValueError):
            xmie._mxk(self.wavelength, self.radius, 1.59, n_matrix)

    def test_wrong_number_of_wavelengths(self):
        # exception should be raised when the number of wavelengths in
        # n_particle doesn't match the number of wavelengths passed
        n_particle = xr.DataArray([1.5, 1.6], dims=Coord.WAVELEN)
        with pytest.raises(ValueError):
            xmie._mxk(self.wavelength, self.radius, n_particle, self.n_matrix)


def mie_inputs(wavelength, radius, n_particle, n_matrix):
    """m, x, and k for the given inputs, computed with mie.m() and mie.x().

    The leading axes of x are (radius, wavelength), as in the outputs of xmie.
    The lengths are converted to standard units first, so that the results are
    the same as those of xmie._mxk() to the last bit."""
    wavelength = wavelength.to(LENGTH_UNIT)
    x = mie.x(wavelength, n_matrix, radius.to(LENGTH_UNIT)[:, np.newaxis])
    m = mie.m(n_particle.values[:, np.newaxis], n_matrix)
    k = 2*np.pi*n_matrix/wavelength.magnitude
    return m, x, k


class TestCrossSections():
    """Tests the functions that calculate cross sections and efficiencies."""

    wavelength = Quantity(np.array([450.0, 550.0, 650.0]), "nm")
    radius = Quantity(np.array([100.0, 200.0, 300.0, 400.0]), "nm")
    # dispersive particle index, one value per wavelength
    n_particle = xr.DataArray([1.60 + 0.01j, 1.59 + 0.01j, 1.58 + 0.01j],
                              dims=Coord.WAVELEN)
    n_matrix = 1.33

    def test_cross_sections(self):
        """Tests that cross_sections() calls mie.calc_cross_sections() as
        specified and labels the output."""
        cs = cross_sections(self.wavelength, self.radius, self.n_particle,
                            self.n_matrix)
        m, x, k = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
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
        assert_equal(cs[Coord.WAVELEN_USER].values, self.wavelength.magnitude)
        assert_equal(cs[Coord.RADIUS_USER].values, self.radius.magnitude)

    def test_efficiencies(self):
        """Tests that efficiencies() calls mie.calc_efficiencies() as specified
        and labels the output."""
        qs = efficiencies(self.wavelength, self.radius, self.n_particle,
                          self.n_matrix)
        m, x, _ = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        expected = mie.calc_efficiencies(m, x)
        for var, e in zip(["qscat", "qext", "qback"], expected):
            assert qs[var].dims == (Coord.RADIUS, Coord.WAVELEN)
            assert_equal(qs[var].values, e)
            assert "long_name" in qs[var].attrs

    def test_scalar_inputs(self):
        """A single wavelength and radius give a Dataset with dims of length
        1."""
        cs = cross_sections(Quantity(633.0, "nm"), Quantity(500.0, "nm"),
                            1.59, 1.33)
        assert cs["cscat"].dims == (Coord.RADIUS, Coord.WAVELEN)
        assert cs["cscat"].shape == (1, 1)

    def test_index_dimension(self):
        """A calculation over a range of indices has the index as a dimension
        and coordinate, after radius and wavelength."""
        n_particle = xr.DataArray(np.linspace(1.35, 2.0, 5),
                                  dims="n_particle")
        qs = efficiencies(Quantity(633.0, "nm"), self.radius, n_particle,
                          1.33)
        assert qs["qext"].dims == (Coord.RADIUS, Coord.WAVELEN, "n_particle")
        assert_equal(qs["n_particle"].values, n_particle.values)

        # the same for the matrix index
        n_matrix = xr.DataArray(np.linspace(1.0, 1.5, 5), dims="n_matrix")
        qs = efficiencies(Quantity(633.0, "nm"), self.radius, 1.59, n_matrix)
        assert qs["qext"].dims == (Coord.RADIUS, Coord.WAVELEN, "n_matrix")

    def test_layered_particles(self):
        """Cross sections of layered particles should be labeled by the outer
        radius."""
        core = np.array([50.0, 100.0, 150.0])
        radius = Quantity(np.stack([core, core + 20], axis=-1), "nm")
        n_particle = xr.DataArray([1.59, 1.45], dims=Coord.LAYER)
        cs = cross_sections(Quantity(633.0, "nm"), radius, n_particle, 1.33)
        assert cs["cscat"].dims == (Coord.RADIUS, Coord.WAVELEN)
        assert_equal(cs[Coord.RADIUS_USER].values, core + 20)


class TestAngular():
    """Tests the functions that calculate angle-dependent quantities and
    integrate them over angles."""

    wavelength = Quantity(np.array([450.0, 550.0, 650.0]), "nm")
    radius = Quantity(np.array([100.0, 200.0, 300.0, 400.0]), "nm")
    # dispersive particle index, one value per wavelength
    n_particle = xr.DataArray([1.60 + 0.01j, 1.59 + 0.01j, 1.58 + 0.01j],
                              dims=Coord.WAVELEN)
    n_matrix = 1.33
    theta = Quantity(np.linspace(10.0, 170.0, 9), "deg")

    def test_differential_cross_section(self):
        """Tests that differential_cross_section() calls mie.calc_ang_scat()
        as specified and labels the output."""
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             self.theta)
        assert diff_cs.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.THETAIDX,
                                Coord.POL)
        assert_equal(diff_cs[Coord.POL].values, ["par", "perp", "total"])
        m, x, k = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        thetas = self.theta.to("rad").magnitude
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
        assert_allclose(diff_cs[Coord.THETA_DEGREE].values,
                        self.theta.magnitude)

    def test_differential_cross_section_phi(self):
        """Tests the theta-phi grid and the polarization of the incident
        light."""
        phi = Quantity(np.linspace(0.0, 360.0, 7), "deg")
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             self.theta, phi=phi,
                                             polarization=X_POLARIZED)
        assert diff_cs.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.THETAIDX,
                                Coord.PHIIDX, Coord.POL)
        m, x, k = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        expected = (mie.calc_ang_scat(m, x, self.theta.to("rad").magnitude,
                                      phis=phi.to("rad").magnitude,
                                      polarization=X_POLARIZED)
                    / np.abs(k[:, np.newaxis, np.newaxis, np.newaxis])**2)
        channels = diff_cs.sel({Coord.POL: ["par", "perp"]})
        assert_equal(channels.values, expected)
        assert_allclose(diff_cs[Coord.PHI_DEGREE].values, phi.magnitude)

    def test_differential_cross_section_distance(self):
        """Tests that the distances are passed to mie.calc_ang_scat() as kd,
        which attenuates the intensity in an absorbing matrix, and that they
        form a distance dimension."""
        n_matrix = 1.33 + 0.001j
        distance = Quantity(np.array([1.0, 10.0, 100.0]), "um")
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, n_matrix,
                                             self.theta, distance=distance)
        assert diff_cs.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.DISTANCE,
                                Coord.THETAIDX, Coord.POL)
        assert_equal(diff_cs[Coord.DISTANCE_USER].values, distance.magnitude)
        # axes of length 1 for distance in m and x, as apply_ufunc inserts
        wavelength = self.wavelength.to(LENGTH_UNIT)
        x = mie.x(wavelength, n_matrix,
                  self.radius.to(LENGTH_UNIT)[:, np.newaxis])
        x = x[:, :, np.newaxis, :]
        m = mie.m(self.n_particle.values[:, np.newaxis], n_matrix)
        m = m[:, np.newaxis, :]
        k = 2*np.pi*n_matrix/wavelength.magnitude
        kd = k[:, np.newaxis]*distance.to(LENGTH_UNIT).magnitude
        expected = (mie.calc_ang_scat(m, x, self.theta.to("rad").magnitude,
                                      kd=kd)
                    / np.abs(k[:, np.newaxis, np.newaxis, np.newaxis])**2)
        assert_equal(diff_cs.sel({Coord.POL: ["par", "perp"]}).values,
                     expected)

        # a single distance gives a distance dimension of length 1
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, n_matrix,
                                             self.theta,
                                             distance=Quantity(10.0, "um"))
        assert diff_cs.sizes[Coord.DISTANCE] == 1

    def test_scattering_amplitudes(self):
        """Tests that scattering_amplitudes() calls
        mie.amplitude_scattering_matrix() as specified, with S2 as the parallel
        channel and S1 as the perpendicular channel."""
        amplitudes = scattering_amplitudes(self.wavelength, self.radius,
                                           self.n_particle, self.n_matrix,
                                           self.theta)
        assert amplitudes.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.THETAIDX,
                                   Coord.POL)
        m, x, _ = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        s1, s2 = mie.amplitude_scattering_matrix(
            m, x, self.theta.to("rad").magnitude)
        assert_equal(amplitudes.sel({Coord.POL: "par"}).values, s2)
        assert_equal(amplitudes.sel({Coord.POL: "perp"}).values, s1)

    def test_angles_in_radians(self):
        """Tests that plain numbers for angles are taken to be in radians."""
        thetas = self.theta.to("rad").magnitude
        diff_cs_q = differential_cross_section(self.wavelength, self.radius,
                                               self.n_particle, self.n_matrix,
                                               self.theta)
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             thetas)
        assert_equal(diff_cs.values, diff_cs_q.values)

    def test_angles_as_dataarray(self):
        """Tests angles that depend on wavelength, given as a DataArray."""
        # a different range of angles at each wavelength
        thetas = (self.theta.to("rad").magnitude
                  * np.array([1.0, 0.9, 0.8])[:, np.newaxis])
        theta = xr.DataArray(thetas, dims=(Coord.WAVELEN, Coord.THETAIDX))
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             theta)
        assert diff_cs.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.THETAIDX,
                                Coord.POL)
        m, x, k = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        dscat = (mie.calc_ang_scat(m, x, thetas)
                 / np.abs(k[:, np.newaxis, np.newaxis])**2)
        assert_equal(diff_cs.sel({Coord.POL: ["par", "perp"]}).values, dscat)
        assert diff_cs[Coord.THETA].dims == (Coord.WAVELEN, Coord.THETAIDX)
        assert_equal(diff_cs[Coord.THETA].values, thetas)
        assert_equal(diff_cs[Coord.THETA_DEGREE].values, np.rad2deg(thetas))

        amplitudes = scattering_amplitudes(self.wavelength, self.radius,
                                           self.n_particle, self.n_matrix,
                                           theta)
        s1, s2 = mie.amplitude_scattering_matrix(m, x, thetas)
        assert_equal(amplitudes.sel({Coord.POL: "par"}).values, s2)
        assert_equal(amplitudes.sel({Coord.POL: "perp"}).values, s1)

        expected = mie.integrate_intensity(dscat, thetas,
                                           polarization=UNPOLARIZED)
        assert_equal(integrated_cross_section(diff_cs).values, expected)

    def test_angles_on_detector(self):
        """Tests angles paired at each pixel of a detector, through the pixel
        dimensions, with theta_index and phi_index of length 1."""
        distance = 5.0
        x_pixel = xr.DataArray(np.linspace(-10.0, 10.0, 5), dims="x")
        y_pixel = xr.DataArray(np.linspace(-10.0, 10.0, 4), dims="y")
        r = np.sqrt(x_pixel**2 + y_pixel**2 + distance**2)
        theta = np.arccos(distance/r).expand_dims(
            {Coord.THETAIDX: 1}, axis=-1)
        # phi has dimensions (y, x), in the opposite order from theta, so
        # that the pixels must be paired by name
        phi = np.arctan2(y_pixel, x_pixel).expand_dims(
            {Coord.PHIIDX: 1}, axis=-1)
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             theta, phi=phi,
                                             polarization=X_POLARIZED)
        assert diff_cs.dims == (Coord.RADIUS, Coord.WAVELEN, "x", "y",
                                Coord.THETAIDX, Coord.PHIIDX, Coord.POL)
        # the pixel dimensions are angle_leading_dims in mie, which broadcast
        # against axes of length 1 in m and x
        m, x, k = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        m = m[:, np.newaxis, np.newaxis, :]
        x = x[:, :, np.newaxis, np.newaxis, :]
        thetas = theta.values
        phis = phi.transpose("x", "y", Coord.PHIIDX).values
        expected = (mie.calc_ang_scat(m, x, thetas, phis=phis,
                                      polarization=X_POLARIZED)
                    / np.abs(k[:, np.newaxis, np.newaxis, np.newaxis,
                               np.newaxis, np.newaxis])**2)
        assert_equal(diff_cs.sel({Coord.POL: ["par", "perp"]}).values,
                     expected)

    def test_angles_without_index_dimension(self):
        """Angles given as a DataArray must have a theta_index (or phi_index)
        dimension."""
        theta = xr.DataArray(self.theta.to("rad").magnitude, dims="detector")
        with pytest.raises(ValueError):
            differential_cross_section(self.wavelength, self.radius,
                                       self.n_particle, self.n_matrix, theta)

    def test_integrated_cross_section(self):
        """Tests that integrated_cross_section() calls
        mie.integrate_intensity() as specified and labels the output."""
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             self.theta)
        assert diff_cs.attrs[Attr.INCIDENT_POLARIZATION] == UNPOLARIZED
        cs = integrated_cross_section(diff_cs)
        assert cs.dims == (Coord.RADIUS, Coord.WAVELEN)
        m, x, k = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        thetas = self.theta.to("rad").magnitude
        dscat = (mie.calc_ang_scat(m, x, thetas)
                 / np.abs(k[:, np.newaxis, np.newaxis])**2)
        expected = mie.integrate_intensity(dscat, thetas,
                                           polarization=UNPOLARIZED)
        assert_equal(cs.values, expected)
        # without a distance, there is no kd to pass and no distance coordinate
        assert Coord.KD not in diff_cs.coords
        assert Coord.DISTANCE not in diff_cs.coords
        assert cs.attrs["units"] == f"{LENGTH_UNIT**2:~P}"
        assert cs.attrs[Attr.LENGTH_UNIT] == LENGTH_UNIT
        assert "long_name" in cs.attrs
        assert cs.attrs[Attr.INCIDENT_POLARIZATION] == UNPOLARIZED
        # the coordinates keep their labels
        assert cs[Coord.RADIUS_USER].attrs == diff_cs[Coord.RADIUS_USER].attrs

        # the incident polarization attribute is kept when the differential
        # cross section is multiplied by another array, so the product can be
        # integrated
        cosines = np.cos(diff_cs[Coord.THETA])
        expected = mie.integrate_intensity(
            dscat*np.cos(thetas)[:, np.newaxis], thetas,
            polarization=UNPOLARIZED)
        assert_equal(integrated_cross_section(diff_cs*cosines).values,
                     expected)

        # range of azimuthal angles
        cs = integrated_cross_section(diff_cs, phi_min=Quantity(30.0, "deg"),
                                      phi_max=Quantity(90.0, "deg"))
        expected = mie.integrate_intensity(dscat, thetas,
                                           polarization=UNPOLARIZED,
                                           phi_min=np.pi/6, phi_max=np.pi/2)
        assert_equal(cs.values, expected)

    def test_integrated_cross_section_phi(self):
        """Tests integration over a grid of theta and phi for polarized
        light."""
        phis = np.linspace(0.0, 2*np.pi, 7)
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             self.theta, phi=phis,
                                             polarization=X_POLARIZED)
        cs = integrated_cross_section(diff_cs)
        m, x, k = mie_inputs(self.wavelength, self.radius, self.n_particle,
                             self.n_matrix)
        thetas = self.theta.to("rad").magnitude
        dscat = (mie.calc_ang_scat(m, x, thetas, phis=phis,
                                   polarization=X_POLARIZED)
                 / np.abs(k[:, np.newaxis, np.newaxis, np.newaxis])**2)
        expected = mie.integrate_intensity(dscat, thetas, phis=phis,
                                           polarization=X_POLARIZED)
        assert_equal(cs.values, expected)

    def test_integrated_cross_section_distance(self):
        """Tests that the kd of the differential cross section is passed to
        mie.integrate_intensity()."""
        n_matrix = 1.33 + 0.001j
        distance = Quantity(np.array([1.0, 10.0, 100.0]), "um")
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, n_matrix,
                                             self.theta, distance=distance)
        cs = integrated_cross_section(diff_cs)
        assert cs.dims == (Coord.RADIUS, Coord.WAVELEN, Coord.DISTANCE)
        wavelength = self.wavelength.to(LENGTH_UNIT)
        x = mie.x(wavelength, n_matrix,
                  self.radius.to(LENGTH_UNIT)[:, np.newaxis])
        x = x[:, :, np.newaxis, :]
        m = mie.m(self.n_particle.values[:, np.newaxis], n_matrix)
        m = m[:, np.newaxis, :]
        k = 2*np.pi*n_matrix/wavelength.magnitude
        kd = k[:, np.newaxis]*distance.to(LENGTH_UNIT).magnitude
        assert diff_cs[Coord.KD].dims == (Coord.WAVELEN, Coord.DISTANCE)
        assert_equal(diff_cs[Coord.KD].values, kd)

        thetas = self.theta.to("rad").magnitude
        dscat = (mie.calc_ang_scat(m, x, thetas, kd=kd)
                 / np.abs(k[:, np.newaxis, np.newaxis, np.newaxis])**2)
        expected = mie.integrate_intensity(dscat, thetas, kd=kd,
                                           polarization=UNPOLARIZED)
        assert_equal(cs.values, expected)

    def test_integrated_cross_section_no_polarization(self):
        """A DataArray without the incident polarization attribute raises
        ValueError."""
        diff_cs = differential_cross_section(self.wavelength, self.radius,
                                             self.n_particle, self.n_matrix,
                                             self.theta)
        with pytest.raises(ValueError):
            integrated_cross_section(diff_cs.drop_attrs())
