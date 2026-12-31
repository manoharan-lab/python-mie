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

from .. import Quantity, LENGTH_UNIT, Coord, Attr, mie, xmie
from .. import cross_sections, efficiencies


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
        assert m.dims == x.dims == (Coord.WAVELEN, Coord.LAYER, Coord.RADIUS)
        m_np = mie.m(N_PARTICLE.values[:, np.newaxis], N_MATRIX)
        x_np = mie.x(WAVELENGTH, N_MATRIX, RADIUS[:, np.newaxis])
        assert_equal(m.isel({Coord.RADIUS: 0}).values, m_np)
        # x is computed in standard units and in a different order from
        # mie.x(), so the two can differ by a few roundings
        assert_allclose(x.transpose(Coord.RADIUS, Coord.WAVELEN,
                                    Coord.LAYER).values,
                        x_np, rtol=4*np.finfo(float).eps)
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
    """m, x, and k for the test inputs, computed with mie.m() and mie.x(),
    with the leading axes (radius, wavelength). The lengths are converted to
    standard units first, so that the results are the same as those of
    xmie._mxk() to the last bit."""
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
    dims = (Coord.WAVELEN, Coord.RADIUS)
    for var, e in zip(["cscat", "cext", "cabs", "cback"], expected[:4]):
        assert cs[var].dims == dims
        assert_equal(cs[var].transpose(Coord.RADIUS, Coord.WAVELEN).values,
                     e/np.abs(k)**2)
        assert cs[var].attrs["units"] == f"{LENGTH_UNIT**2:~P}"
        assert cs[var].attrs[Attr.LENGTH_UNIT] == LENGTH_UNIT
        assert "long_name" in cs[var].attrs
    assert_equal(cs["g"].transpose(Coord.RADIUS, Coord.WAVELEN).values,
                 expected[4])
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
        assert qs[var].dims == (Coord.WAVELEN, Coord.RADIUS)
        assert_equal(qs[var].transpose(Coord.RADIUS, Coord.WAVELEN).values,
                     e)
        assert "long_name" in qs[var].attrs


def test_scalar_inputs():
    """A single wavelength and radius give a Dataset with dims of length 1.
    """
    cs = cross_sections(Quantity(633.0, "nm"), Quantity(500.0, "nm"), 1.59,
                        1.33)
    assert cs["cscat"].dims == (Coord.WAVELEN, Coord.RADIUS)
    assert cs["cscat"].shape == (1, 1)


def test_index_dimension():
    """A calculation over a range of indices has the index as a dimension
    and coordinate, after wavelength and radius."""
    n_particle = xr.DataArray(np.linspace(1.35, 2.0, 5), dims="n_particle")
    qs = efficiencies(Quantity(633.0, "nm"), RADIUS, n_particle, 1.33)
    assert qs["qext"].dims == (Coord.WAVELEN, Coord.RADIUS, "n_particle")
    assert_equal(qs["n_particle"].values, n_particle.values)


def test_layered_particles():
    """Cross sections of layered particles should be labeled by the outer
    radius."""
    core = np.array([50.0, 100.0, 150.0])
    radius = Quantity(np.stack([core, core + 20], axis=-1), "nm")
    n_particle = xr.DataArray([1.59, 1.45], dims=Coord.LAYER)
    cs = cross_sections(Quantity(633.0, "nm"), radius, n_particle, 1.33)
    assert cs["cscat"].dims == (Coord.WAVELEN, Coord.RADIUS)
    assert_equal(cs[Coord.RADIUS_USER].values, core + 20)
