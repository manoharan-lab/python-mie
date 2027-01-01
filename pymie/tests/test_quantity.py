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
"""Tests for the quantity module.

Parts of this module were written with assistance from Claude Opus 5.5.
"""
import numpy as np
import pint
import pytest
from numpy.testing import assert_allclose, assert_equal

from .. import Quantity, ureg, LENGTH_UNIT, Coord, Attr
from ..quantity import MyQuantity


def test_registry():
    # pymie's registry is the application registry, so that packages that use
    # pymie share it, and its Quantities have the methods of MyQuantity
    assert pint.get_application_registry().get() is ureg
    assert isinstance(Quantity(1.0, "nm"), MyQuantity)


@pytest.mark.parametrize("quantity, expected", [
    (Quantity(500.0, "nm"), Quantity(0.5, LENGTH_UNIT)),
    (Quantity(1e6, "nm**2"), Quantity(1.0, LENGTH_UNIT**2)),
    (Quantity(1e-3, "1/nm"), Quantity(1.0, 1/LENGTH_UNIT)),
    (Quantity(1e-9, "1/nm**3"), Quantity(1.0, 1/LENGTH_UNIT**3))],
    ids=["length", "area", "inverse length", "number density"])
def test_to_preferred(quantity, expected):
    """Make sure that length units are converted as expected."""
    preferred = quantity.to_preferred()
    assert preferred.units == expected.units
    assert_allclose(preferred.magnitude, expected.magnitude)


def test_to_preferred_other_units():
    """Units other than length, area, inverse length, and inverse volume
    raise ValueError, since no calculation needs them."""
    with pytest.raises(ValueError):
        Quantity(1.0, "s").to_preferred()


# abbreviated unit string that pint gives for the preferred unit of length
LENGTH_UNIT_STR = f"{LENGTH_UNIT:~P}"


def test_to_dataarray_wavelength():
    """Test that wavelengths specified as Quantity objects are converted and
    stored correctly in DataArrays.
    """
    wavelength = Quantity(np.array([400.0, 500.0]), "nm")
    da = wavelength.to_dataarray(Coord.WAVELEN)
    assert da.dims == (Coord.WAVELEN,)
    assert_allclose(da.values, [0.4, 0.5])
    assert_allclose(da[Coord.WAVELEN].values, [0.4, 0.5])
    assert da.attrs[Attr.LENGTH_UNIT] == LENGTH_UNIT
    assert da[Coord.WAVELEN].attrs["units"] == LENGTH_UNIT_STR

    # the values as given are kept in a coordinate, which is not indexed
    assert_equal(da[Coord.WAVELEN_USER].values, [400.0, 500.0])
    assert da[Coord.WAVELEN_USER].attrs["units"] == "nm"
    assert da[Coord.WAVELEN_USER].dims == (Coord.WAVELEN,)
    assert Coord.WAVELEN_USER not in da.indexes

    # a single wavelength gives a dimension of length 1
    da = Quantity(633.0, "nm").to_dataarray(Coord.WAVELEN)
    assert da.dims == (Coord.WAVELEN,)
    assert da.shape == (1,)

    with pytest.raises(ValueError):
        Quantity(np.ones((2, 2)), "nm").to_dataarray(Coord.WAVELEN)


def test_to_dataarray_distance():
    """Test that distances are stored like wavelengths, along a distance
    dimension."""
    distance = Quantity(np.array([1.0, 10.0]), "mm")
    da = distance.to_dataarray(Coord.DISTANCE)
    assert da.dims == (Coord.DISTANCE,)
    assert_allclose(da[Coord.DISTANCE].values, [1000.0, 10000.0])
    assert da[Coord.DISTANCE].attrs["units"] == LENGTH_UNIT_STR
    assert_equal(da[Coord.DISTANCE_USER].values, [1.0, 10.0])
    assert da[Coord.DISTANCE_USER].attrs["units"] == "mm"
    assert Coord.DISTANCE_USER not in da.indexes

    with pytest.raises(ValueError):
        Quantity(np.ones((2, 2)), "mm").to_dataarray(Coord.DISTANCE)


def test_to_dataarray_radius():
    """Test that radii are converted and stored correctly in DataArrays,
    including radii of layered particles."""
    radius = Quantity(np.array([100.0, 200.0]), "nm")
    da = radius.to_dataarray(Coord.RADIUS)
    assert da.dims == (Coord.RADIUS,)
    assert_allclose(da.values, [0.1, 0.2])
    assert_allclose(da[Coord.RADIUS].values, [0.1, 0.2])
    assert_equal(da[Coord.RADIUS_USER].values, [100.0, 200.0])
    assert da.attrs[Attr.LENGTH_UNIT] == LENGTH_UNIT

    da = Quantity(500.0, "nm").to_dataarray(Coord.RADIUS)
    assert da.dims == (Coord.RADIUS,)
    assert da.shape == (1,)

    # a 2D array is (sizes, layers), labeled by the outer radius
    radius = Quantity(np.array([[100.0, 120.0], [150.0, 170.0]]), "nm")
    da = radius.to_dataarray(Coord.RADIUS)
    assert da.dims == (Coord.RADIUS, Coord.LAYER)
    assert_allclose(da.values, [[0.1, 0.12], [0.15, 0.17]])
    assert_allclose(da[Coord.RADIUS].values, [0.12, 0.17])
    assert_equal(da[Coord.RADIUS_USER].values, [120.0, 170.0])

    with pytest.raises(ValueError):
        Quantity(np.ones((2, 2, 2)), "nm").to_dataarray(Coord.RADIUS)


@pytest.mark.parametrize("coord, name, name_degree", [
    (Coord.THETAIDX, Coord.THETA, Coord.THETA_DEGREE),
    (Coord.PHIIDX, Coord.PHI, Coord.PHI_DEGREE)])
def test_to_dataarray_angles(coord, name, name_degree):
    """Test that angles specified as Quantity objects in degrees are converted
    to DataArrays with radians and a new coordinate for the angle index."""
    angles = Quantity(np.array([0.0, 90.0, 180.0]), "deg")
    da = angles.to_dataarray(coord)
    assert da.dims == (coord,)
    assert_equal(da[coord].values, [0, 1, 2])
    assert_allclose(da.values, [0, np.pi/2, np.pi])
    assert_allclose(da[name].values, [0, np.pi/2, np.pi])
    assert_allclose(da[name_degree].values, [0.0, 90.0, 180.0])
    assert da[name].attrs["units"] == "rad"
    assert da[name_degree].attrs["units"] == "deg"

    # the coordinate in radians is indexed, so that it can be used for
    # selection; the one in degrees is not
    assert_allclose(da.sel({name: np.pi/2}).values, np.pi/2)
    assert name_degree not in da.indexes

    # a single angle gives a dimension of length 1
    assert Quantity(10.0, "deg").to_dataarray(coord).shape == (1,)


def test_to_dataarray_no_coordinate():
    """Test that .to_dataarray() without a coordinate name converts length
    units and makes a DataArray with no coordinates."""
    da = Quantity(np.array([100.0, 200.0]), "nm").to_dataarray()
    assert da.dims == ("dim_0",)
    assert not da.coords
    assert_allclose(da.values, [0.1, 0.2])
