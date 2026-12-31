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

    # a single wavelength gives a dimension of length 1
    da = Quantity(633.0, "nm").to_dataarray(Coord.WAVELEN)
    assert da.dims == (Coord.WAVELEN,)
    assert da.shape == (1,)


@pytest.mark.parametrize("coord", [Coord.THETAIDX, Coord.PHIIDX])
def test_to_dataarray_angles(coord):
    """Test that angles specified as Quantity objects in degrees are converted
    to DataArrays with radians and a new coordinate for the angle index."""
    angles = Quantity(np.array([0.0, 90.0, 180.0]), "deg")
    da = angles.to_dataarray(coord)
    assert da.dims == (coord,)
    assert_equal(da[coord].values, [0, 1, 2])
    assert_allclose(da.values, [0, np.pi/2, np.pi])


def test_to_dataarray_no_coordinate():
    """Test that .to_dataarray() without a coordinate name converts length
    units and makes a DataArray with no coordinates."""
    da = Quantity(np.array([100.0, 200.0]), "nm").to_dataarray()
    assert da.dims == ("dim_0",)
    assert not da.coords
    assert_allclose(da.values, [0.1, 0.2])
