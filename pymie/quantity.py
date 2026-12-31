# Copyright 2025-2026, Vinothan N. Manoharan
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
"""Unit registry and Quantity class for `pymie`.

The registry uses a subclass of `pint.Quantity` that fixes a bug in `pint` and
adds a method to convert Quantities to `xarray` DataArrays. The registry is
set as the `pint` application registry, so that packages and scripts that use
`pymie` share it.
"""

from typing import TypeAlias

import numpy as np
import pint
import xarray as xr

from .metadata import Coord, Attr


class MyQuantity(pint.UnitRegistry.Quantity):
    """Subclass of `pint.Quantity` with a fix and a conversion to `xarray`."""

    # patch pint's to_preferred(), which is now broken
    def to_preferred(self):
        """Convert to the preferred unit of length (`LENGTH_UNIT`).

        Returns
        -------
        MyQuantity
            Quantity in `LENGTH_UNIT`, `LENGTH_UNIT` squared, inverse
            `LENGTH_UNIT`, or inverse `LENGTH_UNIT` cubed.

        Raises
        ------
        ValueError
            If the Quantity does not have dimensions of length, area, inverse
            length, or inverse volume.
        """
        # we really only have four cases to handle (wavelengths, cross
        # sections, wavevectors, and number densities), so we don't need to
        # handle the general case of length units mixed with other units
        if self.check("[length]"):
            new_q = self.to(LENGTH_UNIT)
        elif self.check("[length]^2"):
            new_q = self.to(LENGTH_UNIT**2)
        elif self.check("[length]^-1"):
            new_q = self.to(1/LENGTH_UNIT)
        elif self.check("[length]^-3"):
            # number density
            new_q = self.to(1/LENGTH_UNIT**3)
        else:
            raise ValueError(f"Quantity {self} does not have expected units")
        return new_q

    def to_dataarray(self, coord_name=None):
        """Convert to a DataArray in preferred units.

        Parameters
        ----------
        coord_name : str, optional
            Name of the coordinate to assign to the DataArray. Wavelengths
            (`Coord.WAVELEN`) are converted to the preferred unit of length,
            stored along a ``wavelength`` dimension (of length 1 for a single
            wavelength), and labeled with the length unit as an attribute.
            Angles (`Coord.THETAIDX` or `Coord.PHIIDX`) are converted to
            radians and stored along a dimension with integer indexes. For any
            other value, the Quantity is converted to preferred units and
            stored without a coordinate.

        Returns
        -------
        xarray.DataArray
            Magnitude of the Quantity in preferred units.
        """
        if coord_name == Coord.WAVELEN:
            wavelen = self.to_preferred().magnitude
            # avoid scalar dimension for wavelength
            wavelen = np.atleast_1d(wavelen)
            da = xr.DataArray(wavelen, coords={Coord.WAVELEN: wavelen})
            da.attrs[Attr.LENGTH_UNIT] = LENGTH_UNIT
        elif coord_name == Coord.THETAIDX:
            thetas = self.to("rad").magnitude
            da = xr.DataArray(thetas,
                              coords={Coord.THETAIDX: range(len(thetas))})
        elif coord_name == Coord.PHIIDX:
            phis = self.to("rad").magnitude
            da = xr.DataArray(phis,
                              coords={Coord.PHIIDX: range(len(phis))})
        else:
            # create DataArray without coordinate
            da = xr.DataArray(self.to_preferred().magnitude)
        return da


# subclass registry so that we can use new MyQuantity class, following
# https://pint.readthedocs.io/en/latest/advanced/custom-registry-class.html
class MyRegistry(pint.UnitRegistry):
    """Unit registry that uses `MyQuantity`."""

    Quantity: TypeAlias = MyQuantity
    Unit: TypeAlias = pint.Unit


ureg = MyRegistry()
Quantity = ureg.Quantity

# setting the application registry allows packages that use pymie to use the
# same registry, with the new Quantity object
pint.set_application_registry(ureg)

# Preferred unit for length. Because the package allows calculations as a
# function of wavelength and radius, it's not always clear what length scale to
# use for nondimensionalization. We specify a preferred length scale here for
# nondimensionalizing length scales internally. All dimensional quantities
# (specified using pint) are converted to the same units as the preferred and
# are then nondimensionalized. We choose micrometers because dispersion
# relations for refractive indices tend to be specified in micrometers.
LENGTH_UNIT = ureg.micrometer
