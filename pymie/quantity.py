# Copyright 2025-2027, Vinothan N. Manoharan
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
            One of `Coord.WAVELEN`, `Coord.RADIUS`, `Coord.DISTANCE`,
            `Coord.THETAIDX`, or `Coord.PHIIDX`, which determines the
            dimensions and coordinates of the DataArray (see Notes). If not
            given, the DataArray has no coordinates.

        Returns
        -------
        xarray.DataArray
            Magnitude of the Quantity in preferred units. Every coordinate
            has ``"long_name"`` and ``"units"`` attributes, which `xarray`
            uses to label plots, and lengths have the length unit as an
            attribute.

        Raises
        ------
        ValueError
            If a Quantity of wavelengths or distances has more than one
            dimension, or a Quantity of radii more than two.

        Notes
        -----
        Wavelengths (`Coord.WAVELEN`) are converted to the preferred unit of
        length and stored along a ``wavelength`` dimension (of length 1 for a
        single wavelength). Wavelengths have a second coordinate
        (`Coord.WAVELEN_USER`) with the values in the units of the Quantity.

        Radii (`Coord.RADIUS`) are converted to the preferred unit of length
        and stored along a ``radius`` dimension (of length 1 for a single
        radius). A two-dimensional array of radii is interpreted as (sizes,
        layers), with the layers along a ``layer`` dimension; the ``radius``
        coordinate is then the outer radius. Radii have a second coordinate
        (`Coord.RADIUS_USER`) with the values in the units of the Quantity.

        Distances (`Coord.DISTANCE`) are stored in the same way as wavelengths,
        along a ``distance`` dimension, with a second coordinate
        (`Coord.DISTANCE_USER`).

        Angles (`Coord.THETAIDX` or `Coord.PHIIDX`) are converted to radians
        and stored along a dimension with integer indexes, with the angles in
        radians (`Coord.THETA` or `Coord.PHI`) and in degrees
        (`Coord.THETA_DEGREE` or `Coord.PHI_DEGREE`) as coordinates. The
        coordinate in radians is indexed, so that it can be used for selection.

        Without `coord_name`, the Quantity is converted to preferred units
        and stored without coordinates, along a dimension with the default
        name set by `xarray`.
        """
        if coord_name in (Coord.WAVELEN, Coord.RADIUS, Coord.DISTANCE):
            da = self._length_to_dataarray(coord_name)
        elif coord_name == Coord.THETAIDX:
            da = self._angle_to_dataarray(Coord.THETAIDX, Coord.THETA,
                                          Coord.THETA_DEGREE,
                                          "scattering angle")
        elif coord_name == Coord.PHIIDX:
            da = self._angle_to_dataarray(Coord.PHIIDX, Coord.PHI,
                                          Coord.PHI_DEGREE, "azimuthal angle")
        else:
            # create DataArray without coordinate
            da = xr.DataArray(self.to_preferred().magnitude)
        return da

    def _length_to_dataarray(self, dim):
        """Convert wavelengths or radii to a DataArray (see `to_dataarray`)."""
        max_ndim = 2 if dim == Coord.RADIUS else 1
        if self.ndim > max_ndim:
            raise ValueError(f"{dim} must have at most {max_ndim} "
                             "dimension(s)")
        # avoid scalar dimension
        preferred = np.atleast_1d(self.to_preferred().magnitude)
        given = np.atleast_1d(self.magnitude)
        if preferred.ndim == 2:
            # (sizes, layers); label the sizes by the outer radius
            dims = (dim, Coord.LAYER)
            coord, coord_user = preferred[:, -1], given[:, -1]
        else:
            dims = (dim,)
            coord, coord_user = preferred, given
        user = {Coord.WAVELEN: Coord.WAVELEN_USER,
                Coord.RADIUS: Coord.RADIUS_USER,
                Coord.DISTANCE: Coord.DISTANCE_USER}[dim]
        da = xr.DataArray(preferred, dims=dims, coords={
            dim: (dim, coord, {"long_name": dim,
                               "units": f"{LENGTH_UNIT:~P}"}),
            user: (dim, coord_user, {"long_name": dim,
                                     "units": f"{self.units:~P}"})})
        da.attrs = {"long_name": dim, "units": f"{LENGTH_UNIT:~P}",
                    Attr.LENGTH_UNIT: LENGTH_UNIT}
        return da

    def _angle_to_dataarray(self, dim, name, name_degree, long_name):
        """Convert angles to a DataArray (see `to_dataarray`)."""
        rad = np.atleast_1d(self.to("rad").magnitude)
        da = xr.DataArray(rad, dims=dim, coords={
            dim: range(len(rad)),
            name: (dim, rad, {"long_name": long_name, "units": "rad"}),
            name_degree: (dim, np.rad2deg(rad),
                          {"long_name": long_name, "units": "deg"})})
        da.attrs = {"long_name": long_name, "units": "rad"}
        return da.set_xindex(name)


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
