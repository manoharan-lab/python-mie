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
"""Names of coordinates and attributes for DataArrays and Datasets."""


class Coord():
    """Names of dimensions and coordinates in `xarray` objects."""

    WAVELEN = "wavelength"
    RADIUS = "radius"
    # coordinates with wavelengths and radii in the units given by the user
    WAVELEN_USER = "wavelength_user"
    RADIUS_USER = "radius_user"
    # layers of a multilayer sphere
    LAYER = "layer"
    # polar and azimuthal angles for scattering
    THETA = "theta"
    PHI = "phi"
    # coords THETA and PHI refer to the actual values of the angles.  THETAIDX
    # and PHIIDX refer to integer indexes of the angles
    THETAIDX = "theta_index"
    PHIIDX = "phi_index"
    # angles in degrees
    THETA_DEGREE = "theta_degree"
    PHI_DEGREE = "phi_degree"
    # polarization channel for scattering calculations: "par" and "perp" for
    # the channels parallel and perpendicular to the scattering plane, and
    # "total" for their sum
    POL = "polarization"


class Attr():
    """Names of metadata (attributes) in `xarray` objects."""

    LENGTH_UNIT = "length unit"
