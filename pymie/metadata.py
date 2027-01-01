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
"""Names of coordinates and attributes, and polarization states of light.

The coordinate names are used for labeling DataArrays and Datasets, and
attributes are used to add metadata. The names of polarization states are
convenient aliases for different Jones vectors (or for unpolarized light, which
cannot be represented by a Jones vector).
"""


class Coord():
    """Names of dimensions and coordinates in `xarray` objects."""

    WAVELEN = "wavelength"
    RADIUS = "radius"
    # coordinates with wavelengths and radii in the units given by the user
    WAVELEN_USER = "wavelength_user"
    RADIUS_USER = "radius_user"
    # distance from the center of the particle at which the scattered
    # intensity is calculated, in standard units and in user-supplied units
    DISTANCE = "distance"
    DISTANCE_USER = "distance_user"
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
    # wavevector in the matrix times the distance from the center of the
    # particle at which the scattered intensity is calculated
    KD = "kd"


class Attr():
    """Names of metadata (attributes) in `xarray` objects."""

    LENGTH_UNIT = "length unit"
    # polarization state of the incident light (not to be confused with the
    # polarization channels along the Coord.POL dimension)
    INCIDENT_POLARIZATION = "incident polarization"


# Polarization states of the incident light, for the scattering functions in
# mie and xmie. A polarization state is either UNPOLARIZED or a Jones vector
# (E_x, E_y) for light traveling along z, which can be complex to describe
# elliptical polarization. X_POLARIZED and Y_POLARIZED are the Jones vectors
# for light linearly polarized along x and y.
UNPOLARIZED = "unpolarized"
X_POLARIZED = (1, 0)
Y_POLARIZED = (0, 1)
