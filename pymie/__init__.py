# Copyright 2016, Vinothan N. Manoharan, Sofia Makgiriadou
#
# This file is part of the python-mie python package.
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
# this package. If not, see <http://www.gnu.org/licenses/>.

"""Pure Python library for Mie scattering calculations.

Notes
-----
Based on work by Jerome Fung in the Manoharan Lab at Harvard University.

Requires pint:
PyPI: https://pypi.python.org/pypi/Pint/
Github: https://github.com/hgrecco/pint
Docs: https://pint.readthedocs.io/en/latest/

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor:: Sofia Magkiriadou <sofia@physics.harvard.edu>.
"""

import numpy as np
import pint


# Load either the default unit registry or the registry that has been set by
# packages that use pymie
ureg = pint.get_application_registry()
Quantity = ureg.Quantity


@ureg.check('[length]', None)
def q(wavelen, theta):
    """Calculate the magnitude of the momentum-transfer wavevector.

    Parameters
    ----------
    wavelen : pint.Quantity [length]
        Wavelength in vacuum.
    theta : pint.Quantity [angle] or array-like
        Scattering angle (polar angle with z pointing along the incident
        direction), in radians if not a Quantity.

    Returns
    -------
    pint.Quantity [1/length]
        Magnitude of the momentum-transfer wavevector.
    """
    return 4*np.pi/wavelen * np.sin(theta/2.0)


def _check_n_matrix(n_matrix):
    """Raise ValueError if the matrix index varies along the layer axis.

    The last axis is the layer axis according to the convention specified in
    the module docstring of `pymie.mie`. Because the matrix index can vary
    along leading axes, such as wavelength, but not over layers, an array whose
    last axis is longer than 1 (including a 1D array of indices at different
    wavelengths) would give the wrong shape.

    Parameters
    ----------
    n_matrix : array-like
        Refractive index of the matrix.
    """
    if np.ndim(n_matrix) > 0 and np.shape(n_matrix)[-1] != 1:
        raise ValueError("the last axis of n_matrix, which is the layer "
                         "axis, must have length 1; for an index that depends "
                         "on wavelength, use shape (..., num_wavelengths, 1)")


def index_ratio(n_particle, n_matrix):
    """Calculate the ratio of refractive indices (m in Mie theory).

    Parameters
    ----------
    n_particle : array-like
        Refractive index of particle, which can be complex. For an index that
        does not depend on wavelength, provide a scalar or array of shape
        (num_layers,); for an index that depends on wavelength, use shape
        (num_wavelengths, num_layers). To broadcast over leading axes, include
        a wavelength axis even if it has length 1: for example, shape
        (num_samples, 1, num_layers) for a particle index that varies between
        samples but not with wavelength.
    n_matrix : array-like
        Refractive index of matrix. For an index that does not depend on
        wavelength, provide a scalar; for an index that depends on wavelength,
        use shape (num_wavelengths, 1). To broadcast over leading axes, include
        a wavelength axis even if it has length 1: for example, shape
        (num_samples, 1, 1) for a matrix index that varies between samples but
        not with wavelength.

    Returns
    -------
    ndarray, shape (..., num_wavelengths, num_layers)
        Index ratio, with at least 2 dimensions as required by the functions
        in `pymie.mie` (see its module docstring). Scalar inputs give shape
        (1, 1).

    Raises
    ------
    ValueError
        If `n_matrix` has a last axis longer than 1, or if the numbers of
        wavelengths in `n_particle` and `n_matrix` differ and neither is 1.
    """
    _check_n_matrix(n_matrix)

    # The ratio broadcasts to shape (..., num_wavelengths, num_layers); numpy
    # raises ValueError if the numbers of wavelengths differ and neither is 1.
    # atleast_2d adds a wavelength axis of length 1 if neither input has one.
    m = np.atleast_2d(n_particle/n_matrix)

    return m


@ureg.check('[length]', None, '[length]')
def size_parameter(wavelen, n_matrix, radius):
    """Calculate the size parameter x = k a for Mie calculations.

    Here k is the wavenumber in the matrix and a is the radius of the particle
    or of each layer.

    Parameters
    ----------
    wavelen : pint.Quantity [length], scalar or shape (num_wavelengths,)
        Wavelength in vacuum.
    n_matrix : array-like
        Refractive index of matrix. For an index that does not depend on
        wavelength, provide a scalar; for an index that depends on wavelength,
        use shape (num_wavelengths, 1). To broadcast over leading axes, include
        a wavelength axis even if it has length 1: for example, shape
        (num_samples, 1, 1) for a matrix index that varies between samples but
        not with wavelength.
    radius : pint.Quantity [length], shape (..., num_layers)
        Radius of particle, or outer radius of each layer. Leading axes can be
        used to represent different particle sizes, so that calculations
        broadcast over them.

    Returns
    -------
    ndarray, shape (..., num_wavelengths, num_layers)
        Size parameter, with at least 2 dimensions as required by the functions
        in `pymie.mie` (see its module docstring). Scalar wavelength and radius
        give shape (1, 1); an array of wavelengths gives (num_wavelengths, 1);
        an array of radii gives (1, num_layers); arrays of both give
        (num_wavelengths, num_layers). Leading axes of `n_matrix` and
        `radius` (see above) are kept in front of the wavelength axis: for
        example, radii of shape (num_sizes, 1) for homogeneous spheres give a
        size parameter of shape (num_sizes, num_wavelengths, 1).

    Raises
    ------
    ValueError
        If `n_matrix` has a last axis longer than 1, or if the numbers of
        wavelengths in `wavelen` and `n_matrix` differ and neither is 1.

    Notes
    -----
    The units of `wavelen` and `radius` cancel, so the size parameter is
    returned as a plain ndarray, not a Quantity.
    """
    _check_n_matrix(n_matrix)

    # put wavelengths along the second-to-last axis and layers along the last,
    # with any leading axes of radius or n_matrix in front, so that the size
    # parameter has shape (..., num_wavelengths, num_layers); numpy raises
    # ValueError if n_matrix has a different number of wavelengths (other
    # than 1)
    wavelen = np.reshape(wavelen, (np.size(wavelen), 1))
    radius = np.atleast_1d(radius)[..., np.newaxis, :]
    sp = (2 * np.pi * n_matrix / wavelen * radius)

    # must use to('dimensionless') in case the wavelength and radius are
    # specified in different units; pint doesn't automatically make
    # ratios such as 'nm'/'um' dimensionless
    if isinstance(sp, Quantity):
        sp = sp.to('dimensionless').magnitude

    return sp
