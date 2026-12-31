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
"""User interface to `pymie` based on `xarray`.

The functions in this module take physical inputs (wavelength, particle radius,
refractive indices, and scattering angles) and return `xarray` DataArrays or
Datasets with dimensions and coordinates. They call the functions in
`pymie.mie`, which work with NumPy arrays of the index ratio m and size
parameter x.

Notes
-----
These functions take dimensional quantities (specified as `pint` Quantities) as
inputs and internally convert them to standard units. These standard units are
used for the outputs as well. Inputs given without dimensions are assumed to be
in standard units, but standard units could change in future versions (they are
currently micrometers for length and radians for angles; the length unit could
change). Therefore, we recommend specifying inputs with explicit dimensions.

Intermediate results and outputs are stored as plain numbers in `xarray`
objects. Outputs with dimensions of length carry the ``"length unit"``
attribute, and every variable and coordinate carries a ``"long_name"``
attribute (and, if it has units, a ``"units"`` attribute), which `xarray`
uses to label plots.

The outputs always include ``wavelength`` and ``radius`` as non-scalar
dimensions, even if they have length 1. Each has a coordinate in standard units
and a coordinate with the values as given by the user (``wavelength_user``,
``radius_user``).

A radius with two dimensions is interpreted as (sizes, layers), following the
convention in `pymie.mie`. Layers are along the ``layer`` dimension, and the
``radius`` coordinate is the outer radius.

Angles are specified as `pint` Quantities (in degrees or radians), as plain
numbers in radians, or as DataArrays in radians. One-dimensional arrays of
angles are placed along an integer ``theta_index`` (or ``phi_index``) dimension
in the output of calculations, with coordinates ``theta`` (in radians) and
``theta_degree``.

A refractive index can be a number or a DataArray. Typically, one would specify
the index as a DataArray to account for dispersion. In that case the DataArray
should have a ``wavelength`` dimension, with one value for each input
wavelength, in the same order, and no coordinate (for example,
``xr.DataArray(n, dims="wavelength")``). If instead a one-dimensional index is
specified with a dimension that the wavelength and radius don't have, it gets
its own values as coordinates. This way, a user can do calculations over a
range of refractive indices -- for example, to test the effect of index on the
calculations.

Parts of this module were written with assistance from Claude Opus 5.5.
"""
import numpy as np
import xarray as xr

from . import mie
from .metadata import Coord, Attr
from .quantity import Quantity, LENGTH_UNIT


def cross_sections(wavelength, radius, n_particle, n_matrix):
    """Calculate cross sections and asymmetry parameter.

    Parameters
    ----------
    wavelength : pint.Quantity [length]
        Wavelength or wavelengths in vacuum, scalar or one-dimensional.
    radius : pint.Quantity [length]
        Radius of the particle, or radii of several particles
        (one-dimensional). For layered particles, the outer radius of each
        layer, with shape (num_sizes, num_layers).
    n_particle : complex or xarray.DataArray
        Refractive index of the particle. For a layered particle, a DataArray
        with a ``layer`` dimension.
    n_matrix : complex or xarray.DataArray
        Refractive index of the matrix.

    Returns
    -------
    xarray.Dataset
        Scattering, extinction, absorption, and backscattering cross sections
        (``cscat``, ``cext``, ``cabs``, ``cback``) and the asymmetry
        parameter (``g``), as calculated by `pymie.mie.calc_cross_sections`.
        The cross sections are in standard units of area.
    """
    m, x, k = _mxk(wavelength, radius, n_particle, n_matrix)
    outputs = xr.apply_ufunc(mie.calc_cross_sections, m, x,
                             input_core_dims=[[Coord.LAYER], [Coord.LAYER]],
                             output_core_dims=[[]]*5)
    names = ["scattering cross section", "extinction cross section",
             "absorption cross section", "backscattering cross section"]
    area = {"units": f"{LENGTH_UNIT**2:~P}", Attr.LENGTH_UNIT: LENGTH_UNIT}
    ds = xr.Dataset()
    for var, output, name in zip(["cscat", "cext", "cabs", "cback"],
                                 outputs[:4], names):
        ds[var] = (output/np.abs(k)**2).assign_attrs(long_name=name, **area)
    ds["g"] = outputs[4].assign_attrs(long_name="asymmetry parameter")
    return _standard_order(ds)


def efficiencies(wavelength, radius, n_particle, n_matrix):
    """Calculate scattering, extinction, and backscattering efficiencies.

    Parameters
    ----------
    wavelength : pint.Quantity [length]
        Wavelength or wavelengths in vacuum, scalar or one-dimensional.
    radius : pint.Quantity [length]
        Radius of the particle, or radii of several particles
        (one-dimensional). For layered particles, the outer radius of each
        layer, with shape (num_sizes, num_layers).
    n_particle : complex or xarray.DataArray
        Refractive index of the particle. For a layered particle, a DataArray
        with a ``layer`` dimension.
    n_matrix : complex or xarray.DataArray
        Refractive index of the matrix.

    Returns
    -------
    xarray.Dataset
        Scattering, extinction, and backscattering efficiencies (``qscat``,
        ``qext``, ``qback``), as calculated by `pymie.mie.calc_efficiencies`.
    """
    m, x, _ = _mxk(wavelength, radius, n_particle, n_matrix)
    outputs = xr.apply_ufunc(mie.calc_efficiencies, m, x,
                             input_core_dims=[[Coord.LAYER], [Coord.LAYER]],
                             output_core_dims=[[]]*3)
    names = ["scattering efficiency", "extinction efficiency",
             "backscattering efficiency"]
    ds = xr.Dataset()
    for var, output, name in zip(["qscat", "qext", "qback"], outputs, names):
        ds[var] = output.assign_attrs(long_name=name)
    return _standard_order(ds)


def _index(value, given_dims):
    """Convert a refractive index to a DataArray.

    A one-dimensional index along a dimension that is not in `given_dims` and
    has no coordinate gets its own values as the coordinate. An index with
    more than one dimension is returned unchanged, since it isn't clear which
    values would label which dimension.

    Raises
    ------
    TypeError
        If `value` is an array that is not a DataArray, since its dimensions
        would be ambiguous.
    """
    if not isinstance(value, xr.DataArray):
        if np.ndim(value) > 0:
            raise TypeError("a refractive index that varies must be given as "
                            "a DataArray with named dimensions")
        return xr.DataArray(value)
    if value.ndim == 1:
        dim = value.dims[0]
        if (dim not in given_dims and dim != Coord.LAYER
                and dim not in value.coords):
            value = value.assign_coords({dim: (dim, value.data,
                                               {"long_name": dim})})
    return value


def _mxk(wavelength, radius, n_particle, n_matrix):
    """Convert physical inputs to the index ratio and size parameter.

    Returns
    -------
    m, x : xarray.DataArray
        Index ratio and size parameter, broadcast against each other, with a
        ``layer`` dimension.
    k : xarray.DataArray
        Wavenumber in the matrix, in inverse standard units of length.

    Raises
    ------
    ValueError
        If `n_matrix` varies over layers, or if the inputs don't line up
        exactly (for example, an index with a different number of wavelengths
        from `wavelength`).
    """
    # Quantities are converted to DataArrays in standard units; plain numbers
    # are taken to be in standard units, and DataArrays are used as they are
    lengths = []
    for value, coord_name in [(wavelength, Coord.WAVELEN),
                              (radius, Coord.RADIUS)]:
        if not isinstance(value, xr.DataArray):
            if not isinstance(value, Quantity):
                value = Quantity(value, LENGTH_UNIT)
            value = value.to_dataarray(coord_name)
        lengths.append(value)
    wavelength, radius = lengths
    given_dims = set(wavelength.dims) | set(radius.dims)
    n_particle = _index(n_particle, given_dims)
    n_matrix = _index(n_matrix, given_dims)
    if Coord.LAYER in n_matrix.dims:
        raise ValueError("the refractive index of the matrix cannot vary "
                         "over layers")

    # xarray's default (inner) join would silently drop wavelengths that don't
    # match, so we require the inputs to line up exactly
    xr.align(wavelength, radius, n_particle, n_matrix, join="exact")
    with xr.set_options(keep_attrs=False):
        k = 2*np.pi*n_matrix/wavelength
        x = k*radius
        m = n_particle/n_matrix
    if Coord.LAYER not in m.dims:
        m = m.expand_dims(Coord.LAYER, axis=-1)
    if Coord.LAYER not in x.dims:
        x = x.expand_dims(Coord.LAYER, axis=-1)
    # because apply_ufunc doesn't add leading axes that an input lacks, m would
    # be 1D for an index that doesn't vary; the functions in mie require m and
    # x to have at least 2 dimensions
    m, x = xr.broadcast(m, x)
    return m, x, k


def _standard_order(ds):
    """Put the wavelength and radius dimensions first, if present."""
    return ds.transpose(Coord.WAVELEN, Coord.RADIUS, ...,
                        missing_dims="ignore")
