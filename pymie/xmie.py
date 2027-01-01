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
``radius`` coordinate is the outer radius. A radius can also be given as a
DataArray in standard units, with any dimensions, such as one that indexes the
sizes in a distribution. If it has no ``layer`` dimension, it is the radius of
a homogeneous sphere.

Angles are specified as `pint` Quantities (in degrees or radians), as plain
numbers in radians, or as DataArrays in radians. One-dimensional arrays of
angles are placed along an integer ``theta_index`` (or ``phi_index``) dimension
in the output of calculations, with coordinates ``theta`` (in radians) and
``theta_degree``.

A DataArray of angles must have a ``theta_index`` (or ``phi_index``)
dimension, along which the angles vary. Its other dimensions are broadcast by
name against the other inputs. For example, angles that depend on wavelength
can be specified with dimensions (``wavelength``, ``theta_index``). Angles
theta and phi form a grid along ``theta_index`` and ``phi_index``, but they can
also be paired through their other dimensions: for a detector with pixels
along dimensions ``x`` and ``y``, theta and phi with dimensions (``x``, ``y``,
``theta_index``) and (``x``, ``y``, ``phi_index``), where ``theta_index`` and
``phi_index`` have length 1, give the result at each pixel. A DataArray of
angles gets ``theta`` and ``theta_degree`` (or ``phi`` and ``phi_degree``) as
coordinates.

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
from .metadata import Coord, Attr, UNPOLARIZED
from .quantity import Quantity, LENGTH_UNIT


def cross_sections(wavelength, radius, n_particle, n_matrix):
    """Calculate cross sections and asymmetry parameter.

    Parameters
    ----------
    wavelength : pint.Quantity [length]
        Wavelength or wavelengths in vacuum, scalar or one-dimensional.
    radius : pint.Quantity [length] or xarray.DataArray
        Radius of the particle, or radii of several particles
        (one-dimensional). For layered particles, the outer radius of each
        layer, with shape (num_sizes, num_layers). A DataArray is taken to be
        in standard units; without a ``layer`` dimension, it is the radius of
        a homogeneous sphere.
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
    return ds


def efficiencies(wavelength, radius, n_particle, n_matrix):
    """Calculate scattering, extinction, and backscattering efficiencies.

    Parameters
    ----------
    wavelength : pint.Quantity [length]
        Wavelength or wavelengths in vacuum, scalar or one-dimensional.
    radius : pint.Quantity [length] or xarray.DataArray
        Radius of the particle, or radii of several particles
        (one-dimensional). For layered particles, the outer radius of each
        layer, with shape (num_sizes, num_layers). A DataArray is taken to be
        in standard units; without a ``layer`` dimension, it is the radius of
        a homogeneous sphere.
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
    return ds


def differential_cross_section(wavelength, radius, n_particle, n_matrix,
                               theta, phi=None, polarization=UNPOLARIZED,
                               distance=None):
    """Calculate the differential scattering cross section.

    Parameters
    ----------
    wavelength : pint.Quantity [length]
        Wavelength or wavelengths in vacuum, scalar or one-dimensional.
    radius : pint.Quantity [length] or xarray.DataArray
        Radius of the particle, or radii of several particles
        (one-dimensional). For layered particles, the outer radius of each
        layer, with shape (num_sizes, num_layers). A DataArray is taken to be
        in standard units; without a ``layer`` dimension, it is the radius of
        a homogeneous sphere.
    n_particle : complex or xarray.DataArray
        Refractive index of the particle. For a layered particle, a DataArray
        with a ``layer`` dimension.
    n_matrix : complex or xarray.DataArray
        Refractive index of the matrix.
    theta : pint.Quantity [angle], array-like, or xarray.DataArray
        Scattering angles, one-dimensional or a DataArray in radians with a
        ``theta_index`` dimension (see the module docstring).
    phi : pint.Quantity [angle], array-like, or xarray.DataArray, optional
        Azimuthal angles of the scattering plane, measured from the x-axis,
        one-dimensional or a DataArray in radians with a ``phi_index``
        dimension. If given, the result is calculated on the grid of `theta`
        and `phi`.
    polarization : ``pymie.UNPOLARIZED`` or 2-tuple, optional
        Polarization state of the incident light: ``pymie.UNPOLARIZED`` (the
        default) or a Jones vector such as ``pymie.X_POLARIZED`` (see
        `pymie.mie.calc_ang_scat`).
    distance : pint.Quantity [length] or xarray.DataArray, optional
        Distance or distances (one-dimensional) from the center of the
        particle. If given, the intensity is attenuated by absorption in the
        matrix over this distance (see `pymie.mie.calc_ang_scat`), and the
        result has a ``distance`` dimension (of length 1 for a single
        distance) with coordinates in standard units (``distance``) and in the
        units given (``distance_user``). If a DataArray is given, it is assumed
        to be in standard units. If distance is not given, the cross section is
        normalized by the incident intensity at the center of the particle, and
        the result has no ``distance`` dimension.

    Returns
    -------
    xarray.DataArray
        Differential scattering cross section in standard units of area per
        steradian, as calculated by `pymie.mie.calc_ang_scat`, along a
        ``polarization`` dimension with the channels parallel (``"par"``) and
        perpendicular (``"perp"``) to the scattering plane and their sum
        (``"total"``).
    """
    m, x, k = _mxk(wavelength, radius, n_particle, n_matrix)
    theta = _angles(theta, Coord.THETAIDX)
    args, input_core_dims = [m, x, theta], [[Coord.LAYER], [Coord.LAYER],
                                            [Coord.THETAIDX]]
    output_core_dims = [Coord.THETAIDX, Coord.POL]
    if distance is None:
        args.append(None)
    else:
        if not isinstance(distance, xr.DataArray):
            if not isinstance(distance, Quantity):
                distance = Quantity(distance, LENGTH_UNIT)
            distance = distance.to_dataarray(Coord.DISTANCE)
        with xr.set_options(keep_attrs=False):
            kd = k*distance
        # apply_ufunc inserts axes of length 1 for the distance dimension in m
        # and x, so that mie.calc_ang_scat() broadcasts them against kd
        args.append(kd)
    input_core_dims.append([])
    if phi is not None:
        phi = _angles(phi, Coord.PHIIDX)
        args.append(phi)
        input_core_dims.append([Coord.PHIIDX])
        output_core_dims = [Coord.THETAIDX, Coord.PHIIDX, Coord.POL]
    intensity = xr.apply_ufunc(mie.calc_ang_scat, *args,
                               kwargs={"polarization": polarization},
                               input_core_dims=input_core_dims,
                               output_core_dims=[output_core_dims])
    # mie.calc_ang_scat returns nondimensionalized cross sections.  We
    # divide by |k|^2 to get cross sections in standard units.
    diff_cs = intensity/np.abs(k)**2
    diff_cs = diff_cs.assign_coords({Coord.POL: ["par", "perp"]})
    total = diff_cs.sum(Coord.POL).assign_coords({Coord.POL: "total"})
    diff_cs = xr.concat([diff_cs, total], dim=Coord.POL)
    # store the incident polarization and kd so that integrated_cross_section()
    # can integrate the result correctly
    if distance is not None:
        kd = kd.assign_attrs(long_name=("wavevector in matrix times "
                                        "distance"))
        diff_cs = diff_cs.assign_coords({Coord.KD: kd})

    attrs = {"long_name": "differential scattering cross section",
             "units": f"{LENGTH_UNIT**2:~P}/sr",
             Attr.LENGTH_UNIT: LENGTH_UNIT,
             Attr.INCIDENT_POLARIZATION: polarization}
    diff_cs = diff_cs.assign_attrs(attrs)
    return diff_cs


def integrated_cross_section(diff_cs, phi_min=0.0, phi_max=2*np.pi):
    """Integrate a differential scattering cross section over angles.

    Parameters
    ----------
    diff_cs : xarray.DataArray
        Differential scattering cross section, as returned by
        `differential_cross_section`, or a quantity calculated from it, such
        as the product of the differential cross section and the cosine of the
        scattering angle. Must have the ``"incident polarization"`` attribute
        and the ``"par"`` and ``"perp"`` channels.
    phi_min : pint.Quantity [angle] or float, optional
        Minimum azimuthal angle (default 0). Used only if `diff_cs` was not
        calculated on a grid of theta and phi.
    phi_max : pint.Quantity [angle] or float, optional
        Maximum azimuthal angle (default 2 pi). Used only if `diff_cs` was not
        calculated on a grid of theta and phi.

    Returns
    -------
    xarray.DataArray
        Cross section integrated over the angles of `diff_cs`, summed over
        the ``"par"`` and ``"perp"`` channels, in standard units of area, as
        calculated by `pymie.mie.integrate_intensity`. If `diff_cs` was
        calculated at a distance in an absorbing matrix, the result is
        normalized by the incident power (see
        `pymie.mie.integrate_intensity`).

    Raises
    ------
    ValueError
        If `diff_cs` does not have the ``"incident polarization"`` attribute,
        or if the azimuthal angles of `diff_cs` have more than one dimension.
    """
    if Attr.INCIDENT_POLARIZATION not in diff_cs.attrs:
        raise ValueError("diff_cs must have an \"incident polarization\" "
                         "attribute, as in the output of "
                         "differential_cross_section()")
    angle_limits = []
    for value in [phi_min, phi_max]:
        if isinstance(value, Quantity):
            value = value.to("rad").magnitude
        angle_limits.append(value)
    phi_min, phi_max = angle_limits

    dscat = diff_cs.sel({Coord.POL: ["par", "perp"]})
    args = [dscat, diff_cs[Coord.THETA]]
    dscat_core_dims = [Coord.THETAIDX, Coord.POL]
    kwargs = {"polarization": diff_cs.attrs[Attr.INCIDENT_POLARIZATION],
              "phi_min": phi_min, "phi_max": phi_max}
    if Coord.PHIIDX in diff_cs.dims:
        dscat_core_dims = [Coord.THETAIDX, Coord.PHIIDX, Coord.POL]
        # phis is a keyword argument of mie.integrate_intensity(), which
        # apply_ufunc can't broadcast, so we pass it as a NumPy array. It must
        # be one-dimensional, or it would not line up with the intensity
        if diff_cs[Coord.PHI].ndim > 1:
            raise ValueError("to integrate, phi must be one-dimensional")
        kwargs["phis"] = diff_cs[Coord.PHI].to_numpy()
    input_core_dims = [dscat_core_dims, [Coord.THETAIDX]]
    if Coord.KD in diff_cs.coords:
        args.append(diff_cs[Coord.KD])
        input_core_dims.append([])
    cs = xr.apply_ufunc(mie.integrate_intensity, *args, kwargs=kwargs,
                        input_core_dims=input_core_dims)
    # the result keeps the attributes of diff_cs, including the incident
    # polarization, on which it depends (keep_attrs=False would also drop the
    # attributes of the coordinates). We update the name and units.
    return cs.assign_attrs(long_name="integrated scattering cross section",
                           units=f"{LENGTH_UNIT**2:~P}",
                           **{Attr.LENGTH_UNIT: LENGTH_UNIT})


def scattering_amplitudes(wavelength, radius, n_particle, n_matrix, theta):
    """Calculate the amplitude scattering matrix elements S1 and S2.

    Parameters
    ----------
    wavelength : pint.Quantity [length]
        Wavelength or wavelengths in vacuum, scalar or one-dimensional.
    radius : pint.Quantity [length] or xarray.DataArray
        Radius of the particle, or radii of several particles
        (one-dimensional). For layered particles, the outer radius of each
        layer, with shape (num_sizes, num_layers). A DataArray is taken to be
        in standard units; without a ``layer`` dimension, it is the radius of
        a homogeneous sphere.
    n_particle : complex or xarray.DataArray
        Refractive index of the particle. For a layered particle, a DataArray
        with a ``layer`` dimension.
    n_matrix : complex or xarray.DataArray
        Refractive index of the matrix.
    theta : pint.Quantity [angle], array-like, or xarray.DataArray
        Scattering angles, one-dimensional or a DataArray in radians with a
        ``theta_index`` dimension (see the module docstring).

    Returns
    -------
    xarray.DataArray
        Complex amplitudes, as calculated by
        `pymie.mie.amplitude_scattering_matrix`, along a ``polarization``
        dimension: S2 for the channel parallel to the scattering plane
        (``"par"``) and S1 for the channel perpendicular to it (``"perp"``).
    """
    m, x, _ = _mxk(wavelength, radius, n_particle, n_matrix)
    theta = _angles(theta, Coord.THETAIDX)
    s1, s2 = xr.apply_ufunc(mie.amplitude_scattering_matrix, m, x, theta,
                            input_core_dims=[[Coord.LAYER], [Coord.LAYER],
                                             [Coord.THETAIDX]],
                            output_core_dims=[[Coord.THETAIDX]]*2)
    amplitudes = xr.concat([s2, s1], dim=Coord.POL)
    amplitudes = amplitudes.assign_coords({Coord.POL: ["par", "perp"]})
    amplitudes = amplitudes.assign_attrs(long_name="scattering amplitude")
    # polarization last, as in the output of differential_cross_section()
    # (transpose is needed because `concat` puts its new dimension first)
    return amplitudes.transpose(..., Coord.POL)


def _angles(value, coord_name):
    """Convert angles to a DataArray in radians.

    A Quantity is converted with `Quantity.to_dataarray`, and plain numbers
    are taken to be in radians. A DataArray is taken to be in radians and gets
    the angles in radians and degrees as coordinates.

    Raises
    ------
    ValueError
        If `value` is a DataArray without a `coord_name` dimension.
    """
    if isinstance(value, xr.DataArray):
        if coord_name not in value.dims:
            raise ValueError(f"angles given as a DataArray must have a "
                             f"{coord_name} dimension")
        if coord_name == Coord.THETAIDX:
            name, name_degree = Coord.THETA, Coord.THETA_DEGREE
            long_name = "scattering angle"
        else:
            name, name_degree = Coord.PHI, Coord.PHI_DEGREE
            long_name = "azimuthal angle"
        return value.assign_coords({
            name: (value.dims, value.data,
                   {"long_name": long_name, "units": "rad"}),
            name_degree: (value.dims, np.rad2deg(value.data),
                          {"long_name": long_name, "units": "deg"})})
    if not isinstance(value, Quantity):
        value = Quantity(value, "rad")
    return value.to_dataarray(coord_name)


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
        Index ratio and size parameter, broadcast against each other, with
        the leading dimensions in the same order as in `pymie.mie` (radius
        before wavelength) and a ``layer`` dimension.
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
        # wavelength first, so that the dimensions of a matrix index that
        # varies along a new dimension come after wavelength
        k = (2*np.pi*n_matrix/wavelength).transpose(*wavelength.dims, ...)
        # radius first, so that the leading dimensions are ordered as in mie
        # (sizes before wavelengths)
        x = radius*k
        m = n_particle/n_matrix
    if Coord.LAYER not in m.dims:
        m = m.expand_dims(Coord.LAYER, axis=-1)
    if Coord.LAYER not in x.dims:
        x = x.expand_dims(Coord.LAYER, axis=-1)
    # because apply_ufunc doesn't add leading axes that an input lacks, m would
    # be 1D for an index that doesn't vary; the functions in mie require m and
    # x to have at least 2 dimensions
    x, m = xr.broadcast(x, m)
    return m, x, k
