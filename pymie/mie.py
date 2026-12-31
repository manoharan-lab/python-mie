# Copyright 2008-2026, Vinothan N. Manoharan, Jerome Fung, Victoria Hwang, and
# Annie Stephenson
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

"""Functions for Mie scattering calculations.

Notes
-----
The scattering coefficients, cross sections, and amplitudes have been tested
against an arbitrary-precision reference implementation
(`pymie.tests.mie_reference`) for homogeneous spheres with size parameters up
to 1000, for layered spheres with size parameters up to 100, and for spheres in
absorbing media.

Key reference for multilayer algorithm is [3]_.

Some notes on array dimensions and broadcasting:

-   Nearly all calculations are vectorized.  Let "..." denote the dimensions
    corresponding to parameters of the calculations.  For example, we might be
    interested in calculating scattering quantities as a function of wavelength
    and volume fraction (volume fraction can enter into a calculation
    indirectly through an effective refractive index).  Then "..." might
    represent the volume fraction and wavelength dimensions.

-   `m` and `x` must be specified as at least 2D arrays.  The shapes are
        m: (..., num_layers)
        x: (..., num_layers)
    where num_layers is the number of layers of a multilayer particle, and
    "..." means at least one other dimension (wavelength). Note that num_layers
    must be the same for both `m` and `x`. If specified with shape (1, 1), the
    calculation will be done at a single, scalar value of `m` and of `x`. This
    situation would correspond to a single wavelength and a single, non-layered
    sphere.

-   Angles (`thetas` and `phis`) must be specified with shape
        thetas: ([angle_leading_dims], num_thetas)
        phis:   ([angle_leading_dims], num_phis)
    where [angle_leading_dims] are the trailing dimensions of "...", that is,
    the dimensions of `m` and `x` that come last before the layer axis. Angles
    that do not depend on one of these dimensions have an axis of length 1 in
    its place.

-   For example, if `m` has shape
        m:      (num_volume_fractions, num_wavelengths, num_layers),
    then `thetas` can have shape
        thetas: (num_thetas) or
        thetas: (num_wavelengths, num_thetas) or
        thetas: (num_volume_fractions, num_wavelengths, num_thetas) or
        thetas: (num_volume_fractions, 1, num_thetas),
    where the last shape is for angles that depend on volume fraction but not
    on wavelength. The shape (num_volume_fractions, num_thetas) would be
    incorrect because the array would broadcast against the wavelength
    dimension. The same rules hold for `phis`, but with num_phis instead of
    num_thetas.

-   The distance `kd` (wavevector in the medium times distance from the center
    of the particle), where used, must be a scalar or have shape (...), the
    leading dimensions of `m` and `x` without the layer axis.

-   Intermediate calculations: quantities to be used in calculations with
    angles have their dimensions expanded to include theta (and phis).  For
    example, we might expand x to the following:
        x:      (..., 1)
    to broadcast with the thetas array.  If phis is specified, we expand x to
        x:      (..., 1, 1)
    Other intermediate arrays are expanded to the same dimensions for
    broadcasting -- but not necessarily the same shapes, because we want to
    conserve memory.

-   Intermediate calculations: calculations that involve summing over a series
    will have an "order" dimensions, corresponding to the order of the
    coefficients used in the series. We add this order dimension to the end of
    the array, since we want to remove it after we sum over it.  In this case,
    we might expand x as follows:
        x:      (..., n_max)
    where n_max is the maximum order.  If the calculation also involves the
    angle theta, x would be expanded as
        x:      (..., 1, n_max)
    and if phis are involved as well,
        x:      (..., 1, 1, n_max)

-   Broadcasting: All functions broadcast over the leading dimensions of `m`
    and `x` (the "..." above). Thus, outputs will contain the same dimensions
    as in "..." and possibly others that have been added (like polarization).
    A calculation done for a single value of `m` and of `x` -- shape (1, 1)
    for both -- will retain the singlet dimension corresponding to the first
    1. This dimension can later be removed by ``.squeeze()`` but we do not
    squeeze by default because doing so would lead to inconsistent numbers of
    dimensions between, for example, single-wavelength and multi-wavelength
    calculations.

-   Output shapes are as follows.  [] indicates optional
        scat. coefficients:    (2, ..., n_max)
        scat. matrix elements: (..., num_thetas)
        diff. cross-secs:      (..., num_thetas, [num_phis], num_polarizations)
        integrated cross-secs: (...,)

-   Outputs generally do not contain a layers dimension because most
    calculations report scattering quantities for the entire sphere, not
    individual layers within it.

-   The broadcasting approach has its limitations, primarily because we choose
    the maximum order (nstop) to calculate the Mie coefficients based on the
    largest value of x in the array of size parameters. Therefore, in
    calculations over a wide range of size parameters, the coefficients
    corresponding to every size parameter are expanded to the same (large)
    order, which is inefficient. For small x, the Riccati-Bessel function
    xi_n then overflows at the highest orders. The scattering coefficients
    at those orders are set to zero, which is the correctly rounded value
    (see `_scatcoeffs`), so the results are the same as when each size
    parameter is calculated separately. One way to avoid the inefficiency
    would be to use ragged arrays when expanding x to (..., n_max), but
    doing this efficiently would require installing an extension to numpy
    like Awkward Array.

**History**: Jerome Fung wrote the predecessor of this package between 2008 and
2010. His pure-Python library ``MieScatLib.py`` calculated the scattering
coefficients, cross sections, and asymmetry parameter; ``MieScatLib2.py`` and
``MultilayerMie.py`` added the multilayer algorithm of Yang [3]_; and
``CallMieIshmael.py``, later replaced by ``miescat_1d.py``, calculated the
angular distribution of scattered light. Sofia Magkiriadou used
``MieScatLib2.py`` and ``miescat_1d.py`` in her model of structural color in
photonic glasses [4]_. In 2011, Jerome brought the scattering-coefficient code
into `holopy` as ``miescatlib.py``, which relied on Fortran subroutines for the
angular functions and fields. In 2016, Jerome updated this code, adding the
Lentz continued fraction algorithm, and Vinothan N. Manoharan included it, with
the Fortran subroutines replaced by Python functions (based again on Jerome's
code), in the structural-color package `structcol`, which he started that year
based on Sofia's code. The Mie functions were separated from `structcol` in
2017 and became the core of `pymie`.

Victoria Hwang added multilayer spheres, core-shell particles, absorbing media,
and near fields to `pymie` between 2017 and 2020. Annie Stephenson added
functions for polarization calculations and improved the far-field intensity
calculation in 2019 and updated and maintained the code until about 2023. In
2025, Vinothan N. Manoharan vectorized most of the functions and defined the
specifications for array dimensions and broadcasting listed above. In 2026,
with assistance from Claude Opus 5.5, he rewrote most of the module, revised
the numerical methods, and added an arbitrary-precision reference
implementation to test the calculations.

This history was pieced together from memory, email threads, and Claude's
analysis of the commit histories of `pymie`, `structcol`, and `holopy`, going
back to the bzr repositories in which Jerome's code and `holopy` were first
developed.

References
----------
.. [1] Bohren, C. F. and Huffman, D. R. "Absorption and Scattering of Light by
   Small Particles" (1983)
.. [2] Wiscombe, W. J. "Improved Mie Scattering Algorithms" Applied Optics 19,
   no. 9 (1980): 1505. doi:10.1364/AO.19.001505
.. [3] Yang, "Improved recursive algorithm for light scattering by a
   multilayered sphere," Applied Optics 42, 1710-1720 (2003).
.. [4] Magkiriadou, S., Park, J.-G., Kim, Y.-S., and Manoharan, V. N.
   "Absence of Red Structural Color in Photonic Glasses, Bird Feathers, and
   Certain Beetles" Physical Review E 90, no. 6 (2014): 062302.
   doi:10.1103/PhysRevE.90.062302
"""
import numpy as np
import pint
from scipy.special import factorial

from . import mie_specfuncs
from .mie_specfuncs import DEFAULT_EPS1, DEFAULT_EPS2  # default tolerances

# Polarization states of the incident light, for calc_ang_scat() and
# integrate_intensity(). A polarization state is either UNPOLARIZED or a Jones
# vector (E_x, E_y) for light traveling along z, which can be complex to
# describe elliptical polarization. X_POLARIZED and Y_POLARIZED are the Jones
# vectors for light linearly polarized along x and y.
UNPOLARIZED = "unpolarized"
X_POLARIZED = (1, 0)
Y_POLARIZED = (0, 1)

# Load either the default unit registry or the registry that has been set by
# packages that use pymie
ureg = pint.get_application_registry()
Quantity = ureg.Quantity

##################
# Public functions
##################

# Input parameters

def m(n_particle, n_matrix):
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
        in this module (see the module docstring). Scalar inputs give shape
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
    ratio = np.atleast_2d(n_particle/n_matrix)

    return ratio


@ureg.check('[length]', None, '[length]')
def x(wavelen, n_matrix, radius):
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
        Size parameter, with at least 2 dimensions as required by the other
        functions in this module (see the module docstring). Scalar wavelength
        and radius give shape (1, 1); an array of wavelengths gives
        (num_wavelengths, 1); an array of radii gives (1, num_layers); arrays
        of both give (num_wavelengths, num_layers). Leading axes of `n_matrix`
        and `radius` (see above) are kept in front of the wavelength axis: for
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


# Cross sections

def calc_cross_sections(m, x, nstop=None, eps1=DEFAULT_EPS1,
                        eps2=DEFAULT_EPS2):
    """Calculate cross sections and asymmetry parameter.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Complex relative refractive index (particle index divided by medium
        index) of each layer, innermost first.  Use a last axis of length 1
        for a homogeneous sphere.
    x : ndarray, shape (..., num_layers)
        Size parameter (k times outer radius) of each layer, innermost first,
        where k is the wavenumber in the medium.  Leading axes (for example,
        wavelength or particle size) are vectorized over.
    nstop : int, optional
        Maximum order of the scattering coefficients to be calculated en route
        to the cross sections.  If not specified, calculated from the largest
        size parameter.
    eps1, eps2 : float, optional
        Tolerances for the Lentz continued fraction used to calculate the
        logarithmic derivative D_n (see `mie_specfuncs.lentz_dn1`).  The
        defaults are appropriate for nearly all uses.

    Returns
    -------
    cscat : ndarray, shape (...)
        Dimensionless scattering cross section (``|k|^2`` times the
        dimensional cross section).
    cext : ndarray, shape (...)
        Dimensionless extinction cross section.
    cabs : ndarray, shape (...)
        Dimensionless absorption cross section.
    cback : ndarray, shape (...)
        Dimensionless backscattering cross section.
    g : ndarray, shape (...)
        Asymmetry parameter g = <cos theta>.

    Notes
    -----
    To recover the dimensional cross-sections, multiply the returned
    cross-sections by ``1/|k|^2``, where k is the wavevector in *media*. The
    asymmetry parameter is dimensionless and needs no scaling.

    In an absorbing medium, k is complex, and the extinction cross section is
    C_ext = 4 pi Re[S(0)/k^2], where S(0) is the forward-scattering amplitude
    (Bohren and Gilra, J. Colloid Interface Sci. 72(2): 215-221 (1979), eq.
    11).  The real part is taken after dividing by the complex k^2.

    The absorption cross section is
        cabs = cext - cscat
    In a nonabsorbing medium, this follows from conservation of energy.  In an
    absorbing medium, it is the change in absorption relative to the medium
    without the particle, and it can be negative.

    In an absorbing medium, cscat, cback, and g are far-field quantities. cscat
    is the integral of the far-field scattered intensity, extrapolated back to
    the center of the particle without attenuation, divided by the incident
    intensity at the center. This is the scaled scattering cross section from
    Yang et al., Appl. Opt. 41(15): 2740-2759 (2002), eq. 28a, which enters the
    radiative transfer equation in an absorbing medium (Yang eqs. 29-33).
    cback and g are calculated from the same far-field amplitudes. These
    quantities differ from those calculated at the particle surface in
    `_cross_sections_complex_medium_fu` and
    `_cross_sections_complex_medium_sudiarta`.

    The backscattering cross-section is ``1/(4*pi)`` times the radar
    backscattering cross-section; that is, it corresponds to the differential
    scattering cross-section in the backscattering direction.  See B&H sec.
    4.6.

    This function uses the sums calculated in `_cross_sections`.  Note that
    the scattering and extinction sums omit a prefactor of ``2*pi/k^2`` (B&H
    eqs. 4.61 and 4.62), whereas the backscattering sum (equation at top of p.
    122),

        ``|sum (2n+1)(-1)^n (a_n - b_n)|^2 = |sum_back|^2``

    omits a prefactor of pi/k^2.  This can be seen from taking Q_back (same
    equation) and multiplying by pi a^2 to get the radar cross section:

        ``C_radar = 1/(ka)^2  pi a^2  |sum_back|^2 = pi/k^2 |sum_back|^2``

    The backscattering cross-section is then the radar cross-section divided by
    4 pi, so that it gives the differential cross section. `_cross_sections`
    includes this factor of 1/(4 pi) in the sum it returns, so that sum also
    omits a prefactor of pi/k^2.

    The radiation pressure cross section C_pr is given by
        C_pr = C_ext - <cos theta> C_sca.

    The radiation pressure force on a sphere is

        F = (n_med I_0 C_pr) / c

    where I_0 is the incident intensity.  See van de Hulst, p. 14.
    """
    if nstop is None:
        nstop = _nstop(np.max(x))
    albl = _scatcoeffs(m, x, nstop, eps1=eps1, eps2=eps2)

    cscat_sum, cext_sum, cback_sum = _cross_sections(albl[0], albl[1], x)
    # convert sums from _cross_sections() to dimensionless cross sections
    # (|k|^2 times the dimensional cross sections). See docstring for why we
    # use pi for the backscattering cross section and 2 pi for the others.
    cscat = 2*np.pi * cscat_sum
    cext = 2*np.pi * cext_sum
    cback = np.pi * cback_sum

    cabs = cext - cscat

    # _asymmetry_parameter returns g*Q_sca*x^2/4.  cscat is k^2 times the
    # dimensional cross-section.  So asymmetry parameter is
    # 4*pi/(k^2 Csca) * sum from _asymmetry_parameter, where Csca is the
    # dimensional cross section
    asym = 4*np.pi / cscat * _asymmetry_parameter(albl[0], albl[1])

    return cscat, cext, cabs, cback, asym


def calc_efficiencies(m, x):
    """Calculate scattering, extinction, and backscattering efficiencies.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Complex relative refractive index of each layer, innermost first (see
        `calc_cross_sections`).
    x : ndarray, shape (..., num_layers)
        Size parameter of each layer, innermost first (see
        `calc_cross_sections`).

    Returns
    -------
    qscat : ndarray, shape (...)
        Scattering efficiency.
    qext : ndarray, shape (...)
        Extinction efficiency.
    qback : ndarray, shape (...)
        Backscattering efficiency.

    Notes
    -----
    Efficiencies are cross sections divided by the geometric cross section
    pi a^2 of the particle, where a is the outer radius.  Here, the
    dimensionless cross sections from `calc_cross_sections` are divided by
    ``pi |x|^2``, where x is the size parameter of the outer layer.

    The backscattering efficiency is ``1/(4*pi)`` times the radar
    backscattering efficiency (B&H p. 122); that is, it corresponds to the
    differential scattering cross section in the backscattering direction
    divided by the geometric cross section.

    In an absorbing medium (complex x), the efficiencies have the same meaning
    as the cross sections from `calc_cross_sections` (see its Notes).  In
    particular, the extinction efficiency can be negative.
    """
    cscat, cext, _, cback, _ = calc_cross_sections(m, x)

    # efficiency = dimensionless cross section / dimensionless geometric
    # cross section (pi x^2), using the size parameter of the outer layer
    geometric = np.pi * np.abs(x[..., -1])**2
    return cscat/geometric, cext/geometric, cback/geometric


def calc_g(m, x, nstop=None):
    """Calculate the asymmetry parameter g = <cos theta>.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Complex relative refractive index of each layer, innermost first (see
        `calc_cross_sections`).
    x : ndarray, shape (..., num_layers)
        Size parameter of each layer, innermost first (see
        `calc_cross_sections`).
    nstop : int, optional
        Maximum order of the scattering coefficients.  If not specified,
        calculated from the largest size parameter.  Specifying it is useful
        when results for different sizes must be calculated to the same order.

    Returns
    -------
    ndarray, shape (...)
        Asymmetry parameter, with the shape of the leading axes of `m` and `x`.

    Notes
    -----
    g is the average of the cosine of the scattering angle, weighted by the
    single-particle differential scattering cross section (B&H sec. 4.5). It
    ranges from -1 (all light scattered backward) to 1 (all forward), and is 0
    for any scattering pattern that is symmetric around 90 degrees. This
    function returns the value calculated by `calc_cross_sections`.
    """
    return calc_cross_sections(m, x, nstop=nstop)[4]


# Angular scattering

def amplitude_scattering_matrix(m, x, thetas):
    """Calculate the elements S1 and S2 of the amplitude scattering matrix.

    Elements of the amplitude scattering matrix are arranged as:
    [S2  S3]
    [S4  S1]

    For a sphere, the amplitude scattering matrix is diagonal (S3 = S4 = 0) in
    the scattering-plane basis, so that the components of the scattered field
    are proportional to S2 E_par and S1 E_perp, where E_par and E_perp are the
    components of the incident field (Bohren and Huffman eq. 4.75).

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Relative refractive index, n_particle/n_medium (can be complex).
    x : ndarray, shape (..., num_layers)
        Size parameter.
    thetas : array-like, shape ([angle_leading_dims], num_thetas)
        Scattering angles, in radians.

    Returns
    -------
    S1 : ndarray (complex), shape (..., num_thetas)
        Amplitude scattering matrix element S1 for values in all leading axes
        (e.g. wavelengths) and values of theta.
    S2 : ndarray (complex), shape (..., num_thetas)
        Amplitude scattering matrix element S2.
    """
    # calculate n-array
    nstop = _nstop(np.max(x))
    n = np.arange(nstop)+1.
    prefactor = (2*n + 1) / (n*(n + 1))

    # calculate mie coefficients
    coeffs = _scatcoeffs(m, x, nstop)

    return _amplitude_scattering_matrix(nstop, prefactor, coeffs, thetas)


def calc_ang_scat(m, x, thetas, kd=None, phis=None, polarization=UNPOLARIZED):
    """Calculate the angular dependence of the scattered intensity.

    Calculates the scattered intensity from a sphere in a non-absorbing or
    absorbing medium, for incident light with a given polarization state. The
    scattered intensity is split into two polarization channels, parallel and
    perpendicular to the scattering plane, which contains the incident
    direction (z) and the scattering direction (theta, phi). The sum of the two
    components is the scattered intensity, which is proportional to the
    differential scattering cross section. The differential scattering cross
    section as a function of angle is sometimes called the form factor. When
    normalized by the scattering cross section, it is the phase function.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Complex particle relative refractive index, n_part/n_med.
    x : ndarray, shape (..., num_layers)
        Size parameter, ``x = ka = 2*pi*n_med/lambda * a`` (sphere radius a).
    thetas : array-like, shape ([angle_leading_dims], num_thetas)
        Scattering angles. Must be specified in radians.
    kd : complex or array-like, shape (...), optional
        Wavenumber times distance, where the wavenumber is
        ``k = 2*np.pi*n_matrix/wavelen``, and distance is the distance away
        from the center of the particle. If specified, the
        intensity is multiplied by the attenuation factor exp(-2 Im(kd)) [2]_,
        which matters only in an absorbing medium. The near fields are
        neglected: the intensity is calculated from the asymptotic form of the
        spherical Hankel function in the far field (p. 94 of Bohren and
        Huffman), even at the surface of the particle.
    phis : array-like, shape ([angle_leading_dims], num_phis), optional
        Azimuthal angles of the scattering plane (in radians), measured from
        the x-axis.  If not specified, the scattering plane is the x-z plane
        (phi = 0).
    polarization : UNPOLARIZED or 2-tuple, optional
        Polarization state of the incident light, traveling along z: either
        ``UNPOLARIZED`` (the default) or a Jones vector ``(E_x, E_y)``, where
        E_x and E_y are real or complex (to describe elliptical polarization).
        The function normalizes the Jones vector so that the results are for
        unit incident intensity.

    Returns
    -------
    ndarray, shape (..., num_thetas, [num_phis], 2)
        Components of scattered intensity in the polarization channels parallel
        (element 0) and perpendicular (element 1) to the scattering plane, for
        unit incident intensity. These are the differential scattering
        cross-sections multiplied by ``|k|^2``. The phi axis is present only if
        `phis` are specified.

    Raises
    ------
    ValueError
        If `polarization` is not ``UNPOLARIZED`` or a nonzero Jones vector, or
        if `kd` has more dimensions than the leading dimensions of `m` and `x`.

    Notes
    -----
    For a sphere, the amplitude scattering matrix is diagonal in the
    scattering-plane basis, so that the scattered intensity components are
        ``|S2|^2 |E_par|^2``
        ``|S1|^2 |E_perp|^2``,
    where E_par and E_perp are the components of the incident field in the
    scattering-plane basis:
        E_par = cos(phi) E_x + sin(phi) E_y
        E_perp = sin(phi) E_x - cos(phi) E_y,
    where E_x and E_y are the lab-frame components (see Bohren and Huffman [1]_
    p. 62).

    The two components are the intensities that a detector at (theta, phi)
    would measure through an analyzer oriented parallel or perpendicular to the
    scattering plane. In a goniometer with a horizontal scattering plane, these
    are the H and V channels. Because S3 = S4 = 0 for a sphere, light polarized
    parallel or perpendicular to the scattering plane keeps its polarization:
    the cross-polarized intensities HV and VH are zero, the co-polarized
    intensity ``HH = |S2|^2`` is obtained by setting
    ``polarization=X_POLARIZED`` (without `phis`), and the other co-polarized
    intensity ``VV = |S1|^2`` is obtained by setting
    ``polarization=Y_POLARIZED`` (without `phis`).

    Specifying `phis` is equivalent to fixing the scattering plane and rotating
    the incident polarization (for example, with a half-wave plate) so that it
    makes an angle phi with the plane. The components are then the H and V
    intensities for that incident polarization. They don't correspond to
    co-polarized or cross-polarized intensities unless the incident light is
    polarized parallel or perpendicular to the scattering plane. So this
    function will not give you co- and cross-polarized intensities relative to
    an incident polarization at another angle; those depend on the relative
    phase of S1 and S2. If your goal is calculating co- and cross-polarized
    intensities for different phi, use `amplitude_scattering_matrix` to get
    the complex values of S1 and S2.

    For unpolarized light, the scattered intensity in the parallel channel is
    ``|S2|^2/2`` and in the perpendicular channel is ``|S1|^2/2``, both of
    which are independent of phi. This is because at each phi, half the
    incident intensity is polarized parallel to the scattering plane and half
    perpendicular. Circularly polarized light gives the same intensities as
    unpolarized light; the two differ only in the polarization state of the
    scattered light.

    These intensities are technically "unitless." The intensities would get
    their units from the E_n term in the fields, which gets its units from an
    E_0 term, which is taken to be 1 here. To get an intensity with real units
    you would need to multiply these by ``|E_0|**2`` where E_0 is the
    amplitude of the incident wave at the origin, as well as by ``1/|k|^2``
    (``1/np.abs(k)**2``), where k is the wavevector in media.

    References
    ----------
    .. [1] C. F. Bohren and D. R. Huffman. Absorption and scattering of light
       by small particles. Wiley-VCH (2004)
    .. [2] Q. Fu and W. Sun, "Mie theory for light scattering by a spherical
       particle in an absorbing medium". Applied Optics, 40, 9 (2001).
    """
    _check_polarization(polarization)

    nstop = _nstop(np.max(x))
    coeffs = _scatcoeffs(m, x, nstop)
    n = np.arange(nstop) + 1
    prefactor = (2*n + 1.) / (n*(n + 1.))
    S1, S2 = _amplitude_scattering_matrix(nstop, prefactor, coeffs, thetas)

    # intensities for unit incident intensity polarized parallel and
    # perpendicular to the scattering plane, with polarization channel along
    # the last dimension. We will weight these values according to polarization
    # state at the end.
    intensity = np.stack([np.abs(S2)**2, np.abs(S1)**2], axis=-1)

    # Multiply by a factor that accounts for the dependence of the intensity on
    # the distance away d from the scatterer, which is necessary when the
    # medium is absorbing. The factor is derived from the multiplication of the
    # exponential term in the asymptotic form of the spherical Hankel function
    # at large d (p. 94 of Bohren and Huffman) with its conjugate, assuming
    # that k can be complex. The form reduces down to 1/(kd)^2 when k is real,
    # which is the factor usually used to get the final intensity in a
    # non-absorbing medium (p. 113 of Bohren and Huffman).
    if kd is not None:
        # kd must not have more dimensions than the leading dimensions of x;
        # a trailing axis would broadcast against the theta axis
        if np.ndim(kd) > np.ndim(x) - 1:
            raise ValueError("kd must be a scalar or have shape (...), the "
                             "leading dimensions of m and x; see the "
                             "docstring of mie.py")
        # add axes corresponding to theta and polarization
        kd = np.asarray(kd)[..., np.newaxis, np.newaxis]
        # The factor is normally e^(-2 Im(kd))/|kd|^2, but we simplify it to
        # e^(-2 Im(kd)) so that the resulting non-dimensional cross-sections
        # can be dimensionalized by multiplying by 1/|k|^2 (just as with
        # cross-sections returned by other functions). In a non-absorbing
        # medium, the simplified factor is unity.
        intensity = intensity * np.exp(-2*kd.imag)

    # Weight the two channels by the fraction of the incident intensity that is
    # polarized parallel and perpendicular at each phi (see Notes).  Without
    # phis, the scattering plane is the x-z plane.
    phi = np.zeros(()) if phis is None else _check_angles(phis, "phis")
    if _is_unpolarized(polarization):
        # include axis for polarization (size 2); for unpolarized light, we
        # have half the intensity in each channel (see Notes)
        weights = np.full(phi.shape + (2,), 0.5)
    else:
        e_x, e_y = polarization
        norm = np.abs(e_x)**2 + np.abs(e_y)**2
        e_par = np.cos(phi) * e_x + np.sin(phi) * e_y
        e_perp = np.sin(phi) * e_x - np.cos(phi) * e_y
        weights = np.stack([np.abs(e_par)**2, np.abs(e_perp)**2],
                           axis=-1) / norm

    if phis is None:
        return intensity * weights
    # insert a phi axis before the polarization axis of the intensity, and a
    # theta axis before the phi axis of the weights
    return intensity[..., np.newaxis, :] * weights[..., np.newaxis, :, :]


def calc_ang_scat_RG(m, x, angles):
    """Calculate the scattered intensity in the Rayleigh-Gans approximation.

    Uses the Rayleigh-Gans approximation to calculate the angular dependence of
    the intensity of unpolarized light scattered by a sphere. This function is
    useful mainly as a check on the Mie calculation in the limit of small index
    contrast. For that reason it handles only unpolarized light; for other
    polarization states, use `calc_ang_scat`, which calculates the scattering
    using the full Mie theory.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Complex particle relative refractive index, n_part/n_med.
    x : ndarray, shape (..., num_layers)
        Size parameter, ``x = ka = 2*pi*n_med/lambda * a`` (sphere radius a).
    angles : array-like, shape ([angle_leading_dims], num_angles)
        Array of angles. Must be specified in radians.

    Returns
    -------
    ndarray, shape (..., num_angles, 2)
        Components of the scattered intensity for unpolarized incident light in
        the polarization channels parallel (element 0) and perpendicular
        (element 1) to the scattering plane, under the Rayleigh-Gans
        approximation, as returned by `calc_ang_scat`. Their sum is the
        scattered intensity, or differential scattering cross-sections times
        k^2.
    """
    # because this function does not go through _scatcoeffs() or
    # _pis_and_taus(), we check the shapes of the inputs here
    _check_m_and_x(m, x)
    angles = _check_angles(angles, "angles")

    prefactor = -1j * (2./3.) * x**3 * np.absolute(m - 1)
    S1, S2 = _amplitude_scattering_matrix_RG(prefactor, x, angles)
    # for unpolarized light, half the incident intensity is polarized parallel
    # to the scattering plane and half perpendicular
    ipar = np.absolute(S2)**2 / 2
    iperp = np.absolute(S1)**2 / 2

    # put polarization along last dimension
    return np.stack([ipar, iperp], axis=-1)


# Integration over angles

def integrate_intensity(dscat, thetas, kd=None, *, polarization, phis=None,
                        phi_min=0.0, phi_max=2*np.pi):
    """Calculate the scattering cross section by integrating the intensity.

    Calculates the scattering cross section by integrating the differential
    scattered intensity. If the medium is absorbing, `kd` should be specified.
    Choosing the right distance is essential in an absorbing medium because the
    differential scattering intensities decrease with increasing distance.
    The integration is done over scattering angles theta and azimuthal angles
    phi using the trapezoid rule.

    The intensity can be given in two forms:

    -   As a function of theta only (`phis` is None). The intensity must be for
        unpolarized light, which does not depend on phi, and the integral over
        phi from `phi_min` to `phi_max` is done analytically. For polarized
        light, the intensity depends on phi, and when that dependency is not
        captured in `dscat`, a ValueError is raised.
    -   As a function of theta and phi, with azimuthal angles `phis`. The
        integral over phi is done numerically. Use this form for polarized
        light.

    Parameters
    ----------
    dscat : array-like, shape (..., num_thetas, [num_phis], 2)
        Components of the differential scattered intensity, as returned by
        `calc_ang_scat`, polarized parallel and perpendicular to the scattering
        plane. The scattering plane contains the incident and scattered
        directions, so it rotates with phi. The sum of the two components is
        the scattered intensity.
    thetas : array-like, shape ([angle_leading_dims], num_thetas)
        Scattering angles.
    kd : complex or array-like, shape (...), optional
        Wavevector in medium times distance (from the center of the particle)
        at which to integrate intensity.
    polarization : UNPOLARIZED or 2-tuple
        Polarization state of the incident light for which `dscat` was
        calculated: either ``UNPOLARIZED`` or a Jones vector ``(E_x, E_y)``.
        Required keyword argument.
    phis : array-like, shape ([angle_leading_dims], num_phis), optional
        Azimuthal angles. The integral over phi covers only the range of
        `phis`, so to integrate over all azimuthal angles, `phis` should run
        from 0 to 2 pi inclusive.
    phi_min : float, optional
        Minimum azimuthal angle (default 0). Used only if `phis` is None.
    phi_max : float, optional
        Maximum azimuthal angle (default 2 pi). Used only if `phis` is None.

    Returns
    -------
    ndarray, shape (...)
        Scattering cross section over the range of angles integrated, for the
        given incident polarization state.  If the range covers all angles,
        this is the total scattering cross section (accuracy depends on
        quadrature).

    Raises
    ------
    ValueError
        If `dscat` does not have the shape required by `thetas` and `phis`,
        if `phis` is not specified for polarized light, or if `kd` has more
        dimensions than the leading dimensions of `dscat`.

    Notes
    -----
    Returns dimensionless cross-sections.  Multiply these by ``1/|k|^2``
    (``1/np.abs(k)**2``) to recover the dimensional cross-sections.
    """
    _check_polarization(polarization)
    dscat = np.asarray(dscat)
    thetas = np.asarray(thetas)
    num_thetas = thetas.shape[-1]

    # the scattered intensity is the sum of the two components
    intensity = np.sum(dscat, axis=-1)

    if phis is not None:
        phis = _check_angles(phis, "phis")
        if dscat.shape[-3:-1] != (num_thetas, phis.shape[-1]):
            raise ValueError("If phis are given, dscat must have shape "
                             "(..., num_thetas, num_phis, 2)")
        # integrate over phi, the last axis of the intensity.  The axis we add
        # to phis corresponds to theta
        integrand = np.trapezoid(intensity, x=phis[..., np.newaxis, :],
                                 axis=-1)
    else:
        if dscat.shape[-2] != num_thetas:
            raise ValueError("If phis are not given, dscat must have shape "
                             "(..., num_thetas, 2)")
        if not _is_unpolarized(polarization):
            raise ValueError("phis must be specified for polarized light")
        # the intensity for unpolarized light does not depend on phi
        integrand = intensity * (phi_max - phi_min)

    # integrate diff. cross-sections over theta using Jacobian
    integrand = integrand * np.abs(np.sin(thetas))
    # shape of integrand is (..., num_thetas)
    sigma = np.trapezoid(integrand, x=thetas, axis=-1)

    # divide by 2F(u), where u = 2 Im(kd), to account for the attenuation of
    # the incident light across the sphere (see Sudiarta and Chylek (2001), eq
    # 10, and _incident_power_factor())
    if kd is not None:
        # kd must not have more dimensions than sigma; a trailing axis would
        # broadcast against it
        if np.ndim(kd) > np.ndim(sigma):
            raise ValueError("kd must be a scalar or have shape (...), the "
                             "leading dimensions of dscat; see the docstring "
                             "of mie.py")
        kd = np.asarray(kd)
        sigma = sigma / (2*_incident_power_factor(2*kd.imag))

    return sigma


def calc_integrated_cross_section(m, x, thetas):
    """Calculate the dimensionless integrated cross section by quadrature.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Complex relative refractive index.
    x : ndarray, shape (..., num_layers)
        Size parameter.
    thetas : ndarray, shape ([angle_leading_dims], num_thetas)
        Polar angles over which to integrate the scattering.  Must be specified
        in radians.

    Returns
    -------
    ndarray, shape (...)
        Dimensionless integrated cross-section.  Multiply by 1/k^2 (where k is
        the wavevector *in media*) to get the dimensional cross-section.

    Notes
    -----
    Because the cross section does not depend on the polarization of the
    incident light, it is calculated for unpolarized light.
    """
    form_factor = calc_ang_scat(m, x, thetas)

    # add axis corresponding to polarization before integration
    thetas = thetas[..., np.newaxis]
    integrand = form_factor * np.sin(thetas)
    integral = 2 * np.pi * np.trapezoid(integrand, x=thetas, axis=-2)

    # for unpolarized light, the two components sum to the scattered intensity
    return integral.sum(axis=-1)


###########################
# Functions used internally
###########################

# Input checks

def _check_n_matrix(n_matrix):
    """Raise ValueError if the matrix index varies along the layer axis.

    The last axis is the layer axis according to the convention specified in
    the module docstring. Because the matrix index can vary along leading
    axes, such as wavelength, but not over layers, an array whose last axis is
    longer than 1 (including a 1D array of indices at different wavelengths)
    would give the wrong shape.

    Parameters
    ----------
    n_matrix : array-like
        Refractive index of the matrix.
    """
    if np.ndim(n_matrix) > 0 and np.shape(n_matrix)[-1] != 1:
        raise ValueError("the last axis of n_matrix, which is the layer "
                         "axis, must have length 1; for an index that depends "
                         "on wavelength, use shape (..., num_wavelengths, 1)")


def _check_m_and_x(m, x):
    """Raise ValueError if m and x do not follow the array conventions.

    `m` and `x` must follow the conventions on array dimensions in the module
    docstring of `pymie.mie`: they must have at least 2 dimensions and the same
    number of layers. A size parameter with a real part that is zero or
    negative, which pymie does not support, also raises ValueError.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Relative refractive index of each layer.
    x : ndarray, shape (..., num_layers)
        Size parameter of each layer.
    """
    if np.ndim(m) < 2 or np.ndim(x) < 2:
        raise ValueError("m and x must have at least 2 dimensions; see the "
                         "docstring of mie.py")
    if np.shape(m)[-1] != np.shape(x)[-1]:
        raise ValueError("length of the last axis (which represents number "
                         "of layers) must be the same for m and x")
    if np.any(np.real(x) <= 0):
        raise ValueError("size parameters must have positive real parts; "
                         "for a layered sphere, omit any layer of zero size")


def _check_angles(angles, name):
    """Return angles as an array, raising ValueError if it has no angle axis.

    An angle axis is required by the conventions on array dimensions in the
    module docstring.

    Parameters
    ----------
    angles : array-like
        Angles (thetas or phis).
    name : str
        Name of the angles, for the error message.

    Returns
    -------
    ndarray
        `angles` as an array.
    """
    angles = np.asarray(angles)
    if angles.ndim == 0:
        raise ValueError(f"{name} must have an angle axis; see the docstring "
                         "of mie.py")
    return angles


def _check_polarization(polarization):
    """Raise ValueError if polarization is not a valid polarization state.

    A valid polarization state is ``UNPOLARIZED`` or a nonzero Jones vector
    ``(E_x, E_y)``.

    Parameters
    ----------
    polarization : str or tuple
        Polarization state to check.
    """
    if isinstance(polarization, str):
        if polarization != UNPOLARIZED:
            # !r in the f-string means to output repr(). Shows quotes and raw
            # escape characters if present
            raise ValueError(f"Unknown polarization {polarization!r}; must be "
                             "UNPOLARIZED or a Jones vector (E_x, E_y)")
        return
    try:
        e_x, e_y = polarization
    except (TypeError, ValueError):
        raise ValueError(f"Polarization {polarization!r} must be UNPOLARIZED "
                          "or a Jones vector (E_x, E_y)")
    if np.abs(e_x)**2 + np.abs(e_y)**2 == 0:
        raise ValueError("Jones vector must be nonzero")


def _is_unpolarized(polarization):
    """Return True if polarization is ``UNPOLARIZED``, False if a Jones vector.

    Parameters
    ----------
    polarization : str or tuple
        ``UNPOLARIZED`` or a Jones vector ``(E_x, E_y)``.

    Returns
    -------
    bool
        Whether `polarization` is ``UNPOLARIZED``.
    """
    return isinstance(polarization, str) and polarization == UNPOLARIZED


# Functions related to internal and external coefficients

def _nstop(x):
    """Calculate the maximum order of the scattering coefficients.

    We use the criterion of Allardice and Le Ru (Applied Optics 53, No. 31
    (2014)). Although it was developed for near fields, it also gives more
    accurate far-field quantities than Wiscombe's criterion (Applied Optics 19,
    1505 (1980)), x + 4.05 x^(1/3) + 2, which leaves relative truncation errors
    of up to about 1e-8 in Q_ext (with respect to our arbitrary-precision
    reference implementation). The extra cost of the Allardice/Le Ru criterion
    is small: at x = 1000 it adds about 7% more orders, and at small x, where
    it roughly doubles the number of orders, there are few orders to begin
    with.

    Parameters
    ----------
    x : float, complex, or ndarray
        Size parameter.

    Returns
    -------
    int or ndarray of int
        Maximum order, with the shape of `x` after squeezing.
    """
    return (np.round(np.absolute(x+11*x**(1./3.)+1))).squeeze().astype('int')


def _scatcoeffs(m, x, nstop=None, eps1=DEFAULT_EPS1, eps2=DEFAULT_EPS2):
    """Calculate the scattering coefficients a_n and b_n.

    Calculates a_n and b_n for n = 1, ..., nstop for a homogeneous or
    multilayer sphere.

    Parameters
    ----------
    m : ndarray, shape (..., num_layers)
        Relative index of each layer, innermost first.
    x : ndarray, shape (..., num_layers)
        Size parameter (k times outer radius) of each layer, innermost first.
    nstop : int, optional
        Maximum order.  If not specified, calculated from the largest x.
    eps1 : float, optional
        Underflow criterion for Lentz continued fraction for D_n^1.
    eps2 : float, optional
        Convergence criterion for Lentz continued fraction for D_n^1.

    Returns
    -------
    ndarray (complex), shape (2, ..., nstop)
        Coefficients a_n and b_n for n = 1, ..., nstop.

    Notes
    -----
    We use the formulation of Yang [1]_, in which a_n and b_n are determined by
    functions H_n^a and H_n^b in the outer layer of a multilayer sphere (Yang
    eqs. 14 and 15).  For a homogeneous sphere, H_n^a = H_n^b = D_n(mx) (Yang
    eqs. 12a and 13a; note that for a homogeneous sphere, l=1 and there are no
    larger values of l), and Yang eqs. 14 and 15 reduce to B&H eq. 4.88.  For a
    multilayer sphere, `_multilayer_h` calculates H_n^a and H_n^b in the
    outer layer using the recurrence over layers discussed by Yang.

    At small x, the numerator of Yang eq. 15 for b_n is a small difference of
    two large terms. To avoid this cancellation, we eliminate psi_{n-1} and
    zeta_{n-1} using the recurrence relation for spherical Bessel functions
    (and, by extension, the Riccati-Bessel functions) from B&H eq. 4.11:
    f_{n-1} = (2n+1)/x f_n - f_{n+1}, which gives

        b_n = (psi_{n+1} - G_n psi_n) / (zeta_{n+1} - G_n zeta_n),

    where G_n = (n+1)/x - m H_n^b, with m and x for the outer layer, and Yang's
    zeta_n is xi_n in B&H notation. For a homogeneous sphere, H_n^b = D_n(mx)
    (Yang eq. 13a). From the relations

        D_n(z) = (n+1)/z - psi_{n+1}(z)/psi_n(z) and
        D_{n+1}(z) = psi_n(z)/psi_{n+1}(z) - (n+1)/z,

    which can be derived from Yang eq. 9, the derivative relation for
    spherical Bessel functions, and the recurrence above, we have

        G_n = m psi_{n+1}(mx)/psi_n(mx) = m/(D_{n+1}(mx) + (n+1)/(mx)),

    which involves no subtraction (G_n is m times the bracketed term in the
    downward recurrence for D_n, so we take it before the subtraction that
    gives D_n). The cost is one extra order of each of D_n, psi, and xi.

    For a multilayer sphere, G_n = m R_n^b, where `_multilayer_h` calculates
    R_n^b = (n+1)/(mx) - H_n^b by recurrence over layers, also without
    subtraction (see the Notes there).

    If no layer absorbs, H_n^a and G_n are real, but `_multilayer_h`
    calculates them from complex quantities such as xi_n and Q_n^l, so they
    have imaginary parts of relative size of order eps from rounding. Because
    these act like absorption, as described in the docstring of
    `mie_specfuncs.riccati_psi_xi`, we set them to zero when no layer
    absorbs. The condition is Im(m_l x_l) = 0 for every layer, because m_l x_l
    is the vacuum wavenumber times the index of layer l times its radius,
    whereas m_l itself is complex if the medium absorbs.

    References
    ----------
    .. [1] W. Yang, "Improved recursive algorithm for light scattering by a
       multilayered sphere," Applied Optics 42(9), 1710-1720 (2003).
    """
    _check_m_and_x(m, x)

    # calculate nstop based on largest radius
    if nstop is None:
        nstop = _nstop(np.max(x))

    if m.shape[-1] == 1:
        # homogeneous sphere: H_n^a = H_n^b = D_n(mx), for n = 0, ..., nstop.
        # We also need D_{nstop+1} to calculate G_n (see Notes)
        z = (m * x)[..., 0]     # remove unneeded layer axis
        dn = mie_specfuncs.dn_1_down(z, nstop + 2, nstop + 1,
                                     mie_specfuncs.lentz_dn1(z, nstop + 2,
                                                             eps1, eps2))

        # n + 1 for orders n = 1, ..., nstop (see Notes for why n+1)
        n_plus_1 = np.arange(2, nstop + 2)

        ha = dn[..., :-1]
        gn = m/(dn[..., 2:] + n_plus_1/z[..., np.newaxis])
    else:
        if m.size != x.size:
            raise ValueError("Arrays of layer indices and size parameters "
                             "must have the same dimensions")
        m = m.astype(complex)
        x = x.astype(complex)
        # G_n = (n+1)/x - m H_n^b = m R_n^b in the outer layer (see Notes
        # of `_multilayer_h()`)
        ha, rb = _multilayer_h(m, x, nstop, eps1, eps2)
        gn = m[..., -1:]*rb[..., 1:]

        # Remove the small imaginary parts that H_n^a and G_n acquire from
        # rounding, if no layer absorbs. In that case, H_n^a and G_n should be
        # purely real (see Notes).
        lossless = np.all(np.imag(m*x) == 0, axis=-1, keepdims=True)
        ha = np.where(lossless, np.real(ha), ha)
        gn = np.where(lossless, np.real(gn), gn)

    # index and size parameter of the outer layer, keeping the layer axis for
    # broadcasting against the order axis
    m_outer = m[..., -1:]
    x_outer = x[..., -1:]
    psi, xi = mie_specfuncs.riccati_psi_xi(x_outer, nstop + 1)

    # Yang eq. 14 (B&H eq. 4.88) for a_n and the rearranged form of Yang eq.
    # 15 for b_n (see Notes), for orders n = 1, ..., nstop, with psi and xi
    # also needed at n-1 and n+1
    n_over_x = np.arange(1, nstop + 1) / x_outer
    psi_nm1, psi_n, psi_np1 = psi[..., :-2], psi[..., 1:-1], psi[..., 2:]
    xi_nm1, xi_n, xi_np1 = xi[..., :-2], xi[..., 1:-1], xi[..., 2:]
    fa = ha[..., 1:]/m_outer + n_over_x

    # In a vectorized calculation, nstop is set by the largest x. For a much
    # smaller x, xi_n can overflow at orders far above that element's own
    # nstop (see `mie_specfuncs.riccati_psi_xi()`), so that the denominators
    # below are not finite. At those orders |a_n| and |b_n| are of order
    # |psi_n/xi_n|, which is below about 1e-600, far smaller than the
    # smallest floating-point number, so we set them to zero
    with np.errstate(over="ignore", invalid="ignore"):
        denominator_a = fa*xi_n - xi_nm1
        denominator_b = xi_np1 - gn*xi_n
        an = np.where(np.isfinite(denominator_a),
                      (fa*psi_n - psi_nm1) / denominator_a, 0)
        bn = np.where(np.isfinite(denominator_b),
                      (psi_np1 - gn*psi_n) / denominator_b, 0)

    # coefficient array has shape (2, ..., nstop), for orders n = 1, ..., nstop
    return np.array([an, bn])


def _multilayer_h(marray, xarray, nstop, eps1=DEFAULT_EPS1, eps2=DEFAULT_EPS2):
    """Calculate H_n^a and R_n^b in the outer layer of a multilayer sphere.

    Here ``R_n^b = (n+1)/z - H_n^b``, where z = m x. The calculation uses
    recurrence over layers (Yang [1]_ eqs. 24 and 25).

    Parameters
    ----------
    marray : ndarray (complex), shape (..., num_layers)
        Relative index of each layer, innermost first.
    xarray : ndarray (complex), shape (..., num_layers)
        Size parameter (k times outer radius) of each layer, innermost first.
    nstop : int
        Maximum order.
    eps1 : float, optional
        Underflow criterion for Lentz continued fraction for D_n^1.
    eps2 : float, optional
        Convergence criterion for Lentz continued fraction for D_n^1.

    Returns
    -------
    hans : ndarray (complex), shape (..., nstop+1)
        H_n^a in the outer layer for n = 0, ..., nstop.
    rbns : ndarray (complex), shape (..., nstop+1)
        R_n^b in the outer layer for n = 0, ..., nstop.

    Notes
    -----
    At small x, H_n^b is close to (n+1)/z, and in Yang eqs. 28 and 29,
    Gtilde_1 and Gtilde_2 are differences of terms that are each close to
    (n+1)/x_{l-1}. So that `_scatcoeffs` can calculate b_n without these
    cancellations (see the Notes there), we carry R_n^b through the recurrence
    instead of H_n^b. Writing H_n^b in layer l-1 as

        (n+1)/(m_{l-1} x_{l-1}) - R_n^b

    and the logarithmic derivatives as

        D_n(z) = (n+1)/z - f_{n+1}(z)/f_n(z),

    where f_n is psi_n for D_n^1 and xi_n for D_n^3, the terms in
    (n+1)/x_{l-1} cancel exactly in Yang eqs. 28 and 29, leaving

        Gtilde_1 = m_l psi_{n+1}(z_1)/psi_n(z_1) - m_{l-1} R_n^b,
        Gtilde_2 = m_l xi_{n+1}(z_1)/xi_n(z_1) - m_{l-1} R_n^b,

    where z_1 = m_l x_{l-1}. Then, subtracting Yang eq. 25 from (n+1)/z_2,
    where z_2 = m_l x_l, gives R_n^b in layer l:

        R_n^b = [Gtilde_2 psi_{n+1}(z_2)/psi_n(z_2)
                 - Q_n^l Gtilde_1 xi_{n+1}(z_2)/xi_n(z_2)]
                / (Gtilde_2 - Q_n^l Gtilde_1).

    In the core, R_n^b = psi_{n+1}(m_1 x_1)/psi_n(m_1 x_1). The ratios of
    Riccati-Bessel functions come from `mie_specfuncs.riccati_ratios`.

    References
    ----------
    .. [1] W. Yang, "Improved recursive algorithm for light scattering by a
       multilayered sphere," Applied Optics 42(9), 1710-1720 (2003).
    """
    nlayers = marray.shape[-1]

    # m_l x_{l-1}
    z1 = marray[..., 1:] * xarray[..., :-1]
    # m_l x_l
    z2 = marray[..., 1:] * xarray[..., 1:]

    # Calculate ratios of Riccati-Bessel functions for the core and for z1 and
    # z2 in one call to share the loops over order, and logarithmic
    # derivatives from the ratios as in `mie_specfuncs.log_der_13()`.  Each
    # array has shape (..., 2*nlayers - 1, nstop+1)
    z_all = np.concatenate([marray[..., :1] * xarray[..., :1], z1, z2],
                           axis=-1)
    psi_ratio_all, xi_ratio_all = mie_specfuncs.riccati_ratios(z_all, nstop,
                                                               eps1, eps2)
    n_plus_1_over_z = np.arange(1, nstop + 2) / z_all[..., np.newaxis]
    d1_all = n_plus_1_over_z - psi_ratio_all
    d3_all = n_plus_1_over_z - xi_ratio_all

    # initialize H_n^a and R_n^b in the core (see eqs. 12a and 13a, and Notes)
    # atleast_2d gives a leading axis of length 1 to unvectorized inputs, so
    # that output shapes match those of _scatcoeffs() for homogeneous spheres
    hans = np.atleast_2d(d1_all[..., 0, :])
    rbns = np.atleast_2d(psi_ratio_all[..., 0, :])
    # derivatives for z1 and z2, each with shape (..., nlayers-1, nstop+1)
    derz1s = (d1_all[..., 1:nlayers, :], d3_all[..., 1:nlayers, :])
    derz2s = (d1_all[..., nlayers:, :], d3_all[..., nlayers:, :])

    # pre-calculate ratio Q_n^l for all layers from the ratios of
    # Riccati-Bessel functions at z1 and z2. Qratio returns array with shape
    # (..., nlayers-1, nstop+1)
    ratios_z1 = (psi_ratio_all[..., 1:nlayers, :],
                 xi_ratio_all[..., 1:nlayers, :])
    ratios_z2 = (psi_ratio_all[..., nlayers:, :],
                 xi_ratio_all[..., nlayers:, :])
    Qnl_arr = mie_specfuncs.Qratio(z1, z2, nstop, ratios_z1, ratios_z2)

    # lay is l-1 (index on layers used by Yang)
    for lay in np.arange(1, nlayers):
        # add axis for order; resulting shape is (..., 1, 1)
        m = marray[..., lay, np.newaxis]
        mm1 = marray[..., lay-1, np.newaxis]

        # calculate logarithmic derivatives D_n^1 and D_n^3
        dz1s0, dz1s1 = derz1s[0][..., lay-1, :], derz1s[1][..., lay-1, :]
        dz2s0, dz2s1 = derz2s[0][..., lay-1, :], derz2s[1][..., lay-1, :]

        # ratios of Riccati-Bessel functions at z1 and z2
        psi_ratio_z1 = ratios_z1[0][..., lay-1, :]
        xi_ratio_z1 = ratios_z1[1][..., lay-1, :]
        psi_ratio_z2 = ratios_z2[0][..., lay-1, :]
        xi_ratio_z2 = ratios_z2[1][..., lay-1, :]

        # calculate G1, G2 according to eqs. 26 and 27, using H^a_n from
        # previous layer, and Gtilde1, Gtilde2 from R^b_n from previous layer
        # (see Notes)
        G1 = m * hans - mm1 * dz1s0
        G2 = m * hans - mm1 * dz1s1
        Gt1 = m * psi_ratio_z1 - mm1 * rbns
        Gt2 = m * xi_ratio_z1 - mm1 * rbns

        # calculate ratio Q_n^l for this layer
        Qnl = Qnl_arr[..., lay-1, :]

        # now calculate H^a_n (eq. 24) and R^b_n (see Notes) in current layer
        hans = (G2*dz2s0 - Qnl*G1*dz2s1) / (G2 - Qnl*G1)
        rbns = ((Gt2*psi_ratio_z2 - Qnl*Gt1*xi_ratio_z2)
                / (Gt2 - Qnl*Gt1))
        # repeat for next layer

    return hans, rbns


def _internal_coeffs(m, x, n_max, eps1=DEFAULT_EPS1, eps2=DEFAULT_EPS2):
    """Calculate the internal Mie coefficients c_n and d_n.

    The coefficients are given in Bohren & Huffman eq. 4.52, and we follow
    their convention. Note that van de Hulst and Kerker have different
    conventions (labeling of c_n and d_n and factors of m) for their internal
    coefficients. We calculate c_n and d_n in terms of logarithmic derivatives
    and the ratio psi_n(x)/psi_n(mx), following Mackowski, Altenkirch, Menguc,
    Applied Optics (1990).

    These coefficients are used to calculate absorption from the internal
    fields (`_cross_sections_complex_medium_fu`), which is needed only for
    particles in an absorbing medium.

    Parameters
    ----------
    m : ndarray, shape (..., 1)
        Relative refractive index of a homogeneous sphere.
    x : ndarray, shape (..., 1)
        Size parameter of a homogeneous sphere.
    n_max : int
        Maximum order.
    eps1, eps2 : float, optional
        Tolerances for the Lentz continued fraction for D_n^1 (see
        `mie_specfuncs.lentz_dn1`).

    Returns
    -------
    ndarray (complex), shape (2, ..., n_max)
        Internal coefficients c_n and d_n for n = 1, ..., n_max.

    Raises
    ------
    ValueError
        If the sphere is layered.
    """
    if x.shape[-1] > 1:
        raise ValueError("Internal Mie coefficients cannot yet be calculated "
                         "for layered sphere")

    m = m.astype(complex)
    x = x.astype(complex)
    z = m * x

    # logarithmic derivatives at x and mx in one call, which shares the loops
    # over order (D_n^3 at mx is calculated but not used)
    D1, D3 = mie_specfuncs.log_der_13(np.stack([x, z]), n_max, eps1, eps2)
    D1x, D3x, D1mx = D1[0], D3[0], D1[1]
    ratio = mie_specfuncs.R_psi(x, z, n_max, D1x, D1mx)

    cl = (m[..., np.newaxis] * ratio * (D3x - D1x)
          / (D3x - m[..., np.newaxis] * D1mx))
    dl = (m[..., np.newaxis] * ratio * (D3x - D1x)
          / (m[..., np.newaxis] * D3x - D1mx))
    # start from l = 1
    cldl = np.array([cl[..., 1:], dl[..., 1:]])
    # remove unneeded layer axis
    return cldl[..., 0, :]


# Cross section functions

def _cross_sections(al, bl, x):
    """Calculate the series sums for the cross sections.

    The sums give the scattering, extinction, and backscattering cross sections
    from the Mie scattering coefficients al and bl and the size parameters x of
    the layers (only the outer layer is used).

    See Bohren & Huffman eqns. 4.61 and 4.62.  In an absorbing medium, the
    extinction sum is multiplied by conj(x)/x before taking the real part, so
    that it corresponds to C_ext = 4 pi Re[S(0)/k^2] (Bohren and Gilra, eq. 11;
    see `calc_cross_sections`).  In a nonabsorbing medium, conj(x)/x = 1.

    The output omits a scaling prefactor of ``2 * pi / |k|^2`` for the
    scattering and extinction cross sections and a factor of ``pi/|k|^2`` for
    the backscattering cross section. Note that the backscattering cross
    section returned is the radar cross section in B&H divided by 4 pi, to get
    values that correspond to the differential scattering cross-section in the
    backscattering direction.

    Parameters
    ----------
    al, bl : ndarray (complex), shape (..., nstop)
        Mie scattering coefficients.
    x : ndarray, shape (..., num_layers)
        Size parameter of each layer.

    Returns
    -------
    cscat : ndarray, shape (...)
        Sum for the scattering cross section.
    cext : ndarray, shape (...)
        Sum for the extinction cross section.
    cback : ndarray, shape (...)
        Sum for the backscattering cross section.
    """
    lmax = al.shape[-1]

    l = np.arange(lmax) + 1
    prefactor = (2. * l + 1.)

    cscat = (prefactor * (np.abs(al)**2 + np.abs(bl)**2)).sum(axis=-1)
    x_outer = x[..., -1]

    # general formula for both nonabsorbing and absorbing media.  From
    # Bohren and Gilra, eq. 11
    cext = np.real(np.conj(x_outer)/x_outer
                   * (prefactor * (al + bl)).sum(axis=-1))

    # see p. 122 and discussion in that section. The formula on p. 122
    # calculates the backscattering cross-section according to the traditional
    # definition, which includes a factor of 4*pi for historical reasons. We
    # jettison the factor of 4*pi to get values that correspond to the
    # differential scattering cross-section in the backscattering direction.
    alts = 2. * (np.arange(lmax) % 2) - 1
    cback = (np.abs((prefactor * alts * (al - bl)).sum(axis=-1))**2)/4.0/np.pi

    return cscat, cext, cback


def _asymmetry_parameter(al, bl):
    """Calculate the sum for the asymmetry parameter.

    See discussion in Bohren & Huffman p. 120. The output of this function
    omits the prefactor of ``4/(x^2 Q_sca)``.

    Parameters
    ----------
    al, bl : ndarray (complex), shape (..., nstop)
        Mie scattering coefficients.

    Returns
    -------
    ndarray, shape (...)
        Sum for the asymmetry parameter.
    """
    # axis -1 (last axis) is order axis
    lmax = al.shape[-1]
    l = np.arange(lmax) + 1
    selfterm = (l[:-1] * (l[:-1] + 2.) / (l[:-1] + 1.) *
                np.real(al[..., :-1] * np.conj(al[..., 1:]) +
                        bl[..., :-1] * np.conj(bl[..., 1:]))).sum(axis=-1)
    crossterm = ((2. * l + 1.)/(l * (l + 1)) *
                 np.real(al * np.conj(bl))).sum(axis=-1)
    return selfterm + crossterm


def _incident_power_factor(u):
    """Calculate F(u) = [1 + (u - 1) exp(u)]/u^2.

    F(u) accounts for the attenuation of the incident beam across a sphere in
    an absorbing medium. The incident power that crosses the illuminated
    hemisphere of the sphere is 2 F(u) times the incident intensity at the
    center of the sphere times the geometric cross section, where u = 2 Im(x)
    and x is the size parameter in the medium (see eq. 10 of Sudiarta and
    Chylek). F(u) goes to 1/2 as u goes to 0, the nonabsorbing limit.

    The closed form loses precision at small u because of cancellation, so for
    u < 1 we use the Taylor series
        F(u) = sum_{n=0}^inf (n + 1) u^n / (n + 2)!
    We follow the recommendation of Claude Opus 5.5 to truncate after 18 terms,
    so that the truncation error is below double-precision rounding.

    Parameters
    ----------
    u : float or array-like
        Twice the imaginary part of the size parameter.

    Returns
    -------
    ndarray
        F(u), with the shape of `u`.
    """
    u = np.asarray(u, dtype=float)
    n = np.arange(18)
    series = np.polynomial.polynomial.polyval(u, (n + 1) / factorial(n + 2))
    with np.errstate(invalid='ignore'):
        # calculation using the closed form. At u = 0 the closed form is 0/0.
        # We will discard this value in the following np.where, but need
        # np.errstate here to prevent 0/0 from raising a warning.
        closed = (1 + (u - 1) * np.exp(u)) / u**2
    return np.where(np.abs(u) < 1, series, closed)


def _cross_sections_complex_medium_fu(al, bl, cl, dl, m, x):
    """Calculate cross sections in an absorbing medium (Fu and Sun method).

    Calculates dimensionless scattering, extinction, and absorption cross
    sections for scatterers in an absorbing medium, using the method from Fu
    and Sun [1]_. This function does not handle multilayered particles.

    Parameters
    ----------
    al, bl : ndarray (complex), shape (..., nstop)
        Mie scattering coefficients.
    cl, dl : ndarray (complex), shape (..., nstop)
        Mie internal coefficients.
    m : ndarray, shape (..., 1)
        Complex relative refractive index (particle index divided by medium
        index), with a last axis of length 1.
    x : ndarray, shape (..., 1)
        Size parameter (k times radius), using the medium's complex wavenumber
        k, with a last axis of length 1.

    Returns
    -------
    cscat : ndarray, shape (...)
        Dimensionless scattering cross section (``|k|^2`` times the
        dimensional cross section).
    cext : ndarray, shape (...)
        Dimensionless extinction cross section.
    cabs : ndarray, shape (...)
        Dimensionless absorption cross section.

    Notes
    -----
    The cross sections are calculated from the internal and scattered fields at
    the particle surface, relative to the incident intensity averaged over the
    illuminated hemisphere. cscat is the scattered power crossing the particle
    surface. The inherent cross sections of Yang et al., Appl. Opt. 41(15):
    2740-2759 (2002), which are relative to the incident intensity at the
    center of the particle, are 2F times these, where F is calculated by
    `_incident_power_factor`. These cross sections describe the particle alone:
    cabs is the power absorbed by the particle itself, which is never negative.
    By contrast, `calc_cross_sections` describes the change that the particle
    makes in an absorbing medium: its cext and cabs are the extinction and
    absorption relative to the medium without the particle, and both can be
    negative.

    References
    ----------
    .. [1] Q. Fu and W. Sun, "Mie theory for light scattering by a spherical
       particle in an absorbing medium". Applied Optics, 40, 9 (2001).
    """
    # The efficiencies in Fu and Sun are sums of Im(... / k) for scattering
    # and Im(... / (m k)) for absorption, multiplied by
    # lambda / (2 pi a^2 Re(n_medium) F(2 Im(x))).  Multiplying the cross
    # sections by |k|^2 = k conj(k) makes the radius and wavelength cancel.
    # The last axis of m and x broadcasts against the order (l).
    lmax = al.shape[-1]
    l = np.arange(lmax) + 1
    prefactor = ((2*l + 1) * np.pi
                 / (x.real * _incident_power_factor(2*x.imag)))

    # calculate the scattering cross section, using the recurrence
    # xi'_l = xi_{l-1} - l xi_l/x (B&H eq. 4.88) for the derivative
    _, xi = mie_specfuncs.riccati_psi_xi(x, lmax)
    xideriv = xi[..., :-1] - l*xi[..., 1:]/x
    xi = xi[..., 1:]

    bn = (np.abs(al)**2 * xideriv * np.conj(xi) -
          np.abs(bl)**2 * xi * np.conj(xideriv)) * np.conj(x)
    cscat = np.sum(prefactor * bn.imag, axis=-1)

    # calculate the absorption cross section from the internal fields
    x_scatterer = m * x
    psi, _ = mie_specfuncs.riccati_psi_xi(x_scatterer, lmax)
    psideriv = psi[..., :-1] - l*psi[..., 1:]/x_scatterer
    psi = psi[..., 1:]

    an = (np.abs(cl)**2 * psi * np.conj(psideriv) -
          np.abs(dl)**2 * psideriv * np.conj(psi)) * np.conj(x) / m
    cabs = np.sum(prefactor * an.imag, axis=-1)

    return cscat, cscat + cabs, cabs


def _cross_sections_complex_medium_sudiarta(al, bl, x):
    """Calculate cross sections in an absorbing medium (Sudiarta and Chylek).

    Calculates dimensionless scattering, extinction, and absorption cross
    sections for scatterers in an absorbing medium using the method of Sudiarta
    and Chylek [1]_. Multilayered particles are handled when `al` and `bl` are
    calculated, so that this function needs only the size parameter of the
    outer layer.

    Parameters
    ----------
    al, bl : ndarray (complex), shape (..., nstop)
        Mie scattering coefficients.
    x : ndarray, shape (..., num_layers)
        Size parameter (k times outer radius) of each layer, innermost
        first, where k is the complex wavenumber in the medium.

    Returns
    -------
    cscat : ndarray, shape (...)
        Dimensionless scattering cross section (``|k|^2`` times the
        dimensional cross section).
    cext : ndarray, shape (...)
        Dimensionless extinction cross section.
    cabs : ndarray, shape (...)
        Dimensionless absorption cross section.

    Notes
    -----
    The cross sections are calculated from the power flowing through the
    particle surface, relative to the incident intensity averaged over the
    illuminated hemisphere (eq. 10 of Sudiarta and Chylek). They are the same
    quantities as those calculated by `_cross_sections_complex_medium_fu`; see
    Notes therein for how these quantities relate to the inherent cross
    sections of Yang et al. and to the extinction cross section returned by
    `calc_cross_sections`.

    References
    ----------
    .. [1] I. W. Sudiarta and P. Chylek, "Mie-scattering formalism for
       spherical particles embedded in an absorbing medium",
       J. Opt. Soc. Am. A, 18, 6 (2001).
    """
    # if multilayer, use size parameter of the outermost layer, keeping the
    # last axis to broadcast against the order (l)
    x = x[..., -1:]

    lmax = al.shape[-1]
    l = np.arange(lmax) + 1

    # The cross sections are pi/|k|^2 Re[sum(...) conj(k)]/I_denom, where
    # I_denom = Re(k) F(2 Im(x)) (eqs. 5, 8, and 10 of Sudiarta and Chylek).
    # Multiplying by |k|^2 makes the radius cancel from conj(k)/Re(k).
    prefactor = ((2*l + 1) * np.pi * np.conj(x)
                 / (x.real * _incident_power_factor(2*x.imag)))

    # derivatives from the recurrence psi'_l = psi_{l-1} - l psi_l/x
    # (B&H eq. 4.88), and the same for xi
    psi, xi = mie_specfuncs.riccati_psi_xi(x, lmax)
    xideriv = xi[..., :-1] - l*xi[..., 1:]/x
    psideriv = psi[..., :-1] - l*psi[..., 1:]/x
    xi = xi[..., 1:]
    psi = psi[..., 1:]

    # calculate the scattering cross section from eq 5 of Sudiarta and Chylek
    term1 = (-1j * np.abs(al)**2 *xideriv * np.conj(xi) +
              1j* np.abs(bl)**2 * xi * np.conj(xideriv))
    cscat = np.sum(prefactor * term1, axis=-1).real

    # calculate the extinction cross section from eq 8 of Sudiarta and Chylek
    term3 = (1j*np.conj(psi)*psideriv - 1j*psi*np.conj(psideriv) +
             1j*bl*np.conj(psideriv)*xi + 1j*np.conj(bl)*psi*np.conj(xideriv) -
             1j*al*np.conj(psi)*xideriv - 1j*np.conj(al)*psideriv*np.conj(xi))
    cext = np.sum(prefactor * term3, axis=-1).real

    # the absorption cross section (eq 7 of Sudiarta and Chylek) is the
    # difference between eqs 8 and 5
    cabs = cext - cscat

    return cscat, cext, cabs


# Angular functions

def _pis_and_taus(nstop, thetas):
    """Calculate the angular functions pi_n and tau_n by upward recurrence.

    Calculates pi_n and tau_n for n = 1, ..., nstop at an array of scattering
    angles. From B&H eq. 4.47, the recurrence for pi_n is

        pi_n = (2*n - 1)/(n - 1) mu pi_{n-1} - n/(n - 1) pi_{n-2}

    starting from pi_0 = 0 and pi_1 = 1, where mu = cos(theta), and

        tau_n = n mu pi_n - (n + 1) pi_{n-1}

    Parameters
    ----------
    nstop : int
        Maximum order. If an array is given, its largest value is used.
    thetas : array-like, shape ([angle_leading_dims], num_thetas)
        Scattering angles, in radians (see the notes on array dimensions in
        the module docstring).

    Returns
    -------
    pis : ndarray, shape [shape of thetas] + (nstop,)
        Angular functions pi_n for n = 1, ..., nstop.
    taus : ndarray, shape [shape of thetas] + (nstop,)
        Angular functions tau_n for n = 1, ..., nstop.

    Notes
    -----
    Upward recurrence should be stable. Bohren and Huffman say that the angular
    functions "appear to pose no particular computational problems--at least no
    one has complained about them in print" (p. 94).

    This function used to use scipy's ``legendre_p_all()`` with ``diff_n=1``
    to calculate the pi_n. But the recurrence relations are around 5x faster
    (even though they are not vectorized over order), possibly because
    ``legendre_p_all()`` is a general-purpose method that doesn't optimize for
    Mie calculations, as we do here.
    """
    # nstop may be passed as an array; use its largest value, as an integer
    nstop = int(np.max(nstop))

    thetas = _check_angles(thetas, "thetas")
    mu = np.cos(thetas)

    # put the order axis first, so that pis[n] (all angles for one order) is
    # contiguous in memory and each step writes a contiguous block. We move the
    # order axis to the last axis at the end.
    pis = np.empty((nstop + 1,) + thetas.shape)
    pis[0] = 0.0
    pis[1] = 1.0
    for n in range(2, nstop + 1):
        pis[n] = ((2*n - 1) * mu * pis[n-1] - n*pis[n-2]) / (n-1)

    # Now calculate tau_n. We set up an array of orders n = 1, ..., nstop. pis
    # has shape (nstop+1,) + thetas.shape, so n needs shape (nstop, 1, 1, ...),
    # with one trailing axis of length 1 per axis of thetas, to broadcast along
    # the order axis
    n = np.arange(1, nstop+1).reshape((-1,) + (1,)*thetas.ndim)
    taus = n * mu * pis[1:] - (n + 1) * pis[:-1]

    # move order axis to the end
    return np.moveaxis(pis[1:], 0, -1), np.moveaxis(taus, 0, -1)


def _amplitude_scattering_matrix(n_stop, prefactor, coeffs, thetas):
    """Calculate S1 and S2 from the Mie coefficients (B&H eq. 4.74).

    For fast vectorized calculations over thetas, this function uses
    matrix-vector products (``@`` operator in numpy) instead of ``np.sum()``.

    Parameters
    ----------
    n_stop : int
        Maximum order.
    prefactor : ndarray, shape (n_stop,)
        (2n+1)/(n(n+1)) for n = 1, ..., n_stop.
    coeffs : ndarray (complex), shape (2, ..., n_stop)
        Mie scattering coefficients a_n and b_n.
    thetas : array-like, shape ([angle_leading_dims], num_thetas)
        Scattering angles, in radians.

    Returns
    -------
    S1 : ndarray (complex), shape (..., num_thetas)
        Amplitude scattering matrix element S1.
    S2 : ndarray (complex), shape (..., num_thetas)
        Amplitude scattering matrix element S2.
    """
    pis, taus = _pis_and_taus(n_stop, thetas)
    a = prefactor * coeffs[0]
    b = prefactor * coeffs[1]

    def sum_over_order(funcs, c):
        # sum over n of (funcs_n c_n), calculated as a matrix-vector product.
        # funcs (pi_n or tau_n) is real, so we multiply it by the real and
        # imaginary parts of c separately, which avoids creating a complex
        # copy of funcs.  Adding an axis to c makes it a column vector; the
        # leading axes of c broadcast against the leading axes of funcs, so
        # the result has the same shape as
        # np.sum(funcs * c[..., np.newaxis, :], axis=-1)
        c = c[..., np.newaxis]
        return (funcs @ c.real)[..., 0] + 1j*(funcs @ c.imag)[..., 0]

    # Follows B&H eq. 4.74. Result should have shape (..., num_thetas).
    S1 = sum_over_order(pis, a) + sum_over_order(taus, b)
    S2 = sum_over_order(taus, a) + sum_over_order(pis, b)
    return S1, S2


def _amplitude_scattering_matrix_RG(prefactor, x, thetas):
    """Calculate S1 and S2 in the Rayleigh-Gans approximation.

    Parameters
    ----------
    prefactor : ndarray (complex), shape (..., 1)
        Prefactor of the amplitudes, ``-i (2/3) x^3 |m - 1|``.
    x : ndarray, shape (..., 1)
        Size parameter of a homogeneous sphere.
    thetas : ndarray, shape ([angle_leading_dims], num_thetas)
        Scattering angles, in radians.

    Returns
    -------
    S1 : ndarray (complex), shape (..., num_thetas)
        Amplitude scattering matrix element S1.
    S2 : ndarray (complex), shape (..., num_thetas)
        Amplitude scattering matrix element S2.

    Raises
    ------
    ValueError
        If the sphere is layered.
    """
    if x.shape[-1] > 1:
        raise ValueError("Rayleigh-Gans approximation cannot be used for "
                         "layered spheres")

    u = 2 * x * np.sin(thetas/2.)

    # for theta=0 the limit is 1*prefactor; the following will avoid a divide
    # by zero error by dividing everywhere that u!=0 and returning 1 where u=0
    p = np.divide(np.sin(u) - u*np.cos(u), u**3, out=np.ones_like(u),
                  where=u!=0)

    # result should have shape (..., num_angles)
    S1 = prefactor * 3 * p
    S2 = S1 * np.cos(thetas)
    return S1, S2
