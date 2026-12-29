# Copyright 2011-2013, Vinothan N. Manoharan, Thomas G. Dimiduk,
# Rebecca W. Perry, Jerome Fung, Ryan McGorty, and Anna Wang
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
"""Special functions for calculating Mie scattering coefficients.

The functions are needed for the computation of scattering coefficients in the
Lorenz-Mie scattering solution and related problems such as layered spheres.

Notes
-----
Forked from holopy on 16 Aug 2016; added python version of `lentz_dn1` and
changed ``log_der_1`` to `dn_1_down`, following the code in mieangfuncs.f90.
These changes implement the Lentz continued fraction algorithm.

These functions are not to be used for calculations at each field point.
Rather, they should be used once for the calculation of scattering
coefficients, which can then be used for field calculations.

References
----------
.. [1] D. W. Mackowski, R. A. Altenkirch, and M. P. Menguc, "Internal
   absorption cross sections in a stratified sphere," Applied Optics 29,
   1551-1559, (1990).
.. [2] W. Yang, "Improved recursive algorithm for light scattering by a
   multilayered sphere," Applied Optics 42, 1710-1720, (2003).

.. moduleauthor:: Jerome Fung <fung@physics.harvard.edu>
.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
"""
import numpy as np


# default tolerances
DEFAULT_EPS1 = 1e-3
DEFAULT_EPS2 = 1e-16


def riccati_psi_xi(x, nstop):
    """Calculate the Riccati-Bessel functions psi_n(x) and xi_n(x).

    Calculates the functions for n = 0, ..., nstop.  From Bohren & Huffman
    page 101,

        psi_n(x) = x j_n(x)
        xi_n(x) = x h1_n(x)

    Both functions satisfy the recurrence relation (B&H 4.11)

        f_{n-1}(x) + f_{n+1}(x) = (2n+1)/x f_n(x)

    For xi_n we use upward recurrence, which is stable for all n. For psi_n we
    use upward recurrence for ``n <= |x|`` and downward recurrence for
    ``n > |x|`` when x is real or nearly so. As Wiscombe and others have shown,
    upward recurrence for psi_n is stable at ``n <= |x|`` and unstable above.
    Upward recurrence is more accurate in the region where psi_n is
    oscillatory (``n <= |x|``) because downward recurrence loses accuracy near
    the zeros of the function there. When x has a substantial imaginary part
    (``|Im(x)| >= 1``, a threshold chosen empirically by Claude), we use
    downward recurrence for all orders. When ``|Im(x)|`` is large, upward
    recurrence becomes unstable, but downward recurrence is accurate because
    the zeros of psi_n lie on the real axis, and x is far enough away from the
    real axis that ``|psi_n|`` does not become small.

    Specifically, the downward recurrence is for the ratios r_n, where

        r_n = psi_n/psi_{n-1} = 1 / ((2n+1)/x - r_{n+1}),

    starting from

        r_{nstop+1} = 1/(D_{nstop+1}(x) + (nstop+1)/x),

    where D_n = psi_n'/psi_n is calculated from Lentz's continued fraction [3]_
    (see `lentz_dn1` and `riccati_ratios`). We recover psi_n using the
    relationship

        psi_{n-1} = -i / (xi_n - r_n xi_{n-1})

    which can be derived from the Wronskian (B&H eq. 4.60), the definition xi_n
    = psi_n - i chi_n, the recurrence relations for the Riccati-Bessel
    derivatives (below B&H eq. 4.88), and the definition of r_n. Other
    approaches (see SBESJY.F and scipy's ``riccati_jn``) recover psi_n using
    psi_0(x) = sin(x) but these approaches are not accurate near zeros of
    sin(x).

    For orders far above ``|x|``, ``|xi_n|`` can exceed the largest
    floating-point number (about 1.8e308). This can happen in a vectorized
    calculation, where nstop is set by the largest element of x. xi_n is then
    returned as inf or NaN (the recurrence gives inf - inf at the next order).
    Because ``|psi_n xi_n|`` is approximately ``|x|/(2n+1)`` at orders far
    above ``|x|``, ``|psi_n|`` is then below about 1e-308, and it is returned
    as zero.

    Parameters
    ----------
    x : float, complex, or array-like
        Argument. By convention, x is treated as at least 1D.  The order n is
        added as the last axis or, if the trailing axis is length 1 as for a
        layer axis of a homogeneous sphere, replaces it.
    nstop : int
        Highest order to calculate.

    Returns
    -------
    ndarray, shape (2, ..., nstop+1)
        Array containing psi_n(x) and xi_n(x).

    Notes
    -----
    This function used to use scipy's ``spherical_jn``/``spherical_yn``, which
    are vectorized over the parameter x. However, they calculate each order
    separately, even though all orders are calculated en route. They ended up
    being very inefficient for Mie calculations. scipy's
    ``riccati_jn``/``riccati_yn`` calculate all orders in one pass, but they
    are not vectorized over x. This function is vectorized over the inputs and
    calculates all orders (though note that there are loops over the order
    that cannot be vectorized because they come from three-term recurrence
    relations).

    For real x, psi_n is real and equal to the real part of xi_n, but the
    computed values do not satisfy these relations exactly: psi_n and xi_n come
    from different recurrences, and at small x, where ``|xi_n|`` is much larger
    than ``|psi_n|``, the real part of xi_n has a large error relative to
    psi_n. In addition, if x has a complex dtype, psi_n has a small imaginary
    part from rounding. These errors matter because the relation
    ``Re(a_n) = |a_n|^2`` for a nonabsorbing sphere (and likewise for b_n)
    holds only if psi_n is real and equal to the real part of xi_n. An error in
    either relation (that is, if psi_n is not purely real or psi_n doesn't
    equal the real part of xi_n) acts like absorption, and at small x, the
    absorption cross section that a small error causes is large compared to the
    scattering cross section, which scales as x^6. We therefore enforce both
    relations for real x.

    References
    ----------
    .. [1] C. F. Bohren and D. R. Huffman, Absorption and Scattering of Light
       by Small Particles (Wiley, 1983).
    .. [2] Wiscombe WJ "Mie Scattering Calculations: Advances in Technique
       and Fast, Vector-speed Computer Codes." NCAR Technical Note
       NCAR/TN-140+STR (1979)
    .. [3] W. J. Lentz, "Generating Bessel functions in Mie scattering
       calculations using continued fractions," Applied Optics 15(3), 668-671
       (1976).
    """
    x = np.atleast_1d(x)
    abs_x = np.abs(x)
    # dtype for psi_n and r_n which is real for real x and complex for complex
    # x (real arithmetic is faster and uses less memory)
    real_or_complex = np.result_type(x, float)

    # xi_n for n = 0, ..., nstop+1 by upward recurrence, starting from
    #     xi_0 = -i exp(ix)
    #     xi_1 = -exp(ix) (1 + i/x)
    # which follow from xi_n = x j_n + ix y_n and the first two orders of j_n
    # and y_n (top of p. 87)
    xi = np.empty(x.shape + (nstop + 2,), dtype=complex)
    xi[..., 0] = -1j * np.exp(1j*x)
    xi[..., 1] = -np.exp(1j*x) * (1 + 1j/x)
    # xi_n can overflow for orders far above |x| (see docstring)
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(1, nstop + 1):
            xi[..., n+1] = (2*n + 1)/x * xi[..., n] - xi[..., n-1]

    # psi_n for n = 0, ..., n_intermediate, where n_intermediate <= |x|, by
    # upward recurrence starting from
    #     psi_0 = sin(x)
    #     psi_1 = sin(x)/x - cos(x).
    # We choose maximum order from max value of x.  So in a vectorized
    # calculation, some calculations may overflow, but we will not use these
    # values in the end.  Note that for real x, psi is real.
    psi_up = np.zeros(x.shape + (nstop+1,), dtype=real_or_complex)
    psi_up[..., 0] = np.sin(x)
    if nstop >= 1:
        psi_up[..., 1] = np.sin(x)/x - np.cos(x)
    n_up = min(nstop, int(abs_x.max()))
    # ignore overflows when they happen (we will discard these anyway)
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(1, n_up):
            psi_up[..., n+1] = (2*n + 1)/x * psi_up[..., n] - psi_up[..., n-1]

    # r_n = psi_n/psi_{n-1} for n = 1, ..., nstop+1 by downward recurrence,
    # starting from r_{nstop+1} = 1/(D_{nstop+1} + (nstop+1)/x), with D_n from
    # Lentz's continued fraction (see docstring)
    r = np.empty(x.shape + (nstop + 2,), dtype=real_or_complex)
    r[..., nstop+1] = 1/(lentz_dn1(x, nstop + 1) + (nstop + 1)/x)
    for n in range(nstop, 0, -1):
        r[..., n] = 1/((2*n + 1)/x - r[..., n+1])

    # recover psi_n for n = 0, ..., nstop from the Wronskian-based relation.
    # Where xi_{n+1} is not finite, |psi_n| is below about 1e-308 (see
    # docstring), so we set it to zero.
    with np.errstate(invalid="ignore"):
        psi_down = -1j / (xi[..., 1:] - r[..., 1:] * xi[..., :-1])
    psi_down = np.where(np.isfinite(xi[..., 1:]), psi_down, 0)
    if not np.iscomplexobj(x):
        # discard imaginary part because psi(x) should be real for real x
        psi_down = psi_down.real

    # now combine the values from upward and downward recurrence, using upward
    # only when n <= |x| and x is real or nearly so (|Im(x)| < 1, a threshold
    # chosen empirically by Claude).
    n = np.arange(nstop + 1)
    use_up = ((n <= abs_x[..., np.newaxis])
              & (np.abs(x.imag)[..., np.newaxis] < 1))
    psi = np.where(use_up, psi_up, psi_down)

    # for real x, discard the imaginary part of psi_n
    xi = xi[..., :nstop+1]
    real_x = np.imag(x)[..., np.newaxis] == 0
    psi = np.where(real_x, psi.real, psi)
    # and set the real part of xi_n to psi_n (see docstring). We can't write
    # xi_real_x = psi_n + 1j*Im(xi_n) because that triggers a complex
    # multiplication, which will give nan where xi_n has overflowed.  Instead
    # we set the parts of xi_n separately.
    xi_real_x = psi.real + 0j
    xi_real_x.imag = xi.imag
    xi = np.where(real_x, xi_real_x, xi)

    result = np.array([psi, xi])

    # the order replaces a trailing axis of length 1 (such as the layer axis
    # for a homogeneous sphere).  We remove that axis only at the end, so that
    # all of the arithmetic above is done on arrays.  NumPy can round
    # arithmetic on scalars differently from arithmetic on arrays, and we want
    # the result for an element of x not to depend on whether it is part of an
    # array.
    if x.shape[-1] == 1:
        result = result[..., 0, :]

    return result


def lentz_dn1(z, n, eps1=DEFAULT_EPS1, eps2=DEFAULT_EPS2):
    """Calculate the logarithmic derivative D_n(z) by Lentz's method.

    Calculates the logarithmic derivative D_n(z) of the Riccati-Bessel function
    psi_n(z) for a single value of n using the Lentz (1976) continued fraction
    method [1]_. This function is used to seed the down-recursion algorithm in
    `dn_1_down`, which calculates the other logarithmic derivatives needed to
    calculate the Mie coefficients, and the downward recurrence for psi_n in
    `riccati_psi_xi`.

    Parameters
    ----------
    z : complex or array-like
        Argument of the logarithmic derivative.
    n : int
        Order of the logarithmic derivative.
    eps1 : float, optional
        Value of continued fraction numerator or denominator triggering
        ill-conditioning workaround. Recommend 1e-3.
    eps2 : float, optional
        Converge when additional products in continued fraction differ by less
        than eps2 from 1. Recommend 1e-16.

    Returns
    -------
    ndarray, shape of z
        Value of D_n(z).

    Notes
    -----
    Implements check/workaround for ill-conditioning described under "Algorithm
    Improvement" in Lentz (1976) [1]_; see also Wiscombe/NCAR Mie report [2]_.
    Function is vectorized across z (uses array operations to handle multiple
    values of z in parallel) but still requires a loop to test for convergence.
    Elements that have converged are frozen (multiplied by exactly 1) while the
    others continue to iterate, so that the result for each element does not
    depend on the others.

    References
    ----------
    .. [1] W. J. Lentz, "Generating Bessel functions in Mie scattering
       calculations using continued fractions," Applied Optics 15(3), 668-671
       (1976).
    .. [2] W. Wiscombe, "Mie Scattering Calculations: Advances in Technique and
       Fast, Vector-speed Computer Codes," University Corporation for
       Atmospheric Research. https://doi.org/10.5065/D6ZP4414 (Original work
       published 1979)
    """
    z = np.atleast_1d(z)

    def a_i(i):
        # elements of continued fraction expansion
        # Note: Wiscombe uses a different value for a_1 than the one given by
        # this formula, but Lentz uses the same formula for all a_i
        return (-1.)**(i + 1) * 2. * (n + i - 0.5) / z

    # calculate numerator and denominator and a_2
    numerator = a_i(2) + 1. / a_i(1)
    denominator = a_i(2)
    product = a_i(1) * numerator / denominator
    ratio = product.copy()
    # elements that have not yet converged
    active = np.abs(product - 1) > eps2
    i = 3

    while active.any():
        ai = a_i(i)
        numerator = ai + 1. / numerator
        denominator = ai + 1. / denominator
        ill_conditioned = (np.minimum(np.abs(numerator), np.abs(denominator))
                           < eps1 * np.abs(ai))
        if (ill_conditioned & active).any():
            # ill conditioning: combine two terms, as in Lentz (1976)
            xi1 = 1. + a_i(i + 1) * numerator
            xi2 = 1. + a_i(i + 1) * denominator
            ratio = np.where(active, ratio * xi1 / xi2, ratio)
            numerator = a_i(i + 2) + numerator / xi1
            denominator = a_i(i + 2) + denominator / xi2
            i += 2
        product = np.where(active, numerator / denominator, 1)
        ratio = ratio * product
        active = active & (np.abs(product - 1) > eps2)
        i += 1

    return ratio - n / z


def dn_1_down(z, nmx, nstop, start_val):
    """Calculate D_n(z) for n = 0, ..., nstop by downward recurrence.

    Calculates the logarithmic derivative D_n(z) of the Riccati-Bessel function
    psi_n(z) as in BHMIE [1]_. The recurrence is

                      n           1
        D_{n-1}(z) = ---  -  -----------
                      z       D_n + n/z

    (B&H eq. 4.89)

    Parameters
    ----------
    z : float, complex, or array-like
        Argument of the logarithmic derivative.
    nmx : int
        Order from which downward recursion begins (nmx >= nstop).
    nstop : int
        Maximum order returned.
    start_val : array-like, shape of z
        Value of D_nmx(z), from which recursion begins.

    Returns
    -------
    ndarray, shape [shape of z] + (nstop+1,)
        Values of D_n(z) for n = 0, ..., nstop.

    Notes
    -----
    Downward recurrence for D_n is stable, unlike upward recurrence [1]_.
    Function is vectorized across z but requires a loop over n.  D_n(z) is real
    for real z.

    References
    ----------
    .. [1] C. F. Bohren and D. R. Huffman, Absorption and Scattering of Light
       by Small Particles (Wiley, 1983).
    """
    z = np.array(z)
    start_val = np.atleast_1d(start_val)
    # D_n is real for real z
    real_or_complex = np.result_type(z, start_val, float)
    # since dn will be full at the end, start empty to save some time
    dn = np.empty(start_val.shape + (nmx+1,), dtype=real_or_complex)
    dn[..., nmx] = start_val

    # pre-calculate 1/z to save a little time in the downward recurrence loop
    one_over_z = 1/z
    for n in range(nmx, 0, -1):
        n_over_z = n * one_over_z
        dn[..., n-1] = n_over_z - 1.0/(dn[..., n] + n_over_z)
    return dn[..., 0:nstop+1]


def riccati_ratios(z, nstop, eps1=DEFAULT_EPS1, eps2=DEFAULT_EPS2):
    """Calculate ratios of successive Riccati-Bessel functions.

    Calculates the ratios psi_{n+1}(z)/psi_n(z) and xi_{n+1}(z)/xi_n(z) for
    n = 0, ..., nstop. We calculate the ratio for psi_n from the logarithmic
    derivative D_n(z) = psi_n'(z)/psi_n(z), which we calculate by downward
    recurrence (`dn_1_down`), seeded by `lentz_dn1`. From the definition of D_n
    and the relation psi_n'(z) = psi_{n-1}(z) - n psi_n(z)/z, which follows
    from the recurrence and derivative relations (B&H eqs. 4.11 and 4.12),
    D_n(z) = psi_{n-1}(z)/psi_n(z) - n/z, so that

        psi_{n+1}(z)/psi_n(z) = 1/(D_{n+1}(z) + (n+1)/z).

    This is the identity A_n = r_n - n/z of Du [1]_ (page 1952, below eq. 6),
    with A_n = D_n and r_n = psi_{n-1}/psi_n. We calculate the ratio for xi_n
    by upward recurrence, which follows from the recurrence relation (B&H eq.
    4.11)

        xi_{n+1}(z)/xi_n(z) = (2n+1)/z - xi_{n-1}(z)/xi_n(z),

    starting from xi_1(z)/xi_0(z) = 1/z - i, since xi_0(z) = -i exp(iz) and
    xi_1(z) = -i exp(iz)/z - exp(iz).

    Parameters
    ----------
    z : complex or array-like
        Argument of the Riccati-Bessel functions, converted to complex.
    nstop : int
        Maximum order.
    eps1 : float, optional
        Underflow criterion for Lentz continued fraction for D_n.
    eps2 : float, optional
        Convergence criterion for Lentz continued fraction for D_n.

    Returns
    -------
    psi_ratio : ndarray (complex), shape [shape of z] + (nstop+1,)
        Values of psi_{n+1}(z)/psi_n(z) for n = 0, ..., nstop.
    xi_ratio : ndarray (complex), shape [shape of z] + (nstop+1,)
        Values of xi_{n+1}(z)/xi_n(z) for n = 0, ..., nstop.

    Notes
    -----
    Ratios of Riccati-Bessel functions are used in many Mie algorithms,
    including those of Du [1]_, Cachorro and Salcedo [2]_, and Yang [3]_.

    Our ratio psi_{n+1}/psi_n is the reciprocal of Du's r_{n+1} =
    psi_n/psi_{n+1}. We calculate it from D_n, which we calculate by downward
    recurrence. Cachorro and Salcedo also use downward recurrence for this
    ratio, whereas Du chooses between upward and downward recurrence by
    estimating the number of significant digits lost.

    We calculate xi_{n+1}/xi_n by upward recurrence. Cachorro and Salcedo
    instead calculate xi_n itself by upward recurrence, but at high orders xi_n
    grows as ``(2n-1)!!/|z|^n`` and can overflow, whereas the ratio grows only
    as ``(2n+1)/|z|``. For real z, upward recurrence for xi_n is stable
    (Wiscombe [4]_, as cited by Du [1]_). Mackowski, Altenkirch, and Menguc
    [5]_ report that upward recurrence for D_n^3, which is equivalent to our
    recurrence for xi_{n+1}/xi_n, can become unstable "for relatively small
    Im(z)". We find no instability for Im z >= 0: compared to the mpmath
    reference implementation, the relative error in xi_{n+1}/xi_n is below
    3e-15 for ``|z|`` up to 1000 and Im z up to 300 (as checked by Claude), and
    the extinction and scattering efficiencies of large nonabsorbing layered
    spheres (x up to 1000), which Yang uses as a test of D_n^3, agree to about
    1e-13. For Im z < 0, the relative error grows as about
    ``eps exp(2|Im z|)``, where eps is the machine precision: about 1e-12 at
    Im z = -5 and 1e-8 at Im z = -10. In pymie, z is the vacuum wavenumber
    times the complex index times a radius, so Im z >= 0 for any material
    without gain.

    Neither recurrence involves a difference of nearly equal terms, so both
    ratios are accurate to near machine precision, including at small ``|z|``.
    Calculating the ratios from the logarithmic derivatives as (n+1)/z -
    D_n(z) would lose precision at small ``|z|``, because D_n(z) is close to
    (n+1)/z for psi_n and to -n/z for xi_n.

    References
    ----------
    .. [1] H. Du, "Mie-scattering calculation," Applied Optics 43, 1951-1956
       (2004).
    .. [2] V. E. Cachorro and L. L. Salcedo, "New improvements for Mie
       scattering calculations," J. Electromagn. Waves Appl. 5, 913-926
       (1991).
    .. [3] W. Yang, "Improved recursive algorithm for light scattering by a
       multilayered sphere," Applied Optics 42, 1710-1720 (2003).
    .. [4] W. J. Wiscombe, "Mie scattering calculations: advances in
       technique and fast, vector-speed computer codes," NCAR Technical Note
       NCAR/TN-140+STR (1979, revised 1996).
    .. [5] D. W. Mackowski, R. A. Altenkirch, and M. P. Menguc, "Internal
       absorption cross sections in a stratified sphere," Applied Optics 29,
       1551-1559 (1990).
    """
    z = np.atleast_1d(z).astype(complex)

    # D_n for n = 0, ..., nstop+1
    dn = dn_1_down(z, nstop + 2, nstop + 1,
                   lentz_dn1(z, nstop + 2, eps1, eps2))
    # (n+1)/z for n = 0, ..., nstop, with an order axis
    n_plus_1_over_z = np.arange(1, nstop + 2) / z[..., np.newaxis]
    psi_ratio = 1/(dn[..., 1:] + n_plus_1_over_z)

    xi_ratio = np.empty(z.shape + (nstop+1,), dtype=complex)
    xi_ratio[..., 0] = 1/z - 1j
    for n in range(1, nstop+1):
        xi_ratio[..., n] = (2*n + 1)/z - 1/xi_ratio[..., n-1]

    return psi_ratio, xi_ratio


def log_der_13(z, nstop, eps1=DEFAULT_EPS1, eps2=DEFAULT_EPS2):
    """Calculate the logarithmic derivatives D_n^1(z) and D_n^3(z).

    Calculates the logarithmic derivatives of the Riccati-Bessel functions
    psi_n(z) and xi_n(z) for n = 0, ..., nstop. We calculate both D_n^1 and
    D_n^3 from ratios of Riccati-Bessel functions. From the definition of the
    logarithmic derivative, D_n(z) = f_n'(z)/f_n(z), where f_n is psi_n or
    xi_n, and the relation f_n'(z) = (n+1) f_n(z)/z - f_{n+1}(z), which follows
    from the recurrence and derivative relations (B&H eqs. 4.11 and 4.12),

        D_n(z) = (n+1)/z - f_{n+1}(z)/f_n(z),

    where the ratios are calculated by `riccati_ratios`. See the docstring of
    that function for comments on stability.

    Parameters
    ----------
    z : complex or array-like
        Argument of the logarithmic derivatives, converted to complex.
    nstop : int
        Maximum order.
    eps1 : float, optional
        Underflow criterion for Lentz continued fraction for D_n^1.
    eps2 : float, optional
        Convergence criterion for Lentz continued fraction for D_n^1.

    Returns
    -------
    dn1 : ndarray (complex), shape [shape of z] + (nstop+1,)
        Values of D_n^1(z) for n = 0, ..., nstop.
    dn3 : ndarray (complex), shape [shape of z] + (nstop+1,)
        Values of D_n^3(z) for n = 0, ..., nstop.

    Notes
    -----
    Riccati-Bessel conventions follow Bohren & Huffman.  Function is vectorized
    across z but requires loops over order.

    Im z should not be less than about -5 (see `riccati_ratios`).

    Yang [1]_ (eqs. 31 and 32) calculates D_n^3 from the running product for
    psi_n xi_n of Mackowski, Altenkirch, and Menguc [2]_ (eqs. 63 and 64). We
    do not use it, because the factors in that product, such as n/z -
    D_{n-1}^1(z) = psi_n(z)/psi_{n-1}(z), are differences of nearly equal terms
    at small ``|z|`` and near zeros of psi_n, so that D_n^3 loses precision
    there. Compared to the mpmath reference implementation, the relative error
    in D_n^3 from the running product is up to about 7e-11 at z = 0.007 and
    1e-11 at z = 1000, which limits the precision of multilayer scattering
    coefficients at small x and of internal coefficients at large x.

    This function is used to calculate the internal-field coefficients of
    homogeneous spheres (`mie._internal_coeffs`), which are needed only for
    calculations in an absorbing medium. Scattering coefficients of homogeneous
    spheres, in absorbing or nonabsorbing media, need only D_n^1, which
    `mie._scatcoeffs` calculates from `lentz_dn1` and `dn_1_down`. For
    multilayer spheres, `mie._multilayer_h` calculates the logarithmic
    derivatives from `riccati_ratios` directly, because it also needs the
    ratios.

    References
    ----------
    .. [1] W. Yang, "Improved recursive algorithm for light scattering by a
       multilayered sphere," Applied Optics 42, 1710-1720 (2003).
    .. [2] D. W. Mackowski, R. A. Altenkirch, M.P. Menguc, "Internal
       absorption cross sections in a stratified sphere," Applied Optics,
       29(10):1551-1559 (1990).
    """
    z = np.atleast_1d(z).astype(complex)
    psi_ratio, xi_ratio = riccati_ratios(z, nstop, eps1, eps2)
    n_plus_1_over_z = np.arange(1, nstop + 2) / z[..., np.newaxis]
    return n_plus_1_over_z - psi_ratio, n_plus_1_over_z - xi_ratio


def Qratio(z1, z2, nstop, ratios1, ratios2):
    """Calculate the ratio Q_n^l of Riccati-Bessel functions.

    Calculates Q_n^l, defined in eq. 23 of [1]_, by upward recurrence.

    Parameters
    ----------
    z1 : ndarray (complex), shape (..., num_layers)
        Index of layer l (m_l) times size parameter of layer l-1 (x_{l-1}).
    z2 : ndarray (complex), shape (..., num_layers)
        Index of layer l (m_l) times size parameter of layer l (x_l).
    nstop : int
        Maximum order.
    ratios1, ratios2 : tuple of ndarray
        Ratios psi_{n+1}/psi_n and xi_{n+1}/xi_n at z1 and z2, as returned by
        `riccati_ratios`, each with shape (..., num_layers, nstop+1).

    Returns
    -------
    ndarray (complex), shape (..., num_layers, nstop+1)
        Q_n^l for n = 0, ..., nstop.

    Notes
    -----
    Q_n^l is the ratio of psi_n/xi_n at the inner boundary of layer l to
    psi_n/xi_n at its outer boundary:

        Q_n^l = [psi_n(z1)/xi_n(z1)] / [psi_n(z2)/xi_n(z2)].

    It is used only in calculating the scattering coefficients of multilayer
    spheres (`mie._multilayer_h`), through H_n^a and H_n^b (Yang eqs. 24 and
    25). As Yang notes, calculating Q_n^l by recurrence, rather than from
    psi_n and xi_n themselves, avoids "the numerical difficulties in earlier
    methods that were due to the subtraction of nearly equal terms, leaving a
    small residual."

    Like Yang, we calculate Q_n^l by upward recurrence, but we write both the
    factor Q_n^l/Q_{n-1}^l and the starting value Q_0^l in terms of the ratios
    returned by `riccati_ratios`. From the definition of Q_n^l,

        Q_n^l/Q_{n-1}^l = [psi_n/psi_{n-1}](z1) [xi_n/xi_{n-1}](z2)
                        / ([psi_n/psi_{n-1}](z2) [xi_n/xi_{n-1}](z1)).

    Because this factor does not depend on Q, the recurrence is a running
    product, which we calculate with ``np.cumprod``. Yang eq. 33 instead writes
    the factor in terms of D_n^1 and D_n^3, using xi_{n-1}/xi_n = D_n^3 + n/z.
    This sum loses precision at small ``|z|``, where D_n^3 is close to -n/z.

    For Q_0^l, we use psi_0 = sin z, psi_1 = sin(z)/z - cos z, xi_0 = -i
    exp(iz), and xi_1 = (1/z - i) xi_0, so that

        xi_1/xi_0 - psi_1/psi_0 = (1/z - i) - (1/z - cot z)
                                = cot z - i
                                = exp(-iz)/sin z.

    Then

        psi_0/xi_0 = i sin(z) exp(-iz)
                   = i exp(-2iz) / (xi_1/xi_0 - psi_1/psi_0),

    and

        Q_0^l = exp[-2i(z1 - z2)] [xi_1/xi_0 - psi_1/psi_0](z2)
                / [xi_1/xi_0 - psi_1/psi_0](z1).

    With z = a + ib and b >= 0, the differences do not lose precision, because
    ``|exp(-iz)/sin z| = exp(b)/|sin z| >= exp(b)/cosh b >= 1``. Yang eq. 34 is
    equivalent but loses precision when z1 or z2 is real and near a multiple
    of pi, where sin z vanishes. There, psi_1/psi_0 is large and has a
    relative error of about eps/delta, where delta is the distance to the
    multiple of pi. Calculating Q_0^l from the same ratio makes this error
    cancel in Q_1^l = Q_0^l (Q_1^l/Q_0^l).

    References
    ----------
    .. [1] W. Yang, "Improved recursive algorithm for light scattering by a
       multilayered sphere," Applied Optics 42, 1710-1720, (2003).
    """
    psi_ratio1, xi_ratio1 = ratios1
    psi_ratio2, xi_ratio2 = ratios2

    # Q_0^l from the ratios at order 0 (see Notes)
    q0 = (np.exp(-2j*(z1 - z2))
          * (xi_ratio2[..., 0] - psi_ratio2[..., 0])
          / (xi_ratio1[..., 0] - psi_ratio1[..., 0]))

    # ratios Q_n^l/Q_{n-1}^l for n = 1, ..., nstop (see Notes), from the
    # ratios of Riccati-Bessel functions for orders n-1 = 0, ..., nstop-1;
    # result has shape (..., num_layers, nstop)
    ratio = (psi_ratio1[..., :-1] * xi_ratio2[..., :-1]
             / (psi_ratio2[..., :-1] * xi_ratio1[..., :-1]))

    # vectorized upward recurrence using np.cumprod. Add order axis to q0,
    # giving shape (..., num_layers, 1)
    q0 = q0[..., np.newaxis]
    return np.concatenate((q0, q0 * np.cumprod(ratio, axis=-1)), axis=-1)


def R_psi(z1, z2, nstop, dn1_z1, dn1_z2):
    """Calculate the ratio psi_n(z1)/psi_n(z2) by upward recurrence.

    Calculates the ratio of Riccati-Bessel functions for n = 0, ..., nstop by
    upward recurrence (Mackowski eqs. 65 and 66) [1]_.

    Parameters
    ----------
    z1, z2 : complex or ndarray (complex)
        Arguments of the Riccati-Bessel functions.
    nstop : int
        Maximum order.
    dn1_z1, dn1_z2 : ndarray
        Logarithmic derivatives D_n^1 at z1 and z2 (each an ndarray, not a
        tuple), as returned by `dn_1_down` or the first element returned by
        `log_der_13`, each with shape [shape of z] + (nstop+1,).

    Returns
    -------
    ndarray (complex), shape [shape of z] + (nstop+1,)
        Ratio psi_n(z1)/psi_n(z2) for n = 0, ..., nstop.

    Notes
    -----
    Because psi_n/psi_{n-1} = 1/(D_n^1 + n/z), each ratio is the previous one
    times a factor that does not depend on the ratio. The recurrence is thus a
    running product, which we calculate with np.cumprod rather than a loop over
    order.

    Mackowski starts the recurrence from psi_0(z1)/psi_0(z2) = sin(z1)/sin(z2).
    Near a multiple of pi, where sin z vanishes, psi_1/psi_0 = 1/(D_1^1 + 1/z)
    is large and has a relative error of about eps/delta, where delta is the
    distance to the multiple of pi. This error cancels in psi_1(z1)/psi_1(z2)
    only if psi_0 is calculated from the same ratio. As in `Qratio`, we use
    xi_1/xi_0 = 1/z - i and

        xi_1/xi_0 - psi_1/psi_0 = cot z - i = exp(-iz)/sin z

    to write

        psi_0 = sin z = exp(-iz) / (1/z - i - psi_1/psi_0).

    For Im z < 0 (a particle with gain), cot z approaches i, so the
    denominator loses precision. There we use instead cot z + i = exp(iz)/sin
    z, which gives

        psi_0 = sin z = exp(iz) / (1/z + i - psi_1/psi_0).

    With s = 1 for Im z >= 0 and s = -1 for Im z < 0, both forms are

        psi_0 = exp(-isz) / (1/z - is - psi_1/psi_0),

    and the denominator does not lose precision, because its magnitude is
    ``exp(|Im z|)/|sin z| >= exp(|Im z|)/cosh(Im z) >= 1`` (see `Qratio`). Then

        psi_0(z1)/psi_0(z2) = exp[-i(s1 z1 - s2 z2)]
                              [1/z2 - i s2 - psi_1/psi_0(z2)]
                              / [1/z1 - i s1 - psi_1/psi_0(z1)].

    This function is used only to calculate the internal-field coefficients
    of homogeneous spheres (`mie._internal_coeffs`).

    References
    ----------
    .. [1] D. W. Mackowski, R. A. Altenkirch, and M. P. Menguc, "Internal
       absorption cross sections in a stratified sphere," Applied Optics
       29(10), 1551-1559 (1990).
    """
    # psi_0(z1)/psi_0(z2) from the ratios psi_1/psi_0 (see Notes), with s =
    # 1 for Im z >= 0 and s = -1 for Im z < 0, and with an order axis added
    psi_ratio_z1 = 1/(dn1_z1[..., 1] + 1/z1)
    psi_ratio_z2 = 1/(dn1_z2[..., 1] + 1/z2)
    s1 = np.where(z1.imag < 0, -1, 1)
    s2 = np.where(z2.imag < 0, -1, 1)
    ratio_0 = (np.exp(-1j*(s1*z1 - s2*z2))
               * (1/z2 - 1j*s2 - psi_ratio_z2)
               / (1/z1 - 1j*s1 - psi_ratio_z1))[..., np.newaxis]

    # calculate the factors by which the ratio changes from order n-1 to
    # order n, for n = 1, ..., nstop. Need to add order axis to z1, z2 for
    # broadcasting
    n_over_z1 = np.arange(1, nstop+1) / z1[..., np.newaxis]
    n_over_z2 = np.arange(1, nstop+1) / z2[..., np.newaxis]
    prod = (dn1_z2[..., 1:] + n_over_z2) / (dn1_z1[..., 1:] + n_over_z1)
    output_vec = np.concatenate((ratio_0, ratio_0 * np.cumprod(prod, axis=-1)),
                                axis=-1)

    return output_vec
