# Copyright 2016, Vinothan N. Manoharan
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
"""
Tests vectorization behavior of the mie module

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
"""

from .. import Quantity, index_ratio, size_parameter, np, mie
from .. import mie_specfuncs
from numpy.testing import assert_allclose, assert_equal
import pytest

def mx(num_wavelen, num_layer, start_wavelen=400, end_wavelen=800,
       start_radius = 100, end_radius = 1000,
       start_n_particle = 1.33+0j, end_n_particle = 1.59+0j,
       n_matrix = 1.0, return_all=False):
    """Convenience function to set up various combinations of wavelength and
    layer inputs to test functions.

    """
    if num_layer > 1:
        radius = Quantity(np.linspace(start_radius, end_radius, num_layer),
                          'nm')
        n_particle = np.linspace(start_n_particle, end_n_particle, num_layer)
        n_particle = n_particle[np.newaxis, :]
    else:
        radius = Quantity(start_radius, 'nm')
        n_particle = np.atleast_1d(start_n_particle)[np.newaxis, :]
    if num_wavelen > 1:
        wavelen = Quantity(np.linspace(start_wavelen, end_wavelen, num_wavelen),
                           'nm')
        # let index be the same at all wavelengths
        n_particle = np.ones((num_wavelen, num_layer))*n_particle
    else:
        wavelen = Quantity(start_wavelen, 'nm')

    m = index_ratio(n_particle, n_matrix)
    x = size_parameter(wavelen, n_matrix, radius)

    if return_all:
        return m, x, wavelen, radius, n_particle, n_matrix
    else:
        return m, x


def calc_coeffs(m, x):
    """Utility function to calculate scattering coefficients"""
    nstop = mie._nstop(x.max())
    coeffs = mie._scatcoeffs(m, x, nstop)

    return nstop, coeffs


def test_parameter_shapes():
    """Test to make sure vectorized size_parameter() and index_ratio() have the
    right shapes"""

    num_wavelen = 8
    num_layer = 3
    wavelen = Quantity(np.linspace(400, 800, num_wavelen), 'nm')
    radius = Quantity(np.linspace(0.85, 1.0, num_layer), 'um')
    n_matrix = 1.00
    # let index be the same at all wavelengths, but different at each layer
    n_particle = np.linspace(1.33, 1.59, num_layer)
    n_particle = np.repeat(np.array([n_particle]), num_wavelen, axis=0)
    n_particle = n_particle

    # scalar index, scalar wavelen, scalar radius.  m and x should have shape
    # [1,1]
    m = index_ratio(1, 1)
    assert m.shape == (1,1)
    x = size_parameter(wavelen[0], n_matrix, radius[0])
    assert x.shape == (1,1)

    # multiple wavelengths, multiple layers. m and x should have shape
    # [num_wavelen, num_layer].
    expected_shape = (num_wavelen, num_layer)
    # The following should be true by construction of n_particle, but we test
    # anyway to make sure that index_ratio() doesn't change shape
    m = index_ratio(n_particle, n_matrix)
    assert m.shape == expected_shape
    # x should have shape [num_wavelen, num_layer]
    x = size_parameter(wavelen, n_matrix, radius)
    assert x.shape == expected_shape

    # one wavelength, multiple layers; particle index specified as 1D array and
    # matrix index as scalar. m and x should have shape [1, num_layer]
    wavelen = Quantity(400, 'nm')
    num_layer = 6
    radius = Quantity(np.linspace(0.85, 1.0, num_layer), 'um')
    n_particle = np.linspace(1.33, 1.59, num_layer)
    m = index_ratio(n_particle, n_matrix)
    assert m.shape == (1, num_layer)
    x = size_parameter(wavelen, n_matrix, radius)
    assert x.shape == (1, num_layer)

    # one wavelength, multiple layers; particle index specified as 2D array
    # with shape [1, num_layers], matrix is scalar. m and x: [1, num_layer]
    wavelen = Quantity(400, 'nm')
    num_layer = 6
    radius = Quantity(np.linspace(0.85, 1.0, num_layer), 'um')
    n_particle = np.linspace(1.33, 1.59, num_layer)[np.newaxis,:]
    m = index_ratio(n_particle, n_matrix)
    assert m.shape == (1, num_layer)
    x = size_parameter(wavelen, n_matrix, radius)
    assert x.shape == (1, num_layer)

    # multiple wavelengths, one layer; index specified as a 2D array with shape
    # [num_wavelen, 1].  Should return a 2D index ratio and 2D size parameter
    num_wavelen = 8
    wavelen = Quantity(np.linspace(400, 800, num_wavelen), 'nm')
    radius = Quantity(0.85, 'um')
    n_particle = np.linspace(1.33, 1.59, num_wavelen)[:,np.newaxis]
    m = index_ratio(n_particle, n_matrix)
    assert m.shape == (num_wavelen, 1)
    x = size_parameter(wavelen, n_matrix, radius)
    assert x.shape == (num_wavelen, 1)


# all functions in this class are tested for various combinations of
# wavelengths and layers
@pytest.mark.parametrize("num_wavelen,num_layer",
                         [(1, 1), (10, 1), (1, 5), (10, 5)])
class TestVectorizedSpecialFuncs():
    """Tests that simplifying/removing loops from Mie special functions
    produces same results as using loops.  Special functions and corresponding
    tests of vectorization are as follows:

    riccati_psi_xi() :
        tested implicitly in `test_vectorized_scatcoeffs()`; behavior at
        orders far above |x| tested by `test_riccati_psi_xi_high_orders()`
    lentz_dn1() :
        tested by `test_lentz_dn1()`
    dn_1_down() :
        tested by `test_dn_1_down()`
    log_der_13() :
        not tested explicitly but tested implicitly in `test_Qratio()` and in
        testing of the multilayer scattering coefficients and internal
        scattering coefficients in `TestVectorizedUserFunctions`
    Qratio() :
        tested by `test_Qratio()`
    R_psi() :
        tested by `test_R_psi()`

    """
    mxargs = {"start_wavelen": 400,
              "end_wavelen": 800,
              "start_radius": 100,
              "end_radius": 1000,
              "start_n_particle": 1.59 + 0.001j,
              "end_n_particle": 1.33 + 0.005j,
              "n_matrix": 1.00}

    # vectorizing functions may lead to small differences from loops, due to
    # floating point precision. We set 10^-14 as a relative tolerance for
    # differences, given that floating point errors tend to accumulate with
    # multiple operations.
    rtol = 1e-14

    def test_lentz_dn1(self, num_wavelen, num_layer):
        """Test whether Lentz continued fraction approximation for nth order
        logarithmic derivative parallelizes properly with both wavelengths and
        layers

        """
        m, x = mx(num_wavelen=num_wavelen, num_layer=num_layer, **self.mxargs)

        # quick check on shapes
        if np.isscalar(m):
            assert (num_wavelen, num_layer) == (1, 1)
        else:
            assert m.shape == (num_wavelen, num_layer)
        if np.isscalar(x):
            assert (num_wavelen, num_layer) == (1, 1)
        else:
            assert x.shape == (num_wavelen, num_layer)

        # vectorized computation
        nstop = mie._nstop(np.array(x).max())
        n = nstop + 1
        z = m * x
        lentz_vec = mie_specfuncs.lentz_dn1(z, n)

        # looped computation
        lentz = np.zeros((num_wavelen, num_layer), dtype=complex)
        for i in range(num_wavelen):
            for j in range(num_layer):
                z = np.atleast_2d(m)[i, j] * np.atleast_2d(x)[i, j]
                lentz[i, j] = mie_specfuncs.lentz_dn1(z, n).item()

        # vectorized and loop results should be exactly the same because the
        # iteration count should be determined individually for each z, even in
        # the vectorized version
        assert_equal(lentz_vec, lentz)

        # check result against Lentz (1976) equation 9, which gives the ratio
        # of Bessel functions of order nu = 9.5 at x = 1.  Converting nu to n
        # gives n = 9, and then noting that A_n = -n/z + ratio of Bessel
        # functions, we add n/z to the result:
        expected_ratio = 18.95228198
        assert_allclose(mie_specfuncs.lentz_dn1(1.0, 9) + 9, expected_ratio)

    def test_dn_1_down(self, num_wavelen, num_layer):
        """Tests that down-recurrence for logarithmic derivatives can be
        vectorized over wavelengths and layers.

        """
        m, x = mx(num_wavelen=num_wavelen, num_layer=num_layer, **self.mxargs)
        nstop = mie._nstop(np.array(x).max())
        nmx = nstop + 1

        z = m * x
        start_val = mie_specfuncs.lentz_dn1(z, nmx)

        # loop version of dn_1_down
        dn = np.zeros(start_val.shape + (nmx+1,), dtype=complex)
        dn[..., nmx] = start_val
        for i in np.arange(nmx-1, -1, -1):
            dn[..., i] = (i+1.)/z - 1.0/(dn[..., i+1] + (i+1.)/z)
        dn = dn[..., 0:nstop+1]

        # vectorized version
        dn_vec = mie_specfuncs.dn_1_down(z, nmx, nstop, start_val)

        # currently these differ at the 10^-15 level for some
        # elements. The following test should pass:
        assert_allclose(dn_vec, dn, rtol=self.rtol)

    def test_Qratio(self, num_wavelen, num_layer):
        """Tests that vectorized version of Qratio (without loop for up
        recursion) works the same as loop version.  This test runs some of the
        same code that is used to calculate the scattering coefficients for
        multilayer particles.

        """
        def Qratio_loop(z1, z2, nstop, dns1, dns2):
            # non-vectorized (loop-based) version of Qratio calculation, from
            # previous version of pymie
            d1z1 = dns1[0]
            d3z1 = dns1[1]
            d1z2 = dns2[0]
            d3z2 = dns2[1]

            # initialize according to Yang eqn. 34
            a1 = np.real(z1)
            a2 = np.real(z2)
            b1 = np.imag(z1)
            b2 = np.imag(z2)
            qns = np.zeros(z1.shape + (nstop+1,), dtype=complex)
            qns[..., 0] = (np.exp(-2.*(b2-b1)) *
                           (np.exp(-1j*2.*a1)-np.exp(-2.*b1))
                           / (np.exp(-1j*2.*a2) - np.exp(-2.*b2)))
            for i in np.arange(1, nstop+1):
                qns[..., i] = qns[..., i-1]* (((d3z1[..., i] + i/z1)
                                               * (d1z2[..., i] + i/z2))
                                              / ((d3z2[..., i] + i/z2)
                                                 * (d1z1[..., i] + i/z1)))
            return qns

        m, x = mx(num_wavelen=num_wavelen, num_layer=num_layer,
                  start_wavelen=self.mxargs["start_wavelen"],
                  end_wavelen=self.mxargs["end_wavelen"], start_radius=850,
                  end_radius=1000,
                  start_n_particle=1.33,
                  end_n_particle=1.59)

        marray = np.atleast_1d(m).astype(complex)
        xarray = np.atleast_1d(x).astype(complex)

        nstop = mie._nstop(xarray.max())
        # m_l x_{l-1}
        z1 = marray[..., 1:] * xarray[..., :-1]
        # # m_l x_l
        z2 = marray[..., 1:] * xarray[..., 1:]

        # pre-calculate logarithmic derivatives for all layers
        derz1s = mie_specfuncs.log_der_13(z1, nstop)
        derz2s = mie_specfuncs.log_der_13(z2, nstop)

        # vectorized calculation of Q_n^l for all layers
        Qnl_vec = mie_specfuncs.Qratio(z1, z2, nstop, dns1 = derz1s,
                                       dns2 = derz2s)
        # non-vectorized (loop-based) calculation of Q_n^l
        Qnl_loop = Qratio_loop(z1, z2, nstop, derz1s, derz2s)

        assert_allclose(Qnl_vec.real, Qnl_loop.real, rtol=self.rtol)
        # Use a different test to look at imaginary elements because the
        # differences are pretty close to zero but can vary a lot in their
        # magnitudes.
        assert_allclose(np.abs(Qnl_vec.imag - Qnl_loop.imag), 0, atol=1e-10)

    def test_R_psi(self, num_wavelen, num_layer):
        """Tests that the up-recurrence in the calculation of the ratio of
        Riccati-Bessel functions can be done without a loop

        """
        # The R_psi calculation shows up in the calculation of internal
        # coefficients, which is only valid (for now) for non-multilayer
        # spheres. Nonetheless, the R_psi calculation can be vectorized over
        # layers, and we test that it vectorizes properly over both wavelength
        # and layers here
        m, x = mx(num_wavelen, num_layer)
        z1 = x
        z2 = m * x
        nstop = mie._nstop(np.array(x).max())
        nmax = nstop + 1

        # note that inputs to R_psi must be 2-dimensional
        if np.isscalar(z1):
            z1 = z1 * np.ones((1,1))
            z2 = z2 * np.ones((1,1))

        # vectorized version
        dnz1 = mie_specfuncs.dn_1_down(z1, nmax + 1, nmax,
                                       mie_specfuncs.lentz_dn1(z1, nmax + 1))
        dnz2 = mie_specfuncs.dn_1_down(z2, nmax + 1, nmax,
                                       mie_specfuncs.lentz_dn1(z2, nmax + 1))
        output_vec = mie_specfuncs.R_psi(z1, z2, nmax, dnz1, dnz2)

        # loop version of R_psi (from a previous version of pymie)
        output = np.zeros(z1.shape + (nmax + 1,), dtype=complex)
        output[..., 0] = np.sin(z1) / np.sin(z2)
        for i in np.arange(1, nmax + 1):
            output[..., i] = output[..., i-1] * ((dnz2[..., i] + i / z2)
                                                 / (dnz1[..., i] + i / z1))

        assert_allclose(output_vec.imag, output.imag, rtol=self.rtol)
        assert_allclose(output_vec.real, output.real, rtol=self.rtol)

class TestVectorizedInternalFunctions():
    """Test vectorization of the internal Mie calculation functions (the ones
    starting with an underscore) over wavelength and layers. These tests check
    primarily that the functions return the same values for array arguments as
    they do when we loop over the arrays. They do not check for correctness
    of the results.

    Internal functions and corresponding tests of vectorization are as follows:

    _pis_and_taus() :
        not tested explicitly here, but tested implicitly in
        `test_vectorized_calc_ang_scat()`.  Vectorization over angles is tested
        in `test_mie.py::test_pis_taus()`
    _scatcoeffs() :
        tested by `test_vectorized_scatcoeffs()`
    _multilayer_h() :
        tested implicitly by `test_vectorized_scatcoeffs()`
    _internal_coeffs() :
        tested by `test_vectorized_internal_coeffs()`; calculation for small
        and large spheres together tested by
        `test_internal_coeffs_small_and_large_spheres()`
    _trans_coeffs() :
        * vectorization not yet tested
    _time_coeffs() :
        * vectorization not yet tested
    _W0() :
        * vectorization not yet tested
    _nstop() :
        tested by `test_vectorized_nstop()`
    _asymmetry_parameter() :
        not tested explicitly here, but tested implicitly in
        `test_vectorized_asymmetry_parameter()`, which tests the user-facing
        function for calculating asymmetry parameters
    _cross_sections() :
        not tested explicitly here, but tested implicitly in
        `test_vectorized_cross_sections()`, which tests the user-facing
        function for calculating cross-sections
    _cross_sections_complex_medium_fu() :
        tested by `test_vectorized_cross_sections_complex_medium()`
    _cross_sections_complex_medium_sudiarta() :
        tested by `test_vectorized_cross_sections_complex_medium()`
    _scat_fields_complex_medium() :
        * vectorization not yet tested
    integrate_intensity() :
        tested by `test_vectorized_angular_functions()`
    diff_abs_intensity_complex_medium() :
        * vectorization not yet tested
    amplitude_scattering_matrix() :
        tested by `test_vectorized_angular_functions()`
    _amplitude_scattering_matrix() :
        not tested explicitly here, but tested implicitly in
        `test_vectorized_calc_ang_scat()`
    _amplitude_scattering_matrix_RG() :
        not tested explicitly here, but tested implicitly in
        `test_vectorized_calc_ang_scat()`

    """
    mxargs = {"start_wavelen": 400,
              "end_wavelen": 800,
              "start_radius": 100,
              "end_radius": 1000,
              "start_n_particle": 1.59 + 0.001j,
              "end_n_particle": 1.33 + 0.005j,
              "n_matrix": 1.00}

    num_theta = 20
    thetas = np.linspace(0, np.pi, num_theta)

    @pytest.mark.parametrize("num_wavelen", [1, 10, 100])
    def test_vectorized_nstop(self, num_wavelen):
        # Just checks that the shape of nstop is correct
        # (should scale with number of wavelengths)
        m, x = mx(num_wavelen=num_wavelen, num_layer=1, **self.mxargs)
        nstop = mie._nstop(x)
        assert np.atleast_1d(nstop).shape == (num_wavelen,)

    @pytest.mark.parametrize("num_wavelen,num_layer",
                             [(10, 1), (1, 5), (10, 5)])
    def test_vectorized_scatcoeffs(self, num_wavelen, num_layer):
        """Tests that mie._scatcoeffs() vectorizes properly for both
        homogeneous and multilayer spheres.

        """
        m, x = mx(num_wavelen=num_wavelen, num_layer=num_layer, **self.mxargs)
        nstop, coeffs = calc_coeffs(m, x)

        # make sure shape is correct
        expected_shape = (2, num_wavelen, nstop)
        assert coeffs.shape == expected_shape

        # we should get same value from loop.  Need to specify nstop here;
        # otherwise each wavelength would get a different number of
        # coefficients, since nstop is calculated from the largest x
        coeffs_loop = []
        for i in range(m.shape[0]):
            # m[[i]] preserves 2D array
            coeffs_loop.append(mie._scatcoeffs(m[[i]], x[[i]], nstop))

        # concatenate along wavelength axis
        coeffs_loop = np.concatenate(coeffs_loop, axis=1)
        assert_equal(coeffs, coeffs_loop)

    @pytest.mark.parametrize("num_wavelen,num_layer",
                             [(1, 1), (10, 1), (1, 5), (10, 5)])
    def test_vectorized_internal_coeffs(self, num_wavelen, num_layer):
        """Tests that mie._internal_coeffs() vectorizes properly

        """
        m, x = mx(num_wavelen=num_wavelen, num_layer=num_layer, **self.mxargs)
        m = np.atleast_1d(m)
        x = np.atleast_1d(x)
        nstop = mie._nstop(x.max())

        # should not work for a layered sphere
        if np.atleast_2d(m).shape[-1] > 1:
            with pytest.raises(ValueError, match="Internal Mie coefficients"):
                coeffs = mie._internal_coeffs(m, x, nstop)

        else:
            coeffs = mie._internal_coeffs(m, x, nstop)

            # make sure shape is correct
            expected_shape = (2, num_wavelen, nstop)
            assert coeffs.shape == expected_shape

            # we should get same values from loop
            coeffs_loop = []
            for i in range(m.shape[0]):
                # m[[i]] preserves 2D array
                coeffs_loop.append(mie._internal_coeffs(m[[i]], x[[i]], nstop))
            coeffs_loop = np.concatenate(coeffs_loop, axis=1)

            assert_equal(coeffs, coeffs_loop)

    @pytest.mark.parametrize("m, x",
                             [([[1.2], [1.2]], [[0.35], [120.0]]),
                              ([[1.2 + 0.01j], [1.2 + 0.01j]],
                               [[0.35 + 1e-3j], [120.0 + 0.3j]])])
    def test_internal_coeffs_small_and_large_spheres(self, m, x):
        """Tests that the internal coefficients for a small sphere are finite
        and do not change when it is calculated together with a much larger
        sphere, in nonabsorbing and absorbing media.

        In a vectorized calculation, the highest order is set by the larger
        sphere. For the smaller sphere, the Riccati-Bessel function xi_n then
        overflows at the highest orders, which makes the scattering
        coefficients NaN unless the overflow is handled (see
        `TestVectorizedUserFunctions.test_small_and_large_spheres()`). The
        internal coefficients are calculated from logarithmic derivatives and
        ratios of Riccati-Bessel functions that do not overflow, so they
        should not be affected.

        """
        m = np.array(m)
        x = np.array(x)
        coeffs = mie._internal_coeffs(m, x, mie._nstop(np.abs(x).max()))
        assert np.all(np.isfinite(coeffs))

        # up to the small sphere's own nstop, the coefficients should be the
        # same as when it is calculated alone, to within roundoff
        nstop_small = mie._nstop(np.abs(x[0]).max())
        coeffs_small = mie._internal_coeffs(m[[0]], x[[0]], nstop_small)
        assert_allclose(coeffs[:, 0, :nstop_small], coeffs_small[:, 0],
                        rtol=1e-14)

    @pytest.mark.parametrize("n_matrix",
                             [1.33, pytest.param(1.33+0.001j),
                              pytest.param(1.33+0.1j)])
    @pytest.mark.parametrize("num_wavelen,num_layer",
                             [(1, 1), (10, 1), (1, 5), (10, 5)])
    def test_vectorized_cross_sections_complex_medium(self, num_wavelen,
                                                      num_layer, n_matrix):
        """
        Test the vectorized versions of the (Fu, Sun) and (Sudiarta, Chylek)
        solutions for the cross-sections in absorbing medium:
            mie._cross_sections_complex_medium_fu()
            mie._cross_sections_complex_medium_sudiarta()
        Note that these functions should work properly only for non-layered
        particles, but we test that the Sudiarta function runs anyway for
        layered spheres (it will take the largest radius).
        """
        mxargs = self.mxargs.copy()
        mxargs['n_matrix'] = n_matrix
        m, x, wavelen, radius, n_particle, n_matrix = \
            mx(num_wavelen=num_wavelen, num_layer=num_layer, **mxargs,
               return_all=True)

        m = np.atleast_1d(m)
        x = np.atleast_1d(x)
        nstop = mie._nstop(x.max())

        # Calculate coefficients. For the Fu solution, the internal
        # coefficiences cl and dl are needed for the calculation of the
        # absorption and extinction cross sections.
        al, bl = mie._scatcoeffs(m, x, nstop)
        if num_layer == 1:
            x_scat = size_parameter(wavelen, n_particle, radius)
            cl, dl = mie._internal_coeffs(m, x, nstop)
            c_fu = mie._cross_sections_complex_medium_fu(al, bl, cl, dl,
                                                         radius, n_particle,
                                                         n_matrix, x_scat, x,
                                                         wavelen)

        c_sudiarta = mie._cross_sections_complex_medium_sudiarta(al, bl,
                                                                 x, radius)

        c_sud_sca = np.zeros(num_wavelen)
        c_sud_abs = np.zeros_like(c_sud_sca)
        c_sud_ext = np.zeros_like(c_sud_sca)
        c_fu_sca = np.zeros(num_wavelen)
        c_fu_abs = np.zeros_like(c_fu_sca)
        c_fu_ext = np.zeros_like(c_fu_sca)
        wavelen = np.atleast_1d(wavelen)
        al = np.reshape(al, (num_wavelen, al.shape[-1]))
        bl = np.reshape(bl, (num_wavelen, bl.shape[-1]))
        if num_layer == 1:
            cl = np.reshape(cl, (num_wavelen, cl.shape[-1]))
            dl = np.reshape(dl, (num_wavelen, dl.shape[-1]))
        for i in range(num_wavelen):
            c_sud_loop = \
                mie._cross_sections_complex_medium_sudiarta(al[i], bl[i], x[i],
                                                            radius)
            # squeeze the singleton wavelen dimension
            c_sud_sca[i] = c_sud_loop[0].magnitude.squeeze()
            c_sud_abs[i] = c_sud_loop[1].magnitude.squeeze()
            c_sud_ext[i] = c_sud_loop[2].magnitude.squeeze()

            x_scat = size_parameter(wavelen[i], n_particle[i], radius)
            if num_layer == 1:
                c_fu_loop = \
                    mie._cross_sections_complex_medium_fu(al[i], bl[i], cl[i],
                                                          dl[i], radius,
                                                          n_particle[i],
                                                          n_matrix,
                                                          x_scat, x[i],
                                                          wavelen[i])
                c_fu_sca[i] = c_fu_loop[0].magnitude.squeeze()
                c_fu_abs[i] = c_fu_loop[1].magnitude.squeeze()
                c_fu_ext[i] = c_fu_loop[2].magnitude.squeeze()

        # the loop calculations might differ at the 1e-15 level for Sudiarta
        rtol = 1e-15
        assert_allclose(c_sudiarta[0].magnitude, c_sud_sca, rtol=rtol)
        assert_allclose(c_sudiarta[1].magnitude, c_sud_abs, rtol=rtol)
        assert_allclose(c_sudiarta[2].magnitude, c_sud_ext, rtol=rtol)
        if num_layer == 1:
            assert_equal(c_fu[0].magnitude, c_fu_sca)
            assert_equal(c_fu[1].magnitude, c_fu_abs)
            assert_equal(c_fu[2].magnitude, c_fu_ext)

            # also check that the Fu and Sudiarta cross sections agree for both
            # real and complex matrix indices
            for i in range(len(c_fu)):
                assert_allclose(c_fu[i].magnitude, c_sudiarta[i].magnitude,
                                rtol=1e-10)

    @pytest.mark.parametrize("num_wavelen,num_layer",
                             [(1, 1), (10, 1), (1, 5), (10, 5)])
    @pytest.mark.parametrize("with_phis", [False, True])
    def test_vectorized_angular_functions(self, num_wavelen, num_layer,
                                          with_phis):
        """Tests that mie.amplitude_scattering_matrix(), calc_ang_scat() with
        kd, and integrate_intensity() vectorize properly.

        """
        m, x, wavelen, radius, n_particle, n_matrix = \
            mx(num_wavelen=num_wavelen, num_layer=num_layer, **self.mxargs,
               return_all=True)

        num_phi = 13
        num_theta = self.thetas.size

        thetas = self.thetas
        if not with_phis:
            phis = None
            polarization = mie.UNPOLARIZED
        else:
            phis = np.linspace(0, 2*np.pi, num_phi)
            # with phis, calculate the intensity for light polarized along x
            polarization = mie.X_POLARIZED

        mat = mie.amplitude_scattering_matrix(m, x, thetas)

        # choose distance reasonably close to the particle for differential
        # scattering calculations
        k = 2*np.pi*n_matrix/wavelen
        d = 10*np.atleast_1d(radius)[-1]
        kd = np.atleast_1d(k*d).to("").magnitude
        i12 = mie.calc_ang_scat(m, x, thetas, kd, phis=phis,
                                polarization=polarization)

        integral = mie.integrate_intensity(i12, thetas, kd,
                                           polarization=polarization,
                                           phi_min=0.0,
                                           phi_max=2*np.pi,
                                           phis=phis)

        # check that shapes of all the computed quantities are correct
        expected_shape = (num_wavelen, ) + (num_theta,)
        for element in mat:
            assert element.shape == expected_shape
        if phis is not None:
            expected_shape = expected_shape + (num_phi,)
        assert i12.shape == expected_shape + (2,)

        # check that vectorized calculations match looped calculations over
        # scalars
        S1 = np.zeros((num_wavelen, num_theta), dtype=complex)
        S2 = np.zeros_like(S1)
        i1 = np.zeros(expected_shape)
        i2 = np.zeros_like(i1)

        sigma = np.zeros(num_wavelen)

        m = np.atleast_1d(m)
        x = np.atleast_1d(x)
        kd = np.atleast_1d(kd)
        for i in range(num_wavelen):
            # m[[i]] preserves 2D array
            mat_loop = mie.amplitude_scattering_matrix(m[[i]], x[[i]], thetas)

            i_loop = mie.calc_ang_scat(m[[i]], x[[i]], thetas, kd[i],
                                       phis=phis, polarization=polarization)

            integral_loop = mie.integrate_intensity(i_loop, thetas, kd[i],
                                                    polarization=polarization,
                                                    phi_min=0.0,
                                                    phi_max=2*np.pi,
                                                    phis=phis)

            S1[i], S2[i] = mat_loop
            i1[i], i2[i] = i_loop[..., 0], i_loop[..., 1]
            sigma[i] = integral_loop.squeeze()

        assert_equal(mat[0], S1)
        assert_equal(mat[1], S2)

        assert_equal(i12[..., 0], i1)
        assert_equal(i12[..., 1], i2)

        assert integral.shape == (num_wavelen,)
        assert_equal(integral, sigma)


class TestVectorizedUserFunctions():
    """Test vectorization of the user-facing Mie calculation functions over
    wavelength for solid (one layer) spheres.  These tests check primarily that
    the functions return the same values for array arguments as they do when
    we loop over the arrays.  They do not check for correctness of the
    results.

    User functions and corresponding tests of vectorization are as follows:

    calc_ang_scat() :
        tested by test_vectorized_calc_ang_scat()
    calc_cross_sections() :
        tested by test_vectorized_cross_sections()
    calc_efficiencies() :
        tested by test_vectorized_calc_efficiencies()
    calc_g() :
        tested by test_vectorized_asymmetry_parameter()
    calc_integrated_cross_section() :
        tested by test_vectorized_cross_sections()
    calc_energy() :
        * vectorization not yet tested
    calc_dwell_time() :
        * vectorization not yet tested
    calc_reflectance() :
        tested by test_vectorized_calc_reflectance()

    """
    mxargs = {"start_wavelen": 400,
              "end_wavelen": 800,
              "start_radius": 100,
              "end_radius": 1000,
              "start_n_particle": 1.59 + 0.001j,
              "end_n_particle": 1.33 + 0.005j,
              "n_matrix": 1.00}

    num_angle = 19
    angles = Quantity(np.linspace(0, 180., num_angle),
                      'deg').to("rad").magnitude

    @pytest.mark.parametrize("num_wavelen, num_layer",
                             [(10, 1), (1, 5), (10, 5)])
    def test_vectorized_asymmetry_parameter(self, num_wavelen, num_layer):
        """Tests that mie.calc_g() vectorizes properly. Also implicitly checks
        that mie._asymmetry_parameter() vectorizes properly

        """
        m, x = mx(num_wavelen, num_layer, **self.mxargs)
        # make sure shape is [num_wavelen]
        g = mie.calc_g(m,x)
        expected_shape = (num_wavelen,)
        assert g.shape == expected_shape

        # we should get same values from loop. Need to set nstop to the
        # same value as used in the vectorized calculation.
        g_loop = []
        nstop = mie._nstop(x.max())
        for i in range(num_wavelen):
            # m[[i]] preserves 2D array
            g_loop.append(mie.calc_g(m[[i]], x[[i]], nstop=nstop))
        g_loop = np.concatenate(g_loop, axis=0)
        assert_equal(g, g_loop)

    @pytest.mark.parametrize("num_wavelen, num_layer",
                             [(10, 1), (1, 5), (10, 5)])
    def test_vectorized_cross_sections(self, num_wavelen, num_layer):
        """Tests that mie.calc_cross_sections() and
        mie.calc_integrated_cross_sections() vectorize properly. Also
        implicitly checks that _cross_sections() vectorizes properly

        """
        m, x = mx(num_wavelen, num_layer, **self.mxargs)
        # note that the cross-sections are dimensionless (k^2 * Csca)
        cscat, cext, cback, cabs, asym = mie.calc_cross_sections(m, x)

        # test shape
        expected_shape = (num_wavelen,)
        for cs in [cscat, cext, cback, cabs, asym]:
            assert cs.shape == expected_shape

        # we should get same values from loop
        cscat_loop = np.zeros(num_wavelen, dtype=float)
        cext_loop = np.zeros_like(cscat_loop)
        cback_loop = np.zeros_like(cscat_loop)
        cabs_loop = np.zeros_like(cscat_loop)
        asym_loop = np.zeros_like(cscat_loop)
        for i in range(num_wavelen):
            # m[[i]] preserves 2D array
            cs = mie.calc_cross_sections(m[[i]], x[[i]])
            cscat_loop[i], cext_loop[i], cback_loop[i], \
                cabs_loop[i], asym_loop[i] = (c.squeeze() for c in cs)
        assert_equal(cscat, cscat_loop)
        assert_equal(cext, cext_loop)
        assert_equal(cback, cback_loop)
        assert_equal(cabs, cabs_loop)
        assert_equal(asym, asym_loop)

        # check that numerical integration works too, and that it gives a
        # similar value for the total cross section
        num_angles = 100
        thetas = np.linspace(0, np.pi, num_angles)
        c_integrated = mie.calc_integrated_cross_section(m, x, thetas)

        # small grid gives large integration error, but should still be within
        # 10%
        assert_allclose(c_integrated, cscat, rtol=1e-1)
        assert c_integrated.shape == expected_shape

    @pytest.mark.parametrize("num_wavelen, num_layer",
                             [(10, 1), (1, 5), (10, 5)])
    def test_vectorized_calc_efficiencies(self, num_wavelen, num_layer):
        """Tests that mie.calc_efficiencies() vectorizes properly with
        wavelength, including with multi-layered particles.

        """
        m, x = mx(num_wavelen, num_layer, **self.mxargs)
        qscat, qext, qback = mie.calc_efficiencies(m, x)

        # test shape
        expected_shape = (num_wavelen,)
        for q in [qscat, qext, qback]:
            assert q.shape == expected_shape

        # we should get same values from loop
        qscat_loop = np.zeros(expected_shape, dtype=float)
        qext_loop = np.zeros(expected_shape, dtype=float)
        qback_loop = np.zeros(expected_shape, dtype=float)
        for i in range(num_wavelen):
            # m[[i]] preserves 2D array
            qs = mie.calc_efficiencies(m[[i]], x[[i]])
            qscat_loop[i], qext_loop[i], qback_loop[i] = (q.squeeze()
                                                          for q in qs)
        assert_equal(qscat, qscat_loop)
        assert_equal(qext, qext_loop)
        assert_equal(qback, qback_loop)

    @pytest.mark.parametrize("num_wavelen, num_layer",
                             [(10, 1), (1, 5), (10, 5)])
    def test_vectorized_calc_ang_scat(self, num_wavelen, num_layer):
        """Tests that mie.calc_ang_scat() vectorizes properly. Also implicitly
        checks that _amplitude_scattering_matrix() and
        _amplitude_scattering_matrix_RG() vectorize properly.  Also checks for
        correctness of RG calculations by comparing against Mie calculations
        for small refractive index difference.

        """
        m, x = mx(num_wavelen, num_layer, **self.mxargs)
        form_factor = mie.calc_ang_scat(m, x, self.angles)
        expected_shape = (num_wavelen, self.num_angle, 2)
        assert form_factor.shape == expected_shape

        # we should get same values from loop
        iparperp_loop = []
        for i in range(num_wavelen):
            # m[[i]] notation preserves 2D array
            iparperp = mie.calc_ang_scat(m[[i]], x[[i]], self.angles)
            iparperp_loop.append(iparperp)
        # concatenate along wavelength axis
        iparperp_loop = np.concatenate(iparperp_loop, axis=0)
        assert_equal(form_factor, iparperp_loop)

        # check vectorization for Rayleigh-Gans approximation
        if num_layer > 1:
            with pytest.raises(ValueError,
                               match="Rayleigh-Gans approximation cannot"):
                form_factor_RG = mie.calc_ang_scat_RG(m, x, self.angles)
            # no further test for this case
            return

        form_factor_RG = mie.calc_ang_scat_RG(m, x, self.angles)

        expected_shape = (num_wavelen, self.num_angle, 2)
        assert form_factor_RG.shape == expected_shape

        # also check that we recover approximately the same result for RG as we
        # do for Mie in the limit of low refractive index
        radius = Quantity('0.85 um')
        n_matrix = 1.00
        # let index be the same at all wavelengths. We look at small index
        # contrast (1 + 1e-8) to be in the RG regime. If we go smaller we run
        # into numerical issues
        n_particle = np.ones(num_wavelen)*(1 + 1e-8)
        wavelen = Quantity(np.linspace(self.mxargs["start_wavelen"],
                                       self.mxargs["end_wavelen"],
                                       num_wavelen),
                           'nm')
        # have to transpose m because array of n_particle would otherwise be
        # interpreted as a layered particle
        m = index_ratio(n_particle, n_matrix).transpose()
        x = size_parameter(wavelen, n_matrix, radius)
        num_angle = 1000
        # 0 degree scattering may give differences between RG and Mie, so we
        # compare at a few degrees and higher; also we do a lot of angles to
        # capture the sharp dips in the form factor
        angles = Quantity(np.linspace(10, 180., num_angle),
                          'deg').to("rad").magnitude
        form_factor_RG = mie.calc_ang_scat_RG(m, x, angles)
        form_factor_mie = mie.calc_ang_scat(m, x, angles)

        # Since we are comparing small numbers at the dips of the form factor,
        # the Mie and RG solutions may have a relative difference of up to a
        # few percent. But the absolute difference should be very small
        # (smaller than the default atol for this test).
        assert_allclose(form_factor_RG, form_factor_mie, rtol=1e-1)


    @pytest.mark.parametrize("n_medium",
                             [1.33, pytest.param(1.33+0.1j)])
    @pytest.mark.parametrize("num_wavelen, num_layer",
                             [(10, 1), (1, 5), (10, 5)])
    def test_vectorized_calc_reflectance(self, n_medium, num_wavelen,
                                         num_layer):
        """Tests that vectorized calc_reflectance() returns same result as
        loop.

        """
        m, x, wavelen, radius, n_particle, n_matrix = \
            mx(num_wavelen=num_wavelen, num_layer=num_layer, **self.mxargs,
               return_all=True)
        n_medium = n_medium
        refl = mie.calc_reflectance(radius, n_medium, n_particle, wavelen)

        refl_loop = np.zeros(num_wavelen, dtype=complex)
        wavelen = np.atleast_1d(wavelen)
        n_particle = np.atleast_1d(n_particle)
        for i in range(num_wavelen):
            reflectance = mie.calc_reflectance(radius, n_medium, n_particle[i],
                                               wavelen[i]).magnitude
            # squeeze to remove singleton wavelength dimension
            refl_loop[i] = reflectance.squeeze()

        assert_allclose(refl.magnitude, refl_loop, rtol=1e-14)
        assert refl.units == 1/wavelen.units**2

    def test_multidimensional_vectorization(self):
        """Tests that specifying a multidimensional array of angles works.
        This is to check that we can specify, for example, a different set of
        thetas for every wavelength

        """
        num_wavelen = 11
        num_angles = 13
        num_layer = 2
        m, x, wavelen, radius, n_particle, n_matrix = \
            mx(num_wavelen=num_wavelen, num_layer=num_layer, **self.mxargs,
               return_all=True)
        n_medium = 1.33

        # make array of wavelength and angles where at each wavelength there is
        # a different set of angles
        thetas = np.linspace(np.linspace(0, 0.5*np.pi, num_angles),
                             np.linspace(np.pi-0.5*np.pi, np.pi, num_angles),
                             num_wavelen)

        form_factor = mie.calc_ang_scat(m, x, thetas)
        expected_shape = (num_wavelen, num_angles, 2)
        assert form_factor.shape == expected_shape

        # we should get same values from loop
        iparperp_loop = []
        for i in range(num_wavelen):
            # m[[i]] notation preserves 2D array
            iparperp = mie.calc_ang_scat(m[[i]], x[[i]], thetas[i])
            iparperp_loop.append(iparperp)
        # concatenate along wavelength axis
        iparperp_loop = np.concatenate(iparperp_loop, axis=0)
        assert_equal(form_factor, iparperp_loop)

    @pytest.mark.parametrize("m, x",
                             [([[1.2], [1.2]], [[0.35], [120.0]]),
                              ([[1.2 + 0.01j], [1.2 + 0.01j]],
                               [[0.35 + 1e-3j], [120.0 + 0.3j]]),
                              ([[1.5, 1.2], [1.5, 1.2]],
                               [[0.2, 0.35], [100.0, 120.0]])])
    def test_small_and_large_spheres(self, m, x):
        """Tests that results for a small sphere do not change when it is
        calculated together with a much larger sphere, for homogeneous and
        layered spheres in nonabsorbing and absorbing media.

        In a vectorized calculation, the highest order is set by the larger
        sphere. For the smaller sphere, xi_n then overflows at the highest
        orders, and the scattering coefficients a_n and b_n, which are ratios
        involving xi_n, would be inf/inf = NaN. At those orders the true
        magnitudes of a_n and b_n are of order |psi_n/xi_n|, which is below
        about 1e-600, so the coefficients should be set to zero, the correctly
        rounded value. The amplitudes, intensities, and cross sections for the
        small sphere should then be the same as when it is calculated alone.

        """
        m = np.array(m)
        x = np.array(x)

        # Results should agree to within roundoff; orders included because of
        # the presence of the larger sphere contribute far less than roundoff
        # to the results for the smaller sphere.
        rtol = 1e-14
        S = np.array(mie.amplitude_scattering_matrix(m, x, self.angles))
        S_small = np.array(mie.amplitude_scattering_matrix(m[[0]], x[[0]],
                                                           self.angles))
        assert_allclose(S[:, 0], S_small[:, 0], rtol=rtol)

        ang_scat = mie.calc_ang_scat(m, x, self.angles)
        ang_scat_small = mie.calc_ang_scat(m[[0]], x[[0]], self.angles)
        assert_allclose(ang_scat[0], ang_scat_small[0], rtol=rtol)

        cross_sections = mie.calc_cross_sections(m, x)
        cross_sections_small = mie.calc_cross_sections(m[[0]], x[[0]])
        for c, c_small in zip(cross_sections, cross_sections_small):
            assert_allclose(c[0], c_small[0], rtol=rtol)


def test_riccati_psi_xi_high_orders():
    """Tests that psi_n is zero, rather than NaN, at orders where |xi_n|
    exceeds the largest floating-point number. This happens when a small
    size parameter is calculated together with a much larger one, which
    sets the highest order. Because |psi_n xi_n| is approximately |x|/(2n+1)
    at orders far above |x|, |psi_n| is then below about 1e-308.

    """
    x = np.array([0.35, 120.0])
    nstop = mie._nstop(x.max())
    psi, xi = mie_specfuncs.riccati_psi_xi(x, nstop)

    # for x = 0.35, xi_n exceeds the floating-point range above n = 126
    overflow = ~np.isfinite(xi[0])
    assert np.any(overflow)
    assert_equal(psi[0][overflow], 0)
    assert np.all(np.isfinite(psi))
    assert np.all(np.isfinite(xi[1]))
    # where xi_n is well within the floating-point range, psi_n should be
    # nonzero
    assert np.all(psi[0][np.abs(xi[0]) < 1e290] != 0)
