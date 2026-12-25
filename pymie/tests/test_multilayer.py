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
Tests for the multilayer_sphere_lib module

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor:: Victoria Hwang <vhwang@g.harvard.edu>
"""
from .. import Quantity, size_parameter, np, mie
from numpy.testing import assert_array_almost_equal, assert_allclose


def test_scatcoeffs_multi():
    # test that the scattering coefficients are the same for a non-multilayer
    # particle and for an equivalent multilayer particle

    # calculate coefficients for the non-multilayer
    m = np.array([1.15])[:, np.newaxis]
    n_sample = 1.5
    wavelen = Quantity('500.0 nm')
    radius = Quantity('100.0 nm')
    x = size_parameter(wavelen, n_sample, radius)
    nstop = mie._nstop(x)
    coeffs = mie._scatcoeffs(m, x, nstop)

    # calculate coefficients for a multilayer particle with a core that
    # is the same as the non-multilayer and a shell thickness of zero
    marray = np.array([[1.15, 1.15]])  # layer index ratios, innermost first
    multi_radius = Quantity(np.array([100.0, 100.0]),'nm')
    xarray = size_parameter(wavelen, n_sample, multi_radius)
    coeffs_multi = mie._scatcoeffs(marray, xarray)

    assert_array_almost_equal(coeffs, coeffs_multi)

    # calculate coefficients for a 3-layer particle with a core that
    # is the same as the non-multilayer and shell thicknesses of zero
    marray2 = np.array([[1.15, 1.15, 1.15]])
    multi_radius2 = Quantity(np.array([100.0, 100.0, 100.0]),'nm')
    xarray2 = size_parameter(wavelen, n_sample, multi_radius2)
    coeffs_multi2 = mie._scatcoeffs(marray2, xarray2)

    assert_array_almost_equal(coeffs, coeffs_multi2)


def test_scatcoeffs_multi_absorbing_particle():
    # test that the scattering coefficients are the same for a real index ratio
    # and a complex index ratio with a 0 imaginary component.
    marray_real = np.array([[1.15, 1.2]])
    marray_imag = np.array([[1.15 + 0j, 1.2 + 0j]])
    n_sample = 1.5
    wavelen = Quantity('500.0 nm')
    multi_radius = Quantity(np.array([100.0, 110.0]),'nm')
    xarray = size_parameter(wavelen, n_sample, multi_radius)

    coeffs_multi_real = mie._scatcoeffs(marray_real, xarray)
    coeffs_multi_imag = mie._scatcoeffs(marray_imag, xarray)

    assert_array_almost_equal(coeffs_multi_real, coeffs_multi_imag)


class TestMultilayerDroplets():
    """Tests of multilayer spheres modeling a water droplet (x = 100)
    containing an absorbing material (m = 2+1j) with an overall volume fraction
    of 0.1, as defined by Mackowski, Altenkirch, Menguc [Appl. Opt. 29, 1551
    (1990)].

    """
    # size parameter corresponding to outer radius
    x_L = 100

    # index ratios
    m_med = 1.33
    m_abs = 2.0 + 1.0j

    # volume fraction
    f_v = 0.1

    def graded_sphere(self, n_layers):
        """Helper method to return m and x for case 4 of Mackowski, Altenkirch,
        Menguc for a specified number of layers. As Mackowski, Altenkirch,
        Menguc note, "the particular type of particle considered here consists
        of a mixture of absorbing, sub-micron sized particles suspended in a
        droplet of water...the mixture is assumed to be characterized by a
        radially dependent effective refractive index, m_eff(r)." The volume
        fraction is assumed to vary with radius as f(r) = (4/3)(r/a) f_v, where
        f_v is the overall volume fraction in the droplet. The droplet is
        divided into layers of equal thickness, each with the index at its
        midpoint. Maxwell-Garnett is used to calculate the effective index of
        each layer.

        """
        x = np.arange(1, n_layers + 1) * self.x_L / n_layers
        # calculate volume fraction of each layer
        f = 4/3 * (x - self.x_L/(2*n_layers))/self.x_L * self.f_v
        beta = ((self.m_abs**2 - self.m_med**2)
                / (self.m_abs**2 + 2*self.m_med**2))
        # Maxwell-Garnett relation for index ratio of each layer
        m = self.m_med * np.sqrt(1 + 3*f*beta / (1 - f*beta))
        return m[np.newaxis, :], x[np.newaxis, :]

    def test_sooty_particles(self):
        """Test multilayered sphere scattering coefficients by comparison of
        radiometric quantities to published values. We test against Yang [Appl.
        Opt. 42, 1710 (2003)], Table 3 on p. 1717, cases 2, 3, and 4. Yang
        doesn't specify the number of layers in case 4, but the numbers are
        compared to those of Mackowski, who used 100 layers. Also Yang's case 4
        values match pymie's for 100 layers with the index at each layer's
        midpoint. We use Yang's values because they are specified to higher
        precision than Mackowski, Altenkirch, Menguc.

        However, we do use the values from Mackowski/Altenkirch/Menguc for case
        2 instead of Yang's values. Yang's Q_back (2.61685) differs
        significantly from that of Mackowski, Altenkirch, Menguc (2.625, their
        Table II) and it also differs from pymie's value by 3e-3. Jerome Fung
        found that this difference came from the order at which the downward
        recurrence for the logarithmic derivative begins: HoloPy's earlier
        multilayer code reproduced Yang's value, but starting the recurrence at
        a higher order gave 2.62509 (HoloPy commit 0032bc5, 2016). The
        recurrence issue also appears to affect Q_ext and Q_sca from Yang for
        case 2, though to a lesser extent.

        """
        # Q_ext, Q_sca, Q_back, and the absolute tolerance set by the precision
        # of the published values, for an absorbing core (from Mackowski,
        # Altenkirch, Menguc, Table II, 4 significant figures), an absorbing
        # shell, and the graded distribution of case 4 (both from Yang, 5
        # decimal places)
        cases = [(np.array([[self.m_abs, self.m_med]]),
                  np.array([[self.f_v**(1/3), 1]]) * self.x_L,
                  [2.207, 1.873, 2.625], 5e-4),
                 (np.array([[self.m_med, self.m_abs]]),
                  np.array([[(1 - self.f_v)**(1/3), 1]]) * self.x_L,
                  [2.09947, 1.29372, 0.19948], 5e-6),
                 (*self.graded_sphere(100),
                  [2.08933, 1.12213, 0.03399], 5e-6)]

        for m, x, expected, atol in cases:
            qsca, qext, qback = mie.calc_efficiencies(m, x)
            # The published Q_back is the "radar" backscattering efficiency,
            # which is 4 pi times the one returned by calc_efficiencies()
            efficiencies = np.concatenate([qext, qsca, 4*np.pi*qback])
            # pymie agrees with the published values to within half a unit in
            # the last reported digit
            assert_allclose(efficiencies, expected, rtol=0, atol=atol)

    def test_convergence(self):
        """Tests that the efficiencies of the graded sphere, approximated by n
        layers with the index of each layer taken at its midpoint, converge as
        1/n^2 (as expected for the midpoint rule). This test also serves as a
        stress test of the multilayer calculation, with up to 3600 layers.

        """
        q_n, q_2n, q_4n = [
            np.concatenate(mie.calc_efficiencies(*self.graded_sphere(n)))
            for n in [900, 1800, 3600]]
        # For second-order convergence, each doubling of the number of layers
        # reduces the error by a factor of 4. Claude finds that the ratio
        # deviates from 4 by at most 0.008 for these numbers of layers, and the
        # deviation decreases as 1/n^2.
        assert_allclose((q_n - q_2n)/(q_2n - q_4n), 4, rtol=0.02)
