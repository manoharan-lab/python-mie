# Copyright 2017-2026, Vinothan N. Manoharan, Victoria Hwang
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
Tests for multilayer spheres in the mie module

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
.. moduleauthor:: Victoria Hwang <vhwang@g.harvard.edu>

Parts of this module were written with assistance from Claude Opus 5.5.
"""
from .. import Quantity, size_parameter, np, mie
from numpy.testing import assert_allclose, assert_equal
import pytest


class TestMultilayerEquivalence():
    """Tests that multilayer spheres give the same scattering coefficients,
    cross sections, and form factor as equivalent spheres.

    """
    wavelen = Quantity('500.0 nm')
    n_medium = 1.5
    angles = np.linspace(np.pi/2, np.pi, 20)

    def _size_parameter(self, radius):
        return size_parameter(self.wavelen, self.n_medium,
                              Quantity(np.array(radius), 'nm'))

    def scattering(self, m, radius, nstop):
        """Returns the scattering coefficients (with nstop terms), the cross
        sections (cscat, cext, cabs, cback, g), and the form factor for a
        sphere with layer indices m and radii radius (in nm).

        """
        m = np.array([m])
        x = self._size_parameter(radius)
        return (mie._scatcoeffs(m, x, nstop),
                np.array(mie.calc_cross_sections(m, x)),
                mie.calc_ang_scat(m, x, self.angles))

    # layer index ratios and radii (in nm), innermost first
    @pytest.mark.parametrize("m_multi, radius_multi", [
        # core the same as the homogeneous sphere and a shell of zero thickness
        ([1.15, 1.15], [100.0, 100.0]),
        # core the same as the homogeneous sphere and two shells of zero
        # thickness
        ([1.15, 1.15, 1.15], [100.0, 100.0, 100.0]),
        # core the same as the homogeneous sphere and a shell index-matched to
        # the medium
        ([1.15, 1.0], [100.0, 110.0]),
        # core the same as the homogeneous sphere and two shells index-matched
        # to the medium
        ([1.15, 1.0, 1.0], [100.0, 110.0, 120.0])],
        ids=["zero-thickness shell", "two zero-thickness shells",
             "index-matched shell", "two index-matched shells"])
    def test_reduces_to_homogeneous(self, m_multi, radius_multi):
        """Tests that a multilayer sphere with shells of zero thickness, or
        with shells index-matched to the medium (m = 1), scatters in the same
        way as the homogeneous core.

        """
        # use the same number of terms for both, so that the arrays of
        # coefficients have the same shape; the extra terms for the
        # homogeneous sphere are negligible
        nstop = mie._nstop(self._size_parameter(radius_multi)[..., -1])
        coeffs, cross_sections, form_factor = self.scattering([1.15], [100.0],
                                                              nstop)
        coeffs_multi, cross_sections_multi, form_factor_multi = \
            self.scattering(m_multi, radius_multi, nstop)

        # The differences come from rounding. Because rounding errors
        # accumulate over the ~20 terms of the series, we expect errors of
        # order 20 eps ~ 4e-15 relative to the largest value of each quantity,
        # and we allow 1e-13.
        assert_allclose(coeffs_multi, coeffs, rtol=0,
                        atol=1e-13*np.max(np.abs(coeffs)))
        # The cross sections are nondimensional (C * k^2). We set the absolute
        # tolerance relative to cext because cabs is zero.
        assert_allclose(cross_sections_multi, cross_sections, rtol=1e-13,
                        atol=1e-13*cross_sections[1].item())
        # The intensity near a minimum of the form factor has an error relative
        # to the maximum intensity, not to its own value.
        assert_allclose(form_factor_multi, form_factor, rtol=0,
                        atol=1e-13*np.max(form_factor))

    @pytest.mark.parametrize("x", [[2.0, 10*np.pi], [np.pi, 5.0]],
                             ids=["shell at 10 pi", "core at pi"])
    def test_index_matched_shell_at_multiple_of_pi(self, x):
        """Tests that a sphere with a shell index-matched to the medium
        scatters in the same way as the homogeneous core when the size
        parameter of the core or of the shell is a multiple of pi. Because m =
        1 in the shell, the Riccati-Bessel functions in the shell have the
        size parameters of the core and the shell as arguments. At multiples
        of pi, psi_0 = sin(x) vanishes, so this test checks that Q_n^l, a
        ratio of psi_n/xi_n at these two arguments (Yang eq. 23), is accurate
        there.

        """
        m = np.array([[1.15, 1.0]])
        x = np.array([x])
        nstop = mie._nstop(x[..., -1])
        coeffs = mie._scatcoeffs(m[..., :1], x[..., :1], nstop)
        coeffs_multi = mie._scatcoeffs(m, x, nstop)

        # As in test_reduces_to_homogeneous(), the differences come from
        # rounding errors, which accumulate over the ~70 terms of the series
        # at x = 10 pi. We expect errors of order 70 eps ~ 2e-14 relative to
        # the largest coefficient, and we allow 1e-13.
        assert_allclose(coeffs_multi, coeffs, rtol=0,
                        atol=1e-13*np.max(np.abs(coeffs)))

    def test_real_and_complex_index(self):
        """Tests that a real index ratio and a complex index ratio with zero
        imaginary part give identical results.

        """
        radius = [100.0, 110.0]
        nstop = mie._nstop(self._size_parameter(radius)[..., -1])
        real = self.scattering([1.15, 1.2], radius, nstop)
        complex_ = self.scattering([1.15 + 0j, 1.2 + 0j], radius, nstop)
        # the calculations are identical, so the results should be identical
        for result_real, result_complex in zip(real, complex_):
            assert_equal(result_real, result_complex)


class TestMultilayerDroplets():
    """Tests of multilayer spheres modeling a water droplet (x = 100)
    containing an absorbing material (m = 2+1j) with an overall volume fraction
    of 0.1, as defined by Mackowski, Altenkirch, Menguc [Appl. Opt. 29, 1551
    (1990)].

    Adapted from a test in HoloPy written by Jerome Fung.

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
        # reduces the error by a factor of 4. The next term in the error
        # expansion of the midpoint rule changes the ratio by a relative amount
        # of order (|m| x_L / n)^2, the square of the phase change across one
        # layer, or about 0.03 for n = 900.
        assert_allclose((q_n - q_2n)/(q_2n - q_4n), 4, rtol=0.05)


class TestInvisibleCoatedSphere():
    """Tests of a coated sphere that is invisible in the dipole limit. As
    Bohren and Huffman note (section 5.4), their eq. 5.36 for the
    polarizability of a coated sphere "implies that a homogeneous spherical
    particle will be invisible (i.e., alpha = 0) if it is coated with a
    material such that the numerator in (5.36) vanishes." With e1 and e2 the
    relative permittivities of the core and coating and f the volume fraction
    of the core, the numerator is

        (e2 - 1)(e1 + 2e2) + f (e1 - e2)(1 + 2e2),

    which vanishes at f = 0.441 for an air core and a polystyrene coating in
    water. A finite-sized particle that satisfies this constraint is invisible
    to leading order: a_1 is of order x^5 rather than x^3, so the scattering
    cross section scales as x^10 rather than x^6.

    """
    m = np.array([[1/1.33, 1.59/1.33]])
    eps_core, eps_coating = m[0]**2
    f = (-(eps_coating - 1)*(eps_core + 2*eps_coating)
         / ((eps_core - eps_coating)*(1 + 2*eps_coating)))

    def test_dipole_coefficient_vanishes(self):
        """Test that the particle is invisible in the dipole limit. There, a_1
        = -i (2x^3/3) beta for a homogeneous sphere (B&H section 5.1), where
        beta = alpha/(4 pi a^3) is the normalized polarizability (B&H section
        5.2). For the coated sphere, beta is replaced by alpha/(4 pi b^3) from
        B&H eq. 5.36. Therefore, alpha = 0 means that a_1/(2x^3/3) goes to zero
        as x goes to zero. We use x = 1e-7.

        """
        x_outer = 1e-7
        x = np.array([[self.f**(1/3)*x_outer, x_outer]])
        a, _ = mie._scatcoeffs(self.m, x, 1)
        # a has shape (1, nstop): one particle, orders n = 1, ..., nstop
        a_1 = a[0, 0]
        # Rounding m and f to double precision changes beta by an amount of
        # order eps, and therefore a_1 by an amount of order eps (2x^3/3).
        # Corrections to the dipole limit are of relative order x^2 = 1e-14.
        # We set the tolerance to 1e-12 (2x^3/3), 100 times higher than the
        # corrections.
        assert_allclose(abs(a_1), 0, atol=1e-12 * 2*x_outer**3/3)

    @pytest.mark.parametrize("x_outer", [1e-2, 1e-4])
    def test_extinction_equals_scattering(self, x_outer):
        """Test that the extinction efficiency equals the scattering efficiency.
        Because the scattering cross section scales as x^10, this is the most
        stringent version of test_mie.test_lossless_extinction_equals_
        scattering(): an error in the imaginary parts of the coefficients
        that acts like absorption is large compared to the scattering.

        """
        x = np.array([[self.f**(1/3)*x_outer, x_outer]])
        qscat, qext, _ = mie.calc_efficiencies(self.m, x)
        # As in test_mie.test_lossless_extinction_equals_scattering(), Q_ext
        # and Q_sca should agree to the rounding error of evaluating the
        # series, a relative error of order eps per term, however small the
        # efficiencies are. Here there are only a few terms, and we allow
        # 1e-13, as in that test.
        assert_allclose(qext, qscat, rtol=1e-13)
