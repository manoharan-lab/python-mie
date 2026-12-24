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
Tests for the mie module

.. moduleauthor:: Vinothan N. Manoharan <vnm@seas.harvard.edu>
"""

from .. import Quantity, index_ratio, size_parameter, np, mie, mie_specfuncs
from numpy.testing import (assert_almost_equal, assert_array_almost_equal,
                           assert_allclose, assert_equal)
import pytest


# Define a few strongly absorbing particles in water to test special functions.
# The three cases are:
#   1. Gold near its plasmon resonance (Johnson and Christy, Phys. Rev. B 6,
#      4370 (1972), at about 517 nm), RI read off from refractiveindex.info
#   2. An organic dye particle near its absorption peak. I estimated the index
#      from solution-based measurements of the absorption coefficient.
#   3. Carbon black at about 633 nm, based on single-particle measurements
#      described in Moteki, Ohata, Yoshida, Adachi, Aerosol Science and
#      Technology 57(7): 678–699 (2023).
# For the largest gold sphere, the special functions are evaluated at an
# argument with a large imaginary part, about 63.
ABSORBING_PARTICLES = [
    ("gold", 0.62 + 2.08j, Quantity(517.0, "nm"), Quantity(0.25, "um")),
    ("gold", 0.62 + 2.08j, Quantity(517.0, "nm"), Quantity(1.0, "um")),
    ("gold", 0.62 + 2.08j, Quantity(517.0, "nm"), Quantity(2.5, "um")),
    ("dye", 1.9 + 0.6j, Quantity(450.0, "nm"), Quantity(0.25, "um")),
    ("dye", 1.9 + 0.6j, Quantity(450.0, "nm"), Quantity(2.5, "um")),
    ("carbon black", 1.95 + 0.96j, Quantity(633.0, "nm"), Quantity(0.25, "um")),
    ("carbon black", 1.95 + 0.96j, Quantity(633.0, "nm"), Quantity(2.5, "um")),
]


def test_cross_sections_bhmie():
    """Test efficiencies and asymmetry parameter against values calculated
    with BHMIE for a polystyrene sphere in water.  These values were
    originally calculated to test the Fortran Mie code in HoloPy.

    """
    wavelen = Quantity('658.0 nm')
    radius = Quantity('0.85 um')
    n_matrix = 1.33
    n_particle = 1.59 + 1e-4 * 1.0j
    m = index_ratio(n_particle, n_matrix)
    x = size_parameter(wavelen, n_matrix, radius)

    qscat, qext, _ = mie.calc_efficiencies(m, x)
    g = mie.calc_g(m,x)

    # BHMIE values were copied to 4 decimal places for the efficienes and 5 for
    # g, so they should agree to within half a unit in the last place.
    assert_allclose(qscat, 3.6647, rtol=0, atol=5e-5)
    assert_allclose(qext, 3.6677, rtol=0, atol=5e-5)
    assert_allclose(g, 0.92701, rtol=0, atol=5e-6)


@pytest.mark.parametrize("m, x", [([1.59/1.33 + 1e-4j], [11.0]),
                                  ([1.5], [1.0]),
                                  ([(0.62 + 2.08j)/1.33], [5.0]),
                                  ([1.59/1.33, 1.45/1.33 + 1e-3j], [5.0, 10.0])])
def test_cross_sections_match_efficiencies(m, x):
    """Test that the dimensionless cross sections from calc_cross_sections()
    equal pi x^2 times the efficiencies from calc_efficiencies() and that the
    asymmetry parameter matches calc_g().

    Also test that the backscattering cross section is |S1(pi)|^2. This follows
    from B&H eq. 4.82 (deleting the factor of 4 pi):

        c_back = |X(pi)|^2 / k^2,

    where X is the vector scattering amplitude, and (bottom of p. 121)

        |X(pi)|^2 = |S_2(pi)|^2 cos^2(phi) + |S_1(pi)|^2 sin^2(phi)

        S_2(pi) = -S_1(pi),

    so that

        |X(pi)|^2 = |S_1(pi)|^2 (cos^2 phi + sin^2 phi) = |S_1(pi)|^2.

    The nondimensional backscattering cross-section k^2 c_back = |S_1(pi)|^2.

    """
    m = np.array(m)
    x = np.array(x)
    # cross-sections returned are nondimensional (k_medium^2 * c)
    cscat, cext, cabs, cback, g = mie.calc_cross_sections(m, x)
    qscat, qext, qback = mie.calc_efficiencies(m, x)
    # nondimensional geometric cross section to convert Q to k^2 c
    geometric = np.pi * x[-1]**2

    assert_allclose(cscat, qscat * geometric, rtol=1e-14)
    assert_allclose(cext, qext * geometric, rtol=1e-14)
    # conservation of energy.  Tolerance looser here because qext and qsca can
    # be very close for weak absorption
    assert_allclose(cabs, (qext - qscat) * geometric, rtol=1e-12)
    assert_allclose(g, mie.calc_g(m, x), rtol=1e-14)

    S1, _ = mie.amplitude_scattering_matrix(m, x, np.array([np.pi]))
    # last axis of S1 is the scattering angle
    S1_back = S1[..., 0]
    assert_allclose(qback * geometric, np.abs(S1_back)**2, rtol=1e-12)
    assert_allclose(cback, np.abs(S1_back)**2, rtol=1e-12)


@pytest.mark.parametrize("m, x", [([1.59/1.33 + 1e-4j], [11.0]),
                                  ([(0.62 + 2.08j)/1.33], [5.0]),
                                  ([1.59/1.33, 1.45/1.33 + 1e-3j],
                                   [5.0, 10.0])])
def test_optical_theorem(m, x):
    """Test that the extinction efficiency equals (4/x^2) Re S(0), the
    optical theorem (B&H eq. 4.76 after substituting Q_ext = C_ext/(pi a^2))

    """
    m = np.array(m)
    x = np.array(x)
    _, qext, _ = mie.calc_efficiencies(m, x)
    S1, S2 = mie.amplitude_scattering_matrix(m, x, np.array([0.0]))
    # S1(0) = S2(0) because pi_n = tau_n = n(n+1)/2 in the forward direction
    # (theta = 0, or mu = cos(theta) = 1; see B&H p. 112).
    assert_allclose(S1[..., 0], S2[..., 0], rtol=1e-12)

    qext_optical_theorem = 4 / x[-1]**2 * S1[..., 0].real
    # both are sums over the same coefficients, so only roundoff errors
    assert_allclose(qext, qext_optical_theorem, rtol=1e-12)


def test_form_factor():
    wavelen = Quantity('658.0 nm')
    radius = Quantity('0.85 um')
    n_matrix = 1.00
    n_particle = 1.59 + 1e-4 * 1.0j
    m = index_ratio(n_particle, n_matrix)
    x = size_parameter(wavelen, n_matrix, radius)

    angles = Quantity(np.linspace(0, 180., 19), 'deg').to("rad").magnitude
    # these values are calculated from MiePlot
    # (http://www.philiplaven.com/mieplot.htm), which uses BHMIE
    iperp_bhmie = np.array([2046.60203864487, 1282.28646423634, 299.631502275208,
                            7.35748912156671, 47.4215270799552, 51.2437259188946,
                            1.48683515673452, 32.7216414263307, 1.4640166361956,
                            10.1634538431238, 4.13729254895905, 0.287316587318158,
                            5.1922111829055, 5.26386476102605, 1.72503962851391,
                            7.26013963969779, 0.918926070270738, 31.5250813730405,
                            93.5508557840006])
    ipar_bhmie = np.array([2046.60203864487, 1100.18673543798, 183.162880455348,
                           13.5427093640281, 57.6244243689505, 35.4490544770251,
                           41.0597781235887, 14.8954859951121, 34.7035437764261,
                           5.94544441735711, 22.1248452485893, 3.75590232882822,
                           10.6385606309297, 0.881297551245856, 16.2259629218812,
                           7.24176462105438, 76.2910238480798, 54.1983836607738,
                           93.5508557840006])

    # MiePlot reports |S2|^2 and |S1|^2, the intensities for incident light
    # polarized parallel and perpendicular to the scattering plane
    ipar = mie.calc_ang_scat(m, x, angles, polarization=mie.X_POLARIZED)
    iperp = mie.calc_ang_scat(m, x, angles, polarization=mie.Y_POLARIZED)
    # squeeze to remove singlet wavelength dimension
    assert_array_almost_equal(ipar[..., 0].squeeze(), ipar_bhmie)
    assert_array_almost_equal(iperp[..., 1].squeeze(), iperp_bhmie)


def test_efficiencies():
    x = np.array([0.01, 0.01778279, 0.03162278, 0.05623413, 0.1, 0.17782794,
                  0.31622777, 0.56234133, 1, 1.77827941, 3.16227766, 5.62341325,
                  10, 17.7827941, 31.6227766, 56.23413252, 100, 177.827941,
                  316.22776602, 562.34132519, 1000])
    # these values are calculated from MiePlot
    # (http://www.philiplaven.com/mieplot.htm), which uses BHMIE
    qext_bhmie = np.array([1.86E-06, 3.34E-06, 6.19E-06, 1.35E-05, 4.91E-05,
                           3.39E-04, 3.14E-03, 3.15E-02, 0.2972833954,
                           1.9411047797, 4.0883764682, 2.4192037463, 2.5962875796,
                           2.097410246, 2.1947770304, 2.1470056626, 2.1527225028,
                           2.0380806126, 2.0334715395, 2.0308028599, 2.0248011731])
    qsca_bhmie = np.array([3.04E-09, 3.04E-08, 3.04E-07, 3.04E-06, 3.04E-05,
                           3.05E-04, 3.08E-03, 3.13E-02, 0.2969918262,
                           1.9401873562, 4.0865768252, 2.4153820014,
                           2.5912825599, 2.0891233123, 2.1818510296,
                           2.1221614258, 2.1131226379, 1.9736114111,
                           1.922984002, 1.8490112847, 1.7303694187])
    qback_bhmie = np.array([3.62498741762823E-10, 3.62471372652178E-09,
                            3.623847844672E-08, 3.62110791613906E-07,
                            3.61242786911475E-06, 3.58482008581018E-05,
                            3.49577114878315E-04, 3.19256234186963E-03,
                            0.019955229811329, 1.22543944129328E-02,
                            0.114985907473273, 0.587724020116958,
                            0.780839362788633, 0.17952369257935,
                            0.068204471161473, 0.314128510891842,
                            0.256455963161882, 3.84713481428992E-02,
                            1.02022022710453, 0.51835427781473,
                            0.331000402174976])

    # wavelen = Quantity('658.0 nm')
    n_matrix = 1.00
    n_particle = 1.59 + 1e-4 * 1.0j
    m = index_ratio(n_particle, n_matrix)

    # TODO vectorize this loop (might need to change how nstop is handled for
    # an array, since the vectorized version will use the largest x
    effs = [mie.calc_efficiencies(m, np.array([[x]])) for x in x]
    q_arr = np.asarray(effs)
    # squeeze to remove singleton dimension corresponding to wavelength
    qsca = q_arr[:,0].squeeze()
    qext = q_arr[:,1].squeeze()
    qback = q_arr[:,2].squeeze()
    # use two decimal places for the small size parameters because MiePlot
    # doesn't report sufficient precision
    assert_array_almost_equal(qsca[0:9], qsca_bhmie[0:9], decimal=2)
    assert_array_almost_equal(qext[0:9], qext_bhmie[0:9], decimal=2)
    # there is some disagreement at 4 decimal places in the cross
    # sections at large x.  Not sure if this points to a bug in the algorithm
    # or improved precision over the bhmie results.  Should be investigated
    # more.
    assert_array_almost_equal(qsca[9:], qsca_bhmie[9:], decimal=3)
    assert_array_almost_equal(qext[9:], qext_bhmie[9:], decimal=3)

    # test backscattering efficiencies (still some discrepancies at 3rd decimal
    # point for large size parameters)
    assert_array_almost_equal(qback, qback_bhmie, decimal=2)


def test_absorbing_materials():
    # test calculations for gold, which has a high imaginary refractive index
    # wavelen = Quantity('658.0 nm')
    n_matrix = 1.00
    n_particle = 0.1425812 + 3.6813284 * 1.0j
    m = index_ratio(n_particle, n_matrix)
    x = np.array([[10.0]])

    angles = Quantity(np.linspace(0, 90., 10), 'deg').to("rad").magnitude
    # these values are calculated from MiePlot
    # (http://www.philiplaven.com/mieplot.htm), which uses BHMIE
    iperp_bhmie = np.array([4830.51401095968, 2002.39671236719,
                            73.6230330613015, 118.676685975947,
                            38.348829860926, 46.0044258298926,
                            31.3142368857685, 31.3709239005213,
                            27.8720309121251, 27.1204995833711])
    ipar_bhmie = np.array([4830.51401095968, 1225.28102200945,
                           216.265206462472, 17.0794942389782,
                           91.4145998381414, 39.0790253214751,
                           24.9801217735053, 53.2319915708624,
                           8.26505988320951, 47.4736966179677])

    # MiePlot reports |S2|^2 and |S1|^2, the intensities for incident light
    # polarized parallel and perpendicular to the scattering plane
    ipar = mie.calc_ang_scat(m, x, angles, polarization=mie.X_POLARIZED)
    iperp = mie.calc_ang_scat(m, x, angles, polarization=mie.Y_POLARIZED)
    # squeeze to remove singlet wavelength dimension
    assert_array_almost_equal(ipar[..., 0].squeeze(), ipar_bhmie)
    assert_array_almost_equal(iperp[..., 1].squeeze(), iperp_bhmie)


def test_multilayer_spheres():
    # test that form factors and cross sections are the same for a
    # non-multilayer particle and for an equivalent multilayer particle.

    # form factor and cross section for non-multilayer
    m = np.array([[1.15]])
    n_sample = 1.5
    wavelen = Quantity('500.0 nm')
    angles = np.linspace(np.pi/2, np.pi, 20)
    radius = Quantity('100.0 nm')
    x = size_parameter(wavelen, n_sample, radius)

    f_parperp = mie.calc_ang_scat(m, x, angles)
    cscat, cext, cabs, cback, asym = mie.calc_cross_sections(m, x)

    # form factor and cross section for a multilayer particle with a core that
    # is the same as the non-multilayer and a shell thickness of zero
    ## layer index ratios, innermost first
    marray = np.array([1.15, 1.15])[np.newaxis, :]
    multi_radius = Quantity(np.array([100.0, 100.0]),'nm')
    xarray = size_parameter(wavelen, n_sample, multi_radius)

    f_parperp_multi = mie.calc_ang_scat(marray, xarray, angles)
    cscat_multi, cext_multi, cabs_multi, cback_multi, asym_multi = \
        mie.calc_cross_sections(marray, xarray)

    # note that these are the nondimensional cross-sections (C * k^2)
    assert_array_almost_equal(f_parperp, f_parperp_multi)
    assert_array_almost_equal(cscat, cscat_multi)
    assert_array_almost_equal(cext, cext_multi)
    assert_array_almost_equal(cabs, cabs_multi)
    assert_array_almost_equal(cback, cback_multi)
    assert_array_almost_equal(asym, asym_multi)

    # form factor and cross section for a multilayer particle with a core that
    # is the same as the non-multilayer and a shell index matched with the
    # medium (vacuum)
    marray2 = np.array([1.15, 1.])[np.newaxis, :]
    multi_radius2 = Quantity(np.array([100.0, 110.0]),'nm')
    xarray2 = size_parameter(wavelen, n_sample, multi_radius2)

    f_parperp_multi2 = mie.calc_ang_scat(marray2, xarray2, angles)
    cscat_multi2, cext_multi2, cabs_multi2, cback_multi2, asym_multi2 = \
        mie.calc_cross_sections(marray2, xarray2)

    # again, we compare the nondimensional cross sections
    assert_array_almost_equal(f_parperp, f_parperp_multi2)
    assert_array_almost_equal(cscat, cscat_multi2)
    assert_array_almost_equal(cext, cext_multi2)
    assert_array_almost_equal(cabs, cabs_multi2)
    assert_array_almost_equal(cback, cback_multi2)
    assert_array_almost_equal(asym, asym_multi2)

    # form factor and cross section for a 3-layer-particle with a core that
    # is the same as the non-multilayer and shell thicknesses of zero
    marray3 = np.array([1.15, 1.15, 1.15])[np.newaxis, :]
    multi_radius3 = Quantity(np.array([100.0, 100.0, 100.0]),'nm')
    xarray3 = size_parameter(wavelen, n_sample, multi_radius3)

    f_parperp_multi3 = mie.calc_ang_scat(marray3, xarray3, angles)
    cscat_multi3, cext_multi3, cabs_multi3, cback_multi3, asym_multi3 = \
        mie.calc_cross_sections(marray3, xarray3)

    # compare the nondimensional cross-sections
    assert_array_almost_equal(f_parperp, f_parperp_multi3)
    assert_array_almost_equal(cscat, cscat_multi3)
    assert_array_almost_equal(cext, cext_multi3)
    assert_array_almost_equal(cabs, cabs_multi3)
    assert_array_almost_equal(cback, cback_multi3)
    assert_array_almost_equal(asym, asym_multi3)

    # form factor and cross section for a 3-layer-particle with a core that
    # is the same as the non-multilayer and a shell index matched with the
    # medium (vacuum)
    marray4= np.array([1.15, 1., 1.])[np.newaxis, :]
    multi_radius4 = Quantity(np.array([100, 110, 120]),'nm')
    xarray4 = size_parameter(wavelen, n_sample, multi_radius4)

    f_parperp_multi4 = mie.calc_ang_scat(marray4, xarray4, angles)
    cscat_multi4, cext_multi4, cabs_multi4, cback_multi4, asym_multi4 = \
        mie.calc_cross_sections(marray4, xarray4)

    # compare the nondimensional cross sections
    assert_array_almost_equal(f_parperp, f_parperp_multi4)
    assert_array_almost_equal(cscat, cscat_multi4)
    assert_array_almost_equal(cext, cext_multi4)
    assert_array_almost_equal(cabs, cabs_multi4)
    assert_array_almost_equal(cback, cback_multi4)
    assert_array_almost_equal(asym, asym_multi4)

def test_multilayer_absorbing_spheres():
    # test that the form factor and cross sections are the same for a real
    # index ratio m and a complex index ratio with a 0 imaginary component
    marray_real = np.array([1.15, 1.2])[np.newaxis, :]
    marray_imag = np.array([1.15 + 0j, 1.2 + 0j])[np.newaxis, :]
    n_sample = 1.5
    wavelen = Quantity('500.0 nm')
    multi_radius = Quantity(np.array([100.0, 110.0]),'nm')
    xarray = size_parameter(wavelen, n_sample, multi_radius)
    angles = np.linspace(np.pi/2, np.pi, 20)

    f_parperp_multi_real = mie.calc_ang_scat(marray_real, xarray, angles)
    f_parperp_multi_imag = mie.calc_ang_scat(marray_imag, xarray, angles)

    cross_sections_multi_real = mie.calc_cross_sections(marray_real, xarray)
    cross_sections_multi_imag = mie.calc_cross_sections(marray_imag, xarray)

    # compare nondimensional cross sections
    assert_array_almost_equal(f_parperp_multi_real, f_parperp_multi_imag)
    assert_array_almost_equal(cross_sections_multi_real[0],
                              cross_sections_multi_imag[0])
    assert_array_almost_equal(cross_sections_multi_real[1],
                              cross_sections_multi_imag[1])
    assert_array_almost_equal(cross_sections_multi_real[2],
                              cross_sections_multi_imag[2])
    assert_array_almost_equal(cross_sections_multi_real[3],
                              cross_sections_multi_imag[3])
    assert_array_almost_equal(cross_sections_multi_real[4],
                              cross_sections_multi_imag[4])


@pytest.mark.parametrize("method", ["fu", "sudiarta"])
@pytest.mark.parametrize("n_particle, n_matrix, wavelen, radius", [
    (1.59, 1.33, Quantity('500.0 nm'), Quantity('200.0 nm')),
    (1.59 + 0.01j, 1.33, Quantity('500.0 nm'), Quantity('200.0 nm')),
    (1.5 + 0.01j, 1.0, Quantity('400.0 nm'), Quantity('150.0 nm'))],
    ids=lambda value: (f"{value.to('nm').magnitude:g}nm"
                       if isinstance(value, Quantity) else None))
def test_cross_sections_fu_sudiarta_nonabsorbing_medium(method, n_particle,
                                                        n_matrix, wavelen,
                                                        radius):
    """Tests that the Fu and Sudiarta cross sections match the Mie cross
    sections when there is no absorption in the medium, for nonabsorbing and
    absorbing particles.

    """
    m = index_ratio(n_particle, n_matrix)
    x = size_parameter(wavelen, n_matrix, radius)
    cscat, cext, cabs, _, _ = mie.calc_cross_sections(m, x)

    nstop = mie._nstop(x)
    coeffs = mie._scatcoeffs(m, x, nstop)
    if method == "fu":
        internal_coeffs = mie._internal_coeffs(m, x, nstop)
        cross_sections = mie._cross_sections_complex_medium_fu(
            *coeffs, *internal_coeffs, m, x)
    else:
        cross_sections = mie._cross_sections_complex_medium_sudiarta(
            *coeffs, x)

    # The Fu and Sudiarta cross sections are calculated from different sums
    # than the Mie cross sections, so they agree only to within rounding error
    # accumulated over the sums. The absorption cross section of a nonabsorbing
    # particle is zero, so we also set an absolute tolerance relative to cext.
    assert_allclose(cross_sections, (cscat, cext, cabs), rtol=1e-13,
                    atol=1e-13*cext.item())


@pytest.mark.parametrize("method", ["fu", "sudiarta"])
@pytest.mark.parametrize("n_particle", [1.5, 1.0])
@pytest.mark.parametrize("n_medium", [1.33 + 1e-4j, 1.33 + 0.01j, 1.33 + 0.5j])
@pytest.mark.parametrize("radius", [5.0, 200.0, 10000.0])
def test_cross_sections_fu_sudiarta_nonabsorbing_particle(method, n_particle,
                                                          n_medium, radius):
    """Tests that the Fu and Sudiarta absorption cross sections of a
    nonabsorbing particle (or a void) in an absorbing medium are zero. These
    methods calculate the absorption from the net flux through the surface of
    the particle, which is zero when the particle does not absorb.

    """
    wavelen = Quantity('500.0 nm')
    m = index_ratio(n_particle, n_medium)
    x = size_parameter(wavelen, n_medium, Quantity(radius, 'nm'))

    nstop = mie._nstop(np.abs(x))
    coeffs = mie._scatcoeffs(m, x, nstop)
    if method == "fu":
        internal_coeffs = mie._internal_coeffs(m, x, nstop)
        cabs = mie._cross_sections_complex_medium_fu(
            *coeffs, *internal_coeffs, m, x)[2]
    else:
        cabs = mie._cross_sections_complex_medium_sudiarta(*coeffs, x)[2]

    # Because the absorption is a difference of fluxes that cancel, it is zero
    # to within rounding error. We therefore need an absolute tolerance, scaled
    # to the size of the particle. We test the absorption efficiency (cabs
    # divided by the dimensionless geometrical cross section pi |x|^2). Claude
    # finds |Q_abs| up to 1e-13 for these cases.
    assert_allclose(cabs/(np.pi*np.abs(x)**2), 0, atol=1e-12)


@pytest.mark.parametrize("n_medium", [1.33, 1.33 + 1e-5j,
                                      1.33 + 0.1j, 1.33 + 1j])
@pytest.mark.parametrize("material, n_particle, wavelen, radius",
                         ABSORBING_PARTICLES,
                         ids=lambda value: (f"{value.to('nm').magnitude:g}nm"
                                            if isinstance(value, Quantity)
                                            else None))
def test_cross_sections_fu_sudiarta_absorbing_particle(material, n_particle,
                                                       wavelen, radius,
                                                       n_medium):
    """Tests that the Fu and Sudiarta methods give the same cross sections for
    strongly absorbing particles in nonabsorbing, weakly absorbing, and
    strongly absorbing media. Fu's method evaluates the Riccati-Bessel function
    psi_n at the particle's complex size parameter, which can have a large
    imaginary part, whereas Sudiarta's method does not.

    Written with help from Claude Opus 5.5.

    """
    m = index_ratio(n_particle, n_medium)
    x = size_parameter(wavelen, n_medium, radius)

    nstop = mie._nstop(np.abs(x))
    coeffs = mie._scatcoeffs(m, x, nstop)
    internal_coeffs = mie._internal_coeffs(m, x, nstop)

    cross_sections_fu = mie._cross_sections_complex_medium_fu(
        *coeffs, *internal_coeffs, m, x)
    cross_sections_sudiarta = mie._cross_sections_complex_medium_sudiarta(
        *coeffs, x)

    assert_allclose(cross_sections_fu, cross_sections_sudiarta, rtol=1e-12)


def test_incident_power_factor():
    """Tests that F(u) = [1 + (u - 1) exp(u)]/u^2 matches its Taylor expansion
    at small u, where the closed form loses precision, and that the series and
    the closed form agree where the calculation switches between them (u = 1).
    """
    # F(u) = 1/2 + u/3 + u^2/8 + O(u^3).  At u <= 1e-6, the neglected terms are
    # less than 1e-19 relative to F, so the tolerance is set by rounding.
    u = np.array([0, 1e-12, 1e-6])
    assert_allclose(mie._incident_power_factor(u), 1/2 + u/3 + u**2/8,
                    rtol=1e-15)

    # Near u = 1, the closed form has no significant cancellation, and the
    # truncation error of the series is below rounding, so both should agree to
    # within a few rounding errors
    u = np.array([1 - 1e-9, 1 + 1e-9])
    closed_form = (1 + (u - 1) * np.exp(u)) / u**2
    assert_allclose(mie._incident_power_factor(u), closed_form, rtol=1e-14)


def test_pis_taus():
    '''
    Checks that the vectorized pis_and_taus matches the scalar pis_and_taus
    '''

    # number of terms to keep
    nstop = 3

    # check that result for a vector input matches the result for a scalar input
    theta = np.pi/4
    pis, taus = mie._pis_and_taus(nstop,theta)
    pis_v, taus_v = mie._pis_and_taus(nstop, np.array(theta))

    assert_almost_equal(pis, pis_v)
    assert_almost_equal(taus, taus_v)

   # check that result for a vector input matches the result for a scalar input
   # for a theta 1d array
    theta = np.array([np.pi/4, np.pi/2, np.pi/3])
    pis_v, taus_v = mie._pis_and_taus(nstop, theta)
    pis = np.zeros((len(theta), nstop))
    taus = np.zeros((len(theta), nstop))
    for i in range(len(theta)):
        pis[i,:], taus[i,:] = mie._pis_and_taus(nstop, theta[i])

    assert_almost_equal(pis, pis_v)
    assert_almost_equal(taus, taus_v)

    # check that result for a vector input matches the result for a scalar input
    # for a theta 2d array
    theta = np.array([[np.pi/4, np.pi/2, np.pi/3],[np.pi/6, np.pi/4, np.pi/2]])
    pis_v, taus_v = mie._pis_and_taus(nstop, theta)
    pis = np.zeros((theta.shape[0], theta.shape[1], nstop))
    taus = np.zeros((theta.shape[0], theta.shape[1], nstop))
    for i in range(theta.shape[0]):
        for j in range(theta.shape[1]):
            pis[i,j,:], taus[i,j,:] = mie._pis_and_taus(nstop, theta[i,j])

    assert_almost_equal(pis, pis_v)
    assert_almost_equal(taus, taus_v)


def test_differential_cross_section():
    """Tests that the differential cross-sections from calc_ang_scat() are the
    same with and without kd for a non-absorbing medium, since the attenuation
    factor is then unity.

    """
    # set parameters
    wavelen = Quantity("400.0 nm")
    n_particle = 1.5
    n_matrix = 1.0
    radius = Quantity(150.0, "nm")
    theta = np.linspace(0, np.pi, 1000)
    distance = Quantity(10000.0, "nm")

    m = index_ratio(n_particle, n_matrix)
    k = 2*np.pi*n_matrix/wavelen
    x = size_parameter(wavelen, n_matrix, radius)

    # With far-field Mie solutions
    I_parperp = mie.calc_ang_scat(m, x, theta)

    # With Mie solutions at surface of particle (but neglecting near-fields)
    kd = (k*distance).to("").magnitude
    I_parperp_kd = mie.calc_ang_scat(m, x, theta, kd=kd)

    # the attenuation factor is exactly 1, so the results should be equal
    assert_equal(I_parperp_kd, I_parperp)


def near_field_intensity(m, x, thetas, kd):
    """Components of the scattered intensity for unpolarized light, including
    the near fields, from the radial component of the Poynting vector,
    multiplied by |kd|^2 so that the results can be dimensionalized by
    multiplying by 1/|k|^2.

    This calculation was formerly an option (near_field=True) of
    diff_scat_intensity(), and the fields were calculated by
    _scat_fields_complex_medium(). We keep it here to test that the scattering
    cross sections of Fu and Sudiarta in an absorbing medium include the near
    fields. We didn't use the near-field intensity because, as Annie noted in
    the docstring for diff_scat_intensity(): "Often, the full solutions that
    include the near fields aren't wanted, for example when the total cross
    section calculation includes the structure factor, and the combination of
    the angle-dependent differential cross section multiplied by the structure
    factor gives very high cross sections at the surface of the particle."

    """
    nstop = mie._nstop(x.max())
    n = np.arange(1, nstop + 1)
    al, bl = mie._scatcoeffs(m, x, nstop)
    # add an axis for theta before the axis for order
    al = al[..., np.newaxis, :]
    bl = bl[..., np.newaxis, :]
    pis, taus = mie._pis_and_taus(nstop, thetas)
    En = 1j**n * (2*n + 1) / (n*(n + 1))

    # spherical Hankel function h_n(kd) = xi_n(kd)/kd and [kd h_n(kd)]'/kd,
    # where xi_n is the Riccati-Bessel function and xi_n' = xi_{n-1} - n h_n
    kd = np.atleast_1d(kd)[..., np.newaxis]
    _, xi = mie_specfuncs.riccati_psi_xi(kd, nstop)
    hn = xi[..., 1:]/kd
    hn_deriv = (xi[..., :-1] - n*hn)/kd
    # add an axis for theta before the axis for order
    hn = hn[..., np.newaxis, :]
    hn_deriv = hn_deriv[..., np.newaxis, :]

    # scattered fields in the scattering-plane basis (B&H eqs. 4.45 and 4.50),
    # omitting the incident field amplitude, the factors cos(phi) and sin(phi),
    # and the factor k/(omega mu) in the magnetic field
    Es_theta = np.sum(En*(1j*al*taus*hn_deriv - bl*pis*hn), axis=-1)
    Es_phi = np.sum(En*(-1j*al*pis*hn_deriv + bl*taus*hn), axis=-1)
    Hs_theta = np.sum(En*(1j*bl*taus*hn_deriv - al*pis*hn), axis=-1)
    Hs_phi = np.sum(En*(1j*bl*pis*hn_deriv - al*taus*hn), axis=-1)

    # Because the magnetic fields omit k/(omega mu), the radial Poynting
    # vector carries a factor conj(k)/(omega mu).  Dividing by the incident
    # intensity at the center, which carries Re(k)/(omega mu), leaves
    # conj(k)/Re(k), which is conj(kd)/Re(kd) because d is real.
    factor = np.conj(kd)/kd.real
    # calculate intensity and multiply by |kd|^2 so that resulting
    # values can be dimensionalized by multiplying by 1/|k|^2
    I_par = (factor * Es_theta * np.conj(Hs_phi)).real * np.abs(kd)**2
    I_perp = (-factor * Es_phi * np.conj(Hs_theta)).real * np.abs(kd)**2

    # for unpolarized light, half the incident intensity is in each
    # polarization channel
    return np.stack([I_par, I_perp], axis=-1) / 2


# The value for the weakly absorbing case changed by -3e-7 when the incident
# power factor at small Im(kd) was evaluated instead of set to its limit.
@pytest.mark.parametrize("n_matrix, distance, cscat_old", [
    (1.0, Quantity(10000.0, 'nm'), Quantity(0.15417313385938064, "um^2")),
    (1.0 + 1e-7j, Quantity(150.0, 'nm'),
     Quantity(0.1541730572757398, "um^2"))])
def test_integrated_intensity_nonabsorbing_limit(n_matrix, distance,
                                                 cscat_old):
    """Tests that integrating the intensity from calc_ang_scat() with kd gives
    the Mie scattering cross section when there is no absorption, or almost no
    absorption, in the medium.
    """
    wavelen = Quantity('400.0 nm')
    n_particle = 1.5 + 0.01j
    radius = Quantity(150.0, 'nm')
    theta = np.linspace(0, np.pi, 1000)

    m = index_ratio(n_particle, n_matrix)
    k = 2*np.pi*n_matrix/wavelen
    x = size_parameter(wavelen, n_matrix, radius)
    cscat_mie = mie.calc_cross_sections(m, x)[0]

    kd = (k*distance).to("").magnitude
    I_parperp = mie.calc_ang_scat(m, x, theta, kd=kd)
    cscat = mie.integrate_intensity(I_parperp, theta, kd,
                                    polarization=mie.UNPOLARIZED)
    cscat_dimensional = (cscat/np.abs(k)**2).to("um^2")

    # check that intensity equations without the asymptotic form of the
    # spherical Hankel equations (because they simplify when the fields are
    # multiplied by their conjugates to get the intensity) match the old result
    # before simplifying. We reduced the tolerance from 1e-15 to 1e-13 to avoid
    # failing tests from rounding errors introduced by changing special
    # function implementations
    assert_allclose(cscat_dimensional.magnitude, cscat_old.magnitude,
                    rtol=1e-13)

    # the integration over theta uses the trapezoid rule on 1000 points, which
    # gives a relative error of 3e-6
    assert_allclose(cscat, cscat_mie, rtol=1e-5)


def test_integrate_intensity_weakly_absorbing_medium():
    """Tests that in a weakly absorbing medium, integrate_intensity() divides
    the integrated intensity by 2F(u), where u = 2 Im(kd) and F(u) accounts for
    the attenuation of the incident beam across the sphere (see
    _incident_power_factor()).
    """
    m = np.array([[1.5/1.33]])
    x = np.array([[3.0]])
    theta = np.linspace(0, np.pi, 100)
    dscat = mie.calc_ang_scat(m, x, theta)
    sigma_nonabsorbing = mie.integrate_intensity(dscat, theta,
                                                 polarization=mie.UNPOLARIZED)

    # values of Im(kd) on both sides of 1e-6
    u = np.array([1e-8, 1e-6, 2e-6, 1e-5, 1e-4])
    kd = 10 + 0.5j*u
    sigma = mie.integrate_intensity(dscat, theta, kd,
                                    polarization=mie.UNPOLARIZED)

    # F(u) = 1/2 + u/3 + u^2/8 + u^3/30 + O(u^4).  At u <= 1e-4, the neglected
    # terms are less than 1e-18 relative to F, so the tolerance is set by
    # rounding.
    F = 1/2 + u/3 + u**2/8 + u**3/30
    assert_allclose(sigma/sigma_nonabsorbing, 1/(2*F), rtol=1e-14)


@pytest.mark.parametrize("n_matrix", [1.0 + 0.001j, 1.33 + 0.2j])
def test_near_field_flux_absorbing_medium(n_matrix):
    """Tests that integrating the radial component of the Poynting vector of
    the scattered field, including the near fields, over the particle surface
    gives the Sudiarta scattering cross section in an absorbing medium. (The
    Fu cross section agrees with Sudiarta's; see
    test_cross_sections_fu_sudiarta_absorbing_particle().)

    """
    wavelen = Quantity('400.0 nm')
    n_particle = 1.5 + 0.01j
    radius = Quantity(150.0, 'nm')
    theta = np.linspace(0, np.pi, 10000)

    m = index_ratio(n_particle, n_matrix)
    k = 2*np.pi*n_matrix/wavelen
    x = size_parameter(wavelen, n_matrix, radius)
    coeffs = mie._scatcoeffs(m, x, mie._nstop(np.abs(x)))
    cscat_sudiarta = mie._cross_sections_complex_medium_sudiarta(*coeffs,
                                                                 x)[0]

    kd = (k*radius).to("").magnitude
    I_parperp = near_field_intensity(m, x, theta, kd)
    cscat = mie.integrate_intensity(I_parperp, theta, kd,
                                    polarization=mie.UNPOLARIZED)

    # the integration over theta uses the trapezoid rule on 10000 points,
    # which gives a relative error of 3e-8
    assert_allclose(cscat, cscat_sudiarta, rtol=1e-6)


@pytest.mark.parametrize("n_particle", [1.5, 1.9 + 0.6j, 1.0])
def test_extinction_quasistatic_absorbing_medium(n_particle):
    """Tests that the extinction cross section of a small sphere in an
    absorbing medium reduces to the dipole (first-order) term of the series in
    eq. 11 of Bohren and Gilra, J. Colloid Interface Sci. 72, 215 (1979). The
    extinction cross section per unit particle volume in the dipole limit is
    given by the equation that precedes eq. 12:

        C_ext/V = 3 Im(k beta),   beta = (m^2 - 1)/(m^2 + 2),

    where V is the volume of the sphere and k = 2 pi n_2 / lambda is the
    complex wavenumber in the medium. In terms of the size parameter x, the
    dimensionless cross section in the dipole (quasistatic) limit is
    |k|^2 C_ext = 4 pi |x|^2 Im(x beta).

    As Bohren and Gilra note, the extinction cross-section can be negative. For
    example, a void (n_particle = 1.0) should have negative extinction.

    Note also that this test is not an independent test of extinction in an
    absorbing medium, since it assumes that eq. 11 of Bohren and Gilra is
    correct. For an independent test, see test_extinction_plane_detector().

    """
    n_matrix = 1.33 + 0.133j
    m = np.array([n_particle/n_matrix])
    x = np.array([0.01*n_matrix/n_matrix.real])
    beta = (m**2 - 1)/(m**2 + 2)
    cext = mie.calc_cross_sections(m, x)[1]
    cext_quasistatic = 4*np.pi*np.abs(x)**2*np.imag(x*beta)
    # The leading correction to the quasistatic limit is of order x^2. Claude
    # finds a relative deviation of up to 5e-5 for these particles at
    # Re(x) = 0.01, and it decreases as Re(x)^2.
    assert_allclose(cext, cext_quasistatic, rtol=1e-4)


@pytest.mark.parametrize("n_particle, n_matrix, radius", [
    (1.5 + 0.01j, 1.33 + 0.05j, 150.0),
    (1.0, 1.33 + 0.05j, 150.0),
    (1.5, 1.33 + 0.2j, 150.0),
    ([1.5, 1.2 + 0.01j], 1.33 + 0.05j, [100.0, 150.0])])
def test_extinction_plane_detector(n_particle, n_matrix, radius):
    """Tests that the extinction cross section in an absorbing medium equals
    the power that the particle removes from the incident beam at a distant
    plane detector, divided by the incident intensity at the detector.

    This is the definition of extinction from which B&H sec. 3.4 derive the
    optical theorem; they evaluate the integral of the interference term in the
    Poynting vector over the detector using a stationary-phase approximation.
    Here, the goal is to test that calc_cross_sections() calculates the correct
    extinction cross section in absorbing media, where the validity of the
    stationary-phase approximation for a complex wavenumber has been disputed
    [Mishchenko, Opt. Express 15(20): 13188 (2007)]. Accordingly, this test
    evaluates the integral by brute-force numerical quadrature without using
    the approximation.

    In an absorbing medium, the interference term decays with distance rho
    from the axis, because the scattered wave travels farther through the
    medium than the incident wave does.  The integral over the infinite plane
    therefore converges, and we need to integrate only out to the value of rho
    where the integrand is negligible.  In a nonabsorbing medium the integrand
    oscillates without decaying, so it is not possible to use this
    test for a nonabsorbing medium (test_optical_theorem() covers that case).

    """
    wavelen = Quantity('400.0 nm')
    m = index_ratio(np.array(n_particle), n_matrix)
    x = size_parameter(wavelen, n_matrix, Quantity(np.array(radius), 'nm'))
    cext = mie.calc_cross_sections(m, x)[1]

    # The detector is far enough away that kz >> 1 and z >> radius, so that
    # the scattered fields have their far-field forms.
    k = (2*np.pi*n_matrix/wavelen).to('1/nm').magnitude
    z = Quantity('5.0 m').to('nm').magnitude
    # The scattered wave reaching the detector at a distance rho from the axis
    # travels an extra path r - z (about rho^2/2z) relative to the incident
    # wave, so the interference term decays as exp(-Im(k) rho^2/2z).  We
    # integrate out to where this factor is exp(-30).  Because
    # rho_max/z goes to 0 as z increases, the detector subtends a vanishing
    # solid angle, as in the usual definition of extinction (B&H sec. 3.4).
    rho = np.linspace(0, np.sqrt(60*z/k.imag), 20001)
    r = np.sqrt(z**2 + rho**2)
    theta = np.arctan2(rho, z)
    cos_theta = z/r
    S1, S2 = mie.amplitude_scattering_matrix(m, x, theta)

    # Far-field scattered electric field for x-polarized incident light, in
    # terms of S1 and S2 (B&H p. 111, the equations above eq. 4.74), written
    # relative to the incident field at the detector, exp(ikz), as in B&H eq.
    # 4.75.  The spherical-wave prefactor uses r - z = rho^2/(r + z) to avoid
    # cancellation.
    A = np.exp(1j*k*rho**2/(r + z))/(-1j*k*r)
    # x component of the scattered electric field and y component of the
    # scattered magnetic field, from
    #   E_x = E_theta cos(theta) cos(phi) - E_phi sin(phi)
    #   H_y = H_theta cos(theta) sin(phi) + H_phi cos(phi),
    # averaged analytically over the azimuthal angle phi, which replaces
    # cos(phi)^2 and sin(phi)^2 by 1/2.  The magnetic field is k/(omega mu)
    # times r_hat x E (B&H eq. 4.59).  We set omega mu = 1, because it cancels
    # between the flux and the incident intensity.
    Esx = A*(S2*cos_theta + S1)/2
    Hsy = k*A*(S2 + S1*cos_theta)/2

    # z component of the interference term of the Poynting vector,
    # (1/2) Re(E_i x H_s* + E_s x H_i*), with E_i = x and H_i = k y
    # (B&H eq. 3.35)
    flux = 0.5*np.real(np.conj(Hsy) + np.conj(k)*Esx)
    # The interference term reduces the power reaching the detector, so the
    # power removed by the particle is minus its integral over the plane.
    power_removed = -np.trapezoid(flux*2*np.pi*rho, rho, axis=-1)
    # incident intensity at the detector, (1/2) Re(E_i x H_i*) . z_hat
    incident_intensity = 0.5*np.real(np.conj(k))
    cext_detector = power_removed/incident_intensity * np.abs(k)**2

    # Quadrature error dominates, up to 2e-5 (as measured by Claude)
    assert_allclose(cext, cext_detector, rtol=1e-4)


def test_multilayer_complex_medium():
    # test that the form factor and cross sections are the same for a real
    # index ratio m and a complex index ratio with a 0 imaginary component
    marray = np.array([1.15, 1.2])[np.newaxis, :]
    n_sample = 1.5 + 0j
    wavelen = Quantity('500.0 nm')
    multi_radius = Quantity(np.array([100, 110]),'nm')
    xarray = size_parameter(wavelen, n_sample, multi_radius)
    angles = np.linspace(0, np.pi, 10000)
    distance = Quantity(100000000.0,'nm')
    k =  2*np.pi*n_sample/wavelen
    kd = (k*distance).to("").magnitude

    # With far-field Mie solutions
    cscat_real = mie.calc_cross_sections(marray, xarray)[0]

    # with imag solutions
    I_parperp = mie.calc_ang_scat(marray, xarray, angles, kd=kd)
    cscat_imag = mie.integrate_intensity(I_parperp, angles, kd,
                                         polarization=mie.UNPOLARIZED)

    cscat_imag_dimensional = (cscat_imag/np.abs(k)**2).to("nm^2")

    # check that intensity equations without the asymptotic form of the spherical
    # Hankel equations (because they simplify when the fields are multiplied by
    # their conjugates to get the intensity) matches old result before simplifying
    cscat_imag_old = Quantity(6275.240019849266, "nm^2")
    assert_allclose(cscat_imag_dimensional.magnitude, cscat_imag_old.magnitude)
    assert_allclose(cscat_real, cscat_imag)


def mie_sphere():
    """m and x for the sphere used in the polarization tests"""
    wavelen = Quantity('658.0 nm')
    radius = Quantity('0.85 um')
    m = index_ratio(1.59 + 1e-4j, 1.00)
    x = size_parameter(wavelen, 1.00, radius)
    return m, x


def test_calc_ang_scat_polarization_weights():
    """Test that the components of the scattered intensity as a function of
    phi are |S2|^2 and |S1|^2 weighted by the intensity of the incident field
    polarized parallel and perpendicular to the scattering plane (B&H p. 62)

    """
    m, x = mie_sphere()
    thetas = np.linspace(0.1, 3.0, 7)
    phis = np.linspace(0, 2*np.pi, 37)
    cos2 = np.cos(phis)**2
    sin2 = np.sin(phis)**2

    S1, S2 = mie.amplitude_scattering_matrix(m, x, thetas)
    intensity = np.stack([np.abs(S2)**2, np.abs(S1)**2], axis=-1)

    def weights(polarization):
        result = mie.calc_ang_scat(m, x, thetas, phis=phis,
                                   polarization=polarization)
        assert result.shape == (1, thetas.size, phis.size, 2)
        # dividing by |S2|^2 and |S1|^2 leaves the weights
        return result / intensity[..., np.newaxis, :]

    def assert_weights(actual, desired):
        # The weights are of order 1 and pass through zero, so we use an
        # absolute tolerance of about 10 times the double-precision roundoff
        # (2.2e-16). Then broadcast over theta.
        assert_allclose(actual, np.broadcast_to(desired, actual.shape),
                        rtol=0, atol=2e-15)

    # x-polarized light
    assert_weights(weights(mie.X_POLARIZED)[..., 0], cos2)
    assert_weights(weights(mie.X_POLARIZED)[..., 1], sin2)

    # should get same results when we specify an unnormalized Jones vector
    assert_weights(weights((2, 0)), weights(mie.X_POLARIZED))

    # y-polarized light
    assert_weights(weights(mie.Y_POLARIZED)[..., 0], sin2)
    assert_weights(weights(mie.Y_POLARIZED)[..., 1], cos2)

    # weights should sum to 1 for elliptically polarized light
    assert_weights(weights((0.3 - 0.2j, 1.1 + 0.4j)).sum(axis=-1), 1)

    # unpolarized and circularly polarized light are split equally between
    # the two polarizations at all phi
    assert_weights(weights(mie.UNPOLARIZED), 0.5)
    assert_weights(weights((1, 1j)), 0.5)

    # test that the default is unpolarized light
    assert_equal(mie.calc_ang_scat(m, x, thetas, phis=phis),
                 mie.calc_ang_scat(m, x, thetas, phis=phis,
                                   polarization=mie.UNPOLARIZED))


def test_calc_ang_scat_without_phis():
    """Test that without phis, calc_ang_scat() gives the components of the
    scattered intensity in the x-z plane (phi = 0)

    """
    m, x = mie_sphere()
    thetas = np.linspace(0, np.pi, 7)
    S1, S2 = mie.amplitude_scattering_matrix(m, x, thetas)
    zero = np.zeros_like(thetas)[np.newaxis]

    # for x-polarized light, all of the scattered light should be polarized
    # parallel to the scattering plane
    assert_equal(mie.calc_ang_scat(m, x, thetas, polarization=mie.X_POLARIZED),
                 np.stack([np.abs(S2)**2, zero], axis=-1))
    # for y-polarized light, all of the scattered light should be polarized
    # perpendicular to the scattering plane
    assert_equal(mie.calc_ang_scat(m, x, thetas, polarization=mie.Y_POLARIZED),
                 np.stack([zero, np.abs(S1)**2], axis=-1))
    # for unpolarized light, half the incident intensity should be in each
    # polarization (the default is unpolarized light)
    assert_equal(mie.calc_ang_scat(m, x, thetas),
                 np.stack([np.abs(S2)**2, np.abs(S1)**2], axis=-1) / 2)

    # should get same results when explicitly specifying phi = 0
    phis = np.array([0.0])
    for polarization in [mie.X_POLARIZED, (1, 1j), mie.UNPOLARIZED]:
        assert_equal(mie.calc_ang_scat(m, x, thetas,
                                       polarization=polarization),
                     mie.calc_ang_scat(m, x, thetas, phis=phis,
                                       polarization=polarization)[..., 0, :])


def test_calc_ang_scat_phi_broadcasting():
    """Test that calc_ang_scat() broadcasts over wavelength, with azimuthal
    angles that depend on wavelength

    """
    wavelen = Quantity(np.array([400.0, 500.0, 600.0]), 'nm')
    radius = Quantity('0.25 um')
    # index_ratio() returns shape (1, 1); make same for each wavelength
    m = index_ratio(1.59 + 1e-4j, 1.00).repeat(3, axis=0)
    x = size_parameter(wavelen, 1.00, radius)
    thetas = np.linspace(0, np.pi, 11)
    # different set of phis for each wavelength
    phis = np.linspace(0, 2*np.pi, 7) + np.array([[0.0], [0.1], [0.2]])

    result = mie.calc_ang_scat(m, x, thetas, phis=phis,
                               polarization=mie.X_POLARIZED)
    assert result.shape == (3, thetas.size, 7, 2)

    # test that vectorized results match those of loop
    for i in range(3):
        # [[i]] preserves the wavelength dimension
        result_i = mie.calc_ang_scat(m[[i]], x[[i]], thetas, phis=phis[i],
                                     polarization=mie.X_POLARIZED)
        assert_equal(result[[i]], result_i)


@pytest.mark.parametrize("polarization",
                         [mie.X_POLARIZED, mie.Y_POLARIZED, (1, 1j),
                          mie.UNPOLARIZED],
                         ids=["x", "y", "circular", "unpolarized"])
def test_integrate_intensity_polarization(polarization):
    """Test that integrating the intensity as a function of theta and phi
    gives the scattering cross section for unpolarized light. The scattering
    cross section of a sphere does not depend on the polarization of the
    incident light.

    """
    m, x = mie_sphere()
    thetas = np.linspace(0, np.pi, 500)
    phis = np.linspace(0, 2*np.pi, 101)

    intensity = mie.calc_ang_scat(m, x, thetas)
    cscat_unpolarized = mie.integrate_intensity(intensity, thetas,
                                                polarization=mie.UNPOLARIZED)

    intensity_2d = mie.calc_ang_scat(m, x, thetas, phis=phis,
                                     polarization=polarization)
    cscat = mie.integrate_intensity(intensity_2d, thetas, phis=phis,
                                    polarization=polarization)

    # Because both integrations use the same quadrature in theta, and the
    # trapezoidal rule integrates cos^2(phi) and sin^2(phi) over a full period
    # exactly, the results should agree to within roundoff (largest error is
    # 4e-16)
    assert_allclose(cscat, cscat_unpolarized, rtol=1e-14)


def test_integrate_intensity_partial_phi():
    """Test that integrating the intensity for unpolarized light over part of
    the azimuthal range gives the corresponding fraction of the integral over
    the full range (intensity for unpolarized light does not depend on phi).

    """
    m, x = mie_sphere()
    thetas = np.linspace(0, np.pi, 500)
    intensity = mie.calc_ang_scat(m, x, thetas)

    full = mie.integrate_intensity(intensity, thetas,
                                   polarization=mie.UNPOLARIZED)
    # the integrals of cos^2(phi) and sin^2(phi) over this range differ, so the
    # test fails if the parallel and perpendicular intensities are weighted as
    # for polarized light
    phi_min, phi_max = 0, np.pi/3
    partial = mie.integrate_intensity(intensity, thetas,
                                      polarization=mie.UNPOLARIZED,
                                      phi_min=phi_min,
                                      phi_max=phi_max)

    # only roundoff errors should be present, since quadrature is the same in
    # both calls
    assert_allclose(partial, full * (phi_max - phi_min)/(2*np.pi), rtol=1e-14)

    # Test that numerical integration over phi gives the same result. Because
    # the trapezoidal rule is exact for an intensity that does not depend on
    # phi, two values of phi suffice
    phis = np.array([phi_min, phi_max])
    intensity_2d = mie.calc_ang_scat(m, x, thetas, phis=phis)
    partial_2d = mie.integrate_intensity(intensity_2d, thetas, phis=phis,
                                         polarization=mie.UNPOLARIZED)
    assert_allclose(partial_2d, partial, rtol=1e-14)


def test_polarization_errors():
    """Test that calc_ang_scat() and integrate_intensity() raise exceptions
    for invalid polarization states, and that integrate_intensity() raises
    exceptions for intensities that cannot be integrated correctly

    """
    m, x = mie_sphere()
    thetas = np.linspace(0, np.pi, 19)
    phis = np.linspace(0, 2*np.pi, 13)
    intensity = mie.calc_ang_scat(m, x, thetas)
    intensity_2d = mie.calc_ang_scat(m, x, thetas, phis=phis)

    # polarization is not given
    with pytest.raises(TypeError):
        mie.integrate_intensity(intensity, thetas)

    # polarization states that aren't Jones vectors or aren't normalizable
    for polarization in ["polarized", (1, 0, 0), 1.0, (0, 0), (0j, 0j)]:
        with pytest.raises(ValueError):
            mie.integrate_intensity(intensity, thetas,
                                    polarization=polarization)
        with pytest.raises(ValueError):
            mie.calc_ang_scat(m, x, thetas, polarization=polarization)

    # dscat does not contain dependence on phi when polarization is specified
    with pytest.raises(ValueError):
        mie.integrate_intensity(intensity, thetas,
                                polarization=mie.X_POLARIZED)

    # shapes don't match
    with pytest.raises(ValueError):
        mie.integrate_intensity(intensity_2d, thetas,
                                polarization=mie.UNPOLARIZED)
    with pytest.raises(ValueError):
        mie.integrate_intensity(intensity, thetas, phis=phis,
                                polarization=mie.X_POLARIZED)


def test_dwell_time_and_energy():
    #Test that the dwell time function matches example given in
    #Lagendijk and van Tiggelen, Physics Reports 270 (1996) 143-215 pg 169
    #The example given is for 440 nm titania particles in vacuum,
    #where:
    #
    #size parameter: x = 4.59
    #radius = 220 nm
    #c = speed of light in vacuum
    #
    #and the dwell time can be expressed as:
    #
    #td = 850*(220 nm)/ c
    #
    #so the corresponding distance travelled in a vacuum is:
    #distance = c*td ~ 190 um

    # parameters given in  Lagendijk and van Tiggelen
    radius = Quantity('220.0 nm')
    n_medium = 1.0
    n_particle = 2.73
    c = Quantity(2.99792e8,'m/s')
    x = np.array([[4.59]])
    m = np.array([[2.73]])
    wavelen = 2*np.pi*radius*n_medium/x
    wavelen_media = 2*np.pi*radius/x

    dwell_time = mie.calc_dwell_time(radius,
                                    n_medium,
                                    n_particle,
                                    wavelen)


    nstop = mie._nstop(x)
    gamma_n, An = mie._time_coeffs(m, x, nstop)
    n = np.arange(1,nstop+1)
    y = m*x
    W_star_calc = 3/4*np.sum((2*n + 1)/y**2 *gamma_n*(1+An**2-n*(n+1)/y**2))
    W_star_reported = 2500

    W_reported = 2500*4/3*np.pi*radius**3
    W_reported = W_reported.to('um^3')

    # calculate the energy contained in sphere
    W_calc = mie.calc_energy(radius, n_medium, m, x, nstop)
    W_calc = W_calc.to('um^3')

    cscat_reported = 3.9*np.pi*radius**2
    cscat_reported = cscat_reported.to('um^2')
    cscat_calc = mie.calc_cross_sections(m, x)[0]
    k = 2*np.pi/wavelen_media
    cscat_calc = cscat_calc/k**2
    cscat_calc = cscat_calc.to('um^2')

    distance_reported = Quantity('190.0 um')
    distance_calc = dwell_time*c
    distance_calc = distance_calc.to('um')

    # squeeze to remove singlet wavelength dimension on calculated values
    assert_allclose(cscat_calc.squeeze().magnitude,
                    cscat_reported.magnitude, rtol=1e-2)
    assert_allclose(np.real(W_star_calc).squeeze(), W_star_reported, rtol=1e-1)
    assert_allclose(np.real(W_calc.magnitude).squeeze(),
                    W_reported.magnitude, rtol=1e-1)
    assert_allclose(np.real(distance_calc.magnitude).squeeze(),
                    distance_reported.magnitude, rtol=1e-1)


# Sample results from W. J. Wiscombe, "Mie Scattering Calculations: Advances in
# Technique and Fast, Vector-speed Computer Codes," NCAR Technical Note
# NCAR/TN-140+STR (1979), Appendix III, pp. A22-A29, computed with his MIEV1
# code and rounded (by Wiscombe) to 6 significant digits.  MIEV1 is a variant
# of MIEV0 with some optimizations for the Cray.  Each entry is
#     (m, x, Qext, Qsca, g, S1(0 deg), S1(180 deg))
# using Wiscombe's conventions, in which the refractive index is m = n - ik,
# and the amplitude scattering matrix elements are the complex conjugates of
# those in Bohren & Huffman (and pymie). These values were transcribed by
# Claude Opus 5.5 from the Technical Note. There is much more data in the
# report, but it is for intermediate angles.
WISCOMBE_DATA = [
    (1.5, 10.0, 2.881999, 2.881999, 0.742913,
     72.0500+4.16662j, 4.32164+4.86827j),
    (1.5, 100.0, 2.094388, 2.094388, 0.818246,
     5235.97-367.988j, 40.7669+51.7546j),
    (1.5, 1000.0, 2.013945, 2.013945, 0.827882,
     503486-8361.82j, 565.233+1502.09j),
    (1.5, 5000.0, 2.008650, 2.008650, 0.829592,
     1.25541e7-67229.4j, -14562.5-5071.55j),
    (1.5-0.1j, 10.0, 2.459791, 1.235144, 0.922350,
     61.4948-3.17799j, 1.49343+0.296366j),
    (1.5-0.1j, 100.0, 2.089822, 1.132134, 0.950392,
     5224.55-261.694j, -9.54952-3.55581j),
    (1.5-0.1j, 1000.0, 2.019703, 1.106932, 0.950880,
     504926-7214.99j, 99.4571+22.1736j),
    (1.5-0.1j, 5000.0, 2.006775, 1.099193, 0.950650,
     1.25423e7-66647.2j, -77.7833+503.522j),
]


@pytest.mark.parametrize("m_w, x, qext_w, qsca_w, g_w, S1_0_w, S1_180_w",
                         WISCOMBE_DATA,
                         ids=[f"m={data[0]};x={data[1]}"
                              for data in WISCOMBE_DATA])
def test_wiscombe(m_w, x, qext_w, qsca_w, g_w, S1_0_w, S1_180_w):
    """Tests efficiencies, asymmetry parameter, and forward- and
    back-scattering amplitudes against results from

    W. J. Wiscombe, "Mie Scattering Calculations: Advances in Technique and
    Fast, Vector-speed Computer Codes," NCAR Technical Note NCAR/TN-140+STR
    (1979), Appendix III, pp. A22-A29

    The size parameters tested by Wiscombe go from x = 10.0 to x = 5000.

    This test and the values from Wiscombe were produced with help from Claude
    Opus 5.5.

    """
    # convert to pymie's convention
    m = np.array([np.conj(m_w)])
    S1_0 = np.conj(S1_0_w)
    S1_180 = np.conj(S1_180_w)
    x = np.array([x])

    qsca, qext, _ = mie.calc_efficiencies(m, x)
    g = mie.calc_g(m, x)
    S1, S2 = mie.amplitude_scattering_matrix(m, x, np.array([0, np.pi]))
    S1 = S1.squeeze()
    S2 = S2.squeeze()

    # because the efficiencies and g are tabulated to 6 decimal places, the
    # rounding error is at most 5e-7
    assert_allclose(qext, qext_w, rtol=0, atol=1e-6)
    assert_allclose(qsca, qsca_w, rtol=0, atol=1e-6)
    assert_allclose(g, g_w, rtol=0, atol=1e-6)
    # each part (real, imaginary) of S1 is tabulated to 6 significant digits
    assert_allclose(S1, [S1_0, S1_180], rtol=1e-5)
    # in the forward direction S2 = S1, and in the backward direction S2 = -S1
    assert_allclose(S2, [S1_0, -S1_180], rtol=1e-5)
