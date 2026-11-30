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

from .. import Quantity, index_ratio, size_parameter, np, mie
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

    _, S1, _, _ = mie.amplitude_scattering_matrix(m, x, np.array([np.pi]))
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
    S1, S2, _, _ = mie.amplitude_scattering_matrix(m, x, np.array([0.0]))
    # S1(0) = S2(0) because pi_n(0) = tau_n(0) = n(n+1)/2 (B&H eq. 4.74)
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

def test_cross_section_Fu():
    # Test that the cross sections match the Mie cross sections when there is
    # no absorption in the medium
    wavelen = Quantity('500.0 nm')
    radius = Quantity('200.0 nm')
    n_particle = 1.59

    # Mie cross sections
    n_matrix1 = 1.33
    m1 = index_ratio(n_particle, n_matrix1)
    x1 = size_parameter(wavelen, n_matrix1, radius)
    cscat1, cext1, cabs1, _, _ = mie.calc_cross_sections(m1, x1)
    k1 = 2*np.pi*n_matrix1/wavelen
    cscat1 = cscat1/k1**2
    cext1 = cext1/k1**2
    cabs1 = cabs1/k1**2

    # Fu cross sections
    n_matrix2 = 1.33
    m2 = index_ratio(n_particle, n_matrix2)
    x2 = size_parameter(wavelen, n_matrix2, radius)
    x_scat = size_parameter(wavelen, n_particle, radius)
    nstop = mie._nstop(x2)
    coeffs = mie._scatcoeffs(m2, x2, nstop)
    internal_coeffs = mie._internal_coeffs(m2, x2, nstop)

    cscat2,cabs2,cext2 = mie._cross_sections_complex_medium_fu(coeffs[0],coeffs[1],
                                                               internal_coeffs[0],
                                                               internal_coeffs[1],
                                                               radius, n_particle,
                                                               n_matrix2, x_scat,
                                                               x2, wavelen)

    assert_almost_equal(cscat1.to('um^2').magnitude, cscat2.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cabs1.to('um^2').magnitude, cabs2.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cext1.to('um^2').magnitude, cext2.to('um^2').magnitude, decimal=6)

    # Test that the cross sections match the Mie cross sections when there is
    # no absorption in the medium and there is absorption in the particle
    n_particle2 = 1.59 + 0.01j

    # Mie cross sections
    n_matrix1 = 1.33
    m1 = index_ratio(n_particle2, n_matrix1)
    x1 = size_parameter(wavelen, n_matrix1, radius)
    cscat3, cext3, cabs3, _, _ = mie.calc_cross_sections(m1, x1)
    k1 = 2*np.pi* n_matrix1/wavelen
    cscat3 = cscat3/k1**2
    cext3 = cext3/k1**2
    cabs3 = cabs3/k1**2

    # Fu cross sections
    n_matrix2 = 1.33
    m2 = index_ratio(n_particle2, n_matrix2)
    x2 = size_parameter(wavelen, n_matrix2, radius)
    x_scat = size_parameter(wavelen, n_particle2, radius)
    nstop = mie._nstop(x2)
    coeffs = mie._scatcoeffs(m2, x2, nstop)
    internal_coeffs = mie._internal_coeffs(m2, x2, nstop)

    cscat4,cabs4,cext4 = mie._cross_sections_complex_medium_fu(coeffs[0],coeffs[1],
                                                               internal_coeffs[0],
                                                               internal_coeffs[1],
                                                               radius, n_particle2,
                                                               n_matrix2, x_scat,
                                                               x2, wavelen)

    assert_almost_equal(cscat3.to('um^2').magnitude, cscat4.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cabs3.to('um^2').magnitude, cabs4.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cext3.to('um^2').magnitude, cext4.to('um^2').magnitude, decimal=6)

def test_cross_section_Sudiarta():
    # Test that the cross sections match the Mie cross sections when there is
    # no absorption in the medium
    wavelen = Quantity('500.0 nm')
    radius = Quantity('200.0 nm')
    n_particle = 1.59

    # Mie cross sections
    n_matrix1 = 1.33
    m1 = index_ratio(n_particle, n_matrix1)
    x1 = size_parameter(wavelen, n_matrix1, radius)
    cscat1, cext1, cabs1, _, _ = mie.calc_cross_sections(m1, x1)
    k1 = 2*np.pi* n_matrix1/wavelen
    cscat1 = cscat1/k1**2
    cext1 = cext1/k1**2
    cabs1 = cabs1/k1**2

    # Sudiarta cross sections
    n_matrix2 = 1.33
    m2 = index_ratio(n_particle, n_matrix2)
    x2 = size_parameter(wavelen, n_matrix2, radius)
    nstop = mie._nstop(x2)
    coeffs = mie._scatcoeffs(m2, x2, nstop)

    cscat2, cabs2, cext2 = mie._cross_sections_complex_medium_sudiarta(coeffs[0],
                                                                       coeffs[1],
                                                                       x2, radius)

    assert_almost_equal(cscat1.to('um^2').magnitude, cscat2.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cabs1.to('um^2').magnitude, cabs2.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cext1.to('um^2').magnitude, cext2.to('um^2').magnitude, decimal=6)

    # Test that the cross sections match the Mie cross sections when there is
    # no absorption in the medium and there is absorption in the particle
    n_particle2 = 1.59 + 0.01j

    # Mie cross sections
    n_matrix1 = 1.33
    m1 = index_ratio(n_particle2, n_matrix1)
    x1 = size_parameter(wavelen, n_matrix1, radius)
    cscat3, cext3, cabs3, _, _ = mie.calc_cross_sections(m1, x1)
    k1 = 2*np.pi* n_matrix1/wavelen
    cscat3 = cscat3/k1**2
    cext3 = cext3/k1**2
    cabs3 = cabs3/k1**2

    # Sudiarta cross sections
    n_matrix2 = 1.33
    m2 = index_ratio(n_particle2, n_matrix2)
    x2 = size_parameter(wavelen, n_matrix2, radius)
    nstop = mie._nstop(x2)
    coeffs = mie._scatcoeffs(m2, x2, nstop)

    cscat4, cabs4, cext4 = mie._cross_sections_complex_medium_sudiarta(coeffs[0],
                                                                       coeffs[1],
                                                                       x2, radius)

    assert_almost_equal(cscat3.to('um^2').magnitude, cscat4.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cabs3.to('um^2').magnitude, cabs4.to('um^2').magnitude, decimal=6)
    assert_almost_equal(cext3.to('um^2').magnitude, cext4.to('um^2').magnitude, decimal=6)


@pytest.mark.parametrize("material, n_particle, wavelen, radius",
                         ABSORBING_PARTICLES,
                         ids=lambda value: (f"{value.to('nm').magnitude:g}nm"
                                            if isinstance(value, Quantity)
                                            else None))
def test_cross_sections_fu_sudiarta_absorbing_particle(material, n_particle,
                                                       wavelen, radius):
    """Tests that the Fu and Sudiarta methods give the same cross sections for
    strongly absorbing particles in a nonabsorbing medium.  Fu's method
    evaluates the Riccati-Bessel function psi_n at the particle's complex size
    parameter, which can have a large imaginary part, whereas Sudiarta's method
    does not.

    Written with help from Claude Opus 5.5.

    """
    n_medium = 1.33
    m = index_ratio(n_particle, n_medium)
    x = size_parameter(wavelen, n_medium, radius)
    x_scat = size_parameter(wavelen, n_particle, radius)

    nstop = mie._nstop(np.abs(x))
    coeffs = mie._scatcoeffs(m, x, nstop)
    internal_coeffs = mie._internal_coeffs(m, x, nstop)

    cross_sections_fu = mie._cross_sections_complex_medium_fu(
        coeffs[0], coeffs[1], internal_coeffs[0], internal_coeffs[1], radius,
        n_particle, n_medium, x_scat, x, wavelen)
    cross_sections_sudiarta = mie._cross_sections_complex_medium_sudiarta(
        coeffs[0], coeffs[1], x, radius)

    # scattering, absorption, and extinction cross sections
    for c_fu, c_sudiarta in zip(cross_sections_fu, cross_sections_sudiarta):
        assert_allclose(c_fu.to("um^2").magnitude,
                        c_sudiarta.to("um^2").magnitude, rtol=1e-12)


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
    diff_scat_intensity(). We keep it here to test that the scattering cross
    sections of Fu and Sudiarta in an absorbing medium include the near fields.
    We didn't use the near-field intensity because, as Annie noted in the
    docstring for diff_scat_intensity(): "Often, the full solutions that
    include the near fields aren't wanted, for example when the total cross
    section calculation includes the structure factor, and the combination of
    the angle-dependent differential cross section multiplied by the structure
    factor gives very high cross sections at the surface of the particle."

    """
    kd = np.atleast_1d(kd)[..., np.newaxis]
    # calculate scattered fields in scattering plane coordinate system
    Es_theta, Es_phi, Hs_theta, Hs_phi = \
        mie._scat_fields_complex_medium(m, x, thetas, kd, near_field=True)
    # calculate intensity and multiply by |kd|^2 so that resulting
    # values can be dimensionalized by multiplying by 1/|k|^2
    I_par = (Es_theta * np.conj(Hs_phi)).real * np.abs(kd)**2
    I_perp = (-Es_phi * np.conj(Hs_theta)).real * np.abs(kd)**2

    # for unpolarized light, half the incident intensity is in each
    # polarization channel
    return np.stack([I_par, I_perp], axis=-1) / 2


def test_cross_section_complex_medium():

    # test that the cross sections calculated with the Mie solutions in absorbing
    # medium match the far-field Mie solutions and Sudiarta and Fu's solutions
    # when there is no absorption in the medium

    # set parameters
    wavelen = Quantity('400.0 nm')
    n_particle = 1.5+0.01j
    n_matrix = 1.0
    radius = Quantity(150.0,'nm')
    theta = np.linspace(0, np.pi, 1000)
    distance = Quantity(10000.0,'nm')


    m = index_ratio(n_particle, n_matrix)
    k = 2*np.pi*n_matrix/wavelen
    x = size_parameter(wavelen, n_matrix, radius)
    nstop = mie._nstop(x)
    coeffs = mie._scatcoeffs(m, x, nstop)

    # With far-field Mie solutions
    cscat_mie = mie.calc_cross_sections(m, x)[0]
    k = 2*np.pi*n_matrix/wavelen

    # With Sudiarta
    cscat_sudiarta = mie._cross_sections_complex_medium_sudiarta(coeffs[0],
                                                                 coeffs[1],
                                                                 x, radius)[0]
    # With Fu
    x_scat = size_parameter(wavelen, n_particle, radius)
    internal_coeffs = mie._internal_coeffs(m, x, nstop)
    cscat_fu = mie._cross_sections_complex_medium_fu(coeffs[0], coeffs[1],
                                                     internal_coeffs[0],
                                                     internal_coeffs[1],
                                                     radius, n_particle,
                                                     n_matrix, x_scat, x,
                                                     wavelen)[0]
    # With Mie solutions in absorbing medium
    rho_scat = (k*distance).to("").magnitude
    I_parperp = mie.calc_ang_scat(m, x, theta, kd=rho_scat)
    cscat_exact = mie.integrate_intensity(I_parperp, theta, rho_scat,
                                          polarization=mie.UNPOLARIZED)
    cscat_exact_dimensional = (cscat_exact/np.abs(k)**2).to("um^2")

    # check that intensity equations without the asymptotic form of the spherical
    # Hankel equations (because they simplify when the fields are multiplied by
    # their conjugates to get the intensity) matches old result before simplifying
    cscat_exact_old = Quantity(0.15417313385938064, "um^2")
    # reduced tolerance from 1e-15 to 1e-13 to avoid failing tests from
    # rounding errors introduced by changing special function implementations
    assert_allclose(cscat_exact_dimensional.magnitude,
                    cscat_exact_old.magnitude, rtol=1e-13)

    assert_allclose(cscat_exact, cscat_mie, rtol=1e-5)
    assert_allclose(cscat_exact_dimensional.magnitude,
                    cscat_sudiarta.to('um^2').magnitude, rtol=1e-5)
    assert_allclose(cscat_exact_dimensional.magnitude,
                    cscat_fu.to('um^2').magnitude, rtol=1e-5)


    # test that the cross sections calculated with the full Mie solutions
    # match the near field Sudiarta and Fu's solutions when there is absorption
    # in the medium
    n_matrix = 1.0+0.001j
    distance = Quantity(radius.magnitude,'nm')

    m = index_ratio(n_particle, n_matrix)
    k = 2*np.pi*n_matrix/wavelen
    x = size_parameter(wavelen, n_matrix, radius)
    nstop = mie._nstop(x)
    coeffs = mie._scatcoeffs(m, x, nstop)

    # With Sudiarta
    cscat_sudiarta2 = mie._cross_sections_complex_medium_sudiarta(coeffs[0],
                                                                  coeffs[1], x,
                                                                  radius)[0]
    # With Fu
    x_scat = size_parameter(wavelen, n_particle, radius)
    internal_coeffs = mie._internal_coeffs(m, x, nstop)
    cscat_fu2 = mie._cross_sections_complex_medium_fu(coeffs[0], coeffs[1],
                                                      internal_coeffs[0],
                                                      internal_coeffs[1],
                                                      radius, n_particle,
                                                      n_matrix, x_scat, x,
                                                      wavelen)[0]
    # With full Mie solutions that include the near fields
    rho_scat = (k*distance).to("").magnitude
    I_parperp = near_field_intensity(m, x, theta, rho_scat)
    cscat_exact2 = mie.integrate_intensity(I_parperp, theta, rho_scat,
                                           polarization=mie.UNPOLARIZED)
    cscat_exact2_dimensional = (cscat_exact2/np.abs(k)**2).to("um^2")

    assert_allclose(cscat_exact2_dimensional.magnitude,
                    cscat_sudiarta2.to("um^2").magnitude, rtol=1e-4)
    assert_allclose(cscat_exact2_dimensional.magnitude,
                    cscat_fu2.to("um^2").magnitude, rtol=1e-4)

    # test that the cross sections calculated with the full Mie solutions
    # match the far-field Mie solutions when the matrix absorption is close to 0
    n_matrix = 1.0+0.0000001j
    m = index_ratio(n_particle, n_matrix)
    k = 2*np.pi*n_matrix/wavelen
    x = size_parameter(wavelen, n_matrix, radius)
    rho_scat = (k*distance).to("").magnitude

    # With full Mie solutions
    I_parperp = mie.calc_ang_scat(m, x, theta, kd=rho_scat)

    cscat_exact3 = mie.integrate_intensity(I_parperp, theta, rho_scat,
                                           polarization=mie.UNPOLARIZED)
    cscat_exact3_dimensional = (cscat_exact3/np.abs(k)**2).to("um^2")

    # With far-field Mie solutions
    cscat_mie3 = mie.calc_cross_sections(m, x)[0]

    # check that intensity equations without the asymptotic form of the spherical
    # Hankel equations (because they simplify when the fields are multiplied by
    # their conjugates to get the intensity) matches old result before simplifying
    cscat_exact_old3 = Quantity(0.15417310571064319, "um^2")
    # reduced tolerance from 1e-15 to 1e-13 to avoid failing tests from
    # rounding errors introduced by changing special function implementations
    assert_allclose(cscat_exact_old3.magnitude,
                    cscat_exact3_dimensional.magnitude, rtol=1e-13)

    assert_allclose(cscat_exact3, cscat_mie3, rtol=1e-5)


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


def test_vector_scattering_amplitude_2d_theta_cartesian():
    '''
    Test that the amplitude scattering vector assuming x-polarized incident
    light calculated by amp_scat_vec_2d_theta_xy() matches what we get by doing
    the matrix multiplication manually

    amp_scat_vec_2d_theta_xy() converts from the parallel/perpendicular basis
    by doing the change of basis matrix multiplication in the function

    Here, we carry out the change of basis manually and plug in the numbers
    to make sure the two methods match.

    [as_vec_x]  = [cos(phi)  sin(phi)] * [S2  0] * [cos(phi)  sin(phi)] * [1]
    [as_vec_y]    [sin(phi) -cos(phi)]   [0  S1]   [sin(phi) -cos(phi)]   [0]

                = [S2cos(phi)^2       +       S1sin(phi)^2]
                  [S2cos(phi)sin(phi) - S1cos(phi)sin(phi)]

    '''

    # parameters of sample and source
    wavelen = Quantity('658.0 nm')
    radius = Quantity('0.85 um')
    n_matrix = 1.00
    n_particle = 1.59
    thetas = np.linspace(np.pi/2, np.pi, 2)
    phis = np.linspace(0, 2*np.pi, 4)

    # parameters for calculating scattering
    m = index_ratio(n_particle, n_matrix)
    x = size_parameter(wavelen, n_matrix, radius)

    # calculate the amplitude scattering matrix in xy basis
    as_vec_x0, as_vec_y0 = mie.vector_scattering_amplitude(m, x, thetas,
                                                           phis=phis)

    # calculate the amplitude scattering matrix in par/perp basis.
    S1_sp, S2_sp, _, _ = mie.amplitude_scattering_matrix(m, x, thetas)

    S1_sp = S1_sp[..., np.newaxis]
    S2_sp = S2_sp[..., np.newaxis]
    cosphi = np.cos(phis)
    sinphi = np.sin(phis)
    as_vec_x = S2_sp * cosphi**2 + S1_sp * sinphi**2
    as_vec_y = S2_sp * cosphi * sinphi - S1_sp * cosphi * sinphi

    assert_allclose(as_vec_x0, as_vec_x)
    assert_allclose(as_vec_y0, as_vec_y)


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

    S1, S2 = mie.amplitude_scattering_matrix(m, x, thetas)[:2]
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
    S1, S2 = mie.amplitude_scattering_matrix(m, x, thetas)[:2]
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
    S1, S2, _, _ = mie.amplitude_scattering_matrix(m, x,
                                                   np.array([0, np.pi]))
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
