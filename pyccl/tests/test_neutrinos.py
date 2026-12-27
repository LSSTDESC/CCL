import numpy as np
import pytest
import pyccl as ccl


@pytest.mark.parametrize('split', ['normal', 'inverted', 'equal', 'sum',
                                   'single'])
def test_nu_masses_smoke(split):
    m = ccl.nu_masses(Omega_nu_h2=0.1, mass_split=split)
    if split == "sum":
        assert np.shape(m) == ()
    elif split == "single":
        assert np.shape(m) == (1,)
    else:
        assert np.shape(m) == (3,)


def test_neutrinos_raises():
    with pytest.raises(ValueError):
        ccl.nu_masses(Omega_nu_h2=0.1, mass_split='blah')


def test_omeganuh2_massless_species_scaling():
    one, st1 = ccl.ccllib.Omeganuh2_vec(1, 2.7255, 0.71611, [1.0], [0.0], 1, 0)
    three, st3 = ccl.ccllib.Omeganuh2_vec(
        3, 2.7255, 0.71611, [1.0], [0.0, 0.0, 0.0], 1, 0
    )
    assert st1 == 0 and st3 == 0
    assert np.isclose(three[0], 3.0 * one[0], rtol=1e-12, atol=0.0)
