import numpy as np
import pytest

from foilprint.naming import NACA_SLOTS, NU, naca_target, parse_case_name


def test_five_digit_name() -> None:
    c = parse_case_name("airFoil2D_SST_43.597_5.932_3.551_3.1_1.0_18.252")
    assert c.u_inf == pytest.approx(43.597)
    assert c.aoa_deg == pytest.approx(5.932)
    assert c.naca == (3.551, 3.1, 1.0, 18.252)
    assert c.series == 5
    assert c.thickness == pytest.approx(18.252)


def test_four_digit_name_and_reynolds() -> None:
    c = parse_case_name("airFoil2D_SST_50.0_2.0_2.0_4.0_12.0")
    assert c.series == 4
    assert c.reynolds == pytest.approx(50.0 / NU)
    assert 1.5e-5 < NU < 1.6e-5  # air at 298.15 K
    assert 2e6 < parse_case_name("airFoil2D_SST_31.3_0_0_0_12").reynolds < 2.1e6


@pytest.mark.parametrize("bad", ["foo_1_2_3", "airFoil2D_SST_1_2_3", "airFoil2D_SST_1_2_3_4_0.5_6"])
def test_rejects_bad_names(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_case_name(bad)


def test_naca_target_masks() -> None:
    v4, m4, s4, r4 = naca_target((2.0, 4.0, 12.0))
    assert s4 == 0 and r4 == 0 and v4.shape == (len(NACA_SLOTS),)
    assert m4.tolist() == [1, 1, 0, 0, 1]

    _, m_sym, _, _ = naca_target((0.0, 0.0, 12.0))  # no camber -> position masked
    assert m_sym.tolist() == [1, 0, 0, 0, 1]

    v5, m5, s5, r5 = naca_target((2.0, 3.0, 1.0, 10.0))
    assert s5 == 1 and r5 == 1
    assert m5.tolist() == [0, 0, 1, 1, 1]
    assert np.all((v5 >= 0) & (v5 <= 1.5))
    assert naca_target((2.0, 3.0, 0.0, 10.0))[3] == 0
