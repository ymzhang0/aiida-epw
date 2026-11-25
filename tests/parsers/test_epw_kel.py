"""Tests for the SCTK-kernel summaries of EPW branch epw-kel."""
from pathlib import Path

from aiida_epw.parsers.epw import EpwParser

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_kel_stdout_elph_stage():
    """The per-q table and the isotropic averages of the electron-phonon stage are parsed."""
    result = EpwParser.parse_kel_stdout((FIXTURES / "epw_kel_elph_V.out").read_text())

    assert len(result["per_q"]) == 26
    first = result["per_q"][0]
    assert first["iq"] == 1
    assert abs(first["weight"] - 0.01562) < 1e-8
    assert abs(first["mu_c_inf"] - 22.34157) < 1e-8
    assert abs(sum(row["weight"] for row in result["per_q"]) - 1.0) < 1e-3
    assert result["written"] == {"mu_c_0": 0.77778, "mu_c_inf": 4.78564, "lambda_sf_0": 0.64206}
    assert "read" not in result


def test_parse_kel_stdout_eliashberg_stage():
    """The kernels read back from `aiida.kel_iso` by the Eliashberg stage are parsed."""
    stdout = (
        "     Chebyshev coefficients:   20,  ci_scale (eV) =   0.5000,  q points:    26\n"
        "     lambda_sf(0) =    0.64206,  lambda_sf(inf) =    0.00012\n"
        "     mu_C(0)      =    0.77778,  mu_C(inf)      =    4.78564\n"
    )
    result = EpwParser.parse_kel_stdout(stdout)
    assert result["read"] == {
        "nci": 20,
        "ci_scale": 0.5,
        "lambda_sf_0": 0.64206,
        "lambda_sf_inf": 0.00012,
        "mu_c_0": 0.77778,
        "mu_c_inf": 4.78564,
    }
    assert "per_q" not in result and "written" not in result
