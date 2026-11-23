"""Tools for aiida-mcp (entry-point group ``aiida_mcp.tools``): plain functions, no import of aiida_mcp needed."""
from __future__ import annotations


def get_a2f_summary(pk: int) -> dict:
    """Convergence numbers of an EPW fine-grid a2F run (EpwBaseWorkChain or EpwCalculation): DOS per spin at E_F, lambda, omega_log [meV], Allen-Dynes Tc, fine k/q grids, smearings and wall time. Compare these between fine grids to judge convergence; a DOS that jumps between grids means the electron smearing is too small."""
    from aiida_epw.tools.superconductivity import summarize_a2f

    return summarize_a2f(pk)


get_a2f_summary.read_only = True


def get_eliashberg_tc(pk: int) -> dict:
    """Tc of an isotropic Eliashberg run of EPW with the data behind it: for the linearised equation the temperature where the largest eigenvalue crosses 1; for the non-linear (also full-bandwidth) equation the temperature where the gap, extrapolated as Delta^2 linear in T, vanishes - EPW aborts above Tc instead of returning a zero gap. Returns `tc: null` with a note when the range does not bracket Tc."""
    from aiida_epw.tools.superconductivity import critical_temperature

    return critical_temperature(pk)


get_eliashberg_tc.read_only = True


def compare_wannier_bands(wannier_pk: int, dft_bands_pk: int) -> dict:
    """Quality of a Wannier set before it is used for EPW: maximum, rms and mean signed deviation [meV] of the interpolated bands from DFT bands on the same k path, within E_F +- 1 eV and +- 0.4 eV. `dft_bands_pk` is a pw.x 'bands' calculation on the path of the Wannier interpolation."""
    from aiida_epw.tools.superconductivity import compare_wannier_bands as compare

    return compare(wannier_pk, dft_bands_pk)


compare_wannier_bands.read_only = True

tools = [get_a2f_summary, get_eliashberg_tc, compare_wannier_bands]
