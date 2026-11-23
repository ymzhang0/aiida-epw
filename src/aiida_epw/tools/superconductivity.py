"""Summaries of EPW superconductivity runs (plain functions that read nodes; nothing is stored in the provenance)."""
from __future__ import annotations

import re

import numpy as np


def _epw_calculation(node):
    """The last EpwCalculation of a work chain, or the node itself."""
    from aiida import orm

    node = orm.load_node(node) if not isinstance(node, orm.Node) else node
    if node.process_label == 'EpwCalculation':
        return node, node
    calcs = [c for c in node.called if c.process_label == 'EpwCalculation']
    if not calcs or 'retrieved' not in calcs[-1].outputs:
        raise ValueError(f'process {node.pk} has no finished EpwCalculation')
    return node, calcs[-1]


def summarize_a2f(node) -> dict:
    """Numbers of a fine-grid a2F run that are compared in a convergence test.

    DOS per spin at E_F, lambda, omega_log, Allen-Dynes Tc, fine grids, smearing and wall time.  The DOS is read
    from the line ``DOS(states/spin/eV/Unit Cell) =`` of the stdout; omega_log is recomputed from the a2F file
    (first smearing column): omega_log = exp[(2 / lambda) int dw a2F(w) ln(w) / w].
    """
    node, calc = _epw_calculation(node)
    repo = calc.outputs.retrieved.base.repository
    out = repo.get_object_content('aiida.out')

    def last(pattern):
        found = re.findall(pattern, out)
        return float(found[-1].replace('D', 'E')) if found else None

    result = {
        'pk': node.pk, 'label': node.label, 'exit_status': node.exit_status,
        'dos_per_spin': last(r'DOS\(states/spin/eV/Unit Cell\) =\s+([0-9.DE+-]+)'),
        'lambda': last(r'Electron-phonon coupling strength =\s+([0-9.]+)'),
        'allen_dynes_tc': last(r'Allen-Dynes modified McMillan expression =\s+([0-9.]+)'),
        'omega_log_mev': None,
    }
    wall = re.findall(r'EPW\s+:\s+\S+\s*\S* CPU\s+(\S+\s?\S*) WALL', out)
    result['wall_time'] = wall[-1].strip() if wall else None
    parameters = calc.inputs.parameters.get_dict().get('INPUTEPW', {})
    result.update({k: parameters.get(k) for k in ('degaussw', 'degaussq', 'fsthick', 'nbndsub')})
    for name in ('kfpoints', 'qfpoints'):
        if name in calc.inputs:
            result[name] = calc.inputs[name].get_kpoints_mesh()[0]
    if 'aiida.a2f' in repo.list_object_names():
        rows = []
        for line in repo.get_object_content('aiida.a2f').splitlines():
            tokens = line.split()
            try:
                rows.append((float(tokens[0]), float(tokens[1])))
            except (ValueError, IndexError):
                pass
        table = np.array(rows)
        w, f = table[:, 0], table[:, 1]
        mask = (w > 0) & (f > 0)
        lam = 2 * np.trapezoid(f[mask] / w[mask], w[mask])
        result['omega_log_mev'] = float(np.exp(2 / lam * np.trapezoid(f[mask] / w[mask] * np.log(w[mask]), w[mask])))
    return result


def critical_temperature(node) -> dict:
    """Tc of an isotropic Eliashberg run, with the data it is read from.

    Linearised equation (``tc_linear``): the temperature at which the largest eigenvalue crosses 1, linear
    interpolation between the two neighbouring temperatures.
    Non-linear equation (also full bandwidth): EPW stops above Tc instead of returning a zero gap, so Tc is where
    Delta(i w_0)^2, taken linear in T through the two highest converged temperatures, reaches zero.  This is an
    extrapolation: its error is of the order of a third of the temperature step.
    """
    node, calc = _epw_calculation(node)
    if 'max_eigenvalue' in calc.outputs:
        data = calc.outputs.max_eigenvalue.get_array('max_eigenvalue')
        t, e = data[:, 0], data[:, 1]
        cross = np.where((e[:-1] >= 1) & (e[1:] < 1))[0]
        tc = float(t[cross[0]] + (e[cross[0]] - 1) / (e[cross[0]] - e[cross[0] + 1]) * (t[cross[0] + 1] - t[cross[0]])) if len(cross) else None
        return {'pk': node.pk, 'label': node.label, 'method': 'linearised: largest eigenvalue = 1', 'tc': tc,
                'temperatures': t.tolist(), 'max_eigenvalue': e.tolist(),
                'note': None if tc is not None else 'the eigenvalue does not cross 1 in the temperature range'}
    if 'iso_gap_data' in calc.outputs:
        gap = calc.outputs.iso_gap_data
        t = np.array(sorted(gap.get_array('temperatures')))
        rows = [gap.get_array(f'imag_{x:06.2f}'.replace('.', '_'))[0] for x in t]
        delta = np.array([r[2] for r in rows]) * 1e3  # meV at the lowest Matsubara frequency
        znorm = [float(r[1]) for r in rows]
        tc = None
        if len(t) > 1 and delta[-2] > delta[-1] > 0:
            tc = float(t[-1] + (t[-1] - t[-2]) * delta[-1] ** 2 / (delta[-2] ** 2 - delta[-1] ** 2))
        return {'pk': node.pk, 'label': node.label, 'method': 'non-linear: Delta^2 extrapolated to zero', 'tc': tc,
                'temperatures': t.tolist(), 'gap_mev': delta.tolist(), 'znorm': znorm,
                'note': None if tc is not None else 'fewer than two converged temperatures with a decreasing gap'}
    raise ValueError(f'process {node.pk} has neither max_eigenvalue nor iso_gap_data')


def compare_wannier_bands(wannier, dft_bands, windows=((-1.0, 1.0), (-0.4, 0.4))) -> dict:
    """Deviation of Wannier-interpolated bands from DFT bands computed on the same k path.

    ``wannier``: a Wannier90Calculation (or a work chain containing one) with ``interpolated_bands``; ``dft_bands``: a
    PwCalculation ('bands') on the same path.  Each interpolated eigenvalue is compared with the nearest DFT
    eigenvalue at the same k, because the band order can differ above the frozen window.  Returns the maximum,
    rms and mean signed deviation [meV] in each energy window around E_F [eV], plus spreads and convergence.
    """
    from aiida import orm

    node = orm.load_node(wannier) if not isinstance(wannier, orm.Node) else wannier
    calc = node if node.process_label == 'Wannier90Calculation' else \
        [c for c in node.called_descendants if c.process_label == 'Wannier90Calculation'][-1]
    dft = orm.load_node(dft_bands) if not isinstance(dft_bands, orm.Node) else dft_bands
    parameters = calc.inputs.parameters.get_dict()
    fermi = parameters['fermi_energy']
    excluded = len(parameters.get('exclude_bands', []))
    interpolated = calc.outputs.interpolated_bands.get_bands()
    reference = dft.outputs.output_band.get_bands()[:, excluded:]
    index = np.abs(interpolated[:, :, None] - reference[:, None, :]).argmin(axis=2)
    signed = interpolated - np.take_along_axis(reference, index, axis=1)
    output = calc.outputs.output_parameters.get_dict()
    result = {'pk': calc.pk, 'num_wann': parameters['num_wann'], 'num_bands': parameters['num_bands'],
              'frozen_window_above_fermi': parameters.get('dis_froz_max', fermi) - fermi,
              'omega_i': output.get('Omega_I'), 'warnings': len(output.get('warnings', [])), 'windows': {}}
    for low, high in list(windows) + [(1.0, parameters.get('dis_froz_max', fermi) - fermi)]:
        mask = (interpolated - fermi > low) & (interpolated - fermi < high)
        if not mask.any():
            continue
        d = signed[mask] * 1e3
        result['windows'][f'{low:+g}..{high:+.2f} eV'] = {'max_abs_mev': float(np.abs(d).max()), 'rms_mev': float(np.sqrt((d ** 2).mean())),
                                                         'mean_signed_mev': float(d.mean()), 'points': int(mask.sum())}
    return result
