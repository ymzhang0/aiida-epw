"""Tests for SuperConWorkChain."""

from unittest.mock import MagicMock
import pytest
from aiida import orm


class MockBuilder(dict):
    def __getattr__(self, key):
        if key == "get_dict":
            return lambda: {}
        if key == "get_list":
            return lambda: []
        return self.setdefault(key, MockBuilder())

    def __setattr__(self, key, value):
        self[key] = value

    def __call__(self, *args, **kwargs):
        return self


def mock_get_builder(*args, **kwargs):
    return MockBuilder()


def test_supercon_get_builder_from_protocol_prep(
    fixture_code,
    generate_structure,
    generate_remote_data,
    fixture_localhost,
    monkeypatch,
):
    """Test get_builder_from_protocol for SuperConWorkChain with EpwPrepWorkChain parent."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from aiida_epw.workflows.base import EpwBaseWorkChain
    from plumpy.ports import Port, PortNamespace

    monkeypatch.setattr(Port, "validate", lambda *a, **k: None)
    monkeypatch.setattr(PortNamespace, "validate", lambda *a, **k: None)
    monkeypatch.setattr(EpwBaseWorkChain, "get_builder_from_protocol", mock_get_builder)

    epw_code = fixture_code("epw.epw")
    structure = generate_structure()
    remote_stash = generate_remote_data(fixture_localhost, "/tmp/remote_stash")

    # Mock the EpwPrepWorkChain parent node
    parent_epw = MagicMock()
    parent_epw.process_label = "EpwPrepWorkChain"
    parent_epw.inputs = MagicMock()
    parent_epw.inputs.structure = structure

    # Mock base.links.get_outgoing
    epw_source = MagicMock()
    epw_source.inputs = MagicMock()
    epw_source.inputs.code = epw_code
    epw_source.inputs.kpoints = orm.KpointsData()
    epw_source.inputs.qpoints = orm.KpointsData()
    epw_source.outputs = MagicMock()
    epw_source.outputs.remote_stash = remote_stash

    parent_epw.base.links.get_outgoing.return_value.first.return_value.node = epw_source

    builder = SuperConWorkChain.get_builder_from_protocol(
        epw_code=epw_code,
        parent_epw=parent_epw,
        protocol="fast",
    )

    assert builder.structure is structure
    assert builder.parent_folder_epw is remote_stash


def test_supercon_get_builder_from_protocol_base_success(
    fixture_code,
    generate_structure,
    generate_remote_data,
    fixture_localhost,
    monkeypatch,
):
    """Test get_builder_from_protocol for SuperConWorkChain with EpwBaseWorkChain parent having structure."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from aiida_epw.workflows.base import EpwBaseWorkChain
    from plumpy.ports import Port, PortNamespace

    monkeypatch.setattr(Port, "validate", lambda *a, **k: None)
    monkeypatch.setattr(PortNamespace, "validate", lambda *a, **k: None)
    monkeypatch.setattr(EpwBaseWorkChain, "get_builder_from_protocol", mock_get_builder)

    epw_code = fixture_code("epw.epw")
    structure = generate_structure()
    remote_stash = generate_remote_data(fixture_localhost, "/tmp/remote_stash")

    # Mock the EpwBaseWorkChain parent node
    parent_epw = MagicMock()
    parent_epw.process_label = "EpwBaseWorkChain"
    parent_epw.inputs = MagicMock()
    parent_epw.inputs.structure = structure
    parent_epw.inputs.code = epw_code
    parent_epw.inputs.kpoints = orm.KpointsData()
    parent_epw.inputs.qpoints = orm.KpointsData()
    parent_epw.outputs = MagicMock()
    parent_epw.outputs.remote_stash = remote_stash

    builder = SuperConWorkChain.get_builder_from_protocol(
        epw_code=epw_code,
        parent_epw=parent_epw,
        protocol="fast",
    )

    assert builder.structure is structure
    assert builder.parent_folder_epw is remote_stash


def test_supercon_get_builder_from_protocol_base_failure(
    fixture_code,
    generate_structure,
    generate_remote_data,
    fixture_localhost,
    monkeypatch,
):
    """Test get_builder_from_protocol for SuperConWorkChain with EpwBaseWorkChain parent missing structure raises ValueError."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from aiida_epw.workflows.base import EpwBaseWorkChain
    from plumpy.ports import Port, PortNamespace

    monkeypatch.setattr(Port, "validate", lambda *a, **k: None)
    monkeypatch.setattr(PortNamespace, "validate", lambda *a, **k: None)
    monkeypatch.setattr(EpwBaseWorkChain, "get_builder_from_protocol", mock_get_builder)

    epw_code = fixture_code("epw.epw")
    remote_stash = generate_remote_data(fixture_localhost, "/tmp/remote_stash")

    # Mock the EpwBaseWorkChain parent node without structure
    parent_epw = MagicMock()
    parent_epw.process_label = "EpwBaseWorkChain"
    parent_epw.inputs = MagicMock()
    # Delete structure attribute to raise AttributeError when accessed
    del parent_epw.inputs.structure
    parent_epw.inputs.code = epw_code
    parent_epw.inputs.kpoints = orm.KpointsData()
    parent_epw.inputs.qpoints = orm.KpointsData()
    parent_epw.outputs = MagicMock()
    parent_epw.outputs.remote_stash = remote_stash

    with pytest.raises(ValueError, match="does not contain `structure` in its inputs"):
        SuperConWorkChain.get_builder_from_protocol(
            epw_code=epw_code,
            parent_epw=parent_epw,
            protocol="fast",
        )


def test_supercon_inspect_interpolation():
    """Test interpolation inspection before final workchains are considered."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from types import SimpleNamespace
    from aiida.common.extendeddicts import AttributeDict

    class FakeExitCodes:
        ERROR_SUB_PROCESS_EPW_INTERP = "ERROR_SUB_PROCESS_EPW_INTERP"
        ERROR_ALLEN_DYNES_NOT_CONVERGED = "ERROR_ALLEN_DYNES_NOT_CONVERGED"

    def make_fake_workchain(epw_interp_list, is_converged, always_run_final):
        reports = []
        ctx = SimpleNamespace(
            epw_interp=epw_interp_list,
            is_converged=is_converged,
        )
        inputs = AttributeDict(
            {
                "always_run_final": SimpleNamespace(value=always_run_final),
            }
        )
        return SimpleNamespace(
            inputs=inputs,
            ctx=ctx,
            exit_codes=FakeExitCodes(),
            report=reports.append,
            reports=reports,
        )

    wc1 = make_fake_workchain(
        epw_interp_list=[], is_converged=True, always_run_final=True
    )
    assert (
        SuperConWorkChain.inspect_interpolation(wc1) == "ERROR_SUB_PROCESS_EPW_INTERP"
    )
    assert "empty" in wc1.reports[0]

    wc2 = make_fake_workchain(
        epw_interp_list=[object()], is_converged=True, always_run_final=False
    )
    assert SuperConWorkChain.inspect_interpolation(wc2) is None

    wc3 = make_fake_workchain(
        epw_interp_list=[object()], is_converged=False, always_run_final=True
    )
    assert SuperConWorkChain.inspect_interpolation(wc3) is None

    wc4 = make_fake_workchain(
        epw_interp_list=[object()], is_converged=False, always_run_final=False
    )
    assert (
        SuperConWorkChain.inspect_interpolation(wc4)
        == "ERROR_ALLEN_DYNES_NOT_CONVERGED"
    )
    assert "not converged" in wc4.reports[0]


def test_supercon_should_run_final():
    """Test final-workchain gating after interpolation inspection."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from types import SimpleNamespace
    from aiida.common.extendeddicts import AttributeDict

    def make_fake_workchain(is_converged, always_run_final):
        ctx = SimpleNamespace(is_converged=is_converged)
        inputs = AttributeDict(
            {
                "always_run_final": SimpleNamespace(value=always_run_final),
            }
        )
        return SimpleNamespace(inputs=inputs, ctx=ctx)

    wc1 = make_fake_workchain(is_converged=True, always_run_final=False)
    assert SuperConWorkChain.should_run_final(wc1) is True

    wc2 = make_fake_workchain(is_converged=False, always_run_final=True)
    assert SuperConWorkChain.should_run_final(wc2) is True

    wc3 = make_fake_workchain(is_converged=False, always_run_final=False)
    assert SuperConWorkChain.should_run_final(wc3) is False


@pytest.mark.parametrize(
    ("allen_dynes_values", "expected_convergence"),
    (
        ([10.0, 10.1, 10.2], True),
        ([10.0, 10.5, 10.6], False),
    ),
)
def test_supercon_convergence_requires_last_three_values(
    allen_dynes_values, expected_convergence
):
    """Test that both relative differences between the last three Tc values converge."""
    from types import SimpleNamespace

    from aiida.common.extendeddicts import AttributeDict
    from aiida_epw.workflows.supercon import SuperConWorkChain

    reports = []
    workchain = SimpleNamespace(
        inputs=AttributeDict(
            {
                "convergence_threshold": orm.Float(0.02),
                "always_run_final": orm.Bool(False),
            }
        ),
        ctx=SimpleNamespace(
            epw_interp=[
                SimpleNamespace(
                    outputs=SimpleNamespace(
                        output_parameters={"allen_dynes": allen_dynes}
                    )
                )
                for allen_dynes in allen_dynes_values
            ],
            interpolation_list=[orm.Float(0.1)],
            is_converged=False,
        ),
        report=reports.append,
    )

    should_continue = SuperConWorkChain.should_run_conv(workchain)

    assert should_continue is not expected_convergence
    assert workchain.ctx.is_converged is expected_convergence


def test_epw_base_restart_types(fixture_code, generate_structure):
    """Test that EpwBaseWorkChain exposes restart_type from EpwCalculation."""
    from aiida_epw.workflows.base import EpwBaseWorkChain
    from aiida_epw.common import RestartType

    epw_code = fixture_code("epw.epw")
    structure = generate_structure()

    builder = EpwBaseWorkChain.get_builder_from_protocol(
        code=epw_code,
        structure=structure,
        protocol="fast",
    )

    # We should be able to set and access restart_type on the builder
    builder.restart_type = RestartType.EPHWRITE
    assert builder.restart_type == RestartType.EPHWRITE


def test_supercon_get_builder_from_protocol_default(
    fixture_code,
    generate_structure,
    generate_remote_data,
    fixture_localhost,
    monkeypatch,
):
    """Test get_builder_from_protocol default values."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from plumpy.ports import Port, PortNamespace

    monkeypatch.setattr(Port, "validate", lambda *a, **k: None)
    monkeypatch.setattr(PortNamespace, "validate", lambda *a, **k: None)

    epw_code = fixture_code("epw.epw")
    structure = generate_structure()
    remote_stash = generate_remote_data(fixture_localhost, "/tmp/remote_stash")

    parent_epw = MagicMock()
    parent_epw.process_label = "EpwBaseWorkChain"
    parent_epw.inputs = MagicMock()
    parent_epw.inputs.structure = structure
    parent_epw.inputs.code = epw_code
    parent_epw.inputs.kpoints = orm.KpointsData()
    parent_epw.inputs.qpoints = orm.KpointsData()
    parent_epw.outputs = MagicMock()
    parent_epw.outputs.remote_stash = remote_stash

    builder = SuperConWorkChain.get_builder_from_protocol(
        epw_code=epw_code,
        parent_epw=parent_epw,
        protocol="fast",
    )

    # Verify that the builders are configured according to the protocol
    assert "code" in builder.epw_interp
    assert "code" in builder.epw_final_iso
    assert "code" in builder.epw_final_aniso

    # epw_interp check
    if "restart_type" in builder.epw_interp:
        from aiida_epw.common import RestartType

        assert builder.epw_interp.restart_type == RestartType.EPHWRITE

    # epw_final_iso check
    if "momentum_dependence" in builder.epw_final_iso:
        assert not builder.epw_final_iso.momentum_dependence.value
        assert builder.epw_final_iso.full_bandwidth.value
        assert not builder.epw_final_iso.real_axis.value
    if "calculation_type" in builder.epw_final_iso:
        from aiida_epw.common.types import CalculationTypes

        assert (
            builder.epw_final_iso.calculation_type.get_member()
            == CalculationTypes.ELIASHBERG
        )
    if "restart_type" in builder.epw_final_iso:
        from aiida_epw.common import RestartType

        assert builder.epw_final_iso.restart_type == RestartType.EPHREAD
    assert (
        builder.epw_final_iso.parameters.get_dict()["INPUTEPW"].get("tc_linear", False)
        is False
    )

    # epw_final_aniso check
    if "momentum_dependence" in builder.epw_final_aniso:
        assert builder.epw_final_aniso.momentum_dependence.value
        assert builder.epw_final_aniso.full_bandwidth.value
        assert not builder.epw_final_aniso.real_axis.value
        assert builder.epw_final_aniso.filirobj.value == "ir_nlambda6_ndigit8.dat"
    if "calculation_type" in builder.epw_final_aniso:
        from aiida_epw.common.types import CalculationTypes

        assert (
            builder.epw_final_aniso.calculation_type.get_member()
            == CalculationTypes.ELIASHBERG
        )
    if "restart_type" in builder.epw_final_aniso:
        from aiida_epw.common import RestartType

        assert builder.epw_final_aniso.restart_type == RestartType.EPHREAD


def test_supercon_on_terminated_ignores_runtime_error():
    """Test that on_terminated catches RuntimeError when cleaning remote folders."""
    from plumpy.base.utils import call_with_super_check
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from types import SimpleNamespace

    class FakeCalcJobNode(orm.CalcJobNode):
        def __init__(self):
            pass

        @property
        def pk(self):
            return 123

        @property
        def outputs(self):
            return SimpleNamespace(
                remote_folder=SimpleNamespace(
                    _clean=MagicMock(side_effect=RuntimeError("Cannot clean"))
                )
            )

    calc_node = FakeCalcJobNode()
    wc = MagicMock(spec=SuperConWorkChain)
    wc._enable_persistence = False
    wc.on_terminated = SuperConWorkChain.on_terminated.__get__(wc)
    wc.inputs = SimpleNamespace(clean_workdir=SimpleNamespace(value=True))
    wc.node.called_descendants = [calc_node]
    wc.report = MagicMock()

    # Should not raise exception
    call_with_super_check(wc.on_terminated)


def test_supercon_results():
    """Test that results method attaches all available outputs correctly."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from types import SimpleNamespace

    # Mock outputs
    a2f_node = orm.Dict({"a2f": True})
    params_node = orm.Dict({"output_parameters": True})
    iso_gap_node = orm.Dict({"iso_gap": True})
    aniso_gap0_node = orm.Dict({"aniso_gap0": True})
    aniso_fs_node = orm.Dict({"aniso_fs": True})

    iso_outputs = SimpleNamespace(
        a2f=a2f_node,
        output_parameters=params_node,
        iso_gap_data=iso_gap_node,
    )
    aniso_outputs = SimpleNamespace(
        aniso_gap0_data=aniso_gap0_node,
        aniso_gap_FS=aniso_fs_node,
    )

    wc = MagicMock(spec=SuperConWorkChain)
    wc.ctx = SimpleNamespace(
        final_epw_iso=SimpleNamespace(outputs=iso_outputs),
        final_epw_aniso=SimpleNamespace(outputs=aniso_outputs),
        epw_interp=[],
    )
    registered_outputs = {}
    wc.out = lambda key, val: registered_outputs.update({key: val})

    SuperConWorkChain.results(wc)

    assert registered_outputs["a2f"] is a2f_node
    assert registered_outputs["parameters"] is params_node
    assert registered_outputs["iso_gap_data"] is iso_gap_node
    assert registered_outputs["aniso_gap0_data"] is aniso_gap0_node
    assert registered_outputs["aniso_gap_FS"] is aniso_fs_node
    assert "aniso_gap_imag" not in registered_outputs


def test_supercon_results_fallback_to_interp():
    """Test that results method falls back to epw_interp for a2f when final iso lacks a2f."""
    from aiida_epw.workflows.supercon import SuperConWorkChain
    from types import SimpleNamespace

    a2f_interp_node = orm.Dict({"interp_a2f": True})
    interp_outputs = SimpleNamespace(a2f=a2f_interp_node)

    wc = MagicMock(spec=SuperConWorkChain)
    wc.ctx = SimpleNamespace(
        epw_interp=[SimpleNamespace(outputs=interp_outputs)],
    )
    registered_outputs = {}
    wc.out = lambda key, val: registered_outputs.update({key: val})

    SuperConWorkChain.results(wc)

    assert registered_outputs["a2f"] is a2f_interp_node


def test_supercon_builder_fsr_does_not_inject_filirobj(
    generate_structure,
    generate_remote_data,
    fixture_localhost,
    fixture_code,
    monkeypatch,
):
    """Test that FSR anisotropic mode (full_bandwidth=False) does not inject filirobj."""
    from plumpy.ports import Port, PortNamespace

    from aiida_epw.workflows.supercon import SuperConWorkChain

    monkeypatch.setattr(Port, "validate", lambda *a, **k: None)
    monkeypatch.setattr(PortNamespace, "validate", lambda *a, **k: None)

    epw_code = fixture_code("epw.epw")
    structure = generate_structure()
    remote_stash = generate_remote_data(fixture_localhost, "/tmp/remote_stash")

    parent_epw = MagicMock()
    parent_epw.process_label = "EpwBaseWorkChain"
    parent_epw.inputs = MagicMock()
    parent_epw.inputs.structure = structure
    parent_epw.inputs.code = epw_code
    parent_epw.inputs.kpoints = orm.KpointsData()
    parent_epw.inputs.qpoints = orm.KpointsData()
    parent_epw.outputs = MagicMock()
    parent_epw.outputs.remote_stash = remote_stash

    overrides = {
        "epw_final_aniso": {
            "full_bandwidth": False,
        }
    }

    builder = SuperConWorkChain.get_builder_from_protocol(
        epw_code=epw_code,
        parent_epw=parent_epw,
        overrides=overrides,
    )

    assert "filirobj" not in builder.epw_final_aniso
