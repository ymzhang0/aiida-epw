from pathlib import Path

import pytest

from aiida import orm
from aiida.common.datastructures import StashMode
from aiida.common import exceptions
from aiida.common.warnings import AiidaDeprecationWarning
from aiida_quantumespresso.calculations.ph import PhCalculation
from aiida_quantumespresso.calculations.pw import PwCalculation

from aiida_epw.calculations.epw import EpwCalculation
from aiida_epw.common import RestartType


def generate_kpoints_mesh(mesh):
    """Return a `KpointsData` with the provided mesh."""
    kpoints = orm.KpointsData()
    kpoints.set_kpoints_mesh(mesh)
    return kpoints


def generate_kpoints_list(points):
    """Return a `KpointsData` with the provided explicit point list."""
    kpoints = orm.KpointsData()
    kpoints.set_kpoints(points)
    return kpoints


def test_epw_exposes_only_typed_gap_data_outputs():
    """Test that legacy raw gap-function outputs are no longer exposed."""
    output_names = EpwCalculation.spec().outputs.keys()

    assert "iso_gap_data" in output_names
    assert "aniso_gap0_data" in output_names
    assert "iso_gap_functions" not in output_names
    assert "aniso_gap_functions" not in output_names


@pytest.fixture
def generate_inputs_epw(fixture_code):
    """Return basic inputs for `EpwCalculation`."""

    def _generate_inputs(parameters=None, **overrides):
        inputs = {
            "code": fixture_code("epw.epw"),
            "parameters": orm.Dict(parameters or {"INPUTEPW": {}}),
            "kpoints": generate_kpoints_mesh([2, 2, 2]),
            "qpoints": generate_kpoints_mesh([2, 2, 1]),
            "kfpoints": generate_kpoints_mesh([4, 4, 4]),
            "qfpoints": generate_kpoints_mesh([4, 4, 2]),
            "metadata": {
                "options": {
                    "resources": {
                        "num_machines": 1,
                        "num_mpiprocs_per_machine": 1,
                    },
                    "max_wallclock_seconds": 1800,
                }
            },
        }
        inputs.update(overrides)
        return inputs

    return _generate_inputs


def test_epw_default_mesh_inputs(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that plugin-managed meshes are written to the EPW input file."""
    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", generate_inputs_epw())

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()

    assert "outdir = './out/'" in input_contents
    assert "dvscf_dir = 'save'" in input_contents
    assert "prefix = 'aiida'" in input_contents
    assert "nk1 = 2" in input_contents
    assert "nq3 = 1" in input_contents
    assert "nkf3 = 4" in input_contents
    assert "nqf2 = 4" in input_contents
    assert calc_info.retrieve_list == ["aiida.out"]
    assert calc_info.retrieve_temporary_list == []
    assert calc_info.retrieve_singlefile_list == []
    assert calc_info.codes_info[0].stdout_name == "aiida.out"


def test_epw_writes_explicit_fine_point_files(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that explicit fine grids are written to separate point-list files."""
    inputs = generate_inputs_epw(
        kfpoints=generate_kpoints_list([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]]),
        qfpoints=generate_kpoints_list([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5]]),
    )

    generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    kfpoints_contents = Path(fixture_sandbox.abspath, "kfpoints.kpt").read_text()
    qfpoints_contents = Path(fixture_sandbox.abspath, "qfpoints.kpt").read_text()

    assert "filkf = 'kfpoints.kpt'" in input_contents
    assert "filqf = 'qfpoints.kpt'" in input_contents
    assert "nkf1" not in input_contents
    assert "nqf1" not in input_contents
    assert kfpoints_contents.splitlines()[0] == "2 crystal"
    assert qfpoints_contents.splitlines()[0] == "2 crystal"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("outdir", "./custom-out"),
        ("nk1", 8),
    ],
)
def test_epw_rejects_plugin_managed_keywords(
    fixture_sandbox, generate_calc_job, generate_inputs_epw, key, value
):
    """Test that users cannot override keywords managed by the plugin."""
    inputs = generate_inputs_epw(parameters={"INPUTEPW": {key: value}})

    with pytest.raises(ValueError, match=rf"parameters\.INPUTEPW\.{key}"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


@pytest.mark.parametrize(
    "key",
    [
        "epwread",
        "epwwrite",
        "epbread",
        "epbwrite",
        "restart",
        "ep_coupling",
        "elph",
        "ephwrite",
        "epmatkqread",
    ],
)
def test_epw_allows_user_restart_keywords(key):
    """Test that restart-related parameters are not rejected as plugin-managed."""
    EpwCalculation.validate_blocked_keywords({"INPUTEPW": {key: True}})


def test_epw_accepts_user_filkf_filqf(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that users can specify custom filkf and filqf names and the grid files are written accordingly."""
    inputs = generate_inputs_epw(
        kfpoints=generate_kpoints_list([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]]),
        qfpoints=generate_kpoints_list([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5]]),
        parameters={
            "INPUTEPW": {
                "filkf": "user_kfpoints.kpt",
                "filqf": "user_qfpoints.kpt",
            }
        },
    )

    generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    kfpoints_contents = Path(fixture_sandbox.abspath, "user_kfpoints.kpt").read_text()
    qfpoints_contents = Path(fixture_sandbox.abspath, "user_qfpoints.kpt").read_text()

    assert "filkf = 'user_kfpoints.kpt'" in input_contents
    assert "filqf = 'user_qfpoints.kpt'" in input_contents
    assert kfpoints_contents.splitlines()[0] == "2 crystal"
    assert qfpoints_contents.splitlines()[0] == "2 crystal"


def test_epw_allows_user_amass_parameter(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that `amass` remains user-configurable."""
    inputs = generate_inputs_epw(parameters={"INPUTEPW": {"amass": 28.085}})

    generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    assert "amass" in input_contents


def test_epw_parallelization_flags_are_added_to_cmdline(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that the explicit `parallelization` input is translated to cmdline flags."""
    inputs = generate_inputs_epw(parallelization=orm.Dict({"npool": 2, "nimage": 4}))

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert calc_info.codes_info[0].cmdline_params == [
        "-nimage",
        "4",
        "-npool",
        "2",
        "-in",
        "aiida.in",
    ]


def test_epw_accepts_parser_options_setting(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that parser settings are ignored instead of failing submission validation."""
    inputs = generate_inputs_epw(
        settings=orm.Dict({"parser_options": {"include_xml": False}})
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert calc_info.retrieve_list == ["aiida.out"]


def test_epw_accepts_manual_proj_for_wannierize(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
):
    """Direct EPW Wannierization should accept manual `proj` lists."""
    inputs = generate_inputs_epw(
        parameters={"INPUTEPW": {"wannierize": True, "proj": ["Si:s", "Si:p"]}},
        parent_folder_nscf=generate_remote_data(fixture_localhost, "/remote/nscf"),
    )

    generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    assert "wannierize = .true." in input_contents
    assert "proj(1) = 'Si:s'" in input_contents
    assert "proj(2) = 'Si:p'" in input_contents


def test_epw_requires_nscf_parent_for_wannierize(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Direct EPW Wannierization should always stage an NSCF parent."""
    inputs = generate_inputs_epw(
        parameters={"INPUTEPW": {"wannierize": True, "proj": ["Si:s"]}}
    )

    with pytest.raises(ValueError, match="parent_folder_nscf"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_rejects_auto_projections_for_wannierize(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
):
    """Only manual `proj` entries are supported for EPW Wannierization."""
    inputs = generate_inputs_epw(
        parameters={
            "INPUTEPW": {"wannierize": True, "auto_projections": True, "proj": ["Si:s"]}
        },
        parent_folder_nscf=generate_remote_data(fixture_localhost, "/remote/nscf"),
    )

    with pytest.raises(ValueError, match="auto_projections"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_requires_manual_proj_for_wannierize(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
):
    """Direct EPW Wannierization should require explicit manual projections."""
    inputs = generate_inputs_epw(
        parameters={"INPUTEPW": {"wannierize": True}},
        parent_folder_nscf=generate_remote_data(fixture_localhost, "/remote/nscf"),
    )

    with pytest.raises(ValueError, match="Manual `proj` entries"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_additional_retrieve_list_emits_deprecation_warning(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that legacy additional retrieve settings match QE namelist behavior."""
    inputs = generate_inputs_epw(
        settings=orm.Dict({"ADDITIONAL_RETRIEVE_LIST": ["custom.dat"]})
    )

    with pytest.warns(AiidaDeprecationWarning) as captured_warnings:
        calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert calc_info.retrieve_list == ["aiida.out", "custom.dat"]
    assert any(
        "ADDITIONAL_RETRIEVE_LIST" in str(warning.message)
        for warning in captured_warnings.list
    )


def test_epw_rejects_invalid_parallelization_flag(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that unknown parallelization flags are rejected at validation time."""
    inputs = generate_inputs_epw(parallelization=orm.Dict({"unknown": 2}))

    with pytest.raises(ValueError, match="Unknown flags in `parallelization`"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_rejects_parallelization_conflict_with_cmdline(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that `parallelization` and raw cmdline flags cannot specify the same option twice."""
    inputs = generate_inputs_epw(
        parallelization=orm.Dict({"npool": 2}),
        settings=orm.Dict({"CMDLINE": ["-nk", "2"]}),
    )

    with pytest.raises(exceptions.InputValidationError, match="conflicts"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


@pytest.mark.parametrize("flag_name", ["npool", "nk", "nimage"])
def test_epw_parallelization_cmdline_deprecation_warning(
    fixture_sandbox, generate_calc_job, generate_inputs_epw, flag_name
):
    """Test that manual parallelization flags in CMDLINE emit the QE-style deprecation warning."""
    extra_cmdline_args = [f"-{flag_name}", "2"]
    inputs = generate_inputs_epw(settings=orm.Dict({"CMDLINE": extra_cmdline_args}))

    with pytest.warns(AiidaDeprecationWarning) as captured_warnings:
        calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert calc_info.codes_info[0].cmdline_params == extra_cmdline_args + [
        "-in",
        "aiida.in",
    ]
    assert any(
        "parallelization flags" in str(warning.message)
        for warning in captured_warnings.list
    )


def test_epw_rejects_duplicate_parallelization_aliases_in_cmdline(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that duplicate aliases to the same parallelization flag are rejected."""
    inputs = generate_inputs_epw(
        settings=orm.Dict({"CMDLINE": ["-nk", "2", "-npools", "2"]})
    )

    with pytest.raises(exceptions.InputValidationError, match="Conflicting"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


@pytest.mark.parametrize("input_name", ["parent_folder_chk", "parent_folder_epw"])
def test_epw_rejects_wannierize_with_restart_parent(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
    input_name,
):
    """Test that wannierization cannot be mixed with restart parents."""
    inputs = generate_inputs_epw(parameters={"INPUTEPW": {"wannierize": True}})
    inputs[input_name] = generate_remote_data(
        fixture_localhost, fixture_sandbox.abspath
    )

    with pytest.raises(ValueError, match="wannierize"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_rejects_generic_parent_folder(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
):
    """Test that the inherited generic parent-folder port is not accepted."""
    inputs = generate_inputs_epw(
        parent_folder=generate_remote_data(fixture_localhost, fixture_sandbox.abspath)
    )

    with pytest.raises(ValueError, match="parent_folder"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_stages_nscf_parent_output_folder(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
):
    """Test that the NSCF parent stages save, xml, wfc*, and hubnoS* into out/."""
    parent_folder = generate_remote_data(
        fixture_localhost, "/remote/nscf", "quantumespresso.pw"
    )
    nscf_out = Path(
        parent_folder.get_remote_path(), PwCalculation._OUTPUT_SUBFOLDER
    ).as_posix()

    expected_entries = {
        (
            parent_folder.computer.uuid,
            Path(nscf_out, "aiida.save").as_posix(),
            Path(EpwCalculation._OUTPUT_SUBFOLDER, "aiida.save").as_posix(),
        ),
        (
            parent_folder.computer.uuid,
            Path(nscf_out, "aiida.xml").as_posix(),
            Path(EpwCalculation._OUTPUT_SUBFOLDER, "aiida.xml").as_posix(),
        ),
        (
            parent_folder.computer.uuid,
            Path(nscf_out, "aiida.wfc*").as_posix(),
            EpwCalculation._OUTPUT_SUBFOLDER,
        ),
    }

    # 1. Default (symlink mode when PARENT_FOLDER_SYMLINK is not specified)
    inputs_default = generate_inputs_epw(parent_folder_nscf=parent_folder)
    calc_info_default = generate_calc_job(fixture_sandbox, "epw.epw", inputs_default)

    assert expected_entries.issubset(set(calc_info_default.remote_symlink_list))
    assert (
        parent_folder.computer.uuid,
        nscf_out,
        EpwCalculation._OUTPUT_SUBFOLDER,
    ) not in calc_info_default.remote_symlink_list

    # 2. Explicit copy mode
    inputs_copy = generate_inputs_epw(
        parent_folder_nscf=parent_folder,
        settings=orm.Dict({"PARENT_FOLDER_SYMLINK": False}),
    )
    calc_info_copy = generate_calc_job(fixture_sandbox, "epw.epw", inputs_copy)
    assert expected_entries.issubset(set(calc_info_copy.remote_copy_list))

    # 3. Symlink mode with USE_HUBBARD_U
    inputs_hubbard = generate_inputs_epw(
        parent_folder_nscf=parent_folder,
        settings=orm.Dict({"USE_HUBBARD_U": True}),
    )
    calc_info_hubbard = generate_calc_job(fixture_sandbox, "epw.epw", inputs_hubbard)

    expected_hubbard = expected_entries | {
        (
            parent_folder.computer.uuid,
            Path(nscf_out, "aiida.hubnoS*").as_posix(),
            EpwCalculation._OUTPUT_SUBFOLDER,
        )
    }
    assert expected_hubbard.issubset(set(calc_info_hubbard.remote_symlink_list))
    assert not expected_hubbard.intersection(set(calc_info_hubbard.remote_copy_list))


def test_epw_stages_chk_parent_into_requested_transport_list(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
):
    """Test that Wannier checkpoint files follow the selected copy/symlink mode."""
    parent_folder = generate_remote_data(fixture_localhost, "/remote/chk")
    inputs = generate_inputs_epw(
        parent_folder_chk=parent_folder,
        settings=orm.Dict({"PARENT_FOLDER_SYMLINK": False}),
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    expected = {
        (
            parent_folder.computer.uuid,
            Path(parent_folder.get_remote_path(), "aiida.chk").as_posix(),
            "aiida.chk",
        ),
        (
            parent_folder.computer.uuid,
            Path(parent_folder.get_remote_path(), "aiida.bvec").as_posix(),
            "aiida.bvec",
        ),
        (
            parent_folder.computer.uuid,
            Path(parent_folder.get_remote_path(), "aiida.mmn").as_posix(),
            "aiida.wannier90.mmn",
        ),
    }

    assert expected.issubset(set(calc_info.remote_copy_list))
    assert not expected.intersection(set(calc_info.remote_symlink_list))


def test_epw_stages_epw_restart_files_without_copying_epmatwp(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
):
    """Test that EPW restart staging links the large `epmatwp` file and copies metadata files."""
    parent_folder = generate_remote_data(fixture_localhost, "/remote/epw")
    inputs = generate_inputs_epw(
        restart_type=RestartType.EPWREAD,
        parameters={"INPUTEPW": {}},
        parent_folder_epw=parent_folder,
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert (
        parent_folder.computer.uuid,
        Path(
            parent_folder.get_remote_path(),
            f"{EpwCalculation._OUTPUT_SUBFOLDER}/{EpwCalculation._PREFIX}.epmatwp",
        ).as_posix(),
        Path(
            f"{EpwCalculation._OUTPUT_SUBFOLDER}/{EpwCalculation._PREFIX}.epmatwp"
        ).as_posix(),
    ) in calc_info.remote_symlink_list

    expected_copied = {
        "crystal.fmt",
        "epwdata.fmt",
        "vmedata.fmt",
        "dmedata.fmt",
        "aiida.kgmap",
        "aiida.kmap",
        "aiida.ukk",
        "aiida.mmn",
        "aiida.bvec",
    }
    # copied or, with the default symlink usage, symlinked
    copied_targets = {
        entry[2] for entry in calc_info.remote_copy_list + calc_info.remote_symlink_list
    }
    assert expected_copied.issubset(copied_targets)
    assert EpwCalculation._OUTPUT_SUBFOLDER not in copied_targets
    assert Path(EpwCalculation._OUTPUT_SUBFOLDER).as_posix() not in copied_targets


def test_epw_stages_ph_stash_folder_by_target_basepath(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
):
    """Test that stashed PH folders use their target base path instead of `get_remote_path()`."""
    parent_folder = orm.RemoteStashFolderData(
        stash_mode=StashMode.COPY,
        target_basepath="/stash/ph",
        source_list=["out", "DYN_MAT"],
    )
    parent_folder.computer = fixture_localhost

    inputs = generate_inputs_epw(
        parent_folder_ph=parent_folder,
        settings=orm.Dict({"NUMBER_OF_QPOINTS": 1, "PARENT_FOLDER_SYMLINK": True}),
    )

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    assert (
        parent_folder.computer.uuid,
        Path(
            "/stash/ph", PhCalculation._OUTPUT_SUBFOLDER, "_ph0", "aiida.phsave"
        ).as_posix(),
        Path("save", "aiida.phsave").as_posix(),
    ) in calc_info.remote_copy_list
    assert not calc_info.remote_symlink_list


def test_epw_stage_ph_parent_hubbard_u(
    fixture_sandbox, fixture_localhost, generate_calc_job, generate_inputs_epw
):
    """Test that USE_HUBBARD_U in settings stages dnsscf, dnsbare, and occup files."""
    parent_folder = orm.RemoteStashFolderData(
        stash_mode=StashMode.COPY,
        target_basepath="/stash/ph",
        source_list=["out", "DYN_MAT"],
    )
    parent_folder.computer = fixture_localhost

    # 1. When USE_HUBBARD_U is True
    inputs_dftu = generate_inputs_epw(
        parent_folder_ph=parent_folder,
        settings=orm.Dict({"NUMBER_OF_QPOINTS": 2, "USE_HUBBARD_U": True}),
    )
    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs_dftu)

    outdir = PhCalculation._OUTPUT_SUBFOLDER

    # Check q1 and q2 dnsscf / dnsbare
    assert (
        parent_folder.computer.uuid,
        Path("/stash/ph", outdir, "_ph0", "aiida.dnsscf").as_posix(),
        Path("save", "aiida.dnsscf_q1").as_posix(),
    ) in calc_info.remote_copy_list
    assert (
        parent_folder.computer.uuid,
        Path("/stash/ph", outdir, "_ph0", "aiida.dnsbare").as_posix(),
        Path("save", "aiida.dnsbare_q1").as_posix(),
    ) in calc_info.remote_copy_list
    assert (
        parent_folder.computer.uuid,
        Path("/stash/ph", outdir, "_ph0", "aiida.q_2", "aiida.dnsscf").as_posix(),
        Path("save", "aiida.dnsscf_q2").as_posix(),
    ) in calc_info.remote_copy_list
    assert (
        parent_folder.computer.uuid,
        Path("/stash/ph", outdir, "_ph0", "aiida.q_2", "aiida.dnsbare").as_posix(),
        Path("save", "aiida.dnsbare_q2").as_posix(),
    ) in calc_info.remote_copy_list

    # Check occup.txt -> aiida.occup
    assert (
        parent_folder.computer.uuid,
        Path("/stash/ph", outdir, "aiida.save", "occup.txt").as_posix(),
        Path("save", "aiida.occup").as_posix(),
    ) in calc_info.remote_copy_list

    # 2. When USE_HUBBARD_U is False (default)
    inputs_default = generate_inputs_epw(
        parent_folder_ph=parent_folder,
        settings=orm.Dict({"NUMBER_OF_QPOINTS": 2}),
    )
    calc_info_default = generate_calc_job(fixture_sandbox, "epw.epw", inputs_default)

    destinations = [entry[2] for entry in calc_info_default.remote_copy_list]
    assert not any("dnsbare" in dest for dest in destinations)
    assert not any("dnsscf" in dest for dest in destinations)
    assert not any("occup" in dest for dest in destinations)


def test_epw_eliashberg_parameters(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that Eliashberg parameters are correctly written to the EPW input file."""
    inputs = generate_inputs_epw(
        momentum_dependence=orm.Bool(True),
        full_bandwidth=orm.Bool(False),
        real_axis=orm.Bool(False),
        analytical_continuation=orm.Str("pade"),
    )
    generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    assert "eliashberg = .true." in input_contents
    assert "laniso = .true." in input_contents
    assert "liso = .false." in input_contents
    assert "fbw = .false." in input_contents
    assert "lreal = .false." in input_contents
    assert "limag = .true." in input_contents
    assert "lpade = .true." in input_contents
    assert "lacon = .false." in input_contents


def test_epw_eliashberg_parameters_continuation_none(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that analytical_continuation='none' writes lpade/lacon as False."""
    inputs = generate_inputs_epw(
        momentum_dependence=orm.Bool(False),
        full_bandwidth=orm.Bool(False),
        real_axis=orm.Bool(True),
        analytical_continuation=orm.Str("none"),
    )
    generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    assert "eliashberg = .true." in input_contents
    assert "laniso = .false." in input_contents
    assert "liso = .true." in input_contents
    assert "fbw = .false." in input_contents
    assert "lreal = .true." in input_contents
    assert "limag = .false." in input_contents
    assert "lpade = .false." in input_contents
    assert "lacon = .false." in input_contents


@pytest.mark.parametrize(
    ("restart_type", "parameters", "expected_entries"),
    [
        (
            RestartType.NONE,
            {},
            ("epwread = .false.", "epwwrite = .true.", "epbwrite = .true."),
        ),
        (
            RestartType.EPHWRITE_RESTART,
            {},
            ("epwread = .true.", "restart = .true.", "ephwrite = .true."),
        ),
        (
            RestartType.EPHREAD,
            {"scattering": True},
            ("epwread = .true.", "ep_coupling = .false.", "epmatkqread = .true."),
        ),
        (
            RestartType.EPWREAD,
            {},
            ("epwread = .true.", "epwwrite = .false.", "epbwrite = .false."),
        ),
    ],
)
def test_epw_restart_type_parameter(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
    restart_type,
    parameters,
    expected_entries,
):
    """Restart modes write the plugin-managed EPW input keywords."""
    inputs = generate_inputs_epw(
        restart_type=restart_type,
        parameters={"INPUTEPW": parameters},
        **(
            {}
            if restart_type is RestartType.NONE
            else {
                "parent_folder_epw": generate_remote_data(
                    fixture_localhost, "/remote/epw"
                )
            }
        ),
    )

    generate_calc_job(fixture_sandbox, "epw.epw", inputs)
    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()

    for entry in expected_entries:
        assert entry in input_contents


def _staged(calc_info):
    """Destination paths of all remote copies and symlinks of a calculation."""
    return [entry[2] for entry in calc_info.remote_copy_list + calc_info.remote_symlink_list]


@pytest.mark.parametrize(
    ("read_from", "resume", "eliashberg", "expected_entries", "expected_staged"),
    [
        (
            "none",
            False,
            False,
            ("epbread = .false.", "epwread = .false.", "epbwrite = .true.", "epwwrite = .true."),
            (),
        ),
        (
            "epb",
            False,
            False,
            ("epbread = .true.", "epwread = .false.", "epwwrite = .true."),
            ("out/aiida.epb*",),
        ),
        (
            "wannier",
            False,
            True,
            ("epwread = .true.", "elph = .true.", "ephwrite = .true.", "epwwrite = .false."),
            ("out/aiida.epmatwp",),
        ),
        (
            "fine",
            False,
            True,
            ("epwread = .true.", "elph = .false.", "ep_coupling = .false.", "ephwrite = .false."),
            ("out/aiida.ephmat",),
        ),
        (
            "wannier",
            True,
            False,
            ("epwread = .true.", "restart = .true."),
            ("restart.fmt",),
        ),
    ],
)
def test_epw_read_from_resume(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
    read_from,
    resume,
    eliashberg,
    expected_entries,
    expected_staged,
):
    """`read_from` sets the read flags and the staged files; `resume` adds the checkpoint."""
    extra = {}
    if read_from != "none":
        extra["parent_folder_epw"] = generate_remote_data(fixture_localhost, "/remote/epw")
    if resume:
        extra["resume"] = orm.Bool(True)
    if eliashberg:
        extra["momentum_dependence"] = orm.Bool(False)
    inputs = generate_inputs_epw(read_from=read_from, parameters={"INPUTEPW": {}}, **extra)

    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)
    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()

    for entry in expected_entries:
        assert entry in input_contents
    staged = _staged(calc_info)
    for path in expected_staged:
        assert path in staged
    if read_from != "fine":
        assert "out/aiida.ephmat" not in staged


def test_epw_read_from_conflicting_parameter(
    fixture_sandbox, fixture_localhost, generate_calc_job, generate_inputs_epw, generate_remote_data
):
    """An explicit flag that contradicts `read_from` is refused instead of silently overwritten."""
    inputs = generate_inputs_epw(
        read_from="fine",
        momentum_dependence=orm.Bool(False),
        parameters={"INPUTEPW": {"elph": True}},
        parent_folder_epw=generate_remote_data(fixture_localhost, "/remote/epw"),
    )
    with pytest.raises(ValueError, match="elph"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


@pytest.mark.parametrize(
    ("extra", "with_parent", "message"),
    [
        ({"read_from": "none", "resume": True}, False, "resume"),
        ({"read_from": "wannier"}, False, "parent_folder_epw"),
        ({}, True, "read_from"),
        ({"read_from": "wannier", "restart_type": "ephread"}, True, "deprecated"),
    ],
)
def test_epw_read_from_invalid_combinations(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_epw,
    generate_remote_data,
    extra,
    with_parent,
    message,
):
    """Run modes that cannot be staged consistently are refused."""
    if with_parent:
        extra = {**extra, "parent_folder_epw": generate_remote_data(fixture_localhost, "/remote/epw")}
    inputs = generate_inputs_epw(parameters={"INPUTEPW": {}}, **extra)
    with pytest.raises(ValueError, match=message):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_restart_type_deprecated(
    fixture_sandbox, fixture_localhost, generate_calc_job, generate_inputs_epw, generate_remote_data
):
    """The former `restart_type` still works and warns."""
    from aiida.common.warnings import AiidaDeprecationWarning

    inputs = generate_inputs_epw(
        restart_type="ephread",
        parameters={"INPUTEPW": {}},
        parent_folder_epw=generate_remote_data(fixture_localhost, "/remote/epw"),
    )
    with pytest.warns(AiidaDeprecationWarning, match="restart_type"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)
def test_epw_filirobj_parameter(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """Test that `filirobj` input is correctly staged and configured in epw.x input."""
    import io

    # 1. Test using a packaged file with valid fbw anisotropic inputs
    inputs_packaged = generate_inputs_epw(
        filirobj=orm.Str("ir_nlambda6_ndigit8.dat"),
        momentum_dependence=orm.Bool(True),
        full_bandwidth=orm.Bool(True),
    )
    generate_calc_job(fixture_sandbox, "epw.epw", inputs_packaged)
    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    assert "filirobj = 'ir_nlambda6_ndigit8.dat'" in input_contents
    assert Path(fixture_sandbox.abspath, "ir_nlambda6_ndigit8.dat").exists()

    # 2. Test using a custom SinglefileData
    file_content = b"custom ir basis data content"
    custom_file = orm.SinglefileData(
        io.BytesIO(file_content), filename="custom_basis.dat"
    )
    inputs_custom = generate_inputs_epw(
        filirobj=custom_file,
        momentum_dependence=orm.Bool(True),
        full_bandwidth=orm.Bool(True),
    )
    generate_calc_job(fixture_sandbox, "epw.epw", inputs_custom)
    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    assert "filirobj = 'custom_basis.dat'" in input_contents
    assert (
        Path(fixture_sandbox.abspath, "custom_basis.dat").read_bytes() == file_content
    )

    # 3. Test invalid packaged file raises ValueError
    inputs_invalid = generate_inputs_epw(
        filirobj=orm.Str("nonexistent_file.dat"),
        momentum_dependence=orm.Bool(True),
        full_bandwidth=orm.Bool(True),
    )
    with pytest.raises(
        ValueError, match="Built-in basis file 'nonexistent_file.dat' not found"
    ):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs_invalid)

    # 4. momentum_dependence alone should not imply a sparse-IR basis file
    inputs_md = generate_inputs_epw(
        momentum_dependence=orm.Bool(True),
        full_bandwidth=orm.Bool(True),
    )
    generate_calc_job(fixture_sandbox, "epw.epw", inputs_md)
    input_contents = Path(fixture_sandbox.abspath, "aiida.in").read_text()
    assert "filirobj" not in input_contents
    assert "gridsamp" not in input_contents


def test_epw_filirobj_validation(generate_inputs_epw):
    """Test that `filirobj` is rejected if calculation is not anisotropic FBW."""
    from aiida_epw.calculations.epw import EpwCalculation

    # Isotropic (momentum_dependence missing/False) with filirobj should fail
    inputs_iso = generate_inputs_epw(
        filirobj=orm.Str("ir_nlambda6_ndigit8.dat"),
        full_bandwidth=orm.Bool(True),
    )
    assert "anisotropic Eliashberg calculations" in EpwCalculation.validate_inputs(
        inputs_iso, None
    )

    # FSR (full_bandwidth missing/False) with filirobj should fail
    inputs_fsr = generate_inputs_epw(
        filirobj=orm.Str("ir_nlambda6_ndigit8.dat"),
        momentum_dependence=orm.Bool(True),
        full_bandwidth=orm.Bool(False),
    )
    assert "full-bandwidth Eliashberg calculations" in EpwCalculation.validate_inputs(
        inputs_fsr, None
    )

    # FBW Anisotropic should pass
    inputs_valid = generate_inputs_epw(
        filirobj=orm.Str("ir_nlambda6_ndigit8.dat"),
        momentum_dependence=orm.Bool(True),
        full_bandwidth=orm.Bool(True),
    )
    assert EpwCalculation.validate_inputs(inputs_valid, None) is None


def test_epw_spin_fluctuation_and_chi0_inputs(
    fixture_sandbox, generate_calc_job, generate_inputs_epw, tmp_path
):
    """The a2F / spin-fluctuation / chi0 files are staged and their keywords written."""
    import io

    ffac = orm.FolderData()
    ffac.base.repository.put_object_from_filelike(io.BytesIO(b"1"), "ffac_1.bin")
    ffac.base.repository.put_object_from_filelike(io.BytesIO(b"2"), "ffac_2.bin")
    inputs = generate_inputs_epw(
        parameters={
            "INPUTEPW": {
                "lchi0": True,
                "chi0_ecut": 16.0,
                "chi0_iw": [0.0333, 0.0989],
                "eliashberg": True,
            }
        },
        qfpoints=generate_kpoints_list([[0.125, 0.125, 0.125], [0.125, 0.125, 0.375]]),
        fila2f=orm.SinglefileData(io.BytesIO(b"a2f"), filename="v.a2f"),
        kel_iso=orm.SinglefileData(io.BytesIO(b"# kel\n"), filename="v.kel_iso"),
        chi0_fxc=orm.SinglefileData(io.BytesIO(b"ixc"), filename="ixc_g.bin"),
        chi0_ffac=ffac,
    )
    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    with fixture_sandbox.open("aiida.in") as handle:
        content = handle.read()
    assert "fila2f = 'input.a2f'" in content
    assert "kel_iso" not in content
    assert "chi0_fxc = 'chi0_fxc.bin'" in content
    assert "chi0_ffac = 'ffac/ffac'" in content
    assert "chi0_iw(1) =" in content and "chi0_iw(2) =" in content

    targets = sorted(entry[2] for entry in calc_info.local_copy_list)
    assert targets == [
        "aiida.kel_iso",
        "chi0_fxc.bin",
        "ffac/ffac_1.bin",
        "ffac/ffac_2.bin",
        "input.a2f",
    ]
    assert "chi0_*.dat" in calc_info.retrieve_list


def test_epw_spin_fluctuation_keyword_conflict(
    fixture_sandbox, generate_calc_job, generate_inputs_epw
):
    """A keyword owned by an input node cannot also be set in `parameters`."""
    import io

    inputs = generate_inputs_epw(
        parameters={"INPUTEPW": {"fila2f": "something.dat"}},
        fila2f=orm.SinglefileData(io.BytesIO(b"x"), filename="v.a2f"),
    )
    with pytest.raises(exceptions.InputValidationError, match="fila2f"):
        generate_calc_job(fixture_sandbox, "epw.epw", inputs)


def test_epw_filkel_staging(fixture_sandbox, generate_calc_job, generate_inputs_epw):
    """`filkel` is symlinked as `kel`, sets the keyword and retrieves `aiida.kel_iso`; no fine q mesh is written."""
    inputs = generate_inputs_epw(
        parameters={"INPUTEPW": {"kel_ci_scale": 0.5, "elph": True}},
    )
    computer = inputs["code"].computer
    inputs["filkel"] = orm.RemoteData(computer=computer, remote_path="/scratch/sctk/kel")
    inputs["filkel_prefix"] = orm.Str("vsctk")
    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)

    with fixture_sandbox.open("aiida.in") as handle:
        content = handle.read()
    assert "filkel = 'kel/vsctk'" in content
    assert "nqf1" not in content and "filqf" not in content
    assert (computer.uuid, "/scratch/sctk/kel", "kel") in calc_info.remote_symlink_list
    assert "aiida.kel_iso" in calc_info.retrieve_list


@pytest.mark.parametrize(
    "parameters, extra, message",
    [
        ({"elph": True}, "filkel", "kel_ci_scale"),
        ({"kel_ci_scale": 0.5, "filqf": "q.txt"}, "filkel", "sets the fine q points"),
        ({"kel_sf": True}, None, "kel_iso"),
        ({"fila2f_sf": "x"}, None, "not read by EPW any more"),
        ({"wstail": True}, None, "full-bandwidth"),
        ({"filkel": "kel/aiida"}, None, "set automatically"),
    ],
)
def test_epw_kel_validation(generate_inputs_epw, parameters, extra, message):
    """Invalid combinations of the SCTK-kernel inputs are rejected."""
    from aiida_epw.calculations.epw import EpwCalculation

    inputs = generate_inputs_epw(parameters={"INPUTEPW": parameters})
    if extra == "filkel":
        inputs["filkel"] = orm.RemoteData(computer=inputs["code"].computer, remote_path="/scratch/kel")
    assert message in EpwCalculation.validate_inputs(inputs, None)


def test_epw_kel_iso_with_wstail_is_valid(generate_inputs_epw):
    """The Eliashberg stage with `kel_iso`, `kel_sf`, `kel_coulomb` and `wstail` validates."""
    import io

    from aiida_epw.calculations.epw import EpwCalculation

    inputs = generate_inputs_epw(
        parameters={"INPUTEPW": {"kel_sf": True, "kel_coulomb": True, "wstail": True}},
        full_bandwidth=orm.Bool(True),
        kel_iso=orm.SinglefileData(io.BytesIO(b"x"), filename="aiida.kel_iso"),
    )
    assert EpwCalculation.validate_inputs(inputs, None) is None


def test_epw_kel_only_retrieves_kel_eres(fixture_sandbox, generate_calc_job, generate_inputs_epw):
    """A `kel_only` run with `kel_de > 0` retrieves the energy-resolved kernel file."""
    inputs = generate_inputs_epw(
        parameters={"INPUTEPW": {"kel_ci_scale": 0.5, "elph": True, "kel_only": True, "kel_de": 0.05}},
    )
    inputs["filkel"] = orm.RemoteData(computer=inputs["code"].computer, remote_path="/scratch/sctk/kel")
    calc_info = generate_calc_job(fixture_sandbox, "epw.epw", inputs)
    assert "aiida.kel_iso" in calc_info.retrieve_list
    assert "aiida.kel_eres" in calc_info.retrieve_list


@pytest.mark.parametrize(
    "parameters, with_filkel, message",
    [
        ({"kel_only": True}, False, "needs the `filkel` input"),
        ({"kel_only": True, "kel_ci_scale": 0.5, "eliashberg": True}, True, "stops after the SCTK kernels"),
    ],
)
def test_epw_kel_only_validation(generate_inputs_epw, parameters, with_filkel, message):
    """`kel_only` needs `filkel` and cannot be combined with the Eliashberg stage."""
    from aiida_epw.calculations.epw import EpwCalculation

    inputs = generate_inputs_epw(parameters={"INPUTEPW": parameters})
    if with_filkel:
        inputs["filkel"] = orm.RemoteData(computer=inputs["code"].computer, remote_path="/scratch/kel")
    assert message in EpwCalculation.validate_inputs(inputs, None)
