"""Plugin to create a Quantum Espresso epw.x input file."""

import numbers
import warnings
from pathlib import Path

from aiida import orm
from aiida.common import datastructures, exceptions
from aiida.common.warnings import AiidaDeprecationWarning
from aiida.orm.nodes.data.base import to_aiida_type
from aiida_quantumespresso.calculations import (
    BasePwCpInputGenerator,
    _pop_parser_options,
    _case_transform_dict,
    _uppercase_dict,
)
from aiida_quantumespresso.calculations.namelists import NamelistsCalculation
from aiida_quantumespresso.calculations.ph import PhCalculation
from aiida_quantumespresso.calculations.pw import PwCalculation
from aiida_quantumespresso.utils.convert import convert_input_to_namelist_entry

from aiida_epw.data import (
    A2fData,
    AnisoGap0Data,
    PA2fData,
    DosData,
    PDosData,
    PhDosData,
    IsoGapData,
    LambdaFSData,
)

from aiida_epw.common.types import ReadFrom
from aiida_epw.tools.workchain import get_parent_ph_qpoint_ibz_count


def _lowercase_dict(dictionary, dict_name):
    return _case_transform_dict(dictionary, dict_name, "_lowercase_dict", str.lower)


def serialize_restart_type(value):
    """Serialize a restart mode to the ``RestartType`` AiiDA enum input."""
    from aiida.orm import EnumData

    from aiida_epw.common.types import RestartType

    if isinstance(value, EnumData):
        return value
    if isinstance(value, RestartType):
        return EnumData(value)
    if isinstance(value, str):
        try:
            return EnumData(RestartType(value.lower()))
        except ValueError as exception:
            raise ValueError(
                f"Invalid restart type '{value}'. Supported values: "
                f"{[member.value for member in RestartType]}"
            ) from exception
    raise TypeError(f"Cannot serialize {value} to EnumData of RestartType")


def serialize_read_from(value):
    """Serialize a ``ReadFrom`` member or its value string to the AiiDA enum input ``read_from``."""
    from aiida.orm import EnumData

    from aiida_epw.common.types import to_read_from

    if isinstance(value, EnumData):
        return value
    return EnumData(to_read_from(value))


class EpwCalculation(NamelistsCalculation):
    """`CalcJob` implementation for the epw.x code of Quantum ESPRESSO."""

    # Keywords that cannot be set by the user but will be set by the plugin
    _blocked_keywords = [
        ("INPUTEPW", "outdir"),
        ("INPUTEPW", "prefix"),
        ("INPUTEPW", "dvscf_dir"),
        ("INPUTEPW", "nq1"),
        ("INPUTEPW", "nq2"),
        ("INPUTEPW", "nq3"),
        ("INPUTEPW", "nk1"),
        ("INPUTEPW", "nk2"),
        ("INPUTEPW", "nk3"),
        ("INPUTEPW", "nqf1"),
        ("INPUTEPW", "nqf2"),
        ("INPUTEPW", "nqf3"),
        ("INPUTEPW", "nkf1"),
        ("INPUTEPW", "nkf2"),
        ("INPUTEPW", "nkf3"),
        ("INPUTEPW", "eliashberg"),
        ("INPUTEPW", "filkel"),
        ("INPUTEPW", "filsctk"),
        ("INPUTEPW", "liso"),
        ("INPUTEPW", "laniso"),
        ("INPUTEPW", "fbw"),
        ("INPUTEPW", "lreal"),
        ("INPUTEPW", "limag"),
        ("INPUTEPW", "lpade"),
        ("INPUTEPW", "lacon"),
    ]

    _use_kpoints = True

    _default_namelists = ["INPUTEPW"]
    _default_parser = "epw.epw"

    # Default input and output files
    _PREFIX = "aiida"
    _DEFAULT_INPUT_FILE = "aiida.in"
    _DEFAULT_OUTPUT_FILE = "aiida.out"
    _OUTPUT_SUBFOLDER = "./out/"
    _FOLDER_SAVE = "save"
    _FOLDER_DYNAMICAL_MATRIX = "DYN_MAT"
    _kfpoints_input_file = "kfpoints.kpt"
    _qfpoints_input_file = "qfpoints.kpt"
    _OUTPUT_XML_TENSOR_FILE_NAME = "tensors.xml"
    _OUTPUT_DOS_FILE = _PREFIX + ".dos"
    _OUTPUT_PHDOS_FILE = _PREFIX + ".phdos"
    _OUTPUT_PHDOS_PROJ_FILE = _PREFIX + ".phdos_proj"
    _OUTPUT_A2F_FILE = _PREFIX + ".a2f"
    _OUTPUT_A2F_PROJ_FILE = _PREFIX + ".a2f_proj"
    _OUTPUT_LAMBDA_FS_FILE = _PREFIX + ".lambda_FS"
    _OUTPUT_LAMBDA_K_PAIRS_FILE = _PREFIX + ".lambda_k_pairs"
    _output_elbands_file = "band.eig"
    _output_phbands_file = "phband.freq"

    # Wannier-basis susceptibility / spin-fluctuation files (EPW branch ``epw-wchi``)
    _OUTPUT_CHI0_HEAD_FILE = "chi0_head.dat"
    _OUTPUT_CHI0_ORB_FILE = "chi0_orb.dat"
    _OUTPUT_CHI0_FF_FILE = "chi0_ff.dat"
    _INPUT_A2F_FILE = "input.a2f"
    _INPUT_CHI0_FXC_FILE = "chi0_fxc.bin"
    # SCTK kernels read by EPW itself (EPW branch ``epw-kel``)
    _FOLDER_KEL = "kel"
    _KEL_ISO_FILE = _PREFIX + ".kel_iso"
    _KEL_ERES_FILE = _PREFIX + ".kel_eres"
    # SCTK results folder read by the energy-resolved Eliashberg equations (eres)
    _FOLDER_SCTK = "sctk"
    _FOLDER_CHI0_FFAC = "ffac"
    _PREFIX_CHI0_FFAC = "ffac"

    _MAX_NSTEMP = 1000

    # Use symlink by default for parent calculations (NSCF, PH, CHK, EPW)
    _default_symlink_usage = True
    _PARALLELIZATION_FLAGS = BasePwCpInputGenerator._PARALLELIZATION_FLAGS
    _ENABLED_PARALLELIZATION_FLAGS = (
        "nimage",
        "npool",
    )
    _PARALLELIZATION_FLAG_ALIASES = BasePwCpInputGenerator._PARALLELIZATION_FLAG_ALIASES

    @classmethod
    def define(cls, spec):
        """Define the process specification."""
        super().define(spec)
        spec.input(
            "parameters",
            valid_type=orm.Dict,
            help="Parameters for the `epw.x` input file.",
        )
        spec.input(
            "read_from",
            valid_type=orm.EnumData,
            required=False,
            serializer=serialize_read_from,
            help=(
                "Stage of an earlier EPW run that this calculation starts from: `none` (from scratch, "
                "with the nscf, chk and ph parents), `epb` (coarse Bloch matrix elements), `wannier` "
                "(Wannier representation, prefix.epmatwp) or `fine` (fine-grid matrix elements, "
                "prefix.ephmat). Every value but `none` reads `parent_folder_epw`. It sets the read "
                "flags of INPUTEPW; a conflicting explicit value in `parameters` is an error."
            ),
        )
        spec.input(
            "resume",
            valid_type=orm.Bool,
            required=False,
            serializer=to_aiida_type,
            help=(
                "Continue an interrupted run of `parent_folder_epw` from its checkpoint "
                "(INPUTEPW restart = .true., restart.fmt). Needs a `read_from` other than `none`."
            ),
        )
        spec.input(
            "restart_type",
            valid_type=orm.EnumData,
            required=False,
            serializer=serialize_restart_type,
            help=(
                "Deprecated: use `read_from` and `resume`. Former run mode (none, ephwrite, ephread, "
                "ephwrite_restart, ephread_restart, epwread), translated to `read_from` and `resume`."
            ),
        )
        spec.input(
            "momentum_dependence",
            valid_type=orm.Bool,
            required=False,
            serializer=to_aiida_type,
            help="Isotropic (False) or anisotropic (True) Eliashberg calculation.",
        )
        spec.input(
            "full_bandwidth",
            valid_type=orm.Bool,
            required=False,
            serializer=to_aiida_type,
            help="Solve full bandwidth (True) or restrict to Fermi surface (False).",
        )
        spec.input(
            "real_axis",
            valid_type=orm.Bool,
            required=False,
            serializer=to_aiida_type,
            help="Solve the Eliashberg equations on the real axis (True) or imaginary axis (False).",
        )
        spec.input(
            "analytical_continuation",
            valid_type=orm.Str,
            required=False,
            serializer=to_aiida_type,
            help="Analytical continuation method: 'pade', 'acon', or 'none'.",
        )
        spec.input(
            "filirobj",
            valid_type=(orm.SinglefileData, orm.Str),
            required=False,
            help="Sparse-IR basis file (SinglefileData) or the filename of a pre-shipped basis (Str).",
        )
        spec.input(
            "kpoints",
            valid_type=orm.KpointsData,
            help=(
                "The coarse kpoint mesh from nscf calculation."
                "should be consistent with kpoints from parent_folder_nscf "
                "or `parent_folder_epw` if restarting."
            ),
        )
        spec.input(
            "qpoints",
            valid_type=orm.KpointsData,
            help=(
                "The coarse qpoint mesh from ph calculation."
                "should be consistent with qpoints from `parent_folder_ph` "
                "or `parent_folder_epw` if restarting."
            ),
        )
        spec.input(
            "kfpoints",
            valid_type=orm.KpointsData,
            help=(
                "The fine kpoint mesh for interpolation of electron bands."
                "should be consistent with kpoints from `parent_folder_epw` if restarting."
            ),
        )
        spec.input(
            "qfpoints",
            valid_type=orm.KpointsData,
            help=(
                "The fine qpoint mesh for interpolation of phonon bands."
                "should be consistent with qpoints from `parent_folder_epw` if restarting."
            ),
        )
        spec.input(
            "parallelization",
            valid_type=orm.Dict,
            required=False,
            validator=cls.validate_parallelization,
            help=(
                "Parallelization options. The following flags are allowed:\n"
                + "\n".join(
                    f"{flag_name:<7}: {cls._PARALLELIZATION_FLAGS[flag_name]}"
                    for flag_name in cls._ENABLED_PARALLELIZATION_FLAGS
                )
            ),
        )
        spec.input(
            "parent_folder_nscf",
            required=False,
            valid_type=orm.RemoteData,
            help="the folder of a completed nscf `PwCalculation`",
        )
        spec.input(
            "parent_folder_chk",
            required=False,
            valid_type=orm.RemoteData,
            help="the folder of a completed wannier90 `Wannier90Calculation`",
        )
        spec.input(
            "parent_folder_ph",
            required=False,
            valid_type=(orm.RemoteData, orm.RemoteStashFolderData),
            help="the folder of a completed `PhCalculation`",
        )
        spec.input(
            "parent_folder_epw",
            required=False,
            valid_type=(orm.RemoteData, orm.RemoteStashFolderData),
            help="folder that contains all files required to restart an `EpwCalculation`",
        )
        spec.input(
            "quadrupole_dir",
            valid_type=(orm.Str, orm.RemoteData),
            required=False,
            help=(
                "RemoteData containing the quadrupole.fmt file, or its absolute path string."
            ),
        )
        spec.input(
            "quadrupole_file",
            valid_type=orm.SinglefileData,
            required=False,
            help=(
                "SinglefileData containing the quadrupole.fmt file. "
                "Use this instead of `quadrupole_dir` when the quadrupole data lives on a "
                "different computer than the EPW code (cross-computer transfer)."
            ),
        )

        spec.input(
            "fila2f",
            valid_type=orm.SinglefileData,
            required=False,
            help=(
                "Eliashberg spectral function a2F(w) read by EPW (`fila2f`) to solve the "
                "isotropic Eliashberg equations without recomputing the el-ph coupling."
            ),
        )
        spec.input(
            "fildos",
            valid_type=orm.SinglefileData,
            required=False,
            help=(
                "Electronic DOS file in the format EPW writes (`prefix.dos`), staged as `aiida.dos` in the working "
                "directory: the DOS used by the isotropic full-bandwidth equations when they are solved from `fila2f`. "
                "Lets the energy integration cover the whole band instead of the Fermi window of the a2F run."
            ),
        )
        spec.input(
            "filkel",
            valid_type=orm.RemoteData,
            required=False,
            help=(
                "Folder with the raw SCTK kernel files `<filkel_prefix>.vel<iq>`, one per irreducible q "
                "(EPW branch epw-kel). Electron-phonon stage: EPW takes these q points as its fine q list, "
                "averages the kernels over the Fermi surface and writes `aiida.kel_iso` (output `kel_iso`). "
                "Needs `parameters.INPUTEPW.kel_ci_scale` (the ci_scale of the SCTK run, in eV). The folder "
                "is symlinked, so it must be on the computer of the code."
            ),
        )
        spec.input(
            "filkel_prefix",
            valid_type=orm.Str,
            required=False,
            help="Prefix of the SCTK kernel files in `filkel` (default 'aiida', the prefix of aiida-sctk runs).",
        )
        spec.input(
            "sctk_nscf",
            valid_type=orm.RemoteData,
            required=False,
            help=(
                "Energy-resolved Eliashberg equations (`parameters.INPUTEPW.eres`): remote folder of SCTK's dense "
                "nscf run (la2f), providing `out/aiida.a2Fsave` (eigenvalues on the dense grid) and "
                "`out/aiida.save/data-file-schema.xml` (cell). Symlinked into the folder `sctk/` (EPW `filsctk`)."
            ),
        )
        spec.input_namespace(
            "sctk_kel",
            valid_type=orm.RemoteData,
            dynamic=True,
            required=False,
            help=(
                "Energy-resolved Eliashberg equations: remote folders of the SCTK kernel runs (one or several, when "
                "the q points were split), providing `out/aiida.vel<iq>` and `aiida.pi0_head.dat`. Symlinked into "
                "`sctk/` (the heads as `pi0_head<i>.dat`, in the order of the sorted namespace keys)."
            ),
        )
        spec.input(
            "kel_eres",
            valid_type=orm.SinglefileData,
            required=False,
            help=(
                "Energy-resolved SCTK kernel sums of an earlier `eres` run (output `kel_eres`), staged as "
                "`aiida.kel_eres`: EPW then skips building them from the SCTK files."
            ),
        )
        spec.input(
            "kel_iso",
            valid_type=orm.SinglefileData,
            required=False,
            help=(
                "Isotropic SCTK kernels (Chebyshev coefficients of mu_C and lambda_sf) written by an "
                "electron-phonon stage with `filkel` (output `kel_iso`). Staged as `aiida.kel_iso`, read by the "
                "Eliashberg stage when `parameters.INPUTEPW.kel_sf` or `kel_coulomb` is true."
            ),
        )
        spec.input(
            "chi0_fxc",
            valid_type=orm.SinglefileData,
            required=False,
            help="Spin kernel I(G) used with the Wannier form factors (`chi0_fxc`).",
        )
        spec.input(
            "chi0_ffac",
            valid_type=(orm.RemoteData, orm.FolderData),
            required=False,
            help=(
                "Folder with the Wannier density form-factor files `ffac_<iq>.bin` "
                "(`chi0_ffac`); `iq` follows the order of the explicit `qfpoints` list."
            ),
        )

        spec.inputs.validator = cls.validate_inputs

        spec.output(
            "output_parameters",
            valid_type=orm.Dict,
            help="The `output_parameters` output node of the successful calculation.",
        )
        spec.output(
            "dos",
            valid_type=DosData,
            required=False,
            help="The electron density of states.",
        )
        spec.output(
            "phdos",
            valid_type=PhDosData,
            required=False,
            help="The phonon density of states.",
        )
        spec.output(
            "phdos_proj",
            valid_type=PDosData,
            required=False,
            help="The phonon density of states projected on the atomic orbitals.",
        )
        spec.output(
            "max_eigenvalue",
            valid_type=orm.XyData,
            required=False,
            help="The temperature dependence of the max eigenvalue.",
        )
        spec.output(
            "a2f",
            valid_type=A2fData,
            required=False,
            help="The contents of the `.a2f` file.",
        )
        spec.output(
            "a2f_proj",
            valid_type=PA2fData,
            required=False,
            help="The contents of the `.a2f_proj` file.",
        )
        spec.output(
            "lambda_FS",
            valid_type=LambdaFSData,
            required=False,
            help="The electron-phonon coupling on the Fermi surface.",
        )
        spec.output(
            "lambda_k_pairs",
            valid_type=DosData,
            required=False,
            help="The density of the electron-phonon coupling on the k-points.",
        )
        spec.output(
            "kel_iso",
            valid_type=orm.SinglefileData,
            required=False,
            help="Isotropic SCTK kernels written by the electron-phonon stage with `filkel` (`aiida.kel_iso`).",
        )
        spec.output(
            "kel_eres",
            valid_type=orm.SinglefileData,
            required=False,
            help=(
                "Energy-resolved SCTK kernels of a `kel_only` run with `kel_de > 0`, or of an `eres` run "
                "(`aiida.kel_eres`, unformatted stream: raw energy-bin sums D(i), P(i,j), S(c,h,i,j), V(i))."
            ),
        )
        spec.output(
            "chi0_head",
            valid_type=orm.SinglefileData,
            required=False,
            help="Head (G=G'=0) of the Wannier-interpolated charge polarizability (`lchi0`).",
        )
        spec.output(
            "chi0_orb",
            valid_type=orm.SinglefileData,
            required=False,
            help="Orbital-pair / point-vertex susceptibility summary (`chi0_tensor`).",
        )
        spec.output(
            "chi0_ff",
            valid_type=orm.SinglefileData,
            required=False,
            help="Form-factor susceptibility, RPA spin response and mu_sf (`chi0_ffac`).",
        )
        spec.output(
            "el_band_structure",
            valid_type=orm.BandsData,
            required=False,
            help="The interpolated electronic band structure.",
        )
        spec.output(
            "ph_band_structure",
            valid_type=orm.BandsData,
            required=False,
            help="The interpolated phonon band structure.",
        )
        spec.output(
            "iso_gap_data",
            valid_type=IsoGapData,
            required=False,
            help="Typed isotropic imaginary-axis and Pade gap data.",
        )
        spec.output(
            "aniso_gap0_data",
            valid_type=AnisoGap0Data,
            required=False,
            help="Typed anisotropic gap-zero imaginary-axis and Pade data.",
        )
        spec.output(
            "aniso_gap_FS",
            valid_type=orm.ArrayData,
            required=False,
            help="The anisotropic gap on the Fermi surface.",
        )
        spec.output(
            "aniso_gap_imag",
            valid_type=orm.ArrayData,
            required=False,
            help="The anisotropic gap on the imaginary axis.",
        )

        spec.exit_code(
            300,
            "ERROR_NO_RETRIEVED_FOLDER",
            message="The retrieved folder data node could not be accessed.",
        )
        spec.exit_code(
            400,
            "ERROR_OUT_OF_WALLTIME",
            message="The calculation stopped prematurely because it ran out of walltime.",
        )
        spec.exit_code(
            310,
            "ERROR_OUTPUT_STDOUT_READ",
            message="The stdout output file could not be read.",
        )
        spec.exit_code(
            312,
            "ERROR_OUTPUT_STDOUT_INCOMPLETE",
            message="The stdout output file was incomplete probably because the calculation got interrupted.",
        )
        spec.exit_code(
            313,
            "ERROR_MEMORY_EXCEEDS_MAX_MEMLT",
            message="The required memory exceeds the EPW `max_memlt` setting.",
        )
        # yapf: enable
        spec.exit_code(
            321,
            "ERROR_FACTORIZATION",
            message="Error in routine mix_broyden (5): factorization.",
        )
        spec.exit_code(
            323,
            "ERROR_TEMPERATURE_OUT_OF_RANGE",
            message="Temperature is out of range (reached phase transition, delta converged to zero).",
        )
        spec.exit_code(
            314,
            "ERROR_PARAMETERS_NOT_VALID",
            message="The parameters are not valid.",
        )
        spec.exit_code(
            320,
            "ERROR_CANNOT_BRACKET_EF",
            message="Internal error, cannot bracket Ef.",
        )
        spec.exit_code(
            321,
            "ERROR_PADE_APPROXIMANTS",
            message="The Pade approximants calculation failed (NaN values detected).",
        )

    @classmethod
    def normalize_parameters(cls, parameters):
        """Return a copy of the input parameters with normalized namelist keys."""
        parameters = _uppercase_dict(parameters, dict_name="parameters")
        return {k: _lowercase_dict(v, dict_name=k) for k, v in parameters.items()}

    @classmethod
    def validate_blocked_keywords(cls, parameters):
        """Raise if users try to override keywords that are managed by the plugin."""
        for namelist, key in cls._blocked_keywords:
            if key in parameters.get(namelist, {}):
                raise exceptions.InputValidationError(
                    f"`parameters.{namelist}.{key}` is set automatically by the plugin."
                )

    @classmethod
    def validate_inputs(cls, value, _):
        """Validate the top-level inputs for the calculation."""
        if "parameters" not in value:
            return "required value was not provided for the `parameters` input."

        if "parent_folder" in value:
            return (
                "`parent_folder` is not supported for `EpwCalculation`; use "
                "`parent_folder_nscf`, `parent_folder_chk`, `parent_folder_ph`, "
                "or `parent_folder_epw` instead."
            )

        parameters = cls.normalize_parameters(value["parameters"].get_dict())

        try:
            cls.validate_parameters(parameters, value)
        except exceptions.InputValidationError as exception:
            return str(exception)

    @classmethod
    def validate_restart_inputs(cls, parameters, inputs):
        """Validate restart-related input combinations against the EPW parameters."""

        inputepw = parameters["INPUTEPW"]
        if inputepw.get("wannierize", False):
            for input_name in ("parent_folder_epw", "parent_folder_chk"):
                if input_name in inputs:
                    raise exceptions.InputValidationError(
                        f"`{input_name}` cannot be specified when "
                        "`parameters.INPUTEPW.wannierize` is true."
                    )
            if "parent_folder_nscf" not in inputs:
                raise exceptions.InputValidationError(
                    "`parent_folder_nscf` must be specified when "
                    "`parameters.INPUTEPW.wannierize` is true."
                )
            return

        run_mode = cls.get_run_mode(inputs)
        has_parent = "parent_folder_epw" in inputs
        if run_mode is None:
            if has_parent:
                raise exceptions.InputValidationError(
                    "`read_from` must be set to the stage read from `parent_folder_epw` "
                    "when `parent_folder_epw` is provided."
                )
            return

        read_from, resume = run_mode
        if read_from is ReadFrom.NONE:
            if has_parent:
                raise exceptions.InputValidationError(
                    "`parent_folder_epw` cannot be specified when `read_from` is 'none'."
                )
            if resume:
                raise exceptions.InputValidationError(
                    "`resume` needs a run to continue: set `read_from` to the stage of "
                    "`parent_folder_epw`."
                )
        elif not has_parent:
            raise exceptions.InputValidationError(
                f"`parent_folder_epw` must be specified when `read_from` is '{read_from.value}'."
            )

        # the flags that the run mode fixes must not be contradicted by explicit parameters; the
        # deprecated restart_type keeps its former behaviour (its flags overwrite the parameters)
        if "restart_type" in inputs:
            return
        inputepw = parameters["INPUTEPW"]
        for key, value in cls.get_run_mode_flags(
            read_from, resume, cls.is_eliashberg_run(inputepw, inputs)
        ).items():
            if key in inputepw and bool(inputepw[key]) is not value:
                raise exceptions.InputValidationError(
                    f"`parameters.INPUTEPW.{key}` = {inputepw[key]} contradicts `read_from` = "
                    f"'{read_from.value}'"
                    + (" with `resume`" if resume else "")
                    + f", which needs {key} = {value}. Remove it from the parameters."
                )

    _ELIASHBERG_INPUTS = (
        "momentum_dependence",
        "full_bandwidth",
        "real_axis",
        "analytical_continuation",
    )

    @classmethod
    def is_eliashberg_run(cls, inputepw, inputs):
        """Return whether the run solves the Eliashberg equations (INPUTEPW or the Eliashberg inputs)."""
        return bool(inputepw.get("eliashberg", False)) or any(
            name in inputs for name in cls._ELIASHBERG_INPUTS
        )

    @staticmethod
    def get_run_mode(inputs):
        """Return ``(read_from, resume)`` of the inputs, or ``None`` if no run mode is given.

        ``restart_type`` (deprecated) is translated; it cannot be combined with ``read_from`` or ``resume``.
        """
        from aiida_epw.common.types import LEGACY_RESTART_TYPES, to_read_from

        has_new = "read_from" in inputs or "resume" in inputs
        if "restart_type" in inputs:
            if has_new:
                raise exceptions.InputValidationError(
                    "`restart_type` is deprecated and cannot be combined with `read_from` or `resume`."
                )
            warnings.warn(
                "`restart_type` is deprecated: use `read_from` and `resume`.",
                AiidaDeprecationWarning,
                stacklevel=2,
            )
            restart_type = inputs["restart_type"]
            if hasattr(restart_type, "get_member"):
                restart_type = restart_type.get_member()
            return LEGACY_RESTART_TYPES[restart_type]
        if not has_new:
            return None
        read_from = (
            to_read_from(inputs["read_from"]) if "read_from" in inputs else ReadFrom.NONE
        )
        resume = False
        if "resume" in inputs:
            resume = inputs["resume"]
            resume = bool(resume.value if hasattr(resume, "value") else resume)
        return read_from, resume

    @staticmethod
    def get_run_mode_flags(read_from, resume, eliashberg):
        """INPUTEPW flags fixed by the run mode (see ``READ_FROM_FLAGS``).

        An Eliashberg run writes the fine-grid matrix elements (prefix.ephmat) unless it reads them;
        ``resume`` sets ``restart``.
        """
        from aiida_epw.common.types import READ_FROM_FLAGS

        flags = dict(READ_FROM_FLAGS[read_from])
        if read_from is ReadFrom.FINE:
            if eliashberg:
                # prefix.ephmat is read: no interpolation, nothing rewritten
                flags.update({"elph": False, "ep_coupling": False, "ephwrite": False})
        elif eliashberg:
            flags["ephwrite"] = True
        if resume:
            # without resume, restart is left as given: epw.x starts afresh when there is no restart.fmt
            flags["restart"] = True
        return flags

    @staticmethod
    def has_manual_projections(inputepw):
        """Return whether manual projection entries were provided for EPW Wannierization."""
        projections = inputepw.get("proj")
        if projections is not None:
            return projections

        return any(key.startswith("proj(") for key in inputepw)

    @classmethod
    def validate_parameters(cls, parameters, inputs):
        """Validate normalized EPW parameters against the provided inputs."""
        if "INPUTEPW" not in parameters:
            raise exceptions.InputValidationError(
                "Required namelist `INPUTEPW` not in `parameters` input."
            )

        cls.set_blocked_keywords(parameters)
        cls.validate_restart_inputs(parameters, inputs)

        inputepw = parameters["INPUTEPW"]
        if inputepw.get("wannierize", False):
            if inputepw.get("auto_projections", False):
                raise exceptions.InputValidationError(
                    "`parameters.INPUTEPW.auto_projections` is not supported; "
                    "provide manual `proj` entries instead."
                )

            if inputepw.get("scdm_proj", False):
                raise exceptions.InputValidationError(
                    "`parameters.INPUTEPW.scdm_proj` is not supported; "
                    "provide manual `proj` entries instead."
                )

            if "proj" in inputepw and not isinstance(inputepw["proj"], (list, tuple)):
                raise exceptions.InputValidationError(
                    "`parameters.INPUTEPW.proj` must be a list or tuple so it can "
                    "be written as `proj(i)` entries."
                )

            if not cls.has_manual_projections(inputepw):
                raise exceptions.InputValidationError(
                    "Manual `proj` entries must be provided when "
                    "`parameters.INPUTEPW.wannierize` is true."
                )

        cls.validate_eliashberg_parameters(inputepw, inputs)
        cls.validate_kel_parameters(inputepw, inputs)

    @staticmethod
    def validate_kel_parameters(inputepw, inputs):
        """Validate the SCTK-kernel inputs of the EPW branch epw-kel."""
        for removed in ("fila2f_sf", "fila2f_c"):
            if removed in inputepw:
                raise exceptions.InputValidationError(
                    f"`{removed}` is not read by EPW any more (branch epw-kel): give the SCTK kernel files "
                    "through the `filkel` input, or their isotropic average through `kel_iso`."
                )

        if "filkel" in inputs:
            if float(inputepw.get("kel_ci_scale", 0.0)) <= 0.0:
                raise exceptions.InputValidationError(
                    "`filkel` needs `parameters.INPUTEPW.kel_ci_scale`, the ci_scale of the SCTK run in eV."
                )
            for key in ("filqf", "mp_mesh_q", "rand_q"):
                if inputepw.get(key):
                    raise exceptions.InputValidationError(
                        f"`filkel` sets the fine q points itself: do not give `parameters.INPUTEPW.{key}`."
                    )
            if inputepw.get("kel_only") and (inputepw.get("eliashberg") or "kel_iso" in inputs):
                raise exceptions.InputValidationError(
                    "`kel_only` stops after the SCTK kernels: run the Eliashberg equations in a separate calculation."
                )
        elif "filkel_prefix" in inputs:
            raise exceptions.InputValidationError("`filkel_prefix` is only used together with `filkel`.")

        if inputepw.get("kel_only") and "filkel" not in inputs:
            raise exceptions.InputValidationError("`kel_only` needs the `filkel` input.")

        if (inputepw.get("kel_sf") or inputepw.get("kel_coulomb")) and not (
            "kel_iso" in inputs or "filkel" in inputs
        ):
            raise exceptions.InputValidationError(
                "`kel_sf` / `kel_coulomb` read `aiida.kel_iso`: give the `kel_iso` input, or `filkel` to "
                "compute it in the same run."
            )
        if "kel_iso" in inputs and "filkel" in inputs:
            raise exceptions.InputValidationError(
                "`kel_iso` and `filkel` cannot both be given: `filkel` writes `aiida.kel_iso` itself."
            )

        if inputepw.get("eres"):
            if "sctk_nscf" not in inputs or not inputs.get("sctk_kel"):
                raise exceptions.InputValidationError(
                    "`eres` reads the SCTK results: give `sctk_nscf` and at least one `sctk_kel` folder."
                )
            if float(inputepw.get("kel_ci_scale", 0.0)) <= 0.0:
                raise exceptions.InputValidationError(
                    "`eres` needs `parameters.INPUTEPW.kel_ci_scale`, the ci_scale of the SCTK run in eV."
                )
            for key in ("kel_sf", "kel_coulomb", "wstail"):
                if inputepw.get(key):
                    raise exceptions.InputValidationError(
                        f"`eres` replaces `{key}`: the SCTK kernels enter energy-resolved."
                    )
            if "kel_iso" in inputs or "filkel" in inputs:
                raise exceptions.InputValidationError("`eres` does not use `kel_iso` or `filkel`.")
            if "fila2f" not in inputs:
                raise exceptions.InputValidationError(
                    "`eres` restarts from the isotropic a2F of the electron-phonon run: give the `fila2f` input."
                )
            # restart from the a2F alone: no pw.x save folder, crystal.fmt, epmatwp or ephmat is read
            for key, value in (("epwread", True), ("elph", False), ("ep_coupling", False)):
                if bool(inputepw.get(key, not value)) != value:
                    raise exceptions.InputValidationError(
                        f"`eres` needs `parameters.INPUTEPW.{key} = {'.true.' if value else '.false.'}` "
                        "(isotropic full-bandwidth equations restarted from the a2F file)."
                    )
            for port, value in (("momentum_dependence", False), ("full_bandwidth", True), ("real_axis", False)):
                if port not in inputs or bool(inputs[port].value) != value:
                    raise exceptions.InputValidationError(
                        f"`eres` needs the input `{port} = {value}` (isotropic full-bandwidth equations on the "
                        "imaginary axis)."
                    )
        elif "sctk_nscf" in inputs or inputs.get("sctk_kel") or "kel_eres" in inputs:
            raise exceptions.InputValidationError(
                "`sctk_nscf`, `sctk_kel` and `kel_eres` are only used with `parameters.INPUTEPW.eres = .true.`."
            )

        if inputepw.get("wstail"):
            full_bandwidth = inputs.get("full_bandwidth", None)
            fbw = inputepw.get("fbw", False) or (full_bandwidth is not None and full_bandwidth.value)
            if not fbw:
                raise exceptions.InputValidationError(
                    "`wstail` only applies to the full-bandwidth isotropic equations (fbw)."
                )

    @staticmethod
    def validate_eliashberg_parameters(inputepw, inputs):
        """Validate combinations of the explicit Eliashberg input ports."""
        eliashberg_any = any(
            f in inputs
            for f in (
                "momentum_dependence",
                "full_bandwidth",
                "real_axis",
                "analytical_continuation",
            )
        )
        if eliashberg_any:
            inputepw["eliashberg"] = True

        momentum_dependence = inputs.get("momentum_dependence", None)
        full_bandwidth = inputs.get("full_bandwidth", None)
        real_axis = inputs.get("real_axis", None)
        analytical_continuation = inputs.get("analytical_continuation", None)

        if analytical_continuation is not None:
            ac_val = analytical_continuation.value
            if ac_val.lower() not in ("pade", "acon", "none"):
                raise exceptions.InputValidationError(
                    f"Invalid `analytical_continuation`: '{ac_val}' is not supported. Must be 'pade', 'acon', or 'none'."
                )

        tc_linear = inputepw.get("tc_linear", False)

        if tc_linear:
            if real_axis is not None and real_axis.value:
                raise exceptions.InputValidationError(
                    "Linearized Eliashberg (tc_linear=True) cannot be used with real_axis=True."
                )
            if momentum_dependence is not None and momentum_dependence.value:
                raise exceptions.InputValidationError(
                    "Linearized Eliashberg (tc_linear=True) cannot be used with momentum_dependence=True (anisotropic)."
                )
            if full_bandwidth is not None and full_bandwidth.value:
                raise exceptions.InputValidationError(
                    "Linearized Eliashberg (tc_linear=True) cannot be used with full_bandwidth=True."
                )

        if real_axis is not None and real_axis.value:
            if momentum_dependence is not None and momentum_dependence.value:
                raise exceptions.InputValidationError(
                    "Real axis solver (real_axis=True) is only implemented for the isotropic case (momentum_dependence=False)."
                )
            if (
                analytical_continuation is not None
                and analytical_continuation.value.lower() != "none"
            ):
                raise exceptions.InputValidationError(
                    "Analytical continuation (analytical_continuation) cannot be used when solving on the real axis (real_axis=True)."
                )

        if full_bandwidth is not None and full_bandwidth.value:
            if (
                analytical_continuation is not None
                and analytical_continuation.value.lower() == "acon"
            ):
                raise exceptions.InputValidationError(
                    "Analytic continuation method 'acon' is not implemented when full_bandwidth is True."
                )

        has_ir_sampling = (
            "filirobj" in inputs
            or inputepw.get("filirobj") is not None
            or inputepw.get("gridsamp") == 2
        )
        if has_ir_sampling:
            if momentum_dependence is None or not momentum_dependence.value:
                raise exceptions.InputValidationError(
                    "IR sampling (filirobj / gridsamp=2) is only supported for anisotropic "
                    "Eliashberg calculations (momentum_dependence=True)."
                )
            if full_bandwidth is None or not full_bandwidth.value:
                raise exceptions.InputValidationError(
                    "IR sampling (filirobj / gridsamp=2) is only supported for full-bandwidth "
                    "Eliashberg calculations (full_bandwidth=True)."
                )

    @classmethod
    def set_blocked_keywords(cls, parameters):
        """Validate plugin-managed keywords without mutating the parameter dictionary."""
        cls.validate_blocked_keywords(parameters)
        return parameters

    @classmethod
    def validate_parallelization(cls, value, _):
        """Validate the optional `parallelization` input."""
        if not value:
            return None

        value_dict = value.get_dict()
        unknown_flags = set(value_dict) - set(cls._ENABLED_PARALLELIZATION_FLAGS)
        if unknown_flags:
            return (
                f"Unknown flags in `parallelization`: {unknown_flags}, allowed flags "
                f"are {cls._ENABLED_PARALLELIZATION_FLAGS}."
            )

        invalid_values = [
            flag_value
            for flag_value in value_dict.values()
            if isinstance(flag_value, bool)
            or not isinstance(flag_value, numbers.Integral)
            or flag_value < 1
        ]
        if invalid_values:
            return (
                "Parallelization values must be positive integers; "
                f"got invalid values {invalid_values}."
            )

    @staticmethod
    def generate_input_file(parameters):
        """Generate the EPW input file from normalized namelist parameters."""
        file_lines = []
        for namelist_name, namelist in parameters.items():
            file_lines.append(f"&{namelist_name}")
            for key, value in sorted(namelist.items()):
                entry = convert_input_to_namelist_entry(key, value).rstrip()
                if key == "temps":
                    entry = entry.replace("'", "")
                file_lines.append(entry)
            file_lines.append("/")

        return "\n".join(file_lines) + "\n"

    @staticmethod
    def test_mesh_offset(offset):
        """Validate that a mesh does not use an offset, which EPW cannot handle here."""
        if any(value != 0.0 for value in offset):
            raise NotImplementedError(
                "Computation of electron-phonon on a mesh with non zero offset is not implemented, "
                "at the level of epw.x"
            )

    @staticmethod
    def write_kpoints_list_file(folder, filename, kpoints):
        """Write an explicit k-point list to the EPW auxiliary file format."""
        with folder.open(filename, "w") as handle:
            handle.write(f"{len(kpoints)} crystal\n")
            for kpoint in kpoints:
                handle.write(
                    " ".join(f"{coordinate:.12}" for coordinate in kpoint) + "   1.0\n"
                )

    def set_coarse_mesh_parameters(
        self, parameters, kpoints, mesh_parameter_names, error_message
    ):
        """Populate coarse mesh parameters from a required mesh input."""
        try:
            mesh, offset = kpoints.get_kpoints_mesh()
            self.test_mesh_offset(offset)
        except NotImplementedError as exception:
            raise exceptions.InputValidationError(error_message) from exception

        for parameter_name, value in zip(mesh_parameter_names, mesh):
            parameters["INPUTEPW"][parameter_name] = value

    def set_fine_mesh_parameters(
        self,
        folder,
        parameters,
        kpoints,
        mesh_parameter_names,
        filename_parameter_name,
        filename,
        error_message,
    ):
        """Populate fine-grid parameters from a mesh or explicit point list."""
        try:
            mesh, offset = kpoints.get_kpoints_mesh()
            self.test_mesh_offset(offset)
            for parameter_name, value in zip(mesh_parameter_names, mesh):
                parameters["INPUTEPW"][parameter_name] = value
        except AttributeError:
            kpoints_list = kpoints.get_kpoints()
            self.write_kpoints_list_file(folder, filename, kpoints_list)
            parameters["INPUTEPW"][filename_parameter_name] = filename
        except NotImplementedError as exception:
            raise exceptions.InputValidationError(error_message) from exception

    def get_namelists_to_print(self, settings):
        """Return the namelists that should be written to the EPW input file."""
        try:
            namelists_toprint = settings.pop("NAMELISTS")
            if not isinstance(namelists_toprint, list):
                raise exceptions.InputValidationError(
                    "The 'NAMELISTS' value, if specified in the settings input "
                    "node, must be a list of strings"
                )
        except KeyError:
            namelists_toprint = self._default_namelists

        return namelists_toprint

    def get_settings(self):
        """Return normalized settings, matching the QE namelist calculation contract."""
        if "settings" in self.inputs:
            settings = _uppercase_dict(
                self.inputs.settings.get_dict(), dict_name="settings"
            )
            if "ADDITIONAL_RETRIEVE_LIST" in settings:
                warnings.warn(
                    "The key `ADDITIONAL_RETRIEVE_LIST` in the settings input is "
                    "deprecated and will be removed in the future. Use the "
                    "`CalcJob.metadata.options.additional_retrieve_list` input instead.",
                    AiidaDeprecationWarning,
                )
        else:
            settings = {}

        return settings

    def get_parameters(self):
        """Return normalized calculation parameters."""
        if "parameters" in self.inputs:
            parameters = self.normalize_parameters(self.inputs.parameters.get_dict())
        else:
            parameters = {}

        self.validate_parameters(parameters, self.inputs)

        return parameters

    def cap_nstemp(self, inputepw_parameters):
        """Clamp `nstemp` to the maximum value supported by this plugin."""
        nstemp = inputepw_parameters.get("nstemp")

        if nstemp and nstemp > self._MAX_NSTEMP:
            self.report(
                f"nstemp too large, reset it to maximum allowed: {self._MAX_NSTEMP}"
            )
            inputepw_parameters["nstemp"] = self._MAX_NSTEMP

    def set_run_mode_parameters(self, inputepw_parameters):
        """Set the INPUTEPW flags of the run mode (``read_from``, ``resume``).

        The flags fixed by the run mode overwrite the parameters (a contradiction was already refused
        by the validation); ``READ_FROM_DEFAULTS`` only fill in keys that are not given.
        """
        from aiida_epw.common.types import READ_FROM_DEFAULTS

        run_mode = self.get_run_mode(self.inputs)
        if run_mode is None:
            return
        if "restart_type" in self.inputs:
            # deprecated input: the former flags, unchanged
            from aiida_epw.common.types import LEGACY_RESTART_FLAGS, RestartType

            restart_type = self.inputs.restart_type.get_member()
            inputepw_parameters.update(LEGACY_RESTART_FLAGS[restart_type])
            if restart_type is RestartType.EPWREAD:
                inputepw_parameters.setdefault("restart", False)
            if restart_type in (RestartType.EPHREAD, RestartType.EPHREAD_RESTART) and inputepw_parameters.get(
                "scattering", False
            ):
                inputepw_parameters["epmatkqread"] = True
            return
        read_from, resume = run_mode
        eliashberg = self.is_eliashberg_run(inputepw_parameters, self.inputs)
        inputepw_parameters.update(self.get_run_mode_flags(read_from, resume, eliashberg))
        for key, value in READ_FROM_DEFAULTS[read_from].items():
            inputepw_parameters.setdefault(key, value)
        if (
            read_from is ReadFrom.FINE
            and not eliashberg
            and inputepw_parameters.get("scattering", False)
        ):
            # transport: the fine-grid matrix elements of the parent are prefix.epmatkq*
            inputepw_parameters.setdefault("epmatkqread", True)

    def prepare_input_parameters(self, folder, parameters):
        """Populate plugin-managed EPW parameters before writing the input file."""
        inputepw_parameters = parameters["INPUTEPW"]

        self.cap_nstemp(inputepw_parameters)

        # Override Eliashberg settings in parameters if inputs are specified
        if "momentum_dependence" in self.inputs:
            momentum_dependence = self.inputs.momentum_dependence.value
            inputepw_parameters["laniso"] = momentum_dependence
            inputepw_parameters["liso"] = not momentum_dependence

        if "full_bandwidth" in self.inputs:
            fbw = self.inputs.full_bandwidth.value
            inputepw_parameters["fbw"] = fbw
            if fbw:
                inputepw_parameters["tc_linear"] = False

        if "real_axis" in self.inputs:
            real_axis = self.inputs.real_axis.value
            inputepw_parameters["lreal"] = real_axis
            inputepw_parameters["limag"] = not real_axis

        if "analytical_continuation" in self.inputs:
            ac_method = self.inputs.analytical_continuation.value.lower()
            if ac_method == "pade":
                inputepw_parameters["lpade"] = True
                inputepw_parameters["lacon"] = False
                inputepw_parameters["limag"] = True
                inputepw_parameters["lreal"] = False
            elif ac_method == "acon":
                inputepw_parameters["lpade"] = True
                inputepw_parameters["lacon"] = True
                inputepw_parameters["limag"] = True
                inputepw_parameters["lreal"] = False
            elif ac_method == "none":
                inputepw_parameters["lpade"] = False
                inputepw_parameters["lacon"] = False

        self.set_run_mode_parameters(inputepw_parameters)

        inputepw_parameters["outdir"] = self._OUTPUT_SUBFOLDER
        inputepw_parameters["dvscf_dir"] = self._FOLDER_SAVE
        inputepw_parameters["prefix"] = self._PREFIX

        self.set_coarse_mesh_parameters(
            parameters,
            self.inputs.qpoints,
            ("nq1", "nq2", "nq3"),
            "Cannot get the coarse q-point grid",
        )
        self.set_coarse_mesh_parameters(
            parameters,
            self.inputs.kpoints,
            ("nk1", "nk2", "nk3"),
            "Cannot get the coarse k-point grid",
        )
        user_filqf = inputepw_parameters.get("filqf")
        if "filkel" in self.inputs:
            # EPW takes the irreducible q points of the SCTK files as the fine q list (kel_qmesh)
            pass
        elif user_filqf:
            try:
                kpoints_list = self.inputs.qfpoints.get_kpoints()
            except AttributeError as exception:
                raise exceptions.InputValidationError(
                    f"Cannot get explicit q-points to write to '{user_filqf}'"
                ) from exception
            self.write_kpoints_list_file(folder, user_filqf, kpoints_list)
        else:
            self.set_fine_mesh_parameters(
                folder,
                parameters,
                self.inputs.qfpoints,
                ("nqf1", "nqf2", "nqf3"),
                "filqf",
                self._qfpoints_input_file,
                "Cannot get the fine q-point grid",
            )

        user_filkf = inputepw_parameters.get("filkf")
        if user_filkf:
            try:
                kpoints_list = self.inputs.kfpoints.get_kpoints()
            except AttributeError as exception:
                raise exceptions.InputValidationError(
                    f"Cannot get explicit k-points to write to '{user_filkf}'"
                ) from exception
            self.write_kpoints_list_file(folder, user_filkf, kpoints_list)
        else:
            self.set_fine_mesh_parameters(
                folder,
                parameters,
                self.inputs.kfpoints,
                ("nkf1", "nkf2", "nkf3"),
                "filkf",
                self._kfpoints_input_file,
                "Cannot get the fine k-point grid",
            )

        return parameters

    def get_additional_retrieve_list(self, parameters):
        """Return additional files that should be retrieved for the configured EPW run."""
        retrieve_list = []

        if parameters["INPUTEPW"].get("band_plot"):
            retrieve_list += [self._output_elbands_file, self._output_phbands_file]

        if parameters["INPUTEPW"].get("eliashberg", False):
            retrieve_list.append(self._OUTPUT_A2F_FILE)
            if not parameters["INPUTEPW"].get("restart", False):
                retrieve_list.append(self._OUTPUT_A2F_PROJ_FILE)
                retrieve_list.append(self._OUTPUT_PHDOS_FILE)
                retrieve_list.append(self._OUTPUT_PHDOS_PROJ_FILE)
                retrieve_list.append(
                    Path(self._OUTPUT_SUBFOLDER, self._OUTPUT_DOS_FILE).as_posix()
                )

        if parameters["INPUTEPW"].get("liso", False) and not parameters["INPUTEPW"].get(
            "tc_linear", False
        ):
            retrieve_list.append("aiida.imag_iso_*")
            if parameters["INPUTEPW"].get("lpade", False):
                retrieve_list.append("aiida.pade_iso_*")

        if parameters["INPUTEPW"].get("lchi0", False):
            # which of the three exists depends on chi0_tensor / chi0_ffac: use a glob
            retrieve_list.append("chi0_*.dat")

        if "filkel" in self.inputs:
            retrieve_list.append(self._KEL_ISO_FILE)
            if parameters["INPUTEPW"].get("kel_only") and float(parameters["INPUTEPW"].get("kel_de", 0.0)) > 0.0:
                retrieve_list.append(self._KEL_ERES_FILE)

        if parameters["INPUTEPW"].get("eres"):
            retrieve_list.append(self._KEL_ERES_FILE)
            retrieve_list.append(self._OUTPUT_DOS_FILE)  # written by EPW from the SCTK grid when not given
            retrieve_list.append(self._PREFIX + ".imag_eres_*")

        if parameters["INPUTEPW"].get("laniso", False):
            retrieve_list.append(self._OUTPUT_LAMBDA_FS_FILE)
            retrieve_list.append(self._OUTPUT_LAMBDA_K_PAIRS_FILE)
            retrieve_list.append("aiida.imag_aniso_gap*")
            if parameters["INPUTEPW"].get("lpade", False):
                retrieve_list.append("aiida.pade_aniso_gap*")

        return retrieve_list

    @staticmethod
    def get_parent_folder_path(parent_folder):
        """Return the filesystem path for a remote or stashed parent folder."""
        if isinstance(parent_folder, orm.RemoteStashFolderData):
            return Path(parent_folder.target_basepath)

        return Path(parent_folder.get_remote_path())

    def stage_nscf_parent(self, folder, settings, remote_list):
        """Stage the NSCF output directory files into the EPW local `out` directory."""
        if "parent_folder_nscf" not in self.inputs:
            return

        folder.get_subfolder(self._OUTPUT_SUBFOLDER, create=True)

        parent_folder_nscf = self.inputs.parent_folder_nscf
        nscf_path = self.get_parent_folder_path(parent_folder_nscf)
        nscf_out = Path(nscf_path, PwCalculation._OUTPUT_SUBFOLDER).as_posix()
        comp_uuid = parent_folder_nscf.computer.uuid

        # Stage save folder and xml file
        remote_list.append(
            (
                comp_uuid,
                Path(nscf_out, f"{self._PREFIX}.save").as_posix(),
                Path(self._OUTPUT_SUBFOLDER, f"{self._PREFIX}.save").as_posix(),
            )
        )
        remote_list.append(
            (
                comp_uuid,
                Path(nscf_out, f"{self._PREFIX}.xml").as_posix(),
                Path(self._OUTPUT_SUBFOLDER, f"{self._PREFIX}.xml").as_posix(),
            )
        )

        # Stage wavefunction files
        remote_list.append(
            (
                comp_uuid,
                Path(nscf_out, f"{self._PREFIX}.wfc*").as_posix(),
                self._OUTPUT_SUBFOLDER,
            )
        )

        # Stage DFT+U / Hubbard non-orthogonal orbitals if USE_HUBBARD_U is set
        if settings.get("USE_HUBBARD_U", False):
            remote_list.append(
                (
                    comp_uuid,
                    Path(nscf_out, f"{self._PREFIX}.hubnoS*").as_posix(),
                    self._OUTPUT_SUBFOLDER,
                )
            )

    def stage_chk_parent(self, remote_list):
        """Stage Wannier checkpoint files required by EPW."""
        if "parent_folder_chk" not in self.inputs:
            return

        parent_folder_chk = self.inputs.parent_folder_chk

        for suffix in ["chk", "bvec"]:
            remote_list.append(
                (
                    parent_folder_chk.computer.uuid,
                    Path(
                        parent_folder_chk.get_remote_path(),
                        f"{self._PREFIX}.{suffix}",
                    ).as_posix(),
                    f"{self._PREFIX}.{suffix}",
                )
            )

        remote_list.append(
            (
                parent_folder_chk.computer.uuid,
                Path(
                    parent_folder_chk.get_remote_path(), f"{self._PREFIX}.mmn"
                ).as_posix(),
                f"{self._PREFIX}.wannier90.mmn",
            )
        )

    def stage_ph_parent(self, folder, settings, remote_copy_list):
        """Copy `ph.x` data needed by EPW into the local `save` directory.

        The phonon data is copied even when parent-folder symlinking is enabled.
        This keeps ``save`` self-contained for stashing and restart, rather than
        persisting links into a potentially cleaned parent work directory.
        """
        if "parent_folder_ph" not in self.inputs:
            return

        parent_folder_ph = self.inputs.parent_folder_ph
        folder.get_subfolder(self._FOLDER_SAVE, create=True)

        if "NUMBER_OF_QPOINTS" in settings:
            nqpt = settings.pop("NUMBER_OF_QPOINTS")
        else:
            nqpt = get_parent_ph_qpoint_ibz_count(parent_folder_ph)

        use_hubbard_u = settings.pop("USE_HUBBARD_U", False)

        ph_path = self.get_parent_folder_path(parent_folder_ph)

        remote_copy_list.append(
            (
                parent_folder_ph.computer.uuid,
                Path(
                    ph_path,
                    PhCalculation._OUTPUT_SUBFOLDER,
                    "_ph0",
                    f"{self._PREFIX}.phsave",
                ).as_posix(),
                Path(self._FOLDER_SAVE, f"{self._PREFIX}.phsave").as_posix(),
            )
        )

        for iqpt in range(1, nqpt + 1):
            q_dir = "" if iqpt == 1 else f"{self._PREFIX}.q_{iqpt}"
            remote_copy_list.append(
                (
                    parent_folder_ph.computer.uuid,
                    Path(
                        ph_path,
                        PhCalculation._OUTPUT_SUBFOLDER,
                        "_ph0",
                        q_dir,
                        f"{self._PREFIX}.{PhCalculation._DVSCF_PREFIX}1",
                    ).as_posix(),
                    Path(self._FOLDER_SAVE, f"{self._PREFIX}.dvscf_q{iqpt}").as_posix(),
                )
            )
            remote_copy_list.append(
                (
                    parent_folder_ph.computer.uuid,
                    Path(
                        ph_path,
                        f"{PhCalculation._OUTPUT_DYNAMICAL_MATRIX_PREFIX}{iqpt}",
                    ).as_posix(),
                    Path(self._FOLDER_SAVE, f"{self._PREFIX}.dyn_q{iqpt}").as_posix(),
                )
            )
            if use_hubbard_u:
                remote_copy_list.append(
                    (
                        parent_folder_ph.computer.uuid,
                        Path(
                            ph_path,
                            PhCalculation._OUTPUT_SUBFOLDER,
                            "_ph0",
                            q_dir,
                            f"{self._PREFIX}.dnsscf",
                        ).as_posix(),
                        Path(
                            self._FOLDER_SAVE, f"{self._PREFIX}.dnsscf_q{iqpt}"
                        ).as_posix(),
                    )
                )
                remote_copy_list.append(
                    (
                        parent_folder_ph.computer.uuid,
                        Path(
                            ph_path,
                            PhCalculation._OUTPUT_SUBFOLDER,
                            "_ph0",
                            q_dir,
                            f"{self._PREFIX}.dnsbare",
                        ).as_posix(),
                        Path(
                            self._FOLDER_SAVE, f"{self._PREFIX}.dnsbare_q{iqpt}"
                        ).as_posix(),
                    )
                )

        if use_hubbard_u:
            remote_copy_list.append(
                (
                    parent_folder_ph.computer.uuid,
                    Path(
                        ph_path,
                        PhCalculation._OUTPUT_SUBFOLDER,
                        f"{self._PREFIX}.save",
                        "occup.txt",
                    ).as_posix(),
                    Path(self._FOLDER_SAVE, f"{self._PREFIX}.occup").as_posix(),
                )
            )

    def stage_epw_parent(self, folder, parameters, remote_list, remote_symlink_list):
        """Stage restart files from a previous EPW calculation."""
        if "parent_folder_epw" not in self.inputs:
            return

        folder.get_subfolder(self._OUTPUT_SUBFOLDER, create=True)

        parent_folder_epw = self.inputs.parent_folder_epw
        epw_path = self.get_parent_folder_path(parent_folder_epw)

        file_list = [
            "selecq.fmt",
            "crystal.fmt",
            "epwdata.fmt",
            "dmedata.fmt",
            "vmedata.fmt",
            "wigner.fmt",
            "quadrupole.fmt",
            "decay.H",
            "decay.v",
            "decay.P",
            "decay.dynmat",
            "decay.epmate",
            "decay.epmatp",
            f"{self._PREFIX}.kgmap",
            f"{self._PREFIX}.kmap",
            f"{self._PREFIX}.ukk",
            f"{self._PREFIX}.mmn",
            f"{self._PREFIX}.bvec",
            self._FOLDER_SAVE,
        ]
        if parameters["INPUTEPW"].get("restart", False):
            file_list.append("restart.fmt")
        if parameters["INPUTEPW"].get("epbread", False):
            # coarse-grid Bloch matrix elements, one file per pool
            file_list.append(f"{self._OUTPUT_SUBFOLDER}/{self._PREFIX}.epb*")

        if parameters["INPUTEPW"].get("epwread", False) and parameters["INPUTEPW"].get(
            "elph", False
        ):
            remote_symlink_list.append(
                (
                    parent_folder_epw.computer.uuid,
                    Path(
                        epw_path,
                        f"{self._OUTPUT_SUBFOLDER}/{self._PREFIX}.epmatwp",
                    ).as_posix(),
                    Path(f"{self._OUTPUT_SUBFOLDER}/{self._PREFIX}.epmatwp").as_posix(),
                )
            )

        if parameters["INPUTEPW"].get("eliashberg", False):
            if parameters["INPUTEPW"].get("ephwrite", True):
                if parameters["INPUTEPW"].get("restart", False):
                    remote_symlink_list.append(
                        (
                            parent_folder_epw.computer.uuid,
                            Path(
                                epw_path,
                                f"{self._OUTPUT_SUBFOLDER}/{self._PREFIX}.ephmat",
                            ).as_posix(),
                            Path(
                                f"{self._OUTPUT_SUBFOLDER}/{self._PREFIX}.ephmat"
                            ).as_posix(),
                        )
                    )
            else:
                # read_from = fine: the DOS and a2F written with prefix.ephmat are read with it
                file_list += [
                    f"{self._OUTPUT_SUBFOLDER}/{self._OUTPUT_DOS_FILE}",
                    self._OUTPUT_A2F_FILE,
                ]
                remote_symlink_list.append(
                    (
                        parent_folder_epw.computer.uuid,
                        Path(
                            epw_path,
                            f"{self._OUTPUT_SUBFOLDER}/{self._PREFIX}.ephmat",
                        ).as_posix(),
                        Path(
                            f"{self._OUTPUT_SUBFOLDER}/{self._PREFIX}.ephmat"
                        ).as_posix(),
                    )
                )

        for filename in file_list:
            remote_list.append(
                (
                    parent_folder_epw.computer.uuid,
                    Path(epw_path, filename).as_posix(),
                    Path(filename).as_posix(),
                )
            )

    def stage_quadrupole(self, local_copy_list, remote_list):
        """Stage quadrupole file/directory if provided as inputs."""
        if "quadrupole_file" in self.inputs:
            # SinglefileData: upload directly from the AiiDA repository (cross-computer safe)
            quadrupole_file = self.inputs.quadrupole_file
            local_copy_list.append(
                (quadrupole_file.uuid, quadrupole_file.filename, "quadrupole.fmt")
            )
        elif "quadrupole_dir" in self.inputs:
            quadrupole_dir = self.inputs.quadrupole_dir
            if isinstance(quadrupole_dir, orm.RemoteData):
                source_path = quadrupole_dir.get_remote_path()
                # Use the computer where the quadrupole data actually lives, not the EPW computer
                quad_computer_uuid = quadrupole_dir.computer.uuid
            else:
                source_path = quadrupole_dir.value
                quad_computer_uuid = self.inputs.code.computer.uuid

            remote_list.append(
                (
                    quad_computer_uuid,
                    Path(source_path, "quadrupole.fmt").as_posix(),
                    "quadrupole.fmt",
                )
            )

    def stage_parent_folders(
        self, folder, parameters, settings, remote_copy_list, remote_symlink_list
    ):
        """Stage all supported parent-folder inputs for the EPW calculation."""
        remote_list = (
            remote_symlink_list
            if settings.pop("PARENT_FOLDER_SYMLINK", self._default_symlink_usage)
            else remote_copy_list
        )

        self.stage_nscf_parent(folder, settings, remote_list)
        self.stage_chk_parent(remote_list)
        self.stage_ph_parent(folder, settings, remote_copy_list)
        self.stage_epw_parent(folder, parameters, remote_list, remote_symlink_list)
        settings.pop("USE_HUBBARD_U", None)

    def _add_parallelization_flags_to_cmdline_params(self, cmdline_params):
        """Return cmdline parameters with validated parallelization flags appended."""
        cmdline_params_result = list(cmdline_params)
        cmdline_params_normalized = []

        for param in cmdline_params:
            cmdline_params_normalized.extend(param.split())

        parallelization_dict = (
            self.inputs.parallelization.get_dict()
            if "parallelization" in self.inputs
            else {}
        )

        for flag_name in self._ENABLED_PARALLELIZATION_FLAGS:
            aliases = list(self._PARALLELIZATION_FLAG_ALIASES[flag_name]) + [flag_name]
            aliases_in_cmdline = [
                alias for alias in aliases if f"-{alias}" in cmdline_params_normalized
            ]

            if aliases_in_cmdline:
                if len(aliases_in_cmdline) > 1:
                    raise exceptions.InputValidationError(
                        "Conflicting parallelization flags "
                        f"{aliases_in_cmdline} in settings['CMDLINE']"
                    )
                if flag_name in parallelization_dict:
                    raise exceptions.InputValidationError(
                        "Parallelization flag "
                        f"'{aliases_in_cmdline[0]}' specified in settings['CMDLINE'] "
                        f"conflicts with '{flag_name}' in the `parallelization` input."
                    )
                warnings.warn(
                    "Specifying the parallelization flags through settings['CMDLINE'] is "
                    "deprecated, use the `parallelization` input instead.",
                    AiidaDeprecationWarning,
                )
                continue

            if flag_name in parallelization_dict:
                cmdline_params_result += [
                    f"-{flag_name}",
                    str(parallelization_dict[flag_name]),
                ]

        return cmdline_params_result

    def create_codeinfo(self, settings):
        """Create the `CodeInfo` for this EPW calculation."""
        codeinfo = datastructures.CodeInfo()
        codeinfo.cmdline_params = self._add_parallelization_flags_to_cmdline_params(
            list(settings.pop("CMDLINE", []))
        ) + ["-in", self.metadata.options.input_filename]
        codeinfo.stdout_name = self.metadata.options.output_filename
        codeinfo.code_uuid = self.inputs.code.uuid

        return codeinfo

    def write_input_file(self, folder, parameters, settings):
        """Write the EPW input file to the sandbox folder."""
        namelists_toprint = self.get_namelists_to_print(settings)
        file_content = self.generate_input_file(
            self.filter_namelists(parameters, namelists_toprint)
        )
        with folder.open(self.metadata.options.input_filename, "w") as infile:
            infile.write(file_content)

    def create_calcinfo(
        self,
        settings,
        codeinfo,
        local_copy_list,
        remote_copy_list,
        remote_symlink_list,
        retrieve_list,
    ):
        """Create the `CalcInfo` for this EPW calculation."""
        calcinfo = datastructures.CalcInfo()
        calcinfo.uuid = str(self.uuid)
        calcinfo.codes_info = [codeinfo]
        calcinfo.local_copy_list = local_copy_list
        calcinfo.remote_copy_list = remote_copy_list
        calcinfo.remote_symlink_list = remote_symlink_list
        calcinfo.retrieve_list = [self.metadata.options.output_filename]
        calcinfo.retrieve_list += retrieve_list
        calcinfo.retrieve_list += settings.pop("ADDITIONAL_RETRIEVE_LIST", [])
        calcinfo.retrieve_list += self._internal_retrieve_list
        calcinfo.retrieve_temporary_list = self._retrieve_temporary_list
        calcinfo.retrieve_singlefile_list = self._retrieve_singlefile_list

        return calcinfo

    def validate_remaining_settings(self, settings):
        """Remove parser options and fail on any remaining unknown settings."""
        _pop_parser_options(self, settings)

        if settings:
            unknown_keys = ", ".join(list(settings.keys()))
            raise exceptions.InputValidationError(
                f"`settings` contained unexpected keys: {unknown_keys}"
            )

    def stage_susceptibility_inputs(
        self, parameters, local_copy_list, remote_copy_list, remote_symlink_list
    ):
        """Stage the a2F / spin-fluctuation / chi0 input files and set the matching keywords."""
        inputepw = parameters.setdefault("INPUTEPW", {})

        if "fildos" in self.inputs:  # read by EPW as `prefix.dos` in the working directory; no keyword
            local_copy_list.append((self.inputs.fildos.uuid, self.inputs.fildos.filename, self._OUTPUT_DOS_FILE))

        if "kel_iso" in self.inputs:  # read by EPW as `prefix.kel_iso` in the working directory; no keyword
            node = self.inputs.kel_iso
            local_copy_list.append((node.uuid, node.filename, self._KEL_ISO_FILE))

        if "filkel" in self.inputs:
            node = self.inputs.filkel
            if node.computer.uuid != self.inputs.code.computer.uuid:
                raise exceptions.InputValidationError(
                    "`filkel` RemoteData and the code must be on the same computer (the folder is symlinked)."
                )
            prefix = self.inputs.filkel_prefix.value if "filkel_prefix" in self.inputs else self._PREFIX
            remote_symlink_list.append((node.computer.uuid, node.get_remote_path(), self._FOLDER_KEL))
            inputepw["filkel"] = f"{self._FOLDER_KEL}/{prefix}"

        if "sctk_nscf" in self.inputs:
            # the folders are symlinked: they must be on the machine of the code (same host; the AiiDA computer
            # may differ, e.g. an imported computer entry for the same cluster)
            computer = self.inputs.code.computer
            computer_uuid = computer.uuid
            nodes = [self.inputs.sctk_nscf] + [self.inputs.sctk_kel[key] for key in sorted(self.inputs.sctk_kel)]
            if any(node.computer.hostname != computer.hostname for node in nodes):
                raise exceptions.InputValidationError(
                    "`sctk_nscf` / `sctk_kel` must be on the host of the code (the files are symlinked)."
                )
            nscf = self.inputs.sctk_nscf.get_remote_path()
            # the first symlink creates the folder sctk/; the glob symlinks then land inside it
            remote_symlink_list.append(
                (computer_uuid, f"{nscf}/out/{self._PREFIX}.a2Fsave", f"{self._FOLDER_SCTK}/{self._PREFIX}.a2Fsave")
            )
            remote_symlink_list.append(
                (
                    computer_uuid,
                    f"{nscf}/out/{self._PREFIX}.save/data-file-schema.xml",
                    f"{self._FOLDER_SCTK}/data-file-schema.xml",
                )
            )
            for index, key in enumerate(sorted(self.inputs.sctk_kel), start=1):
                kel = self.inputs.sctk_kel[key].get_remote_path()
                remote_symlink_list.append((computer_uuid, f"{kel}/out/{self._PREFIX}.vel*", self._FOLDER_SCTK))
                remote_symlink_list.append(
                    (computer_uuid, f"{kel}/{self._PREFIX}.pi0_head.dat", f"{self._FOLDER_SCTK}/pi0_head{index}.dat")
                )
            inputepw["filsctk"] = self._FOLDER_SCTK

        if "kel_eres" in self.inputs:  # read by EPW as `prefix.kel_eres` in the working directory; no keyword
            node = self.inputs.kel_eres
            local_copy_list.append((node.uuid, node.filename, self._KEL_ERES_FILE))

        for port, keyword, filename in (
            ("fila2f", "fila2f", self._INPUT_A2F_FILE),
            ("chi0_fxc", "chi0_fxc", self._INPUT_CHI0_FXC_FILE),
        ):
            if port not in self.inputs:
                continue
            node = self.inputs[port]
            if keyword in inputepw:
                raise exceptions.InputValidationError(
                    f"`{keyword}` is set by the `{port}` input and cannot also be given in `parameters`."
                )
            local_copy_list.append((node.uuid, node.filename, filename))
            inputepw[keyword] = filename

        if "chi0_ffac" in self.inputs:
            node = self.inputs.chi0_ffac
            if "chi0_ffac" in inputepw:
                raise exceptions.InputValidationError(
                    "`chi0_ffac` is set by the `chi0_ffac` input and cannot also be given in `parameters`."
                )
            if isinstance(node, orm.RemoteData):
                if node.computer.uuid != self.inputs.code.computer.uuid:
                    raise exceptions.InputValidationError(
                        "`chi0_ffac` RemoteData and the code must be on the same computer."
                    )
                remote_symlink_list.append(
                    (node.computer.uuid, node.get_remote_path(), self._FOLDER_CHI0_FFAC)
                )
            else:
                names = [
                    name
                    for name in node.base.repository.list_object_names()
                    if name.startswith(f"{self._PREFIX_CHI0_FFAC}_")
                ]
                if not names:
                    raise exceptions.InputValidationError(
                        f"`chi0_ffac` FolderData contains no `{self._PREFIX_CHI0_FFAC}_<iq>.bin` files."
                    )
                for name in names:
                    local_copy_list.append(
                        (node.uuid, name, f"{self._FOLDER_CHI0_FFAC}/{name}")
                    )
            inputepw["chi0_ffac"] = (
                f"{self._FOLDER_CHI0_FFAC}/{self._PREFIX_CHI0_FFAC}"
            )

    def prepare_for_submission(self, folder):
        """Prepare the calculation job for submission by transforming input nodes into input files.

        In addition to the input files being written to the sandbox folder, a `CalcInfo` instance will be returned that
        contains lists of files that need to be copied to the remote machine before job submission, as well as file
        lists that are to be retrieved after job completion.

        :param folder: a sandbox folder to temporarily write files on disk.
        :return: :class:`~aiida.common.datastructures.CalcInfo` instance.
        """
        # pylint: disable=too-many-statements,too-many-branches, protected-access

        local_copy_list = []
        remote_copy_list = []
        remote_symlink_list = []

        settings = self.get_settings()
        parameters = self.prepare_input_parameters(folder, self.get_parameters())

        filirobj_input = None
        if "filirobj" in self.inputs:
            filirobj_input = self.inputs.filirobj

        if filirobj_input is not None:
            if isinstance(filirobj_input, orm.SinglefileData):
                filename = filirobj_input.filename
                with filirobj_input.open(mode="rb") as f:
                    content = f.read()
                with folder.open(filename, "wb") as handle:
                    handle.write(content)
            else:
                from importlib.resources import files
                from aiida_epw.common.resources import irobjs

                filename = (
                    filirobj_input.value
                    if isinstance(filirobj_input, orm.Str)
                    else filirobj_input
                )
                resource_path = files(irobjs) / filename
                if not resource_path.exists():
                    raise ValueError(
                        f"Built-in basis file '{filename}' not found in resources."
                    )
                with folder.open(filename, "wb") as handle:
                    handle.write(resource_path.read_bytes())

            inputepw = parameters.setdefault("INPUTEPW", {})
            inputepw["filirobj"] = filename
            if "gridsamp" not in inputepw:
                inputepw["gridsamp"] = 2

        self.stage_susceptibility_inputs(
            parameters, local_copy_list, remote_copy_list, remote_symlink_list
        )

        self.stage_parent_folders(
            folder, parameters, settings, remote_copy_list, remote_symlink_list
        )

        retrieve_list = self.get_additional_retrieve_list(parameters)
        self.write_input_file(folder, parameters, settings)

        # Stage quadrupole files if present
        remote_list = (
            remote_symlink_list
            if settings.pop("PARENT_FOLDER_SYMLINK", self._default_symlink_usage)
            else remote_copy_list
        )
        self.stage_quadrupole(local_copy_list, remote_list)

        codeinfo = self.create_codeinfo(settings)
        calcinfo = self.create_calcinfo(
            settings,
            codeinfo,
            local_copy_list,
            remote_copy_list,
            remote_symlink_list,
            retrieve_list,
        )
        self.validate_remaining_settings(settings)

        return calcinfo
