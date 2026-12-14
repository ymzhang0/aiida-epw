"""Run modes of an ``EpwCalculation``.

A run of ``epw.x`` that continues earlier work is described by two independent choices:

* ``ReadFrom``: which stage of an earlier EPW run the calculation starts from, i.e. what
  ``parent_folder_epw`` provides. It fixes the read flags of ``INPUTEPW`` and the files that are
  staged from the parent folder.
* ``resume`` (a boolean input of the calculation): continue an interrupted run from its checkpoint
  (``INPUTEPW.restart = .true.`` and ``restart.fmt``). It can be combined with any ``ReadFrom`` that
  reads a parent.

What a run writes (``epbwrite``, ``epwwrite``, ``ephwrite``) follows from what it computes and is not
part of the run mode. ``RestartType`` is the former single enumeration that mixed these choices; it is
kept only to translate old inputs (``LEGACY_RESTART_TYPES``).
"""

import enum


class ReadFrom(enum.Enum):
    """Stage of an earlier EPW run that an ``EpwCalculation`` starts from."""

    # from scratch: wavefunctions, Wannier functions and DFPT data from the nscf, chk and ph parents
    NONE = "none"
    # coarse-grid Bloch matrix elements (prefix.epb*) of a parent EPW run; the Wannier step is redone
    EPB = "epb"
    # Wannier representation of a parent EPW run (epwdata.fmt, prefix.epmatwp, ...)
    WANNIER = "wannier"
    # fine-grid matrix elements already written by a parent EPW run (prefix.ephmat for Eliashberg)
    FINE = "fine"


# INPUTEPW keys that the run mode controls: a different explicit value in ``parameters`` is an error,
# because the staged files would then not match what epw.x reads. ``EpwCalculation.get_run_mode_flags``
# adds the flags that depend on the kind of run (Eliashberg or transport) and on ``resume``.
READ_FROM_FLAGS = {
    ReadFrom.NONE: {"epbread": False, "epwread": False},
    ReadFrom.EPB: {"epbread": True, "epwread": False},
    ReadFrom.WANNIER: {"epbread": False, "epwread": True},
    ReadFrom.FINE: {"epbread": False, "epwread": True},
}

# INPUTEPW defaults of each run mode; an explicit value in ``parameters`` takes precedence.
READ_FROM_DEFAULTS = {
    ReadFrom.NONE: {"epbwrite": True, "epwwrite": True, "elph": True, "ep_coupling": True},
    ReadFrom.EPB: {"epbwrite": False, "epwwrite": True, "elph": True, "ep_coupling": True},
    ReadFrom.WANNIER: {"epbwrite": False, "epwwrite": False, "elph": True, "ep_coupling": True},
    ReadFrom.FINE: {"epbwrite": False, "epwwrite": False},
}


class RestartType(enum.Enum):
    """Former run modes of an ``EpwCalculation`` (deprecated: use ``read_from`` and ``resume``)."""

    NONE = "none"
    EPHWRITE = "ephwrite"
    EPHREAD = "ephread"
    EPHWRITE_RESTART = "ephwrite_restart"
    EPHREAD_RESTART = "ephread_restart"
    EPWREAD = "epwread"


# translation of the former run modes into (read_from, resume)
LEGACY_RESTART_TYPES = {
    RestartType.NONE: (ReadFrom.NONE, False),
    RestartType.EPWREAD: (ReadFrom.WANNIER, False),
    RestartType.EPHWRITE: (ReadFrom.WANNIER, False),
    RestartType.EPHWRITE_RESTART: (ReadFrom.WANNIER, True),
    RestartType.EPHREAD: (ReadFrom.FINE, False),
    RestartType.EPHREAD_RESTART: (ReadFrom.FINE, True),
}


# INPUTEPW flags that the former run modes set (kept unchanged for inputs that still use restart_type)
LEGACY_RESTART_FLAGS = {
    RestartType.NONE: {
        "epwread": False,
        "epwwrite": True,
        "restart": False,
        "ep_coupling": True,
        "elph": True,
        "epbwrite": True,
        "epbread": False,
    },
    RestartType.EPHWRITE: {
        "epwread": True,
        "epwwrite": False,
        "restart": False,
        "ep_coupling": True,
        "elph": True,
        "ephwrite": True,
    },
    RestartType.EPHWRITE_RESTART: {
        "epwread": True,
        "epwwrite": False,
        "restart": True,
        "ep_coupling": True,
        "elph": True,
        "ephwrite": True,
    },
    RestartType.EPHREAD: {
        "epwread": True,
        "restart": False,
        "ep_coupling": False,
        "elph": False,
        "ephwrite": False,
    },
    RestartType.EPHREAD_RESTART: {
        "epwread": True,
        "restart": True,
        "ep_coupling": False,
        "elph": False,
        "ephwrite": False,
    },
    RestartType.EPWREAD: {
        "epwread": True,
        "epwwrite": False,
        "epbwrite": False,
        "epbread": False,
        "ep_coupling": True,
        "elph": True,
    },
}


def to_read_from(value):
    """Return the ``ReadFrom`` member for a member, its value string or an ``EnumData`` node."""
    if hasattr(value, "get_member"):
        value = value.get_member()
    if isinstance(value, ReadFrom):
        return value
    if isinstance(value, str):
        try:
            return ReadFrom(value.lower())
        except ValueError as exception:
            raise ValueError(
                f"Invalid read_from '{value}'. Supported values: {[member.value for member in ReadFrom]}"
            ) from exception
    raise TypeError(f"Cannot interpret {value!r} as ReadFrom")
