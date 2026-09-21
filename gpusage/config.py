"""Configuration loading: TOML file with dataclass defaults.

All runtime artifacts are kept *inside the project directory* — nothing is
written to the user's home/XDG directories. Everything lands under
``<project>/var/``: database and backups there, the daemon log there, and
the config file at ``<project>/gpusage.toml``. ``<project>`` is the repository
root (the parent of this package); set ``$GPUSAGE_HOME`` to relocate the whole
``var`` tree elsewhere if you must.

Config file search order: explicit --config path, $GPUSAGE_CONFIG, then the
project config file (``<project>/gpusage.toml``). $GPUSAGE_DB overrides db_path
last, whatever its source.
"""

from __future__ import annotations

import os
import socket
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # Python 3.10: the tomli backport (same API)
    import tomli as tomllib


def _project_dir() -> Path:
    """The checkout directory, where all artifacts (var/, config) live.

    Must resolve to the checkout for every supported install style:
    - editable install / running from source: the package sits in the checkout,
      so the parent of the package directory is it.
    - a plain (non-editable) install into a venv created inside the checkout
      (the documented setup): the package is copied into site-packages, so the
      package parent is *not* the checkout — but the venv is at <checkout>/venv,
      so the parent of sys.prefix is. We detect that by the pyproject marker.
    """
    # venv created inside the checkout: sys.prefix == <checkout>/venv
    if sys.prefix != sys.base_prefix:
        cand = Path(sys.prefix).resolve().parent
        if (cand / "pyproject.toml").is_file():
            return cand
    pkg_parent = Path(__file__).resolve().parents[1]
    return pkg_parent


# Repository root = where var/ and the config file live.
PROJECT_DIR = _project_dir()


def _base_dir() -> Path:
    """The single directory holding all runtime artifacts. Defaults to
    ``<project>/var``; $GPUSAGE_HOME overrides it for unusual deployments."""
    override = os.environ.get("GPUSAGE_HOME", "")
    return (Path(override).expanduser() if override else PROJECT_DIR / "var")


def data_dir() -> Path:
    return _base_dir()


def state_dir() -> Path:
    return _base_dir()


def user_config_path() -> Path:
    return PROJECT_DIR / "gpusage.toml"


def _resolve_path(value: str) -> Path:
    """Expand ~ and anchor relative paths under the project directory, so a
    config value like ``var/usage.db`` lands inside the project regardless of
    the process's working directory."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT_DIR / p


@dataclass(frozen=True)
class Config:
    db_path: Path = field(default_factory=lambda: data_dir() / "usage.db")
    backup_dir: Path = field(default_factory=lambda: data_dir() / "backup")
    # Daemon log (rotating). Set to "" in the config file for stderr-only.
    log_file: Path | None = field(default_factory=lambda: state_dir() / "gpusaged.log")
    log_max_bytes: int = 5_000_000
    log_backup_count: int = 3
    hostname: str = field(default_factory=socket.gethostname)

    sample_interval_s: float = 5.0
    reconcile_interval_s: float = 60.0
    # How often the TUI repaints (all views, all data) from the database.
    tui_refresh_interval_s: float = 1.0
    # A gap between samples longer than gap_factor * sample_interval_s is not
    # integrated over (daemon stall, suspend); it becomes a coverage gap instead.
    gap_factor: float = 2.0

    # Raw per-tick samples are only a short cache (live charts, `gpusaged
    # rebuild`); rollups and per-job stats keep the history forever. Fractional
    # days are fine (0.5 = 12 h).
    raw_retention_days: float = 1.0
    maintenance_hour_local: int = 3

    visibility: str = "open"  # "open" | "restricted"

    # Processes owned by uid <= system_uid_max (e.g. Xorg) are attributed to
    # the "system" pseudo-source and excluded from user leaderboards by default.
    system_uid_max: int = 999

    cmdline_max_len: int = 512
    cmdline_mask_patterns: tuple[str, ...] = (
        r"(?i)\b(token|secret|password|passwd|api[_-]?key)=\S+",
        r"\bhf_[A-Za-z0-9]{20,}\b",
    )

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        cfg = cls()
        candidate = cls._find_config_file(path)
        if candidate is not None:
            with open(candidate, "rb") as f:
                data = tomllib.load(f)
            valid = {f.name for f in fields(cls)}
            unknown = set(data) - valid
            if unknown:
                raise ValueError(f"unknown config keys in {candidate}: {sorted(unknown)}")
            for key in ("db_path", "backup_dir"):
                if key in data:
                    data[key] = _resolve_path(data[key])
            if "log_file" in data:
                data["log_file"] = (
                    _resolve_path(data["log_file"]) if data["log_file"] else None
                )
            if "cmdline_mask_patterns" in data:
                data["cmdline_mask_patterns"] = tuple(data["cmdline_mask_patterns"])
            cfg = replace(cfg, **data)
        if "GPUSAGE_DB" in os.environ:
            cfg = replace(cfg, db_path=Path(os.environ["GPUSAGE_DB"]).expanduser())
        if cfg.visibility not in ("open", "restricted"):
            raise ValueError(f"visibility must be 'open' or 'restricted', got {cfg.visibility!r}")
        if cfg.raw_retention_days <= 0:
            raise ValueError(
                f"raw_retention_days must be > 0, got {cfg.raw_retention_days!r}"
            )
        if cfg.tui_refresh_interval_s <= 0:
            raise ValueError(
                f"tui_refresh_interval_s must be > 0, got {cfg.tui_refresh_interval_s!r}"
            )
        return cfg

    @staticmethod
    def _find_config_file(path: Path | None) -> Path | None:
        if path is not None:
            if not path.is_file():
                raise FileNotFoundError(f"config file not found: {path}")
            return path
        env = os.environ.get("GPUSAGE_CONFIG")
        if env:
            env_path = Path(env)
            if not env_path.is_file():
                raise FileNotFoundError(f"$GPUSAGE_CONFIG points at a missing file: {env_path}")
            return env_path
        if user_config_path().is_file():
            return user_config_path()
        return None
