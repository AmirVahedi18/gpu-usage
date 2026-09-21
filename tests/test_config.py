import os
import stat

import pytest

from gpusage.config import Config
from gpusage.store.writer import Store


@pytest.fixture(autouse=True)
def project_dir(monkeypatch, tmp_path):
    """Point the project root at a temp dir so tests never touch the real repo
    tree or the developer's environment."""
    for var in ("GPUSAGE_DB", "GPUSAGE_CONFIG", "GPUSAGE_HOME"):
        monkeypatch.delenv(var, raising=False)
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr("gpusage.config.PROJECT_DIR", proj)
    return proj


class TestConfigPaths:
    def test_project_defaults(self, project_dir):
        cfg = Config.load()
        assert cfg.db_path == project_dir / "var/usage.db"
        assert cfg.backup_dir == project_dir / "var/backup"
        assert cfg.log_file == project_dir / "var/gpusaged.log"
        assert cfg.tui_refresh_interval_s == 1.0

    def test_raw_retention_defaults_to_one_day_and_must_be_positive(self, project_dir):
        assert Config.load().raw_retention_days == 1.0
        (project_dir / "gpusage.toml").write_text("raw_retention_days = 0.5\n")
        assert Config.load().raw_retention_days == 0.5
        (project_dir / "gpusage.toml").write_text("raw_retention_days = 0\n")
        with pytest.raises(ValueError, match="raw_retention_days"):
            Config.load()

    def test_tui_refresh_interval_configurable(self, project_dir):
        (project_dir / "gpusage.toml").write_text("tui_refresh_interval_s = 0.25\n")
        assert Config.load().tui_refresh_interval_s == 0.25

    def test_tui_refresh_interval_must_be_positive(self, project_dir):
        (project_dir / "gpusage.toml").write_text("tui_refresh_interval_s = 0\n")
        with pytest.raises(ValueError, match="tui_refresh_interval_s"):
            Config.load()

    def test_gpusage_home_relocates_base(self, monkeypatch, project_dir, tmp_path):
        monkeypatch.setenv("GPUSAGE_HOME", str(tmp_path / "elsewhere"))
        cfg = Config.load()
        assert cfg.db_path == tmp_path / "elsewhere/usage.db"
        assert cfg.log_file == tmp_path / "elsewhere/gpusaged.log"

    def test_project_config_found_and_empty_logfile_means_stderr(self, project_dir):
        (project_dir / "gpusage.toml").write_text(
            'sample_interval_s = 2.5\nlog_file = ""\ndb_path = "~/custom/usage.db"\n'
        )
        cfg = Config.load()
        assert cfg.sample_interval_s == 2.5
        assert cfg.log_file is None
        assert "~" not in str(cfg.db_path)  # expanded

    def test_gpusage_db_env_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GPUSAGE_DB", str(tmp_path / "override.db"))
        assert Config.load().db_path == tmp_path / "override.db"

    def test_explicit_missing_config_errors(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Config.load(tmp_path / "nope.toml")

    def test_unknown_key_rejected(self, tmp_path):
        bad = tmp_path / "bad.toml"
        bad.write_text("reservation_mode = true\n")
        with pytest.raises(ValueError, match="unknown config keys"):
            Config.load(bad)


class TestUnprivilegedPermissions:
    def test_open_mode_world_readable_despite_umask(self, tmp_path):
        old_umask = os.umask(0o077)  # hostile umask, like a locked-down account
        try:
            db = tmp_path / "data" / "usage.db"
            store = Store(db)
            try:
                assert stat.S_IMODE(db.parent.stat().st_mode) == 0o755
                assert stat.S_IMODE(db.stat().st_mode) == 0o644
                # WAL aux files must be writable by readers (shm read locks)
                wal = db.with_name(db.name + "-wal")
                shm = db.with_name(db.name + "-shm")
                assert wal.exists() and stat.S_IMODE(wal.stat().st_mode) == 0o666
                assert shm.exists() and stat.S_IMODE(shm.stat().st_mode) == 0o666
            finally:
                store.close()
        finally:
            os.umask(old_umask)

    def test_restricted_mode_group_only(self, tmp_path):
        db = tmp_path / "data" / "usage.db"
        store = Store(db, visibility="restricted")
        try:
            assert stat.S_IMODE(db.stat().st_mode) == 0o640
            wal = db.with_name(db.name + "-wal")
            assert stat.S_IMODE(wal.stat().st_mode) == 0o660
        finally:
            store.close()
