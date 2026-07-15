from tests.conftest import BOOT_ID


class TestProcFS:
    def test_reads_identity_and_ownership(self, fake_proc, procfs):
        fake_proc.add(4242, uid=1001, ppid=100, pgid=4242, sid=100,
                      starttime=5555, cmdline="python train.py --lr 3e-4")
        info = procfs.read(4242)
        assert info.pid == 4242
        assert info.uid == 1001
        assert info.starttime_ticks == 5555
        assert info.pgid == 4242
        assert info.sid == 100
        assert info.cmdline == "python train.py --lr 3e-4"
        assert info.rss_mib > 0

    def test_comm_with_spaces_and_parens(self, fake_proc, procfs):
        fake_proc.add(7, comm="tmux: server (1)", starttime=42)
        info = procfs.read(7)
        assert info is not None
        assert info.starttime_ticks == 42

    def test_missing_pid_returns_none(self, procfs):
        assert procfs.read(99999) is None

    def test_empty_cmdline_falls_back_to_comm(self, fake_proc, procfs):
        fake_proc.add(8, cmdline="", comm="kworker")
        assert procfs.read(8).cmdline == "[kworker]"

    def test_boot_id(self, procfs):
        assert procfs.boot_id() == BOOT_ID
