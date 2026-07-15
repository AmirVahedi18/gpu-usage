"""Populate a gpusage database with realistic fake history for demoing the TUI/CLI.

Generates a cast of users, a handful of GPUs, and a few weeks of jobs with
varied utilization/memory profiles, then feeds synthetic samples through the
*real* TickIntegrator + Store so the rollups, raw samples, and jobs table are
mutually consistent (exactly what the daemon would have written).

Usage:
    python packaging/seed_demo.py [--db PATH] [--days 30] [--interval 120]

The chosen --interval MUST equal the reader's sample_interval_s (set it in
~/.config/gpusage/config.toml) or the Jobs view's per-sample columns will
under-report. This script prints a reminder at the end.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from gpusage.agg.integrator import TickIntegrator
from gpusage.core.model import (
    ATTRIB_BARE,
    ATTRIB_CONTAINER,
    ATTRIB_SLURM,
    ATTRIB_SYSTEM,
    DeviceInfo,
    DeviceSample,
    END_EXITED,
    Job,
    ProcSample,
    UTIL_PERPROC,
    job_id_for,
)
from gpusage.config import Config
from gpusage.store.writer import Store

BOOT_ID = "seed-demo-boot-0001"
HOST = "gpu-lab-01"

USERS = [
    (1001, "alice"), (1002, "bob"), (1003, "carol"), (1004, "dave"),
    (1005, "erin"), (1006, "frank"), (1007, "grace"), (1008, "heidi"),
]

GPUS = [
    DeviceInfo("GPU-DEMO-0000", 0, "NVIDIA A100-SXM4-80GB", 81920),
    DeviceInfo("GPU-DEMO-0001", 1, "NVIDIA A100-SXM4-80GB", 81920),
    DeviceInfo("GPU-DEMO-0002", 2, "NVIDIA A100-SXM4-80GB", 81920),
    DeviceInfo("GPU-DEMO-0003", 3, "NVIDIA RTX 6000 Ada", 49140),
]

CMDS = [
    "python train.py --model llama-7b --bs 32 --epochs 40",
    "python -m torch.distributed.run --nproc_per_node 2 pretrain.py",
    "python finetune.py --lora --dataset alpaca --grad-accum 8",
    "python eval_harness.py --tasks mmlu,gsm8k --model ckpt-19000",
    "jupyter-lab --no-browser --port 8899",
    "python sd_train.py --resolution 1024 --mixed-precision bf16",
    "python -u sweep.py --config configs/vit_large.yaml",
    "python rl_ppo.py --env HalfCheetah-v4 --num-envs 64",
]

# Per-user behaviour: (utilization band, how heavy/how many jobs). Efficiency is
# roughly util_lo..util_hi; some users deliberately sit at low util.
@dataclass(frozen=True)
class Profile:
    util_lo: float
    util_hi: float
    mem_lo_gib: float
    mem_hi_gib: float
    jobs: int


PROFILES = {
    "alice": Profile(70, 96, 40, 74, 22),   # heavy + efficient
    "bob":   Profile(4, 18, 8, 30, 14),     # sits on GPUs at low util
    "carol": Profile(55, 85, 24, 60, 16),
    "dave":  Profile(30, 70, 12, 40, 10),
    "erin":  Profile(80, 99, 55, 78, 12),   # very hot
    "frank": Profile(10, 35, 6, 20, 8),
    "grace": Profile(45, 75, 20, 50, 11),
    "heidi": Profile(20, 55, 10, 45, 7),
}


@dataclass
class SimJob:
    job: Job
    gpu_uuids: list[str]
    profile: Profile
    # per-gpu random-walk state
    state: dict[str, dict] = field(default_factory=dict)


def build_jobs(rng: random.Random, start: float, now: float) -> list[SimJob]:
    span = now - start
    jobs: list[SimJob] = []
    pid = 20000
    for uid, name in USERS:
        prof = PROFILES[name]
        for _ in range(prof.jobs):
            pid += rng.randint(1, 40)
            starttime_ticks = rng.randint(10_000, 90_000_000)
            jid = job_id_for(BOOT_ID, pid, starttime_ticks)
            j_start = start + rng.random() * span
            # durations: mostly hours, some multi-day
            dur = rng.choice([
                rng.uniform(0.5, 4) * 3600,
                rng.uniform(4, 18) * 3600,
                rng.uniform(1, 3) * 86400,
            ])
            j_end = j_start + dur
            running = j_end >= now or (rng.random() < 0.05 and now - j_start < 2 * 86400)
            ended_at = None if running else j_end
            # 25% of jobs use 2 GPUs
            n_gpu = 2 if rng.random() < 0.25 else 1
            gpu_devs = rng.sample(GPUS, n_gpu)
            source = ATTRIB_BARE
            container_id = slurm_id = None
            roll = rng.random()
            if roll < 0.12:
                source, container_id = ATTRIB_CONTAINER, f"docker:{rng.randrange(16**12):012x}"
            elif roll < 0.18:
                source, slurm_id = ATTRIB_SLURM, str(rng.randint(100000, 999999))
            job = Job(
                job_id=jid, uid=uid, username=name, leader_pid=pid,
                starttime_ticks=starttime_ticks, cmdline=rng.choice(CMDS),
                attrib_source=source, started_at=j_start,
                ended_at=ended_at, end_reason=None if ended_at is None else END_EXITED,
                container_id=container_id, slurm_job_id=slurm_id,
            )
            sj = SimJob(job=job, gpu_uuids=[d.uuid for d in gpu_devs], profile=prof)
            for uuid in sj.gpu_uuids:
                sj.state[uuid] = {
                    "util": rng.uniform(prof.util_lo, prof.util_hi),
                    "mem": rng.uniform(prof.mem_lo_gib, prof.mem_hi_gib) * 1024,
                }
            jobs.append(sj)
    # One system job (Xorg-like) so --include-system has an effect.
    sysjob = Job(
        job_id=job_id_for(BOOT_ID, 1234, 55), uid=125, username="gdm",
        leader_pid=1234, starttime_ticks=55, cmdline="/usr/lib/xorg/Xorg vt2",
        attrib_source=ATTRIB_SYSTEM, started_at=start, ended_at=None, end_reason=None,
    )
    sj = SimJob(job=sysjob, gpu_uuids=[GPUS[0].uuid], profile=Profile(1, 4, 0.2, 0.6, 1))
    sj.state[GPUS[0].uuid] = {"util": 2.0, "mem": 400.0}
    jobs.append(sj)
    return jobs


def diurnal(ts: float) -> float:
    """A 0.35..1.0 multiplier: quieter at night / weekends, busy midday."""
    lt = time.localtime(ts)
    hour = lt.tm_hour + lt.tm_min / 60.0
    day = 0.75 if lt.tm_wday >= 5 else 1.0          # weekends lighter
    # peak around 14:00
    daily = 0.55 + 0.45 * math.cos((hour - 14) / 24 * 2 * math.pi)
    return max(0.35, min(1.0, daily * day))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--interval", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = Config.load()
    db_path = args.db or cfg.db_path
    rng = random.Random(args.seed)

    now = time.time()
    # align "now" to the interval grid and to a whole hour boundary earlier
    start = now - args.days * 86400
    interval = args.interval

    store = Store(db_path, visibility="open")
    integrator = TickIntegrator(interval, gap_factor=2.0)

    host_id = store.ensure_host(HOST, start)
    for dev in GPUS:
        store.upsert_gpu(dev, host_id, start)
    jobs = build_jobs(rng, start, now)
    for sj in jobs:
        store.ensure_user(sj.job.uid, sj.job.username, sj.job.started_at)
        store.insert_job(sj.job, host_id)
    store.add_event(start, "start", "seed-demo populated history")

    uuid_to_dev = {d.uuid: d for d in GPUS}
    n_ticks = int((now - start) / interval)
    print(f"seeding {len(jobs)} jobs over {args.days}d "
          f"({n_ticks} ticks @ {interval:.0f}s) into {db_path} ...")

    BATCH = 250
    ts = start
    tick = 0
    while ts < now:
        active = [sj for sj in jobs
                  if sj.job.started_at <= ts and (sj.job.ended_at is None or ts < sj.job.ended_at)]
        dmul = diurnal(ts)
        dev_util: dict[str, float] = {d.uuid: 0.0 for d in GPUS}
        dev_mem: dict[str, float] = {d.uuid: 0.0 for d in GPUS}
        proc_samples: list[ProcSample] = []
        proc_entries: list[tuple[int, ProcSample]] = []
        for sj in active:
            prof = sj.profile
            for uuid in sj.gpu_uuids:
                st = sj.state[uuid]
                # random walk within the profile band, modulated by diurnal curve
                st["util"] = min(prof.util_hi, max(prof.util_lo,
                                 st["util"] + rng.gauss(0, 5)))
                st["mem"] = min(prof.mem_hi_gib * 1024, max(prof.mem_lo_gib * 1024,
                                st["mem"] + rng.gauss(0, 300)))
                util = max(0.0, st["util"] * dmul)
                mem = st["mem"]
                ps = ProcSample(
                    ts=ts, job_id=sj.job.job_id, gpu_uuid=uuid,
                    sm_util_pct=util, mem_used_mib=mem, util_method=UTIL_PERPROC,
                    cpu_pct=rng.uniform(50, 400), rss_mib=mem * 0.15 + 2000,
                )
                proc_samples.append(ps)
                proc_entries.append((sj.job.uid, ps))
                dev_util[uuid] += util
                dev_mem[uuid] += mem

        device_samples = []
        for uuid, dev in uuid_to_dev.items():
            u = min(100.0, dev_util[uuid])
            m = min(float(dev.mem_total_mib), dev_mem[uuid])
            device_samples.append(DeviceSample(
                ts=ts, gpu_uuid=uuid, util_pct=u, mem_used_mib=m,
                power_w=60 + u * 3.4, temp_c=32 + u * 0.45,
                sm_clock_mhz=1200 + u * 4,
            ))

        deltas = integrator.integrate(ts, device_samples, proc_entries)

        if tick % BATCH == 0:
            store.conn.execute("BEGIN IMMEDIATE")
        store.add_device_samples(device_samples)
        store.add_proc_samples(proc_samples)
        for (hour, uid, gpu_uuid), d in deltas.user.items():
            store.add_user_rollup_delta(hour, uid, gpu_uuid, d.acc, d.occupied_s)
        for (hour, gpu_uuid), d in deltas.gpu.items():
            store.add_gpu_rollup_delta(hour, gpu_uuid, d.acc, d.occupied_s)
        if tick % BATCH == BATCH - 1:
            store.conn.execute("COMMIT")

        ts += interval
        tick += 1

    if store.conn.in_transaction:
        store.conn.execute("COMMIT")
    store.conn.execute("PRAGMA optimize")
    store.fix_permissions()
    store.close()
    print("done.")
    print(f"NOTE: set  sample_interval_s = {interval:.0f}  in "
          f"~/.config/gpusage/config.toml so the Jobs view matches this data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
