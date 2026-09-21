"""The per-tick pipeline: collect -> sessionize -> integrate -> one transaction.

This is the daemon's inner loop, factored out so tests drive exactly the code
that runs in production.
"""

from __future__ import annotations

from gpusage.agg.integrator import TickIntegrator
from gpusage.collect.collector import Collector
from gpusage.session.sessionizer import Sessionizer
from gpusage.store.writer import Store


class Pipeline:
    def __init__(
        self,
        store: Store,
        collector: Collector,
        sessionizer: Sessionizer,
        integrator: TickIntegrator,
        hostname: str,
    ) -> None:
        self.store = store
        self.collector = collector
        self.sessionizer = sessionizer
        self.integrator = integrator
        self.hostname = hostname

    def run_tick(self, ts: float) -> None:
        tick = self.collector.tick(ts)
        update = self.sessionizer.observe(ts, tick.proc_reads)
        proc_entries = [(attrib.uid, s) for attrib, s in update.proc_samples]
        deltas = self.integrator.integrate(ts, tick.device_samples, proc_entries)

        with self.store.tick_transaction():
            host_id = self.store.ensure_host(self.hostname, ts)
            for dev in tick.devices:
                self.store.upsert_gpu(dev, host_id, ts)
            for job in update.opened_jobs:
                self.store.ensure_user(job.uid, job.username, ts)
                self.store.open_job(job, host_id)
            self.store.add_device_samples(tick.device_samples)
            self.store.add_proc_samples([s for _, s in update.proc_samples])
            for job_id, ended_at, reason in update.closed_jobs:
                self.store.close_job(job_id, ended_at, reason)
            for (hour, uid, gpu_uuid), delta in deltas.user.items():
                self.store.add_user_rollup_delta(hour, uid, gpu_uuid, delta.acc, delta.occupied_s)
            for (hour, gpu_uuid), delta in deltas.gpu.items():
                self.store.add_gpu_rollup_delta(hour, gpu_uuid, delta.acc, delta.occupied_s)
            for (job_id, gpu_uuid), delta in deltas.job.items():
                self.store.add_job_delta(job_id, gpu_uuid, delta)
