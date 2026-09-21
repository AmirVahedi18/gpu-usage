# gpusage

GPU usage **accounting and reporting** for shared lab servers. It answers "who
used which GPU, when, and how much?" — strictly from history. It does **not**
schedule, reserve, or limit anything; it only records and reports.

It has two commands:

- **`gpusaged`** — the background *daemon*. It wakes every few seconds, reads the
  GPUs (via NVML) and running processes (via `/proc`), and appends what it sees to
  a SQLite database. You run one of these per server and leave it running.
- **`gpusage`** — the *interface* you actually look at. Run it with no arguments
  for an interactive terminal dashboard (a Textual TUI), or with a subcommand for
  plain text/CSV/JSON reports. It only reads the database the daemon writes.

Everything runs **unprivileged** — no root required. All artifacts (database,
backups, log, config) live **inside the project directory**, under `var/`;
nothing is written to your home or system directories. The database is
world-readable, so anyone who can reach the project directory can point `gpusage`
at it and browse. You can keep the daemon alive with a **systemd user service**
(recommended) or with cron — both run entirely in your own account.

See [DESIGN.md](DESIGN.md) for the architecture, data model, and metric details.

---

## Quick start

Try it on your own machine in fake-GPU mode (no real GPU or NVML needed):

```sh
python3 -m venv venv           # the venv lives in the project (git-ignored)
source venv/bin/activate       # activate it — now `gpusage`/`gpusaged` are on PATH
pip install -e '.[dev]'

gpusaged run --fake --ticks 20   # ~20 samples of simulated usage, then exit
gpusage                          # open the interactive dashboard
gpusage report                   # or print a text report
```

That's the whole loop: **the daemon fills the database, the interface reads it.**
The rest of this document explains each side for real use.

> **`gpusage: command not found`?** The venv isn't active in this shell. Every new
> terminal needs `source venv/bin/activate` first (your prompt then shows `(venv)`).
> Run `deactivate` to leave it. Without activating, call the tools by full path
> instead: `venv/bin/gpusage`, `venv/bin/gpusaged`.

---

## Where things live

Everything is kept **inside the project directory** (`<project>` = this repo's
root). No home or system directories are touched.

| What | Path |
|------|------|
| Database | `<project>/var/usage.db` |
| Backups (gzip-compressed, last 7 nights) | `<project>/var/backup/` |
| Daemon log (rotating) | `<project>/var/gpusaged.log` |
| Lock file | `<project>/var/gpusaged.lock` |
| Config (optional) | `<project>/gpusage.toml` |

The `var/` tree is created on first run and is git-ignored. To relocate all of it
elsewhere, set `GPUSAGE_HOME=/some/dir`. You can also override individual paths —
see [Configuration](#configuration).

---

## Installing on a shared server

Do this once, in the dedicated daemon account (any normal account the lab picks,
e.g. `gpusage`). Install the package into a venv **inside the checkout** (`venv/`
is git-ignored), so the code, the venv, and the data all sit together:

```sh
cd /path/to/this/checkout
python3 -m venv venv && source venv/bin/activate && pip install -e '.[nvml]'
```

**No internet on the server?** See [Offline install](#offline--air-gapped-install)
below, then come back here for the supervisor step.

Then pick a supervisor to keep the daemon running across crashes and reboots.

**Option A — systemd user service (recommended).** Install the unit that ships in
`packaging/gpusaged.user.service`, enable it, and turn on lingering so it starts at
boot without an interactive login:

```sh
mkdir -p ~/.config/systemd/user
cp packaging/gpusaged.user.service ~/.config/systemd/user/gpusaged.service
# edit WorkingDirectory + ExecStart in that file to your checkout's absolute path
systemctl --user daemon-reload && systemctl --user enable --now gpusaged.service && loginctl enable-linger "$USER"
```

systemd restarts the daemon automatically (`Restart=always`), so crash recovery is
near-instant. Manage it with the usual verbs (see [Running the daemon](#running-the-daemon-gpusaged)).

**Option B — cron (no systemd).** For hosts without a systemd user session:

```sh
bash /path/to/this/checkout/packaging/setup-boot.sh
```

`setup-boot.sh` adds two crontab lines — an `@reboot` line to start at boot, and a
`*/5` line that restarts it if it ever dies (a file lock makes double-starts
impossible, so this retry is safe). It also makes the account's home directory
traversable so others can read the database. Crash recovery latency is up to five
minutes (the retry interval) instead of near-instant.

Either way, the daemon runs unprivileged and stores its database in the checkout's
`var/` directory. Make sure that directory is readable by the other lab members
(e.g. the checkout lives on a shared path).

Every other lab member points their *interface* at the daemon's database — the
simplest way is an environment variable or a flag:

```sh
export GPUSAGE_DB=/path/to/shared/checkout/var/usage.db   # then just run: gpusage
# or, per-invocation:
gpusage --db /path/to/shared/checkout/var/usage.db report
```

---

## Offline / air-gapped install

`pip install -e '.[nvml]'` needs PyPI tog fetch dependencies (`textual`,
`nvidia-ml-py`, and their sub-deps). On a server with no internet, collect the
wheels elsewhere and install from that local folder — no network needed on the
server. The runtime deps are **pure-Python** (`py3-none-any`), so the connected
machine does **not** need to match the server's OS or CPU; any Python 3.10+ works
(gpusage supports Python 3.10 and newer).

**1. On an internet-connected machine** (from the checkout root):

```sh
bash packaging/fetch-wheels.sh          # downloads everything into ./wheelhouse
```

**2. Copy both the checkout and `wheelhouse/` to the offline server** (e.g. via
`scp`, USB, or your artifact store), keeping `wheelhouse/` next to the checkout.

**3. On the offline server** (from the checkout root):

```sh
bash packaging/offline-install.sh       # creates venv/, installs from wheelhouse/
source venv/bin/activate
```

That's equivalent to the manual command:

```sh
python3 -m venv venv
venv/bin/pip install --no-index --find-links=wheelhouse '.[nvml]'
```

`--no-index` forbids any PyPI access; `--find-links` resolves every dependency
(including the `setuptools`/`wheel` build backend) from the local wheels. After
this, continue with a supervisor (systemd/cron) exactly as above.

---

## Running the daemon (`gpusaged`)

The daemon samples every `sample_interval_s` (default 5 s) and commits each tick
as one transaction. It's crash-only: you can kill it at any moment and restart —
on startup it closes jobs left open by the outage and records a coverage gap, so
the history stays honest. A per-database lock guarantees only one runs at a time.

If you installed a supervisor above, it's already running and you can skip to
[Reading the data](#reading-the-data-gpusage). To run it by hand:

```sh
gpusaged run                    # the sampling loop (default subcommand)
gpusaged run --fake             # simulate GPUs — no hardware/NVML needed
gpusaged -v run                 # verbose (DEBUG) logging
nohup gpusaged run >/dev/null 2>&1 &   # detach; logs still go to the log file
```

Foreground runs stop cleanly on Ctrl-C / SIGTERM.

**Managing the systemd user service** (Option A):

```sh
systemctl --user status gpusaged         # is it running?
systemctl --user restart gpusaged        # restart
systemctl --user stop gpusaged           # stop (until next boot/enable)
systemctl --user disable --now gpusaged  # stop and remove from startup
journalctl --user -u gpusaged -f         # follow its logs
```

**Stopping the cron-started daemon** (Option B): remove the two lines with
`crontab -e`, then `pkill -f 'gpusaged run'`.

**What is stored, and for how long.** Every tick the daemon updates small
running totals — per user/GPU/hour and per job/GPU — that every report and view
is built from; those are kept forever and grow by kilobytes a day. The raw
per-tick samples are only a short-lived cache (the live view, the GPU charts,
`rebuild`) and are pruned continuously past `raw_retention_days` (default 1
day). A busy server's database therefore stays in the tens-to-hundreds of MB
instead of growing without bound.

**Housekeeping** happens nightly at `maintenance_hour_local` (default 03:00 local):
an integrity check runs, a dated gzip-compressed backup is written
(`var/backup/usage-YYYY-MM-DD.db.gz`, last 7 kept; raw samples are left out
because the totals already summarize them), and free pages are returned to the
filesystem. To restore one: stop the daemon, then
`gunzip -c var/backup/usage-<date>.db.gz > var/usage.db && rm -f var/usage.db-wal var/usage.db-shm`.

**Rebuilding** recomputes the rolled-up aggregates (and per-job totals) from raw
samples — rarely needed, e.g. after changing aggregation logic. It can only reach
back as far as the raw samples do (`raw_retention_days`); older hours are left
untouched. Stop the daemon first, since it needs the lock:

```sh
gpusaged rebuild --window 1w    # window: 1w, 4w, all, or YYYY-MM-DD..YYYY-MM-DD
```

### Upgrading an existing installation (storage migration)

Databases created before the compact storage format (schema v2) kept 30 days of
per-second raw samples plus seven full uncompressed backups — tens of GB on a
busy server. After pulling the new code, run the one-time migration **as the
daemon account**, from the checkout:

```sh
# 1. keep 1 day of raw samples (older configs copied from the example say 30)
sed -i 's/^raw_retention_days = .*/raw_retention_days = 1/' gpusage.toml
# 2. migrate: stops the daemon, converts the database, starts the daemon again
bash packaging/migrate.sh
```

Ask lab members to close any open `gpusage` windows first: a session started
before the upgrade keeps running the old code, which is slow against the new
format (anything started afterwards uses the new code). The script prints what
it will do and asks before touching anything. It then

1. deletes the old uncompressed daily backups (`var/backup/usage-*.db`),
2. writes **one** compressed copy of the current database
   (`var/backup/pre-v2-<date>.db.gz`) — delete it yourself once you are happy,
3. computes per-job totals from the raw samples still on disk, keeps only
   `raw_retention_days` of raw samples, and compacts the file.

Expect a few minutes and a coverage gap of that length for a multi-GB database.
Options: `--yes` (no prompt), `--keep-old-backups`, `--no-backup`. Jobs whose raw
samples were already pruned before the migration keep their start/end/command but
show `-` for GPU-h, GB-h, util and memory, as they already did.

If the daemon is simply restarted on the new code instead, it performs the same
database conversion by itself on startup — just without the pre-migration
backup and without deleting the old backups (the nightly rotation replaces them
within a week).

---

## Reading the data (`gpusage`)

`gpusage` never writes; it only reads the daemon's database. Run it with **no
subcommand** for the interactive dashboard, or with a subcommand for scriptable
output. Every invocation accepts `--db <path>` and `--config <path>`, and honors
the `$GPUSAGE_DB` / `$GPUSAGE_CONFIG` environment variables.

### Interactive dashboard (TUI)

```sh
gpusage                    # or: gpusage tui
gpusage --refresh 0.5      # repaint every 0.5s instead of the 1s default
```

Four live-refreshing views, switched with the number keys. The visible view
repaints every `tui_refresh_interval_s` (default 1s) — set it in the config file
or override it per-run with `--refresh <seconds>`. Only the visible view is
loaded and repainted, and tables update in place, so an open dashboard costs
about 1% of a CPU core:

| Key | Action |
|-----|--------|
| `1`–`4` | switch view: Dashboard / Jobs / Users / GPUs |
| `w` | cycle the time window (`1w → 2w → … → 12w → all`) |
| `s` | cycle the sort column (Users view) |
| `/` | filter jobs by substring or regex (Jobs view) |
| `r` | show only running jobs (Jobs view) |
| `e` | export the Users view as CSV |
| `?` | help overlay |
| `q` | quit |

### Text reports (CLI)

Three subcommands. All of them accept these common flags:

- `--window` / `-w` — time window (default `4w`); see [Time windows](#time-windows).
- `--format` / `-f` — `table` (default), `csv`, `json`, or `md`.
- `--include-system` — include system accounts (Xorg, etc.), hidden by default.

**`report`** — per-user leaderboard. Extra flag `--sort` / `-s` (one of `user`,
`gpu_hours` (default), `utilized`, `gb_hours`, `jobs`, `runtime`, `avg_util`,
`peak_util`, `efficiency`, `recent`):

```sh
gpusage report                              # last 4 weeks, on-screen table
gpusage report -w 12w -s utilized           # 12 weeks, sorted by work done
gpusage report -w all -f csv > usage.csv    # everything, as CSV
```

**`gpus`** — per-GPU occupancy and utilization summary:

```sh
gpusage gpus -w 1w -f json
```

**`jobs`** — individual job listing. Extra flags: `--user`/`-u`, `--gpu`/`-g`
(GPU index), `--running` or `--finished` (mutually exclusive; omit for all),
`--cmd` (regex on the command line), `--limit` (default 100):

```sh
gpusage jobs --user alice                   # one user's jobs
gpusage jobs --gpu 0 --running              # what's on GPU 0 right now
gpusage jobs --cmd 'python.*train'          # match the command line
```

### Time windows

Anywhere a window is accepted, pass either a preset — `1w`, `2w`, `3w`, `4w`,
`6w`, `8w`, `12w`, or `all` — or an inclusive date range like
`2026-06-01..2026-06-30`. Reports print the window's data **coverage** so you can
see how much of that period the daemon was actually up.

---

## Configuration

Config is optional; sensible defaults apply if there's no file. When present, it's
a TOML file searched in this order (first match wins): `--config <path>`, then
`$GPUSAGE_CONFIG`, then `<project>/gpusage.toml`. Nothing outside the project is
read. `$GPUSAGE_DB` overrides the database path last, whatever the source.

Copy `packaging/config.example.toml` to `<project>/gpusage.toml` to start. Common
keys (all optional):

```toml
# Relative paths resolve under the project directory; absolute paths are used as-is.
db_path = "var/usage.db"
sample_interval_s = 5.0        # how often the daemon samples
tui_refresh_interval_s = 1.0   # how often the TUI repaints (override: --refresh)
raw_retention_days = 1         # how long raw per-tick samples are kept (days, may be fractional)
maintenance_hour_local = 3     # nightly housekeeping hour
visibility = "open"            # "open" = world-readable; "restricted" = group-only
```

---

## Metrics

Every number is computed from past samples — nothing is live or predicted.

- **Residency GPU-hours** — wall-clock time a user's processes held a GPU context.
- **Utilized GPU-hours** — Σ (SM-utilization × Δt); the work actually done.
- **Allocation efficiency** — utilized ÷ residency.
- **GB-hours** — Σ (GPU memory used × Δt).
- Plus time-weighted average & peak utilization/memory, job counts, runtimes, and
  occupancy.

---

## Development

```sh
pip install -e '.[dev]'
pytest
```

The test suite uses a fake NVML backend, so no GPU is required to develop or run
the tests.
