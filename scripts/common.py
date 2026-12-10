"""Shared helpers for the driver scripts: logging, size parsing, CLI flag
building, problem loading, the priority semaphore and `fan_out`,
subprocess-JSON plumbing, and running a single `attempt` process."""

import asyncio
import contextlib
import heapq
import itertools
import json
import sys
from collections import deque
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, TextIO

from pydantic import TypeAdapter
from tqdm import tqdm

from errors import (
    MAX_ARG_STRLEN,
    PANIC_RETURNCODE,
    ArgTooLong,
    BinaryPanicked,
    MemoryKilled,
    TimeoutKilled,
)
from schemes import ATTEMPT_SUMMARY_ADAPTER, AttemptSummary

# Release Rust binaries driven by the scripts.
START_BIN = Path("target/release/start")
SAMPLE_BIN = Path("target/release/sample")
ATTEMPT_BIN = Path("target/release/attempt")

# Seconds past a soft time budget before a child is killed.
TIMEOUT_GRACE = 5.0


# Where `log` writes: `RUN_LOG` captures a guided-search run's own logs; otherwise
# `log` prints to stderr and mirrors to `EXPERIMENT_LOG`.
RUN_LOG: ContextVar[TextIO | None] = ContextVar("RUN_LOG", default=None)
EXPERIMENT_LOG: ContextVar[TextIO | None] = ContextVar("EXPERIMENT_LOG", default=None)


@contextlib.contextmanager
def log_to(
    var: ContextVar[TextIO | None], path: Path, mode: Literal["w", "a"] = "w"
) -> Generator[None]:
    """Bind `var` to an open log file at `path` for the duration of the block."""
    with path.open(mode, buffering=1) as log_file:
        token = var.set(log_file)
        try:
            yield
        finally:
            var.reset(token)


def log(message: str) -> None:
    """Write `message` to `RUN_LOG` if set, otherwise to stderr and `EXPERIMENT_LOG`."""
    if (run_log := RUN_LOG.get()) is not None:
        run_log.write(f"{message}\n")
        return
    tqdm.write(message, file=sys.stderr)
    if (exp_log := EXPERIMENT_LOG.get()) is not None:
        exp_log.write(f"{message}\n")


def parse_size(s: str) -> int:
    """Parse a human byte size like `4G` into bytes."""
    s = s.strip().upper()
    mult = 1
    for suf, m in (("K", 1024), ("M", 1024**2), ("G", 1024**3), ("T", 1024**4)):
        if s.endswith(suf):
            mult = m
            s = s[:-1]
            break
    return int(float(s) * mult)


def cli_flags(**values: object) -> list[str]:
    """Turn `snake_case=value` pairs into the Rust binaries' `--kebab-case value` arguments.

    `True` becomes a bare `--flag`, and `False` and `None` are dropped.
    """
    flags = []

    for key, value in values.items():
        flag = key.replace("_", "-")
        if value is None or value is False:
            continue
        flags.append(f"--{flag}")
        if value is not True:
            flags.append(str(value))

    return flags


# TODO: the `smallest_novel`/`smallest_overall` policies are gone for now
class SamplePolicy(StrEnum):
    Count = "count"
    Uniform = "uniform"


@dataclass(frozen=True)
class Pair:
    """One start/goal problem."""

    start: str
    goal: str


def load_pairs(path: Path, n_starts: int | None = None) -> list[Pair]:
    """Load `problems.json`'s rows as start/goal pairs.

    Keeps the first `n_starts` start terms in sorted order, and all goals per
    start term in file order; all starts if `n_starts` is omitted.
    """
    rows = json.loads((path / "problems.json").read_text())
    goals: dict[str, list[str]] = {}
    for row in rows:
        goals.setdefault(row["start"], []).append(row["goal"])
    return [Pair(start, goal) for start in sorted(goals)[:n_starts] for goal in goals[start]]


def problem_language(path: Path) -> str:
    """The language the problems in `path` were generated in."""
    return str(json.loads((path / "problem_args.json").read_text())["language"])


class PrioritySemaphore:
    """A semaphore that hands a freed physical CPU core to the waiter of the
    lowest priority, first come first served among equals.
    """

    def __init__(self, cpus: Sequence[int], cgroup: Path) -> None:
        if not cpus:
            raise ValueError("cpus must be non-empty")
        self.cpus = tuple(cpus)
        self.cgroup = cgroup
        self._free = deque(self.cpus)
        # A cancelled waiter stays in the heap until `release` skips it.
        self._waiters: list[tuple[int, int, asyncio.Future[int]]] = []
        self._arrivals = 0

    def at(self, priority: int) -> PrioritySlot:
        """This semaphore as seen by the waiters of `priority`."""
        return PrioritySlot(self, priority)

    async def acquire(self, priority: int) -> int:
        # A free core means no one is waiting, since `release` only frees one then.
        if self._free:
            return self._free.popleft()
        waiter: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._arrivals += 1
        heapq.heappush(self._waiters, (priority, self._arrivals, waiter))
        try:
            return await waiter
        except asyncio.CancelledError:
            # Handed a core just before it was cancelled, so pass it on.
            if not waiter.cancelled():
                self.release(waiter.result())
            raise

    def release(self, cpu: int) -> None:
        while self._waiters:
            _, _, waiter = heapq.heappop(self._waiters)
            if not waiter.done():
                waiter.set_result(cpu)
                return
        self._free.append(cpu)


@dataclass(frozen=True)
class PrioritySlot:
    """One priority's view of a `PrioritySemaphore`, used like a semaphore."""

    semaphore: PrioritySemaphore
    priority: int

    @property
    def cgroup(self) -> Path:
        return self.semaphore.cgroup

    @contextlib.asynccontextmanager
    async def hold(self) -> AsyncGenerator[int]:
        cpu = await self.semaphore.acquire(self.priority)
        try:
            yield cpu
        finally:
            self.semaphore.release(cpu)


async def fan_out[T, R](
    fn: Callable[[T], Coroutine[object, None, R | None]],
    items: Sequence[T],
    desc: str,
    unit: str = "job",
    leave: bool = True,
) -> list[R]:
    """Run `fn` over all `items` at once, dropping the ones that returned None.

    Only the subprocesses are limited, through `run_json_subprocess`'s `limit`.
    Results come back in `items` order. Without `leave`, the bar is cleared once done.
    """
    with tqdm(
        total=len(items),
        desc=desc,
        unit=unit,
        bar_format="{l_bar}{bar:30}{r_bar}",
        dynamic_ncols=True,
        leave=leave,
    ) as bar:
        # A task group rather than `gather`, so the first failure cancels the
        # items still waiting for a slot instead of letting them start more
        # processes on the way down.
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(fn(item)) for item in items]
            for task in tasks:
                task.add_done_callback(lambda _: bar.update(1))

    return [result for task in tasks if (result := task.result()) is not None]


@dataclass(frozen=True)
class Measured[T]:
    payload: T
    peak_rss: int
    # Kernel-accounted cgroup CPU time (`cpu.stat` `usage_usec`), in seconds.
    wall_time: float
    stderr: str = ""


def check_arg_sizes(cmd: list[str], what: str) -> None:
    """Raise `ArgTooLong` if any entry of `cmd` would not fit through `exec`."""
    for i, arg in enumerate(cmd):
        size = len(arg.encode())
        if size >= MAX_ARG_STRLEN:
            flag = cmd[i - 1] if i > 0 and cmd[i - 1].startswith("--") else f"argv[{i}]"
            raise ArgTooLong(what, flag, size)


_CGROUP_IDS = itertools.count(1)


@contextlib.contextmanager
def _job_cgroup(root: Path, max_rss_bytes: int | None, cpu: int) -> Generator[Path]:
    """Create a per-child cgroup under delegated `root` for RSS cap and CPU pinning."""
    job_dir = root / f"job-{next(_CGROUP_IDS)}"
    job_dir.mkdir()
    try:
        if max_rss_bytes is not None:
            (job_dir / "memory.max").write_text(f"{max_rss_bytes}\n")
            if (swap := job_dir / "memory.swap.max").exists():
                swap.write_text("0\n")
            if (oom_group := job_dir / "memory.oom.group").exists():
                oom_group.write_text("1\n")
        if (cpuset := job_dir / "cpuset.cpus").exists():
            cpuset.write_text(f"{cpu}\n")
        yield job_dir
    finally:
        if (kill := job_dir / "cgroup.kill").exists():
            with contextlib.suppress(OSError):
                kill.write_text("1\n")
        with contextlib.suppress(OSError):
            job_dir.rmdir()


def _read_cgroup_stat(path: Path, key: str) -> int | None:
    """Read an integer value for `key` from a space-separated cgroup stat/events file."""
    for line in path.read_text().splitlines():
        k, _, val = line.partition(" ")
        if k == key:
            return int(val)
    return None


def _cgroup_cpu_time(job_dir: Path) -> float:
    """Kernel-accounted CPU time (`cpu.stat` `usage_usec`) for `job_dir`, in seconds."""
    stat_path = job_dir / "cpu.stat"
    if (usec := _read_cgroup_stat(stat_path, "usage_usec")) is None:
        raise RuntimeError(f"no usage_usec in {stat_path}")
    return usec / 1_000_000


def _cgroup_oom_killed(job_dir: Path) -> bool:
    """Whether the kernel's cgroup OOM killer killed a process in `job_dir`."""
    try:
        return (_read_cgroup_stat(job_dir / "memory.events", "oom_kill") or 0) > 0
    except OSError, ValueError:
        return False


async def run_json_subprocess[T](
    cmd: list[str],
    adapter: TypeAdapter[T],
    *,
    what: str,
    limit: PrioritySlot,
    max_rss_bytes: int | None = None,
    timeout: float | None = None,
    stdin: bytes | None = None,
) -> Measured[T]:
    """Run a JSON child pinned to a `limit` core in a per-job cgroup.

    Uses cgroup `cpu.stat` for `wall_time` and enforces `max_rss_bytes` and `timeout`.
    Raises `ArgTooLong`, `MemoryKilled`, `TimeoutKilled`, or `BinaryPanicked`.
    """
    check_arg_sizes(cmd, what)
    async with limit.hold() as cpu:
        with _job_cgroup(limit.cgroup, max_rss_bytes, cpu) as job_dir:
            # Move the spawned process into `cgroup.procs`, then exec the workload in place.
            proc = await asyncio.create_subprocess_exec(
                "/bin/sh",
                "-c",
                'echo $$ > "$1" && shift && exec "$@"',
                "_",
                str(job_dir / "cgroup.procs"),
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                async with asyncio.timeout(timeout):
                    out, err = await proc.communicate(stdin)
            except (asyncio.CancelledError, TimeoutError) as stopped:
                # Cancelling or timing out only unwinds the *read*, so the child has to be killed by hand.
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    # An already-cancelled caller is handed a second `CancelledError`
                    # The child watcher reaps the child either way.
                    with contextlib.suppress(asyncio.CancelledError):
                        await proc.wait()
                if isinstance(stopped, TimeoutError):
                    assert timeout is not None
                    raise TimeoutKilled(what, timeout, _cgroup_cpu_time(job_dir)) from None
                raise
            wall_time = _cgroup_cpu_time(job_dir)
            oom_killed = max_rss_bytes is not None and _cgroup_oom_killed(job_dir)

    stdout, stderr = out.decode(errors="replace"), err.decode(errors="replace")

    if oom_killed:
        raise MemoryKilled(what, stderr, wall_time)
    if proc.returncode == PANIC_RETURNCODE:
        raise BinaryPanicked(what, stderr, wall_time)
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed (code {proc.returncode}):\n{stderr}")
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"{what} returned non-JSON stdout: {e}\n"
            f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        ) from e
    return Measured(
        adapter.validate_python(envelope["payload"]),
        int(envelope["peak_rss"]),
        wall_time,
        stderr,
    )


@dataclass(frozen=True)
class AttemptResult:
    summary: AttemptSummary
    peak_rss: int | None
    wall_time: float


def failure_summary(stop_reason: str) -> AttemptSummary:
    """Return a failed `AttemptSummary` row with `None` fields for a non-reporting child."""
    return {
        "reached": False,
        "panic": stop_reason == "binary_panic",
        "stop_reason": stop_reason,
        "iters": None,
        "nodes": None,
        "classes": None,
        "total_applied": None,
        "eqsat_time": None,
        "final_live_heap": None,
        "peak_live_heap": None,
    }


async def measure_attempt(
    cmd: list[str],
    *,
    what: str,
    max_rss_bytes: int,
    limit: PrioritySlot,
    timeout: float | None = None,
    timeout_reason: str = "timeout",
    stdin: bytes | None = None,
) -> AttemptResult:
    """Run one `attempt`, converting OOM, timeout, panic, and arg-size errors into failure rows."""
    try:
        measured = await run_json_subprocess(
            cmd,
            ATTEMPT_SUMMARY_ADAPTER,
            what=what,
            max_rss_bytes=max_rss_bytes,
            limit=limit,
            timeout=timeout,
            stdin=stdin,
        )
    except ArgTooLong as too_long:
        log(f"WARNING: {too_long}")
        return AttemptResult(failure_summary("arg_too_long"), None, 0.0)
    except MemoryKilled as killed:
        return AttemptResult(failure_summary("out_of_memory"), None, killed.wall_time)
    except TimeoutKilled as timed_out:
        log(f"WARNING: {timed_out}")
        return AttemptResult(failure_summary(timeout_reason), None, timed_out.wall_time)
    except BinaryPanicked as panicked:
        log(panicked.warning_message)
        return AttemptResult(failure_summary("binary_panic"), None, panicked.wall_time)
    return AttemptResult(measured.payload, measured.peak_rss, measured.wall_time)
