"""Generate memory-intensive start/goal problems via `start` -> `sample` -> `attempt`.

Keeps start terms with all `goals` proven at `min_rss` and writes `problems.json` and `problem_args.json`.
"""

import hashlib
import json
from pathlib import Path
from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from common import (
    ATTEMPT_BIN,
    SAMPLE_BIN,
    START_BIN,
    PrioritySlot,
    SamplePolicy,
    cli_flags,
    fan_out,
    log,
    parse_size,
    run_json_subprocess,
)
from errors import MemoryKilled, TimeoutKilled
from schemes import (
    ATTEMPT_SUMMARY_ADAPTER,
    SAMPLE_RECORDS_ADAPTER,
    START_PAYLOAD_ADAPTER,
    AttemptSummary,
)

# Seconds past `max_time` before a child (`start`, `sample`, or `attempt`) is killed.
TIMEOUT_GRACE = 5.0


class GenerateArgs(BaseModel):
    # So a misspelled key in `experiment.py` fails instead of being dropped.
    model_config = ConfigDict(extra="forbid")

    # I/O
    output: Path = Field(description="Output directory.")

    # Start terms
    starts: int = Field(gt=0, description="Number of start terms, spread uniformly over the sizes.")

    min_size: int = Field(gt=0, description="Smallest start-term size.")

    max_size: int = Field(gt=0, description="Largest start-term size (inclusive).")

    language: str = Field(min_length=1, description="Language.")

    seed: int = Field(description="Global seed; per-slot seeds are derived from it.")

    retry_limit: int = Field(
        default=10_000, gt=0, description="Samples draws per `start` process before it gives up."
    )

    # Goal Samples
    goals: int = Field(default=10, gt=0, description="Goal samples drawn per start term.")

    policy: SamplePolicy = Field(
        default=SamplePolicy.Count, description="Frontier draw policy used by `sample`."
    )

    # Eqsat limits, shared by all three stages
    max_iters: int = Field(default=16, gt=0, description="Maximum eqsat iterations.")

    max_nodes: int = Field(default=100_000, gt=0, description="Maximum eqsat egraph nodes.")

    max_time: float = Field(default=10.0, gt=0, description="Maximum eqsat wall-clock seconds.")

    max_memory: str | None = Field(
        default=None, description="Absolute live-heap ceiling (e.g. `4G`), unlimited if omitted."
    )

    # Acceptance
    min_rss: str = Field(
        default="0",
        description=(
            "Keep a (start, goal) pair only if the unguided `attempt` run's peak "
            "RSS reaches this (e.g. `3G`), so cheap problems are dropped."
        ),
    )

    max_rss: str | None = Field(
        default=None,
        description=(
            "Cap each child process (`start`, `sample`, `attempt`) at this cgroup RSS limit, "
            "as a human size."
        ),
    )

    start_retries: int = Field(
        default=10,
        ge=0,
        description=(
            "How often a killed `start` slot (RSS cap or timeout) is redrawn under a bumped seed."
        ),
    )

    @model_validator(mode="after")
    def validate_sizes(self) -> GenerateArgs:
        if self.min_size > self.max_size:
            raise ValueError(f"min_size ({self.min_size}) must be <= max_size ({self.max_size})")
        return self

    @model_validator(mode="after")
    def validate_memory(self) -> GenerateArgs:
        if (
            self.max_rss is not None
            and self.max_memory is not None
            and parse_size(self.max_rss) < parse_size(self.max_memory)
        ):
            raise ValueError(
                f"max_rss ({self.max_rss}) is below max_memory ({self.max_memory}); "
                "every run would be killed before its live-heap ceiling trips"
            )
        return self

    @property
    def max_rss_bytes(self) -> int | None:
        """`max_rss` in bytes, or `None` if uncapped."""
        return None if self.max_rss is None else parse_size(self.max_rss)

    @property
    def timeout(self) -> float:
        """Hard subprocess wall-clock timeout: `max_time` plus `TIMEOUT_GRACE`."""
        return self.max_time + TIMEOUT_GRACE

    @property
    def limits(self) -> dict[str, int | float | None]:
        """The eqsat limits shared by all three stages."""
        return {
            "max_iters": self.max_iters,
            "max_nodes": self.max_nodes,
            "max_time": self.max_time,
            "max_memory": None if self.max_memory is None else parse_size(self.max_memory),
        }


class StartRow(TypedDict):
    start: str
    start_size: int
    start_draws: int
    start_seed: int
    start_retry: int


class SampledRow(StartRow):
    goals: list[str]


class PairRow(StartRow):
    goal: str


class ProblemRow(PairRow, AttemptSummary):
    peak_rss: int


def derive_seed(*fields: int) -> int:
    """Stable 64-bit BLAKE2 seed, independent of scheduling."""
    h = hashlib.blake2b(digest_size=8, person=b"rise-seed-v1")
    for value in fields:
        h.update(int(value).to_bytes(16, "little", signed=True))
    return int.from_bytes(h.digest(), "little")


async def run_start(
    args: GenerateArgs, limit: PrioritySlot, flags: list[str], slot: tuple[int, int]
) -> StartRow | None:
    """Sample one validated start term for `slot` under `max_rss` and `timeout`.

    OOM and timeout kills retry with a bumped seed so the same fatal draw isn't
    replayed; the winning seed and retry count are recorded on the returned row.
    """
    size, index = slot
    for retry in range(args.start_retries + 1):
        fields = (args.seed, size, index) if retry == 0 else (args.seed, size, index, retry)
        seed = derive_seed(*fields)
        cmd = [
            str(START_BIN),
            *cli_flags(size=size, seed=seed, language=args.language, retry_limit=args.retry_limit),
            *flags,
        ]
        what = f"start for size {size} slot {index}"
        if retry:
            what += f" (reseed {retry})"
        try:
            measured = await run_json_subprocess(
                cmd,
                START_PAYLOAD_ADAPTER,
                what=what,
                limit=limit,
                max_rss_bytes=args.max_rss_bytes,
                timeout=args.timeout,
            )
        except (MemoryKilled, TimeoutKilled) as killed:
            log(f"WARNING: {killed!s}")
            continue
        except RuntimeError as e:
            log(f"WARNING: {e!s}")
            return None
        return {
            "start": measured.payload["term"],
            "start_size": size,
            "start_draws": measured.payload["draws"],
            "start_seed": seed,
            "start_retry": retry,
        }

    log(
        f"WARNING: start for size {size} slot {index}: killed by RSS cap or timeout, no reseeds left"
    )
    return None


async def run_samples(
    args: GenerateArgs, limit: PrioritySlot, flags: list[str], row: StartRow
) -> SampledRow | None:
    """Draw goal samples from one start term's novel frontier."""
    cmd = [
        str(SAMPLE_BIN),
        *cli_flags(
            language=args.language,
            start=row["start"],
            n_samples=args.goals,
            seed=args.seed,
            policy=args.policy,
            sample_region="frontier",
        ),
        *flags,
    ]
    try:
        measured = await run_json_subprocess(
            cmd,
            SAMPLE_RECORDS_ADAPTER,
            what=f"samples for start term {row['start']!r}",
            limit=limit,
            max_rss_bytes=args.max_rss_bytes,
            timeout=args.timeout,
        )
    except (MemoryKilled, TimeoutKilled) as killed:
        log(f"WARNING: {killed!s}")
        return None
    records = measured.payload
    if not records:
        log(f"WARNING: samples found nothing for start term {row['start']!r}")
        return None
    return {**row, "goals": [s["expr"] for s in records[0]["samples"]]}


async def run_attempt(
    args: GenerateArgs, limit: PrioritySlot, flags: list[str], pair: PairRow
) -> ProblemRow | None:
    """Measure what the unguided start->goal search actually costs."""
    cmd = [
        str(ATTEMPT_BIN),
        *cli_flags(language=args.language, goal=pair["goal"]),
        *flags,
    ]
    try:
        measured = await run_json_subprocess(
            cmd,
            ATTEMPT_SUMMARY_ADAPTER,
            what=f"attempt for goal {pair['goal']!r}",
            limit=limit,
            max_rss_bytes=args.max_rss_bytes,
            timeout=args.timeout,
            stdin=pair["start"].encode(),
        )
    except (MemoryKilled, TimeoutKilled) as killed:
        log(f"WARNING: {killed!s}")
        return None
    return {**pair, **measured.payload, "peak_rss": measured.peak_rss}


async def generate(args: GenerateArgs, limit: PrioritySlot) -> str:
    """Generate the problems into `output` and return a one-line summary."""
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    limits = args.limits
    flags = cli_flags(**limits)
    min_rss = parse_size(args.min_rss)

    sizes = range(args.min_size, args.max_size + 1)
    base, remainder = divmod(args.starts, len(sizes))
    slots = [
        (size, index) for i, size in enumerate(sizes) for index in range(base + int(i < remainder))
    ]
    log(f"Generating {len(slots)} start term(s) -> {out}")
    starts = await fan_out(lambda slot: run_start(args, limit, flags, slot), slots, "starts")
    # A kept slot's `start_retry` is how many kills it was redrawn past; the
    # slots that came back with nothing were killed past their last reseed (or
    # failed outright, which warns for itself above). Silent when the cap cost
    # nothing.
    reseeded = sum(s["start_retry"] > 0 for s in starts)
    empty = len(slots) - len(starts)
    if reseeded or empty:
        log(
            f"Start caps (max_rss={args.max_rss}, timeout={args.timeout:g}s): "
            f"{reseeded}/{len(starts)} kept slot(s) needed a reseed, "
            f"{empty} slot(s) produced nothing"
        )

    # Distinct terms only; two slots of one size can sample the same term.
    unique: dict[str, StartRow] = {}
    for s in starts:
        unique.setdefault(s["start"], s)
    starts = list(unique.values())

    enriched = await fan_out(lambda s: run_samples(args, limit, flags, s), starts, "samples")
    pairs: list[PairRow] = [
        {
            "start": row["start"],
            "start_size": row["start_size"],
            "start_draws": row["start_draws"],
            "start_seed": row["start_seed"],
            "start_retry": row["start_retry"],
            "goal": goal,
        }
        for row in enriched
        for goal in row["goals"]
    ]

    measured = await fan_out(lambda p: run_attempt(args, limit, flags, p), pairs, "attempt")
    dropped_killed = len(pairs) - len(measured)
    heavy = [row for row in measured if row["peak_rss"] >= min_rss]
    proven = [row for row in heavy if row["reached"]]
    dropped_unreached = len(heavy) - len(proven)

    # Keep only complete start terms so `n_starts` always yields `n_starts * goals` pairs.
    by_start: dict[str, list[ProblemRow]] = {}
    for row in proven:
        by_start.setdefault(row["start"], []).append(row)
    problems = [row for rows in by_start.values() if len(rows) == args.goals for row in rows]
    dropped_partial = len(proven) - len(problems)

    (out / "problems.json").write_text(json.dumps(problems, indent=2))
    (out / "problem_args.json").write_text(
        json.dumps(
            {
                "language": args.language,
                **limits,
                "driver_args": args.model_dump(),
            },
            indent=2,
            default=str,
        )
    )

    kept_starts = len(problems) // args.goals
    return (
        f"Kept {len(problems)}/{len(pairs)} proven pair(s) across {kept_starts}/{len(starts)} "
        f"start term(s) at peak RSS >= {min_rss} bytes "
        f"({dropped_killed} killed, {dropped_unreached} unreached, {dropped_partial} partial-start dropped) "
        f"-> {out / 'problems.json'}"
    )
