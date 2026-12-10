"""Compute the shared unguided baseline for a problem folder, driven by `experiment.py`.

Reuses an existing matching baseline in `output`, or raises `BaselineMismatch`.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from common import (
    ATTEMPT_BIN,
    Pair,
    PrioritySlot,
    cli_flags,
    fan_out,
    load_pairs,
    measure_attempt,
    parse_size,
    problem_language,
)
from errors import BaselineMismatch
from schemes import UNGUIDED_SCHEMA


class ReplayArgs(BaseModel):
    """The arguments `baseline.py` and `guided_search.py` share: the problems, and the
    guide-replay budget and RSS cap every `attempt` process runs under."""

    # So a misspelled key in `experiment.py` fails instead of being dropped.
    model_config = ConfigDict(extra="forbid")

    # I/O
    path: Path = Field(
        description=(
            "Problem folder with `problems.json` and `problem_args.json` "
            "(both written by `generate_problems.py`)."
        )
    )

    # Guide-replay budget
    #
    # At least one must be given. Replay ends when the first configured budget
    # is exhausted; omitted budgets are effectively unlimited.
    max_iters: int | None = Field(
        default=None, gt=0, description=("Guide-replay iteration budget.")
    )

    max_nodes: int | None = Field(
        default=None, gt=0, description=("Guide-replay egraph-node budget.")
    )

    max_time: float | None = Field(
        default=None, gt=0, description=("Guide-replay wall-clock budget in seconds.")
    )

    max_rss: str = Field(
        default="4G",
        description=(
            "Cap each `attempt` process (and, in `guided_search.py`, each `sample` "
            "process) at this cgroup RSS limit, as a human size such as `4G`."
        ),
    )

    n_starts: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Only process the first N start terms in sorted order. All start terms are processed if omitted."
        ),
    )

    @property
    def max_rss_bytes(self) -> int:
        return parse_size(self.max_rss)

    @property
    def limits(self) -> dict[str, int | float | None]:
        """The configured guide-replay budgets."""
        return {
            "max_iters": self.max_iters,
            "max_nodes": self.max_nodes,
            "max_time": self.max_time,
        }

    def base_flags(self, language: str) -> list[str]:
        """Flags shared by every `attempt` process."""
        return cli_flags(language=language, **self.limits)

    def baseline_key(self) -> dict[str, int | float | None]:
        """Everything a baseline row depends on besides its pair.

        Two runs with the same key can share a baseline.
        """
        return {**self.limits, "max_rss": self.max_rss_bytes}


async def run_unguided_pair(
    args: ReplayArgs, base_flags: list[str], limit: PrioritySlot, pair: Pair
) -> dict[str, object]:
    """Run the unguided baseline for a single pair."""
    cmd = [
        str(ATTEMPT_BIN),
        *base_flags,
        *cli_flags(goal=pair.goal),
    ]
    attempt = await measure_attempt(
        cmd,
        what=f"unguided attempt for goal term {pair.goal!r}",
        max_rss_bytes=args.max_rss_bytes,
        limit=limit,
        stdin=pair.start.encode(),
    )
    summary = attempt.summary
    return {
        "start": pair.start,
        "goal": pair.goal,
        "unguided_success": summary["reached"],
        "unguided_stop_reason": summary["stop_reason"],
        "unguided_panic": summary["panic"],
        "unguided_final_live_heap": summary["final_live_heap"],
        "unguided_peak_live_heap": summary["peak_live_heap"],
        "unguided_peak_rss": attempt.peak_rss,
    }


def check_baseline(directory: Path, expected: Mapping[str, object], pairs: list[Pair]) -> None:
    """Verify `directory` has a finished baseline matching `expected` and covering `pairs`,
    or raise `BaselineMismatch`."""
    if not (directory / "config.json").is_file():
        raise BaselineMismatch(f"no finished baseline in {directory}")
    config = json.loads((directory / "config.json").read_text())
    stored = config["baseline_key"]
    if stored != expected:
        diff = {
            key: (stored.get(key), value)
            for key, value in expected.items()
            if stored.get(key) != value
        }
        raise BaselineMismatch(f"baseline in {directory} differs (stored, wanted): {diff}")

    rows = pl.read_parquet(directory / "unguided.parquet", columns=["start", "goal"])
    covered = set(rows.iter_rows())
    missing = sum((pair.start, pair.goal) not in covered for pair in pairs)
    if missing:
        raise BaselineMismatch(f"baseline in {directory} misses {missing} pair(s)")


async def compute_baseline(args: ReplayArgs, output: Path, limit: PrioritySlot) -> str:
    """Compute the baseline into `output` and return a one-line summary.

    Raises `BaselineMismatch` if `output` holds a baseline that does not fit.
    """
    pairs = load_pairs(args.path, args.n_starts)

    if (output / "config.json").is_file():
        check_baseline(output, args.baseline_key(), pairs)
        return f"Baseline in {output} already covers all {len(pairs)} pair(s)"

    base_flags = args.base_flags(problem_language(args.path))
    rows = await fan_out(
        lambda pair: run_unguided_pair(args, base_flags, limit, pair),
        pairs,
        "unguided",
        unit="pair",
    )

    output.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=UNGUIDED_SCHEMA).write_parquet(output / "unguided.parquet")
    # Written last, so a baseline killed halfway is not mistaken for a finished one.
    config = {**args.model_dump(), "baseline_key": args.baseline_key()}
    (output / "config.json").write_text(json.dumps(config, indent=2, default=str))

    reached = sum(bool(row["unguided_success"]) for row in rows)
    return f"Unguided reached {reached}/{len(rows)} pair(s). Wrote {output}"
