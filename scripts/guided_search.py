"""Guided search over `problems.json` pairs, driven by `experiment.py`.

Explores a tree of guide chains per pair under `max_rss`; OOM-killed `sample`
calls retry with fewer iterations, while other failures are recorded.
"""

import asyncio
import itertools
import json
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal

import polars as pl
from pydantic import Field, model_validator

from baseline import check_baseline
from common import (
    ATTEMPT_BIN,
    SAMPLE_BIN,
    Measured,
    Pair,
    PrioritySlot,
    SamplePolicy,
    cli_flags,
    fan_out,
    load_pairs,
    log,
    measure_attempt,
    problem_language,
    run_json_subprocess,
)
from errors import ArgTooLong, BinaryPanicked, MemoryKilled, TimeoutKilled
from replay_args import ReplayArgs
from schemes import (
    ATTEMPT_SCHEMA,
    EMPTY_SAMPLE_META,
    EXPANSION_SCHEMA,
    PAIR_SCHEMA,
    SAMPLE_RECORDS_ADAPTER,
    SampleRecord,
)

# egg's `StopReason::Saturated` via `{:?}`
SATURATED = "Saturated"

# Attempt stop reasons whose node is never expanded.
DEAD_ENDS = (SATURATED, "arg_too_long")

# Seconds past `max_pair_time` before a child is killed.
TIMEOUT_GRACE = 5.0

# Written by `report_results`.
RESULT_FILES = (
    "attempts.parquet",
    "attempts.json",
    "expansions.parquet",
    "pairs.parquet",
    "pools.json",
)


class SearchPolicy(StrEnum):
    DFS = "dfs"
    BFS = "bfs"

    @property
    def frontier(self) -> type[SearchFrontier]:
        return DfsFrontier if self is SearchPolicy.DFS else BfsFrontier


class BackoffPolicy(StrEnum):
    """How `run_capped` steps down the iterations of a killed `sample`."""

    # 1, 2, 4, ... fewer until a try fits, then bisect
    GALLOP = "gallop"
    # 1, 2, 3, ... fewer until a try fits
    LINEAR = "linear"


class SampleRegion(StrEnum):
    """Which part of the guide e-graph `sample` draws from."""

    WHOLE = "whole"
    FRONTIER = "frontier"
    MIXED = "mixed"
    COMBINED = "combined"


class SearchArgs(ReplayArgs):
    """`ReplayArgs` plus the flags of the search itself."""

    output: Path = Field(
        description="Run folder for `attempts.parquet`/`attempts.json`, created if missing."
    )

    baseline: Path = Field(
        description="Baseline folder from `baseline.py`, matching this run's budget and pairs."
    )

    # Search budget
    max_pair_time: float | None = Field(
        default=None,
        gt=0,
        description=("Budget for one pair's search (wall time of its `sample`/`attempt`)"),
    )

    max_attempts: int | None = Field(
        default=None, gt=0, description=("Cap on `attempt` processes per pair.")
    )

    max_attempt_time: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Hard timeout of one `attempt` process, so fruitless attempts don't use up `max_pair_time`."
        ),
    )

    # Search policy
    search_policy: SearchPolicy = Field(
        default=SearchPolicy.DFS, description=("DFS vs. BFS of the space")
    )

    guides_per_attempt: int = Field(
        default=1, gt=0, description=("Sibling guides unioned per eqsat.")
    )

    tree_width: int = Field(
        default=5,
        gt=0,
        description=(
            "Attempt batches per expanded node; each expansion draws "
            "`tree_width * guides_per_attempt` guides."
        ),
    )

    sampling_retries: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Retries of a `sample` killed at `max_rss`, with fewer productive iterations "
            "(see `sampling_backoff`). 0 disables, unlimited if omitted."
        ),
    )

    sampling_backoff: BackoffPolicy = Field(
        default=BackoffPolicy.GALLOP,
        description="How `sampling_retries` step down the iterations (see `run_capped`).",
    )

    sample_policy: SamplePolicy = Field(
        default=SamplePolicy.Count, description="pool sampling policy."
    )

    sample_region: SampleRegion = Field(
        default=SampleRegion.WHOLE,
        description=(
            "Which part of the guide e-graph to sample: `whole`, `frontier`, "
            "`mixed` (50/50 whole and frontier interleaved per guide), or "
            "`combined` (50/50 pure whole and pure frontier batches alternated)."
        ),
    )

    full_union: bool = Field(
        default=True, description="Use the full-union add for the attempt egraph."
    )

    seed: int = Field(default=0, description="RNG seed used in Python and Rust.")

    @model_validator(mode="after")
    def validate_search_budget(self) -> SearchArgs:
        if self.max_pair_time is None and self.max_attempts is None:
            raise ValueError("give at least one of max_pair_time and max_attempts")
        if (
            self.sample_region is SampleRegion.MIXED
            and (self.tree_width * self.guides_per_attempt) % 2 != 0
        ):
            raise ValueError("mixed sample_region requires an even tree_width * guides_per_attempt")
        if self.sample_region is SampleRegion.COMBINED and self.tree_width % 2 != 0:
            raise ValueError("combined sample_region requires an even tree_width")
        return self

    @property
    def timeout(self) -> float | None:
        """Hard timeout of one `sample` draw, summed over its `run_capped` tries."""
        return None if self.max_pair_time is None else self.max_pair_time + TIMEOUT_GRACE

    def sample_flags(self, language: str) -> list[str]:
        """Flags shared by every `sample` process."""
        return cli_flags(
            language=language,
            seed=self.seed,
            policy=self.sample_policy,
            sample_region=self.sample_region,
        )


@dataclass(frozen=True)
class Guide:
    """An extracted expression paired with its per-node parent e-class origins."""

    expr: str
    origins: tuple[int, ...]

    def to_json(self) -> dict[str, str | list[int]]:
        return {"expr": self.expr, "origins": list(self.origins)}


@dataclass(frozen=True)
class SearchNode:
    """Node in the search tree (`guide` is None at root; `s_expr` is the plain
    term to sample from; `terminal` marks a node from a saturated egraph)."""

    node_id: int
    parent_id: int | None
    depth: int
    guide: Guide | None
    s_expr: str
    terminal: bool = False


@dataclass
class Tries:
    """The `sample` processes one `run_capped` call started, and the wall time
    of those killed at the RSS cap."""

    count: int = 0
    killed_time: float = 0.0


@dataclass(frozen=True)
class Expansion:
    """A `sample` process's pool and cost."""

    children: tuple[Guide, ...]
    status: Literal[
        "ok",
        "empty_pool",
        "no_novel_terms",
        "out_of_memory",
        "binary_panic",
        "budget_exhausted",
        "arg_too_long",
    ]
    meta: dict[str, object]
    wall_time: float
    tries: Tries = field(default_factory=Tries)

    @property
    def saturated(self) -> bool:
        return self.meta.get("stop_reason") == SATURATED


@dataclass
class Budget:
    """A pair's stop conditions. Pools drawn by other pairs are counted as if they had to be sampled."""

    max_time: float | None
    max_attempts: int | None
    spent: float = 0.0

    def charge(self, seconds: float) -> None:
        self.spent += seconds

    def expired(self) -> bool:
        return self.max_time is not None and self.spent >= self.max_time

    def deadline(self) -> float | None:
        """Timeout of the next child: time left plus `TIMEOUT_GRACE`."""
        return None if self.max_time is None else self.max_time - self.spent + TIMEOUT_GRACE


@dataclass
class PairTrace:
    """Everything one pair's search did."""

    pair: Pair
    attempts: list[dict] = field(default_factory=list)
    expansions: list[dict] = field(default_factory=list)
    drawn: set[str] = field(default_factory=set)
    stop_reason: str = "unstarted"

    @property
    def root_status(self) -> str:
        """Status of the root expansion."""
        return self.expansions[0]["status"] if self.expansions else "unstarted"


# --------
# Sampling
# --------


async def run_capped(
    args: SearchArgs, limit: PrioritySlot, cmd: list[str], what: str, tries: Tries
) -> tuple[Measured[list[SampleRecord]] | None, float]:
    """Run `sample` under `max_rss`, stepping down and bisecting productive iterations on OOM.

    All tries share `args.timeout` and increment `tries`. Returns `(measured, total_wall_time)`
    (or `None` if every try OOMs); timeouts after a fit return that fit.
    """

    async def attempt(max_iters: int | None, spent: float) -> Measured[list[SampleRecord]]:
        """One try with what is left of `timeout` after `spent` seconds."""
        left = None
        if args.timeout is not None:
            left = args.timeout - spent
            if left <= 0:
                raise TimeoutKilled(what, args.timeout, spent)
        tries.count += 1
        try:
            return await run_json_subprocess(
                [*cmd, *cli_flags(max_iters=max_iters)],
                SAMPLE_RECORDS_ADAPTER,
                what=what,
                max_rss_bytes=args.max_rss_bytes,
                limit=limit,
                timeout=left,
            )
        except (BinaryPanicked, TimeoutKilled) as failed:
            failed.wall_time += spent
            raise

    # First try, recording the productive eqsat iterations
    try:
        measured = await attempt(args.max_iters, 0.0)
        return measured, measured.wall_time
    except MemoryKilled as killed:
        wall_time = killed.wall_time
        tries.killed_time += killed.wall_time
        candidates = killed.productive_iters

    retries = itertools.count() if args.sampling_retries is None else range(args.sampling_retries)
    # Indices into `candidates`: `fail` was killed (`len` stands for the
    # unbounded first try), `ok` fit, with `best` its result.
    fail, ok, best = len(candidates), None, None
    step = 1
    for _ in retries:
        if ok is None:
            # Step down from the end until a try fits.
            if fail == 0:
                break
            i = max(len(candidates) - step, 0)
            step = step * 2 if args.sampling_backoff is BackoffPolicy.GALLOP else step + 1
        else:
            # Bisect between the largest fit and the smallest kill.
            if fail - ok <= 1:
                break
            i = (ok + fail) // 2
        try:
            measured = await attempt(candidates[i], wall_time)
        except MemoryKilled as killed:
            wall_time += killed.wall_time
            tries.killed_time += killed.wall_time
            fail = i
            continue
        except TimeoutKilled as timed_out:
            # Out of time while refining: keep the fit we already have.
            if best is None:
                raise
            return best, timed_out.wall_time
        wall_time += measured.wall_time
        ok, best = i, measured
    return best, wall_time


async def draw_expansion(
    args: SearchArgs, sample_flags: list[str], limit: PrioritySlot, s_expr: str
) -> Expansion:
    """Run one `sample` process from `s_expr`, under a whole pair's budget."""
    cmd = [
        str(SAMPLE_BIN),
        *sample_flags,
        *cli_flags(
            **{**args.limits, "max_iters": None},
            start=s_expr,
            n_samples=args.tree_width * args.guides_per_attempt,
            print_success_iters=True,
        ),
    ]

    tries = Tries()
    try:
        measured, wall_time = await run_capped(
            args, limit, cmd, f"sample for term {s_expr!r}", tries
        )
    except ArgTooLong as too_long:
        log(f"WARNING: {too_long}")
        return Expansion((), "arg_too_long", dict(EMPTY_SAMPLE_META), 0.0)
    except BinaryPanicked as panicked:
        log(panicked.warning_message)
        return Expansion((), "binary_panic", dict(EMPTY_SAMPLE_META), panicked.wall_time, tries)
    except TimeoutKilled as timed_out:
        log(f"WARNING: {timed_out}")
        return Expansion(
            (), "budget_exhausted", dict(EMPTY_SAMPLE_META), timed_out.wall_time, tries
        )

    # Every try was killed at the cap.
    if measured is None:
        return Expansion((), "out_of_memory", dict(EMPTY_SAMPLE_META), wall_time, tries)

    if debug_lines := [line for line in measured.stderr.splitlines() if line.startswith("DEBUG:")]:
        log(f"DEBUG[{s_expr}]:\n" + "\n".join(debug_lines))

    # Empty payload: construction failed.
    if not measured.payload:
        meta = {**EMPTY_SAMPLE_META, "peak_rss": measured.peak_rss}
        return Expansion((), "no_novel_terms", meta, wall_time, tries)

    record = measured.payload[0]
    children = tuple(Guide(s["expr"], tuple(s["origins"])) for s in record["samples"])
    meta = {
        "iters": record["iters"],
        "nodes": record["nodes"],
        "classes": record["classes"],
        "eqsat_time": record["time"],
        "final_live_heap": record["final_live_heap"],
        "peak_live_heap": record["peak_live_heap"],
        "stop_reason": record["stop_reason"],
        "peak_rss": measured.peak_rss,
    }
    return Expansion(children, "ok" if children else "empty_pool", meta, wall_time, tries)


class SamplePools:
    """Lazy cache of `sample` tasks keyed by start term, scoped to a shared `TaskGroup`."""

    def __init__(
        self,
        args: SearchArgs,
        sample_flags: list[str],
        limit: PrioritySlot,
        group: asyncio.TaskGroup,
    ) -> None:
        self.args = args
        self.sample_flags = sample_flags
        self.limit = limit
        self.group = group
        self.tasks: dict[str, asyncio.Task[Expansion]] = {}

    def __len__(self) -> int:
        return len(self.tasks)

    async def draw(self, s_expr: str) -> Expansion:
        """Return `s_expr`'s pool, starting a shared draw under a full pair budget if needed.

        Each awaiting pair trims the result to its own deadline in `SearchFrontier._expand`.
        """
        # No `await` before the task finishes, so no race
        if s_expr not in self.tasks:
            self.tasks[s_expr] = self.group.create_task(
                draw_expansion(self.args, self.sample_flags, self.limit, s_expr)
            )
        return await self.tasks[s_expr]

    def drawn(self) -> dict[str, Expansion]:
        """Serialize finished draws for reporting."""
        return {
            s_expr: task.result()
            for s_expr, task in self.tasks.items()
            if task.done() and not task.cancelled() and task.exception() is None
        }


# ------
# Search
# ------


class SearchFrontier(ABC):
    """The work queue with the drawing logic once the queue runs empty.

    Children are attempted in batches of `guides_per_attempt` siblings in
    `sample` order. A trailing partial batch is dropped.
    """

    def __init__(
        self,
        guides_per_attempt: int,
        root: str,
        pools: SamplePools,
        trace: PairTrace,
        budget: Budget,
        *,
        alternate_halves: bool = False,
    ) -> None:
        self.guides_per_attempt = guides_per_attempt
        self.pools = pools
        self.trace = trace
        self.budget = budget
        self.alternate_halves = alternate_halves
        # The first `pop` draws the root's pool.
        self.root = SearchNode(node_id=0, parent_id=None, depth=0, guide=None, s_expr=root)
        self._ids = itertools.count(1)
        self._seen: set[Guide] = set()
        self._init_queue()

    @abstractmethod
    def _init_queue(self) -> None:
        """Initialize the frontier's backing queue(s) with `self.root`."""

    @abstractmethod
    def queue_expansion(self, batch: tuple[SearchNode, ...]) -> None:
        """Queue `batch`'s nodes for expansion."""

    @abstractmethod
    async def pop(self) -> tuple[SearchNode, ...] | None:
        """The next batch, or `None` once the frontier or budget ran out."""

    async def _expand(self, node: SearchNode) -> list[tuple[SearchNode, ...]]:
        """Draw `node`'s pool, record its cost, and return the unseen children batched.

        A saturated replay marks its children terminal, so the search attempts them
        but never samples past them.
        """
        started_at = self.budget.spent
        deadline = self.budget.deadline()
        cached = node.s_expr in self.trace.drawn
        self.trace.drawn.add(node.s_expr)
        expansion = await self.pools.draw(node.s_expr)
        # A pool this pair already drew cost it nothing but the lookup.
        wall_time = 0.0 if cached else expansion.wall_time
        # A draw that outran this pair's deadline would have been killed there;
        # its tries stay those the shared draw ran.
        if deadline is not None and wall_time > deadline:
            wall_time = deadline
            expansion = Expansion(
                (), "budget_exhausted", dict(EMPTY_SAMPLE_META), wall_time, expansion.tries
            )
        self.budget.charge(wall_time)

        k = self.guides_per_attempt

        def batch_guides(guides: tuple[Guide, ...]) -> list[tuple[SearchNode, ...]]:
            children = []
            for guide in guides:
                if guide in self._seen:
                    continue
                self._seen.add(guide)
                children.append(
                    SearchNode(
                        next(self._ids),
                        node.node_id,
                        node.depth + 1,
                        guide,
                        guide.expr,
                        terminal=expansion.saturated,
                    )
                )
            return [tuple(children[i : i + k]) for i in range(0, len(children) - k + 1, k)]

        if self.alternate_halves:
            half = len(expansion.children) // 2
            whole_batches = batch_guides(expansion.children[:half])
            frontier_batches = batch_guides(expansion.children[half:])
            batches = [
                batch
                for pair in itertools.zip_longest(whole_batches, frontier_batches)
                for batch in pair
                if batch is not None
            ]
        else:
            batches = batch_guides(expansion.children)

        self.trace.expansions.append(
            {
                "start": self.trace.pair.start,
                "goal": self.trace.pair.goal,
                "node_id": node.node_id,
                "depth": node.depth,
                "status": expansion.status,
                "cached": cached,
                "saturated": expansion.saturated,
                "drawn": len(expansion.children),
                "pushed": len(batches) * k,
                "started_at": started_at,
                "wall_time": wall_time,
                "sample_tries": expansion.tries.count,
                "sample_killed_time": expansion.tries.killed_time,
                **expansion.meta,
            }
        )
        return batches


class DfsFrontier(SearchFrontier):
    """Follows one chain down before trying its siblings.

    The stack holds undrawn nodes and ready batches; a node is drawn only once
    it reaches the top, and its batches replace it.
    """

    _stack: deque[SearchNode | tuple[SearchNode, ...]]

    def _init_queue(self) -> None:
        self._stack = deque([self.root])

    def queue_expansion(self, batch: tuple[SearchNode, ...]) -> None:
        # Reversed, so the first sibling ends up on top.
        self._stack.extend(reversed(batch))

    async def pop(self) -> tuple[SearchNode, ...] | None:
        while self._stack and not self.budget.expired():
            top = self._stack.pop()
            if isinstance(top, tuple):
                return top
            # Loop again, so a draw that used up the budget hands out nothing.
            self._stack.extend(reversed(await self._expand(top)))
        return None


class BfsFrontier(SearchFrontier):
    """Exhausts a depth before descending; draws only when no batch is ready."""

    _to_expand: deque[SearchNode]
    _ready: deque[tuple[SearchNode, ...]]

    def _init_queue(self) -> None:
        # Nodes whose pool is still to be drawn.
        self._to_expand = deque([self.root])
        self._ready = deque()

    def queue_expansion(self, batch: tuple[SearchNode, ...]) -> None:
        self._to_expand.extend(batch)

    async def pop(self) -> tuple[SearchNode, ...] | None:
        while self._to_expand and not self._ready and not self.budget.expired():
            self._ready.extend(await self._expand(self._to_expand.popleft()))
        return self._ready.popleft() if self._ready else None


async def search_pair(
    args: SearchArgs, base_flags: list[str], limit: PrioritySlot, pools: SamplePools, pair: Pair
) -> PairTrace:
    """Run guided search for one pair, popping guide batches and queueing failed non-dead-ends."""
    budget = Budget(max_time=args.max_pair_time, max_attempts=args.max_attempts)
    trace = PairTrace(pair)
    frontier = args.search_policy.frontier(
        args.guides_per_attempt,
        pair.start,
        pools,
        trace,
        budget,
        alternate_halves=args.sample_region is SampleRegion.COMBINED,
    )

    while True:
        # Time is checked first, so a pair out of both budgets counts as `time_exhausted`.
        if budget.expired():
            trace.stop_reason = "time_exhausted"
            break
        if budget.max_attempts is not None and len(trace.attempts) >= budget.max_attempts:
            trace.stop_reason = "attempt_budget_exhausted"
            break
        batch = await frontier.pop()
        if batch is None:
            # Nodes were all terminal or dead ends, or the pools ran empty.
            trace.stop_reason = "time_exhausted" if budget.expired() else "frontier_exhausted"
            break

        assert all(node.guide is not None for node in batch), (
            "the root is a baseline, not an attempt"
        )
        first = batch[0]
        started_at = budget.spent
        cmd = [
            str(ATTEMPT_BIN),
            *base_flags,
            *cli_flags(
                goal=pair.goal,
                is_guide=True,
                full_union=args.full_union,
            ),
        ]
        # `max_attempt_time`, capped by the pair's deadline.
        deadline = budget.deadline()
        by_budget = deadline is not None and (
            args.max_attempt_time is None or deadline < args.max_attempt_time
        )
        # A killed or panicked attempt comes back as a failed one rather than an
        # exception, since the search simply moves on to the next node.
        attempt = await measure_attempt(
            cmd,
            what=f"attempt for goal {pair.goal!r}",
            max_rss_bytes=args.max_rss_bytes,
            limit=limit,
            timeout=deadline if by_budget else args.max_attempt_time,
            timeout_reason="budget_exhausted" if by_budget else "timeout",
            stdin=json.dumps(
                [node.guide.to_json() for node in batch if node.guide is not None],
                separators=(",", ":"),
            ).encode(),
        )
        budget.charge(attempt.wall_time)
        trace.attempts.append(
            {
                "start": pair.start,
                "goal": pair.goal,
                # Count starts at 1
                "attempt": len(trace.attempts) + 1,
                "node_ids": [node.node_id for node in batch],
                "parent_id": first.parent_id,
                "depth": first.depth,
                "guide_s_exprs": [node.s_expr for node in batch],
                "terminal": first.terminal,
                "started_at": started_at,
                "wall_time": attempt.wall_time,
                "peak_rss": attempt.peak_rss,
                **attempt.summary,
            }
        )

        if attempt.summary["reached"]:
            trace.stop_reason = "reached"
            break

        # Terminal batches would just redraw their saturated parent's pool and
        # dead ends (saturated attempt, guides too long) can't get further.
        if attempt.summary["stop_reason"] not in DEAD_ENDS and not first.terminal:
            frontier.queue_expansion(batch)

    return trace


# ---------
# Reporting
# ---------


def summarize_pair(trace: PairTrace) -> dict[str, object]:
    """Collapse one search into a single guided-workflow row."""
    attempts = trace.attempts
    successes = [attempt for attempt in attempts if attempt["reached"]]

    # `decisive_attempt_peak_rss` is the one that reached the goal, or the last one tried if none did.
    # `attempt_peak_rss_max` is the max across every attempt run, which is the pair cost end to end.
    decisive = successes[0] if successes else (attempts[-1] if attempts else None)
    attempt_peak = decisive["peak_rss"] if decisive else None

    attempt_peaks = [attempt["peak_rss"] for attempt in attempts if attempt["peak_rss"] is not None]
    attempt_peak_max = max(attempt_peaks, default=None)

    expansion_peaks = [exp["peak_rss"] for exp in trace.expansions if exp["peak_rss"] is not None]
    sample_peak = max(expansion_peaks, default=None)

    rss_peaks = [peak for peak in (sample_peak, attempt_peak_max) if peak is not None]
    live_peaks = [
        peak
        for peak in (
            *(exp.get("peak_live_heap") for exp in trace.expansions),
            *(attempt.get("peak_live_heap") for attempt in attempts),
        )
        if peak is not None
    ]

    # A root pool with nothing usable is a setup failure.
    setup_status = trace.root_status
    if setup_status == "ok" and not trace.expansions[0]["pushed"]:
        setup_status = "empty_pool"

    return {
        "start": trace.pair.start,
        "goal": trace.pair.goal,
        "guided_success": bool(successes),
        "search_stop_reason": trace.stop_reason,
        "success_attempt": successes[0]["attempt"] if successes else None,
        "success_depth": successes[0]["depth"] if successes else None,
        "attempts_run": len(attempts),
        "expansions_run": len(trace.expansions),
        "expansions_paid": sum(not exp["cached"] for exp in trace.expansions),
        "saturated_expansions": sum(exp["saturated"] for exp in trace.expansions),
        # Guides from a saturated egraph are useless.
        "root_saturated": bool(trace.expansions and trace.expansions[0]["saturated"]),
        "deepest_attempt": max((attempt["depth"] for attempt in attempts), default=None),
        "wall_time": sum(exp["wall_time"] for exp in trace.expansions)
        + sum(attempt["wall_time"] for attempt in attempts),
        # The last attempt's reason when one ran, otherwise why none did.
        "guided_stop_reason": None
        if successes
        else (
            attempts[-1].get("stop_reason")
            if attempts
            else (setup_status if setup_status != "ok" else trace.stop_reason)
        ),
        "guided_panic": any(attempt["panic"] for attempt in attempts),
        "setup_status": setup_status,
        "decisive_attempt_peak_rss": attempt_peak,
        "attempt_peak_rss_max": attempt_peak_max,
        "sample_peak_rss": sample_peak,
        "guided_peak_rss": max(rss_peaks, default=None),
        "guided_peak_live_heap": max(live_peaks, default=None),
    }


def write_sample_pools(pools: SamplePools, out: Path) -> None:
    """Dump every pool the run drew, keyed by the term it was sampled from."""
    dumped = {
        s_expr: {
            "status": expansion.status,
            "samples": [guide.to_json() for guide in expansion.children],
            **expansion.meta,
        }
        for s_expr, expansion in pools.drawn().items()
    }
    (out / "pools.json").write_text(json.dumps(dumped))


def report_results(
    args: SearchArgs,
    traces: list[PairTrace],
    pools: SamplePools,
    elapsed: float,
) -> str:
    """Write attempt, expansion, and pair results, and return a one-line summary.

    The baseline stays in its own folder, which `config.json` names under `baseline`.
    """
    out = args.output

    attempt_rows = [row for trace in traces for row in trace.attempts]
    expansion_rows = [row for trace in traces for row in trace.expansions]

    attempts = pl.DataFrame(attempt_rows, schema=ATTEMPT_SCHEMA)
    attempts.write_parquet(out / "attempts.parquet")
    (out / "attempts.json").write_text(json.dumps(attempt_rows, indent=2))

    expansions = pl.DataFrame(expansion_rows, schema=EXPANSION_SCHEMA)
    expansions.write_parquet(out / "expansions.parquet")

    pairs = pl.DataFrame([summarize_pair(trace) for trace in traces], schema=PAIR_SCHEMA)
    pairs.write_parquet(out / "pairs.parquet")

    write_sample_pools(pools, out)

    reached_pairs = int(pairs["guided_success"].sum())
    total_pairs = len(pairs)
    reach_rate = reached_pairs / total_pairs if total_pairs else 0.0
    attempts_run = int(pairs["attempts_run"].sum())
    return (
        f"Reached {reached_pairs}/{total_pairs} start/goal pairs "
        f"(reach rate {reach_rate:.2f}) in {attempts_run} attempt(s), "
        f"{len(pools)} distinct sample pool(s) and {timedelta(seconds=round(elapsed))}. "
        f"Wrote {out / 'pairs.parquet'}"
    )


async def search(
    args: SearchArgs, limit: PrioritySlot, desc: str = "search", leave: bool = True
) -> str:
    """Run the whole search, write its results, and return their one-line summary.

    Raises `BaselineMismatch` before any work is spent if the baseline does not fit.
    """
    started = time.monotonic()
    language = problem_language(args.path)
    base_flags = args.base_flags(language)
    sample_flags = args.sample_flags(language)

    pairs = load_pairs(args.path, args.n_starts)
    check_baseline(args.baseline, args.baseline_key(), pairs)

    args.output.mkdir(parents=True, exist_ok=True)
    # Written first, so `experiment.py --rerun-aborted` can rerun a failed search.
    (args.output / "config.json").write_text(json.dumps(args.model_dump(), indent=2, default=str))

    log(f"Searching {len(pairs)} (start, goal) pair(s)")
    # Only the processes hold slots, so a pair waiting on another pair's pool holds none.
    # The pools run in this task group, so a failed pair cancels them too.
    async with asyncio.TaskGroup() as group:
        pools = SamplePools(args, sample_flags, limit, group)
        traces = await fan_out(
            lambda pair: search_pair(args, base_flags, limit, pools, pair),
            pairs,
            desc,
            unit="pair",
            leave=leave,
        )

    # Offload large parquet/JSON dumps so sibling runs' event loop doesn't stall.
    summary = await asyncio.to_thread(
        report_results, args, traces, pools, time.monotonic() - started
    )
    log(summary)
    return summary
