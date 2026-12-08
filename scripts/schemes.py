from typing import TypedDict

import polars as pl
from pydantic import TypeAdapter


class StartPayload(TypedDict):
    term: str
    draws: int


class SampleGuide(TypedDict):
    expr: str
    origins: list[int]


class SampleRecord(TypedDict):
    samples: list[SampleGuide]
    nodes: int
    classes: int
    iters: int
    time: float
    final_live_heap: int
    peak_live_heap: int
    stop_reason: str


class AttemptSummary(TypedDict):
    reached: bool
    panic: bool
    stop_reason: str
    iters: int | None
    nodes: int | None
    classes: int | None
    total_applied: int | None
    eqsat_time: float | None
    final_live_heap: int | None
    peak_live_heap: int | None


START_PAYLOAD_ADAPTER: TypeAdapter[StartPayload] = TypeAdapter(StartPayload)
SAMPLE_RECORDS_ADAPTER: TypeAdapter[list[SampleRecord]] = TypeAdapter(list[SampleRecord])
ATTEMPT_SUMMARY_ADAPTER: TypeAdapter[AttemptSummary] = TypeAdapter(AttemptSummary)


ATTEMPT_DTYPES = {
    "reached": pl.Boolean,
    "panic": pl.Boolean,
    "stop_reason": pl.String,
    "iters": pl.Int64,
    "nodes": pl.Int64,
    "classes": pl.Int64,
    "total_applied": pl.Int64,
    "eqsat_time": pl.Float64,
    "final_live_heap": pl.Int64,
    "peak_live_heap": pl.Int64,
}


# out_of_memory baselines leave measurements None.
UNGUIDED_SCHEMA = {
    "start": pl.String,
    "goal": pl.String,
    "unguided_success": pl.Boolean,
    "unguided_stop_reason": pl.String,
    "unguided_panic": pl.Boolean,
    "unguided_final_live_heap": pl.Int64,
    "unguided_peak_live_heap": pl.Int64,
    "unguided_peak_rss": pl.Int64,
}


# One row per `attempt` process.
ATTEMPT_SCHEMA = {
    "start": pl.String,
    "goal": pl.String,
    "attempt": pl.Int64,
    # Sibling guides unioned in this attempt.
    "node_ids": pl.List(pl.Int64),
    "parent_id": pl.Int64,
    "depth": pl.Int64,
    "guide_s_exprs": pl.List(pl.String),
    "terminal": pl.Boolean,
    "started_at": pl.Float64,
    "wall_time": pl.Float64,
    **ATTEMPT_DTYPES,
    "peak_rss": pl.Int64,
}

# One row per `sample` used; a cached pool appears for every pair using it.
EXPANSION_SCHEMA = {
    "start": pl.String,
    "goal": pl.String,
    "node_id": pl.Int64,
    "depth": pl.Int64,
    "status": pl.String,
    "cached": pl.Boolean,
    "saturated": pl.Boolean,
    "drawn": pl.Int64,
    "pushed": pl.Int64,
    "started_at": pl.Float64,
    "wall_time": pl.Float64,
    "sample_tries": pl.Int64,
    "sample_killed_time": pl.Float64,
    "iters": pl.Int64,
    "nodes": pl.Int64,
    "classes": pl.Int64,
    "eqsat_time": pl.Float64,
    "final_live_heap": pl.Int64,
    "peak_live_heap": pl.Int64,
    "stop_reason": pl.String,
    "peak_rss": pl.Int64,
}

# Meta of a `sample` that never reported.
EMPTY_SAMPLE_META = dict.fromkeys(
    [
        "iters",
        "nodes",
        "classes",
        "eqsat_time",
        "final_live_heap",
        "peak_live_heap",
        "stop_reason",
        "peak_rss",
    ]
)

# One row per pair.
PAIR_SCHEMA = {
    "start": pl.String,
    "goal": pl.String,
    "guided_success": pl.Boolean,
    "search_stop_reason": pl.String,
    "success_attempt": pl.Int64,
    "success_depth": pl.Int64,
    "attempts_run": pl.Int64,
    "expansions_run": pl.Int64,
    "expansions_paid": pl.Int64,
    "saturated_expansions": pl.Int64,
    "root_saturated": pl.Boolean,
    "deepest_attempt": pl.Int64,
    "wall_time": pl.Float64,
    "guided_stop_reason": pl.String,
    "guided_panic": pl.Boolean,
    "setup_status": pl.String,
    "decisive_attempt_peak_rss": pl.Int64,
    "attempt_peak_rss_max": pl.Int64,
    "sample_peak_rss": pl.Int64,
    "guided_peak_rss": pl.Int64,
    "guided_peak_live_heap": pl.Int64,
}
