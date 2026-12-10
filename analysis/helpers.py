"""Load and summarize guided peak-memory experiments against brute-force proof cost."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).parent.parent

BRUTE_COLUMN = "brute_peak_rss"

GUIDED_PEAK_SCOPES = {
    "guided attempt": "decisive_attempt_peak_rss",
    "guided workflow": "guided_peak_rss",
}

MEASURES = {
    "attempts": {"success_attempt": "first success", "attempts_run": "whole search"},
    "depth": {"success_depth": "first success", "deepest_attempt": "whole search"},
    "time": {"success_time": "first success", "search_time": "whole search"},
}
MEASURE_ORDER = ("first success", "whole search")

# Ordered: tuple position sets grouped-bar slots and legend order.
OUTCOME_ORDER = ("both", "guided only", "unguided only", "neither")
BRUTE_COST_OUTCOMES = ("guided failed", "guided proved")
PAIR_OUTCOMES = ("eventually proved", "never proved")
REGION_ORDER = ("whole", "frontier", "mixed", "combined")
REGION_OUTCOME_ORDER = ("both", "whole only", "frontier only", "neither")

POLICY = "search_policy"
REGION = "sample_region"
SEED = "seed"
# Grid cell of a run: seeds are pooled as replicates.
GROUP = (POLICY, REGION, "setting")


@dataclass(frozen=True)
class Run:
    directory: Path
    label: str
    config: dict
    search_policy: str
    sample_region: str
    setting: str
    short: str


@dataclass(frozen=True)
class Meta:
    policies: list[str]
    regions: list[str]
    settings: list[str]
    shorts: list[str]
    subtitle: list[str]
    pooled: str | None


def _run_dirs(base: Path, pattern: str) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(
        (path for path in base.iterdir() if path.is_dir() and pattern in path.name),
        key=lambda path: path.stat().st_mtime,
    )


def _problem_language(problems_dir: Path) -> str:
    """Language of the problem set in `problems_dir`, from its `problem_args.json`."""
    args_path = problems_dir / "problem_args.json"
    if not args_path.is_file():
        raise FileNotFoundError(f"Missing {args_path} to determine problem language")
    return str(json.loads(args_path.read_text())["language"])


def _settings(config: dict, language: str) -> dict[str, str]:
    """Display values of every setting a run can vary in (search_policy first, seed last)."""
    budget = {
        key: "∞" if config[key] is None else f"{config[key]:g}"
        for key in ("max_attempts", "max_pair_time", "max_attempt_time")
    }
    return {
        POLICY: config["search_policy"],
        REGION: config["sample_region"],
        "language": language,
        "tree_width": f"tree_width={config['tree_width']}",
        "sampling": config["sample_policy"],
        "backoff": f"backoff={config['sampling_backoff']}",
        "guides": f"guides={config['guides_per_attempt']}",
        "union": "full_union" if config["full_union"] else "simple_union",
        "attempts": f"attempts={budget['max_attempts']}",
        "time": f"time={budget['max_pair_time']}",
        "attempt_time": f"attempt_time={budget['max_attempt_time']}",
        SEED: f"seed={config['seed']}",
    }


def _matches(directory: Path, config: dict, where: Mapping[str, object]) -> bool:
    """Whether `config` matches every `where` value (list/tuple allows any entry)."""
    for key, allowed in where.items():
        if key not in config:
            raise KeyError(f"{directory.name}/config.json has no {key!r} to filter on")
        if config[key] not in (allowed if isinstance(allowed, (list, tuple)) else (allowed,)):
            return False
    return True


def _resolve_runs(
    patterns: Sequence[str], runs_dir: Path, language: str, where: Mapping[str, object]
) -> tuple[list[Run], list[str], list[str], list[str]]:
    """Resolve completed run folders under `runs_dir`, filtered by `where`."""
    directories = (
        _run_dirs(runs_dir, "")
        if not patterns
        else [matches[-1] for pattern in patterns if (matches := _run_dirs(runs_dir, pattern))]
    )
    if patterns and len(directories) != len(patterns):
        found = {path.name for path in directories}
        raise FileNotFoundError(f"Could not resolve all run patterns; found {sorted(found)}")

    complete = []
    incomplete_runs = []
    for directory in dict.fromkeys(directories):
        pairs = directory / "pairs.parquet"
        config_path = directory / "config.json"
        absent = [path.name for path in (pairs, config_path) if not path.is_file()]
        if absent:
            if patterns:
                print(f"{directory} is incomplete; missing final artifacts: {', '.join(absent)}")
            incomplete_runs.append(str(directory))
            continue
        config = json.loads(config_path.read_text())
        if _matches(directory, config, where):
            complete.append((directory, config))
    if not complete:
        raise FileNotFoundError(
            f"No completed guided-search runs in {runs_dir}"
            + (f" match {dict(where)}" if where else "")
        )
    complete.sort(key=lambda run: int(run[0].name.split("_")[0]))

    all_settings = [_settings(config, language) for _, config in complete]
    keys = list(all_settings[0])
    varying = [key for key in keys if len({s[key] for s in all_settings}) > 1]
    constant = [all_settings[0][key] for key in keys if key not in varying]
    columns = [key for key in varying if key not in (POLICY, REGION, SEED)]
    runs = []
    for (directory, config), settings in zip(complete, all_settings, strict=True):
        setting = " · ".join(settings[key] for key in columns) or "all runs"
        name = f"run_{directory.name.split('_')[0]}"
        short = f"{setting} · {settings[SEED]}" if SEED in varying else setting
        label = f"{name} · {settings[POLICY]} · {settings[REGION]}\n{short}"
        runs.append(
            Run(directory, label, config, settings[POLICY], settings[REGION], setting, short)
        )
    return runs, incomplete_runs, varying, constant


def _brute_baseline(problems_dir: Path) -> pl.DataFrame:
    """Per-pair brute-force proof cost from `problems_dir/problems.json`."""
    problems = problems_dir / "problems.json"
    if not problems.is_file():
        raise FileNotFoundError(f"Missing {problems}")
    frame = pl.DataFrame(json.loads(problems.read_text()))
    missing = {"start", "goal", "reached", "peak_rss"} - set(frame.columns)
    if missing:
        raise ValueError(f"{problems} is missing baseline fields: {sorted(missing)}")

    unreached = frame.filter(~pl.col("reached").fill_null(False)).height
    if unreached:
        raise ValueError(
            f"{problems} has {unreached} pairs that never reached the goal; "
            "the brute-force baseline is only defined for proven pairs"
        )
    keys = frame.select("start", "goal")
    if keys.unique().height != keys.height:
        raise ValueError(f"{problems} repeats start/goal pairs; the baseline join would fan out")

    return frame.select("start", "goal", pl.col("peak_rss").alias(BRUTE_COLUMN))


def _unguided_baseline(baseline_dir: Path, label: str) -> pl.DataFrame:
    """Per-pair unguided results from `baseline_dir/unguided.parquet`."""
    results = baseline_dir / "unguided.parquet"
    if not results.is_file():
        raise FileNotFoundError(f"Missing {results}")
    return pl.read_parquet(results).with_columns(pl.lit(label).alias("baseline"))


def _load_run_table(runs: Sequence[Run], filename: str) -> pl.DataFrame:
    """Concatenate a per-run parquet table tagged with `run`, `search_policy`, `sample_region`, and `setting`."""
    return pl.concat(
        pl.read_parquet(run.directory / filename).with_columns(
            pl.lit(run.directory.name).alias("run"),
            pl.lit(run.search_policy).alias(POLICY),
            pl.lit(run.sample_region).alias(REGION),
            pl.lit(run.setting).alias("setting"),
        )
        for run in runs
    )


def load_comparisons(
    patterns: Sequence[str],
    experiment: str,
    language: str,
    where: Mapping[str, object] | None = None,
) -> tuple[list[Run], list[str], pl.DataFrame, Meta]:
    """Load and stack selected runs under `data/<experiment>/<language>/guided_search`
    with unguided and brute-force baselines."""
    lang_dir = REPO_ROOT / "data" / experiment / language
    problems_dir = lang_dir / "problems"
    baseline_dir = lang_dir / "baseline"
    problem_lang = _problem_language(problems_dir)
    if problem_lang != language:
        raise ValueError(f"{problems_dir} holds {problem_lang!r} problems, expected {language!r}")
    runs, incomplete, varying, constant = _resolve_runs(
        patterns, lang_dir / "guided_search", language, where or {}
    )
    unguided = _unguided_baseline(baseline_dir, f"{experiment}/{language}")
    brute = _brute_baseline(problems_dir)
    frames = []
    for run in runs:
        frame = pl.read_parquet(run.directory / "pairs.parquet")
        frame = frame.join(unguided, on=["start", "goal"], how="left", validate="1:1")
        unmatched = frame.filter(pl.col("baseline").is_null()).height
        if unmatched:
            raise ValueError(
                f"{run.directory.name} has {unmatched} pairs absent from {baseline_dir}; "
                "the baseline changed after the run"
            )
        frame = frame.join(brute, on=["start", "goal"], how="left")
        unmatched = frame.filter(pl.col(BRUTE_COLUMN).is_null()).height
        if unmatched:
            raise ValueError(
                f"{run.directory.name} has {unmatched} pairs absent from {problems_dir}; "
                "the run and its problem set disagree"
            )
        frames.append(
            frame.with_columns(
                pl.lit(run.label).alias("run_label"),
                pl.lit(run.search_policy).alias(POLICY),
                pl.lit(run.sample_region).alias(REGION),
                pl.lit(run.setting).alias("setting"),
                pl.lit(run.config["seed"]).alias(SEED),
                pl.lit(run.short).alias("short"),
                pl.lit(run.directory.name).alias("run"),
                pl.concat_str(["start", "goal"], separator="│").alias("pair"),
                pl.when("guided_success").then("wall_time").alias("success_time"),
                pl.when(pl.col("attempts_run") > 0).then("wall_time").alias("search_time"),
            )
        )
    data = pl.concat(frames, how="diagonal_relaxed")
    seeds = ", ".join(dict.fromkeys(str(run.config["seed"]) for run in runs))
    settings = list(dict.fromkeys(run.setting for run in runs))
    cell_counts = data.group_by(GROUP).agg(
        pl.len().alias("tested"),
        pl.col("pair").n_unique().alias("unique"),
    )
    tested = _count_span(cell_counts["tested"])
    unique = _count_span(cell_counts["unique"])
    meta = Meta(
        policies=list(dict.fromkeys(run.search_policy for run in runs)),
        regions=list(dict.fromkeys(run.sample_region for run in runs)),
        settings=settings,
        # Group each setting's seeds together.
        shorts=list(
            dict.fromkeys(
                run.short for run in sorted(runs, key=lambda run: settings.index(run.setting))
            )
        ),
        subtitle=[
            s for s in (" · ".join(constant), f"{tested} goals tested ({unique} unique)") if s
        ],
        pooled=f"seeds {seeds} pooled" if SEED in varying else None,
    )
    return runs, incomplete, data, meta


def _count_span(series: pl.Series) -> str:
    """Single integer when all categories match, otherwise `min–max`."""
    values = series.to_list()
    lo, hi = int(min(values)), int(max(values))
    return str(lo) if lo == hi else f"{lo}–{hi}"


def _paired_outcome(a: str, b: str, labels: Sequence[str]) -> pl.Expr:
    """Classify two boolean columns into `(both, a only, b only, neither)`."""
    both, a_only, b_only, neither = labels
    return (
        pl.when(pl.col(a) & pl.col(b))
        .then(pl.lit(both))
        .when(pl.col(a))
        .then(pl.lit(a_only))
        .when(pl.col(b))
        .then(pl.lit(b_only))
        .otherwise(pl.lit(neither))
        .alias("outcome")
    )


def success_outcomes(frame: pl.DataFrame) -> pl.DataFrame:
    """Counts and shares for the four paired success outcomes."""
    return (
        frame.with_columns(_paired_outcome("guided_success", "unguided_success", OUTCOME_ORDER))
        .group_by(*GROUP, "outcome", maintain_order=True)
        .agg(pl.len().alias("count"))
        .with_columns((pl.col("count") / pl.col("count").sum().over(GROUP)).alias("share"))
    )


STOP_LABELS = {
    "unknown": "unknown",
    "NodeLimit": "node limit",
    "MemoryLimit": "memory limit",
    "TimeLimit": "time limit",
    "IterationLimit": "iteration limit",
    "Saturated": "saturated without goal",
    "out_of_memory": "out of memory",
    "binary_panic": "binary panic",
    "timeout": "hard timeout",
    "budget_exhausted": "pair time budget",
    "panic": "panic in eqsat",
    "arg_too_long": "guide too long for argv",
}


def _stop_category(reason: pl.Expr) -> pl.Expr:
    """Map egg stop strings (e.g. `TimeLimit(300.08)`) to display categories."""
    return (
        reason.fill_null("unknown")
        .str.extract(r"^(\w+)")
        .replace_strict(STOP_LABELS, default="other")
    )


SEARCH_LABELS = {
    "time_exhausted": "pair time budget",
    "attempt_budget_exhausted": "attempt budget",
    "frontier_exhausted": "frontier exhausted",
    "unstarted": "search never started",
}

SETUP_LABELS = {
    "out_of_memory": "out of memory",
    "no_novel_terms": "no novel terms",
    "empty_pool": "empty pool",
    "binary_panic": "binary panic",
    "timeout": "hard timeout",
    "budget_exhausted": "pair time budget",
    "arg_too_long": "start too long for argv",
}


def search_outcomes(frame: pl.DataFrame) -> pl.DataFrame:
    """Mutually exclusive search outcome per pair (setup failures take precedence)."""
    return (
        frame.select(
            *GROUP,
            pl.when(pl.col("setup_status") != "ok")
            .then("guide menu: " + pl.col("setup_status").replace(SETUP_LABELS))
            .otherwise(pl.col("search_stop_reason").replace(SEARCH_LABELS))
            .alias("outcome"),
        )
        .group_by(*GROUP, "outcome", maintain_order=True)
        .agg(pl.len().alias("count"))
        .with_columns((pl.col("count") / pl.col("count").sum().over(GROUP)).alias("share"))
    )


def attempt_failures(runs: Sequence[Run]) -> pl.DataFrame:
    """Failed attempts by stop reason, split by whether their pair was eventually proved."""
    reached = pl.col("reached").fill_null(False)
    return (
        _load_run_table(runs, "attempts.parquet")
        .with_columns(
            pl.when(reached.any().over("run", "start", "goal"))
            .then(pl.lit(PAIR_OUTCOMES[0]))
            .otherwise(pl.lit(PAIR_OUTCOMES[1]))
            .alias("pair_outcome"),
        )
        .filter(~reached)
        .group_by(
            *GROUP,
            "pair_outcome",
            _stop_category(pl.col("stop_reason")).alias("failure"),
            maintain_order=True,
        )
        .agg(pl.len().alias("count"))
        .with_columns(
            (pl.col("count") / pl.col("count").sum().over(*GROUP, "pair_outcome")).alias("share")
        )
    )


def guided_vs_brute(frame: pl.DataFrame, scope: str) -> pl.DataFrame:
    """Guided peak RSS against brute-force proof cost for successful pairs."""
    column = GUIDED_PEAK_SCOPES[scope]
    return frame.filter(pl.col("guided_success")).with_columns(
        pl.lit(scope).alias("guided_peak_scope"),
        (pl.col(column) / 2**20).alias("guided_peak_mib"),
        (pl.col(BRUTE_COLUMN) / 2**20).alias("brute_peak_mib"),
        (pl.col(column) / pl.col(BRUTE_COLUMN)).alias("peak_ratio"),
    )


def _brute_cost_by_outcome(frame: pl.DataFrame, bins: int = 14) -> pl.DataFrame:
    """Log-binned brute-force proof cost per grid cell, split by guided outcome."""
    data = frame.select(
        *GROUP,
        pl.when(pl.col("guided_success"))
        .then(pl.lit(BRUTE_COST_OUTCOMES[1]))
        .otherwise(pl.lit(BRUTE_COST_OUTCOMES[0]))
        .alias("outcome"),
        (pl.col(BRUTE_COLUMN) / 2**20).alias("brute_peak_mib"),
    )
    span = data.select(
        pl.col("brute_peak_mib").log10().min().alias("low"),
        pl.col("brute_peak_mib").log10().max().alias("high"),
    ).row(0, named=True)
    low = span["low"]
    width = (span["high"] - low) / bins
    usable = 0.86  # Leave a gap between adjacent log bins.
    slots = len(BRUTE_COST_OUTCOMES)
    slot = pl.col("outcome").replace_strict({name: i for i, name in enumerate(BRUTE_COST_OUTCOMES)})
    return (
        data.with_columns(
            ((pl.col("brute_peak_mib").log10() - low) / width)
            .floor()
            .clip(0, bins - 1)
            .cast(pl.Int32)
            .alias("bin")
        )
        .group_by(*GROUP, "outcome", "bin", maintain_order=True)
        .agg(pl.len().alias("count"))
        .with_columns(
            (10 ** (low + pl.col("bin") * width)).alias("bin_start_mib"),
            (10 ** (low + (pl.col("bin") + 1) * width)).alias("bin_end_mib"),
            (10 ** (low + (pl.col("bin") + usable * slot / slots) * width)).alias("slot_start_mib"),
            (10 ** (low + (pl.col("bin") + usable * (slot + 1) / slots) * width)).alias(
                "slot_end_mib"
            ),
            (pl.col("count") / pl.col("count").sum().over(*GROUP, "outcome")).alias("share"),
            pl.col("count").sum().over(*GROUP, "bin").alias("bucket_n"),
        )
        .with_columns((pl.col("count") / pl.col("bucket_n")).alias("bucket_share"))
    )


def peak_memory(
    frame: pl.DataFrame, scope: str = "guided workflow", bins: int = 14
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Guided-vs-brute peak RSS on proved pairs and brute-force cost buckets by outcome."""
    return guided_vs_brute(frame, scope), _brute_cost_by_outcome(frame, bins=bins)


def pairwise_solved(frame: pl.DataFrame) -> pl.DataFrame:
    """Per ordered run pair (excluding diagonal), solved-set differences and unions."""
    wide = frame.select("pair", "run_label", pl.col("guided_success").alias("solved")).pivot(
        on="run_label", index="pair", values="solved"
    )
    labels = frame["run_label"].unique(maintain_order=True).to_list()
    rows = []
    for a in labels:
        for b in labels:
            if a == b:
                continue
            rows.append(
                {
                    "row_run_label": a,
                    "col_run_label": b,
                    "n_shared": wide.height,
                    "only_row": int((wide[a] & ~wide[b]).sum()),
                    "only_col": int((~wide[a] & wide[b]).sum()),
                    "both": int((wide[a] & wide[b]).sum()),
                    "neither": int((~wide[a] & ~wide[b]).sum()),
                }
            )
    runs = frame.select("run_label", POLICY, REGION, "short").unique(
        "run_label", maintain_order=True
    )
    return (
        pl.DataFrame(rows)
        .with_columns(
            (pl.col("only_row") - pl.col("only_col")).alias("net"),
            (pl.col("n_shared") - pl.col("neither")).alias("combined"),
            (pl.col("only_row") / pl.col("n_shared")).alias("share_only_row"),
            ((pl.col("n_shared") - pl.col("neither")) / pl.col("n_shared")).alias("share_combined"),
        )
        .join(runs.select(pl.all().name.prefix("row_")), on="row_run_label", how="left")
        .join(runs.select(pl.all().name.prefix("col_")), on="col_run_label", how="left")
    )


def pow2_bucket_label(bucket: int) -> str:
    """Display range of a power-of-two bucket: 1, 2, 3–4, 5–8, …"""
    if bucket < 2:
        return str(bucket + 1)
    return f"{2 ** (bucket - 1) + 1}–{2**bucket}"


def _pow2_counts(frame: pl.DataFrame, value: str, group_cols: Sequence[str]) -> pl.DataFrame:
    """Count positive rows of `value` in power-of-two buckets (2^(k-1), 2^k]."""
    positive = frame.filter(pl.col(value) > 0)
    top = int(positive.select(pl.col(value).max()).item() or 1)
    # Exact ceil(log2 n) without float rounding.
    bucket = pl.sum_horizontal(pl.col(value) > 2**j for j in range(top.bit_length())).cast(pl.Int64)
    return (
        positive.group_by(*group_cols, bucket.alias("bucket"), maintain_order=True)
        .len("count")
        .with_columns(
            pl.col("bucket").map_elements(pow2_bucket_label, return_dtype=pl.String).alias("range")
        )
    )


def _ecdf(frame: pl.DataFrame, value: str) -> pl.DataFrame:
    """Step-ECDF coordinates per grid cell and measure, normalized by planned pairs."""
    group = (*GROUP, "measure")
    steps = (
        frame.filter(pl.col(value) > 0)
        .group_by(*group, pl.col(value).cast(pl.Float64).alias("value"))
        .agg(pl.len().alias("n"), pl.first("planned"))
        .sort(*group, "value")
        .with_columns(pl.col("n").cum_sum().over(group).alias("count"))
        .with_columns((pl.col("count") / pl.col("planned")).alias("share"))
        .select(*group, "value", "count", "share")
    )
    if steps.is_empty():
        return steps
    x_lo, x_hi = (
        float(v)
        for v in steps.select(
            pl.col("value").min().alias("lo"), pl.col("value").max().alias("hi")
        ).row(0)
    )
    bounds = steps.group_by(group).agg(
        pl.col("value").min().alias("first"),
        pl.col("value").max().alias("last"),
        pl.col("count").max(),
        pl.col("share").max(),
    )
    # Start series that begin after x_lo at 0, and extend plateaus to x_hi.
    starts = bounds.filter(pl.col("first") > x_lo).select(
        *group,
        pl.lit(x_lo).alias("value"),
        pl.lit(0, dtype=steps.schema["count"]).alias("count"),
        pl.lit(0.0).alias("share"),
    )
    ends = bounds.filter(pl.col("last") < x_hi).select(
        *group, pl.lit(x_hi).alias("value"), "count", "share"
    )
    # Draw `first success` after `whole search` so it stays visible where curves overlap.
    return pl.concat([starts, steps, ends]).sort(
        *GROUP, pl.col("measure") == MEASURE_ORDER[0], "value"
    )


def search_effort(frame: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Step-ECDFs per grid cell for attempts, depth, and wall time."""
    with_planned = frame.with_columns(pl.len().over(GROUP).alias("planned"))
    return {
        name: _ecdf(
            with_planned.unpivot(
                index=(*GROUP, "planned"),
                on=list(measures),
                variable_name="measure",
                value_name=name,
            ).with_columns(pl.col("measure").replace_strict(measures)),
            name,
        )
        for name, measures in MEASURES.items()
    }


def sampling_overhead(runs: Sequence[Run]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Non-cached `sample` retry buckets and share of wall time lost to RSS-killed tries."""
    expansions = _load_run_table(runs, "expansions.parquet").filter(~pl.col("cached"))
    tries = _pow2_counts(expansions, "sample_tries", GROUP)
    killed = (
        expansions.group_by(GROUP, maintain_order=True)
        .agg(
            pl.col("sample_killed_time").sum().alias("killed_time"),
            pl.col("wall_time").sum().alias("sample_time"),
            (pl.col("sample_tries") > 1).sum().alias("retried"),
            pl.len().alias("draws"),
        )
        .with_columns((pl.col("killed_time") / pl.col("sample_time")).alias("killed_share"))
    )
    return tries, killed


def success_summary(frame: pl.DataFrame) -> pl.DataFrame:
    """Compact success and median peak-ratio summary per grid cell."""
    summary = frame.group_by(GROUP, maintain_order=True).agg(
        pl.first("baseline"),
        pl.col("guided_success").sum().alias("guided_successes"),
        pl.len().alias("guided_n"),
        pl.col("guided_success").mean().alias("guided_success_rate"),
        pl.col("unguided_success").sum().alias("unguided_successes"),
        pl.len().alias("unguided_n"),
        pl.col("unguided_success").mean().alias("unguided_success_rate"),
    )
    for scope in GUIDED_PEAK_SCOPES:
        ratio = (
            guided_vs_brute(frame, scope)
            .group_by(GROUP)
            .agg(
                pl.col("peak_ratio")
                .median()
                .round(3)
                .alias(f"median_{scope.split()[-1]}_peak_ratio")
            )
        )
        summary = summary.join(ratio, on=GROUP, how="left")
    return summary


def _fmt_density(value: float) -> str:
    """Compact label for a root e-graph `nodes / classes` quantile boundary."""
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def egraph_density(
    runs: Sequence[Run], frame: pl.DataFrame, bins: int = 4
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Success rates and `whole`-vs-`frontier` outcomes across root e-graph density quantiles."""
    root = (
        _load_run_table(runs, "expansions.parquet")
        .filter((pl.col("depth") == 0) & (pl.col("classes") > 0))
        .with_columns((pl.col("nodes") / pl.col("classes")).alias("density"))
        .group_by("start")
        .agg(
            pl.col("density").median().alias("root_density"),
            pl.col("classes").median().alias("root_classes"),
        )
    )
    data = frame.select(
        "run",
        *GROUP,
        SEED,
        "pair",
        "start",
        "guided_success",
    ).join(root, on="start", how="inner")
    unique_pairs = data.select("pair", "root_density").unique()
    lo, hi, *quantiles = unique_pairs.select(
        pl.col("root_density").min().alias("lo"),
        pl.col("root_density").max().alias("hi"),
        *(pl.col("root_density").quantile(i / bins).alias(f"q{i}") for i in range(1, bins)),
    ).row(0)
    cuts = sorted(set(quantiles))
    edges = [lo, *cuts, hi]
    labels = {
        i: f"{_fmt_density(edges[i])}–{_fmt_density(edges[i + 1])}" for i in range(len(edges) - 1)
    }
    bin_expr = pl.lit(len(cuts))
    for i in range(len(cuts) - 1, -1, -1):
        bin_expr = pl.when(pl.col("root_density") <= cuts[i]).then(pl.lit(i)).otherwise(bin_expr)

    binned = data.with_columns(bin_expr.cast(pl.Int32).alias("bin")).with_columns(
        pl.col("bin").replace_strict(labels).alias("density_bin")
    )
    rates = (
        binned.group_by(*GROUP, "bin", "density_bin", maintain_order=True)
        .agg(
            pl.len().alias("count"),
            pl.col("guided_success").sum().alias("solved"),
            pl.col("guided_success").mean().alias("rate"),
            pl.col("root_density").median().alias("median_density"),
            pl.col("root_classes").median().alias("median_classes"),
        )
        .sort(*GROUP, "bin")
    )

    regions = set(binned[REGION].unique().to_list())
    paired_regions = ("whole", "frontier")
    if not set(paired_regions).issubset(regions):
        return rates, pl.DataFrame()

    wide = binned.pivot(
        on=REGION,
        index=[POLICY, "setting", SEED, "pair", "bin", "density_bin"],
        values="guided_success",
    ).drop_nulls(subset=list(paired_regions))
    paired = (
        wide.with_columns(_paired_outcome("whole", "frontier", REGION_OUTCOME_ORDER))
        .group_by(POLICY, "setting", "bin", "density_bin", "outcome", maintain_order=True)
        .agg(pl.len().alias("count"))
        .with_columns(pl.col("count").sum().over(POLICY, "setting", "bin").alias("bucket_n"))
        .with_columns((pl.col("count") / pl.col("bucket_n")).alias("share"))
        .sort(POLICY, "setting", "bin")
    )
    return rates, paired
