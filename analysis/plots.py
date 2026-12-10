"""Altair plots for guided success and guided-vs-brute-force peak-memory comparisons."""

import json
import math
from collections.abc import Callable, Sequence
from typing import Literal

import altair as alt
import polars as pl

from helpers import (
    BRUTE_COST_OUTCOMES,
    MEASURE_ORDER,
    OUTCOME_ORDER,
    PAIR_OUTCOMES,
    REGION_ORDER,
    REGION_OUTCOME_ORDER,
    Meta,
    pow2_bucket_label,
)

PALETTE = (
    "#2a78d6",
    "#eb6834",
    "#008300",
    "#e87ba4",
    "#4a3aa7",
    "#eda100",
    "#1baf7a",
    "#e34948",
    "#7f6d5f",
    "#5e9ed6",
)
SUCCESS_COLOR = "#4c9f70"
FAILURE_COLOR = "#c1503f"
NEUTRAL_COLOR = "#b8b8b4"

GUIDED_COLOR = PALETTE[0]
UNGUIDED_COLOR = PALETTE[1]

OUTCOME_COLORS = (PALETTE[2], GUIDED_COLOR, UNGUIDED_COLOR, NEUTRAL_COLOR)
REGION_COLORS = (PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3])
REGION_OUTCOME_COLORS = (PALETTE[2], PALETTE[0], PALETTE[1], NEUTRAL_COLOR)
BRUTE_COST_COLORS = (FAILURE_COLOR, SUCCESS_COLOR)
MEASURE_COLORS = (SUCCESS_COLOR, NEUTRAL_COLOR)
PAIR_OUTCOME_COLORS = (NEUTRAL_COLOR, FAILURE_COLOR)

# Size of one small multiple in the sample_region × setting grid.
CELL_WIDTH = 150
CELL_HEIGHT = 90

GRID_TOOLTIP = ("search_policy:N", "sample_region:N", "setting:N")

THEME: alt.theme.ThemeConfig = {
    "config": {
        "view": {"continuousWidth": 360, "continuousHeight": 260, "strokeOpacity": 0},
        "axis": {
            "grid": True,
            "gridColor": "#e8e8e6",
            "domainColor": "#c9c9c6",
            "tickColor": "#c9c9c6",
        },
        "axisYDiscrete": {"title": None, "labelLimit": 0},
        "axisYQuantitative": {"tickCount": 3},
        "legend": {"orient": "top", "titleFontSize": 11, "labelFontSize": 11, "labelLimit": 0},
        "header": {"title": None, "labelFontSize": 11},
        "title": {"fontSize": 13, "anchor": "start", "subtitleColor": "#777"},
        "range": {"category": PALETTE},
        "facet": {"spacing": 8},
    }
}


def _title(text: str, meta: Meta, pooled: bool = True) -> alt.TitleParams:
    subtitle = list(meta.subtitle)
    if pooled and meta.pooled and subtitle:
        subtitle[-1] += f" · {meta.pooled}"
    return alt.TitleParams(text, subtitle=subtitle)


def _pairs(meta: Meta) -> str:
    """Unit for pair counts (`pairs × seeds` when seeds are pooled)."""
    return "pairs × seeds" if meta.pooled else "pairs"


def _ordered_color(field: str, order: Sequence[str], colors: Sequence[str]) -> alt.Color:
    """Color `field` with `colors` in `order`, without a legend title."""
    return alt.Color(
        field,
        sort=list(order),
        scale=alt.Scale(domain=list(order), range=list(colors)),
        legend=alt.Legend(title=None),
    )


def _panel_title(text: str) -> alt.TitleParams:
    return alt.TitleParams(text, fontSize=11, fontWeight="normal")


def _left_row(field: str, sort: Sequence[str]) -> alt.Row:
    """One facet row per category, labelled on the left like a y-axis."""
    # Right-aligned header labels reserve twice their width, hence left.
    header = alt.Header(labelAngle=0, labelAlign="left", labelOrient="left")
    return alt.Row(field, sort=list(sort), header=header)


def _region_row(meta: Meta) -> alt.Row:
    return _left_row("sample_region:N", meta.regions)


def _grid(meta: Meta, col_labels: bool = True, *, by_policy: bool = False) -> dict:
    """Row and column channels for a sample_region × setting (or policy × setting) grid."""
    row = _left_row("search_policy:N", meta.policies) if by_policy else _region_row(meta)
    col_header = (
        alt.Header(labelExpr="split(datum.label, ' · ')")
        if col_labels
        else alt.Header(labels=False)
    )
    return {
        "row": row,
        # Split setting parts across lines so labels fit their cell width.
        "column": alt.Column("setting:N", sort=meta.settings, header=col_header),
    }


def _policy_stack[T: (alt.Chart, alt.HConcatChart, alt.FacetChart)](
    meta: Meta,
    build: Callable[[str, bool, bool], T],
    *,
    spacing: int = 16,
) -> T | alt.VConcatChart:
    """Stack one left-titled section per search policy when multiple policies are present."""
    policies = meta.policies
    if len(policies) == 1:
        return build(policies[0], True, True)
    sections = [
        build(policy, i == 0, i == len(policies) - 1).properties(
            title=alt.TitleParams(
                policy,
                orient="left",
                angle=0,
                align="right",
                anchor="middle",
                baseline="middle",
                fontSize=11,
                fontWeight="bold",
                offset=12,
            )
        )
        for i, policy in enumerate(policies)
    ]
    return alt.vconcat(*sections, spacing=spacing)


def _by_policy[T: (alt.Chart, alt.HConcatChart)](
    meta: Meta,
    title: str,
    build: Callable[[str, bool, bool], T],
    *,
    spacing: int = 16,
) -> T | alt.VConcatChart | alt.FacetChart:
    """Stack one titled section per search policy under a chart title."""
    return _policy_stack(meta, build, spacing=spacing).properties(title=_title(title, meta))


def _max_val(frame: pl.DataFrame, col: str) -> float:
    return float(frame.select(pl.col(col).max()).item() or 1)


def _pow2_x(counts: pl.DataFrame, title: str | None) -> alt.X:
    """Ordinal x-axis over power-of-two bucket labels."""
    first, last = counts.select(
        pl.col("bucket").min().fill_null(0).alias("first"),
        pl.col("bucket").max().fill_null(0).alias("last"),
    ).row(0)
    return alt.X(
        "range:O",
        title=title,
        scale=alt.Scale(domain=[pow2_bucket_label(b) for b in range(first, last + 1)]),
        axis=alt.Axis(labelAngle=-45, grid=False),
    )


def success_outcomes(
    outcomes: pl.DataFrame, meta: Meta
) -> alt.Chart | alt.VConcatChart | alt.FacetChart:
    """Distribution of paired success outcomes."""

    def section(policy: str, first: bool, last: bool) -> alt.Chart:
        sub = outcomes.filter(pl.col("search_policy") == policy)
        return (
            alt.Chart(sub, mark="bar")
            .transform_calculate(
                outcome_rank=f"indexof({json.dumps(OUTCOME_ORDER)}, datum.outcome)"
            )
            .encode(
                x=alt.X(
                    "share:Q",
                    title="share of planned pairs" if last else None,
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%"),
                ),
                y=alt.Y("setting:N", sort=meta.settings),
                color=_ordered_color("outcome:N", OUTCOME_ORDER, OUTCOME_COLORS),
                order=alt.Order("outcome_rank:Q", sort="ascending"),
                row=_region_row(meta),
                tooltip=[
                    *GRID_TOOLTIP,
                    "outcome:N",
                    "count:Q",
                    alt.Tooltip("share:Q", format=".1%"),
                ],
            )
            .properties(width=CELL_WIDTH * 2)
        )

    return _by_policy(meta, "Paired outcomes", section)


def search_outcomes(
    outcomes: pl.DataFrame, meta: Meta
) -> alt.Chart | alt.VConcatChart | alt.FacetChart:
    """How every pair's search ended."""
    x_max = _max_val(outcomes, "count")
    y_domain = outcomes["outcome"].unique(maintain_order=True).to_list()

    def section(policy: str, first: bool, last: bool) -> alt.Chart:
        sub = outcomes.filter(pl.col("search_policy") == policy)
        return (
            alt.Chart(sub, mark="bar")
            .encode(
                x=alt.X(
                    "count:Q",
                    title=_pairs(meta) if last else None,
                    scale=alt.Scale(domain=[0, x_max]),
                ),
                y=alt.Y("outcome:N", scale=alt.Scale(domain=y_domain)),
                color=alt.condition(
                    alt.datum.outcome == "reached",
                    alt.value(SUCCESS_COLOR),
                    alt.value(FAILURE_COLOR),
                ),
                **_grid(meta, col_labels=first),
                tooltip=[
                    *GRID_TOOLTIP,
                    "outcome:N",
                    "count:Q",
                    alt.Tooltip("share:Q", format=".1%", title="share of planned pairs"),
                ],
            )
            .properties(width=CELL_WIDTH)
        )

    return _by_policy(meta, "How the search ended", section)


def attempt_failures(
    failures: pl.DataFrame, meta: Meta
) -> alt.Chart | alt.VConcatChart | alt.FacetChart:
    """Failed attempts by stop reason, split by whether their pair was eventually proved."""
    x_max = _max_val(failures, "count")
    y_domain = failures["failure"].unique(maintain_order=True).to_list()

    def section(policy: str, first: bool, last: bool) -> alt.Chart:
        sub = failures.filter(pl.col("search_policy") == policy)
        return (
            alt.Chart(sub, mark="bar")
            .encode(
                x=alt.X(
                    "count:Q",
                    title="failed attempts" if last else None,
                    scale=alt.Scale(domain=[0, x_max]),
                ),
                y=alt.Y("failure:N", scale=alt.Scale(domain=y_domain)),
                yOffset=alt.YOffset("pair_outcome:N", sort=list(PAIR_OUTCOMES)),
                color=_ordered_color("pair_outcome:N", PAIR_OUTCOMES, PAIR_OUTCOME_COLORS),
                **_grid(meta, col_labels=first),
                tooltip=[
                    *GRID_TOOLTIP,
                    alt.Tooltip("pair_outcome:N", title="pair"),
                    "failure:N",
                    "count:Q",
                    alt.Tooltip(
                        "share:Q", format=".1%", title="share of the pair group's failures"
                    ),
                ],
            )
            .properties(width=CELL_WIDTH, height=CELL_HEIGHT)
        )

    return _by_policy(meta, "Failed attempts", section)


def peak_memory(
    memory: tuple[pl.DataFrame, pl.DataFrame], meta: Meta
) -> alt.HConcatChart | alt.VConcatChart | alt.FacetChart:
    """Guided-vs-brute peak RSS scatter next to brute-force cost buckets by guided outcome."""
    comparison, binned = memory
    guided_scope = comparison["guided_peak_scope"][0]
    bounds = comparison.select(
        pl.min_horizontal("guided_peak_mib", "brute_peak_mib").min().alias("lo"),
        pl.max_horizontal("guided_peak_mib", "brute_peak_mib").max().alias("hi"),
    ).row(0, named=True)
    # Separate data so each cell draws the diagonal once rather than once per point.
    diagonal = alt.Chart(
        pl.DataFrame({"x": [bounds["lo"], bounds["hi"]]}),
        mark=alt.MarkDef(type="line", strokeDash=[5, 4], color="#777"),
    ).encode(x=alt.X("x:Q"), y=alt.Y("x:Q"))
    slot_lo = float(binned.select(pl.col("slot_start_mib").min()).item())
    slot_hi = float(binned.select(pl.col("slot_end_mib").max()).item())
    hist_max = _max_val(binned, "count")

    def scatter_section(policy: str, first: bool, last: bool) -> alt.FacetChart:
        comp_sub = comparison.filter(pl.col("search_policy") == policy)
        points = alt.Chart(
            mark=alt.MarkDef(type="circle", size=30, opacity=0.5, color=GUIDED_COLOR)
        ).encode(
            x=alt.X(
                "brute_peak_mib:Q",
                title="brute force (MiB)" if last else None,
                scale=alt.Scale(domain=[bounds["lo"], bounds["hi"]]),
            ),
            y=alt.Y(
                "guided_peak_mib:Q",
                title=f"{guided_scope} (MiB)",
                scale=alt.Scale(domain=[bounds["lo"], bounds["hi"]]),
            ),
            tooltip=[
                *GRID_TOOLTIP,
                alt.Tooltip("run_label:N", title="run"),
                "start:N",
                "goal:N",
                alt.Tooltip("guided_peak_mib:Q", format=".1f"),
                alt.Tooltip("brute_peak_mib:Q", format=".1f"),
                alt.Tooltip("peak_ratio:Q", format=".3f"),
            ],
        )
        return (
            alt.layer(diagonal, points, data=comp_sub)
            .properties(width=CELL_WIDTH, height=CELL_WIDTH)
            .facet(**_grid(meta, col_labels=first))
        )

    def hist_section(policy: str, first: bool, last: bool) -> alt.Chart:
        bin_sub = binned.filter(pl.col("search_policy") == policy)
        return (
            alt.Chart(bin_sub, mark="bar")
            .encode(
                x=alt.X(
                    "slot_start_mib:Q",
                    title="brute force (MiB, log)" if last else None,
                    scale=alt.Scale(type="log", nice=False, domain=[slot_lo, slot_hi]),
                    axis=alt.Axis(grid=False, tickCount=3),
                ),
                x2="slot_end_mib:Q",
                y=alt.Y("count:Q", title=_pairs(meta), scale=alt.Scale(domain=[0, hist_max])),
                # Range bars (x + x2) need an explicit baseline.
                y2=alt.datum(0),
                **_grid(meta, col_labels=first),
                color=_ordered_color("outcome:N", BRUTE_COST_OUTCOMES, BRUTE_COST_COLORS),
                tooltip=[
                    *GRID_TOOLTIP,
                    "outcome:N",
                    "count:Q",
                    alt.Tooltip("share:Q", format=".1%", title="share of outcome"),
                    alt.Tooltip("bucket_share:Q", format=".1%", title="share of bucket"),
                    alt.Tooltip("bucket_n:Q", title=f"{_pairs(meta)} in bucket"),
                    alt.Tooltip("bin_start_mib:Q", format=".0f", title="bucket from (MiB)"),
                    alt.Tooltip("bin_end_mib:Q", format=".0f", title="bucket to (MiB)"),
                ],
            )
            .properties(width=CELL_WIDTH, height=CELL_WIDTH)
        )

    scatter = _policy_stack(meta, scatter_section).properties(
        title=_panel_title(f"{guided_scope} vs brute-force peak RSS")
    )
    hist = _policy_stack(meta, hist_section).properties(
        title=_panel_title("brute-force peak RSS by guided outcome")
    )
    return alt.hconcat(scatter, hist, spacing=24).properties(title=_title("Peak memory", meta))


def _pairwise_matrix(
    diff: pl.DataFrame,
    meta: Meta,
    *,
    field: str,
    scheme: Literal["viridis", "inferno"],
    legend_title: str,
    title: str,
    lower_triangle: bool = False,
) -> alt.ConcatChart | alt.FacetChart | alt.Chart:
    """Policy × sample_region heatmap over `pairwise_solved`."""
    policies, regions, order = meta.policies, meta.regions, meta.shorts
    policy_rank = {p: i for i, p in enumerate(policies)}
    region_rank = {r: i for i, r in enumerate(regions)}
    short_rank = {short: i for i, short in enumerate(order)}
    floor = float(diff.select(pl.col(field).min()).item() or 0.0)
    peak = _max_val(diff, field)
    cutoff = (floor + peak) / 2

    if lower_triangle:

        def rank(prefix: str) -> pl.Expr:
            return (
                pl.col(f"{prefix}_search_policy").replace_strict(policy_rank) * len(regions)
                + pl.col(f"{prefix}_sample_region").replace_strict(region_rank)
            ) * len(order) + pl.col(f"{prefix}_short").replace_strict(short_rank)

        data = diff.with_columns((rank("row") > rank("col")).alias("_show"))
    else:
        data = diff.with_columns(pl.lit(True).alias("_show"))

    cell_step = 26
    inner_gap = 6
    outer_gap = 14
    group_span = len(regions) * len(order) * cell_step + (len(regions) - 1) * inner_gap

    def matrix_axis(*, label_angle: float | None = None) -> alt.Axis:
        return alt.Axis(
            title=None,
            labelAngle=label_angle if label_angle is not None else alt.Undefined,
            labelLimit=0,
            labelFontSize=9,
            grid=False,
            ticks=False,
            domain=False,
        )

    tooltip = [
        alt.Tooltip("row_run_label:N", title="row"),
        alt.Tooltip("col_run_label:N", title="column"),
        alt.Tooltip("only_row:Q", title="row only"),
        alt.Tooltip("only_col:Q", title="column only"),
        alt.Tooltip("both:Q", title="shared"),
        alt.Tooltip("combined:Q", title="combined"),
        "neither:Q",
        alt.Tooltip("net:Q", title="row − column"),
        alt.Tooltip("n_shared:Q", title="planned pairs"),
        alt.Tooltip(f"{field}:Q", format=".1%", title="share of planned pairs"),
    ]
    color = alt.Color(
        f"{field}:Q",
        title=legend_title,
        scale=alt.Scale(scheme=scheme, domain=[floor, peak]),
        legend=alt.Legend(gradientLength=140, format=".0%", values=[floor, cutoff, peak]),
    )

    def policy_block(
        row_policy: str,
        col_policy: str,
        *,
        first_col_group: bool,
        last_row_group: bool,
    ) -> alt.FacetChart | alt.Chart:
        subset = data.filter(
            (pl.col("row_search_policy") == row_policy)
            & (pl.col("col_search_policy") == col_policy)
        )
        if not subset["_show"].any():
            return alt.Chart(mark=alt.MarkDef(type="rect", opacity=0)).properties(
                width=group_span, height=group_span
            )
        y_axis = matrix_axis() if first_col_group else None
        x_axis = matrix_axis(label_angle=-90) if last_row_group else None
        base = (
            alt.Chart()
            .transform_filter(alt.datum._show)
            .encode(
                x=alt.X("col_short:N", sort=order, scale=alt.Scale(domain=order), axis=x_axis),
                y=alt.Y("row_short:N", sort=order, scale=alt.Scale(domain=order), axis=y_axis),
                tooltip=tooltip,
            )
        )
        cells = base.properties(mark="rect").encode(color=color)
        labels = base.properties(mark=alt.MarkDef(type="text", fontSize=9)).encode(
            text=alt.Text(f"{field}:Q", format=".0%"),
            color=alt.condition(alt.datum[field] < cutoff, alt.value("white"), alt.value("#333")),
        )
        row_header = alt.Header(
            title=None,
            labels=first_col_group,
            labelOrient="left",
            labelAngle=0,
            labelAlign="right",
            labelBaseline="middle",
            labelFontSize=11,
            labelPadding=6,
        )
        col_header = alt.Header(
            title=None,
            labels=last_row_group,
            labelOrient="bottom",
            labelAngle=0,
            labelAlign="center",
            labelBaseline="top",
            labelFontSize=11,
            labelPadding=6,
        )
        return (
            alt.layer(cells, labels)
            .properties(width=alt.Step(cell_step), height=alt.Step(cell_step))
            .facet(
                row=alt.Row("row_sample_region:N", sort=regions, header=row_header),
                column=alt.Column("col_sample_region:N", sort=regions, header=col_header),
                data=subset,
                spacing=inner_gap,
            )
        )

    if len(policies) == 1:
        p = policies[0]
        return policy_block(p, p, first_col_group=True, last_row_group=True).properties(
            title=_panel_title(title)
        )

    outer_blocks: list[alt.VConcatChart] = []
    half = group_span / 2
    for rp_i, row_policy in enumerate(policies):
        last_policy_row = rp_i == len(policies) - 1
        for cp_i, col_policy in enumerate(policies):
            sub = policy_block(
                row_policy,
                col_policy,
                first_col_group=cp_i == 0,
                last_row_group=last_policy_row,
            )
            if cp_i == 0:
                anchor, dy = ("end", half) if last_policy_row else ("middle", 0.0)
                sub = sub.properties(
                    title=alt.TitleParams(
                        row_policy,
                        orient="left",
                        angle=0,
                        align="right",
                        anchor=anchor,
                        baseline="middle",
                        dy=dy,
                        fontSize=11,
                        fontWeight="bold",
                        offset=8,
                    )
                )
            wrapped = alt.vconcat(sub)
            if last_policy_row:
                wrapped = wrapped.properties(
                    title=alt.TitleParams(
                        col_policy,
                        orient="bottom",
                        anchor="end" if cp_i == 0 else "middle",
                        align="center",
                        dx=-half if cp_i == 0 else alt.Undefined,
                        fontSize=11,
                        fontWeight="bold",
                        offset=8,
                    )
                )
            outer_blocks.append(wrapped)

    return alt.concat(*outer_blocks, columns=len(policies), spacing=outer_gap).properties(
        title=_panel_title(title)
    )


def pairwise_solved(diff: pl.DataFrame, meta: Meta) -> alt.HConcatChart:
    """Pairwise solved differences next to combined solved shares, in policy × region blocks."""
    return alt.hconcat(
        _pairwise_matrix(
            diff,
            meta,
            field="share_only_row",
            scheme="viridis",
            legend_title="share won",
            title="rows solve, columns do not",
        ),
        _pairwise_matrix(
            diff,
            meta,
            field="share_combined",
            scheme="inferno",
            legend_title="share solved",
            title="combined: either row or column solves",
            lower_triangle=True,
        ),
        spacing=24,
        resolve=alt.Resolve(scale=alt.ScaleResolveMap(color="independent")),
    ).properties(title=_title("Pairwise solved", meta, pooled=False))


def _log_ticks(lo: float, hi: float) -> list[float]:
    """3–5 evenly spaced major ticks on a log10 axis, avoiding minor-grid clutter."""
    decades = range(math.floor(math.log10(lo)), math.floor(math.log10(hi)) + 1)
    ticks = [m * 10**d for d in decades for m in (1, 3) if lo <= m * 10**d <= hi]
    return ticks if len(ticks) <= 5 else [10**d for d in decades if lo <= 10**d <= hi]


def _measure_panel(
    full: pl.DataFrame,
    axis_title: str,
    title: str,
    value_format: str,
    meta: Meta,
) -> alt.Chart | alt.VConcatChart:
    """One `search_effort` step-ECDF subplot, stacked by policy."""
    unit = _pairs(meta)
    x_lo = float(full.select(pl.col("value").min()).item() or 1.0)
    x_hi = _max_val(full, "value")
    if x_hi <= x_lo:
        x_hi = x_lo * 2
    # Add a small right margin on the log axis so timeout jumps at x_hi don't sit on the border.
    x_domain_hi = x_hi * (x_hi / x_lo) ** 0.04
    ticks = _log_ticks(x_lo, x_hi)

    def section(policy: str, first: bool, last: bool) -> alt.Chart:
        return (
            alt.Chart(
                full.filter(pl.col("search_policy") == policy),
                mark=alt.MarkDef(type="line", interpolate="step-after", strokeWidth=2),
            )
            .encode(
                x=alt.X(
                    "value:Q",
                    title=axis_title if last else None,
                    scale=alt.Scale(type="log", nice=False, domain=[x_lo, x_domain_hi]),
                    axis=alt.Axis(values=ticks),
                ),
                y=alt.Y(
                    "share:Q",
                    title="planned pairs",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%"),
                ),
                color=_ordered_color("measure:N", MEASURE_ORDER, MEASURE_COLORS),
                **_grid(meta, col_labels=first),
                tooltip=[
                    *GRID_TOOLTIP,
                    "measure:N",
                    alt.Tooltip("value:Q", format=value_format, title=title),
                    alt.Tooltip("share:Q", format=".1%", title="share of planned pairs"),
                    alt.Tooltip("count:Q", title=unit),
                ],
            )
            .properties(width=CELL_WIDTH, height=CELL_HEIGHT)
        )

    return _policy_stack(meta, section).properties(title=_panel_title(title))


def search_effort(effort: dict[str, pl.DataFrame], meta: Meta) -> alt.HConcatChart:
    """Step-ECDFs of attempts, search-tree depth, and wall time side by side."""
    panels = (
        ("attempts", "attempts (log)", "attempts", ".0f"),
        ("depth", "search-tree depth (log)", "search depth", ".0f"),
        ("time", "wall time (s, log)", "wall time", ".1f"),
    )
    return alt.hconcat(
        *(
            _measure_panel(effort[key], axis_title, title, value_format, meta)
            for key, axis_title, title, value_format in panels
        ),
        spacing=24,
    ).properties(title=_title("Search effort", meta))


def sampling_overhead(overhead: tuple[pl.DataFrame, pl.DataFrame], meta: Meta) -> alt.HConcatChart:
    """`sample` retry counts next to the share of wall time lost to RSS-killed tries."""
    tries, killed = overhead
    tries_max = _max_val(tries, "count")
    killed_max = _max_val(killed, "killed_share")

    def tries_section(policy: str, first: bool, last: bool) -> alt.Chart:
        return (
            alt.Chart(
                tries.filter(pl.col("search_policy") == policy),
                mark=alt.MarkDef(type="bar", color=NEUTRAL_COLOR),
            )
            .encode(
                x=_pow2_x(tries, "sample tries per draw" if last else None),
                y=alt.Y(
                    "count:Q",
                    title="draws",
                    scale=alt.Scale(type="symlog", domain=[0, tries_max]),
                ),
                **_grid(meta, col_labels=first),
                tooltip=[
                    *GRID_TOOLTIP,
                    alt.Tooltip("range:O", title="sample tries per draw"),
                    alt.Tooltip("count:Q", title="draws"),
                ],
            )
            .properties(width=CELL_WIDTH, height=CELL_HEIGHT)
        )

    def killed_section(policy: str, first: bool, last: bool) -> alt.Chart:
        return (
            alt.Chart(
                killed.filter(pl.col("search_policy") == policy),
                mark=alt.MarkDef(type="bar", color=FAILURE_COLOR),
            )
            .encode(
                x=alt.X(
                    "killed_share:Q",
                    title="share of sample time" if last else None,
                    scale=alt.Scale(domain=[0, killed_max]),
                    axis=alt.Axis(format="%"),
                ),
                y=alt.Y("setting:N", sort=meta.settings),
                row=_region_row(meta),
                tooltip=[
                    *GRID_TOOLTIP,
                    alt.Tooltip("killed_share:Q", format=".1%", title="killed share"),
                    alt.Tooltip("killed_time:Q", format=".0f", title="killed tries (s)"),
                    alt.Tooltip("sample_time:Q", format=".0f", title="sample time (s)"),
                    alt.Tooltip("retried:Q", title="retried draws"),
                    "draws:Q",
                ],
            )
            .properties(width=CELL_WIDTH * 2, height=CELL_HEIGHT)
        )

    tries_panel = _policy_stack(meta, tries_section).properties(title=_panel_title("sample tries"))
    killed_panel = _policy_stack(meta, killed_section).properties(
        title=_panel_title("time lost to killed tries")
    )
    return alt.hconcat(tries_panel, killed_panel, spacing=24).properties(
        title=_title("Sampling overhead", meta)
    )


def egraph_density(
    density: tuple[pl.DataFrame, pl.DataFrame], meta: Meta
) -> alt.HConcatChart | alt.Chart:
    """Guided success rate and paired `whole`-vs-`frontier` outcomes by root e-graph density."""
    rates, paired = density
    bin_order = rates.select("bin", "density_bin").unique().sort("bin")["density_bin"].to_list()
    density_x = alt.X(
        "density_bin:O",
        title="nodes / classes",
        sort=bin_order,
        axis=alt.Axis(labelAngle=-30, grid=False),
    )
    rates_panel = (
        alt.Chart(
            rates,
            mark=alt.MarkDef(
                type="line", strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=45)
            ),
        )
        .encode(
            x=density_x,
            y=alt.Y(
                "rate:Q",
                title="guided success rate",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
            ),
            color=_ordered_color("sample_region:N", REGION_ORDER, REGION_COLORS),
            **_grid(meta, by_policy=True),
            tooltip=[
                alt.Tooltip("search_policy:N", title="search"),
                "setting:N",
                alt.Tooltip("sample_region:N", title="sample region"),
                alt.Tooltip("density_bin:O", title="nodes / classes"),
                alt.Tooltip("rate:Q", format=".1%", title="success rate"),
                "solved:Q",
                alt.Tooltip("count:Q", title=_pairs(meta)),
                alt.Tooltip("median_density:Q", format=".2f", title="median nodes / classes"),
                alt.Tooltip("median_classes:Q", format=",.0f", title="median root e-classes"),
            ],
        )
        .properties(
            title=_panel_title("guided success rate"),
            width=CELL_WIDTH,
            height=CELL_HEIGHT + 30,
        )
    )
    if paired.is_empty():
        return rates_panel.properties(title=_title("Success by root e-graph density", meta))

    paired_panel = (
        alt.Chart(paired, mark="bar")
        .transform_calculate(
            outcome_rank=f"indexof({json.dumps(REGION_OUTCOME_ORDER)}, datum.outcome)"
        )
        .encode(
            x=density_x,
            y=alt.Y("share:Q", title="share of planned pairs", axis=alt.Axis(format="%")),
            color=_ordered_color("outcome:N", REGION_OUTCOME_ORDER, REGION_OUTCOME_COLORS),
            order=alt.Order("outcome_rank:Q", sort="ascending"),
            **_grid(meta, by_policy=True),
            tooltip=[
                alt.Tooltip("search_policy:N", title="search"),
                "setting:N",
                alt.Tooltip("density_bin:O", title="nodes / classes"),
                "outcome:N",
                alt.Tooltip("count:Q", title=_pairs(meta)),
                alt.Tooltip("share:Q", format=".1%", title="share of bucket"),
                alt.Tooltip("bucket_n:Q", title=f"{_pairs(meta)} in bucket"),
            ],
        )
        .properties(
            title=_panel_title("whole vs frontier outcomes"),
            width=CELL_WIDTH,
            height=CELL_HEIGHT + 30,
        )
    )
    return alt.hconcat(
        rates_panel,
        paired_panel,
        spacing=24,
        resolve=alt.Resolve(scale=alt.ScaleResolveMap(color="independent")),
    ).properties(title=_title("Success by root e-graph density", meta))
