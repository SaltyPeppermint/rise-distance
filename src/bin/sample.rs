//! Produce the guide-samples menu for one start term.
//!
//! Replays guide-phase eqsat and draws the requested samples pool.
//! Arguments come from `guided_search.py`; output is a one-element JSON array
//! on stdout, or an empty array on failure. Logs go to stderr.

use std::fmt::Display;

use clap::{Parser, ValueEnum};
use egg::{Analysis, FromOp, Language, RecExpr, Rewrite};
use num_bigint::BigUint;
use serde::Serialize;
use time::OffsetDateTime;

use rise_distance::cli::{Measured, Policy};
use rise_distance::eqsat::{self, EqsatConfig};
use rise_distance::langs::{Lang, math, prop};
use rise_distance::origin::Guide;
use rise_distance::sampling::{FrontierPackage, SamplePackage, WholePackage};
use rise_distance::utils;

#[derive(Parser)]
#[command(
    about = "Construct the guide-samples menu for one start term (feeds guided_search.py)",
    after_help = "\
Prints a one-element `[Samples]` array to stdout (empty
on failure); logs go to stderr.
Example:
  sample --language math --start '(+ x 0)' \\
    --max-iters 38 --max-nodes 1000000 --max-time 10 \\
    --max-memory 2000000000 \\
    --policy count
"
)]
struct Args {
    /// Language used for eqsat.
    #[arg(long)]
    language: Lang,

    /// Start-term s-expression whose guide phase gets replayed.
    #[arg(long)]
    start: String,

    /// Guide replay limits.
    #[command(flatten)]
    eqsat: EqsatConfig,

    /// Number of samples to draw.
    #[arg(long, default_value_t = 1000)]
    n_samples: usize,

    /// samples-construction seed, independent of the batch size.
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// Initial headroom added to `min_size(root)` after trying `min_size(root)` itself, doubled on retry.
    #[arg(long, default_value_t = 1)]
    size_search_step: usize,

    /// Policy used to draw samples.
    #[arg(long, value_enum)]
    policy: Policy,

    /// Which part of the e-graph to sample from (`whole`, `frontier`, or `mixed`).
    #[arg(long, value_enum, default_value_t = SampleRegion::Whole)]
    sample_region: SampleRegion,
}

/// Which part of the guide e-graph `sample` draws from.
#[derive(Copy, Clone, Debug, Default, ValueEnum)]
enum SampleRegion {
    #[default]
    Whole,
    Frontier,
    Mixed,
}

fn main() {
    let args = Args::parse();

    eprintln!("Starting at {}", OffsetDateTime::now_local().unwrap());
    eprintln!("Language: {:?}", args.language);
    eprintln!("Start Term: {}", args.start);

    match args.language {
        Lang::Math => {
            main_inner(&args, &math::rules());
        }
        Lang::Prop => {
            main_inner(&args, &prop::rules());
        }
    }

    eprintln!("Finished at {}", OffsetDateTime::now_local().unwrap());
}

/// Build one language-specific seed's sample record and print it as JSON.
fn main_inner<L, N>(args: &Args, rules: &[Rewrite<L, N>])
where
    L: Language + FromOp<Error: Display> + Display,
    N: Analysis<L> + Default,
{
    eprintln!(
        "\n=== Start Term: {} (max-iters={}) ===",
        args.start, args.eqsat.max_iters
    );

    let out = match build_sample_record(args, rules) {
        Ok(record) => vec![record],
        Err(e) => {
            eprintln!("ERROR OCCURRED:\n{e}");
            vec![]
        }
    };

    eprintln!(
        "Finished start term at {}",
        OffsetDateTime::now_local().unwrap()
    );

    serde_json::to_writer(std::io::stdout(), &Measured::now(out)).expect("write samples JSON");
    println!();
}

fn build_sample_record<L, N>(args: &Args, rules: &[Rewrite<L, N>]) -> Result<Samples<L>, String>
where
    L: Language + FromOp<Error: Display>,
    N: Analysis<L> + Default,
{
    let start = args
        .start
        .parse::<RecExpr<L>>()
        .unwrap_or_else(|e| panic!("Failed to parse start term '{}': {e}", args.start));

    // Replay the guide phase under the effective limits the driver computed;
    // the replay ends at whichever limit trips first. `Whole` sampling never
    // queries `prev`, so skip allocating rolling frontier snapshots there.
    let track_prev = !matches!(args.sample_region, SampleRegion::Whole);
    let result =
        eqsat::run(&start, rules.iter(), &args.eqsat, track_prev).ok_or("Eqsat failed")?;

    eprintln!("DEBUG: PEAK RSS AFTER EQSAT: {}", utils::peak_rss_bytes());
    let stop_reason = format!("{:?}", result.stop_reason());
    eprintln!("Guide replay stop reason: {stop_reason}");

    // Absolute process live heap before sample construction allocates more.
    let final_live_heap = result.allocated();
    let peak_live_heap = result.peak_allocated();
    let nodes = result.curr().total_number_of_nodes();
    let classes = result.curr().classes().len();
    let iters = result.iterations().len();
    let time = result.iterations().iter().map(|i| i.total_time).sum();
    eprintln!(
        "Guide egraph (replay): {nodes} nodes, {classes} classes, \
         {final_live_heap} live-heap bytes"
    );

    let samples = match args.sample_region {
        SampleRegion::Whole => draw_from_package(
            args,
            args.n_samples,
            WholePackage::build(&result, args.size_search_step, args.n_samples),
        )?,
        SampleRegion::Frontier => draw_from_package(
            args,
            args.n_samples,
            FrontierPackage::build(&result, args.size_search_step, args.n_samples),
        )?,
        SampleRegion::Mixed => {
            if args.n_samples == 0 || !args.n_samples.is_multiple_of(2) {
                return Err(format!(
                    "mixed sampling requires a non-zero even n_samples, got {}",
                    args.n_samples
                ));
            }
            let half = args.n_samples / 2;
            let whole = draw_from_package(
                args,
                half,
                WholePackage::build(&result, args.size_search_step, half),
            )?;
            let frontier = draw_from_package(
                args,
                half,
                FrontierPackage::build(&result, args.size_search_step, half),
            )?;
            whole
                .into_iter()
                .zip(frontier)
                .flat_map(|(a, b)| [a, b])
                .collect()
        }
    };
    eprintln!(
        "DEBUG: PEAK RSS AFTER SAMPLING: {}",
        utils::peak_rss_bytes()
    );
    Ok(Samples {
        samples,
        nodes,
        classes,
        iters,
        time,
        final_live_heap,
        peak_live_heap,
        stop_reason,
    })
}

fn draw_from_package<L: Language, P: SamplePackage<L>>(
    args: &Args,
    n_samples: usize,
    built: Result<(usize, P), BigUint>,
) -> Result<Vec<Guide<L>>, String> {
    let (max_size, package) = built.map_err(|found| {
        format!(
            "samples construction failed: found insufficient ({found}) extractable terms when {n_samples} were expected",
        )
    })?;
    eprintln!(
        "DEBUG: PEAK RSS AFTER ANALYSIS: {}",
        utils::peak_rss_bytes()
    );
    eprintln!("Sampling package succeeded with max_size {max_size}!");
    package.log_root_counts();
    package
        .draw_samples(n_samples, args.policy, [args.seed, 0])
        .map_err(|e| format!("policy {} failed to draw samples: {e}", args.policy))
}

#[derive(Serialize, Debug, Clone)]
#[serde(bound(serialize = "L: Language + Display"))]
#[expect(clippy::struct_field_names)]
struct Samples<L> {
    samples: Vec<Guide<L>>,
    /// The guide-phase replay's egraph and run, which the samples are drawn from.
    nodes: usize,
    classes: usize,
    iters: usize,
    /// Eqsat time (seconds) of the guide-phase replay, so the driver
    /// can compare it against subprocess `wall_time`.
    time: f64,
    /// Guide-phase replay's absolute live allocation (bytes): jemalloc
    /// `stats.allocated` for the whole process, the same coordinate system the
    /// configured memory ceiling is expressed in. Includes heap the process
    /// already held before this run started.
    final_live_heap: u64,
    /// Largest observed absolute live heap during guide replay.
    peak_live_heap: u64,
    stop_reason: String,
}
