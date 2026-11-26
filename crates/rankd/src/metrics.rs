//! Lock-free Prometheus metrics: per-stage latency histograms and request
//! counters, rendered in the text exposition format.
//!
//! Recording is a few relaxed atomic adds, so it is safe to call on every
//! request from every worker thread without contention beyond cache-line
//! traffic on the counters themselves.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::pipeline::StageTimings;

/// Inclusive upper bounds of the histogram buckets, in nanoseconds (the
/// `+Inf` bucket is implicit). Dense below 1 ms, where this service's stages
/// live. Integer bounds keep bucket assignment exact at the boundaries.
pub const BUCKETS_NS: [u64; 18] = [
    5_000,
    10_000,
    25_000,
    50_000,
    75_000,
    100_000,
    150_000,
    250_000,
    500_000,
    750_000,
    1_000_000,
    2_500_000,
    5_000_000,
    10_000_000,
    25_000_000,
    50_000_000,
    100_000_000,
    250_000_000,
];

/// A fixed-bucket cumulative histogram.
#[derive(Debug)]
pub struct Histogram {
    /// Non-cumulative counts; the last slot is the overflow (+Inf) bucket.
    counts: [AtomicU64; BUCKETS_NS.len() + 1],
    sum_ns: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_ns: AtomicU64::new(0),
        }
    }
}

impl Histogram {
    pub fn observe_ns(&self, ns: u64) {
        let slot = BUCKETS_NS.partition_point(|&b| b < ns);
        self.counts[slot].fetch_add(1, Ordering::Relaxed);
        self.sum_ns.fetch_add(ns, Ordering::Relaxed);
    }

    #[must_use]
    pub fn count(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Ordering::Relaxed)).sum()
    }

    fn render(&self, out: &mut String, name: &str, labels: &str) {
        let sep = if labels.is_empty() { "" } else { "," };
        let mut cumulative = 0;
        for (i, c) in self.counts.iter().enumerate() {
            cumulative += c.load(Ordering::Relaxed);
            let le = BUCKETS_NS
                .get(i)
                .map_or_else(|| "+Inf".to_owned(), |&b| (b as f64 / 1e9).to_string());
            let _ = writeln!(
                out,
                "{name}_bucket{{{labels}{sep}le=\"{le}\"}} {cumulative}"
            );
        }
        let sum = self.sum_ns.load(Ordering::Relaxed) as f64 / 1e9;
        let braces = if labels.is_empty() {
            String::new()
        } else {
            format!("{{{labels}}}")
        };
        let _ = writeln!(out, "{name}_sum{braces} {sum}");
        let _ = writeln!(out, "{name}_count{braces} {cumulative}");
    }
}

/// Outcome classes for the request counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    BadRequest,
    NotFound,
    Overloaded,
    Error,
}

impl Outcome {
    const ALL: [Outcome; 5] = [
        Outcome::Ok,
        Outcome::BadRequest,
        Outcome::NotFound,
        Outcome::Overloaded,
        Outcome::Error,
    ];

    fn label(self) -> &'static str {
        match self {
            Outcome::Ok => "ok",
            Outcome::BadRequest => "bad_request",
            Outcome::NotFound => "not_found",
            Outcome::Overloaded => "overloaded",
            Outcome::Error => "error",
        }
    }
}

#[derive(Debug, Default)]
pub struct Metrics {
    pub user_tower: Histogram,
    pub retrieve: Histogram,
    pub features: Histogram,
    pub rank: Histogram,
    pub rerank: Histogram,
    pub pipeline: Histogram,
    /// Handler time including JSON decode/encode, excluding network.
    pub request: Histogram,
    pub candidates: AtomicU64,
    outcomes: [AtomicU64; 5],
}

impl Metrics {
    pub fn record_stages(&self, t: &StageTimings, candidates: usize) {
        self.user_tower.observe_ns(t.user_tower_ns);
        self.retrieve.observe_ns(t.retrieve_ns);
        self.features.observe_ns(t.features_ns);
        self.rank.observe_ns(t.rank_ns);
        self.rerank.observe_ns(t.rerank_ns);
        self.pipeline.observe_ns(t.total_ns);
        self.candidates
            .fetch_add(candidates as u64, Ordering::Relaxed);
    }

    pub fn record_outcome(&self, o: Outcome) {
        let i = Outcome::ALL.iter().position(|&x| x == o).unwrap_or(0);
        self.outcomes[i].fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn outcome_count(&self, o: Outcome) -> u64 {
        let i = Outcome::ALL.iter().position(|&x| x == o).unwrap_or(0);
        self.outcomes[i].load(Ordering::Relaxed)
    }

    /// Renders all metrics in the Prometheus text format (version 0.0.4).
    #[must_use]
    pub fn render(&self, in_flight: usize) -> String {
        let mut out = String::with_capacity(8 * 1024);
        out.push_str("# HELP rankd_stage_duration_seconds Time spent in each pipeline stage.\n");
        out.push_str("# TYPE rankd_stage_duration_seconds histogram\n");
        let stages = [
            ("user_tower", &self.user_tower),
            ("retrieve", &self.retrieve),
            ("features", &self.features),
            ("rank", &self.rank),
            ("rerank", &self.rerank),
            ("total", &self.pipeline),
        ];
        for (stage, h) in stages {
            h.render(
                &mut out,
                "rankd_stage_duration_seconds",
                &format!("stage=\"{stage}\""),
            );
        }
        out.push_str(
            "# HELP rankd_request_duration_seconds Handler time for /recommend, including JSON.\n",
        );
        out.push_str("# TYPE rankd_request_duration_seconds histogram\n");
        self.request
            .render(&mut out, "rankd_request_duration_seconds", "");
        out.push_str("# HELP rankd_requests_total Requests to /recommend by outcome.\n");
        out.push_str("# TYPE rankd_requests_total counter\n");
        for o in Outcome::ALL {
            let _ = writeln!(
                out,
                "rankd_requests_total{{outcome=\"{}\"}} {}",
                o.label(),
                self.outcome_count(o)
            );
        }
        out.push_str("# HELP rankd_candidates_scored_total Candidates scored by the ranker.\n");
        out.push_str("# TYPE rankd_candidates_scored_total counter\n");
        let _ = writeln!(
            out,
            "rankd_candidates_scored_total {}",
            self.candidates.load(Ordering::Relaxed)
        );
        out.push_str("# HELP rankd_in_flight_requests Requests currently being processed.\n");
        out.push_str("# TYPE rankd_in_flight_requests gauge\n");
        let _ = writeln!(out, "rankd_in_flight_requests {in_flight}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_buckets_are_cumulative() {
        let h = Histogram::default();
        h.observe_ns(3_000); // 3 us -> first bucket
        h.observe_ns(80_000); // 80 us -> le=0.0001
        h.observe_ns(10_000_000_000); // 10 s -> +Inf
        let mut s = String::new();
        h.render(&mut s, "x", "stage=\"a\"");
        assert!(s.contains("x_bucket{stage=\"a\",le=\"0.000005\"} 1\n"));
        assert!(s.contains("x_bucket{stage=\"a\",le=\"0.0001\"} 2\n"));
        assert!(s.contains("x_bucket{stage=\"a\",le=\"0.25\"} 2\n"));
        assert!(s.contains("x_bucket{stage=\"a\",le=\"+Inf\"} 3\n"));
        assert!(s.contains("x_count{stage=\"a\"} 3\n"));
        assert_eq!(h.count(), 3);
    }

    #[test]
    fn boundary_values_fall_in_their_bucket() {
        // Prometheus buckets are inclusive upper bounds (le).
        let h = Histogram::default();
        h.observe_ns(10_000); // exactly 10 us
        let mut s = String::new();
        h.render(&mut s, "x", "");
        assert!(s.contains("x_bucket{le=\"0.00001\"} 1\n"), "{s}");
        assert!(s.contains("x_sum 0.00001\n"));
    }

    #[test]
    fn render_includes_all_series() {
        let m = Metrics::default();
        m.record_stages(&StageTimings::default(), 7);
        m.record_outcome(Outcome::Ok);
        m.record_outcome(Outcome::Overloaded);
        let text = m.render(3);
        for needle in [
            "rankd_stage_duration_seconds_count{stage=\"retrieve\"} 1",
            "rankd_requests_total{outcome=\"ok\"} 1",
            "rankd_requests_total{outcome=\"overloaded\"} 1",
            "rankd_candidates_scored_total 7",
            "rankd_in_flight_requests 3",
        ] {
            assert!(text.contains(needle), "missing {needle}");
        }
    }
}
