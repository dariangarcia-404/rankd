//! Maximal Marginal Relevance re-ranking (Carbonell & Goldstein, 1998).
//!
//! Greedily picks the item maximising
//! `lambda * relevance(i) - (1 - lambda) * max_{j in selected} sim(i, j)`,
//! where relevance is the ranker's click probability and similarity is the
//! cosine of the (unit-norm) item embeddings. `lambda = 1` returns the top-k
//! by relevance unchanged.
//!
//! Cost is O(k * n * dim) with an incrementally maintained max-similarity per
//! candidate, so the pipeline runs it on a pool of the best-scored candidates
//! rather than on everything retrieved.

use rankd_hnsw::distance::dot;

/// Selects up to `k` positions from `relevance` (indices into it).
///
/// `embedding(i)` returns candidate `i`'s unit-norm embedding.
pub fn mmr<'a, E>(relevance: &[f32], embedding: E, k: usize, lambda: f32, out: &mut Vec<usize>)
where
    E: Fn(usize) -> &'a [f32],
{
    out.clear();
    let n = relevance.len();
    let k = k.min(n);
    if k == 0 {
        return;
    }
    if lambda >= 1.0 {
        out.extend(top_k_indices(relevance, k));
        return;
    }
    let mut max_sim = vec![f32::NEG_INFINITY; n];
    let mut taken = vec![false; n];
    for _ in 0..k {
        let mut best = None;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..n {
            if taken[i] {
                continue;
            }
            // The first pick is the most relevant item for any lambda
            // (with lambda = 0 every candidate would otherwise tie).
            let score = if out.is_empty() {
                relevance[i]
            } else {
                lambda * relevance[i] - (1.0 - lambda) * max_sim[i]
            };
            if best.is_none() || score > best_score {
                best = Some(i);
                best_score = score;
            }
        }
        let Some(s) = best else { break };
        taken[s] = true;
        out.push(s);
        let es = embedding(s);
        for i in 0..n {
            if !taken[i] {
                max_sim[i] = max_sim[i].max(dot(embedding(i), es));
            }
        }
    }
}

/// Indices of the `k` largest values, largest first; ties broken by index.
#[must_use]
pub fn top_k_indices(values: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    let cmp = |a: &usize, b: &usize| values[*b].total_cmp(&values[*a]).then(a.cmp(b));
    let k = k.min(idx.len());
    if k == 0 {
        return Vec::new();
    }
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
    idx.sort_unstable_by(cmp);
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(theta: f32) -> [f32; 2] {
        [theta.cos(), theta.sin()]
    }

    #[test]
    fn lambda_one_is_plain_top_k() {
        let rel = [0.1, 0.9, 0.5, 0.7];
        let embs = [unit(0.0); 4];
        let mut out = Vec::new();
        mmr(&rel, |i| &embs[i], 3, 1.0, &mut out);
        assert_eq!(out, vec![1, 3, 2]);
    }

    #[test]
    fn diversity_skips_near_duplicates() {
        // Items 0 and 1 are identical and most relevant; item 2 is orthogonal.
        let rel = [0.9, 0.89, 0.6];
        let embs = [unit(0.0), unit(0.0), unit(std::f32::consts::FRAC_PI_2)];
        let mut out = Vec::new();
        mmr(&rel, |i| &embs[i], 2, 0.5, &mut out);
        assert_eq!(out, vec![0, 2]);
        mmr(&rel, |i| &embs[i], 2, 0.95, &mut out);
        assert_eq!(out, vec![0, 1]);
    }

    #[test]
    fn returns_distinct_indices_and_handles_small_inputs() {
        let rel = [0.3, 0.2];
        let embs = [unit(0.1), unit(0.2)];
        let mut out = Vec::new();
        mmr(&rel, |i| &embs[i], 10, 0.7, &mut out);
        assert_eq!(out.len(), 2);
        assert_ne!(out[0], out[1]);
        mmr(&[], |i| &embs[i], 10, 0.7, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn top_k_breaks_ties_by_index() {
        assert_eq!(top_k_indices(&[1.0, 2.0, 2.0, 0.0], 2), vec![1, 2]);
        assert_eq!(top_k_indices(&[1.0], 5), vec![0]);
    }

    mod properties {
        use proptest::prelude::*;

        use super::super::*;

        fn case() -> impl Strategy<Value = (Vec<f32>, Vec<[f32; 3]>, usize, f32)> {
            (1usize..40).prop_flat_map(|n| {
                (
                    proptest::collection::vec(0.0f32..1.0, n),
                    proptest::collection::vec(any::<[i8; 3]>(), n).prop_map(|vs| {
                        vs.into_iter()
                            .map(|v| {
                                let mut f = v.map(|x| f32::from(x) + 0.5);
                                rankd_hnsw::normalize(&mut f);
                                f
                            })
                            .collect()
                    }),
                    0usize..50,
                    0.0f32..=1.0,
                )
            })
        }

        proptest! {
            #[test]
            fn picks_k_distinct_and_starts_with_the_best((rel, embs, k, lambda) in case()) {
                let mut out = Vec::new();
                mmr(&rel, |i| &embs[i], k, lambda, &mut out);
                prop_assert_eq!(out.len(), k.min(rel.len()));
                let mut sorted = out.clone();
                sorted.sort_unstable();
                sorted.dedup();
                prop_assert_eq!(sorted.len(), out.len());
                if let Some(&first) = out.first() {
                    let best = top_k_indices(&rel, 1)[0];
                    prop_assert_eq!(rel[first], rel[best]);
                }
            }

            #[test]
            fn lambda_one_equals_top_k((rel, embs, k, _l) in case()) {
                let mut out = Vec::new();
                mmr(&rel, |i| &embs[i], k, 1.0, &mut out);
                prop_assert_eq!(out, top_k_indices(&rel, k));
            }
        }
    }
}
