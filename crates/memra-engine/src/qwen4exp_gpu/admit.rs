//! Host side of one drafted round: how much of a draft to verify, and the accept walk over the
//! target's rows. No device work here, so the tests drive the code the server runs.
use super::{Q4eSampler, Res};
use memra_sampling::spec_stop::{cumulative_keep, cut_on_draw};

/// Proposal rows of a sampled draft: candidate ids and proposal probabilities, `k` per slot.
/// They hold one row per proposal, plus the row of the next slot when [`admit`] dropped it.
pub(super) type Rows = (Vec<u32>, Vec<f32>, usize);

/// Confidence admission for a parallel drafter: how many proposals to verify, the longest prefix
/// whose cumulative selector confidence stays at or above `cutoff` (at least one).
///
/// A sampled draft (`rows`) is stopped on the probabilities of the tokens it drew. The verifier
/// has to know that, or the emitted tokens leave the target's distribution (memra#673): the rows
/// are cut to what each slot could still have proposed, and [`accept_soft`] divides by those
/// (`memra_sampling::spec_stop::cut_on_draw`, with the proof). A deterministic draft has no rows.
pub(super) fn admit(confidence: &[f32], rows: Option<&mut Rows>, cutoff: f32) -> usize {
    match rows {
        None => cumulative_keep(confidence, cutoff),
        Some((cand, q, k)) => {
            let kept = cut_on_draw(q, *k, confidence, cutoff);
            let slots = (kept + 1).min(confidence.len());
            cand.truncate(slots * *k);
            q.truncate(slots * *k);
            kept
        }
    }
}

/// Draw from a (id, probability) list with one uniform; probabilities need not sum to 1.
fn draw_from(dist: &[(u32, f32)], u: f32) -> Option<u32> {
    let z: f32 = dist.iter().map(|&(_, p)| p).sum();
    if z.is_nan() || z <= 0.0 {
        return None;
    }
    let target = u * z;
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if target < acc {
            return Some(id);
        }
    }
    dist.iter()
        .rev()
        .find(|&&(_, p)| p > 0.0)
        .map(|&(id, _)| id)
}

/// Speculative sampling against what the drafter proposed (`rows`, see [`Rows`]): accept x with
/// probability min(1, p(x) / q(x)); on a rejection draw from the normalized residual
/// max(0, p - q). After a full run the last token comes from the last row: from its residual when
/// `rows` holds that slot (drafted, then dropped by the cut), else from p. Every emitted token is
/// a sample of the target. `row(i)` is the target's top-k list after `proposals[..i]`. Returns the
/// committed tokens and how many proposals were accepted.
pub(super) fn accept_soft<'r>(
    s: &mut Q4eSampler,
    row: impl Fn(usize) -> &'r [(u32, f32)],
    proposals: &[u32],
    stops: &[u32],
    (cand, qrows, kk): (&[u32], &[f32], usize),
) -> Res<(Vec<u32>, usize)> {
    let q = |i: usize, y: u32| {
        (i * kk..(i + 1) * kk)
            .find(|&j| cand[j] == y)
            .map_or(0.0, |j| qrows[j])
    };
    // a token of max(0, p - q) at slot i; p itself when that is empty (p = q up to rounding)
    let residual = |s: &mut Q4eSampler, i: usize, p: &[(u32, f32)]| {
        let resid: Vec<(u32, f32)> = p
            .iter()
            .map(|&(id, v)| (id, (v - q(i, id)).max(0.0)))
            .collect();
        let u = s.uniform();
        draw_from(&resid, u).or_else(|| draw_from(p, u))
    };
    let mut out = Vec::with_capacity(proposals.len() + 1);
    let mut accepted = 0;
    let mut ended = false;
    for (i, &x) in proposals.iter().enumerate() {
        let p = s.filtered_with(row(i), &proposals[..i]);
        let px = p.iter().find(|&&(id, _)| id == x).map_or(0.0, |&(_, v)| v);
        let qx = q(i, x);
        let u = s.uniform();
        if qx > 0.0 && u * qx < px {
            out.push(x);
            accepted += 1;
            if stops.contains(&x) {
                ended = true;
                break;
            }
            continue;
        }
        out.push(residual(s, i, &p).ok_or("empty target row")?);
        ended = true;
        break;
    }
    if !ended {
        let i = proposals.len();
        let p = s.filtered_with(row(i), proposals);
        let last = if qrows.len() > i * kk {
            residual(s, i, &p)
        } else {
            draw_from(&p, s.uniform())
        };
        out.push(last.ok_or("empty target row")?);
    }
    for &id in &out {
        s.observe(id);
    }
    Ok((out, accepted))
}

/// Verify a deterministic draft: each row's token is the target's own draw, kept while it equals
/// the proposal. Exact for any draft that does not depend on those draws.
pub(super) fn accept_match<'r>(
    s: &mut Q4eSampler,
    row: impl Fn(usize) -> &'r [(u32, f32)],
    proposals: &[u32],
    stops: &[u32],
) -> (Vec<u32>, usize) {
    let targets: Vec<u32> = (0..=proposals.len())
        .map(|r| s.sample_topk_with(row(r), &proposals[..r]))
        .collect();
    let mut accepted = 0;
    let mut keep = 0;
    for (i, &id) in targets.iter().enumerate() {
        keep += 1;
        if proposals.get(i) != Some(&id) {
            break;
        }
        accepted += 1;
        if stops.contains(&id) {
            break;
        }
    }
    for &id in &targets[..keep] {
        s.observe(id);
    }
    (targets[..keep].to_vec(), accepted)
}

#[cfg(test)]
mod tests {
    //! The sampled round through the code the server runs (selector walk, lookup, admission,
    //! accept walk, `Q4eSampler`), on a small Markov target whose law is known.
    use super::super::block_draft::Lookup;
    use super::*;
    use memra_spec::dspark::{dflash2_walk_greedy_q, dflash2_walk_sampled_p};

    /// Vocabulary and candidate count (every token is a candidate).
    const V: usize = 16;
    const RANK: usize = 4;
    /// Codebook amplitude and seed of the toy target, chosen on the old rule alone so that every
    /// served cutoff depends on the draw (`a_cut_the_verifier_is_not_told_about_skews_the_law`).
    const CODE: f32 = 2.5;
    const WORLD: u64 = 2;

    /// How a round proposes.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Mode {
        /// `MEMRA_Q4E_SPEC_RS` on: the selector walk draws.
        Soft,
        /// `MEMRA_Q4E_SPEC_RS=0`: the greedy walk, matched against the target's own draws.
        Match,
        /// `Soft` with the context lookup of the DFlash2 route.
        Lookup,
        /// The rule before 2026-12-26 (red twin): `Soft`, cut on the draw, verifier not told.
        Untold,
    }

    struct World {
        /// Target logits by predecessor.
        logits: Vec<Vec<(u32, f32)>>,
        /// Selector codebooks, unary scores and projections, as a drafter hands them over.
        pred: Vec<u8>,
        succ: Vec<u8>,
        unary: Vec<f32>,
        hproj: Vec<f32>,
        depth: usize,
    }

    fn bf16(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    impl World {
        fn new(seed: u64, depth: usize) -> Self {
            let mut r = Q4eSampler::new(1.0, 1.0, 1, seed);
            let mut u = move |a: f32| (r.uniform() - 0.5) * 2.0 * a;
            let pred: Vec<f32> = (0..V * RANK).map(|_| u(CODE)).collect();
            let succ: Vec<f32> = (0..V * RANK).map(|_| u(CODE)).collect();
            let base: Vec<f32> = (0..V).map(|_| u(2.0)).collect();
            // the target: the drafter's own bigram scores plus noise
            let logits = (0..V)
                .map(|a| {
                    let mut row: Vec<(u32, f32)> = (0..V)
                        .map(|b| {
                            let dot: f32 = (0..RANK)
                                .map(|k| pred[a * RANK + k] * succ[b * RANK + k])
                                .sum();
                            (b as u32, base[b] + dot + u(1.0))
                        })
                        .collect();
                    row.sort_by(|x, y| y.1.total_cmp(&x.1));
                    row
                })
                .collect();
            World {
                logits,
                pred: bf16(&pred),
                succ: bf16(&succ),
                unary: (0..depth).flat_map(|_| base.clone()).collect(),
                hproj: vec![1.0; depth * RANK],
                depth,
            }
        }

        /// One round after `history`'s last token: the committed tokens, the admitted length and
        /// whether the lookup proposed it.
        fn round(
            &self,
            s: &mut Q4eSampler,
            lookup: &mut Lookup,
            history: &[u32],
            cutoff: f32,
            mode: Mode,
        ) -> (Vec<u32>, usize, bool) {
            let (&anchor, history) = history.split_last().unwrap();
            let n = self.depth;
            let cand: Vec<u32> = (0..n).flat_map(|_| 0..V as u32).collect();
            if mode == Mode::Lookup
                && let Some(cont) = lookup.strong(history, anchor, n)
            {
                let ones = vec![1.0f32; cont.len()];
                let row =
                    |i: usize| &self.logits[if i == 0 { anchor } else { cont[i - 1] } as usize][..];
                let (out, _) = accept_soft(s, row, &cont, &[], (&cont, &ones, 1)).unwrap();
                lookup.record(true, out.len());
                return (out, cont.len(), true);
            }
            let (mut path, conf, mut rows) = if mode == Mode::Match {
                let (path, q) = dflash2_walk_greedy_q(
                    &self.pred,
                    &self.succ,
                    V,
                    RANK,
                    V,
                    &self.unary,
                    &cand,
                    &self.hproj,
                    anchor,
                    n,
                );
                (path, q, None)
            } else {
                let temp = s.temperature();
                let (path, q, rows) = dflash2_walk_sampled_p(
                    &self.pred,
                    &self.succ,
                    V,
                    RANK,
                    V,
                    &self.unary,
                    &cand,
                    &self.hproj,
                    anchor,
                    n,
                    temp,
                    0.9,
                    &mut || s.uniform(),
                );
                (path, q, Some((cand, rows, V)))
            };
            let looked = match mode {
                Mode::Lookup => lookup.extend(history, anchor, &mut path, &mut rows),
                _ => None,
            };
            let admitted = match mode {
                Mode::Untold => {
                    let kept = cumulative_keep(&conf, cutoff);
                    rows =
                        rows.map(|(c, q, k)| (c[..kept * k].to_vec(), q[..kept * k].to_vec(), k));
                    kept
                }
                _ => looked.unwrap_or_else(|| admit(&conf, rows.as_mut(), cutoff)),
            };
            let path = &path[..admitted];
            let row =
                |i: usize| &self.logits[if i == 0 { anchor } else { path[i - 1] } as usize][..];
            let (out, _) = match &rows {
                Some((c, q, k)) => accept_soft(s, row, path, &[], (c, q, *k)).unwrap(),
                None => accept_match(s, row, path, &[]),
            };
            lookup.record(looked.is_some(), out.len());
            (out, admitted, looked.is_some())
        }

        /// Chi-square of the emitted transitions against the target's filtered rows, as a normal
        /// score, with the mean surprisal minus entropy (nats per token, 0 for an exact sampler)
        /// and the share of rounds the cut shortened.
        fn score(&self, cutoff: f32, mode: Mode, tokens: usize) -> (f64, f64, f64) {
            let mut s = Q4eSampler::new(1.0, 0.95, V, 7);
            let law: Vec<Vec<(u32, f32)>> = self.logits.iter().map(|r| s.filtered(r)).collect();
            let mut count = vec![[0u64; V]; V];
            let (mut rounds, mut cut, mut lookups, mut total) = (0u64, 0u64, 0u64, 0usize);
            while total < tokens {
                // short sessions, so the lookup index and its averages restart
                let (mut seq, mut lookup) = (vec![0u32], Lookup::default());
                while seq.len() < 400 {
                    let (out, admitted, looked) =
                        self.round(&mut s, &mut lookup, &seq, cutoff, mode);
                    rounds += 1;
                    cut += u64::from(admitted < self.depth);
                    lookups += u64::from(looked);
                    for y in out {
                        count[*seq.last().unwrap() as usize][y as usize] += 1;
                        seq.push(y);
                    }
                }
                total += seq.len() - 1;
            }
            // the lookup cells test nothing when no lookup fires (`MEMRA_Q4E_D2_LOOKUP=0`)
            assert_eq!(
                mode == Mode::Lookup,
                lookups * 50 > rounds,
                "{lookups} lookups"
            );
            let (mut chi, mut df, mut gap) = (0f64, 0f64, 0f64);
            for (a, row) in count.iter().enumerate() {
                let n: u64 = row.iter().sum();
                let h: f64 = law[a]
                    .iter()
                    .map(|&(_, p)| -(p as f64) * (p as f64).ln())
                    .sum();
                let mut cells = 0;
                for (y, &c) in row.iter().enumerate() {
                    let p = law[a]
                        .iter()
                        .find(|e| e.0 == y as u32)
                        .map_or(0.0, |e| e.1 as f64);
                    assert!(
                        c == 0 || p > 0.0,
                        "token {y} is outside the target's support"
                    );
                    if p > 0.0 {
                        gap += c as f64 * (-p.ln() - h);
                    }
                    if p * n as f64 >= 10.0 {
                        chi += (c as f64 - p * n as f64).powi(2) / (p * n as f64);
                        cells += 1;
                    }
                }
                df += (cells as f64 - 1.0).max(0.0);
            }
            (
                (chi - df) / (2.0 * df).sqrt(),
                gap / total as f64,
                cut as f64 / rounds as f64,
            )
        }
    }

    /// (drafter, proposals per round, cutoffs it has been served with)
    const DRAFTERS: [(&str, usize, [f32; 3]); 2] = [
        ("dflash2", 7, [0.0, 0.3, 0.6]),
        ("tether", 5, [0.0, 0.2, 0.3]),
    ];

    /// Runs every drafter and cutoff on one world and prints the scores.
    fn scores(mode: Mode) -> Vec<(String, f32, f64, f64, f64)> {
        let mut out = Vec::new();
        for (name, depth, cutoffs) in DRAFTERS {
            for cutoff in cutoffs {
                let (z, gap, cut) = World::new(WORLD, depth).score(cutoff, mode, 100_000);
                let at = format!("{name} {mode:?} cutoff {cutoff}");
                println!(
                    "{at}: chi-square z {z:.1}, surprisal - entropy {gap:+.4}, rounds cut {cut:.2}"
                );
                out.push((at, cutoff, z, gap, cut));
            }
        }
        out
    }

    fn check(mode: Mode) {
        for (at, cutoff, z, gap, cut) in scores(mode) {
            assert!(z < 5.0, "{at}: emitted law is off, z {z:.1}");
            assert!(gap.abs() < 0.015, "{at}: surprisal - entropy {gap:+.4}");
            assert!(
                cutoff == 0.0 || cut > 0.2,
                "{at}: the cut hardly fired ({cut:.2})"
            );
        }
    }

    /// The check above sees the fault it is for: at every nonzero cutoff the old rule is far off.
    #[test]
    fn a_cut_the_verifier_is_not_told_about_skews_the_law() {
        for (at, cutoff, z, _, _) in scores(Mode::Untold) {
            assert_eq!(z > 20.0, cutoff > 0.0, "{at}: z {z:.1}");
            assert!(cutoff > 0.0 || z < 5.0, "{at}: z {z:.1}");
        }
    }

    #[test]
    fn a_sampled_round_emits_the_target_law_at_every_cutoff() {
        check(Mode::Soft);
    }

    #[test]
    fn a_deterministic_draft_emits_the_target_law_at_every_cutoff() {
        check(Mode::Match);
    }

    #[test]
    fn a_lookup_round_emits_the_target_law_at_every_cutoff() {
        check(Mode::Lookup);
    }

    /// A copied continuation shorter than the draft: once every copied token is accepted, the bonus
    /// is the target's own draw, whatever the walk had proposed at the slots after it.
    #[test]
    fn a_short_continuation_draws_its_bonus_from_the_target() {
        let history = [1u32, 2, 3, 4, 5, 1, 2];
        let copied = [4u32, 5, 1, 2];
        let certain: Vec<[(u32, f32); 1]> = copied.iter().map(|&x| [(x, 0.0)]).collect();
        let bonus = [(8u32, 0.0f32), (9, 0.0)];
        let mut s = Q4eSampler::new(1.0, 1.0, 2, 5);
        let (mut eights, n) = (0u32, 20_000);
        for _ in 0..n {
            // the walk drew 4 and then put all its mass on 8
            let mut path = vec![4u32, 8, 8, 8, 8, 8, 8];
            let mut rows = Some((
                [vec![4u32, 8], [8, 9].repeat(6)].concat(),
                [vec![0.6f32, 0.4], [1.0, 0.0].repeat(6)].concat(),
                2,
            ));
            let l = Lookup::default()
                .extend(&history, 3, &mut path, &mut rows)
                .unwrap();
            assert_eq!(path[..l], copied);
            let (c, q, k) = rows.as_ref().unwrap();
            let row = |i: usize| certain.get(i).map_or(&bonus[..], |r| &r[..]);
            let (out, accepted) = accept_soft(&mut s, row, &path[..l], &[], (c, q, *k)).unwrap();
            assert_eq!((accepted, &out[..l]), (l, &copied[..]));
            eights += u32::from(out[l] == 8);
        }
        let share = eights as f64 / n as f64;
        assert!(
            (share - 0.5).abs() < 0.02,
            "bonus 8 drawn {share:.3} of the time"
        );
    }

    /// Draft = target = (0.8, 0.2), cutoff 0.3: after an accepted first token the second must be
    /// the likely one 0.8 of the time. Stopping on the drawn token without telling the verifier
    /// gives 0.928.
    #[test]
    fn two_token_case_keeps_the_second_token_at_080() {
        let target = [(0u32, 0.8f32.ln()), (1, 0.2f32.ln())];
        let mut s = Q4eSampler::new(1.0, 1.0, 2, 3);
        let (mut likely, n) = (0u32, 400_000);
        for _ in 0..n {
            let mut path = Vec::new();
            let mut conf = Vec::new();
            for _ in 0..2 {
                let x = u32::from(s.uniform() >= 0.8);
                path.push(x);
                conf.push([0.8, 0.2][x as usize]);
            }
            let mut rows = (vec![0, 1, 0, 1], vec![0.8, 0.2, 0.8, 0.2], 2);
            let admitted = admit(&conf, Some(&mut rows), 0.3);
            let path = &path[..admitted];
            let (mut out, _) =
                accept_soft(&mut s, |_| &target, path, &[], (&rows.0, &rows.1, 2)).unwrap();
            if out.len() < 2 {
                out.push(s.sample_topk(&target));
            }
            likely += u32::from(out[1] == 0);
        }
        let share = likely as f64 / n as f64;
        println!("second token is the likely one {share:.4} of the time");
        assert!(
            (share - 0.8).abs() < 0.004,
            "second token {share:.4}, target 0.8"
        );
    }

    /// Greedy and other deterministic drafts carry no rows: the admitted length is the plain
    /// cumulative rule, unchanged.
    #[test]
    fn a_draft_without_rows_keeps_the_cumulative_rule() {
        let q = [0.5, 0.5, 0.5, 1.0];
        assert_eq!(admit(&q, None, 0.25), 2);
        assert_eq!(admit(&q, None, 0.6), 1);
        assert_eq!(admit(&q, None, 0.0), 4);
        assert_eq!(admit(&[0.01], None, 1.0), 1);
    }
}
