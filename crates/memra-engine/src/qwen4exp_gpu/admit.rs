//! Host side of one drafted round: how much of a draft to verify, and the accept walk over the
//! target's rows. No device work here, so the tests drive the code the server runs.
use super::{Q4eSampler, Res};

/// Confidence admission for a parallel drafter: keep the longest prefix whose cumulative
/// selector confidence stays at or above `cutoff` (at least one proposal).
pub(super) fn d2_admit(q: &[f32], cutoff: f32) -> usize {
    let mut score = 1.0;
    for (i, &p) in q.iter().enumerate() {
        score *= p;
        if score < cutoff {
            return i.max(1);
        }
    }
    q.len()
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

/// Speculative sampling against the drafter's own distribution (`rows`: candidate ids and
/// probabilities, `kk` per slot): accept x with probability min(1, p(x) / q(x)); on a rejection
/// draw from the normalized residual max(0, p - q); after a full run draw the bonus from the
/// last row. `row(i)` is the target's top-k list after `proposals[..i]`. Returns the committed
/// tokens and how many proposals were accepted.
pub(super) fn accept_soft<'r>(
    s: &mut Q4eSampler,
    row: impl Fn(usize) -> &'r [(u32, f32)],
    proposals: &[u32],
    stops: &[u32],
    (cand, qrows, kk): (&[u32], &[f32], usize),
) -> Res<(Vec<u32>, usize)> {
    let mut out = Vec::with_capacity(proposals.len() + 1);
    let mut accepted = 0;
    let mut ended = false;
    for (i, &x) in proposals.iter().enumerate() {
        let p = s.filtered_with(row(i), &proposals[..i]);
        let qi = |y: u32| {
            (0..kk)
                .find(|&j| cand[i * kk + j] == y)
                .map_or(0.0, |j| qrows[i * kk + j])
        };
        let px = p.iter().find(|&&(id, _)| id == x).map_or(0.0, |&(_, v)| v);
        let qx = qi(x);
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
        let resid: Vec<(u32, f32)> = p
            .iter()
            .map(|&(id, v)| (id, (v - qi(id)).max(0.0)))
            .collect();
        let u = s.uniform();
        let y = draw_from(&resid, u)
            .or_else(|| draw_from(&p, u))
            .ok_or("empty target row")?;
        out.push(y);
        ended = true;
        break;
    }
    if !ended {
        let p = s.filtered_with(row(proposals.len()), proposals);
        out.push(draw_from(&p, s.uniform()).ok_or("empty target row")?);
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
