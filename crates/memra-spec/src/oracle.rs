//! Mechanism-generic speculative-decode oracle core: the greedy
//! propose-then-verify arbitration loop, family-agnostic.
//!
//! This is the CPU-oracle twin of the engine's `SpecSession` / `generate_spec*`
//! / `VerifyCkpt` seam so a drafter family plugs in as:
//!
//! - [`TrunkOracle`]: prefill/step forwards that also emit the family's trunk
//!   tap per position.
//! - [`OracleDrafter`]: family state priming, per-committed-position state
//!   advance (`on_commit`), and the proposal call.
//!
//! The loop itself is family-blind: it owns when the drafter is consulted
//! (once per round), how drafts are verified (sequential or batched trunk
//! passes), and the arbitration bookkeeping.

/// One drafter proposal. `out_ids[0]` is the input token (the trunk's sampled
/// next token); `out_ids[1..]` are the drafted continuations. Margins/top1 are
/// the adjudication instruments (near-tie realization-flip policy, lane receipts).
pub struct Proposal {
    pub out_ids: Vec<u32>,
    pub confidence: Vec<f32>,
    pub margins: Vec<f32>,
    pub top1_logits: Vec<f32>,
}

/// Family seam: the drafter side.
pub trait OracleDrafter {
    /// Prime family state from the prefill taps `[s, tap_width]`.
    fn prime_prefill(&mut self, taps: &[f32], s: usize);
    /// Advance family state for one committed real position (called after every
    /// trunk step: accepted positions included; rejected drafts never reach here).
    fn on_commit(&mut self, tap_row: &[f32], pos: usize);
    /// Propose drafts continuing after `input_token`, given the tap of the
    /// position the trunk just consumed (`start_pos`). Must not mutate family state.
    fn propose(&mut self, input_token: u32, tap_row: &[f32], start_pos: usize) -> Proposal;
}

/// Family seam: the trunk side. `forward` covers prefill (`start_pos == 0`,
/// `ids.len()` may be `> 1`) and decode (one id); returns `(last-position
/// logits, per-position taps [ids.len(), tap_width])`.
pub trait TrunkOracle {
    fn tap_width(&self) -> usize;
    fn forward(&mut self, ids: &[u32], start_pos: usize) -> (Vec<f32>, Vec<f32>);
}

/// Family seam: batched `T = k + 1` verification with commit/rollback (the
/// engine shape: one trunk pass per round, then the accepted prefix's state is
/// made permanent and the rejected suffix's rolled back). After `commit(n)`,
/// every trunk cache class must be bit-identical to plain sequential decode of
/// exactly the first `n` positions of the round.
pub trait TrunkOracleBatched: TrunkOracle {
    /// Forward `ids[0..t]` at positions `pos0..pos0+t-1` in one pass,
    /// provisionally advancing state for all `t`. Returns `(logits [t, vocab],
    /// taps [t, tap_width])` with every position's logit row.
    fn verify_batch(&mut self, ids: &[u32], pos0: usize) -> (Vec<f32>, Vec<f32>);
    /// Make the first `n_commit` positions of the open round permanent; roll
    /// back the rest. Must be called exactly once per `verify_batch`.
    fn commit(&mut self, n_commit: usize);
}

/// One verify round's bookkeeping (mirrors the engine session's telemetry rows).
pub struct SpecRound {
    pub start_pos: usize,
    pub drafts: Vec<u32>,
    pub margins: Vec<f32>,
    pub top1: Vec<f32>,
    pub accepts: usize,
    /// Draft slots actually verified (the final round may be truncated by the
    /// generation budget).
    pub verified: usize,
}

pub struct SpecRunOut {
    pub tokens: Vec<u32>,
    pub rounds: Vec<SpecRound>,
    /// Trunk logits of the last verify step (banked by the gates).
    pub last_logits: Vec<f32>,
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

/// The greedy propose-then-verify loop (spec==plain identity law): drafts are
/// consulted once per round; each trunk decode step verifies the pending front;
/// the trunk's own argmax is always the emitted token (bonus/correction at a
/// mismatch), so the output stream is plain greedy by construction.
///
/// `override_next(step, argmax, logits) -> token` is the gate's instrumentation
/// hook (banked-trajectory realization-flip adjudication + correction); identity
/// runs pass `|_, t, _| t`. `observe_proposal` sees every drafter call (digests).
pub fn run_spec_greedy(
    trunk: &mut dyn TrunkOracle,
    drafter: &mut dyn OracleDrafter,
    prompt: &[u32],
    n_new: usize,
    mut override_next: impl FnMut(usize, u32, &[f32]) -> u32,
    mut observe_proposal: impl FnMut(&Proposal),
) -> SpecRunOut {
    let tap_w = trunk.tap_width();
    let p0 = prompt.len();
    let (pre_logits, pre_taps) = trunk.forward(prompt, 0);
    drafter.prime_prefill(&pre_taps, p0);
    let mut t = argmax(&pre_logits);
    t = override_next(usize::MAX, t, &pre_logits); // step tag MAX = the prefill emit
    let mut mh_last = pre_taps[(p0 - 1) * tap_w..p0 * tap_w].to_vec();
    let mut tokens: Vec<u32> = Vec::with_capacity(n_new);
    let mut pending: std::collections::VecDeque<u32> = Default::default();
    let mut rounds: Vec<SpecRound> = Vec::new();
    let mut cur: Option<SpecRound> = None;
    let mut last_logits: Vec<f32> = Vec::new();
    for step in 0..n_new {
        let m = p0 + step; // t sits at index m
        if pending.is_empty() {
            if let Some(r) = cur.take() {
                rounds.push(r);
            }
            let prop = drafter.propose(t, &mh_last, m - 1);
            observe_proposal(&prop);
            pending = prop.out_ids[1..].iter().cloned().collect();
            cur = Some(SpecRound {
                start_pos: m - 1,
                drafts: prop.out_ids[1..].to_vec(),
                margins: prop.margins,
                top1: prop.top1_logits,
                accepts: 0,
                verified: 0,
            });
        }
        tokens.push(t);
        if step + 1 == n_new {
            break;
        }
        let (logits, taps) = trunk.forward(&[t], m);
        drafter.on_commit(&taps, m);
        let mut t_next = argmax(&logits);
        t_next = override_next(step, t_next, &logits);
        let d = pending.pop_front().expect("pending nonempty");
        let round = cur.as_mut().expect("open round");
        round.verified += 1;
        if d == t_next {
            round.accepts += 1;
        } else {
            pending.clear();
        }
        mh_last = taps;
        last_logits = logits;
        t = t_next;
    }
    if let Some(r) = cur.take() {
        rounds.push(r);
    }
    SpecRunOut {
        tokens,
        rounds,
        last_logits,
    }
}

/// The batched greedy propose-then-verify loop: one drafter call and one
/// batched trunk pass per round (`T = 1 + verifiable drafts`), then the accept
/// walk, `commit(accepted + 1)`, and per-committed-position drafter state
/// advance (`on_commit` runs for every accepted position, never for a rejected
/// one). For greedy decoding this loop is mathematically identical to
/// [`run_spec_greedy`], and the round/budget accounting reproduces the
/// sequential loop's exactly (including the budget-truncated final round and
/// its pending-carry no-propose tail).
///
/// `on_round(trunk, drafter, &round)` fires after each round's commit so gates
/// can digest cache state and compare against a sequential twin.
pub fn run_spec_greedy_batched<T, D>(
    trunk: &mut T,
    drafter: &mut D,
    prompt: &[u32],
    n_new: usize,
    mut override_next: impl FnMut(usize, u32, &[f32]) -> u32,
    mut observe_proposal: impl FnMut(&Proposal),
    mut on_round: impl FnMut(&mut T, &mut D, &SpecRound),
) -> SpecRunOut
where
    T: TrunkOracleBatched + ?Sized,
    D: OracleDrafter + ?Sized,
{
    let tap_w = trunk.tap_width();
    let p0 = prompt.len();
    let (pre_logits, pre_taps) = trunk.forward(prompt, 0);
    drafter.prime_prefill(&pre_taps, p0);
    let mut t = argmax(&pre_logits);
    t = override_next(usize::MAX, t, &pre_logits);
    let mut mh_last = pre_taps[(p0 - 1) * tap_w..p0 * tap_w].to_vec();
    let mut tokens: Vec<u32> = Vec::with_capacity(n_new);
    let mut rounds: Vec<SpecRound> = Vec::new();
    let mut last_logits: Vec<f32> = Vec::new();
    // Pending-carry parity with the sequential loop: a budget-truncated round
    // whose verified prefix was fully accepted leaves drafts pending, so the
    // final token is emitted without a fresh proposal.
    let mut carry_pending = false;
    while tokens.len() < n_new {
        if carry_pending {
            tokens.push(t);
            assert_eq!(tokens.len(), n_new, "pending carry only at the budget tail");
            break;
        }
        let m0 = p0 + tokens.len(); // t sits at index m0
        let prop = drafter.propose(t, &mh_last, m0 - 1);
        observe_proposal(&prop);
        let k = prop.out_ids.len() - 1;
        tokens.push(t);
        if tokens.len() == n_new {
            // Sequential parity: the last step proposes (pending was empty),
            // pushes t and breaks before any forward (a verified-0 round).
            rounds.push(SpecRound {
                start_pos: m0 - 1,
                drafts: prop.out_ids[1..].to_vec(),
                margins: prop.margins,
                top1: prop.top1_logits,
                accepts: 0,
                verified: 0,
            });
            break;
        }
        // Forwards the sequential loop would still run: positions
        // m0..p0+n_new-2, i.e. n_new - len of them. The batch never forwards a
        // position the sequential loop would not.
        let forwards_left = n_new - tokens.len();
        let t_batch = (k + 1).min(forwards_left);
        let kv = t_batch - 1; // drafts verifiable this round
        let mut batch_ids = Vec::with_capacity(t_batch);
        batch_ids.push(t);
        batch_ids.extend_from_slice(&prop.out_ids[1..1 + kv]);
        let (logits_all, taps) = trunk.verify_batch(&batch_ids, m0);
        let vocab = logits_all.len() / t_batch;
        // Accept walk: row i (position m0+i) arbitrates draft i+1; the override
        // hook sees the same (step, argmax, logits) stream as the sequential loop.
        let mut c_d = 0usize; // accepted drafts
        let mut t_next = 0u32;
        for i in 0..t_batch {
            let row = &logits_all[i * vocab..(i + 1) * vocab];
            let step = tokens.len() - 1 + i; // sequential step index of this forward
            let mut a = argmax(row);
            a = override_next(step, a, row);
            if i < kv && a == batch_ids[i + 1] {
                c_d += 1;
                continue;
            }
            t_next = a;
            last_logits = row.to_vec();
            break;
        }
        let n_commit = c_d + 1; // t plus the accepted drafts
        trunk.commit(n_commit);
        for i in 0..n_commit {
            drafter.on_commit(&taps[i * tap_w..(i + 1) * tap_w], m0 + i);
        }
        mh_last = taps[c_d * tap_w..(c_d + 1) * tap_w].to_vec();
        // Emit the accepted drafts; t_next is the bonus/correction for next round.
        for i in 0..c_d {
            tokens.push(batch_ids[i + 1]);
        }
        carry_pending = c_d == kv && kv < k;
        let round = SpecRound {
            start_pos: m0 - 1,
            drafts: prop.out_ids[1..].to_vec(),
            margins: prop.margins,
            top1: prop.top1_logits,
            accepts: c_d,
            verified: (c_d + 1).min(kv),
        };
        on_round(trunk, drafter, &round);
        rounds.push(round);
        t = t_next;
    }
    SpecRunOut {
        tokens,
        rounds,
        last_logits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: usize = 8;

    #[derive(Clone)]
    struct MockTrunk {
        committed: Vec<u32>,
        staged: Vec<u32>,
    }

    impl MockTrunk {
        fn new() -> Self {
            Self {
                committed: Vec::new(),
                staged: Vec::new(),
            }
        }

        fn next_logits(seq: &[u32]) -> Vec<f32> {
            let sum: u32 = seq.iter().copied().sum();
            let target = ((sum + seq.len() as u32) % VOCAB as u32) as usize;
            let mut logits = vec![-1.0f32; VOCAB];
            logits[target] = 4.0;
            logits
        }
    }

    impl TrunkOracle for MockTrunk {
        fn tap_width(&self) -> usize {
            2
        }

        fn forward(&mut self, ids: &[u32], start_pos: usize) -> (Vec<f32>, Vec<f32>) {
            assert_eq!(start_pos, self.committed.len());
            let mut taps = Vec::with_capacity(ids.len() * 2);
            for &id in ids {
                self.committed.push(id);
                taps.push(self.committed.len() as f32);
                taps.push(id as f32);
            }
            (Self::next_logits(&self.committed), taps)
        }
    }

    impl TrunkOracleBatched for MockTrunk {
        fn verify_batch(&mut self, ids: &[u32], pos0: usize) -> (Vec<f32>, Vec<f32>) {
            assert_eq!(pos0, self.committed.len());
            assert!(self.staged.is_empty());
            self.staged = self.committed.clone();
            let mut logits = Vec::with_capacity(ids.len() * VOCAB);
            let mut taps = Vec::with_capacity(ids.len() * 2);
            for &id in ids {
                self.staged.push(id);
                logits.extend_from_slice(&Self::next_logits(&self.staged));
                taps.push(self.staged.len() as f32);
                taps.push(id as f32);
            }
            (logits, taps)
        }

        fn commit(&mut self, n_commit: usize) {
            let new_len = self.committed.len() + n_commit;
            self.committed = self.staged[..new_len].to_vec();
            self.staged.clear();
        }
    }

    #[derive(Clone)]
    struct MockDrafter {
        k: usize,
        exact_first: usize,
        commits: Vec<(usize, Vec<f32>)>,
    }

    impl MockDrafter {
        fn new(k: usize, exact_first: usize) -> Self {
            Self {
                k,
                exact_first,
                commits: Vec::new(),
            }
        }
    }

    impl OracleDrafter for MockDrafter {
        fn prime_prefill(&mut self, _taps: &[f32], _s: usize) {}

        fn on_commit(&mut self, tap_row: &[f32], pos: usize) {
            self.commits.push((pos, tap_row.to_vec()));
        }

        fn propose(&mut self, input_token: u32, tap_row: &[f32], _start_pos: usize) -> Proposal {
            // Reconstruct the exact next tokens using only a deterministic rule so we can test
            // zero-accept, partial-accept, full-accept, and budget-truncated carry-pending tails.
            let mut out_ids = Vec::with_capacity(1 + self.k);
            out_ids.push(input_token);
            let mut len = tap_row[0] as u32;
            let mut cur = input_token;
            for slot in 0..self.k {
                len += 1;
                let draft = if slot < self.exact_first {
                    // Use a simple deterministic prediction; exact_first == k hits full accept
                    // when trunk is the matching echo trunk below, or exercises mismatches here.
                    (cur + len) % VOCAB as u32
                } else {
                    (cur + 3) % VOCAB as u32
                };
                out_ids.push(draft);
                cur = draft;
            }
            Proposal {
                out_ids,
                confidence: vec![0.9; self.k],
                margins: vec![1.0; self.k],
                top1_logits: vec![4.0; self.k],
            }
        }
    }

    #[test]
    fn sequential_and_batched_oracle_match_across_accept_regimes_and_budgets() {
        let prompt = [1u32, 2, 3];
        for k in [1usize, 3, 5] {
            for exact_first in [0usize, 1, k] {
                for n_new in [1usize, 2, 4, 7, 11] {
                    let mut t_seq = MockTrunk::new();
                    let mut d_seq = MockDrafter::new(k, exact_first);
                    let mut props_seq = Vec::new();
                    let out_seq = run_spec_greedy(
                        &mut t_seq,
                        &mut d_seq,
                        &prompt,
                        n_new,
                        |_, tok, _| tok,
                        |p| props_seq.push(p.out_ids.clone()),
                    );

                    let mut t_bat = MockTrunk::new();
                    let mut d_bat = MockDrafter::new(k, exact_first);
                    let mut props_bat = Vec::new();
                    let mut round_callbacks = 0usize;
                    let out_bat = run_spec_greedy_batched(
                        &mut t_bat,
                        &mut d_bat,
                        &prompt,
                        n_new,
                        |_, tok, _| tok,
                        |p| props_bat.push(p.out_ids.clone()),
                        |_, _, _| round_callbacks += 1,
                    );

                    assert_eq!(
                        out_seq.tokens, out_bat.tokens,
                        "k={k} exact={exact_first} n={n_new}"
                    );
                    assert_eq!(out_seq.last_logits, out_bat.last_logits);
                    assert_eq!(t_seq.committed, t_bat.committed);
                    assert_eq!(d_seq.commits, d_bat.commits);
                    if n_new == 1 {
                        assert_eq!(props_seq, props_bat);
                        assert_eq!(round_callbacks, 0);
                        assert_eq!(out_bat.rounds.len(), 1);
                        assert_eq!(out_bat.rounds[0].verified, 0);
                    }
                }
            }
        }
    }

    #[test]
    fn budget_truncated_full_accept_carries_pending_without_extra_proposal() {
        // Trunk always predicts (last_id + 1) % VOCAB, and drafter predicts exact +1 chain.
        struct PlusOneTrunk(Vec<u32>);
        impl TrunkOracle for PlusOneTrunk {
            fn tap_width(&self) -> usize {
                1
            }
            fn forward(&mut self, ids: &[u32], start_pos: usize) -> (Vec<f32>, Vec<f32>) {
                assert_eq!(start_pos, self.0.len());
                self.0.extend_from_slice(ids);
                let next = (*self.0.last().unwrap() + 1) % VOCAB as u32;
                let mut logits = vec![-1.0; VOCAB];
                logits[next as usize] = 5.0;
                (logits, ids.iter().map(|&x| x as f32).collect())
            }
        }
        impl TrunkOracleBatched for PlusOneTrunk {
            fn verify_batch(&mut self, ids: &[u32], pos0: usize) -> (Vec<f32>, Vec<f32>) {
                assert_eq!(pos0, self.0.len());
                let mut logits = Vec::with_capacity(ids.len() * VOCAB);
                for &id in ids {
                    let next = (id + 1) % VOCAB as u32;
                    let mut row = vec![-1.0; VOCAB];
                    row[next as usize] = 5.0;
                    logits.extend_from_slice(&row);
                }
                self.0.extend_from_slice(ids);
                (logits, ids.iter().map(|&x| x as f32).collect())
            }
            fn commit(&mut self, n_commit: usize) {
                // Only called with full-accept in this test; keep exact committed len.
                let _ = n_commit;
            }
        }
        struct PlusOneDrafter(usize);
        impl OracleDrafter for PlusOneDrafter {
            fn prime_prefill(&mut self, _taps: &[f32], _s: usize) {}
            fn on_commit(&mut self, _tap_row: &[f32], _pos: usize) {}
            fn propose(
                &mut self,
                input_token: u32,
                _tap_row: &[f32],
                _start_pos: usize,
            ) -> Proposal {
                let mut out_ids = vec![input_token];
                let mut cur = input_token;
                for _ in 0..self.0 {
                    cur = (cur + 1) % VOCAB as u32;
                    out_ids.push(cur);
                }
                Proposal {
                    out_ids,
                    confidence: vec![1.0; self.0],
                    margins: vec![6.0; self.0],
                    top1_logits: vec![5.0; self.0],
                }
            }
        }

        // k = 4 drafts, n_new = 3 => single round with kv = 1 (< k), full accept -> carry_pending
        // emits token 3 without a second proposal.
        let mut props_seq = 0usize;
        let seq = run_spec_greedy(
            &mut PlusOneTrunk(Vec::new()),
            &mut PlusOneDrafter(4),
            &[0],
            3,
            |_, tok, _| tok,
            |_| props_seq += 1,
        );
        let mut props_bat = 0usize;
        let bat = run_spec_greedy_batched(
            &mut PlusOneTrunk(Vec::new()),
            &mut PlusOneDrafter(4),
            &[0],
            3,
            |_, tok, _| tok,
            |_| props_bat += 1,
            |_, _, _| {},
        );
        assert_eq!(seq.tokens, vec![1, 2, 3]);
        assert_eq!(bat.tokens, seq.tokens);
        assert_eq!(props_seq, 1);
        assert_eq!(props_bat, 1);
        assert_eq!(bat.rounds.len(), 1);
        assert_eq!(bat.rounds[0].accepts, 1);
        assert_eq!(bat.rounds[0].verified, 1);
    }

    #[test]
    fn argmax_tie_breaking_and_override_next_hook() {
        assert_eq!(argmax(&[-5.0, -2.0, -2.0, -9.0]), 1);
        assert_eq!(argmax(&[1.0, 1.0, 1.0]), 0);
        // Non-identity override_next forces the emitted sequence identically in both loops.
        let mut t_seq = MockTrunk::new();
        let mut d_seq = MockDrafter::new(3, 2);
        let out_seq = run_spec_greedy(
            &mut t_seq,
            &mut d_seq,
            &[1, 2],
            5,
            |step, tok, _| {
                if step == usize::MAX {
                    7
                } else {
                    (tok + 1) % VOCAB as u32
                }
            },
            |_| {},
        );
        let mut t_bat = MockTrunk::new();
        let mut d_bat = MockDrafter::new(3, 2);
        let out_bat = run_spec_greedy_batched(
            &mut t_bat,
            &mut d_bat,
            &[1, 2],
            5,
            |step, tok, _| {
                if step == usize::MAX {
                    7
                } else {
                    (tok + 1) % VOCAB as u32
                }
            },
            |_| {},
            |_, _, _| {},
        );
        assert_eq!(out_seq.tokens[0], 7);
        assert_eq!(out_seq.tokens, out_bat.tokens);
        assert_eq!(t_seq.committed, t_bat.committed);
    }
}
