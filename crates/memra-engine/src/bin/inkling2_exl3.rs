//! Native single-GPU Inkling EXL3 token server for research. One JSON request per stdin line.
//! Arguments: candidate_dir source_dir context chunk expert_cache_mib. Each request supplies
//! tokens or chat messages and max_tokens. `append:true` continues a token-ID context, `stream:true` emits token IDs.
#[path = "inkling2_exl3/chat_io.rs"]
mod chat_io;
#[path = "inkling2_exl3/prompt_lookup.rs"]
mod prompt_lookup;
#[path = "inkling2_exl3/source.rs"]
mod source;
use memra_engine::inkling2_gpu::{
    Dev, Exl3HostPriorities, Exl3ServingOptions, Head, HostPlanCounters, HostVisitProfile,
    JointExpertProducts, Observer, Route, SessionChunk, SmallBf16Plan, Tap, VisitScoring,
};
use memra_gguf::model_packs::inkling2::exl3::Exl3TextWeights;
use memra_gguf::safetensors::StModel;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Default)]
struct RoutingHistogram {
    layer_picks: Vec<u32>,
    last_slot: Option<u32>,
    // Each value is (selection count, sum of squared routing weights).
    layers: BTreeMap<u32, BTreeMap<u32, (u64, f64)>>,
    invalid: bool,
    /// Per call and slot, every routed expert id in row order (routing_trace requests).
    trace: Option<Vec<(u32, Vec<u32>)>>,
}
impl Observer for RoutingHistogram {
    fn wants(&self, tap: Tap) -> bool {
        matches!(tap, Tap::RouteWeights)
    }
    fn floats(&mut self, slot: u32, tap: Tap, data: &[f32]) {
        if !matches!(tap, Tap::RouteWeights) {
            return;
        }
        if self.last_slot != Some(slot)
            || self.layer_picks.len() != data.len()
            || data.iter().any(|w| !w.is_finite())
        {
            self.invalid = true;
            return;
        }
        let layer = self.layers.entry(slot).or_default();
        for (&id, &weight) in self.layer_picks.iter().zip(data) {
            let totals = layer.entry(id).or_default();
            totals.0 += 1;
            totals.1 += f64::from(weight) * f64::from(weight);
        }
    }
    fn picks(&mut self, slot: u32, ids: &[u32]) {
        self.layer_picks.clear();
        self.layer_picks.extend_from_slice(ids);
        self.last_slot = Some(slot);
        if let Some(trace) = self.trace.as_mut() {
            trace.push((slot, ids.to_vec()));
        }
    }
    fn forced(&mut self, _slot: u32, _rows: usize) -> Option<(Vec<u32>, Vec<f32>)> {
        None
    }
}

fn emit(out: &mut impl Write, value: Value) -> Result<(), String> {
    serde_json::to_writer(&mut *out, &value).map_err(|e| e.to_string())?;
    out.write_all(b"\n")
        .and_then(|()| out.flush())
        .map_err(|e| e.to_string())
}

fn expert_wave_transfer(request: &Value) -> Result<Option<&str>, String> {
    request
        .get("expert_wave_transfer")
        .map(|v| {
            v.as_str()
                .ok_or_else(|| "expert_wave_transfer must be a string".to_owned())
        })
        .transpose()
}

#[derive(Debug, PartialEq)]
enum JointExpertSchedule<'a> {
    Default,
    VisitRetained {
        scoring: VisitScoring,
        transfer: Option<&'a str>,
    },
    Wave {
        retain: bool,
        transfer: Option<&'a str>,
    },
}

fn joint_expert_schedule(request: &Value) -> Result<JointExpertSchedule<'_>, String> {
    let transfer = expert_wave_transfer(request)?;
    match request.get("expert_schedule") {
        None if transfer.is_none() => Ok(JointExpertSchedule::Default),
        None => Err("joint expert_wave_transfer requires expert_schedule".into()),
        Some(value) => match value.as_str() {
            Some("wave") => Ok(JointExpertSchedule::Wave {
                retain: false,
                transfer,
            }),
            Some("visit_retained_wave") => Ok(JointExpertSchedule::VisitRetained {
                scoring: VisitScoring::FourGrants,
                transfer,
            }),
            Some("decayed_visit_retained_wave") => Ok(JointExpertSchedule::VisitRetained {
                scoring: VisitScoring::Decayed,
                transfer,
            }),
            Some("transition_retained_wave") => Ok(JointExpertSchedule::VisitRetained {
                scoring: VisitScoring::Transitions,
                transfer,
            }),
            Some("retained_wave") => Ok(JointExpertSchedule::Wave {
                retain: true,
                transfer,
            }),
            _ => Err("unknown joint decode expert schedule".into()),
        },
    }
}

fn expert_products(req: &Value) -> Result<JointExpertProducts, String> {
    let flag = |key: &str| {
        req.get(key)
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| format!("{key} must be a boolean"))
            })
            .transpose()
            .map(|v| v.unwrap_or(false))
    };
    Ok(JointExpertProducts {
        grouped_expert_products: flag("grouped_expert_products")?,
        mapped_gate_up: flag("mapped_gate_up")?,
    })
}

fn joint_products(
    req: &Value,
    schedule: &JointExpertSchedule<'_>,
) -> Result<JointExpertProducts, String> {
    let products = expert_products(req)?;
    if products != JointExpertProducts::default() && *schedule == JointExpertSchedule::Default {
        return Err("joint expert products require a wave expert_schedule".into());
    }
    Ok(products)
}

#[test]
fn joint_product_modes_match_explicit_wave_settings() {
    let visit = json!({"expert_schedule": "visit_retained_wave"});
    let decay = json!({"expert_schedule": "decayed_visit_retained_wave", "expert_wave_transfer": "overlap_gather_grouped_retained"});
    let wave = joint_expert_schedule(&visit).unwrap();
    let decayed = joint_expert_schedule(&decay).unwrap();
    for grouped in [true, false] {
        for fused in [true, false] {
            let req = json!({"grouped_expert_products":grouped,"mapped_gate_up":fused});
            let expected = JointExpertProducts {
                grouped_expert_products: grouped,
                mapped_gate_up: fused,
            };
            assert_eq!(joint_products(&req, &wave), Ok(expected));
            assert_eq!(joint_products(&req, &decayed), Ok(expected));
            assert_eq!(
                joint_products(&req, &JointExpertSchedule::Default).is_ok(),
                !(grouped || fused)
            );
        }
    }
    assert_eq!(
        joint_products(&json!({}), &wave),
        Ok(JointExpertProducts::default())
    );
    for key in ["mapped_gate_up", "grouped_expert_products"] {
        for value in [Value::Null, json!("true"), json!(1)] {
            assert!(joint_products(&json!({(key):value}), &wave).is_err());
        }
    }
}

#[test]
fn joint_expert_transfers_require_an_explicit_schedule() {
    assert_eq!(
        joint_expert_schedule(&json!({})),
        Ok(JointExpertSchedule::Default)
    );
    assert_eq!(
        joint_expert_schedule(
            &json!({"expert_schedule":"visit_retained_wave", "expert_wave_transfer":"overlap_gather"})
        ),
        Ok(JointExpertSchedule::VisitRetained {
            scoring: VisitScoring::FourGrants,
            transfer: Some("overlap_gather")
        })
    );
    assert_eq!(
        joint_expert_schedule(&json!({"expert_schedule":"decayed_visit_retained_wave"})),
        Ok(JointExpertSchedule::VisitRetained {
            scoring: VisitScoring::Decayed,
            transfer: None
        })
    );
    assert!(joint_expert_schedule(&json!({"expert_wave_transfer":"overlap_gather"})).is_err());
    assert_eq!(
        joint_expert_schedule(&json!({"expert_schedule":"transition_retained_wave",
            "expert_wave_transfer":"overlap_gather_grouped_resident_first"})),
        Ok(JointExpertSchedule::VisitRetained {
            scoring: VisitScoring::Transitions,
            transfer: Some("overlap_gather_grouped_resident_first")
        })
    );
    assert!(
        joint_expert_schedule(&json!({"expert_schedule":"wave","expert_wave_transfer":1})).is_err()
    );
    assert_eq!(
        joint_expert_schedule(
            &json!({"expert_schedule":"wave","expert_wave_transfer":"overlap_gather"})
        ),
        Ok(JointExpertSchedule::Wave {
            retain: false,
            transfer: Some("overlap_gather")
        })
    );
    assert_eq!(
        joint_expert_schedule(&json!({"expert_schedule":"retained_wave"})),
        Ok(JointExpertSchedule::Wave {
            retain: true,
            transfer: None
        })
    );
}

#[derive(Clone, Copy)]
struct RequestCounters {
    hits: u64,
    misses: u64,
    bytes: u64,
    calls: u64,
    ranked_visit_layers: u64,
    transition_hint_layers: u64,
    deferred_retained_bytes: u64,
    deferred_retained_layers: u64,
    pinned_retained_bytes: u64,
    pinned_retained_fills: u64,
    pinned_retained_packs: u64,
    retained_only_split_bytes: u64,
    retained_only_split_layers: u64,
    pinned_retained_prepare_ns: u64,
    pinned_retained_wait_ns: u64,
    host_trips: u64,
    host_pairs: u64,
    host_waves: u64,
    host_batch_calls: u64,
    host_profiled_layers: u64,
    host_feedback_updates: u64,
    host_grouped_gpu_waves: u64,
    banked_upload_waves: u64,
    batched_upload_waves: u64,
    batched_upload_ranges: u64,
    gathered_upload_waves: u64,
    gathered_upload_bytes: u64,
    gathered_file_bytes: u64,
    gathered_file_reads: u64,
    gathered_metadata_waves: u64,
    gathered_metadata_bytes: u64,
    gathered_wait_ns: u64,
    gathered_prepare_ns: u64,
    registered_direct_bytes: u64,
    registered_copy_ranges: u64,
    registered_copy_submissions: u64,
    registered_locked_bytes: u64,
    registered_setup_ns: u64,
    copy_stream_waves: u64,
    first_four_layers: u64,
    host_router: memra_engine::inkling2_gpu::HostRouterCounters,
    first_four_upload_bytes: u64,
    first_four_promoted_bytes: u64,
    routed_product_pairs: u64,
    pregate: [u64; 3],
    mapped_gate_up_tiles: u64,
    compact_rank_folds: u64,
    compact_rank_saved_slots: u64,
    routed_product_groups: u64,
    host_plan: HostPlanCounters,
    host_overlap: memra_engine::inkling2_gpu::HostOverlapCounters,
    host_readback_ns: u64,
    host_compute_ns: u64,
    host_upload_submit_ns: u64,
    host_input_bytes: u64,
    host_output_bytes: u64,
    graph_steps: u64,
    kernel_launches: u64,
    small_bf16_projections: u64,
    grouped_bf16_launches: u64,
    joint_q8_layers: u64,
    window_backup_bytes: u64,
    miss_allocations: u64,
    miss_reuses: u64,
}

impl RequestCounters {
    fn read(route: &Route<'_>) -> Self {
        let (hits, misses, bytes) = route.exl3_cache_stats();
        let (miss_allocations, miss_reuses) = route.exl3_miss_buffer_counts();
        Self {
            hits,
            misses,
            bytes,
            calls: route.exl3_expert_upload_calls(),
            ranked_visit_layers: route.exl3_ranked_visit_layers(),
            transition_hint_layers: route.exl3_transition_hint_layers(),
            deferred_retained_bytes: route.dev.deferred_retained_bytes.get(),
            deferred_retained_layers: route.dev.deferred_retained_layers.get(),
            pinned_retained_bytes: route.dev.pinned_retained_bytes.get(),
            pinned_retained_fills: route.dev.pinned_retained_fills.get(),
            pinned_retained_packs: route.dev.pinned_retained_packs.get(),
            retained_only_split_bytes: route.dev.retained_only_split_bytes.get(),
            retained_only_split_layers: route.dev.retained_only_split_layers.get(),
            pinned_retained_prepare_ns: route.dev.pinned_retained_prepare_ns.get(),
            pinned_retained_wait_ns: route.dev.pinned_retained_wait_ns.get(),
            window_backup_bytes: route.dev.window_backup_bytes.get(),
            host_trips: route.dev.round_trips.get(),
            host_pairs: route.dev.host_expert_pairs.get(),
            host_waves: route.dev.host_expert_waves.get(),
            host_batch_calls: route.dev.host_expert_batch_calls.get(),
            host_profiled_layers: route.dev.host_prefill_profiled_layers.get(),
            host_feedback_updates: route.dev.host_prefill_feedback_updates.get(),
            host_grouped_gpu_waves: route.dev.host_grouped_gpu_waves.get(),
            banked_upload_waves: route.dev.banked_upload_waves.get(),
            batched_upload_waves: route.dev.batched_upload_waves.get(),
            batched_upload_ranges: route.dev.batched_upload_ranges.get(),
            gathered_upload_waves: route.dev.gathered_upload_waves.get(),
            gathered_upload_bytes: route.dev.gathered_upload_bytes.get(),
            gathered_file_bytes: route.dev.gathered_file_bytes.get(),
            gathered_file_reads: route.dev.gathered_file_reads.get(),
            gathered_metadata_waves: route.dev.gathered_metadata_waves.get(),
            gathered_metadata_bytes: route.dev.gathered_metadata_bytes.get(),
            gathered_wait_ns: route.dev.gathered_wait_ns.get(),
            gathered_prepare_ns: route.dev.gathered_prepare_ns.get(),
            registered_direct_bytes: route.dev.registered_direct_bytes.get(),
            registered_copy_ranges: route.dev.registered_copy_ranges.get(),
            registered_copy_submissions: route.dev.registered_copy_submissions.get(),
            registered_locked_bytes: route.dev.registered_locked_bytes.get(),
            registered_setup_ns: route.dev.registered_setup_ns.get(),
            copy_stream_waves: route.dev.copy_stream_waves.get(),
            first_four_layers: route.dev.first_four_layers.get(),
            host_router: route.dev.host_router_counters.get(),
            first_four_upload_bytes: route.dev.first_four_upload_bytes.get(),
            first_four_promoted_bytes: route.dev.first_four_promoted_bytes.get(),
            routed_product_pairs: route.dev.routed_product_pairs.get(),
            pregate: [
                route.dev.pregate_hits8.get(),
                route.dev.pregate_hits16.get(),
                route.dev.pregate_total.get(),
            ],
            mapped_gate_up_tiles: route.dev.mapped_gate_up_tiles.get(),
            compact_rank_folds: route.dev.compact_rank_folds.get(),
            compact_rank_saved_slots: route.dev.compact_rank_saved_slots.get(),
            routed_product_groups: route.dev.routed_product_groups.get(),
            host_plan: route.dev.host_plan.get(),
            host_overlap: route.dev.host_overlap.get(),
            host_readback_ns: route.dev.host_expert_readback_ns.get(),
            host_compute_ns: route.dev.host_expert_compute_ns.get(),
            host_upload_submit_ns: route.dev.host_expert_upload_submit_ns.get(),
            host_input_bytes: route.dev.host_expert_input_bytes.get(),
            host_output_bytes: route.dev.host_expert_output_bytes.get(),
            graph_steps: route.graph_steps.get(),
            kernel_launches: route.dev.launches.get(),
            small_bf16_projections: route.dev.small_bf16_projections.get(),
            grouped_bf16_launches: route.dev.grouped_bf16_launches.get(),
            joint_q8_layers: route.dev.joint_q8_layers.get(),
            miss_allocations,
            miss_reuses,
        }
    }

    fn since(self, earlier: Self) -> Value {
        let mut counters = json!({
            "expert_cache_hits": self.hits-earlier.hits,
            "expert_cache_misses": self.misses-earlier.misses,
            "expert_upload_bytes": self.bytes-earlier.bytes,
            "expert_upload_calls": self.calls-earlier.calls,
            "ranked_visit_layers": self.ranked_visit_layers-earlier.ranked_visit_layers,
            "transition_hint_layers": self.transition_hint_layers-earlier.transition_hint_layers,
            "deferred_retained_bytes": self.deferred_retained_bytes-earlier.deferred_retained_bytes,
            "deferred_retained_layers": self.deferred_retained_layers-earlier.deferred_retained_layers,
            "router_host_round_trips": self.host_trips-earlier.host_trips,
            "graph_decode_steps": self.graph_steps-earlier.graph_steps,
            "kernel_launches": self.kernel_launches-earlier.kernel_launches,
            "window_backup_bytes": self.window_backup_bytes-earlier.window_backup_bytes,
            "paged_miss_buffer_allocations": self.miss_allocations-earlier.miss_allocations,
            "paged_miss_buffer_reuses": self.miss_reuses-earlier.miss_reuses,
        });
        if self.first_four_layers != earlier.first_four_layers {
            counters["first_four_layers"] =
                json!(self.first_four_layers - earlier.first_four_layers);
            counters["first_four_upload_bytes"] =
                json!(self.first_four_upload_bytes - earlier.first_four_upload_bytes);
            counters["first_four_promoted_bytes"] =
                json!(self.first_four_promoted_bytes - earlier.first_four_promoted_bytes);
        }
        let (r, p) = (self.host_router, earlier.host_router);
        if r.layers != p.layers {
            counters["host_router_layers"] = json!(r.layers - p.layers);
            counters["host_router_pack_bytes"] = json!(r.packed_bytes - p.packed_bytes);
            counters["host_router_pack_ns"] = json!(r.pack_ns - p.pack_ns);
            counters["host_router_readback_ns"] = json!(r.readback_ns - p.readback_ns);
            counters["host_router_compute_ns"] = json!(r.compute_ns - p.compute_ns);
            counters["host_router_upload_submit_ns"] =
                json!(r.upload_submit_ns - p.upload_submit_ns);
        }
        if self.banked_upload_waves != earlier.banked_upload_waves {
            counters["banked_upload_waves"] =
                json!(self.banked_upload_waves - earlier.banked_upload_waves);
            counters["copy_stream_waves"] =
                json!(self.copy_stream_waves - earlier.copy_stream_waves);
        }
        if self.gathered_upload_waves != earlier.gathered_upload_waves {
            counters["gathered_upload_waves"] =
                json!(self.gathered_upload_waves - earlier.gathered_upload_waves);
            counters["gathered_upload_bytes"] =
                json!(self.gathered_upload_bytes - earlier.gathered_upload_bytes);
            if self.gathered_file_reads != earlier.gathered_file_reads {
                counters["gathered_file_bytes"] =
                    json!(self.gathered_file_bytes - earlier.gathered_file_bytes);
                counters["gathered_file_reads"] =
                    json!(self.gathered_file_reads - earlier.gathered_file_reads);
            }
            counters["gathered_metadata_waves"] =
                json!(self.gathered_metadata_waves - earlier.gathered_metadata_waves);
            counters["gathered_metadata_bytes"] =
                json!(self.gathered_metadata_bytes - earlier.gathered_metadata_bytes);
            counters["gathered_wait_ns"] = json!(self.gathered_wait_ns - earlier.gathered_wait_ns);
            counters["gathered_prepare_ns"] =
                json!(self.gathered_prepare_ns - earlier.gathered_prepare_ns);
        }
        if self.retained_only_split_layers != earlier.retained_only_split_layers {
            counters["retained_only_split_bytes"] =
                json!(self.retained_only_split_bytes - earlier.retained_only_split_bytes);
            counters["retained_only_split_layers"] =
                json!(self.retained_only_split_layers - earlier.retained_only_split_layers);
        }
        if self.pinned_retained_fills != earlier.pinned_retained_fills {
            counters["pinned_retained_bytes"] =
                json!(self.pinned_retained_bytes - earlier.pinned_retained_bytes);
            counters["pinned_retained_fills"] =
                json!(self.pinned_retained_fills - earlier.pinned_retained_fills);
            counters["pinned_retained_packs"] =
                json!(self.pinned_retained_packs - earlier.pinned_retained_packs);
            counters["pinned_retained_prepare_ns"] =
                json!(self.pinned_retained_prepare_ns - earlier.pinned_retained_prepare_ns);
            counters["pinned_retained_wait_ns"] =
                json!(self.pinned_retained_wait_ns - earlier.pinned_retained_wait_ns);
        }
        if self.small_bf16_projections != earlier.small_bf16_projections {
            counters["small_bf16_projections"] =
                json!(self.small_bf16_projections - earlier.small_bf16_projections);
        }
        if self.joint_q8_layers != earlier.joint_q8_layers {
            counters["joint_q8_layers"] = json!(self.joint_q8_layers - earlier.joint_q8_layers);
        }
        if self.grouped_bf16_launches != earlier.grouped_bf16_launches {
            counters["grouped_bf16_launches"] =
                json!(self.grouped_bf16_launches - earlier.grouped_bf16_launches);
        }
        if self.batched_upload_waves != earlier.batched_upload_waves {
            counters["batched_upload_waves"] =
                json!(self.batched_upload_waves - earlier.batched_upload_waves);
            counters["batched_upload_ranges"] =
                json!(self.batched_upload_ranges - earlier.batched_upload_ranges);
        }
        if self.registered_copy_submissions != earlier.registered_copy_submissions {
            counters["registered_direct_bytes"] =
                json!(self.registered_direct_bytes - earlier.registered_direct_bytes);
            counters["registered_copy_ranges"] =
                json!(self.registered_copy_ranges - earlier.registered_copy_ranges);
            counters["registered_copy_submissions"] =
                json!(self.registered_copy_submissions - earlier.registered_copy_submissions);
        }
        if self.registered_locked_bytes != earlier.registered_locked_bytes {
            counters["registered_locked_bytes"] =
                json!(self.registered_locked_bytes - earlier.registered_locked_bytes);
            counters["registered_setup_ns"] =
                json!(self.registered_setup_ns - earlier.registered_setup_ns);
        }
        if self.compact_rank_folds != earlier.compact_rank_folds {
            counters["compact_rank_folds"] =
                json!(self.compact_rank_folds - earlier.compact_rank_folds);
            counters["compact_rank_saved_slots"] =
                json!(self.compact_rank_saved_slots - earlier.compact_rank_saved_slots);
        }
        if self.mapped_gate_up_tiles != earlier.mapped_gate_up_tiles {
            counters["mapped_gate_up_tiles"] =
                json!(self.mapped_gate_up_tiles - earlier.mapped_gate_up_tiles);
        }
        if self.pregate[2] != earlier.pregate[2] {
            counters["pregate_hits8"] = json!(self.pregate[0] - earlier.pregate[0]);
            counters["pregate_hits16"] = json!(self.pregate[1] - earlier.pregate[1]);
            counters["pregate_total"] = json!(self.pregate[2] - earlier.pregate[2]);
        }
        if self.routed_product_groups != earlier.routed_product_groups {
            counters["routed_product_groups"] =
                json!(self.routed_product_groups - earlier.routed_product_groups);
            counters["routed_product_pairs"] =
                json!(self.routed_product_pairs - earlier.routed_product_pairs);
        }
        if self.host_pairs != earlier.host_pairs {
            if self.host_grouped_gpu_waves != earlier.host_grouped_gpu_waves {
                counters["host_expert_grouped_gpu_waves"] =
                    json!(self.host_grouped_gpu_waves - earlier.host_grouped_gpu_waves);
            }
            let overlap = self.host_overlap;
            let prior_overlap = earlier.host_overlap;
            if overlap.calls != prior_overlap.calls {
                counters["host_expert_early_calls"] = json!(overlap.calls - prior_overlap.calls);
                counters["host_expert_compute_before_join_ns"] =
                    json!(overlap.before_join_ns - prior_overlap.before_join_ns);
                counters["host_expert_join_wait_ns"] =
                    json!(overlap.join_wait_ns - prior_overlap.join_wait_ns);
                let buckets = overlap
                    .by_misses
                    .iter()
                    .zip(prior_overlap.by_misses)
                    .map(|(now, prior)| {
                        json!({
                            "calls": now.calls - prior.calls,
                            "compute_ns": now.compute_ns - prior.compute_ns,
                            "compute_before_join_ns": now.before_join_ns - prior.before_join_ns,
                            "join_wait_ns": now.join_wait_ns - prior.join_wait_ns,
                        })
                    })
                    .collect::<Vec<_>>();
                counters["host_expert_by_gpu_misses_0_1_2_3plus"] = json!(buckets);
            }
            let plan = self.host_plan;
            let prior = earlier.host_plan;
            if plan.calls != prior.calls {
                counters["host_plan"] = json!({"calls":plan.calls-prior.calls,"changed":plan.changed-prior.changed,
                    "elapsed_ns":plan.elapsed_ns-prior.elapsed_ns,"baseline_gpu_bytes":plan.baseline_gpu-prior.baseline_gpu,
                    "selected_gpu_bytes":plan.selected_gpu-prior.selected_gpu,"observed_gpu_bytes":plan.observed_gpu-prior.observed_gpu,
                    "baseline_host_bytes":plan.baseline_host-prior.baseline_host,"selected_host_bytes":plan.selected_host-prior.selected_host});
            }
            counters["host_expert_pairs"] = json!(self.host_pairs - earlier.host_pairs);
            counters["host_expert_waves"] = json!(self.host_waves - earlier.host_waves);
            if self.host_batch_calls != earlier.host_batch_calls {
                counters["host_expert_batch_calls"] =
                    json!(self.host_batch_calls - earlier.host_batch_calls);
            }
            counters["host_expert_readback_ns"] =
                json!(self.host_readback_ns - earlier.host_readback_ns);
            counters["host_expert_compute_ns"] =
                json!(self.host_compute_ns - earlier.host_compute_ns);
            if self.host_profiled_layers > earlier.host_profiled_layers {
                counters["host_prefill_profiled_layers"] =
                    json!(self.host_profiled_layers - earlier.host_profiled_layers);
                counters["host_prefill_feedback_updates"] =
                    json!(self.host_feedback_updates - earlier.host_feedback_updates);
            }
            counters["host_expert_upload_submit_ns"] =
                json!(self.host_upload_submit_ns - earlier.host_upload_submit_ns);
            counters["host_expert_input_bytes"] =
                json!(self.host_input_bytes - earlier.host_input_bytes);
            counters["host_expert_output_bytes"] =
                json!(self.host_output_bytes - earlier.host_output_bytes);
        }
        counters
    }
}

/// Request `residency_bonus` (default 0: exact routing): the selection-key bonus of VRAM-resident
/// experts for this decode, in 0..=1. Lossy above 0.
fn residency_bonus(req: &Value) -> Result<f32, String> {
    let Some(v) = req.get("residency_bonus") else {
        return Ok(0.0);
    };
    let b = v.as_f64().ok_or("residency_bonus must be a number")?;
    if !(0.0..=1.0).contains(&b) {
        return Err("residency_bonus must be within 0..=1".into());
    }
    Ok(b as f32)
}

fn single_decode_host_limit(req: &Value) -> Result<Option<usize>, String> {
    req.get("single_decode_host_ranks")
        .map(|value| {
            value
                .as_u64()
                .filter(|&limit| limit <= 8)
                .map(|limit| limit as usize)
                .ok_or_else(|| {
                    "single_decode_host_ranks must be an integer from 0 to 8".to_string()
                })
        })
        .transpose()
}

#[test]
fn request_decode_rank_limit_accepts_explicit_zero_and_rejects_invalid_values() {
    assert_eq!(single_decode_host_limit(&json!({})), Ok(None));
    for limit in 0..=8 {
        assert_eq!(
            single_decode_host_limit(&json!({"single_decode_host_ranks":limit})),
            Ok(Some(limit))
        );
    }
    for invalid in [json!(-1), json!(9), json!(1.5), json!("1"), Value::Null] {
        assert!(single_decode_host_limit(&json!({"single_decode_host_ranks":invalid})).is_err());
    }
}

fn request_grid_size(req: &Value, field: &str) -> Result<Option<usize>, String> {
    req.get(field)
        .map(|value| {
            value
                .as_u64()
                .filter(|n| (1..=65535).contains(n))
                .map(|n| n as usize)
                .ok_or_else(|| format!("{field} must be an integer from 1 to 65535"))
        })
        .transpose()
}

#[test]
fn expert_wave_pair_tile_accepts_only_positive_driver_grid_sizes() {
    assert_eq!(
        request_grid_size(&json!({}), "expert_wave_pair_tile"),
        Ok(None)
    );
    for n in [1, 64, 1024, 65535] {
        assert_eq!(
            request_grid_size(&json!({"expert_wave_pair_tile":n}), "expert_wave_pair_tile"),
            Ok(Some(n))
        );
    }
    for invalid in [
        json!(0),
        json!(65536),
        json!(-1),
        json!(0.5),
        json!("1"),
        Value::Null,
    ] {
        assert!(
            request_grid_size(
                &json!({"expert_wave_pair_tile":invalid}),
                "expert_wave_pair_tile"
            )
            .is_err()
        );
    }
}

fn host_prefill_max_uses(req: &Value) -> Result<Option<usize>, String> {
    req.get("host_prefill_max_uses")
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| "host_prefill_max_uses must be a nonnegative integer".to_owned())
        })
        .transpose()
}

fn positive_request_bytes(req: &Value, name: &str) -> Result<Option<std::num::NonZeroU64>, String> {
    req.get(name)
        .map(|v| {
            v.as_u64()
                .and_then(std::num::NonZeroU64::new)
                .ok_or_else(|| format!("{name} must be a positive integer"))
        })
        .transpose()
}

fn host_visit_profile(req: &Value) -> Result<Option<HostVisitProfile>, String> {
    let Some(v) = req.get("host_prefill_visit_profile") else {
        return Ok(None);
    };
    let bandwidth = positive_request_bytes(v, "copy_bytes_per_second")?
        .ok_or("host_prefill_visit_profile requires copy_bytes_per_second")?;
    let curve = |name: &str| {
        serde_json::from_value::<[u32; 8]>(v[name].clone())
            .map_err(|e| format!("host_prefill_visit_profile.{name}: {e}"))
    };
    let initial = v
        .get("initial_scale_milli")
        .map(|x| serde_json::from_value::<u32>(x.clone()))
        .transpose()
        .map_err(|e| format!("initial_scale_milli: {e}"))?
        .unwrap_or(1000);
    let adaptive = v
        .get("adaptive")
        .map(|x| x.as_bool().ok_or("adaptive must be a boolean"))
        .transpose()?
        .unwrap_or(true);
    HostVisitProfile::new(
        bandwidth,
        [curve("visit_ns_3bit")?, curve("visit_ns_4bit")?],
        initial,
        adaptive,
    )
    .map(Some)
    .map_err(String::from)
}

#[test]
fn host_visit_profile_validates_calibration_geometry() {
    let field = "host_prefill_visit_profile";
    assert!(host_visit_profile(&json!({})).unwrap().is_none());
    let mut params = json!({"copy_bytes_per_second": 50_000_000_000u64, "visit_ns_3bit": [1,2,3,4,5,6,7,8], "visit_ns_4bit": [2,3,4,5,6,7,8,9]});
    assert!(
        host_visit_profile(&json!({(field):params}))
            .unwrap()
            .is_some()
    );
    for (key, bad) in [
        ("copy_bytes_per_second", json!(0)),
        ("initial_scale_milli", json!(0)),
        ("adaptive", json!("true")),
        ("visit_ns_3bit", json!([1, 2])),
        ("visit_ns_4bit", json!([1, 2, 3, 4, 5, 6, 7, 1])),
    ] {
        let previous = params[key].take();
        params[key] = bad;
        assert!(host_visit_profile(&json!({(field):params})).is_err());
        if previous == Value::Null {
            params.as_object_mut().unwrap().remove(key);
        } else {
            params[key] = previous;
        }
    }
}

#[test]
fn host_prefill_byte_settings_decode_positive_limits_without_clipping() {
    for name in [
        "host_prefill_cpu_bytes_per_pair",
        "host_prefill_overlap_output_bytes",
    ] {
        assert_eq!(positive_request_bytes(&json!({}), name), Ok(None));
        for v in [1, 2_097_152, 20_417_274, u64::MAX] {
            assert_eq!(
                positive_request_bytes(&json!({(name):v}), name)
                    .unwrap()
                    .unwrap()
                    .get(),
                v
            );
        }
        for v in [json!(0), json!(-1), json!(2.1), json!("100"), Value::Null] {
            assert!(positive_request_bytes(&json!({(name):v}), name).is_err());
        }
    }
}

#[test]
fn host_prefill_max_uses_keeps_absent_and_zero_distinct() {
    assert_eq!(host_prefill_max_uses(&json!({})), Ok(None));
    for n in [0, 1, 2, 4, 15] {
        assert_eq!(
            host_prefill_max_uses(&json!({"host_prefill_max_uses":n})),
            Ok(Some(n))
        );
    }
    for invalid in [json!(-1), json!(0.25), json!("4"), Value::Null] {
        assert!(host_prefill_max_uses(&json!({"host_prefill_max_uses":invalid})).is_err());
    }
}

fn optional_bool(req: &Value, key: &str) -> Result<Option<bool>, String> {
    req.get(key)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| format!("{key} must be a boolean"))
        })
        .transpose()
}

fn segmented_uploads(req: &Value) -> Result<Option<bool>, String> {
    optional_bool(req, "segmented_uploads")
}

#[test]
fn router_shortlist_defaults_and_overrides() {
    for default in [true, false] {
        let select =
            |req: &Value| optional_bool(req, "router_shortlist").map(|v| v.unwrap_or(default));
        assert_eq!(select(&json!({})), Ok(default));
        for value in [false, true] {
            assert_eq!(select(&json!({"router_shortlist": value})), Ok(value));
        }
        for invalid in [Value::Null, json!("true"), json!(1)] {
            assert!(select(&json!({"router_shortlist": invalid})).is_err());
        }
    }
}

#[test]
fn segmented_uploads_distinguishes_launch_default_and_request_overrides() {
    assert_eq!(segmented_uploads(&json!({})), Ok(None));
    for value in [true, false] {
        assert_eq!(
            segmented_uploads(&json!({"segmented_uploads": value})),
            Ok(Some(value))
        );
    }
    for value in [Value::Null, json!(1), json!("true")] {
        assert!(segmented_uploads(&json!({"segmented_uploads": value})).is_err());
    }
}

fn configure_prefill(route: &mut Route<'_>, req: &Value) -> Result<(), String> {
    let reuse = req
        .get("reuse_staged_prefill")
        .map(|value| {
            value
                .as_bool()
                .ok_or("reuse_staged_prefill must be a boolean")
        })
        .transpose()?;
    let segmented = segmented_uploads(req)?;
    let major = req
        .get("expert_major_prefill")
        .map(|v| v.as_bool().ok_or("expert_major_prefill must be a boolean"))
        .transpose()?
        .unwrap_or(false);
    route.dev.set_expert_prefill_for_request(reuse, major)?;
    route
        .dev
        .set_expert_wave_transfer(expert_wave_transfer(req)?)?;
    let products = expert_products(req)?;
    route
        .dev
        .set_grouped_expert_products_for_request(products.grouped_expert_products)?;
    route
        .dev
        .set_mapped_gate_up_for_request(products.mapped_gate_up);
    route.set_convolution_row_tile(
        request_grid_size(req, "convolution_row_tile")?.unwrap_or(0) as u16
    );
    route.set_expert_wave_pair_tile(request_grid_size(req, "expert_wave_pair_tile")?)?;
    route.set_compact_rank_target(request_grid_size(req, "compact_rank_target")?)?;
    route.set_host_prefill_max_uses(host_prefill_max_uses(req)?)?;
    route.set_host_prefill_cpu_bytes_per_pair(positive_request_bytes(
        req,
        "host_prefill_cpu_bytes_per_pair",
    )?)?;
    route.set_host_prefill_visit_profile(host_visit_profile(req)?)?;
    route.set_host_prefill_overlap(
        positive_request_bytes(req, "host_prefill_overlap_output_bytes")?,
        request_grid_size(req, "host_prefill_single_call_limit")?,
    )?;
    let host_batches = req
        .get("host_prefill_expert_batches")
        .map(|v| {
            v.as_bool()
                .ok_or("host_prefill_expert_batches must be a boolean")
        })
        .transpose()?
        .unwrap_or(false);
    route.set_host_prefill_expert_batches(host_batches)?;
    route.dev.set_segmented_uploads_for_request(segmented);
    Ok(())
}

fn probe_suffix(route: &mut Route<'_>, req: &Value) -> Result<Value, String> {
    let position = req["position"]
        .as_u64()
        .ok_or("suffix probe requires its expected position")?;
    if position != route.position {
        return Err("suffix probe prefix position mismatch".into());
    }
    let ids: Vec<u32> =
        serde_json::from_value(req["probe_suffix"].clone()).map_err(|e| e.to_string())?;
    let number = |key: &str| {
        req[key]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("suffix probe requires {key}"))
    };
    let width = number("prefill_chunk")?;
    let count = number("max_tokens")?;
    let logits = req
        .get("last_logits")
        .map(|v| v.as_bool().ok_or("last_logits must be a boolean"))
        .transpose()?
        .unwrap_or(false);
    configure_prefill(route, req)?;
    // All repetitions use the fixed expert placement, including their decode steps.
    route.configure_decode_slots(false, true);
    let initial = RequestCounters::read(route);
    let score_rows = req
        .get("packed_score_rows")
        .map(|_| number("packed_score_rows"))
        .transpose()?;
    let timed =
        route.with_packed_score_rows(score_rows, |route| route.probe_suffix(&ids, width, count))?;
    let mut event = json!({"event":"suffix_probe","packed_score_rows":score_rows.unwrap_or(route.account.attention_score_rows),"position":route.position,"prompt_tokens":ids.len(),"tokens":timed.tokens,
        "ttft_s":timed.first_token_s,"elapsed_s":timed.elapsed_s,"saved_convolution_bytes":timed.saved_convolution_bytes,"saved_window_bytes":timed.saved_window_bytes,
        "counters":RequestCounters::read(route).since(initial)});
    if logits {
        event["last_logits"] = json!(route.last_logits()?);
    }
    Ok(event)
}

fn serve(
    route: &mut Route<'_>,
    eos: u32,
    vocab: u32,
    req: &Value,
    ids: &[u32],
    chat: Option<&chat_io::Chat>,
    out: &mut impl Write,
) -> Result<(), String> {
    let count = usize::try_from(
        req.get("max_tokens")
            .and_then(Value::as_u64)
            .ok_or("expected nonnegative max_tokens")?,
    )
    .map_err(|_| "max_tokens exceeds this platform")?;
    let append = req.get("append").and_then(Value::as_bool).unwrap_or(false);
    configure_prefill(route, req)?;
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let logits = req
        .get("last_logits")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if logits && count == 0 {
        return Err("last_logits requires at least one generated token".into());
    }
    let ignore_eos = req
        .get("ignore_eos")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let base = if append { route.position as usize } else { 0 };
    if ids.is_empty()
        || ids.iter().any(|x| *x >= vocab)
        || base
            .checked_add(ids.len())
            .and_then(|n| n.checked_add(count.saturating_sub(1)))
            .is_none_or(|end| end > route.context)
    {
        return Err("request has invalid token ids or exceeds the context".into());
    }
    let prefill_chunk = match req.get("prefill_chunk") {
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0 && n <= route.chunk)
            .ok_or("prefill_chunk is outside the reserved workspace")?,
        None => route.chunk,
    };
    let read_switch = |key: &str, default| {
        req.get(key)
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| format!("{key} must be a boolean"))
            })
            .transpose()
            .map(|v| v.unwrap_or(default))
    };
    let lookup_requested = read_switch("prompt_lookup", false)?;
    route.configure_decode_slots(
        read_switch("decode_cache", true)?,
        read_switch("cold_decode_cache", false)?,
    );
    let want_trace = req
        .get("routing_trace")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut routing = (req
        .get("routing_histogram")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || want_trace)
        .then(|| RoutingHistogram {
            trace: want_trace.then(Vec::new),
            ..Default::default()
        });
    let start = Instant::now();
    // Speculative rows cannot contribute to an actual-route histogram or replace the last plain head.
    let mut lookup =
        (lookup_requested && count > 1 && route.chunk > 1 && routing.is_none() && !logits)
            .then(|| prompt_lookup::History::new(ids));
    let mut lookup_widths = [0usize; prompt_lookup::MAX_PROPOSALS + 1];
    let mut accepted_proposals = 0;
    let initial = RequestCounters::read(route);
    let mut after_prefill = None;
    if !append {
        route.reset()?;
    }
    let mut generated = Vec::new();
    let mut response = chat.map(chat_io::Chat::response);
    let mut first = None;
    let mut stop = "length";
    for (i, batch) in ids.chunks(prefill_chunk).enumerate() {
        let last = i + 1 == ids.len().div_ceil(prefill_chunk);
        let result = route.forward(
            batch,
            if last && count > 0 {
                Head::LastArgmax
            } else {
                Head::None
            },
            routing.as_mut().map(|hist| hist as &mut dyn Observer),
        )?;
        if last && count > 0 {
            let mut block = vec![result.argmax[0]];
            'decode: loop {
                for token in block.drain(..) {
                    let elapsed = start.elapsed().as_secs_f64();
                    first.get_or_insert(elapsed);
                    generated.push(token);
                    if let Some(history) = &mut lookup {
                        history.push(token);
                    }
                    let deltas = response.as_mut().map(|r| r.push(token, stream));
                    if stream {
                        let mut event = json!({"event":"token","id":token,"elapsed_s":elapsed});
                        if let Some(deltas) = deltas.filter(|v| !v.is_empty()) {
                            event["deltas"] = json!(deltas);
                        }
                        emit(out, event)?;
                    }
                    if generated.len() == 1 {
                        after_prefill = Some(RequestCounters::read(route));
                    }
                    if token == eos && !ignore_eos {
                        stop = "eos";
                        break 'decode;
                    }
                }
                let remaining = count - generated.len();
                if remaining == 0 {
                    break;
                }
                let anchor = *generated.last().unwrap();
                if let Some(history) = &lookup {
                    let proposals = history.draft((remaining - 1).min(route.chunk - 1));
                    lookup_widths[proposals.len()] += 1;
                    if !proposals.is_empty() {
                        let mut inputs = Vec::with_capacity(proposals.len() + 1);
                        inputs.push(anchor);
                        inputs.extend(&proposals);
                        block = route.verify_greedy(&inputs, (!ignore_eos).then_some(eos))?;
                        accepted_proposals += proposals
                            .iter()
                            .zip(&block)
                            .take_while(|(a, b)| a == b)
                            .count();
                        continue;
                    }
                }
                block.push(
                    route
                        .decode_token(
                            anchor,
                            routing.as_mut().map(|hist| hist as &mut dyn Observer),
                        )?
                        .argmax[0],
                );
            }
        }
    }
    route.dev.sync()?;
    let elapsed = start.elapsed().as_secs_f64();
    let now = RequestCounters::read(route);
    let boundary = after_prefill.unwrap_or(now);
    let decode_rate = first.and_then(|s| {
        (generated.len() > 1 && elapsed > s).then(|| (generated.len() - 1) as f64 / (elapsed - s))
    });
    let mut done = json!({"event":"done","tokens":generated,"prompt_tokens":ids.len(),"starting_position":base,
        "stop_reason":stop,"ttft_s":first,"elapsed_s":elapsed,"decode_tok_s":decode_rate,"phase_counters":{"prefill":boundary.since(initial),"decode":now.since(boundary)}});
    done.as_object_mut()
        .unwrap()
        .extend(now.since(initial).as_object().unwrap().clone());
    if lookup_requested {
        done["prompt_lookup"] = json!({"active":lookup.is_some(), "calls_by_proposal_width":lookup_widths,
            "accepted_proposals":accepted_proposals});
    }
    if let Some(hist) = routing {
        if hist.invalid {
            return Err("invalid routed weight histogram".into());
        }
        done["routing_histogram"] = json!(hist.layers);
        if let Some(trace) = &hist.trace {
            done["routing_trace"] = json!(trace);
            done["prompt_ids"] = json!(ids);
        }
    }
    if logits {
        done["last_logits"] = json!(route.last_logits()?);
    }
    if let Some(response) = response {
        let (message, deltas) = response.finish(stream);
        done["message"] = message;
        if !deltas.is_empty() {
            done["deltas"] = json!(deltas);
        }
    }
    emit(out, done)
}

fn parse_session_contexts(csv: &str, maximum: usize) -> Result<Vec<usize>, String> {
    let contexts = csv
        .split(',')
        .map(|text| {
            let n = text
                .parse::<usize>()
                .map_err(|_| format!("invalid session context {text:?}"))?;
            if n == 0 || n > maximum {
                return Err(format!("session context {n} is outside 1..={maximum}"));
            }
            Ok(n)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if contexts[0] != maximum {
        return Err(format!(
            "first session context must equal CONTEXT ({maximum})"
        ));
    }
    Ok(contexts)
}

#[test]
fn session_contexts_validate_primary_and_all_secondary_limits() {
    assert_eq!(parse_session_contexts("128", 128).unwrap(), [128]);
    assert_eq!(
        parse_session_contexts("128,4,128", 128).unwrap(),
        [128, 4, 128]
    );
    for csv in ["", "128,", "128,0", "64,64", "128,129", "128,abc"] {
        assert!(parse_session_contexts(csv, 128).is_err(), "{csv}");
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 2 && args[0] == "--chat-codec" {
        let chat = chat_io::Chat::load(&PathBuf::from(&args[1]))?;
        let mut out = io::stdout().lock();
        for line in io::stdin().lock().lines() {
            let req = serde_json::from_str::<Value>(&line?).map_err(|e| e.to_string());
            let result = req.and_then(|r| {
                if let Some(ids) = r.get("decode_tokens") {
                    let ids = serde_json::from_value::<Vec<u32>>(ids.clone())
                        .map_err(|e| e.to_string())?;
                    let stream = r["stream"] == true;
                    let mut response = chat.response();
                    let mut frames = Vec::new();
                    for (position, token) in ids.into_iter().enumerate() {
                        let deltas = response.push(token, stream);
                        if !deltas.is_empty() {
                            frames.push(json!({"position":position,"deltas":deltas}));
                        }
                    }
                    let (message, tail) = response.finish(stream);
                    let mut decoded = json!({"event":"decoded","message":message});
                    if stream {
                        decoded["frames"] = json!(frames);
                        decoded["deltas"] = json!(tail);
                    }
                    return Ok(decoded);
                }
                let (text, tokens) = chat.prompt(&r)?;
                Ok(json!({"event":"rendered","text":text,"tokens":tokens}))
            });
            match result {
                Ok(event) => emit(&mut out, event)?,
                Err(message) => emit(&mut out, json!({"event":"error","message":message}))?,
            }
        }
        return Ok(());
    }
    let flag = args.first().and_then(|value| value.to_str());
    let inspect = flag == Some("--inspect-model");
    let pack = flag == Some("--pack-source");
    let valid = match flag {
        Some("--inspect-model") => args.len() == 2,
        Some("--pack-source") => args.len() == 3,
        Some("--chat-codec") => false, // The two-argument codec returned above.
        _ => (5..=6).contains(&args.len()) || (args.len() == 7 && args[5] == "--session-contexts"),
    };
    if !valid {
        return Err("usage: inkling2-exl3 CANDIDATE_DIR SOURCE_DIR CONTEXT CHUNK EXPERT_CACHE_MIB [SESSIONS | --session-contexts LIMIT0,LIMIT1,...]\n       inkling2-exl3 --model CANDIDATE_DIR CONTEXT CHUNK EXPERT_CACHE_MIB [SESSIONS | --session-contexts LIMIT0,LIMIT1,...]\n       inkling2-exl3 --pack-source CANDIDATE_DIR SOURCE_DIR\n       inkling2-exl3 --inspect-model CANDIDATE_DIR\n       inkling2-exl3 --chat-codec CANDIDATE_DIR".into());
    }
    let bundled = inspect || flag == Some("--model");
    let candidate = PathBuf::from(if bundled || pack { &args[1] } else { &args[0] });
    let source_dir = if pack {
        PathBuf::from(&args[2])
    } else if bundled {
        candidate.join(source::DIRECTORY)
    } else {
        PathBuf::from(&args[1])
    };
    let options = Exl3ServingOptions::from_environment(bundled || pack);
    let mut settings = json!({"warp_layout":options.warp_layout,"contiguous_uploads":options.contiguous_uploads,
        "resident_routing":options.resident_routing,"attention_tile_cache":options.attention_tile_cache});
    if options.striped_prefill {
        settings["prefill_stripes"] = json!(16);
    }
    if options.compact_score_heads {
        settings["compact_score_heads"] = json!(true);
    }
    if options.packed_score_rows > 1 {
        settings["packed_score_rows"] = json!(options.packed_score_rows);
    }
    if options.segmented_uploads {
        settings["segmented_uploads"] = json!(true);
    }
    if options.reuse_staged_prefill {
        settings["reuse_staged_prefill"] = json!(true);
    }
    if options.router_shortlist {
        settings["router_shortlist"] = json!(true);
    }
    if options.expert_pair_tile != 0 {
        settings["expert_pair_tile"] = json!(options.expert_pair_tile);
    }
    if let Some(limit) = options.host_single_decode_ranks {
        settings["host_single_decode_ranks"] = json!(limit);
    }
    if options.single_decode_gpu_miss_floor != 0 {
        settings["single_decode_gpu_miss_floor"] = json!(options.single_decode_gpu_miss_floor);
    }
    if options.max_host_ranks() != 0 {
        settings["host_expert_ranks"] = json!(options.host_expert_ranks);
        if options.host_paired_columns {
            settings["host_paired_columns"] = json!(true);
        }
        if options.host_decode_overlap {
            settings["host_decode_overlap"] = json!(true);
        }
        if options.host_upload_overlap {
            settings["host_upload_overlap"] = json!(true);
        }
        if options.host_gpu_expert_waves {
            settings["host_gpu_expert_waves"] = json!(true);
        }
        if options.host_cold_only {
            settings["host_cold_only"] = json!(true);
        }
        if options.host_retained_routing {
            settings["host_retained_routing"] = json!(true);
        }
        if options.host_batch_width > 0 {
            settings["host_batch_width"] = json!(options.host_batch_width);
            if options.host_cache_plan {
                settings["host_cache_plan"] = json!(true);
            }
        }
    }
    if options.split_value_signs {
        settings["split_value_signs"] = json!(true);
    }
    if options.integer_q8_scores {
        settings["integer_q8_scores"] = json!(true);
    }
    if options.online_q8_attention {
        settings["online_q8_attention"] = json!(true);
    }
    if options.on_demand_full_kv {
        settings["on_demand_full_kv"] = json!(true);
    }
    if options.compact_window_kv {
        settings["compact_window_kv"] = json!(true);
    }
    if options.packed_window_tile != 0 {
        settings["packed_window_tile"] = json!(options.packed_window_tile);
    }
    if options.attention_value_chunk != 0 {
        settings["attention_value_chunk"] = json!(options.attention_value_chunk);
    }
    let number = |i: usize| -> Result<usize, Box<dyn std::error::Error>> {
        Ok(args[i].to_str().ok_or("non-UTF8 integer")?.parse()?)
    };
    let limits = if args.len() == 7 {
        Some(parse_session_contexts(
            args[6].to_str().ok_or("non-UTF8 session contexts")?,
            number(2)?,
        )?)
    } else {
        None
    };
    let count = if args.len() == 6 { number(5)? } else { 1 };
    if count == 0 {
        return Err("session count must be positive".into());
    }
    let semantic = source::Source::read(&source_dir)?;
    let bind_start = Instant::now();
    let overlay = std::env::var_os("MEMRA_INKLING_EXL3_EXPERT_OVERLAY").map(PathBuf::from);
    let model = StModel::open_with_exl3_expert_overlay(&candidate, overlay.as_deref())?;
    let (cfg, weights) = Exl3TextWeights::from_export(
        &model,
        &fs::read_to_string(candidate.join("config.json"))?,
        &semantic.config,
        &semantic.groups,
    )?;
    if inspect || pack {
        if let Some(profile) = Exl3HostPriorities::configured(&weights, options.max_host_ranks())? {
            settings["host_priority_sha256"] = json!(profile.file_sha256);
        }
        // Exercise the same source geometry, expert binding and tokenizer used by normal chat serving.
        chat_io::Chat::load(&candidate)?;
        if pack {
            semantic.install(&candidate)?;
        }
        use sha2::{Digest, Sha256};
        let event = if pack {
            "source_packed"
        } else {
            "model_checked"
        };
        emit(
            &mut io::stdout().lock(),
            json!({"event":event,"serving_settings":settings,"physical_layers":weights.experts.len(),
            "experts":weights.experts.iter().map(Vec::len).sum::<usize>(),"packed_projections":weights.projections.len(),
            "expert_codebook":weights.expert_codebook_label(),
            "expert_bank_codebooks":weights.bank_codebooks.iter().map(|c| c.marker().0).collect::<Vec<_>>(),
            "log_scaling_n_floor":cfg.inkling2.as_ref().ok_or("missing text geometry")?.log_scaling_n_floor,
            "config_sha256":format!("{:x}",Sha256::digest(semantic.config.as_bytes())),
            "quant_groups_sha256":format!("{:x}",Sha256::digest(semantic.groups.as_bytes()))}),
        )?;
        return Ok(());
    }
    let bind_s = bind_start.elapsed().as_secs_f64();
    let ink = cfg.inkling2.as_ref().ok_or("missing Inkling config")?;
    let mib: f64 = args[4].to_str().ok_or("non-UTF8 expert budget")?.parse()?;
    let budget = mib * (1 << 20) as f64;
    if !budget.is_finite() || budget < 1.0 || budget >= usize::MAX as f64 {
        return Err("invalid expert byte budget".into());
    }
    let route_start = Instant::now();
    let default_router_shortlist = options.router_shortlist;
    let mut route = Route::load_exl3_mapped(
        Dev::with_exl3_options(0, options)?,
        &weights,
        number(2)?,
        number(3)?,
        budget as usize,
        Some(&model),
    )?;
    if let Some(limits) = limits {
        route.add_session_contexts(&limits[1..])?;
    } else {
        route.reserve_sessions(count)?;
    }
    if let Some(profile) = &route.dev.host_expert_priority_sha256 {
        settings["host_priority_sha256"] = json!(profile);
    }
    #[cfg(target_os = "linux")]
    if overlay.is_some() {
        route.dev.sync()?;
        settings["verified_expert_mapping_bytes_advised"] =
            json!(model.release_verified_expert_pages()?);
    }
    let contexts = route.session_contexts();
    let session_count = contexts.len();
    let mut out = io::stdout().lock();
    emit(
        &mut out,
        json!({"event":"ready","numeric_class":format!("EXL3 {} weights, f32 stream and float expert activations", weights.expert_codebook_label().to_ascii_uppercase()),
               "session_contexts":contexts,"session_state_bytes":route.allocated_session_state_bytes(),"backed_session_state_bytes":route.backed_session_state_bytes(),"session_conv_bytes":route.account.conv,
               "expert_codebook":weights.expert_codebook_label(),"expert_bank_codebooks":weights.bank_codebooks.iter().map(|c| c.marker().0).collect::<Vec<_>>(), "log_scaling_n_floor":ink.log_scaling_n_floor,"context":route.context,"chunk":route.chunk,"memory":route.account.describe(),"full_kv_format":route.account.full_kv_format,"window_kv_format":route.account.window_kv_format,"window_kv_bytes":route.account.kv_rings,"full_kv_bytes":route.account.kv_full,"sessions":session_count,"resident_expert_layers":route.exl3_resident_layers(), "fixed_experts":route.exl3_fixed_experts(), "shared_expert_upload_bytes":route.exl3_shared_upload_bytes(),"decode_cache_bytes":route.exl3_decode_cache_bytes(),"weight_bytes":route.weight_bytes,
               "attention_score_rows":route.account.attention_score_rows, "attention_workspace_bytes":route.account.attention_workspace_bytes, "exl3_rotation_bytes":route.exl3_rotation_bytes(), "exl3_uses_mix_tail":route.exl3_uses_mix_tail(), "projection_workspace_bytes":route.projection_workspace_bytes(), "normalization_workspace_bytes":route.normalization_workspace_bytes(),
               "bf16_block_bytes_saved":route.bf16_block_bytes_saved(), "plain_f16":route.plain_f16_enabled(), "exl3_settings":settings, "preloaded_decode_experts":route.exl3_preloaded_decode_experts(), "expert_preload_uploads":route.exl3_expert_upload_calls(), "expert_preload_bytes":route.exl3_cache_stats().2,
               "bind_s": bind_s, "route_load_s": route_start.elapsed().as_secs_f64()}),
    )?;
    let cache_trials_enabled =
        std::env::var_os("MEMRA_INKLING_EXL3_CACHE_TRIAL").as_deref() == Some("1".as_ref());
    let mut chat = None;
    for line in io::stdin().lock().lines() {
        let s = line?;
        let parsed = serde_json::from_str::<Value>(&s).map_err(|e| e.to_string());
        let request = parsed.and_then(|req| {
            let shortlist =
                optional_bool(&req, "router_shortlist")?.unwrap_or(default_router_shortlist);
            if req.get("decode_sessions").is_some()
                || req.get("prefill_sessions").is_some()
                || req.get("memory_state") == Some(&Value::Bool(true))
            {
                return Ok((req, shortlist));
            }
            let id = match req.get("session") {
                None => 0,
                Some(s) => s
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or("invalid session id")?,
            };
            route.select_session(id)?;
            Ok((req, shortlist))
        });
        match request {
            Ok((req, shortlist)) => {
                route.set_router_shortlist(shortlist);
                if req.get("memory_state") == Some(&Value::Bool(true)) {
                    emit(
                        &mut out,
                        json!({"event":"memory_state","session_state_bytes":route.allocated_session_state_bytes(),"backed_session_state_bytes":route.backed_session_state_bytes(),"decode_cache_bytes":route.exl3_decode_cache_bytes(),"borrowed_decode_bytes":route.borrowed_decode_bytes()}),
                    )?;
                    continue;
                }
                // Each entry is [session, expected position, consecutive tokens, emit last head].
                if let Some(value) = req.get("prefill_sessions") {
                    let started = Instant::now();
                    let before = RequestCounters::read(&route);
                    let result = (|| -> Result<Value, String> {
                        let batch = serde_json::from_value::<Vec<(usize, u64, Vec<u32>, bool)>>(
                            value.clone(),
                        )
                        .map_err(|e| e.to_string())?;
                        let flag = |key: &str| {
                            req.get(key)
                                .map(|v| {
                                    v.as_bool()
                                        .ok_or_else(|| format!("{key} must be a boolean"))
                                })
                                .transpose()
                        };
                        let logits = flag("logits")?.unwrap_or(false);
                        configure_prefill(&mut route, &req)?;
                        route.configure_decode_slots(true, false);
                        let chunks: Vec<_> = batch
                            .iter()
                            .map(|(id, position, tokens, emit)| SessionChunk {
                                session: *id,
                                position: *position,
                                tokens,
                                emit: *emit,
                            })
                            .collect();
                        let (positions, output) =
                            if let Some(value) = req.get("prefill_retained_per_layer") {
                                let per_layer =
                                    value.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(
                                        "prefill_retained_per_layer must be a nonnegative integer",
                                    )?;
                                route.prefill_sessions_with_retention(&chunks, logits, per_layer)?
                            } else {
                                route.prefill_sessions(&chunks, logits)?
                            };
                        let emitted: Vec<_> = chunks
                            .iter()
                            .filter(|s| s.emit)
                            .map(|s| s.session)
                            .collect();
                        memra_engine::inkling2_gpu::release_model_file_pages();
                        let row_counts: Vec<_> = chunks.iter().map(|s| s.tokens.len()).collect();
                        let mut event = json!({"event":"prefilled_sessions","starting_positions":positions,
                            "rows":row_counts,"emitted_sessions":emitted,"tokens":output.argmax,
                            "elapsed_s":started.elapsed().as_secs_f64(),"counters":RequestCounters::read(&route).since(before)});
                        if logits {
                            event["logits"] = json!(output.logits);
                        }
                        Ok(event)
                    })();
                    match result {
                        Ok(event) => emit(&mut out, event)?,
                        Err(message) => emit(&mut out, json!({"event":"error","message":message}))?,
                    }
                    continue;
                }
                if let Some(value) = req.get("reset_session") {
                    if value.as_bool() == Some(true) {
                        route.reset()?;
                        emit(
                            &mut out,
                            json!({"event":"session_reset","position":route.position}),
                        )?;
                    } else {
                        emit(
                            &mut out,
                            json!({"event":"error","message":"reset_session must be true"}),
                        )?;
                    }
                    continue;
                }
                if let Some(value) = req.get("decode_sessions") {
                    let started = Instant::now();
                    let before = RequestCounters::read(&route);
                    let result = serde_json::from_value::<Vec<(usize, u32)>>(value.clone())
                        .map_err(|e| e.to_string()).and_then(|batch| {
                            let limit = single_decode_host_limit(&req)?;
                            if limit.is_some() && batch.len() != 1 {
                                return Err("single_decode_host_ranks requires a single decode session".into());
                            }
                            let all_logits = req.get("logits").and_then(Value::as_bool).unwrap_or(false);
                            let segmented = segmented_uploads(&req)?;
                            let schedule = joint_expert_schedule(&req)?;
                            let products = joint_products(&req, &schedule)?;
                            let router_threads = req.get("host_router_threads").map(|v| v.as_u64()
                                .and_then(|n| usize::try_from(n).ok()).ok_or("host_router_threads must be a nonnegative integer")).transpose()?.unwrap_or(0);
                            let quartet = matches!(&schedule, JointExpertSchedule::Wave{transfer:Some("first_four"),..} | JointExpertSchedule::VisitRetained{transfer:Some("first_four"),..});
                            let joint_q8 = req.get("joint_q8_attention").map(|v| v.as_bool()
                                .ok_or("joint_q8_attention must be a boolean")).transpose()?.unwrap_or(false);
                            let plan = match req.get("small_bf16_projections") {
                                None => SmallBf16Plan::default(),
                                Some(rules) => {
                                    let rules = serde_json::from_value(rules.clone())
                                        .map_err(|e| format!("invalid small_bf16_projections: {e}"))?;
                                    SmallBf16Plan::new(rules)?
                                }
                            };
                            route.configure_decode_slots(true,false);
                            route.dev.set_staged_prefill_reuse_for_request(None)?;
                            route.dev.set_segmented_uploads_for_request(segmented);
                            route.set_residency_bonus(residency_bonus(&req)?)?;
                            route.span_rows = match req.get("span_rows") {
                                None => None,
                                Some(v) => Some(serde_json::from_value::<Vec<(usize, Vec<u32>)>>(v.clone())
                                    .map_err(|e| format!("invalid span_rows: {e}"))?),
                            };
                            let decoded = route.with_host_router(router_threads,batch.len(),quartet,|route| route.with_small_bf16_plan(plan, |route| {
                                route.with_joint_q8_attention(joint_q8, |route| route.with_single_decode_host_limit(limit, |route| match schedule {
                                    JointExpertSchedule::Default => route.decode_sessions(&batch, all_logits),
                                    JointExpertSchedule::VisitRetained {scoring,transfer} =>
                                        route.decode_sessions_with_visit_policy(&batch, all_logits, transfer, scoring, products),
                                    JointExpertSchedule::Wave { retain, transfer } =>
                                        route.decode_sessions_with_wave_products(&batch, all_logits, retain, transfer, products),
                                }))
                            }));
                            route.dev.set_segmented_uploads_for_request(None);
                            let (positions, output) = decoded?;
                            let mut event = json!({"event":"decoded_sessions", "batch": batch, "tokens": output.argmax,
                                "starting_positions":positions,
                                "elapsed_s":started.elapsed().as_secs_f64(),"counters":RequestCounters::read(&route).since(before)});
                            if all_logits { event["logits"] = json!(output.logits); }
                            { let (f, t) = route.slot_occupancy(); event["slot_fill"] = json!([f, t]); }
                            Ok(event)
                        });
                    match result {
                        Ok(event) => emit(&mut out, event)?,
                        Err(message) => emit(&mut out, json!({"event":"error","message":message}))?,
                    }
                    continue;
                }
                if let Some(limits) = req.get("cold_cache_layer_bytes") {
                    let result = if cache_trials_enabled {
                        serde_json::from_value::<Vec<usize>>(limits.clone())
                            .map_err(|e| e.to_string())
                            .and_then(|sizes| {
                                let recycle =
                                    req.get("recycle_evictions").map_or(Ok(false), |v| {
                                        v.as_bool().ok_or("invalid recycle_evictions".to_string())
                                    })?;
                                route.reset_exl3_cache_trial(&sizes, recycle)
                            })
                    } else {
                        Err("cache trial was not enabled at launch".into())
                    };
                    match result {
                        Ok(()) => {
                            chat = None;
                            emit(
                                &mut out,
                                json!({"event":"cold_cache_ready","position":route.position,"layer_bytes":limits,"recycle_evictions":req.get("recycle_evictions").and_then(Value::as_bool).unwrap_or(false)}),
                            )?;
                        }
                        Err(message) => emit(&mut out, json!({"event":"error","message":message}))?,
                    }
                    continue;
                }
                if let Some(input) = req.get("trace_draft_features") {
                    let result = serde_json::from_value::<Vec<u32>>(input.clone())
                        .map_err(|e| e.to_string())
                        .and_then(|ids| route.draft_features(&ids));
                    match result {
                        Ok((features, next)) => emit(
                            &mut out,
                            json!({"event":"draft_features","features":features,"next":next,"position":route.position}),
                        )?,
                        Err(message) => emit(&mut out, json!({"event":"error","message":message}))?,
                    }
                    continue;
                }
                if req.get("probe_suffix").is_some() {
                    let event = probe_suffix(&mut route, &req)
                        .unwrap_or_else(|message| json!({"event":"error","message":message}));
                    emit(&mut out, event)?;
                    continue;
                }
                if let Some(input) = req.get("verify_greedy") {
                    let result = serde_json::from_value::<Vec<u32>>(input.clone())
                        .map_err(|e| e.to_string())
                        .and_then(|ids| {
                            let start = Instant::now();
                            let position = route.position;
                            let ignore_eos = req.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false);
                            let tokens = route.verify_greedy(&ids, (!ignore_eos).then_some(ink.eos_token_id))?;
                            Ok(json!({"event":"verified","tokens":tokens,"starting_position":position,
                                "position":route.position,"elapsed_s":start.elapsed().as_secs_f64()}))
                        });
                    match result {
                        Ok(value) => emit(&mut out, value)?,
                        Err(message) => emit(&mut out, json!({"event":"error","message":message}))?,
                    }
                    continue;
                }
                let is_chat = req.get("messages").is_some();
                let input = if is_chat {
                    if chat.is_none() {
                        match chat_io::Chat::load(&candidate) {
                            Ok(loaded) => chat = Some(loaded),
                            Err(message) => {
                                emit(&mut out, json!({"event":"error","message":message}))?;
                                continue;
                            }
                        }
                    }
                    match chat.as_ref().unwrap().prompt(&req) {
                        Ok((_, ids)) => Ok(ids),
                        Err(message) => {
                            emit(&mut out, json!({"event":"error","message":message}))?;
                            continue;
                        }
                    }
                } else {
                    req.get("tokens")
                        .ok_or_else(|| "expected tokens or messages".to_string())
                        .and_then(|v| {
                            serde_json::from_value::<Vec<u32>>(v.clone()).map_err(|e| e.to_string())
                        })
                };
                if let Err(e) = input.and_then(|ids| {
                    route.with_single_decode_host_limit(single_decode_host_limit(&req)?, |route| {
                        serve(
                            route,
                            ink.eos_token_id,
                            ink.vocab_size,
                            &req,
                            &ids,
                            if is_chat { chat.as_ref() } else { None },
                            &mut out,
                        )
                    })
                }) {
                    route.reset()?;
                    emit(&mut out, json!({"event":"error","message":e}))?;
                }
            }
            Err(e) => {
                if session_count == 1 {
                    route.reset()?;
                }
                emit(&mut out, json!({"event":"error","message":e}))?;
            }
        }
    }
    Ok(())
}
