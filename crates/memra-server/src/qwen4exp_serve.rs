//! qwen4_moe serve route: Qwen4-35B-A3B (the qwen4_exp engine, `memra_engine::qwen4exp_gpu`) through
//! the worker's `Cmd::Generate(Request) -> Event` contract. The HTTP surface (OpenAI routes, the
//! chat renderer, streaming SSE) is the shared one; this module is the worker side.
//!
//! Sessions. Up to `MEMRA_Q4E_SESSIONS` (default 4) trunk states live at once, each with its token
//! history and a restorable point (`Qwen4ExpSnap`) at the end of its last prompt. A request takes
//! the same-namespace idle session whose point is the longest prefix of its prompt (a later turn of the same
//! conversation: the previous prompt is a prefix of the new one), restores it and prefills only the
//! rest; the reused positions are the request's `cached_tokens`. Otherwise it takes the least
//! recently used idle session with a fresh state sized to the prompt plus its budget.
//!
//! The step. Each step runs at most one prefill chunk (`MEMRA_Q4E_PREFILL_CHUNK`, default 4096, the
//! oldest request still prefilling) and one decode step for every generating request: a single
//! generating request decodes alone (full logits, host sampler); several decode as one batched step
//! (`decode_batch_topk`) and sample from their top-k rows.
//!
//! Residency (env, read at load): `MEMRA_Q4E_SEAMS` (default `kvq,idxq=q8,trunkw8,hostcache=128`),
//! `MEMRA_Q4E_PROMOTE_RESERVE_MIB` (default 3200: expert layers move onto the card in layer order
//! keeping this much free), `MEMRA_Q4E_EXPERTS` (`host` default: the 24 GB RTX 5090 Laptop layout,
//! expert banks in host RAM and promoted by budget; `device`: every expert bank loads straight onto the
//! card, for a 24 GB card whose host RAM cannot also hold the 17 GB of banks, the RTX 4090 box), the
//! n-gram table read in place from the checkpoint.
//!
//! Sampling. Temperature / top_k / top_p through the engine's seeded host sampler (`Q4eSampler`);
//! temperature 0 is greedy. `min_p` other than 0, penalties, grammar and images are refused.

use crate::dsv4_serve::{fail_request, settle, snap};
use crate::health::RouteHealth;
use crate::route_telemetry::{RouteLoad, RouteRun, ServeStats};
use crate::worker::{EngineError, Event, EventSender, ModelCaps, Request, SpecUsage};
use memra_engine::Engine;
use memra_engine::decode::StopReason;
use memra_engine::qwen4exp_gpu::{
    LoadOptions, Q4eSampler, Qwen4ExpGpu, Qwen4ExpSnap, Qwen4ExpState, Tether,
};
use memra_tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

const DEFAULT_PREFILL_CHUNK: usize = 4096;
const DEFAULT_SESSIONS: usize = 4;
const DEFAULT_SEAMS: &str = "kvq,idxq=q8,trunkw8,hostcache=128";
const DEFAULT_PROMOTE_RESERVE_MIB: usize = 4400;
/// Top-k rows a batched step returns (the vendor default top_k is 20; a request asking for more
/// decodes alone).
const BATCH_TOP_K: usize = 32;
/// Workspace-slot reserve of a serving state (tokens): decode-sized, so idle and decoding
/// sessions hold small slots; a prefill chunk grows its slots and sheds them after the chunk.
const SLOT_RESERVE: usize = 64;
/// Positions a new session holds beyond its first request, for that conversation's later turns.
const TURN_HEADROOM: usize = 4096;

/// `MEMRA_Q4E_SERVE_TRACE=1`: per-request reuse and time-to-first-token lines on stderr.
fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MEMRA_Q4E_SERVE_TRACE").as_deref() == Ok("1"))
}

/// Cheap boot-time probe: the effective `model_type` is qwen4_moe.
pub fn is_qwen4exp_dir(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let mt = json
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(|v| v.as_str())
        .or_else(|| json.get("model_type").and_then(|v| v.as_str()))
        .unwrap_or_default();
    matches!(mt, "qwen4_moe" | "qwen4_moe_text")
}

pub struct Qwen4ExpModel {
    pub tok: Arc<Tokenizer>,
    pub max_seq: usize,
    pub sessions: usize,
    start: Sender<Start>,
}

struct Start {
    rx: Receiver<Box<Request>>,
    health: Arc<RouteHealth>,
    load: Arc<RouteLoad>,
}

struct Ready {
    max_seq: usize,
}

struct EngineCfg {
    exl3: bool,
    tether: Option<(PathBuf, usize)>,
    name: String,
    dir: PathBuf,
    tok: Arc<Tokenizer>,
    max_seq: usize,
    sessions: usize,
    eos: u32,
    chunk: usize,
    promote_reserve_mib: usize,
    experts_device: bool,
    /// the chat dialect's turn-header token (`<|im_start|>`), where restorable points go
    turn_start: Option<u32>,
}

static THREADS: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>> =
    std::sync::Mutex::new(Vec::new());

/// Wait at most `deadline` for the serving threads to leave; returns how many are still live.
pub fn join_threads(deadline: std::time::Duration) -> usize {
    let threads = std::mem::take(&mut *THREADS.lock().unwrap_or_else(|p| p.into_inner()));
    let t0 = Instant::now();
    while threads.iter().any(|h| !h.is_finished()) && t0.elapsed() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let mut live = 0;
    for h in threads {
        if h.is_finished() {
            let _ = h.join();
        } else {
            live += 1;
        }
    }
    live
}

pub fn contract(model: &str, sessions: usize) -> crate::route_contract::RouteContract {
    crate::route_contract::RouteContract::qwen4exp_thread(model, sessions)
}

pub fn caps(m: &Qwen4ExpModel) -> ModelCaps {
    let t = m.tok.chat_template();
    ModelCaps {
        max_choices: 1,
        tools_branch: t.is_some_and(memra_tokenizer::chat::template_has_tools_branch),
        hy3: false,
        hy4: false,
        qwen_think: t.is_some_and(|t| t.contains("<think>") && t.contains("add_generation_prompt")),
        think_switch: t.is_some_and(|t| t.contains("enable_thinking")),
        chat_ok: t.is_some(),
        context_length: m.max_seq,
        tokenizer: m.tok.pre().to_string(),
        instruct_type: t.and_then(|t| t.contains("<|im_start|>").then(|| "chatml".to_string())),
        effort_levels: t.is_some_and(|t| t.contains("reasoning_effort is defined")),
        qwen_effort: t.is_some_and(memra_tokenizer::chat::template_has_qwen_effort),
        gemma_think: false,
        gemma_unopened_thought: false,
        dsv4: false,
        dsv41: false,
        glm5: false,
        chat_temperature_default: None,
        chat_top_p_default: None,
        n_vocab: m.tok.vocab_size(),
        think_close: Vec::new(),
    }
}

pub fn spawn(
    m: Qwen4ExpModel,
    health: Arc<RouteHealth>,
    load: Arc<RouteLoad>,
) -> Sender<Box<Request>> {
    let (tx, rx) = std::sync::mpsc::channel::<Box<Request>>();
    let _ = m.start.send(Start { rx, health, load });
    tx
}

fn env_usize(key: &str, default: usize) -> Result<usize, String> {
    match std::env::var(key).ok().as_deref().map(str::trim) {
        None | Some("") => Ok(default),
        Some(x) => x
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("{key} {x:?} is not a positive count")),
    }
}

pub fn load(name: &str, dir: &Path, tok: Arc<Tokenizer>) -> Result<Qwen4ExpModel, String> {
    let config_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("qwen4_moe model {name:?}: config.json: {e}"))?;
    let json: serde_json::Value =
        serde_json::from_str(&config_text).map_err(|e| format!("qwen4_moe {name:?}: {e}"))?;
    let declared = json
        .get("text_config")
        .unwrap_or(&json)
        .get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .unwrap_or(262_144) as usize;
    let max_seq = crate::worker::resolve_env_ctx(declared)
        .map_err(|e| format!("qwen4_moe model {name:?}: {e}"))?;
    let exl3 = json["quantization_config"]["quant_method"] == "exl3";
    let chunk = env_usize(
        "MEMRA_Q4E_PREFILL_CHUNK",
        if exl3 { 256 } else { DEFAULT_PREFILL_CHUNK },
    )?;
    let sessions = env_usize(
        "MEMRA_Q4E_SESSIONS",
        if exl3 { 1 } else { DEFAULT_SESSIONS },
    )?
    .min(crate::route_contract::hybrid_interactive_cap().max(1));
    let promote_reserve_mib =
        env_usize("MEMRA_Q4E_PROMOTE_RESERVE_MIB", DEFAULT_PROMOTE_RESERVE_MIB)?;
    let experts_device = match std::env::var("MEMRA_Q4E_EXPERTS").as_deref() {
        Err(_) => exl3,
        Ok("host") if exl3 => return Err("EXL3 requires device-resident experts".into()),
        Ok("host") => false,
        Ok("device") => true,
        Ok(other) => {
            return Err(format!(
                "MEMRA_Q4E_EXPERTS={other:?}: expected host or device"
            ));
        }
    };
    let turn_start = {
        let ids = tok.encode("<|im_start|>", false);
        (ids.len() == 1).then(|| ids[0])
    };
    let tether = match std::env::var_os("MEMRA_Q4E_TETHER") {
        Some(path) if !path.is_empty() => {
            let depth = env_usize("MEMRA_Q4E_TETHER_DEPTH", 2)?;
            if !exl3 || sessions != 1 || depth > 8 {
                return Err("Tether requires Qwen4 EXL3, one session and depth 1..8".into());
            }
            Some((PathBuf::from(path), depth))
        }
        _ if std::env::var_os("MEMRA_Q4E_TETHER_DEPTH").is_some() => {
            return Err("MEMRA_Q4E_TETHER_DEPTH requires MEMRA_Q4E_TETHER".into());
        }
        _ => None,
    };
    let cfg = EngineCfg {
        exl3,
        tether,
        turn_start,
        name: name.to_string(),
        dir: dir.to_path_buf(),
        eos: tok.eos_id(),
        tok: tok.clone(),
        max_seq,
        sessions,
        chunk,
        promote_reserve_mib,
        experts_device,
    };
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<Ready, String>>();
    let (start_tx, start_rx) = std::sync::mpsc::channel::<Start>();
    let handle = std::thread::Builder::new()
        .name(format!("q4e-serve-{name}"))
        .spawn(move || engine_thread(cfg, ready_tx, start_rx))
        .map_err(|e| format!("spawn the qwen4_moe serving thread: {e}"))?;
    THREADS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push(handle);
    let ready = ready_rx
        .recv()
        .map_err(|_| format!("qwen4_moe model {name:?}: the serving thread died loading"))??;
    Ok(Qwen4ExpModel {
        tok,
        max_seq: ready.max_seq,
        sessions,
        start: start_tx,
    })
}

struct ExitLatch(Arc<RouteHealth>, Option<String>);

impl Drop for ExitLatch {
    fn drop(&mut self) {
        let why = match self.1.take() {
            Some(why) => why,
            None if std::thread::panicking() => "qwen4_moe serving thread panicked".into(),
            None => "qwen4_moe serving thread exited".into(),
        };
        self.0.mark_dead(why);
    }
}

/// The weights and the card, brought up.
struct Up {
    e: Engine,
    model: Qwen4ExpGpu,
    tether: Option<(Tether, usize)>,
}

fn bring_up(cfg: &EngineCfg) -> Result<Up, String> {
    use memra_engine::qwen4exp_gpu as q;
    let err = |e: Box<dyn std::error::Error>| e.to_string();
    // residency seams: the route's defaults first, then the operator's MEMRA_Q4E_SEAMS on top
    let defaults = if cfg.exl3 {
        "kvq,idxq=q8,trunkw8=0"
    } else {
        DEFAULT_SEAMS
    };
    for part in defaults.split(',') {
        let (n, v) = match part.split_once('=') {
            Some((n, v)) => (n, Some(v)),
            None => (part, None),
        };
        q::set_seam(n, v != Some("0"), v);
    }
    q::apply_env_seams();
    let e = Engine::new(0).map_err(err)?;
    let opts = LoadOptions {
        exl3_trunk_bf16: cfg.exl3 && std::env::var("MEMRA_Q4E_EXL3_TRUNK").as_deref() == Ok("bf16"),
        host_nvfp4_banks: !cfg.experts_device,
        ngram_mapped: true,
        diet_at_load: true,
        load_mtp: false,
        ..LoadOptions::default()
    };
    let tl = Instant::now();
    let mut model = Qwen4ExpGpu::load_from_dir_with(&e, &cfg.dir, opts)
        .and_then(|m| m.for_generation(&e, cfg.tok.vocab_size()))
        .map_err(err)?;
    if model.has_mtp() {
        return Err("unexpected MTP block on the plain/Tether route".into());
    }
    eprintln!(
        "[q4e-serve] drafter={} mtp_loaded={}",
        if cfg.tether.is_some() {
            "tether-v4"
        } else {
            "none"
        },
        model.has_mtp()
    );
    if let Ok(dir) = std::env::var("MEMRA_Q4E_NGRAM_NVFP4") {
        let held = model
            .load_ngram_nvfp4(std::path::Path::new(&dir))
            .map_err(err)?;
        eprintln!(
            "[q4e-serve] {}: NVFP4 n-gram table from {dir} in host RAM ({:.2} GiB)",
            cfg.name,
            held as f64 / (1u64 << 30) as f64
        );
    }
    let mut freed = 0usize;
    if q::seam_state("trunkw8") == Some(true) {
        freed += model.trunk_w8_diet(&e).map_err(err)?;
    }
    let (free, _) = e.ctx().mem_get_info().map_err(|x| x.to_string())?;
    let budget = (free + freed).saturating_sub(cfg.promote_reserve_mib << 20);
    let (layers, bytes) = model.promote_host_banks(&e, budget).map_err(err)?;
    let (hl, hb) = model.alloc_host_caches(&e).map_err(err)?;
    eprintln!(
        "[q4e-serve] {}: loaded in {:.1}s; {layers} expert layers promoted ({:.1} GiB), hostcache on \
         {hl} host layers ({:.0} MiB)",
        cfg.name,
        tl.elapsed().as_secs_f64(),
        bytes as f64 / (1u64 << 30) as f64,
        hb as f64 / (1u64 << 20) as f64
    );
    // warm-up: one prefill chunk and a decode step grow the step workspace to its chunk-sized
    // maximum, so the first request does not pay the allocations
    let tw = Instant::now();
    let n = cfg.chunk.min(4096);
    let mut st = model
        .alloc_state_reserve(&e, n + 10, cfg.chunk, None)
        .map_err(err)?;
    let tether = if let Some((path, depth)) = &cfg.tether {
        let t = Tether::load(&e, path).map_err(err)?;
        model
            .arm_tether(&e, &mut st, &t, *depth, cfg.chunk)
            .map_err(err)?;
        Some((t, *depth))
    } else {
        None
    };
    let ids: Vec<u32> = (0..n).map(|i| 1000 + (i as u32 * 7919) % 60000).collect();
    let last = model
        .prefill_extend(&e, &ids, &mut st, cfg.chunk)
        .map_err(err)?;
    let t = Q4eSampler::new(0.0, 1.0, 0, 0).sample_row(&last);
    let next = model.decode_step(&e, t, &mut st).map_err(err)?;
    let vocab = cfg.tok.vocab_size();
    if last[..vocab]
        .iter()
        .chain(&next[..vocab])
        .any(|x| !x.is_finite())
    {
        return Err("the warm-up answered non-finite logits".into());
    }
    if let Some((draft, depth)) = &tether {
        let bonus = Q4eSampler::new(0.0, 1.0, 0, 0).sample_row(&next);
        let (tokens, accepted) = model
            .tether_step(&e, &mut st, draft, bonus, *depth, &[])
            .map_err(err)?;
        eprintln!(
            "[q4e-serve] Tether depth={depth} warm-up accepted={accepted} returned={}",
            tokens.len()
        );
    }
    drop(st);
    eprintln!(
        "[q4e-serve] {}: warm-up {n} + 1 tokens in {:.1}s",
        cfg.name,
        tw.elapsed().as_secs_f64()
    );
    Ok(Up { e, model, tether })
}

fn engine_thread(cfg: EngineCfg, ready: Sender<Result<Ready, String>>, start: Receiver<Start>) {
    let mut up = match bring_up(&cfg) {
        Ok(u) => u,
        Err(e) => {
            let _ = ready.send(Err(format!("qwen4_moe model {:?}: {e}", cfg.name)));
            return;
        }
    };
    let max_seq = cfg.max_seq;
    let _ = ready.send(Ok(Ready { max_seq }));
    let Ok(Start { rx, health, load }) = start.recv() else {
        return;
    };
    let mut latch = ExitLatch(health.clone(), None);
    let sink = health.clone();
    let _progress = memra_engine::progress::ProgressSinkScope::install(Box::new(move |rows| {
        sink.note_rows(rows)
    }));
    let (ptx, prx) = std::sync::mpsc::channel::<Prepared>();
    let tok = cfg.tok.clone();
    let (rload, rhealth) = (load.clone(), health.clone());
    let renderer = std::thread::Builder::new()
        .name("q4e-render".into())
        .spawn(move || render_loop(tok, max_seq, rx, rload, rhealth, ptx));
    if let Err(e) = renderer {
        latch.1 = Some(format!("qwen4_moe: start the renderer: {e}"));
        return;
    }
    latch.1 = serve_loop(&cfg, &mut up, &prx, &health);
}

/// The detokenized stream of one request and its stop rules.
struct Stream {
    spec: Option<SpecUsage>,
    tok: Arc<Tokenizer>,
    tx: EventSender,
    eos: Vec<u32>,
    stops: Vec<String>,
    stop_ids: Vec<u32>,
    budget: usize,
    ids: Vec<u32>,
    bytes: Vec<u8>,
    emitted: usize,
    text: String,
    stop: Option<StopReason>,
    client_gone: bool,
}

impl Stream {
    fn push(&mut self, id: u32) -> bool {
        if self.stop.is_some() || self.client_gone {
            return false;
        }
        let stop_id = crate::worker::stop_token_reason(id, &self.stop_ids);
        if stop_id.is_some() || self.eos.contains(&id) {
            self.stop = Some(stop_id.unwrap_or(StopReason::Eos));
            return false;
        }
        self.ids.push(id);
        self.bytes
            .extend_from_slice(&self.tok.decode_bytes_special(&[id], true));
        let last = self.ids.len() >= self.budget;
        let old = self.text.len();
        let mut delta = crate::worker::utf8_delta(&self.bytes, &mut self.emitted);
        if last && self.emitted < self.bytes.len() {
            delta.push_str(&String::from_utf8_lossy(&self.bytes[self.emitted..]));
            self.emitted = self.bytes.len();
        }
        self.text.push_str(&delta);
        let mut stopped = false;
        for s in &self.stops {
            if s.is_empty() {
                continue;
            }
            let from = snap(&self.text, old.saturating_sub(s.len() - 1));
            if self.text[from..].contains(s.as_str()) {
                stopped = true;
                break;
            }
        }
        if self.tx.send(Event::Token { id, text: delta }).is_err() {
            self.client_gone = true;
            return false;
        }
        if stopped {
            self.stop = Some(StopReason::Callback);
            return false;
        }
        if last {
            self.stop = Some(StopReason::MaxNew);
            return false;
        }
        true
    }

    fn finish(&self, n_prompt: usize, n_cached: usize, elapsed_s: f64) {
        if self.client_gone {
            return;
        }
        let _ = self.tx.send(Event::TokenSnapshot(self.ids.clone()));
        let _ = self.tx.send(Event::Done {
            stop_reason: format!("{:?}", self.stop.unwrap_or(StopReason::MaxNew)),
            n_tokens: self.ids.len(),
            n_prompt,
            n_cached,
            elapsed_s,
            spec: self.spec,
        });
    }
}

struct Prepared {
    rendered_at: Instant,
    req: Box<Request>,
    run: RouteRun,
    prompt: Vec<u32>,
    budget: usize,
    sampler: Q4eSampler,
    top_k: usize,
}

/// A trunk session: its state, the restorable point at the end of its last prompt, and whether
/// a request holds it.
struct Slot {
    state: Option<Qwen4ExpState>,
    point: Option<Qwen4ExpSnap>,
    cache_ns: String,
    busy: bool,
    used: Instant,
}

struct Active {
    rendered_at: Instant,
    admitted_at: Instant,
    /// ms spent restoring the point, in prefill calls and in snapshots (trace lines)
    restore_ms: f64,
    prefill_ms: f64,
    snap_ms: f64,
    req: Box<Request>,
    run: Option<RouteRun>,
    slot: usize,
    prompt: Vec<u32>,
    /// prompt positions already in the state (reused + prefilled)
    filled: usize,
    /// where the prompt's restorable point goes: the start of its last turn header (the
    /// generation prompt a later turn renders differently), else the prompt's end
    snap_at: usize,
    cached: usize,
    stream: Stream,
    next: Option<u32>,
    sampler: Q4eSampler,
    top_k: usize,
    t0: Instant,
    steps: usize,
    fault: bool,
}

fn prepare(
    tok: &Arc<Tokenizer>,
    max_seq: usize,
    req: &mut Request,
) -> Result<(Vec<u32>, usize, Q4eSampler, usize), EngineError> {
    if req.grammar.is_some() {
        return Err(EngineError::invalid_param(
            "response_format is not available on the qwen4_moe route",
            "response_format",
        ));
    }
    if !req.images.is_empty() {
        return Err(EngineError::invalid_param(
            "image and video parts are not available on the qwen4_moe route",
            "messages",
        ));
    }
    let prompt = crate::dsv4_serve::render_prompt_tok(tok, req)?;
    if prompt.iter().any(|&id| id as usize >= tok.vocab_size()) {
        return Err(EngineError::invalid_param("invalid token id", "prompt_ids"));
    }
    let ctx = req.params.max_ctx.map_or(max_seq, |c| c.min(max_seq));
    if prompt.len() >= ctx {
        return Err(EngineError::context_length(format!(
            "prompt ({} tok) leaves no room in the {ctx}-position context",
            prompt.len()
        )));
    }
    let budget = req.params.max_new.min(ctx - prompt.len()).max(1);
    let sc = &req.sampler_cfg;
    if sc.temperature > 0.0 && sc.min_p != 0.0 {
        return Err(EngineError::invalid_param(
            "min_p is not implemented on the qwen4_moe sampler; use top_p/top_k",
            "min_p",
        ));
    }
    if sc.penalty_repeat != 1.0 || sc.penalty_freq != 0.0 || sc.penalty_present != 0.0 {
        return Err(EngineError::invalid_param(
            "repetition / frequency / presence penalties are not implemented on the qwen4_moe route",
            "frequency_penalty",
        ));
    }
    let top_k = if sc.top_k > 0 { sc.top_k as usize } else { 0 };
    let sampler = Q4eSampler::new(sc.temperature, sc.top_p, top_k, sc.seed);
    Ok((prompt, budget, sampler, top_k))
}

fn render_loop(
    tok: Arc<Tokenizer>,
    max_seq: usize,
    rx: Receiver<Box<Request>>,
    load: Arc<RouteLoad>,
    health: Arc<RouteHealth>,
    out: Sender<Prepared>,
) {
    while let Ok(mut req) = rx.recv() {
        let run = load.begin();
        if let Some(ticket) = req.route_ticket.as_ref() {
            load.record_wait(ticket.waited());
        }
        crate::worker::release_request_reservation(&mut req);
        if req.tx.is_closed() {
            run.cancel();
            continue;
        }
        health.begin_request();
        let pr = match prepare(&tok, max_seq, &mut req) {
            Ok((prompt, budget, sampler, top_k)) => Prepared {
                rendered_at: Instant::now(),
                req,
                run,
                prompt,
                budget,
                sampler,
                top_k,
            },
            Err(e) => {
                settle(run, &mut req, Err(e));
                health.end_request();
                continue;
            }
        };
        if let Err(std::sync::mpsc::SendError(mut pr)) = out.send(pr) {
            fail_request(
                &mut pr.req,
                EngineError::engine("the qwen4_moe route stopped serving".to_string()),
            );
            pr.run.fail();
            health.end_request();
            break;
        }
    }
}

/// The idle slot for `prompt`: the longest restorable prefix whose state holds `need` positions,
/// else the least recently used idle slot. Returns (slot, reused positions).
fn pick_slot(
    model: &Qwen4ExpGpu,
    slots: &[Slot],
    cache_ns: &str,
    prompt: &[u32],
    need: usize,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (i, s) in slots.iter().enumerate() {
        if s.busy || s.cache_ns != cache_ns {
            continue;
        }
        if let (Some(st), Some(p)) = (s.state.as_ref(), s.point.as_ref()) {
            let n = p.position();
            if n < prompt.len()
                && p.tokens().len() == n
                && prompt[..n] == *p.tokens()
                && model.state_capacity(st) >= need
                && best.is_none_or(|(_, b)| n > b)
            {
                best = Some((i, n));
            }
        }
    }
    if best.is_some() {
        return best;
    }
    if trace_on() {
        for (i, s) in slots.iter().enumerate() {
            if s.cache_ns == cache_ns
                && let Some(p) = s.point.as_ref()
            {
                let common = p
                    .tokens()
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count();
                eprintln!(
                    "[q4e-reuse] slot {i} busy={} point={} prompt={} common={common} cap_ok={}",
                    s.busy,
                    p.position(),
                    prompt.len(),
                    s.state
                        .as_ref()
                        .is_some_and(|st| model.state_capacity(st) >= need)
                );
            }
        }
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.busy)
        .min_by_key(|(_, s)| (s.state.is_some(), s.used))
        .map(|(i, _)| (i, 0))
}

fn finish(mut a: Active, slots: &mut [Slot], health: &Arc<RouteHealth>) {
    let elapsed = a.t0.elapsed().as_secs_f64();
    a.stream.finish(a.prompt.len(), a.cached, elapsed);
    let stats = ServeStats {
        tokens_out: a.stream.ids.len(),
        n_prompt: a.prompt.len(),
        n_cached: a.cached,
        rounds: a.steps,
    };
    if a.fault {
        health.note_request_fault();
        // a faulted session's state is not trusted again
        slots[a.slot].state = None;
        slots[a.slot].point = None;
    }
    slots[a.slot].busy = false;
    slots[a.slot].used = Instant::now();
    if let Some(run) = a.run.take() {
        if a.fault {
            run.fail();
        } else if a.stream.client_gone {
            run.cancel();
        } else {
            run.finish(stats);
        }
    }
    health.end_request();
}

fn serve_loop(
    cfg: &EngineCfg,
    up: &mut Up,
    rx: &Receiver<Prepared>,
    health: &Arc<RouteHealth>,
) -> Option<String> {
    let mut pending: VecDeque<Prepared> = VecDeque::new();
    let mut act: Vec<Active> = Vec::new();
    let mut slots: Vec<Slot> = (0..cfg.sessions)
        .map(|_| Slot {
            state: None,
            point: None,
            cache_ns: String::new(),
            busy: false,
            used: Instant::now(),
        })
        .collect();
    let mut closing = false;
    loop {
        if act.is_empty() && pending.is_empty() {
            if closing {
                return None;
            }
            health.set_idle_if_free();
            let Ok(pr) = rx.recv() else {
                closing = true;
                continue;
            };
            pending.push_back(pr);
        }
        loop {
            match rx.try_recv() {
                Ok(x) => pending.push_back(x),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    closing = true;
                    break;
                }
            }
        }
        // clients that left end at this step boundary
        let mut i = 0;
        while i < act.len() {
            if act[i].req.tx.is_closed() {
                let a = act.remove(i);
                slots[a.slot].busy = false;
                if let Some(run) = a.run {
                    run.cancel();
                }
                health.end_request();
            } else {
                i += 1;
            }
        }
        pending.retain(|p| {
            if p.req.tx.is_closed() {
                health.end_request();
                false
            } else {
                true
            }
        });
        // admission: every head with a free slot, first come first served
        while act.len() < cfg.sessions
            && let Some(head) = pending.front()
        {
            let need = head.prompt.len() + head.budget + 8;
            let Some((si, reuse)) =
                pick_slot(&up.model, &slots, &head.req.cache_ns, &head.prompt, need)
            else {
                break;
            };
            let mut pr = pending.pop_front().expect("the head exists");
            let t_admit = Instant::now();
            let admitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || -> Result<usize, String> {
                    if reuse > 0 {
                        let Slot { state, point, .. } = &mut slots[si];
                        let st = state.as_mut().expect("a reuse slot holds a state");
                        let p = point.as_ref().expect("a reuse slot holds a point");
                        up.model.restore(&up.e, st, p).map_err(|e| e.to_string())?;
                        return Ok(reuse);
                    }
                    slots[si].state = None;
                    slots[si].point = None;
                    slots[si].cache_ns.clone_from(&pr.req.cache_ns);
                    // room for later turns of the conversation (the reply and a new question land
                    // after the restorable point): ~10 KB a position, so 4K positions is ~40 MB
                    let cap = (need.div_ceil(1024) * 1024 + TURN_HEADROOM).min(cfg.max_seq + 64);
                    let mut st = match up.model.alloc_state_reserve(&up.e, cap, SLOT_RESERVE, None)
                    {
                        Ok(st) => st,
                        Err(_) => {
                            // free every idle session's state and retry once
                            for (j, s) in slots.iter_mut().enumerate() {
                                if j != si && !s.busy {
                                    s.state = None;
                                    s.point = None;
                                }
                            }
                            let _ = up.e.gpu.stream().synchronize();
                            up.e.pool_trim_to_zero();
                            up.model
                                .alloc_state_reserve(&up.e, cap, SLOT_RESERVE, None)
                                .map_err(|e| {
                                    format!("no memory for a {cap}-position session: {e}")
                                })?
                        }
                    };
                    if let Some((draft, depth)) = &up.tether {
                        up.model
                            .arm_tether(&up.e, &mut st, draft, *depth, cfg.chunk)
                            .map_err(|e| e.to_string())?;
                    }
                    slots[si].state = Some(st);
                    Ok(0)
                },
            ));
            let reused = match admitted {
                Ok(Ok(n)) => n,
                Ok(Err(why)) => {
                    eprintln!("[q4e-serve] request_id={:?}: {why}", pr.req.request_id);
                    fail_request(&mut pr.req, EngineError::engine(why));
                    pr.run.fail();
                    health.end_request();
                    continue;
                }
                Err(_) => {
                    let why = "qwen4_moe admission panicked".to_string();
                    fail_request(&mut pr.req, EngineError::engine(why.clone()));
                    pr.run.fail();
                    health.end_request();
                    return Some(why);
                }
            };
            let restore_ms = if reused > 0 {
                let _ = up.e.gpu.stream().synchronize();
                t_admit.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            };
            slots[si].busy = true;
            let _ = pr.req.tx.send(Event::PromptUsage {
                n_prompt: pr.prompt.len(),
                n_cached: reused,
            });
            pr.run.admit();
            let eos = {
                let mut ids = pr.req.params.eos.clone();
                if !pr.req.ignore_eos && !ids.contains(&cfg.eos) {
                    ids.push(cfg.eos);
                }
                ids
            };
            let stream = Stream {
                spec: None,
                tok: cfg.tok.clone(),
                tx: pr.req.tx.clone(),
                eos,
                stops: pr.req.stop_strings.clone(),
                stop_ids: pr.req.stop_token_ids.clone(),
                budget: pr.budget,
                ids: Vec::new(),
                bytes: Vec::new(),
                emitted: 0,
                text: String::new(),
                stop: None,
                client_gone: false,
            };
            let snap_at = cfg
                .turn_start
                .and_then(|id| pr.prompt.iter().rposition(|&t| t == id))
                .filter(|&at| at > reused)
                .unwrap_or(pr.prompt.len());
            if let Some(t) = pr.req.ttft.as_ref() {
                t.mark_prime_start();
            }
            act.push(Active {
                rendered_at: pr.rendered_at,
                admitted_at: Instant::now(),
                restore_ms,
                prefill_ms: 0.0,
                snap_ms: 0.0,
                req: pr.req,
                run: Some(pr.run),
                slot: si,
                prompt: pr.prompt,
                filled: reused,
                snap_at,
                cached: reused,
                stream,
                next: None,
                sampler: pr.sampler,
                top_k: pr.top_k,
                t0: Instant::now(),
                steps: 0,
                fault: false,
            });
        }
        if act.is_empty() {
            continue;
        }
        let mut done: Vec<usize> = Vec::new();
        // prefill: calls back to back, oldest prefilling request first, until one chunk's worth
        // of tokens ran this step (a long cold prompt takes the whole budget; a burst of later
        // turns, each a few dozen new tokens, all prefill in this step)
        let mut budget_left = cfg.chunk;
        while budget_left > 0
            && let Some(i) = act
                .iter()
                .enumerate()
                .position(|(j, a)| a.filled < a.prompt.len() && !done.contains(&j))
        {
            let a = &mut act[i];
            let s0 = a.filled;
            let mut s1 = (s0 + budget_left).min(a.prompt.len());
            if s0 < a.snap_at && s1 > a.snap_at {
                s1 = a.snap_at;
            }
            budget_left -= s1 - s0;
            let si = a.slot;
            let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut st = slots[si]
                    .state
                    .take()
                    .expect("an active request's slot holds a state");
                let run = |st: &mut Qwen4ExpState| {
                    up.model.prefill_extend_ahead(
                        &up.e,
                        &a.prompt[s0..s1],
                        st,
                        cfg.chunk,
                        &a.prompt[s1..],
                    )
                };
                let t_pf = Instant::now();
                let mut out = run(&mut st);
                if out
                    .as_ref()
                    .is_err_and(|e| e.to_string().contains("OUT_OF_MEMORY"))
                {
                    // shed the other sessions' workspaces and the idle sessions' states, retry once
                    for (j, s) in slots.iter_mut().enumerate() {
                        if j == si {
                            continue;
                        }
                        if s.busy {
                            if let Some(o) = s.state.as_mut() {
                                up.model.shed_workspace(o);
                            }
                        } else {
                            s.state = None;
                            s.point = None;
                        }
                    }
                    let _ = up.e.gpu.stream().synchronize();
                    up.e.pool_trim_to_zero();
                    out = run(&mut st);
                }
                // every chunk hands its chunk-sized workspace back, so interleaved prefills of
                // several sessions reuse one pool region instead of holding one each
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
                up.model.shed_workspace(&mut st);
                let t_sn = Instant::now();
                let res = out.map_err(|e| e.to_string()).and_then(|logits| {
                    let point = if s1 == a.snap_at {
                        Some(up.model.snapshot(&up.e, &st).map_err(|e| e.to_string())?)
                    } else {
                        None
                    };
                    Ok((logits, point, pf_ms, t_sn.elapsed().as_secs_f64() * 1e3))
                });
                slots[si].state = Some(st);
                res
            }));
            let slot = &mut slots[si];
            a.steps += 1;
            match called {
                Ok(Ok((logits, point, pf_ms, sn_ms))) => {
                    a.filled = s1;
                    a.prefill_ms += pf_ms;
                    a.snap_ms += sn_ms;
                    if let Some(p) = point {
                        slot.point = Some(p);
                    }
                    if s1 == a.prompt.len() {
                        if let Some(tt) = a.req.ttft.as_ref() {
                            tt.mark_prime_end();
                            tt.mark_first_decode();
                        }
                        if trace_on() {
                            eprintln!(
                                "[q4e-ttft] request_id={:?} prompt={} cached={} since_render={:.0}ms \
                                 since_admit={:.0}ms restore={:.1}ms prefill={:.1}ms snapshot={:.1}ms \
                                 prefill_calls={}",
                                a.req.request_id,
                                a.prompt.len(),
                                a.cached,
                                a.rendered_at.elapsed().as_secs_f64() * 1e3,
                                a.admitted_at.elapsed().as_secs_f64() * 1e3,
                                a.restore_ms,
                                a.prefill_ms,
                                a.snap_ms,
                                a.steps
                            );
                        }
                        let t = a.sampler.sample_row(&logits);
                        if a.stream.push(t) {
                            a.next = Some(t);
                        } else {
                            done.push(i);
                        }
                    }
                }
                Ok(Err(why)) => {
                    eprintln!(
                        "[q4e-serve] request_id={:?}: prefill: {why}",
                        a.req.request_id
                    );
                    fail_request(&mut a.req, EngineError::engine(why));
                    a.fault = true;
                    done.push(i);
                }
                Err(_) => return Some("qwen4_moe prefill panicked".into()),
            }
        }
        // decode: every generating request, batched when several
        let gens: Vec<usize> = (0..act.len())
            .filter(|&i| act[i].next.is_some() && !done.contains(&i))
            .collect();
        // A Tether session always prefills at least one fresh row after a
        // restore. This also refreshes the residual ring after a cancelled turn.
        if let [i] = gens.as_slice()
            && let Some((draft, depth)) = &up.tether
            && act[*i].sampler.greedy()
            && act[*i].stream.budget - act[*i].stream.ids.len() >= 2
        {
            let a = &mut act[*i];
            let n = (*depth).min(a.stream.budget - a.stream.ids.len() - 1);
            let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let st = slots[a.slot].state.as_mut().expect("state");
                let mut stops = a.stream.eos.clone();
                stops.extend_from_slice(&a.stream.stop_ids);
                up.model
                    .tether_step(&up.e, st, draft, a.next.expect("generating"), n, &stops)
                    .map_err(|e| e.to_string())
            }));
            match called {
                Ok(Ok((tokens, accepted))) => {
                    a.steps += 1;
                    let usage = a.stream.spec.get_or_insert_with(SpecUsage::default);
                    usage.rounds += 1;
                    usage.drafted += n as u64;
                    // Stop strings and cancellation may end inside the verified
                    // burst. Never forward its suffix or count it as consumed.
                    for (j, t) in tokens.into_iter().enumerate() {
                        if j < accepted {
                            a.stream.spec.as_mut().unwrap().accepted += 1;
                        }
                        if !a.stream.push(t) {
                            done.push(*i);
                            break;
                        }
                        a.next = Some(t);
                    }
                }
                Ok(Err(why)) => {
                    fail_request(&mut a.req, EngineError::engine(why));
                    a.fault = true;
                    done.push(*i);
                }
                Err(_) => return Some("qwen4_moe Tether decode panicked".into()),
            }
        } else if !gens.is_empty() {
            let batched = gens.len() > 1
                && gens.iter().all(|&i| {
                    act[i].sampler.greedy() || (act[i].top_k > 0 && act[i].top_k <= BATCH_TOP_K)
                });
            let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || -> Result<Vec<u32>, String> {
                    if batched {
                        let ids: Vec<u32> = gens
                            .iter()
                            .map(|&i| act[i].next.expect("generating"))
                            .collect();
                        let mut held: Vec<(usize, Qwen4ExpState)> = gens
                            .iter()
                            .map(|&i| (i, slots[act[i].slot].state.take().expect("state")))
                            .collect();
                        let out = {
                            let mut refs: Vec<&mut Qwen4ExpState> =
                                held.iter_mut().map(|(_, s)| s).collect();
                            up.model
                                .decode_batch_topk(&up.e, &ids, &mut refs, BATCH_TOP_K)
                        };
                        for (i, st) in held {
                            slots[act[i].slot].state = Some(st);
                        }
                        let (pairs, stride) = out.map_err(|e| e.to_string())?;
                        Ok(gens
                            .iter()
                            .enumerate()
                            .map(|(r, &i)| {
                                act[i]
                                    .sampler
                                    .sample_topk(&pairs[r * stride..(r + 1) * stride])
                            })
                            .collect())
                    } else {
                        let mut toks = Vec::with_capacity(gens.len());
                        for &i in &gens {
                            let t = act[i].next.expect("generating");
                            let st = slots[act[i].slot].state.as_mut().expect("state");
                            let k = act[i].top_k;
                            if !act[i].sampler.greedy() && (1..=32).contains(&k) {
                                // device top-k: k pairs back instead of the [vocab] row
                                let top = up
                                    .model
                                    .decode_step_topk(&up.e, t, st, k)
                                    .map_err(|e| e.to_string())?;
                                toks.push(act[i].sampler.sample_topk(&top));
                            } else {
                                let row = up
                                    .model
                                    .decode_step(&up.e, t, st)
                                    .map_err(|e| e.to_string())?;
                                toks.push(act[i].sampler.sample_row(&row));
                            }
                        }
                        Ok(toks)
                    }
                },
            ));
            match called {
                Ok(Ok(toks)) => {
                    for (&i, &t) in gens.iter().zip(&toks) {
                        let a = &mut act[i];
                        a.steps += 1;
                        if a.stream.push(t) {
                            a.next = Some(t);
                        } else {
                            done.push(i);
                        }
                    }
                }
                Ok(Err(why)) => {
                    eprintln!(
                        "[q4e-serve] decode: {why}; failing {} request(s)",
                        gens.len()
                    );
                    for &i in &gens {
                        fail_request(&mut act[i].req, EngineError::engine(why.clone()));
                        act[i].fault = true;
                        done.push(i);
                    }
                }
                Err(_) => return Some("qwen4_moe decode panicked".into()),
            }
        }
        done.sort_unstable();
        done.dedup();
        for &i in done.iter().rev() {
            let a = act.remove(i);
            finish(a, &mut slots, health);
        }
    }
}
