//! qwen4_moe serve route: Qwen4-35B-A3B (the qwen4_exp engine, `memra_engine::qwen4exp_gpu`) through
//! the worker's `Cmd::Generate(Request) -> Event` contract. The HTTP surface (OpenAI routes, the
//! chat renderer, streaming SSE) is the shared one; this module is the worker side.
//!
//! Sessions. Up to `MEMRA_Q4E_SESSIONS` (default 4, EXL3 1) trunk states live at once, each with its token
//! history and a restorable point (`Qwen4ExpSnap`) at the end of its last prompt. A request takes
//! the same-namespace idle session whose point is the longest prefix of its prompt (a later turn of the same
//! conversation: the previous prompt is a prefix of the new one), restores it and prefills only the
//! rest; the reused positions are the request's `cached_tokens`. Otherwise it takes the least
//! recently used idle session with a fresh state sized to the prompt plus its budget.
//!
//! Each step runs one chunk of the oldest unfinished prompt, then a separate decode
//! for each generating session. Peer arrivals and cancellations cannot change the
//! chunk geometry or move a running request onto a different reduction order.
//!
//! Residency (env, read at load): `MEMRA_Q4E_SEAMS` (default `kvq,idxq=q8,trunkw8,hostcache=128`),
//! `MEMRA_Q4E_PROMOTE_RESERVE_MIB` (default 4400: expert layers move onto the card in layer order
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
    LoadOptions, Q4eSampler, Qwen4ExpGpu, Qwen4ExpSnap, Qwen4ExpState, Qwen4Mm, Tether,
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

/// `MEMRA_Q4E_TETHER_CUTOFF` (default 0.2): Tether's confidence admission on the server route.
fn tether_cutoff() -> f32 {
    static C: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("MEMRA_Q4E_TETHER_CUTOFF")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|c| (0.0..=1.0).contains(c))
            .unwrap_or(0.2)
    })
}

struct Ready {
    max_seq: usize,
}

struct EngineCfg {
    exl3: bool,
    tether: Option<(PathBuf, usize)>,
    /// DFlash2 drafter: (checkpoint dir, admission cutoff, trimmed-head id list).
    dflash2: Option<(PathBuf, f32, Option<PathBuf>)>,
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

/// The plan hash `memra model` writes to `artifact.lock` (`plan_sha256`).
fn plan_sha256(plan: &memra_gguf::model_plan::ModelPlan) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(format!("{plan:#?}\n").as_bytes())
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

/// An armed `MEMRA_REWRITE_BUNDLE` must name this checkpoint and plan: the lock's family is
/// `qwen4_moe`, its `config_sha256` is this directory's `config.json` and its `plan_sha256` is the
/// plan this binary compiles from it. Any rewrite receipts it carries must load against that plan.
/// The route then runs the qwen4_exp engine's own program; it executes no plan rewrite.
pub(crate) fn install_q4e_rewrite_bundle(bundle: &Path, dir: &Path) -> Result<String, String> {
    use sha2::Digest;
    let lock = std::fs::read_to_string(bundle.join("artifact.lock"))
        .map_err(|e| format!("rewrite bundle {}: artifact.lock: {e}", bundle.display()))?;
    let field = |k: &str| {
        lock.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .map(str::to_string)
    };
    if field("family").as_deref() != Some("qwen4_moe") {
        return Err(format!(
            "rewrite bundle {}: artifact.lock family {:?} is not qwen4_moe",
            bundle.display(),
            field("family")
        ));
    }
    let config = std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?;
    let config_hash: String = sha2::Sha256::digest(&config)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect();
    if field("config_sha256").as_deref() != Some(config_hash.as_str()) {
        return Err(format!(
            "rewrite bundle {}: artifact.lock config_sha256 does not match {}",
            bundle.display(),
            dir.join("config.json").display()
        ));
    }
    let plan = qwen4_moe_plan(dir)?;
    let plan_hash = plan_sha256(&plan);
    if field("plan_sha256").as_deref() != Some(plan_hash.as_str()) {
        return Err(format!(
            "rewrite bundle {}: artifact.lock plan_sha256 {:?} is not this binary's plan {plan_hash}",
            bundle.display(),
            field("plan_sha256")
        ));
    }
    if bundle.join("rewrite-receipts.tsv").exists() {
        memra_gguf::execution_manifest::RewriteQualifications::load(bundle, &plan)
            .map_err(|e| format!("rewrite bundle {}: {e}", bundle.display()))?;
    }
    Ok(plan_hash)
}

fn qwen4_moe_plan(dir: &Path) -> Result<memra_gguf::model_plan::ModelPlan, String> {
    let mc = memra_gguf::config::ModelConfig::from_config_json(&dir.join("config.json"))
        .map_err(|e| format!("qwen4_moe config.json: {e}"))?;
    let pack = memra_gguf::model_packs::by_alias("qwen4_moe")
        .ok_or("the qwen4_moe pack is not in this build")?;
    pack.compile_plan(&mc).map_err(|e| e.to_string())
}

pub fn load(name: &str, dir: &Path, tok: Arc<Tokenizer>) -> Result<Qwen4ExpModel, String> {
    let config_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("qwen4_moe model {name:?}: config.json: {e}"))?;
    if let Some(bundle) = std::env::var_os("MEMRA_REWRITE_BUNDLE") {
        let plan = install_q4e_rewrite_bundle(Path::new(&bundle), dir)
            .map_err(|e| format!("qwen4_moe model {name:?}: {e}"))?;
        eprintln!(
            "[qwen4exp-serve] {name}: rewrite bundle {} installed for plan {plan}; the route runs \
             the qwen4_exp engine's own program, no rewrite",
            Path::new(&bundle).display()
        );
    }
    let cfg = route_cfg(name, dir, &config_text, tok.clone())?;
    let sessions = cfg.sessions;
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

/// The route's configuration from the model directory and the environment, shared by the
/// serving thread and the checkpoint runner so both run one program.
fn route_cfg(
    name: &str,
    dir: &Path,
    config_text: &str,
    tok: Arc<Tokenizer>,
) -> Result<EngineCfg, String> {
    let json: serde_json::Value =
        serde_json::from_str(config_text).map_err(|e| format!("qwen4_moe {name:?}: {e}"))?;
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
    let dflash2 = match std::env::var_os("MEMRA_Q4E_DFLASH2") {
        Some(path) if !path.is_empty() => {
            if !exl3 || sessions != 1 || tether.is_some() {
                return Err("DFlash2 requires Qwen4 EXL3, one session and no Tether".into());
            }
            let cutoff = match std::env::var("MEMRA_Q4E_D2_CUTOFF") {
                Ok(v) => v
                    .parse::<f32>()
                    .ok()
                    .filter(|c| (0.0..=1.0).contains(c))
                    .ok_or("MEMRA_Q4E_D2_CUTOFF wants a number in 0..=1")?,
                Err(_) => 0.3,
            };
            let trim = std::env::var_os("MEMRA_Q4E_D2_TRIM").map(PathBuf::from);
            Some((PathBuf::from(path), cutoff, trim))
        }
        _ => None,
    };
    let cfg = EngineCfg {
        exl3,
        tether,
        dflash2,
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
    Ok(cfg)
}

/// The numeric class the route's checkpoint runner declares. The route is not the F32
/// reference program even with its value-narrowing seams off (`kvq`, `trunkw8`, `idxq`): on the
/// official BF16 checkpoint it matched the Transformers F32 argmax and top 10 but differed by up
/// to 1.7e-3, 34 times the F32 class band (research/modelplan-onboarding-qwen4-exl3-20261215/
/// checkpoint-bf16/route-parity/). Its own class has no band yet: a band must come from a
/// reference of this program, so the gate refuses the comparison instead of passing it.
pub fn served_numeric_class() -> Result<&'static str, String> {
    use memra_engine::qwen4exp_gpu as q;
    let mut lossy: Vec<String> = ["kvq", "trunkw8"]
        .into_iter()
        .filter(|s| q::seam_state(s) != Some(false))
        .map(str::to_string)
        .collect();
    if q::idxq_mode_name() != "f32" {
        lossy.push(format!("idxq={}", q::idxq_mode_name()));
    }
    if lossy.is_empty() {
        Ok(CHECKPOINT_CLASS)
    } else {
        Err(format!(
            "the route's seams {} store values in fewer bits; the runner measures only the route \
             with them off (set MEMRA_Q4E_SEAMS=kvq=0,trunkw8=0,idxq=f32)",
            lossy.join(",")
        ))
    }
}

/// The route's own program: the checkpoint's BF16 values through the route's kernels (BF16
/// twins of the trunk and router, its attention and MoE paths) with F32 accumulation. No pack
/// declares a band for it.
pub const CHECKPOINT_CLASS: &str = "qwen4-moe-route-bf16-twins";

/// The checkpoint gate's native side for this route: bring the route up exactly as the
/// serving thread does (same configuration, seams, residency and warm-up), then prefill
/// `tokens` with the route's own prefill schedule and return the last row's logits with the
/// numeric class of the program that produced them.
pub fn checkpoint_logits(
    dir: &Path,
    tok: Arc<Tokenizer>,
    tokens: &[u32],
) -> Result<(&'static str, Vec<f32>), String> {
    if tokens.is_empty() {
        return Err("no tokens".into());
    }
    let config_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("config.json: {e}"))?;
    let cfg = route_cfg("checkpoint", dir, &config_text, tok)?;
    let Up {
        e,
        model,
        tower,
        tower_dir,
        tether,
        d2,
    } = bring_up(&cfg)?;
    // the route masks head rows past the tokenizer (ids no text encodes) for sampling only;
    // the gate compares the head's own rows, so the runner keeps all of them
    let rows = model.vocab();
    let model = model.for_generation(&e, rows).map_err(|e| e.to_string())?;
    let up = Up {
        e,
        model,
        tower,
        tower_dir,
        tether,
        d2,
    };
    let class = served_numeric_class()?;
    let err = |e: Box<dyn std::error::Error>| e.to_string();
    let mut st = up
        .model
        .alloc_state_reserve(&up.e, tokens.len() + 10, cfg.chunk, None)
        .map_err(err)?;
    let headers: Vec<usize> = cfg
        .turn_start
        .map(|id| (1..tokens.len()).filter(|&i| tokens[i] == id).collect())
        .unwrap_or_default();
    let headers = with_grid(headers, tokens.len(), 0);
    let (mut filled, mut last) = (0, Vec::new());
    while filled < tokens.len() {
        let end = prefill_end(filled, tokens.len(), &headers, cfg.chunk);
        last = up
            .model
            .prefill_extend_ahead(
                &up.e,
                &tokens[filled..end],
                &mut st,
                cfg.chunk,
                &tokens[end..],
            )
            .map_err(err)?;
        filled = end;
    }
    Ok((class, last))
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
    /// The vision tower (image and video input), when one is found (`vision_dir`). A request
    /// that needs more than `LONG_CONTEXT` positions drops it from the device (~1.8 GB on a card
    /// that needs every byte for a 256K context); the next image request loads it again.
    tower: Option<memra_engine::vision::VisionTower>,
    tower_dir: Option<PathBuf>,
    tether: Option<(Tether, usize)>,
    d2: Option<D2Up>,
}

/// The loaded DFlash2 drafter, its trimmed head and admission cutoff.
struct D2Up {
    draft: memra_engine::dflash::DflashDraft,
    trim: Option<memra_engine::qwen4exp_gpu::HeadTrim>,
    cutoff: f32,
}

/// Where the route's vision tower lives: `MEMRA_VISION_DIR` when set, else the checkpoint's
/// sibling `<dir>-vision` holding `outside.safetensors` (the BF16 `model.visual.*` tensors; the
/// EXL3 export quantizes the tower, so it is extracted from the FP8 or BF16 checkpoint).
/// `MEMRA_VISION=0` turns image input off.
fn vision_dir(dir: &Path) -> Option<PathBuf> {
    if std::env::var("MEMRA_VISION").as_deref() == Ok("0") {
        return None;
    }
    if let Some(d) = std::env::var_os("MEMRA_VISION_DIR").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(d));
    }
    let name = dir.file_name()?.to_string_lossy();
    let sib = dir.with_file_name(format!("{name}-vision"));
    sib.join("outside.safetensors").is_file().then_some(sib)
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
        // `host` residency covers the BF16 source's fused banks too (raw BF16 in host memory,
        // each routed expert upcast per call: the same values as device F32 banks)
        host_bf16_banks: !cfg.experts_device,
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
        } else if cfg.dflash2.is_some() {
            "dflash2"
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
    // The tower is checked from its header at boot and never resident: it is loaded per image
    // request and freed before that request's prefill, so text traffic keeps every byte (a
    // resident f32 tower cost about 3.5 GB of headroom on a 24 GB card, and even one boot-time
    // load left 1.8 GB behind; a 231K-position prompt then ran out of memory).
    let tower_dir = vision_dir(&cfg.dir);
    let tower = match tower_dir.as_deref() {
        Some(dir) => {
            let width = memra_engine::vision::VisionTower::probe_out_width(dir).map_err(err)?;
            if width != model.hidden() {
                return Err(format!(
                    "vision tower at {} emits {} wide rows; the trunk is {} wide",
                    dir.display(),
                    width,
                    model.hidden()
                ));
            }
            eprintln!(
                "[q4e-serve] {}: image and video input from {}",
                cfg.name,
                dir.display()
            );
            crate::QWEN4_VISION_SERVING.store(true, std::sync::atomic::Ordering::Release);
            None::<memra_engine::vision::VisionTower>
        }
        None => None,
    };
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
            .tether_step(&e, &mut st, draft, bonus, *depth, &[], None, 0.0)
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
    let d2 = match &cfg.dflash2 {
        Some((dir, cutoff, trim)) => {
            let draft =
                memra_engine::dflash::DflashDraft::load_causal_dflash2(&e, dir).map_err(err)?;
            model.d2_check(&draft, cfg.chunk).map_err(err)?;
            let trim = match trim {
                Some(file) => {
                    let ids = std::fs::read_to_string(file)
                        .map_err(|x| x.to_string())?
                        .split_whitespace()
                        .map(str::parse)
                        .collect::<Result<Vec<u32>, _>>()
                        .map_err(|x| x.to_string())?;
                    Some(q::HeadTrim::build(&e, &model, &ids, "d2-trim").map_err(err)?)
                }
                None => None,
            };
            eprintln!(
                "[q4e-serve] DFlash2 from {} cutoff={cutoff} trim={}",
                dir.display(),
                trim.is_some()
            );
            Some(D2Up {
                draft,
                trim,
                cutoff: *cutoff,
            })
        }
        None => None,
    };
    Ok(Up {
        e,
        model,
        tower,
        tower_dir,
        tether,
        d2,
    })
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
    /// Image and video units, one per pad run of `prompt`, in order.
    images: Vec<memra_engine::vision_pre::VisionUnit>,
    /// The first vision pad row (`usize::MAX` on a text prompt): rows below it have plain
    /// positions, so restorable points at or below it serve any prompt with the same prefix.
    vision_at: usize,
    budget: usize,
    sampler: Q4eSampler,
    top_k: usize,
}

/// A trunk session: its state, the restorable point at the end of its last prompt, and whether
/// a request holds it.
struct Slot {
    state: Option<Qwen4ExpState>,
    point: Option<Qwen4ExpSnap>,
    /// DFlash2 drafting session of `state`, and the draft KV tail saved with `point`.
    d2: Option<memra_engine::qwen4exp_gpu::D2Session>,
    d2_point: Option<memra_engine::dflash::DflashKvTail>,
    /// Checkpoints below `point` (ascending), each with its draft KV tail: the conversation's
    /// first user-turn header (the end of the system prompt and tools) and every
    /// `CHECKPOINT_EVERY` positions after it below `CHECKPOINT_BELOW`. A new conversation
    /// that shares a prefix with this one restores at the longest matching checkpoint. They
    /// stay valid while `point` moves on (rows below them are never rewritten); a restore at
    /// one drops `point` and the checkpoints past it.
    cps: Vec<(Qwen4ExpSnap, Option<memra_engine::dflash::DflashKvTail>)>,
    cache_ns: String,
    busy: bool,
    used: Instant,
    /// The side slot (see `SIDE_PROMPT`): drafts with DFlash2 like a conversation slot, never
    /// with Tether.
    side: bool,
}

/// With a drafter the route keeps one session for conversations plus a side slot that takes a
/// small unrelated request (a client's title or quota call, at most `SIDE_PROMPT` prompt
/// tokens and `SIDE_POSITIONS` positions) while the conversation slot holds at least
/// `SIDE_KEEP` positions of a conversation, so that request does not evict it. Each slot holds
/// its own DFlash2 session and verify graphs; a decode step serves each generating request on
/// its own slot's path.
const SIDE_PROMPT: usize = 8192;
const SIDE_POSITIONS: usize = 16384;
const SIDE_KEEP: usize = 4096;

impl Slot {
    /// Forget the session: state, both restorable points and the drafting session.
    fn clear(&mut self) {
        self.state = None;
        self.point = None;
        self.d2 = None;
        self.d2_point = None;
        self.cps.clear();
    }
}

/// Checkpoint spacing and range: every 4K positions below 64K (past 64K the pool is trimmed
/// per chunk and device memory is kept for the context itself), at most `CHECKPOINTS` per slot
/// (64 MiB of recurrent state each). Claude Code's first request is ~32.5K tokens whose first
/// ~21K are the same for every session started in one directory.
const CHECKPOINT_EVERY: usize = 4096;
/// Positions past which a request is a long-context one: it takes no grid checkpoints and frees
/// the other idle sessions before it allocates.
const LONG_CONTEXT: usize = 1 << 17;
const CHECKPOINT_BELOW: usize = 1 << 16;
const CHECKPOINTS: usize = 6;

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
    /// the prompt's turn headers past the restored rows: every one is a prefill boundary
    headers: Vec<usize>,
    /// where the prompt's restorable point goes: the start of its last turn header (the
    /// generation prompt a later turn renders differently); `usize::MAX` (none) without a header
    snap_at: usize,
    /// where this prompt's checkpoints go (see `Slot::cps`), ascending
    cp_at: Vec<usize>,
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
    if !req.images.is_empty()
        && !crate::QWEN4_VISION_SERVING.load(std::sync::atomic::Ordering::Acquire)
    {
        return Err(EngineError::invalid_param(
            "image and video input is not enabled on this qwen4_moe deployment (no vision tower)",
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
    if sc.penalty_repeat != 1.0 || sc.penalty_freq != 0.0 {
        return Err(EngineError::invalid_param(
            "repetition / frequency penalties are not implemented on the qwen4_moe route",
            "frequency_penalty",
        ));
    }
    let top_k = sc.top_k;
    let sampler =
        Q4eSampler::new(sc.temperature, sc.top_p, top_k, sc.seed).with_presence(sc.penalty_present);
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
                images: std::mem::take(&mut req.images),
                vision_at: prompt
                    .iter()
                    .position(|&t| t == Qwen4Mm::IMAGE_PAD || t == Qwen4Mm::VIDEO_PAD)
                    .unwrap_or(usize::MAX),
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
    // the longest restorable prefix this prompt may take: its first vision pad row (the pad ids
    // say nothing of the image behind them)
    limit: usize,
) -> Option<(usize, usize, Option<usize>)> {
    let mut best: Option<(usize, usize, Option<usize>)> = None;
    for (i, s) in slots.iter().enumerate() {
        if s.busy || s.cache_ns != cache_ns {
            continue;
        }
        let Some(st) = s.state.as_ref() else { continue };
        if model.state_capacity(st) < need {
            continue;
        }
        let points = s
            .point
            .as_ref()
            .map(|p| (p, None))
            .into_iter()
            .chain(s.cps.iter().enumerate().map(|(ci, (p, _))| (p, Some(ci))));
        for (p, cp) in points {
            let n = p.position();
            if n < prompt.len()
                && n <= limit
                && p.tokens().len() == n
                && prompt[..n] == *p.tokens()
                && best.is_none_or(|(_, b, _)| n > b)
            {
                best = Some((i, n, cp));
            }
        }
    }
    if best.is_some() {
        return best;
    }
    // A small unrelated request goes to the side slot when every conversation slot is busy or
    // holds a conversation worth keeping.
    let keeps = |s: &Slot| {
        s.busy
            || s.point
                .as_ref()
                .map(|p| p.position())
                .or_else(|| s.cps.last().map(|(p, _)| p.position()))
                .is_some_and(|n| n >= SIDE_KEEP)
    };
    if prompt.len() <= SIDE_PROMPT
        && need <= SIDE_POSITIONS
        && slots.iter().filter(|s| !s.side).all(keeps)
        && let Some(i) = slots.iter().position(|s| s.side && !s.busy)
    {
        return Some((i, 0, None));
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
        .filter(|(_, s)| !s.side)
        .min_by_key(|(_, s)| (s.state.is_some(), s.used))
        .map(|(i, _)| (i, 0, None))
}

fn finish(name: &str, mut a: Active, slots: &mut [Slot], health: &Arc<RouteHealth>) {
    let elapsed = a.t0.elapsed().as_secs_f64();
    if a.stream.client_gone && !a.fault {
        eprintln!(
            "[abort] client disconnected: model {name:?}, prompt {} ({} cached, {} fed), {} tokens out; slot {} freed",
            a.prompt.len(),
            a.cached,
            a.filled,
            a.stream.ids.len(),
            a.slot
        );
    }
    if !a.fault {
        a.stream.finish(a.prompt.len(), a.cached, elapsed);
    }
    let stats = ServeStats {
        tokens_out: a.stream.ids.len(),
        n_prompt: a.prompt.len(),
        n_cached: a.cached,
        rounds: a.steps,
    };
    if a.fault {
        health.note_request_fault();
        // a faulted session's state is not trusted again
        slots[a.slot].clear();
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

/// The end of the next prefill call: at most `chunk` rows, and never across a turn header of the
/// prompt itself. A prompt therefore splits at EVERY header whether its prefix was restored or
/// prefilled fresh, and a restorable point sits only at a header, so a request served from a
/// restored point makes exactly the calls a fresh prefill makes (one numeric program per request).
/// No row count from another request enters this schedule.
/// A prompt's prefill boundaries past `from`: its turn headers plus the checkpoint grid
/// (multiples of `CHECKPOINT_EVERY` below `CHECKPOINT_BELOW`), ascending. Every request
/// splits at all of them, restored or fresh.
fn with_grid(mut headers: Vec<usize>, len: usize, from: usize) -> Vec<usize> {
    headers.extend(
        (1..)
            .map(|k| k * CHECKPOINT_EVERY)
            .take_while(|&g| g < len.min(CHECKPOINT_BELOW))
            .filter(|&g| g > from),
    );
    headers.sort_unstable();
    headers.dedup();
    headers
}

/// Past this position a prefill call takes at most `LONG_CHUNK` rows. With the int8 gate weights a
/// 1024-row chunk fits all the way to 256K on a 24 GB card with DFlash2 armed (0.52 GB free past
/// 196K in the probe); the last quarter keeps 512-row calls for the server's other slot and
/// checkpoints.
const LONG_CHUNK_FROM: usize = 3 << 16;
const LONG_CHUNK: usize = 512;

fn prefill_end(filled: usize, len: usize, headers: &[usize], chunk: usize) -> usize {
    let chunk = if filled >= LONG_CHUNK_FROM {
        chunk.min(LONG_CHUNK)
    } else {
        chunk
    };
    let limit = headers
        .iter()
        .copied()
        .find(|&h| h > filled)
        .unwrap_or(len)
        .min(len);
    filled.saturating_add(chunk).min(limit)
}

fn serve_loop(
    cfg: &EngineCfg,
    up: &mut Up,
    rx: &Receiver<Prepared>,
    health: &Arc<RouteHealth>,
) -> Option<String> {
    let mut pending: VecDeque<Prepared> = VecDeque::new();
    let mut act: Vec<Active> = Vec::new();
    let side = usize::from(up.d2.is_some() || up.tether.is_some());
    let mut slots: Vec<Slot> = (0..cfg.sessions + side)
        .map(|i| Slot {
            state: None,
            point: None,
            d2: None,
            d2_point: None,
            cps: Vec::new(),
            cache_ns: String::new(),
            busy: false,
            used: Instant::now(),
            side: i >= cfg.sessions,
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
                eprintln!(
                    "[abort] client disconnected: model {:?}, prompt {} ({} cached, {} fed), {} tokens out; slot {} freed",
                    cfg.name,
                    a.prompt.len(),
                    a.cached,
                    a.filled,
                    a.stream.ids.len(),
                    a.slot
                );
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
        while act.len() < slots.len()
            && let Some(head) = pending.front()
        {
            let need = head.prompt.len() + head.budget + 8;
            let Some((si, reuse, from_cp)) = pick_slot(
                &up.model,
                &slots,
                &head.req.cache_ns,
                &head.prompt,
                need,
                head.vision_at,
            ) else {
                break;
            };
            let mut pr = pending.pop_front().expect("the head exists");
            let t_admit = Instant::now();
            let admitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || -> Result<usize, String> {
                    if reuse > 0 {
                        let Slot {
                            state,
                            point,
                            d2_point,
                            cps,
                            ..
                        } = &mut slots[si];
                        let st = state.as_mut().expect("a reuse slot holds a state");
                        if let Some(ci) = from_cp {
                            // the rows past the checkpoint are about to be rewritten
                            *point = None;
                            *d2_point = None;
                            cps.truncate(ci + 1);
                            let (p, _) = &cps[ci];
                            up.model.restore(&up.e, st, p).map_err(|e| e.to_string())?;
                        } else {
                            let p = point.as_ref().expect("a reuse slot holds a point");
                            up.model.restore(&up.e, st, p).map_err(|e| e.to_string())?;
                        }
                        if let Some(d2) = &up.d2 {
                            let Slot {
                                state,
                                d2: sess,
                                d2_point,
                                cps,
                                ..
                            } = &mut slots[si];
                            let st = state.as_ref().expect("a reuse slot holds a state");
                            let tail = match from_cp {
                                Some(ci) => cps[ci].1.as_ref(),
                                None => d2_point.as_ref(),
                            };
                            *sess = Some(
                                up.model
                                    .d2_session(&up.e, st, &d2.draft, cfg.chunk, tail)
                                    .map_err(|e| e.to_string())?,
                            );
                        }
                        return Ok(reuse);
                    }
                    slots[si].clear();
                    slots[si].cache_ns.clone_from(&pr.req.cache_ns);
                    // A long context needs every byte the card has: other idle sessions go
                    // first (their prefill transients and checkpoints are what a 256K prefill
                    // runs out against).
                    if need > LONG_CONTEXT {
                        for (j, s) in slots.iter_mut().enumerate() {
                            if j != si && !s.busy {
                                s.clear();
                            }
                        }
                        if pr.images.is_empty() && up.tower.take().is_some() {
                            eprintln!(
                                "[q4e-serve] {}: vision tower released for a {need}-position request",
                                cfg.name
                            );
                        }
                        let _ = up.e.gpu.stream().synchronize();
                        up.e.pool_trim_to_zero();
                    }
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
                                    s.clear();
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
                    if let Some((draft, depth)) = &up.tether
                        && !slots[si].side
                    {
                        up.model
                            .arm_tether(&up.e, &mut st, draft, *depth, cfg.chunk)
                            .map_err(|e| e.to_string())?;
                    }
                    if let Some(d2) = &up.d2 {
                        slots[si].d2 = Some(
                            up.model
                                .arm_dflash2(&up.e, &mut st, &d2.draft, cfg.chunk)
                                .map_err(|e| e.to_string())?,
                        );
                    }
                    slots[si].state = Some(st);
                    Ok(0)
                },
            ));
            let reused = match admitted {
                Ok(Ok(n)) => n,
                Ok(Err(why)) => {
                    // A failed restore may already have changed recurrent state.
                    slots[si].clear();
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
            // Every admission sets the state's multimodal side: the vision rows and [t, h, w]
            // positions of an image prompt, or none (a text prompt in a slot an image prompt
            // used before).
            let images = std::mem::take(&mut pr.images);
            let mm_set =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
                    let mm = if images.is_empty() {
                        None
                    } else {
                        if up.tower.is_none()
                            && let Some(dir) = up.tower_dir.as_deref()
                        {
                            let t0 = Instant::now();
                            let loaded = match memra_engine::vision::VisionTower::load(&up.e, dir) {
                                Ok(t) => t,
                                Err(first) => {
                                    // An idle session's cache (a long conversation parked for
                                    // reuse) holds the memory: free the idle ones, retry once.
                                    for (j, s) in slots.iter_mut().enumerate() {
                                        if j != si && !s.busy {
                                            s.clear();
                                        }
                                    }
                                    let _ = up.e.gpu.stream().synchronize();
                                    up.e.pool_trim_to_zero();
                                    memra_engine::vision::VisionTower::load(&up.e, dir).map_err(
                                        |e| format!("vision tower: {e} (first try: {first})"),
                                    )?
                                }
                            };
                            up.tower = Some(loaded);
                            eprintln!(
                                "[q4e-serve] {}: vision tower loaded in {:.2}s",
                                cfg.name,
                                t0.elapsed().as_secs_f64()
                            );
                        }
                        let tower = up
                            .tower
                            .as_ref()
                            .ok_or("image input without a loaded vision tower")?;
                        let mm =
                            Qwen4Mm::build(&up.e, tower, &pr.prompt, &images, up.model.hidden())
                                .map_err(|e| e.to_string());
                        // free the tower before the prefill needs the memory
                        up.tower = None;
                        let _ = up.e.gpu.stream().synchronize();
                        up.e.pool_trim_to_zero();
                        Some(std::sync::Arc::new(mm?))
                    };
                    let st = slots[si]
                        .state
                        .as_mut()
                        .expect("an admitted slot holds a state");
                    up.model.set_multimodal(st, mm).map_err(|e| e.to_string())
                }));
            drop(images);
            if let Err(why) = mm_set.unwrap_or_else(|_| Err("the vision tower panicked".into())) {
                slots[si].clear();
                eprintln!("[q4e-serve] request_id={:?}: {why}", pr.req.request_id);
                fail_request(&mut pr.req, EngineError::invalid_param(why, "messages"));
                pr.run.fail();
                health.end_request();
                continue;
            }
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
            // every turn header past the restored rows is a prefill boundary; the restorable point
            // is the last one. A prompt with no header gets no point: an arbitrary prompt end is
            // not a boundary a fresh prefill of a longer prompt would split at.
            let headers: Vec<usize> = cfg
                .turn_start
                .map(|id| {
                    (reused + 1..pr.prompt.len())
                        .filter(|&i| pr.prompt[i] == id)
                        .collect()
                })
                .unwrap_or_default();
            // An image prompt saves no point past its first vision pad: the pad ids that a later
            // prompt would match say nothing of the image behind them.
            let snap_at = headers
                .last()
                .copied()
                .filter(|&h| h <= pr.vision_at)
                .unwrap_or(usize::MAX);
            let first_header = headers.first().copied();
            // checkpoints: a conversation's first prefill saves the end of its system part (the
            // first header past the system turn), and every prompt saves the fixed grid points
            // past its restored rows; both are prefill boundaries, the grid for every prompt, so
            // the call schedule stays a function of the prompt alone
            let headers = with_grid(headers, pr.prompt.len(), reused);
            let mut cp_at: Vec<usize> = headers
                .iter()
                .copied()
                .filter(|&g| {
                    g % CHECKPOINT_EVERY == 0
                        && g < CHECKPOINT_BELOW
                        && g < snap_at
                        && g <= pr.vision_at
                        && pr.prompt.len() <= LONG_CONTEXT
                })
                .collect();
            if let Some(h) = first_header
                && reused == 0
                && h < snap_at
                && h <= pr.vision_at
            {
                cp_at.push(h);
            }
            cp_at.sort_unstable();
            cp_at.dedup();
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
                headers,
                snap_at,
                cp_at,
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
        if let Some(i) = act.iter().position(|a| a.filled < a.prompt.len()) {
            let a = &mut act[i];
            let s0 = a.filled;
            let s1 = prefill_end(s0, a.prompt.len(), &a.headers, cfg.chunk);
            let si = a.slot;
            let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut st = slots[si]
                    .state
                    .take()
                    .expect("an active request's slot holds a state");
                let t_pf = Instant::now();
                // Forward mutates the token history before its first allocation.
                // On failure discard the session; never replay into partial state.
                let out = match (&up.d2, slots[si].d2.as_mut()) {
                    // DFlash2: the tapped forward feeds the drafter's KV as the prompt goes in.
                    (Some(d2), Some(sess)) => up.model.d2_prefill(
                        &up.e,
                        &mut st,
                        sess,
                        &d2.draft,
                        &a.prompt[s0..s1],
                        &a.prompt[s1..],
                        a.snap_at.min(a.prompt.len()),
                    ),
                    _ => up.model.prefill_extend_ahead(
                        &up.e,
                        &a.prompt[s0..s1],
                        &mut st,
                        cfg.chunk,
                        &a.prompt[s1..],
                    ),
                };
                // every chunk hands its chunk-sized workspace back, so interleaved prefills of
                // several sessions reuse one pool region instead of holding one each
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
                up.model.shed_workspace(&mut st);
                let t_sn = Instant::now();
                let res = out.map_err(|e| e.to_string()).and_then(|logits| {
                    if a.cp_at.contains(&s1)
                        && slots[si]
                            .cps
                            .iter()
                            .filter(|(q, _)| q.position() < s1)
                            .count()
                            < CHECKPOINTS
                    {
                        // best effort: a failed checkpoint only costs a later cache hit
                        if let Ok(p) = up.model.snapshot(&up.e, &st) {
                            let tail = slots[si]
                                .d2
                                .as_ref()
                                .and_then(|sess| up.model.d2_export(&up.e, sess, s1));
                            let cps = &mut slots[si].cps;
                            cps.retain(|(q, _)| q.position() < s1);
                            // full: keep the early ones, which new conversations share
                            if cps.len() < CHECKPOINTS {
                                cps.push((p, tail));
                            }
                        }
                    }
                    let point = if s1 == a.snap_at {
                        if let Some(sess) = slots[si].d2.as_ref() {
                            slots[si].d2_point = up.model.d2_export(&up.e, sess, s1);
                        }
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
                        a.sampler.observe(t);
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
        // The four-row kernel differed at 4/256 argmaxes in the NVFP4
        // comparison. Keep it in the benchmark until it matches solo decode.
        let gens: Vec<usize> = (0..act.len())
            .filter(|&i| act[i].next.is_some() && !done.contains(&i))
            .collect();
        // A Tether session always prefills at least one fresh row after a
        // restore. This also refreshes the residual ring after a cancelled turn.
        // Every generating request takes its own path: its slot's DFlash2 session, Tether on a
        // conversation slot, else a plain step (the side slot, or a step a drafter cannot take).
        for i in gens {
            if let Some(d2) = &up.d2
                && (act[i].sampler.greedy() || act[i].sampler.topk().is_some())
                && act[i].stream.budget - act[i].stream.ids.len() >= 2
                && slots[act[i].slot].d2.is_some()
            {
                let a = &mut act[i];
                let n = (d2.draft.cfg.block_size - 1).min(a.stream.budget - a.stream.ids.len() - 1);
                let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let Slot {
                        state, d2: sess, ..
                    } = &mut slots[a.slot];
                    let st = state.as_mut().expect("state");
                    let sess = sess.as_mut().expect("DFlash2 session");
                    let mut stops = a.stream.eos.clone();
                    stops.extend_from_slice(&a.stream.stop_ids);
                    up.model
                        .d2_step(
                            &up.e,
                            st,
                            sess,
                            &d2.draft,
                            d2.trim.as_ref(),
                            a.next.expect("generating"),
                            n,
                            d2.cutoff,
                            &stops,
                            (!a.sampler.greedy()).then_some(&mut a.sampler),
                        )
                        .map_err(|e| e.to_string())
                }));
                match called {
                    Ok(Ok((tokens, accepted, admitted))) => {
                        a.steps += 1;
                        let usage = a.stream.spec.get_or_insert_with(SpecUsage::default);
                        usage.rounds += 1;
                        usage.drafted += admitted as u64;
                        for (j, t) in tokens.into_iter().enumerate() {
                            if j < accepted {
                                a.stream.spec.as_mut().unwrap().accepted += 1;
                            }
                            if !a.stream.push(t) {
                                done.push(i);
                                break;
                            }
                            a.next = Some(t);
                        }
                    }
                    Ok(Err(why)) => {
                        fail_request(&mut a.req, EngineError::engine(why));
                        a.fault = true;
                        done.push(i);
                    }
                    Err(_) => return Some("qwen4_moe DFlash2 decode panicked".into()),
                }
            } else if let Some((draft, depth)) = &up.tether
                && !slots[act[i].slot].side
                && (act[i].sampler.greedy() || act[i].sampler.topk().is_some())
                && act[i].stream.budget - act[i].stream.ids.len() >= 2
            {
                let a = &mut act[i];
                let n = (*depth).min(a.stream.budget - a.stream.ids.len() - 1);
                let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let st = slots[a.slot].state.as_mut().expect("state");
                    let mut stops = a.stream.eos.clone();
                    stops.extend_from_slice(&a.stream.stop_ids);
                    up.model
                        .tether_step(
                            &up.e,
                            st,
                            draft,
                            a.next.expect("generating"),
                            n,
                            &stops,
                            (!a.sampler.greedy()).then_some(&mut a.sampler),
                            tether_cutoff(),
                        )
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
                                done.push(i);
                                break;
                            }
                            a.next = Some(t);
                        }
                    }
                    Ok(Err(why)) => {
                        fail_request(&mut a.req, EngineError::engine(why));
                        a.fault = true;
                        done.push(i);
                    }
                    Err(_) => return Some("qwen4_moe Tether decode panicked".into()),
                }
            } else {
                let a = &mut act[i];
                let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let t = a.next.expect("generating");
                    let st = slots[a.slot].state.as_mut().expect("state");
                    let next = if let Some(k) = a.sampler.topk().filter(|_| !a.sampler.greedy()) {
                        up.model
                            .decode_step_topk(&up.e, t, st, k)
                            .map(|top| a.sampler.sample_topk(&top))
                    } else {
                        up.model
                            .decode_step(&up.e, t, st)
                            .map(|row| a.sampler.sample_row(&row))
                    };
                    if let Ok(t) = &next {
                        a.sampler.observe(*t);
                    }
                    next
                }));
                match called {
                    Ok(Ok(t)) => {
                        a.steps += 1;
                        if a.stream.push(t) {
                            a.next = Some(t);
                        } else {
                            done.push(i);
                        }
                    }
                    Ok(Err(why)) => {
                        fail_request(&mut a.req, EngineError::engine(why.to_string()));
                        a.fault = true;
                        done.push(i);
                    }
                    Err(_) => return Some("qwen4_moe decode panicked".into()),
                }
            }
        }
        done.sort_unstable();
        done.dedup();
        for &i in done.iter().rev() {
            let a = act.remove(i);
            finish(&cfg.name, a, &mut slots, health);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bundle check accepts a lock naming this config and the plan `memra model` recorded
    /// for it (the BF16 source lock in research/modelplan-onboarding-qwen4-exl3-20261215/
    /// checkpoint-bf16/artifact.lock carries the same plan_sha256), and refuses a lock that
    /// names another family, config or plan.
    #[test]
    fn rewrite_bundle_must_name_this_config_and_plan() {
        use sha2::Digest;
        let raw = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../research/qwen4moe-5090-20261212/raw"
        ));
        let config = std::fs::read(raw.join("config.json"))
            .expect("the tracked qwen4_moe config fixture is required");
        let config_hash: String = sha2::Sha256::digest(&config)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect();
        let plan = "77d93420d0c6b5ac4a347b9efc06e804b11022846b4c2edfa60af98d2ebc6866";
        let bundle = std::env::temp_dir().join(format!("q4e-bundle-{}", std::process::id()));
        std::fs::create_dir_all(&bundle).unwrap();
        let write = |family: &str, config: &str, plan: &str| {
            std::fs::write(
                bundle.join("artifact.lock"),
                format!("family={family}\nconfig_sha256={config}\nplan_sha256={plan}\n"),
            )
            .unwrap();
        };
        write("qwen4_moe", &config_hash, plan);
        assert_eq!(install_q4e_rewrite_bundle(&bundle, raw).unwrap(), plan);
        write("qwen4_exp", &config_hash, plan);
        assert!(
            install_q4e_rewrite_bundle(&bundle, raw)
                .unwrap_err()
                .contains("family")
        );
        write("qwen4_moe", &"0".repeat(64), plan);
        assert!(
            install_q4e_rewrite_bundle(&bundle, raw)
                .unwrap_err()
                .contains("config_sha256")
        );
        write("qwen4_moe", &config_hash, &"0".repeat(64));
        assert!(
            install_q4e_rewrite_bundle(&bundle, raw)
                .unwrap_err()
                .contains("plan_sha256")
        );
        std::fs::remove_dir_all(&bundle).unwrap();
    }

    fn ends(mut filled: usize, len: usize, headers: &[usize], chunk: usize) -> Vec<usize> {
        let mut ends = vec![];
        while filled < len {
            let end = prefill_end(filled, len, headers, chunk);
            assert!(filled < end && end <= len && end - filled <= chunk);
            ends.push(end);
            filled = end;
        }
        ends
    }

    #[test]
    fn prefill_respects_the_turn_boundary_and_fresh_suffix() {
        assert_eq!(ends(0, 301, &[173], 128), [128, 173, 301]);
        assert_eq!(ends(173, 301, &[173], 128), [301]);
        assert_eq!(ends(300, 301, &[], usize::MAX), [301]);
        assert_eq!(ends(0, 301, &[], 128), [128, 256, 301]);
    }

    #[test]
    fn long_prompts_prefill_in_smaller_chunks() {
        let e = ends(LONG_CHUNK_FROM - 1024, LONG_CHUNK_FROM + 1024, &[], 1024);
        assert_eq!(
            e,
            [
                LONG_CHUNK_FROM,
                LONG_CHUNK_FROM + 512,
                LONG_CHUNK_FROM + 1024
            ]
        );
    }

    /// Restoring at a checkpoint (a grid point or the first header) leaves the remaining calls
    /// of a fresh prefill of the same prompt unchanged.
    #[test]
    fn a_restored_checkpoint_resumes_the_fresh_schedule() {
        let (len, headers) = (40_000, vec![14_497usize, 32_500]);
        for chunk in [512, 1024, 2048] {
            let fresh = ends(0, len, &with_grid(headers.clone(), len, 0), chunk);
            for cp in [
                14_497,
                2 * CHECKPOINT_EVERY,
                3 * CHECKPOINT_EVERY,
                4 * CHECKPOINT_EVERY,
            ] {
                assert!(
                    fresh.contains(&cp),
                    "fresh prefill splits at {cp} ({chunk})"
                );
                let later: Vec<usize> = headers.iter().copied().filter(|&h| h > cp).collect();
                let rest: Vec<usize> = fresh.iter().copied().filter(|&e| e > cp).collect();
                assert_eq!(ends(cp, len, &with_grid(later, len, cp), chunk), rest);
            }
        }
    }

    /// A request restored at any turn header makes exactly the remaining calls of a fresh
    /// prefill of the same prompt: the prefix it restored was built by those same calls.
    #[test]
    fn a_restored_header_resumes_the_fresh_schedule() {
        let headers = [40, 100, 173, 250, 260];
        for chunk in [16, 64, 128, 4096] {
            let fresh = ends(0, 301, &headers, chunk);
            for &h in &headers {
                assert!(
                    fresh.contains(&h),
                    "fresh prefill splits at every header ({h}, {chunk})"
                );
                let rest: Vec<usize> = fresh.iter().copied().filter(|&e| e > h).collect();
                let later: Vec<usize> = headers.iter().copied().filter(|&x| x > h).collect();
                assert_eq!(
                    ends(h, 301, &later, chunk),
                    rest,
                    "restore at {h}, chunk {chunk}"
                );
            }
        }
    }
}
