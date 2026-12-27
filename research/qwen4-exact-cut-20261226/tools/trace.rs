//! MEASUREMENT PATCH, not part of the engine: one JSON line per sampled drafted round to
//! `MEMRA_Q4E_SPEC_TRACE=FILE`: the draft as drawn, its uncut rows, the admitted length, the
//! target's filtered rows and the committed tokens. Unset = no work.
use super::Q4eSampler;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::{Mutex, OnceLock};

type Rows = (Vec<u32>, Vec<f32>, usize);
static FILE: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
thread_local! { static LINE: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) }; }

fn on() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
    FILE.get_or_init(|| {
        let path = std::env::var_os("MEMRA_Q4E_SPEC_TRACE")?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("trace file");
        Some(Mutex::new(std::io::BufWriter::new(f)))
    })
    .as_ref()
}

fn rows(out: &mut String, n: usize, mut at: impl FnMut(usize) -> Vec<(u32, f32)>) {
    out.push('[');
    for i in 0..n {
        out.push_str(if i == 0 { "[" } else { ",[" });
        let mut first = true;
        for (id, p) in at(i).into_iter().filter(|e| e.1 > 0.0) {
            let _ = write!(out, "{}[{id},{p:.7}]", if first { "" } else { "," });
            first = false;
        }
        out.push(']');
    }
    out.push(']');
}

/// The draft as the walk returned it, before lookup and admission.
pub(super) fn draft(pos: usize, anchor: u32, path: &[u32], dist: &Option<Rows>) {
    if on().is_none() {
        return;
    }
    LINE.with(|l| {
        let mut l = l.borrow_mut();
        l.clear();
        let _ = write!(l, "{{\"pos\":{pos},\"anchor\":{anchor},\"path\":{path:?},\"q\":");
        match dist {
            Some((c, q, k)) => rows(&mut l, path.len(), |i| {
                (i * k..(i + 1) * k).map(|j| (c[j], q[j])).collect()
            }),
            None => l.push_str("null"),
        }
    });
}

/// The verified block and the target rows it was judged by.
pub(super) fn verify<'r>(s: &Q4eSampler, proposals: &[u32], row: impl Fn(usize) -> &'r [(u32, f32)]) {
    if on().is_none() {
        return;
    }
    LINE.with(|l| {
        let mut l = l.borrow_mut();
        if l.is_empty() {
            // a strong lookup: no draft was made
            l.push_str("{\"q\":null");
        }
        let _ = write!(l, ",\"sent\":{proposals:?},\"p\":");
        rows(&mut l, proposals.len() + 1, |i| s.filtered_with(row(i), &proposals[..i]));
    });
}

pub(super) fn commit(out: &[u32], accepted: usize) {
    let Some(f) = on() else { return };
    LINE.with(|l| {
        let mut l = l.borrow_mut();
        let _ = writeln!(l, ",\"out\":{out:?},\"acc\":{accepted}}}");
        let mut f = f.lock().unwrap();
        let _ = f.write_all(l.as_bytes());
        let _ = f.flush();
        l.clear();
    });
}
