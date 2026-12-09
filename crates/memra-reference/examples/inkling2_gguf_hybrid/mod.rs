use super::{Mode, Stock, host_wave};
use libloading::Library;
use memra_gguf::{GgufFile, expert_banks::PackedExpertMatrix};
use serde_json::{Value, json};
use std::{collections::BTreeSet, error::Error, ffi::c_void, fs, path::Path, ptr, time::Instant};

type Open = unsafe extern "C" fn(
    *mut *mut c_void,
    i32,
    i32,
    *const *const u8,
    *const *const u8,
    *const f32,
    *const f32,
) -> i32;
type Resident = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type Begin = unsafe extern "C" fn(*mut c_void, u32, f64, f64, *mut f32) -> i32;
type Finish = unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, *mut f32) -> i32;
type Close = unsafe extern "C" fn(*mut c_void);

pub(super) struct Device {
    _library: Library,
    open: Open,
    resident: Resident,
    begin: Begin,
    finish: Finish,
    close: Close,
}
struct Handle<'a> {
    device: &'a Device,
    raw: *mut c_void,
}
impl Drop for Handle<'_> {
    fn drop(&mut self) {
        unsafe { (self.device.close)(self.raw) };
    }
}
fn checked(call: &str, status: i32) -> Result<(), Box<dyn Error>> {
    if status != 0 {
        return Err(format!("{call} failed with CUDA/ABI status {status}").into());
    }
    Ok(())
}

impl Device {
    pub(super) fn open(path: &Path) -> Result<Self, Box<dyn Error>> {
        unsafe {
            let library = Library::new(path)?;
            Ok(Self {
                open: *library.get(b"wave_open")?,
                resident: *library.get(b"wave_resident")?,
                begin: *library.get(b"wave_begin")?,
                finish: *library.get(b"wave_finish")?,
                close: *library.get(b"wave_close")?,
                _library: library,
            })
        }
    }
    pub(super) fn run(
        &self,
        model: &GgufFile,
        stock: &Stock,
        req: Value,
    ) -> Result<Value, Box<dyn Error>> {
        let layer = req["layer"].as_u64().ok_or("missing physical layer")?;
        let ids: [usize; 8] = serde_json::from_value(req["experts"].clone())?;
        let weights: [f32; 8] = serde_json::from_value(req["weights"].clone())?;
        let threads = req["threads"].as_u64().ok_or("missing threads")? as usize;
        let dir = Path::new(req["out_dir"].as_str().ok_or("missing output folder")?);
        let hits: Vec<u32> = serde_json::from_value(req["hits"].clone())?;
        let gate = req["gate_cap"].as_f64().ok_or("missing gate cap")?;
        let up = req["up_cap"].as_f64().ok_or("missing up cap")?;
        if ids.iter().copied().collect::<BTreeSet<_>>().len() != 8
            || ids.iter().any(|&x| x >= 384)
            || weights.iter().any(|v| !v.is_finite())
            || !(1..=64).contains(&threads)
            || !(up.is_finite() && gate.is_finite() && up > 0.0 && gate > 0.0)
            || hits.is_empty()
            || hits.iter().any(|&m| m > 255)
        {
            return Err("invalid routed wave request".into());
        }
        let matrices = |name: &str| {
            ids.iter()
                .map(|&i| model.expert_matrix(name, i))
                .collect::<Result<Vec<_>, _>>()
        };
        let gu = matrices(&format!("blk.{layer}.ffn_gate_up_exps.weight"))?;
        let down = matrices(&format!("blk.{layer}.ffn_down_exps.weight"))?;
        let validate = |bank: &[PackedExpertMatrix<'_>], width: usize, types: &[i32]| {
            bank.iter().all(|m| {
                (m.width, m.height, m.ty) == (width, 4608, bank[0].ty)
                    && types.contains(&(m.ty as i32))
                    && m.ty.checked_nbytes(&[width as u64, 4608]) == Some(m.data.len() as u64)
            })
        };
        if !validate(&gu, 4608, &[16, 22]) || !validate(&down, 2304, &[18, 23]) {
            return Err("incompatible packed expert geometry or length".into());
        }
        let raw = fs::read(req["input"].as_str().ok_or("missing input")?)?;
        let x: Vec<_> = raw
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        if raw.len() != 4608 * 4 || x.iter().any(|v| !v.is_finite()) {
            return Err("invalid wave input".into());
        }
        let gu_ptr: Vec<_> = gu.iter().map(|m| m.data.as_ptr()).collect();
        let down_ptr: Vec<_> = down.iter().map(|m| m.data.as_ptr()).collect();
        let mut handle = Handle {
            device: self,
            raw: ptr::null_mut(),
        };
        unsafe {
            checked(
                "open",
                (self.open)(
                    &mut handle.raw,
                    gu[0].ty as i32,
                    down[0].ty as i32,
                    gu_ptr.as_ptr(),
                    down_ptr.as_ptr(),
                    x.as_ptr(),
                    weights.as_ptr(),
                ),
            )?;
        }
        fs::create_dir_all(dir)?;
        let mut samples = Vec::new();
        for hit in hits {
            unsafe {
                checked("resident", (self.resident)(handle.raw, hit))?;
            }
            let mut misses: Vec<_> = (0..8).filter(|i| hit & (1 << i) == 0).collect();
            misses.sort_by(|&a, &b| weights[a].abs().total_cmp(&weights[b].abs()));
            let masks: Vec<u32> = [0, 1, 2, 4, 8]
                .iter()
                .map(|&n| misses.iter().take(n).fold(0, |mask, &i| mask | (1 << i)))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let repeats = (2 * masks.len()).max(4);
            for cycle in 0..=repeats {
                for j in 0..masks.len() {
                    let mask = masks[(j + cycle) % masks.len()];
                    let ranks: Vec<_> = (0..8).filter(|i| mask & (1 << i) != 0).collect();
                    let host_gu: Vec<_> = ranks.iter().map(|&i| gu[i]).collect();
                    let host_down: Vec<_> = ranks.iter().map(|&i| down[i]).collect();
                    let host_weights: Vec<_> = ranks.iter().map(|&i| weights[i]).collect();
                    let mut received = vec![0f32; 4608];
                    let mut output = vec![0f32; 4608];
                    let mut stages = [0f32; 6];
                    let start = Instant::now();
                    unsafe {
                        checked(
                            "begin",
                            (self.begin)(handle.raw, mask, gate, up, received.as_mut_ptr()),
                        )?;
                    }
                    let cpu_start = Instant::now();
                    let partial = if mask != 0 {
                        if !received
                            .iter()
                            .zip(&x)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                        {
                            return Err("host activation transfer differs".into());
                        }
                        Some(
                            host_wave(
                                &host_gu,
                                &host_down,
                                received,
                                &host_weights,
                                threads,
                                Mode::Residual,
                                stock,
                                gate,
                                up,
                            )?
                            .0,
                        )
                    } else {
                        None
                    };
                    let cpu_ms = if mask != 0 {
                        cpu_start.elapsed().as_secs_f64() * 1000.0
                    } else {
                        0.0
                    };
                    unsafe {
                        checked(
                            "finish",
                            (self.finish)(
                                handle.raw,
                                partial.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
                                output.as_mut_ptr(),
                                stages.as_mut_ptr(),
                            ),
                        )?;
                    }
                    let wall = start.elapsed().as_secs_f64() * 1000.0;
                    if output.iter().any(|v| !v.is_finite())
                        || stages.iter().any(|v| !v.is_finite() || *v < 0.)
                    {
                        return Err("nonfinite wave output or invalid phase".into());
                    }
                    let bytes = output
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>();
                    let path = dir.join(format!("{hit:02x}-{mask:02x}.f32"));
                    if cycle == 0 {
                        fs::write(path, bytes)?;
                    } else {
                        if fs::read(path)? != bytes {
                            return Err("repeat changed joined output".into());
                        }
                        samples.push(json!({"hits":hit,"host":mask,"repeat":cycle,"wall_ms":wall,"cpu_ms":cpu_ms,"device_ms":stages,"weight_h2d_bytes":(255 & !(hit|mask)).count_ones() as usize*(gu[0].data.len()+down[0].data.len()),"host_bridge_bytes":if mask==0{0}else{2*4608*4}}));
                    }
                }
            }
        }
        Ok(
            json!({"samples":samples,"phase_order":["activation_d2h","weight_h2d","gate_up_activation","down","gpu_wait_for_host","join_return"]}),
        )
    }
}
