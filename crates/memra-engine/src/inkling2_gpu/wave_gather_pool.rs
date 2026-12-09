use rayon_core::{ThreadPool, ThreadPoolBuilder};

const DEFAULT_WORKERS: usize = 4;

pub(super) fn new_pool(cpus: Option<&str>) -> Result<ThreadPool, String> {
    let cpus = cpus.map(parse_cpus).transpose()?;
    let pool = ThreadPoolBuilder::new()
        .num_threads(cpus.as_ref().map_or(DEFAULT_WORKERS, Vec::len))
        .thread_name(|i| format!("memra-wave-copy-{i}"))
        .build()
        .map_err(|e| format!("start expert copy workers: {e}"))?;
    if let Some(cpus) = cpus {
        for status in pool.broadcast(|ctx| bind_worker(cpus[ctx.index()])) {
            status?;
        }
    }
    Ok(pool)
}

fn parse_cpus(text: &str) -> Result<Vec<usize>, String> {
    let mut cpus = Vec::new();
    for part in text.split(',') {
        let cpu: usize = part
            .trim()
            .parse()
            .map_err(|_| format!("invalid gather CPU ID {part:?}"))?;
        if cpus.contains(&cpu) {
            return Err(format!("duplicate gather CPU ID {cpu}"));
        }
        #[cfg(target_os = "linux")]
        if cpu >= libc::CPU_SETSIZE as usize {
            return Err(format!("gather CPU ID {cpu} exceeds the OS affinity mask"));
        }
        cpus.push(cpu);
    }
    Ok(cpus)
}

#[cfg(target_os = "linux")]
fn bind_worker(cpu: usize) -> Result<(), String> {
    // CPU indices were checked before the pool was built. PID zero selects only the
    // calling Rayon worker. A successful singleton readback confirms placement.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut mask);
        if libc::sched_setaffinity(0, size_of_val(&mask), &mask) != 0 {
            return Err(format!(
                "pin gather worker to CPU {cpu}: {}",
                std::io::Error::last_os_error()
            ));
        }
        libc::CPU_ZERO(&mut mask);
        if libc::sched_getaffinity(0, size_of_val(&mask), &mut mask) != 0 {
            return Err(format!(
                "read gather worker affinity: {}",
                std::io::Error::last_os_error()
            ));
        }
        if libc::CPU_COUNT(&mask) != 1 || !libc::CPU_ISSET(cpu, &mask) {
            return Err(format!("gather worker did not bind to CPU {cpu}"));
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn bind_worker(_: usize) -> Result<(), String> {
    Err("explicit gather CPU affinity requires Linux".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_list_rejects_missing_duplicate_and_oversized_ids() {
        for value in ["", "4,", "2, 2", "-1", "core2"] {
            assert!(parse_cpus(value).is_err());
        }
        #[cfg(target_os = "linux")]
        assert!(parse_cpus(&libc::CPU_SETSIZE.to_string()).is_err());
        assert_eq!(parse_cpus("5, 1").unwrap(), [5, 1]);
        assert_eq!(new_pool(None).unwrap().current_num_threads(), 4);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn explicit_pool_binds_only_its_workers() {
        let original = std::fs::read_to_string("/proc/thread-self/status").unwrap();
        let cpu = unsafe { libc::sched_getcpu() };
        assert!(cpu >= 0);
        let pool = new_pool(Some(&cpu.to_string())).unwrap();
        let masks =
            pool.broadcast(|_| std::fs::read_to_string("/proc/thread-self/status").unwrap());
        let mask = |s: &str| -> String {
            s.lines()
                .find(|l| l.starts_with("Cpus_allowed_list:"))
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .to_owned()
        };
        assert_eq!(masks.len(), 1);
        assert_eq!(mask(&masks[0]), cpu.to_string());
        assert_eq!(
            mask(&std::fs::read_to_string("/proc/thread-self/status").unwrap()),
            mask(&original)
        );
    }
}
