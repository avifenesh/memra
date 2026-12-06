//! Install the two original Hugging Face configuration files used to bind a standalone EXL3 model.
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DIRECTORY: &str = "semantic-source";
const CONFIG: &str = "config.json";
const GROUPS: &str = "hf_quant_config.json";

pub struct Source {
    pub config: String,
    pub groups: String,
}

impl Source {
    pub fn read(dir: &Path) -> io::Result<Self> {
        let read = |name| {
            let path = dir.join(name);
            fs::read_to_string(&path)
                .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
        };
        Ok(Self {
            config: read(CONFIG)?,
            groups: read(GROUPS)?,
        })
    }

    fn verify(&self, dir: &Path) -> io::Result<()> {
        let saved = Self::read(dir)?;
        if self.config == saved.config && self.groups == saved.groups {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} contains a different semantic source", dir.display()),
        ))
    }

    /// Readers see either the entire original file pair or no pair. Concurrent identical installs are idempotent.
    pub fn install(&self, candidate: &Path) -> io::Result<()> {
        let dest = candidate.join(DIRECTORY);
        if dest.try_exists()? {
            return self.verify(&dest);
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_nanos();
        let pending = candidate.join(format!(".{DIRECTORY}-{}-{stamp}.tmp", std::process::id()));
        fs::create_dir(&pending)?;
        let write = || -> io::Result<()> {
            for (name, data) in [(CONFIG, &self.config), (GROUPS, &self.groups)] {
                let mut file = fs::File::create(pending.join(name))?;
                file.write_all(data.as_bytes())?;
                file.sync_all()?;
            }
            fs::File::open(&pending)?.sync_all()?;
            match fs::rename(&pending, &dest) {
                Ok(()) => fs::File::open(candidate)?.sync_all(),
                Err(_) if dest.is_dir() => self.verify(&dest),
                Err(error) => Err(error),
            }
        };
        let result = write();
        if pending.exists() {
            fs::remove_dir_all(pending)?;
        }
        result
    }
}
