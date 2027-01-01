use super::*;
#[derive(Debug)]
pub struct UnsupportedArchitecture(pub Option<String>);

impl std::fmt::Display for UnsupportedArchitecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(name) => write!(
                f,
                "unsupported GGUF architecture {name:?}, no importer for this family"
            ),
            None => write!(
                f,
                "missing or invalid general.architecture on the GGUF metadata shard"
            ),
        }?;
        write!(
            f,
            " (supported: {}, {}, {})",
            model::ARCHITECTURE,
            spud_format::families::muse::ARCH,
            spud_format::families::nemochonk::ARCH
        )
    }
}

impl std::error::Error for UnsupportedArchitecture {}
