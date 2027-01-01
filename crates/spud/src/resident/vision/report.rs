#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Device {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

#[derive(serde::Serialize)]
pub(super) struct Report {
    requested: Device,
    device: &'static str,
    fallback: bool,
    workspace_bytes: usize,
    encode_s: f64,
}
