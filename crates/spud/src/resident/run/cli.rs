//! Command-line options for the resident diagnostic runner.
use super::*;
use clap::Args;

#[derive(Args)]
pub struct Options {
    #[command(flatten)]
    pub(in crate::resident) limits: plan::Limits,
    #[arg(
        long,
        value_delimiter = ',',
        required_unless_present_any = ["prompt","prompt_file"],
        conflicts_with_all = ["prompt","prompt_file"]
    )]
    pub(super) tokens: Vec<u32>,
    #[arg(long)]
    pub(super) prompt: Option<String>,
    /// UTF-8 text for long prompts exceeding the Windows command line limit.
    #[arg(long, conflicts_with = "prompt")]
    pub(super) prompt_file: Option<std::path::PathBuf>,
    /// Ask a question about a PNG or JPEG using the model chat template.
    #[arg(long, conflicts_with_all = ["tokens","compare","check_restore","mtp","ngram","ngram5"])]
    pub(super) image: Option<std::path::PathBuf>,
    /// Use GPU image encoding unless CPU is explicitly selected.
    #[arg(long, value_enum, default_value = "auto")]
    pub(super) vision_device: vision::Device,
    #[arg(long, default_value_t = 1)]
    pub(super) generate: usize,
    /// Compare with the scalar Q8 KV oracle. Cross-precision errors are diagnostic.
    #[arg(long, conflicts_with_all = ["mtp","ngram","ngram5"])]
    pub(super) compare: bool,
    /// Replay a partial block after a rejected branch. Requires four input tokens.
    #[arg(long, conflicts_with_all = ["mtp","ngram","ngram5"])]
    pub(super) check_restore: bool,
    /// Time each operator through completion on the host. Adds synchronization.
    #[arg(long, conflicts_with_all = ["compare","check_restore","mtp"])]
    pub(super) profile_ops: bool,
    /// Time host submissions, CPU work and existing blocking copies without extra fences.
    #[arg(long, conflicts_with_all = ["compare", "check_restore", "profile_ops","mtp"])]
    pub(super) profile_host: bool,
    /// Fence prefill groups and write streamed top-eight routes to a new local JSONL file.
    #[arg(long, value_name = "TRACE", requires = "stream_experts",
        conflicts_with_all = ["compare", "check_restore", "profile_ops", "profile_host","mtp"])]
    pub(super) profile_groups: Option<std::path::PathBuf>,
    /// Promote frequent prompt experts once before decode. For long generations.
    #[arg(long, requires="stream_experts", conflicts_with_all = ["compare", "check_restore"])]
    pub(super) promote_experts: bool,
    /// Rank hot experts by recent usage and lend idle scratch and cache tails during decode.
    #[arg(long, requires_all = ["promote_experts", "device_routing"])]
    pub(super) elastic_experts: bool,
    #[command(flatten)]
    pub(in crate::resident) depth: plan::DraftDepth,
    #[command(flatten)]
    pub(super) vocab: mtp::VocabArgs,
    /// For Q5_K drafts only, share the embedding contribution across the four draft streams.
    #[arg(long, requires = "mtp")]
    pub(super) mtp_shared_eh: bool,
    /// Compare elastic replica refresh policies during speculative decoding.
    #[arg(long, value_enum, requires_all = ["mtp", "elastic_experts"])]
    pub(super) mtp_refresh: Option<mtp::RefreshMode>,
    /// Skip payload hashing only for a previously verified, unchanged local pair.
    #[arg(long)]
    pub(super) trust_verified: bool,
}
