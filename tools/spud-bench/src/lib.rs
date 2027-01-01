//! Offline comparison controller. Only its sibling engine loads HIP.
use anyhow::Result;
use clap::{Parser, Subcommand};
use spud_reference::Pack;

use spud_chat::chat;
mod native;
pub use native::compare::check_variants;

#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run controlled streaming or resident comparisons.
    Compare(Box<native::compare::Options>),
    /// Summarize metrics or resident operator timings.
    Report(native::report::Options),
}

pub fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Compare(o) => native::compare::run(*o),
        Command::Report(o) => native::report::run(o),
    }
}
