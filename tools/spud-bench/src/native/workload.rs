//! Controller fixtures are compiled only in spud-bench and parser tests.
pub(super) use super::prompts::{body, count, request};
pub(super) static FIXTURES: std::sync::LazyLock<serde_json::Value> =
    std::sync::LazyLock::new(|| {
        serde_json::from_str(include_str!("fixtures.json")).expect("benchmark fixtures")
    });
