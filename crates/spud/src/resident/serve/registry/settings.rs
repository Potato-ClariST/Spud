//! Per-registration model identifiers and command-line overrides.
use super::*;
use clap::FromArgMatches;

pub(super) fn valid_id(id: &str) -> Result<()> {
    ensure!(
        !id.trim().is_empty() && !id.contains('/') && !id.chars().any(char::is_control),
        "invalid model id"
    );
    Ok(())
}
pub(super) fn settings(
    args: &clap::ArgMatches,
    id: &str,
    path: &std::path::Path,
) -> Result<Options> {
    let mut options = Options::from_arg_matches(args)?;
    options.limits.model = path.into();
    options.model_id = id.into();
    plan::locks::Locks::apply(&mut options.limits, args)?;
    Ok(options)
}

pub(super) fn check_backend(pack: &Model, options: &Options) -> Result<()> {
    ensure!(
        pack.spec.is_qwen4()
            || pack.spec.is_nemochonk()
            || pack.spec.dense_rules.is_some()
            || options.allow_cpu_reference,
        "Model has no HIP backend. Use --allow-cpu-reference to run a CPU reference model"
    );
    Ok(())
}
