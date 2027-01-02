//! All model switches and HIP work run on one worker thread.
mod access;
mod api;
mod auxiliary;
pub(crate) mod bench;
#[cfg(feature = "matrix-trial")]
mod defaults;
mod direct;
mod generate;
mod history;
use crate::resident::lookup;
mod output;
mod sample;
#[cfg(test)]
mod tests;

use super::{
    Checkpoint, Cursor, Gpu, Runtime, hip,
    mtp::{self, Mtp},
    plan, residency,
    run::{guard, guard_host},
};
use crate::{
    chat::{self, Encoder, Prompt},
    tokenizer,
};
use anyhow::{Result, ensure};
use api::{Completion, Job, Reply};
use clap::Args;
use spud_reference::Model;
use std::{net::IpAddr, time::Instant};
use tokio::sync::mpsc;

fn benchmark_token_events() -> bool {
    std::env::var_os("SPUD_BENCH_TOKEN_EVENTS").is_some_and(|v| v == "1")
}

mod cli;
mod dense;
mod dense_hip;
mod loader;
mod nemochonk_hip;
mod registry;
use registry::ModelRegistry;
mod prefix;
mod worker;
pub use cli::Options;
#[cfg(test)]
use loader::next_placement;
use prefix::{Prefix, restore_reasoning};
use worker::Worker;
pub fn run(options: Options, supplied: &clap::ArgMatches) -> Result<()> {
    serve(options, supplied).inspect_err(api::console::startup_error)
}

fn serve(options: Options, supplied: &clap::ArgMatches) -> Result<()> {
    options.check_startup(supplied)?;
    let key = std::env::var("SPUD_API_KEY").ok();
    ensure!(
        key.as_ref()
            .is_none_or(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_graphic())),
        "invalid SPUD_API_KEY"
    );
    ensure!(
        options.host.is_loopback() || key.is_some(),
        "set SPUD_API_KEY for non-loopback access"
    );
    let desktop_key = std::env::var("SPUD_DESKTOP_KEY").ok();
    if let Some(secret) = &desktop_key {
        ensure!(
            options.host.is_loopback()
                && key.as_ref().is_some_and(|k| k != secret)
                && secret.len() >= 32
                && secret.bytes().all(|b| b.is_ascii_graphic() && b != b'.'),
            "desktop queues require loopback and distinct credentials"
        );
    }
    if options.dynamic_experts || options.can_replan() || !options.register.is_empty() {
        // SAFETY: process startup on the main thread, before creating
        // HTTP, HIP or reader threads. Hot swaps never mutate the environment.
        unsafe { std::env::set_var("GPU_RESOURCE_CACHE_SIZE", "0") };
    }
    let http = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let listener = http.block_on(tokio::net::TcpListener::bind((options.host, options.port)))?;
    let mut listeners = Vec::new();
    if options.trusted.bind_trusted {
        ensure!(
            options.host.is_loopback()
                && key.is_some()
                && options.trusted.interfaces().next().is_some(),
            "--bind-trusted requires loopback, SPUD_API_KEY and a LAN or Tailscale address"
        );
        let port = listener.local_addr()?.port();
        for address in options.trusted.interfaces() {
            listeners.push(http.block_on(tokio::net::TcpListener::bind((address, port)))?);
        }
    }
    let (sender, mut jobs) = mpsc::channel(1);
    let trusted = options.trusted;
    let queue = (options.queue_size, options.queue_output_tokens);
    let mut worker = registry::Resident::start(&options, supplied)?;
    let model = worker.registry.primary();
    let router = api::router(
        worker.registry.clone(),
        sender,
        (key, desktop_key),
        trusted,
        queue,
        listener.local_addr()?.port(),
        options.vision_request_mib,
    );
    eprintln!("Serving {} on http://{}", model, listener.local_addr()?);
    for extra in &listeners {
        eprintln!("Sharing {} on http://{}", model, extra.local_addr()?);
    }
    listeners.push(listener);
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let server = std::thread::spawn(move || {
        http.block_on(async move {
            // Router clones share admission, cancellation and the same HIP worker.
            let mut servers = tokio::task::JoinSet::new();
            let budgets = access::Budgets::new(64);
            for listener in listeners {
                let slots = budgets.listener(listener.local_addr()?.ip());
                servers.spawn(access::serve(listener, router.clone(), slots));
            }
            // Dropping the runtime closes every HTTP sender, including
            // pending queue waiters. The worker still owns all HIP resources.
            tokio::select! {
                result = tokio::signal::ctrl_c() => result,
                _ = stopped => Ok(()),
                result = servers.join_next() => result.expect("primary listener").map_err(std::io::Error::other)?,
            }
        })
    });
    let mut outcome = Ok(());
    while let Some(job) = jobs.blocking_recv() {
        if let Err(e) = worker.handle(job) {
            outcome = Err(e);
            break;
        }
    }
    let _ = stop.send(());
    drop(jobs);
    drop(worker);
    server
        .join()
        .map_err(|_| anyhow::anyhow!("HTTP server panicked"))??;
    outcome
}
