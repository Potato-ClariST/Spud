//! Bounded single-worker scheduling. Entries contain no request data or secrets.
//! The HTTP future owns the body while it waits, so cancelling it releases
//! both memory and its place, even just after handoff to the next workspace.
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};
use tokio::sync::Notify;

pub(super) type Workspace = Option<u128>;

struct Entry {
    owner: Workspace,
    ready: Notify,
    since: Instant,
    output: usize,
    disconnected: OnceLock<Instant>,
}

// Admission and worker progress are separate. Promotion resets the clock.
struct Activity {
    stage: &'static str,
    started: Instant,
    updated: Instant,
}

impl Activity {
    fn new(now: Instant) -> Self {
        Self {
            stage: "dispatch",
            started: now,
            updated: now,
        }
    }
}

#[derive(Default)]
struct State {
    activity: Option<Activity>,
    active: Option<Arc<Entry>>,
    // Each nonempty workspace appears exactly once, in rotation order.
    groups: VecDeque<VecDeque<Arc<Entry>>>,
    rejected: u64,
    cancelled: u64,
    cancelled_active: u64,
    last_cancel_drain_ms: Option<u128>,
}

impl State {
    fn waiting(&self) -> usize {
        self.groups.iter().map(VecDeque::len).sum()
    }

    fn queued_output(&self) -> usize {
        self.groups
            .iter()
            .flatten()
            .fold(0, |total, e| total.saturating_add(e.output))
    }

    fn release(&mut self, entry: &Arc<Entry>) -> Option<Arc<Entry>> {
        if !self.active.as_ref().is_some_and(|a| Arc::ptr_eq(a, entry)) {
            for group in &mut self.groups {
                group.retain(|e| !Arc::ptr_eq(e, entry));
            }
            self.groups.retain(|g| !g.is_empty());
            self.cancelled += 1;
            return None;
        }
        if let Some(at) = entry.disconnected.get() {
            self.cancelled_active += 1;
            self.last_cancel_drain_ms = Some(at.elapsed().as_millis());
        }
        self.active = None;
        self.activity = None;
        // A new request from the current owner may have arrived before
        // another workspace joined. Give that peer its turn first.
        if self.groups.len() > 1 && self.groups[0][0].owner == entry.owner {
            self.groups.rotate_left(1);
        }
        let mut group = self.groups.pop_front()?;
        let next = group.pop_front().unwrap();
        if !group.is_empty() {
            self.groups.push_back(group);
        }
        self.active = Some(next.clone());
        self.activity = Some(Activity::new(Instant::now()));
        Some(next)
    }
}

#[derive(Default)]
pub(super) struct Queue(Mutex<State>, Option<usize>);

pub(super) struct Ticket {
    queue: Arc<Queue>,
    entry: Arc<Entry>,
}

impl Queue {
    pub(super) fn new(output_limit: Option<usize>) -> Self {
        Self(Mutex::default(), output_limit)
    }

    #[cfg(test)]
    pub(super) fn enter(
        self: &Arc<Self>,
        owner: Workspace,
        capacity: u8,
        since: Instant,
    ) -> Result<Arc<Ticket>, &'static str> {
        self.reserve(owner, capacity, since, 1)
    }

    pub(super) fn full(&self, owner: Workspace, capacity: u8) -> bool {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let full = state.active.is_some()
            && (state.waiting() >= usize::from(capacity)
                || self.1.is_some_and(|max| state.queued_output() >= max)
                || (owner.is_some() && state.groups.iter().any(|group| group[0].owner == owner)));
        if full {
            state.rejected += 1;
        }
        full
    }

    pub(super) fn reserve(
        self: &Arc<Self>,
        owner: Workspace,
        capacity: u8,
        since: Instant,
        output: usize,
    ) -> Result<Arc<Ticket>, &'static str> {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let entry = Arc::new(Entry {
            owner,
            ready: Notify::new(),
            since,
            output,
            disconnected: OnceLock::new(),
        });
        if state.active.is_none() {
            state.active = Some(entry.clone());
            state.activity = Some(Activity::new(since));
            entry.ready.notify_one();
        } else if state.waiting() >= usize::from(capacity) {
            state.rejected += 1;
            return Err(if capacity == 0 {
                "one active request allowed"
            } else {
                "inference queue full"
            });
        } else if self
            .1
            .is_some_and(|limit| output > limit.saturating_sub(state.queued_output()))
        {
            state.rejected += 1;
            return Err("queued output token budget exceeded");
        } else if let Some(group) = state.groups.iter_mut().find(|q| q[0].owner == owner) {
            // Ordinary API clients retain the full legacy FIFO. Limit each
            // private workspace to one waiting job in addition to its turn.
            if owner.is_some() {
                state.rejected += 1;
                return Err("workspace already waiting");
            }
            group.push_back(entry.clone());
        } else {
            state.groups.push_back(VecDeque::from([entry.clone()]));
        }
        Ok(Arc::new(Ticket {
            queue: self.clone(),
            entry,
        }))
    }

    // Follow the active job while waiting, then our job through the SSE body.
    // The timer owns no ticket. Only worker cleanup can free the active slot.
    pub(super) async fn watch(self: Arc<Self>, limit: Option<Duration>) -> String {
        let Some(limit) = limit else {
            return std::future::pending().await;
        };
        loop {
            let snapshot = {
                let state = self.0.lock().unwrap_or_else(|p| p.into_inner());
                state.activity.as_ref().map(|a| (a.stage, a.updated))
            };
            let Some((stage, updated)) = snapshot else {
                return std::future::pending().await;
            };
            let idle = updated.elapsed();
            if idle >= limit {
                return format!(
                    "No inference progress for {} seconds during {stage}. Restart the server if the worker remains busy.",
                    limit.as_secs()
                );
            }
            tokio::time::sleep(limit - idle).await;
        }
    }

    pub(super) fn health(&self, capacity: u8, now: Instant) -> serde_json::Value {
        let state = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let active = state.activity.as_ref();
        let age = |t| now.saturating_duration_since(t).as_millis();
        let oldest = state.groups.iter().map(|g| g[0].since).min();
        serde_json::json!({
            "status":"ok", "busy":state.active.is_some(), "active":usize::from(state.active.is_some()),
            "active_stage":active.map(|a| a.stage),
            "active_ms":active.map_or(0, |a| age(a.started)),
            "progress_age_ms":active.map_or(0, |a| age(a.updated)),
            "queued":state.waiting(), "queue_size":capacity, "waiting_queues":state.groups.len(),
            "oldest_wait_ms":oldest.map_or(0, |t| now.saturating_duration_since(t).as_millis()),
            "queue_rejections":state.rejected, "cancelled_waits":state.cancelled,
            "queued_output_tokens":state.queued_output(), "queue_output_tokens":self.1,
            "cancelled_active":state.cancelled_active, "last_cancel_drain_ms":state.last_cancel_drain_ms,
        })
    }
}

impl Ticket {
    pub(super) fn progress(&self, stage: &'static str) {
        let mut state = self.queue.0.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(active) = &mut state.activity {
            active.stage = stage;
            active.updated = Instant::now();
        }
    }

    pub(super) fn disconnected(&self, at: Instant) {
        let _ = self.entry.disconnected.set(at);
    }
    pub(super) fn owner(&self) -> Workspace {
        self.entry.owner
    }
    pub(super) async fn ready(&self) {
        self.entry.ready.notified().await
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let next = self
            .queue
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .release(&self.entry);
        if let Some(next) = next {
            next.ready.notify_one();
        }
    }
}
