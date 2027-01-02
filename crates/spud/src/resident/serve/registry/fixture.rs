use super::*;
impl ModelRegistry {
    pub(in crate::resident::serve) fn fixture(ids: &[&str], context: usize) -> Self {
        let entries = ids
            .iter()
            .map(|id| Entry {
                id: id.to_string(),
                path: PathBuf::new(),
                ple: None,
                directory: [0; 32],
                vision: false,
                video: false,
                context,
            })
            .collect::<Vec<_>>()
            .into();
        Self {
            entries,
            active: Arc::new(RwLock::new(Some(Status {
                index: 0,
                context,
                vision: false,
            }))),
        }
    }
}
