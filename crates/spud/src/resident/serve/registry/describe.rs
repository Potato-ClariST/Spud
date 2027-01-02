use super::*;
impl ModelRegistry {
    pub(super) fn describe(&self, index: usize, active: Option<Status>, workspace: bool) -> Value {
        let info = self.info(index, active);
        let loaded = active.is_some_and(|s| s.index == index);
        let mut item = json!({"id":self.entries[index].id,"object":"model","created":0,"owned_by":"spud",
            "vision":info.vision,"video_frames":self.entries[index].video && info.vision,"context_length":info.context,"loaded":loaded,
            "status":if loaded{"loaded"}else{"unloaded"}});
        if workspace {
            item["workspace_queue"] = json!(true);
        }
        item
    }
}
