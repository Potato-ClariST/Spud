//! Decode the visible part of a batch of text-only benchmark replies on CPU.
//! Supply the model path, then a JSON object with "request" and "replies" on stdin.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use spud_chat::{chat, tokenizer};
use spud_format::families::muse;
use spud_reference::Model;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Batch {
    request: chat::Request,
    replies: Vec<Vec<u32>>,
}

fn main() -> Result<()> {
    let path = PathBuf::from(std::env::args_os().nth(1).context("model path")?);
    let model = Model::describe(&path, None)?;
    let assets = &model.inventory.tokenizer;
    let encoder = chat::Encoder::for_model(&model.spec, assets)?;
    let dialect = encoder.dialect();
    let mut batch: Batch = serde_json::from_reader(std::io::stdin().lock())?;
    let prompt = encoder.encode(&mut batch.request)?;
    let is_muse = model.spec.family_id == muse::ID;
    let mut answers = vec![];
    for reply in batch.replies {
        let mut hidden = prompt.thinking;
        let mut header = is_muse.then(Vec::new);
        let mut visible = vec![];
        for id in reply {
            ensure!((id as usize) < model.spec.vocab_size, "invalid token");
            if dialect.terminal(id) {
                break;
            }
            if is_muse {
                if matches!(id, muse::START | muse::EOM) {
                    header = Some(Vec::new());
                    continue;
                }
                if id == muse::MESSAGE {
                    let role = header.take().context("missing recipient")?;
                    hidden = match std::str::from_utf8(&role)?.trim() {
                        "to=self" | "assistant to=self" => true,
                        "to=user"
                        | "assistant to=user"
                        | "to=commentary"
                        | "assistant to=commentary" => false,
                        _ => anyhow::bail!("unexpected recipient"),
                    };
                    continue;
                }
                if let Some(h) = &mut header {
                    h.extend(tokenizer::piece(assets, id)?);
                    ensure!(h.len() <= 128, "invalid recipient");
                    continue;
                }
            } else if let Some([start, end]) = dialect.thinking_tags()
                && (id == start || id == end)
            {
                hidden = id == start;
                continue;
            }
            if !hidden {
                visible.extend(tokenizer::piece(assets, id)?);
            }
        }
        answers.push(String::from_utf8(visible)?);
    }
    serde_json::to_writer(std::io::stdout().lock(), &answers)?;
    Ok(())
}
