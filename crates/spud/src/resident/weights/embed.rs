//! Token embeddings of any encoding, copied to the four residual streams.
use super::*;
pub(in crate::resident) use crate::resident::operators::embed::Tokens;
use crate::resident::operators::{self, embed::copies};

impl Layer {
    pub(in crate::resident) fn embed(
        &self,
        gpu: &Gpu,
        tokens: Tokens,
        streams: Span,
    ) -> Result<()> {
        let table = &self.device["token_embd.weight"];
        ensure!(table.cols == 2048);
        let matrix = operators::Matrix {
            data: table.data,
            k: table.cols,
            n: table.rows,
            enc: table.enc,
        };
        copies(gpu, matrix, tokens, 0, streams, 4)
    }
}
