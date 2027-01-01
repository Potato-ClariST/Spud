#[cfg(feature = "wmma-trial")]
    pub(super) fn capture(
        &self, gpu: &Gpu, layer: &super::weights::Layer, input: Span, pos: u32, first: usize,
    ) -> Result<()> {
        use std::{io::Write, path::PathBuf, sync::OnceLock};
        static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
        let Some(dir) = DIR.get_or_init(|| std::env::var_os("SPUD_I8_CAPTURE").map(PathBuf::from))
            else { return Ok(()); };
        if pos != 0 || input.size() < 128 * 8192 { return Ok(()); }
        let n = input.size()/8192;
        let mut sequence = 0usize;
        let mut out = loop {
            let path = dir.join(format!("prefill-{n}-{sequence}.bin"));
            match std::fs::File::create_new(path) {
                Ok(file) => break file,
                Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists => sequence += 1,
                Err(e) => return Err(e.into()),
            }
        };
        let mut read = |span: Span| -> Result<()> {
            let mut bytes=vec![0u8; span.size()];
            if !bytes.is_empty() { span.read(&mut bytes)?; }
            out.write_all(&bytes)?;
            Ok(())
        };
        gpu.sync()?;
        read(input)?;
        read(self.pairs)?;
        read(self.resident.tiles)?;
        let weights = layer.quant_weights().expect("captured quantized experts");
        if first > 0 {
            for w in [weights[0], weights[1]] { read(w.part(0,128))?; }
        }
        for part in &self.uploads { read(part.table.tiles)?; }
        let mut slots = std::array::from_fn::<_,256,_>(|i| i as u8);
        if let Some(map) = layer.slots.as_deref() {
            if let Some(decode) = layer.decode { decode.slots.read(&mut slots)?; }
            else { slots = super::weights::compact_map(map)?; }
        }
        out.write_all(&slots)?;
        let mut info = format!("{n} {pos} {first} {} {}\n", self.resident.len(), self.resident.tiles.size()/12);
        for part in &self.uploads {
            info += &format!("{} {} {} {:?}\n", part.begin, part.table.len(), part.table.tiles.size()/12, part.ids());
        }
        let mut meta = std::fs::File::create_new(dir.join(format!("prefill-{n}-{sequence}.txt")))?;
        meta.write_all(info.as_bytes())?;
        Ok(())
    }
