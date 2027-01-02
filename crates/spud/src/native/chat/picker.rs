use super::*;
pub(in crate::native) fn picker() -> Result<Option<PathBuf>> {
    let mut path = vec![0u16; 32768];
    let filter = "GGUF model\0*.gguf\0Spud v2 pack\0*.spud\0\0"
        .encode_utf16()
        .collect::<Vec<_>>();
    let mut dlg = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        lpstrFilter: filter.as_ptr(),
        lpstrFile: path.as_mut_ptr(),
        nMaxFile: path.len() as u32,
        Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER,
        ..Default::default()
    };
    // The filter and writable, NUL-terminated file buffer outlive the modal dialog.
    if unsafe { GetOpenFileNameW(&mut dlg) } == 0 {
        let code = unsafe { CommDlgExtendedError() };
        ensure!(
            code == 0,
            "file picker failed ({code}). Pass a .gguf or .spud path."
        );
        return Ok(None);
    }
    let end = path
        .iter()
        .position(|&x| x == 0)
        .context("invalid file path")?;
    Ok(Some(OsString::from_wide(&path[..end]).into()))
}

pub(super) fn direct(model: &Path, ple: Option<&Path>) -> Result<bool> {
    let ext = model.extension().unwrap_or_default();
    ensure!(
        model.is_file() && (ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("spud")),
        "Choose an existing supported .gguf or .spud model."
    );
    if ext.eq_ignore_ascii_case("gguf") {
        return Ok(true);
    }
    ensure!(
        ple.is_none(),
        "--ple is for Qwen4 GGUF only. Keep the matching .spudple beside a Spud v2 pack."
    );
    ensure!(
        model.with_extension("spudple").is_file(),
        "Keep the matching .spudple beside the .spud pack."
    );
    Ok(false)
}
