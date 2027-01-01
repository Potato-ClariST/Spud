use anyhow::Result;
use std::fs::File;

/// Use a second handle to the same file object for uncached verification.
/// Fall back only when the filesystem does not support direct transfers.
pub(crate) fn verify(
    side: &mut File,
    mut check: impl FnMut(&mut File) -> Result<()>,
) -> Result<()> {
    #[cfg(windows)]
    {
        use std::{
            fs::File,
            os::windows::io::{AsRawHandle, FromRawHandle},
        };
        use windows_sys::Win32::{
            Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE},
            Storage::FileSystem::{FILE_FLAG_NO_BUFFERING, FILE_SHARE_READ, ReOpenFile},
        };
        // SAFETY: side owns the original handle. ReOpenFile returns a distinct
        // handle to the same file. File takes ownership exactly once on success.
        let handle = unsafe {
            ReOpenFile(
                side.as_raw_handle(),
                GENERIC_READ,
                FILE_SHARE_READ,
                FILE_FLAG_NO_BUFFERING,
            )
        };
        if handle != INVALID_HANDLE_VALUE {
            let mut direct = unsafe { File::from_raw_handle(handle) };
            match check(&mut direct) {
                Ok(()) => return Ok(()),
                Err(error)
                    if error.downcast_ref::<std::io::Error>().is_some_and(|io| {
                        matches!(
                            io.kind(),
                            std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported
                        )
                    }) => {}
                Err(error) => return Err(error),
            }
        }
        eprintln!("Direct PLE verification unavailable. Verifying with buffered reads.");
    }
    check(side)
}
