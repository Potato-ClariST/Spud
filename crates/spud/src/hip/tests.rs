use super::*;
use spud_format::layout::Encoding::*;
use spud_reference::Scalar;

#[test]
fn explicit_device_ordinals_are_checked() {
    use std::os::windows::ffi::OsStringExt;
    let invalid = std::ffi::OsString::from_wide(&[0xd800]);
    assert!(device_index(Some(&invalid)).is_err());
    assert!(device_index(Some("1".as_ref())).is_ok());
    assert!(validate_device("gfx12010", 32, 1024).is_err());
    assert!(validate_device("gfx1201:xnack-", 32, 1024).is_ok());
    assert_eq!(device_index(None).unwrap(), -1);
    for value in ["-1", "foo", "0,1", ""] {
        assert!(device_index(Some(value.as_ref())).is_err());
    }
}
#[test]
#[ignore = "requires native gfx1201"]
fn device_binding_propagates_to_new_thread() -> Result<()> {
    readings()?;
    unsafe extern "C" {
        fn spud_bound_device() -> i32;
        fn spud_wall_clock_khz(khz: *mut i32) -> i32;
    }
    let chosen = unsafe { spud_bound_device() };
    assert!(chosen >= 0);
    let mut raw: Raw = unsafe { std::mem::zeroed() };
    check(unsafe { spud_readings(&mut raw, chosen) })?;
    check(unsafe { spud_readings(&mut raw, -1) })?;
    let auto = unsafe { spud_bound_device() };
    std::thread::spawn(move || {
        let mut clock = 0;
        check(unsafe { spud_wall_clock_khz(&mut clock) }).unwrap();
        assert_eq!(unsafe { spud_bound_device() }, auto);
    })
    .join()
    .unwrap();
    readings()?;
    Ok(())
}

#[test]
fn driver_runtime_floor_and_abi() {
    assert!(compatible(71726434, 71726434, true));
    assert!(compatible(71726434, 71800000, true));
    assert!(!compatible(71726434, 71726433, true));
    assert!(!compatible(71726434, 80000000, true));
    assert!(!compatible(71726434, 71800000, false));
    assert!(compatible(71726434, 71726434, false));
}

#[test]
fn reject_incompatible_launch_targets() {
    assert!(validate_device("gfx1201:xnack-", 32, 1024).is_ok());
    for (arch, wave, threads) in [
        ("gfx1200", 32, 1024),
        ("gfx1201", 64, 1024),
        ("gfx1201", 32, 512),
    ] {
        assert!(validate_device(arch, wave, threads).is_err());
    }
}

#[test]
#[ignore = "requires a native gfx1201 device"]
fn device_projections() -> Result<()> {
    let mut device = Device::open()?;
    for enc in [F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_K] {
        let (n, size) = enc.block();
        // An odd row count exercises the last workgroup and partial tiles.
        let x: Vec<_> = (0..256)
            .map(|j| ((j * 19 % 41) as f32 - 20.) / 32.)
            .collect();
        let mut bytes = vec![0; 35 * 256 / n * size];
        for (i, b) in bytes.chunks_exact_mut(size).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 83 + j * 41 + 31) as u8;
            }
            match enc {
                F32 => b.copy_from_slice(&((i % 37) as f32 - 18.).to_le_bytes()),
                BF16 => b[1] = 0x3f,
                Q8_K => b[..4].copy_from_slice(&(-0.125f32).to_le_bytes()),
                Q6_K => b[208..].copy_from_slice(&[0, 0x20]),
                Q4_K | Q5_K => b[..4].copy_from_slice(&[0, 0x20, 0, 0x28]),
                _ => b[..2].copy_from_slice(&[0, 0x24]),
            }
        }
        let mut got = [0.; 35];
        let mut expected = [0.; 35];
        Scalar.gemv(enc, &bytes, &x, &mut expected)?;
        device.gemv(enc, &bytes, &x, &mut got)?;
        assert!(crate::relative(&expected, &got) < 1e-5, "{enc:?}");
        assert!(device.gemv(enc, &bytes[1..], &x, &mut got).is_err());
    }
    Ok(())
}
