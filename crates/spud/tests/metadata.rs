#![cfg_attr(not(feature = "hip"), allow(dead_code))]
#[path = "../../../build/amdgpu.rs"]
mod amdgpu;

#[cfg(feature = "hip")]
#[test]
fn notes_validate_real_kernels_and_reject_truncation() {
    for data in [
        include_bytes!(concat!(env!("OUT_DIR"), "/gqa16.hsaco")).as_slice(),
        include_bytes!(concat!(env!("OUT_DIR"), "/quants.hsaco")).as_slice(),
        include_bytes!(concat!(env!("OUT_DIR"), "/kernels.hsaco")).as_slice(),
        include_bytes!(concat!(env!("OUT_DIR"), "/vision.hsaco")).as_slice(),
        include_bytes!(concat!(env!("OUT_DIR"), "/mmq.hsaco")).as_slice(),
    ] {
        let kernels = amdgpu::parse(data).unwrap();
        assert!(!kernels.is_empty());
        for k in kernels {
            assert!(
                !k.name.starts_with("test_")
                    && !k.name.ends_with("_adaptive")
                    && !matches!(
                        k.name.as_str(),
                        "rotate_each" | "probe_wmma12" | "pack_lanes"
                    )
            );
            assert!(!k.name.is_empty() && k.max > 0 && k.signature.len() <= 16 && k.fixed <= 65536);
        }
        for len in [0, 4, 63, data.len() / 2] {
            assert!(amdgpu::parse(&data[..len]).is_err());
        }
    }
}
