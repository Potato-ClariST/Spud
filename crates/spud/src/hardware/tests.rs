use super::*;

#[test]
fn only_qwen4_needs_ple_and_cpu_q8() {
    let info = json!({"cpu":{"q8_k_activations":false},"gpu":{"mapped_host":true}});
    assert!(Backend::Qwen4.hardware(&info).is_err());
    assert!(Backend::Dense.hardware(&info).is_ok());
    assert!(Backend::Nano.hardware(&info).is_ok());
}
#[test]
fn incompatible_io_and_execution_modes() {
    assert!(compatible_sectors(512, 4096) && compatible_sectors(4096, 4096));
    assert!(
        !compatible_sectors(0, 4096)
            && !compatible_sectors(512, 8192)
            && !compatible_sectors(768, 4096)
    );
    let mut info = json!({"storage":{"ple":{"page_io":true}},"cpu":{"q8_k_activations":false},"gpu":{"mapped_host":false}});
    assert!(check(&info, false, false).is_ok());
    assert!(check(&info, true, false).is_err());
    assert!(check(&info, false, true).is_err());
    info["storage"]["ple"]["page_io"] = false.into();
    assert!(check(&info, false, false).is_err());
}
