use super::*;

#[test]
fn manual_settings_do_not_enable_cpu_experts() {
    for (kv, key) in [("q8", "q8"), ("q4", "q8"), ("nvfp4", "nvfp4")] {
        for spec in [
            &[][..],
            &["--no-mtp"],
            &["--ngram"],
            &["--fused-decode", "--device-routing", "--mtp-1"],
            &["--fused-decode", "--device-routing", "--mtp-2"],
        ] {
            let base = [
                "--ctx",
                "262144",
                "--threads",
                "8",
                "--gpu-experts",
                "0",
                "--prefill-chunk",
                "512",
                "--kv-k",
                key,
                "--kv-v",
                kv,
            ];
            let (l, d) = resolve(&[&base[..], spec].concat(), Some(example()));
            let k = l.kernels;
            assert_eq!(l.kv_k, key);
            assert_eq!(json!(k.kv_v), kv);
            assert_eq!(l.gpu_experts, Some(0));
            assert!(k.device_routing && k.fused_decode && k.stream_experts && k.gpu_prompt_groups);
            assert!(!k.cpu_experts && !k.cpu_short_tiles);
            assert_eq!(
                l.profile.status,
                if d.enabled() { "manual" } else { "precision" }
            );
        }
    }
    let (l, _) = resolve(&["--cpu-experts"], Some(example()));
    assert!(l.kernels.cpu_experts && !l.kernels.device_routing && !l.kernels.stream_experts);
    let (l, _) = resolve(&["--stream-experts", "--cpu-short-tiles"], Some(example()));
    assert!(l.kernels.cpu_short_tiles && l.kernels.device_routing && !l.kernels.cpu_experts);
}
