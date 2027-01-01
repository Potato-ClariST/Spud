use super::*;
use std::io::Cursor;
#[test]
fn malformed_headers_fail_before_tensor_io() {
    let mut bytes = vec![0; PAGE + 2];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8] = MAJOR as u8;
    bytes[16..24].copy_from_slice(&(PAGE as u64).to_le_bytes());
    bytes[24] = 2;
    let issue = |b: &[u8]| read_manifest(&mut Cursor::new(b)).unwrap_err().to_string();
    assert!(issue(&bytes).contains("checksum"));
    for index in [64, PAGE - 1] {
        bytes[index] = 1;
        assert!(issue(&bytes).contains("padding"));
        bytes[index] = 0;
    }
    bytes[10] = 1;
    assert!(issue(&bytes).contains("minor"));
    bytes[10] = 0;
    bytes[11] = 1;
    assert!(issue(&bytes).contains("minor"));
    bytes[11] = 0;
    bytes[8] = 1;
    assert!(issue(&bytes).contains("major"));
    bytes[8] = MAJOR as u8;
    bytes[12] = 1;
    assert!(issue(&bytes).contains("flags"));
    bytes[12] = 0;
    bytes[16..24].fill(255);
    assert!(issue(&bytes).contains("bounds"));
}

#[test]
fn graph_counts_and_signatures_are_independent_of_quantization() {
    let base = Features {
        vision: false,
        mtp: false,
    };
    let mtp = Features {
        vision: false,
        mtp: true,
    };
    assert_eq!(graph(base).len(), 882);
    assert_eq!(graph(mtp).len(), 912);
    let mut ple = PleHash {
        sizes: [10_000_211; 16],
        offsets: std::array::from_fn(|i| i as u64 * 10_000_211),
        multipliers: [3, 5, 7],
    };
    ple.validate().unwrap();
    assert_ne!(
        graph_signature(base, &ple).unwrap(),
        graph_signature(mtp, &ple).unwrap()
    );
    ple.offsets[3] += 1;
    assert!(ple.validate().is_err());
}
