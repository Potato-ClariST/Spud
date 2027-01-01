use super::*;
#[test]
fn spill_rejects_partial_rows() {
    for size in [0, 1, 63, 65, 129, 8 * 64 + 1, 9 * 64] {
        assert!(row_count(size).is_err());
    }
    assert_eq!(row_count(8 * 64).unwrap(), 8);
}
#[test]
fn only_pageable_routes_need_the_table() {
    let mut ids = [0; 32];
    ids[8] = u32::MAX;
    ids[17] = 191;
    assert!(!needs_upload(&ids, 192).unwrap());
    ids[17] = 192;
    assert!(needs_upload(&ids, 192).unwrap());
    ids[21] = 256;
    assert!(needs_upload(&ids, 192).is_err());
}
