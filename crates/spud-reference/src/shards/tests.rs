use super::*;
use spud_format::{
    graph::Role,
    layout::{Encoding, Layout},
};
fn tensor(source: usize, offset: u64) -> Tensor {
    Tensor {
        name: "x".into(),
        dims: vec![1],
        source,
        offset,
        encoding: Encoding::F32,
        role: Role::Decoder,
        layout: Layout::DenseLe,
        stored_bytes: 4,
        sha256: String::new(),
    }
}
#[test]
fn positions_are_per_handle_and_gaps_are_not_payloads() -> Result<()> {
    let dir = std::env::temp_dir();
    let a = dir.join(format!("spud-offset-a-{}", std::process::id()));
    let b = dir.join(format!("spud-offset-b-{}", std::process::id()));
    std::fs::write(&a, b"____abcd___")?;
    std::fs::write(&b, b"__efgh___")?;
    let mut t = [tensor(0, 4), tensor(1, 2)];
    let shards = Arc::new(Shards::new(vec![File::open(&a)?, File::open(&b)?], &mut t)?);
    std::fs::remove_file(a)?;
    std::fs::remove_file(b)?;
    let mut r = shards.reader();
    let mut out = [0; 4];
    assert_eq!(t[1].offset, 13);
    assert_eq!(r.direct_range(14, 3)?.unwrap().1, 3);
    assert!(r.direct_range(14, 4).is_err());
    for (addr, want) in [(13, b"efgh"), (4, b"abcd")] {
        r.seek(SeekFrom::Start(addr))?;
        r.read_exact(&mut out)?;
        assert_eq!(&out, want);
    }
    for addr in [0, 5, 8, 12, 14, 17, u64::MAX] {
        assert!(shards.read_range(addr, &mut out).is_err());
    }
    assert!(r.seek(SeekFrom::End(1)).is_err());
    Ok(())
}

#[test]
fn invalid_mapping_is_rejected_before_reads() -> Result<()> {
    for mut tensors in [
        vec![tensor(0, 4), tensor(0, 6)],
        vec![tensor(1, 0)],
        vec![tensor(0, u64::MAX)],
    ] {
        assert!(Shards::new(vec![File::open(std::env::current_exe()?)?], &mut tensors).is_err());
    }
    Ok(())
}
