use super::*;
const SIZE: usize = 40 * 256;
const BYTES: usize = 40 + SIZE * 4;
fn spec() -> spud_format::ModelSpec {
    spud_format::families::qwen4::spec(spud_format::graph::Features {
        mtp: false,
        vision: false,
    })
}

#[test]
fn bounded_aggregate_is_model_local_and_clearable() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "spud-heat-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let key = [2; 32];
    let mut h = Counts::load(&root, key, false, &spec())?;
    h.accumulate(&vec![vec![0; 256]; 40], 128)?;
    assert!(!h.path.exists());
    let rows = vec![vec![4; 256]; 40];
    h.accumulate(&rows, 128)?;
    h.accumulate(&rows, 128)?;
    assert_eq!(
        Counts::load(&root, key, false, &spec())?.counts(),
        &[8; SIZE]
    );
    assert_eq!(
        Counts::load(&root, [3; 32], false, &spec())?.counts(),
        &[0; SIZE]
    );
    let mut file = fs::read(&h.path)?;
    assert_eq!(file.len(), BYTES);
    assert!(decode(&file, &[3; 32], &spec()).is_none());
    assert!(decode(&file[..BYTES - 1], &key, &spec()).is_none());
    file[40..44].fill(255);
    assert!(decode(&file, &key, &spec()).is_none());
    h.counts.fill(MAX_ROWS / 32);
    h.accumulate(&rows, 128)?;
    assert_eq!(
        Counts::load(&root, key, false, &spec())?.counts()[0],
        MAX_ROWS / 64 + 2
    );
    assert_eq!(
        Counts::load(&root, key, true, &spec())?.counts(),
        &[0; SIZE]
    );
    assert!(!h.path.exists());
    fs::remove_dir(root)?;
    Ok(())
}
