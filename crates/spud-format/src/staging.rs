pub const TRIPLE: usize = 416 * 4096;
pub fn stage_tile(rows: u64, cpu_short_tiles: bool, mixed: bool) -> bool {
    rows >= 128 || (rows > 1 && (mixed || !cpu_short_tiles))
}
