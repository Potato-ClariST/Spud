use super::*;

// Muse uses one text timestamp per pair of frames. The final unpaired
// frame is repeated in both temporal positions, exactly as for stills.
pub(super) fn append(
    part: &serde_json::Value,
    encoder: &Encoder,
    image: &mut ImageSink<'_>,
    ids: &mut Vec<u32>,
) -> Result<()> {
    let frames = part["frames"].as_array().context("missing video frames")?;
    ensure!(
        (1..=600).contains(&frames.len()),
        "expected 1 to 600 frames"
    );
    let fps = match part.get("fps") {
        Some(value) => value.as_f64().context("invalid frame rate")?,
        None => 2.,
    };
    ensure!((0.01..=60.).contains(&fps), "invalid frame rate");
    ids.push(200082);
    for (i, pair) in frames.chunks(2).enumerate() {
        if i > 0 {
            ids.push(200087);
        }
        encoder
            .0
            .append(&format!("Time: {:.1}s", 2. * i as f64 / fps), ids);
        let first = pair[0].as_str().context("invalid frame")?;
        let second = pair
            .last()
            .and_then(|v| v.as_str())
            .context("invalid frame")?;
        image(first, Some(second), ids)?;
    }
    ids.push(200083);
    Ok(())
}
