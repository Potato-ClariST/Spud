use super::*;
pub(super) fn kind(t: &Tensor) -> Result<u32> {
    spud_format::capabilities::kind(&t.into())
}

fn inventory(
    pack: &dyn spud_reference::WeightSource,
) -> Vec<spud_format::capabilities::Weight<'_>> {
    pack.inventory().tensors.iter().map(Into::into).collect()
}

pub(crate) fn check_mtp(pack: &dyn spud_reference::WeightSource) -> Result<()> {
    spud_format::capabilities::check_mtp(&inventory(pack))
}

pub(crate) fn check_decoder(
    pack: &dyn spud_reference::WeightSource,
    rdna4: bool,
    device_routing: bool,
) -> Result<()> {
    spud_format::capabilities::check_decoder(&inventory(pack), rdna4, device_routing)
}

pub(in crate::resident) fn compact_map(map: &[spud_format::ExpertId]) -> Result<[u8; 256]> {
    ensure!(map.len() == 256, "wrong Qwen4 map width");
    let mut compact = [0; 256];
    for (dst, &id) in compact.iter_mut().zip(map) {
        *dst = u8::try_from(id)?;
    }
    Ok(compact)
}
