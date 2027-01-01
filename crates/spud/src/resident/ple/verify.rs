use super::*;

pub(in crate::resident) fn verify_for_serving(pack: &mut Model) -> Result<()> {
    pack.verify_for_serving()
}
