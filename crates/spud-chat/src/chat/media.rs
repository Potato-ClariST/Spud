use super::*;
impl Encoder {
    pub fn encode_with(
        &self,
        request: &mut Request,
        mut image: impl FnMut(&str, &mut Vec<u32>) -> Result<()>,
    ) -> Result<Prompt> {
        self.encode_media(request, |first, second, ids| {
            ensure!(second.is_none(), "video requires a Muse video projector");
            image(first, ids)
        })
    }

    pub fn encode_media(
        &self,
        request: &mut Request,
        mut image: impl FnMut(&str, Option<&str>, &mut Vec<u32>) -> Result<()>,
    ) -> Result<Prompt> {
        request.normalize()?;
        self.1.render(self, request, &mut image)
    }
}
