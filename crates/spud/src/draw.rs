//! Distribution controls shared by the server and HIP sampler.
#[derive(Clone, Copy)]
pub struct Draw {
    pub temp: f32,
    pub top: usize,
    pub mass: f32,
    pub minimum: f32,
    pub uniform: f32,
}
pub const GREEDY: Draw = Draw {
    temp: 1.,
    top: 1,
    mass: 1.,
    minimum: 0.,
    uniform: 0.,
};
