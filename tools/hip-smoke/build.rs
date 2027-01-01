#[path = "../../build/hip.rs"]
mod hip;

fn main() {
    hip::compile("wave.hip", "device.cpp");
}
