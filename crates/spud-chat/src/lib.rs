//! Host-only tokenizer and chat protocol shared by the engine and spud-bench.
//! HIP loading, allocation and serving remain private to the binary.
pub mod chat;
pub mod tokenizer;
