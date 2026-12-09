//! The tail-biting trellis stub export: a lalamo export of Qwen4 layer 3's attention linears and MoE with random codes,
//! row scales and signs (real shapes, spec JSON and per-expert bits per weight), plus lalamo's own digests and outputs
//! for it, in the directory `TAIL_BITING_TRELLIS_STUB` names.

use std::path::PathBuf;

use futures::executor::block_on;

use crate::{backends::common::Backend, safetensors::ParameterLoader};

pub const LAYER: &str = "decoder.transformer.layers.3.";

/// `(stub.safetensors, reference.safetensors)`.
pub fn loaders<B: Backend>(context: &B::Context) -> (ParameterLoader<'_, B>, ParameterLoader<'_, B>) {
    let directory = PathBuf::from(
        std::env::var("TAIL_BITING_TRELLIS_STUB").expect("TAIL_BITING_TRELLIS_STUB=<stub export directory>"),
    );
    let open = |name| block_on(ParameterLoader::<B>::new(directory.join(name), context)).unwrap();
    (open("stub.safetensors"), open("reference.safetensors"))
}

/// lalamo's digest of fp32 weights with bits `b_i`: `sum b_i` and `sum b_i (i + 1)`, mod 2^64. A change to any one
/// weight changes the second sum.
pub fn digest(weights: &[f32]) -> [u64; 2] {
    weights.iter().enumerate().fold([0u64; 2], |[sum, weighted], (index, weight)| {
        let bits = u64::from(weight.to_bits());
        [sum.wrapping_add(bits), weighted.wrapping_add(bits.wrapping_mul(index as u64 + 1))]
    })
}

/// `reference.safetensors`' `<name>.digests`: `[matrices, 4]` u32, each digest as two little-endian words.
pub fn reference_digests<B: Backend>(
    reference: &ParameterLoader<'_, B>,
    name: &str,
    matrices: u32,
) -> Vec<[u64; 2]> {
    let words = block_on(reference.tree().read_slice::<u32>(&format!("{name}.digests"), &[matrices, 4])).unwrap();
    let joined = |low: u32, high: u32| u64::from(low) | (u64::from(high) << 32);
    words.as_chunks::<4>().0.iter().map(|&[a, b, c, d]| [joined(a, b), joined(c, d)]).collect()
}

/// bf16 rounds the rotated input, the hidden activations and the outputs: allow a few bf16 steps of the output's
/// scale. Returns the largest error relative to that scale.
pub fn assert_close(
    actual: &[f32],
    expected: &[f32],
    label: &str,
) -> f32 {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let scale = expected.iter().map(|value| value.abs()).fold(0.0, f32::max);
    let error = actual.iter().zip(expected).map(|(a, e)| (a - e).abs()).fold(0.0, f32::max) / scale;
    assert!(error <= 2e-2, "{label}: max error {error} of the output scale {scale}");
    error
}
