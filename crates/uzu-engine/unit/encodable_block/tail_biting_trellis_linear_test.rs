use futures::executor::block_on;
use half::{bf16, f16};
use uzu_engine_macros::uzu_test;

use super::{PartWeights, TailBitingTrellisLinear};
#[cfg(backend = "metal")]
use crate::backends::metal::Metal;
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            kernel::matmul::tail_biting_trellis::decode_matrix,
        },
        cpu::Cpu,
    },
    config::weight_matrix::AnyWeightMatrixSpec,
    data_type::DataType,
    encodable_block::linear::Linear,
    tests::{
        helpers::{buffer_readback, buffer_to_vec, create_buffer_with_data, create_context},
        tail_biting_trellis_stub::{LAYER, assert_close, digest, loaders, reference_digests},
    },
};

/// Layer 3's attention linear `name` (`input` -> `output`) from the stub export on backend `B`: every loaded trellis
/// part decodes to lalamo's weights bit for bit, and the linear's output matches lalamo's (`TailBitingTrellisMatrix.dot` per part),
/// on the GEMV path (2 rows) and the decode + GEMM path (9 rows).
fn check_stub_linear<B: Backend>(
    name: &str,
    input: u32,
    output: u32,
) {
    let context = create_context::<B>();
    let (stub, reference) = loaders::<B>(&context);
    let linear_tree = stub.tree().subtree(&format!("{LAYER}mixer.body.attention.{name}"));
    let tree = linear_tree.subtree("weights");
    let spec = tree.metadata::<AnyWeightMatrixSpec>("spec").unwrap();
    let loaded = block_on(TailBitingTrellisLinear::<B>::load(input, output, spec, &tree, &context)).unwrap();
    let tail_biting_trellis_parts: Vec<_> = loaded
        .parts
        .iter()
        .filter_map(|part| match &part.weights {
            PartWeights::TailBitingTrellis(weights) => Some((part.rows.end - part.rows.start, weights)),
            PartWeights::Dense(_) => None,
        })
        .collect();
    let expected = reference_digests(&reference, name, tail_biting_trellis_parts.len() as u32);
    for (index, (rows, weights)) in tail_biting_trellis_parts.into_iter().enumerate() {
        let codes = buffer_to_vec::<B, u32>(&context, &weights.codes);
        let row_scales = buffer_to_vec::<B, f16>(&context, &weights.row_scales);
        let decoded = decode_matrix(weights.code, &codes, &row_scales, weights.code_scale, rows, input);
        assert_eq!(digest(&decoded), expected[index], "{name} trellis part {index}");
    }

    let reference = reference.tree();
    let x = block_on(reference.read_slice::<bf16>(&format!("{name}.input"), &[2, input])).unwrap();
    let y = block_on(reference.read_slice::<f32>(&format!("{name}.output"), &[2, output])).unwrap();
    let linear = block_on(<dyn Linear<B>>::new(input, output, DataType::BF16, false, &linear_tree, &context)).unwrap();
    for rows in [2u32, 9] {
        let x: Vec<bf16> = x.iter().copied().cycle().take((rows * input) as usize).collect();
        let expected: Vec<f32> = y.iter().copied().cycle().take((rows * output) as usize).collect();
        let source = create_buffer_with_data::<B, bf16>(&context, &x);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let mut scratch = command_buffer.allocate_scratch_for_shape(&[rows, input], DataType::BF16).unwrap();
        command_buffer.encode_copy(&source, &mut scratch);
        let result = linear.encode(scratch, rows, &mut command_buffer).unwrap();
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        let actual: Vec<f32> = buffer_to_vec::<B, bf16>(&context, &buffer_readback::<B>(&context, &result))
            [..(rows * output) as usize]
            .iter()
            .map(|value| value.to_f32())
            .collect();
        let label = format!("{} {name}, {rows} rows", std::any::type_name::<B>());
        let error = assert_close(&actual, &expected, &label);
        println!("{label}: max error {error:.2e} of the output scale");
    }
}

fn check_stub_attention<B: Backend>() {
    // q, k, v, the bf16 indexer and gate.
    check_stub_linear::<B>("qkvg_projection", 2048, 4096 + 512 + 512 + 640 + 4096);
    check_stub_linear::<B>("out_projection", 4096, 2048);
}

// Needs TAIL_BITING_TRELLIS_STUB (see tail_biting_trellis_stub.rs).
#[uzu_test]
#[ignore]
fn tail_biting_trellis_linears_load_the_stub_export() {
    check_stub_attention::<Cpu>();
    #[cfg(backend = "metal")]
    check_stub_attention::<Metal>();
}
