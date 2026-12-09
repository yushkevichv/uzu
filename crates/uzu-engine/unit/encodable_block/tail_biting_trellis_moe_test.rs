use futures::executor::block_on;
use half::{bf16, f16};
use uzu_engine_macros::uzu_test;

use super::MoeMlp;
#[cfg(backend = "metal")]
use crate::backends::metal::Metal;
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            kernel::matmul::tail_biting_trellis::{TailBitingTrellisCode, decode_matrix},
        },
        cpu::Cpu,
    },
    config::mlp::mixture_of_experts::MixtureOfExpertsConfig,
    data_type::DataType,
    encodable_block::mlp::Mlp,
    tests::{
        helpers::{buffer_readback, buffer_to_vec, create_buffer_with_data, create_context},
        tail_biting_trellis_stub::{LAYER, assert_close, digest, loaders, reference_digests},
    },
};

/// Qwen4's MoE body config, as the S exports' config.json has it.
const QWEN4_MOE: &str = r#"{"type": "MixtureOfExpertsConfig", "expert_config": {"type": "DenseMLPConfig", "linear_config": {}, "activation": {"type": "SiLU", "alpha": 1.0, "soft_cap": null}, "has_up_biases": false, "has_down_biases": false, "gate_clipping": null, "up_clipping": null, "up_soft_cap": null}, "router_config": {}, "routing_function": {"type": "SoftmaxRouting"}, "num_routed_experts": 256, "num_active_routed_experts": 8, "router_has_biases": false, "num_shared_experts": 1, "expert_hidden_dim": 512, "gate_config": {}}"#;
const MODEL: u32 = 2048;
const HIDDEN: u32 = 512;

/// Layer 3's MoE from the stub export (256 routed experts at mixed bits per weight, one 5-bit shared expert) on backend `B`:
/// every loaded expert decodes to lalamo's weights bit for bit, and the block's output matches lalamo's experts (the
/// stub's zero router picks experts 0-7 at weight 1/8; the shared expert is scaled by its sigmoid gate).
fn check_stub_experts<B: Backend>() {
    let context = create_context::<B>();
    let (stub, reference) = loaders::<B>(&context);
    let config: MixtureOfExpertsConfig = serde_json::from_str(QWEN4_MOE).unwrap();
    let tree = stub.tree().subtree(&format!("{LAYER}mlp.body"));
    let (moe, input_rht) =
        block_on(MoeMlp::<B>::new(MODEL, &config, &tree, &context)).unwrap_or_else(|error| panic!("{error}"));
    assert!(input_rht.is_none());

    let shared = moe.shared.as_ref().unwrap();
    for (projection, name, experts, rows, columns) in [
        (&moe.routed.up, "routed_up", 256, 2 * HIDDEN, MODEL),
        (&moe.routed.down, "routed_down", 256, MODEL, HIDDEN),
        (&shared.up, "shared_up", 1, 2 * HIDDEN, MODEL),
        (&shared.down, "shared_down", 1, MODEL, HIDDEN),
    ] {
        let codes = buffer_to_vec::<B, u32>(&context, &projection.weights);
        let scales = buffer_to_vec::<B, f16>(&context, &projection.scales);
        let table = buffer_to_vec::<B, u32>(&context, projection.zero_points.as_ref().unwrap());
        let code_scales = buffer_to_vec::<B, f32>(&context, projection.global_scales.as_ref().unwrap());
        let expected = reference_digests(&reference, name, experts);
        for (expert, &[offset, code]) in table.as_chunks::<2>().0.iter().enumerate() {
            let code = TailBitingTrellisCode::ALL[code as usize];
            let words = code.matrix_words(rows, columns) as usize;
            let row_scales = &scales[expert * rows as usize..][..rows as usize];
            let weights =
                decode_matrix(code, &codes[offset as usize..][..words], row_scales, code_scales[expert], rows, columns);
            assert_eq!(digest(&weights), expected[expert], "{name} expert {expert} ({code:?})");
        }
    }

    let reference = reference.tree();
    let x = block_on(reference.read_slice::<bf16>("moe.input", &[2, MODEL])).unwrap();
    let expected = block_on(reference.read_slice::<f32>("moe.output", &[2, MODEL])).unwrap();
    let source = create_buffer_with_data::<B, bf16>(&context, &x);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let mut scratch = command_buffer.allocate_scratch_for_shape(&[2, MODEL], DataType::BF16).unwrap();
    command_buffer.encode_copy(&source, &mut scratch);
    let output = moe.encode(scratch, 2, &mut command_buffer).unwrap();
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let actual: Vec<f32> = buffer_to_vec::<B, bf16>(&context, &buffer_readback::<B>(&context, &output))
        [..2 * MODEL as usize]
        .iter()
        .map(|value| value.to_f32())
        .collect();
    let label = format!("{} moe, 2 rows", std::any::type_name::<B>());
    let error = assert_close(&actual, &expected, &label);
    println!("{label}: max error {error:.2e} of the output scale");
}

// Needs TAIL_BITING_TRELLIS_STUB (see tail_biting_trellis_stub.rs).
#[uzu_test]
#[ignore]
fn tail_biting_trellis_experts_load_the_stub_export() {
    check_stub_experts::<Cpu>();
    #[cfg(backend = "metal")]
    check_stub_experts::<Metal>();
}
