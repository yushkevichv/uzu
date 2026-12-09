//! A linear whose output rows are tail-biting trellis matrices, possibly stacked with other parts in an output stack:
//! `W x = s_out * H_out(W~ H_in(s_in * x))`. Every trellis part reads one input rotation, so all of them share
//! `input_signs`; the other parts read the input as it comes.

use std::ops::Range;

use parking_lot::Mutex;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu,
        Kernels,
        kernel::matmul::{
            MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput,
            tail_biting_trellis::{TailBitingTrellisCode, TailBitingTrellisKernel, TailBitingTrellisMatrix},
        },
    },
    config::weight_matrix::{
        AnyWeightMatrixSpec,
        tail_biting_trellis_spec::{CODES, INPUT_SIGNS, OUTPUT_SIGNS, ROW_SCALES},
    },
    data_type::DataType,
    encodable_block::linear::{Linear, LinearBlockError, LinearEncodeError, LinearInput, LinearMatmul},
    safetensors::ParameterTree,
};

/// Above this many activation rows a trellis part decodes its weights to bf16 and runs the dense GEMM.
const GEMV_MAX_ROWS: u32 = 8;

struct TailBitingTrellisWeights<B: Backend> {
    codes: B::GlobalGpuBuffer,
    row_scales: B::GlobalGpuBuffer,
    output_signs: B::GlobalGpuBuffer,
    code: TailBitingTrellisCode,
    code_scale: f32,
    gemm: Mutex<<B::Kernels as Kernels>::MatmulKernel>,
}

enum PartWeights<B: Backend> {
    TailBitingTrellis(TailBitingTrellisWeights<B>),
    Dense(LinearMatmul<B>),
}

struct Part<B: Backend> {
    rows: Range<u32>,
    weights: PartWeights<B>,
}

pub struct TailBitingTrellisLinear<B: Backend> {
    kernel: <B::Kernels as Kernels>::TailBitingTrellisKernel,
    input_signs: B::GlobalGpuBuffer,
    input_dim: u32,
    output_dim: u32,
    parts: Box<[Part<B>]>,
}

pub fn has_tail_biting_trellis_rows(spec: &AnyWeightMatrixSpec) -> bool {
    match spec {
        AnyWeightMatrixSpec::TailBitingTrellisSpec(_) => true,
        AnyWeightMatrixSpec::OutputStackSpec(stack) => {
            stack.parts.iter().any(|part| matches!(part.spec, AnyWeightMatrixSpec::TailBitingTrellisSpec(_)))
        },
        _ => false,
    }
}

impl<B: Backend> TailBitingTrellisLinear<B> {
    pub async fn load(
        input_dim: u32,
        output_dim: u32,
        spec: AnyWeightMatrixSpec,
        tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, LinearBlockError<B>> {
        let (specs, stacked) = match spec {
            AnyWeightMatrixSpec::OutputStackSpec(stack) => {
                if stack.has_row_positions {
                    return Err(LinearBlockError::UnsupportedConfiguration(
                        "tail-biting trellis stacks with row positions".into(),
                    ));
                }
                (stack.into_parts(output_dim)?, true)
            },
            spec => (vec![(0..output_dim, spec)], false),
        };
        let mut input_signs: Option<Box<[u32]>> = None;
        let mut parts = Vec::with_capacity(specs.len());
        for (index, (rows, spec)) in specs.into_iter().enumerate() {
            let part_tree = stacked.then(|| tree.subtree(&format!("parts.{index}")));
            let tree = part_tree.as_ref().unwrap_or(tree);
            let row_count = rows.end - rows.start;
            let weights = match spec {
                AnyWeightMatrixSpec::TailBitingTrellisSpec(spec) => {
                    spec.assert_shape(1, row_count, input_dim);
                    let (code, code_scale) = (spec.bits_per_weight[0], spec.code_scales[0]);
                    let signs = tree.read_slice::<u32>(INPUT_SIGNS, &[input_dim / 32]).await?;
                    match &input_signs {
                        Some(shared) => assert!(*shared == signs, "trellis parts of one linear must share input signs"),
                        None => input_signs = Some(signs),
                    }
                    let words = code.matrix_words(row_count, input_dim) as u32;
                    PartWeights::TailBitingTrellis(TailBitingTrellisWeights {
                        codes: tree.read_buffer(CODES, &[words], DataType::U32).await?,
                        row_scales: tree.read_buffer(ROW_SCALES, &[row_count], DataType::F16).await?,
                        output_signs: tree.read_buffer(OUTPUT_SIGNS, &[row_count / 32], DataType::U32).await?,
                        code,
                        code_scale,
                        gemm: Mutex::new(
                            <B::Kernels as Kernels>::MatmulKernel::new(
                                context,
                                DataType::BF16,
                                DataType::BF16,
                                DataType::BF16,
                            )
                            .map_err(|error| LinearBlockError::UnsupportedConfiguration(error.to_string()))?,
                        ),
                    })
                },
                spec => PartWeights::Dense(
                    LinearMatmul::load(
                        input_dim,
                        row_count,
                        DataType::BF16,
                        DataType::BF16,
                        DataType::BF16,
                        spec,
                        None,
                        tree,
                        None,
                        context,
                    )
                    .await?,
                ),
            };
            parts.push(Part {
                rows,
                weights,
            });
        }
        let input_signs = input_signs.expect("a trellis linear has at least one trellis part");
        let mut signs_buffer =
            context.create_buffer_cpu_gpu(size_of_val(&*input_signs)).map_err(LinearBlockError::Backend)?;
        signs_buffer.copyin(&input_signs);
        Ok(Self {
            kernel: <B::Kernels as Kernels>::TailBitingTrellisKernel::new(context)
                .map_err(LinearBlockError::Backend)?,
            input_signs: signs_buffer.handoff().map_err(LinearBlockError::Backend)?,
            input_dim,
            output_dim,
            parts: parts.into_boxed_slice(),
        })
    }
}

impl<B: Backend> Linear<B> for TailBitingTrellisLinear<B> {
    fn encode_input(
        &self,
        input: LinearInput<B>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let MatmulA::FullPrecision {
            values,
            offset,
        } = input
        else {
            return Err(LinearEncodeError::UnsupportedInput("tail-biting trellis linears take bf16 input"));
        };
        let command_buffer = &mut *command_buffer.debug_group("tail-biting trellis linear");
        let input = (&values).subrange(offset..);
        let (k, n) = (self.input_dim, self.output_dim);
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, n], DataType::BF16)
            .map_err(LinearEncodeError::Backend)?;
        let mut rotated = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, k], DataType::BF16)
            .map_err(LinearEncodeError::Backend)?;
        let mut sums = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, k / 32], DataType::F32)
            .map_err(LinearEncodeError::Backend)?;
        self.kernel
            .encode_rotate_input(input, &self.input_signs, &mut rotated, &mut sums, batch_dim, k, command_buffer)
            .map_err(LinearEncodeError::Backend)?;
        for part in &self.parts {
            let (column, rows) = (part.rows.start, part.rows.end - part.rows.start);
            let first_byte = column as usize * DataType::BF16.size_in_bytes();
            let bytes = ((batch_dim - 1) * n + rows) as usize * DataType::BF16.size_in_bytes();
            let weights = match &part.weights {
                PartWeights::Dense(matmul) => {
                    matmul.encode_columns(
                        MatmulA::full_precision(input),
                        batch_dim,
                        &mut output,
                        column,
                        rows,
                        n,
                        None::<MatmulGather<&B::ScratchBuffer>>,
                        command_buffer,
                    )?;
                    continue;
                },
                PartWeights::TailBitingTrellis(weights) => weights,
            };
            let matrix = TailBitingTrellisMatrix {
                codes: &weights.codes,
                row_scales: &weights.row_scales,
                code: weights.code,
                code_scale: weights.code_scale,
                rows,
                columns: k,
            };
            if batch_dim <= GEMV_MAX_ROWS {
                self.kernel
                    .encode_gemv(
                        matrix,
                        &rotated,
                        &sums,
                        output.subrange_mut(first_byte..first_byte + bytes),
                        batch_dim,
                        n,
                        command_buffer,
                    )
                    .map_err(LinearEncodeError::Backend)?;
            } else {
                let mut decoded = command_buffer
                    .allocate_scratch_for_shape(&[rows, k], DataType::BF16)
                    .map_err(LinearEncodeError::Backend)?;
                self.kernel.encode_decode(matrix, &mut decoded, command_buffer).map_err(LinearEncodeError::Backend)?;
                weights
                    .gemm
                    .lock()
                    .encode(
                        MatmulArguments {
                            a: MatmulA::full_precision(&rotated),
                            b: MatmulB::full_precision(&decoded),
                            b_leading_dimension: None,
                            b_transpose: true,
                            output: MatmulOutput {
                                values: output.subrange_mut(first_byte..first_byte + bytes),
                                row_stride: Some(n),
                                ops: MatmulDOps::none(),
                            },
                            gather: None::<MatmulGather<&B::ScratchBuffer>>,
                            m: batch_dim,
                            n: rows,
                            k,
                        },
                        command_buffer,
                    )
                    .map_err(LinearEncodeError::Matmul)?;
            }
            self.kernel
                .encode_rotate_output(
                    output.subrange_mut(first_byte..first_byte + bytes),
                    &weights.output_signs,
                    batch_dim,
                    rows,
                    n,
                    command_buffer,
                )
                .map_err(LinearEncodeError::Backend)?;
        }
        Ok(output)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/encodable_block/tail_biting_trellis_linear_test.rs"]
mod tail_biting_trellis_tests;
