//! FFN functions share constants and padded `[channels, tokens]` surfaces across token counts.
//!
//! Feeds: `x, tx, wg, wu, sg, su, zg, wd, sd`. The output's last row carries the intermediate scale.
//! The gate uses `g/2 * (1 + tanh(g/2))` to avoid inaccurate ANE sigmoid results.
//!
//! The FFN program is adapted from Splash `runtime/ops/AneFfn.cpp` (commit 031a25a, Apache License
//! 2.0). Not affiliated with Splash.

use super::rotations::{intermediate_signs, signed_hadamard_blocks};
use crate::{
    CompilationDescriptor, Convolution2dDescriptor, DataType, Error, Executable, Graph, GraphError,
    NSQualityOfService, PadMode, Tensor,
};

const INT8_DEQUANT_SCALE: f32 = 1.0 / 128.0;
const INT8_CODE_MAX: f32 = 127.0;
// Keeps 127 / absmax finite in FP16.
const INTERMEDIATE_ABSMAX_FLOOR: f32 = 1.0 / 512.0;
const MATMUL_CHANNELS_PER_SLICE: usize = 2048;
const INTERMEDIATE_ROTATION_BLOCK: usize = 512;

pub const COMPILED_CHUNK_SIZES: [u32; 4] = [256, 512, 768, 1024];
pub const MAX_TOKENS: usize = *COMPILED_CHUNK_SIZES.last().unwrap() as usize;
pub const UP_ROTATION_BLOCK: usize = 32;

pub fn compile_ffn(hidden: usize, intermediate: usize) -> Result<Vec<Executable>, Error> {
    let graph = Graph::new();
    let constants = SharedFfnConstants::new(&graph, intermediate)?;
    let outputs = COMPILED_CHUNK_SIZES
        .iter()
        .map(|rows| build_ffn(&graph, hidden, intermediate, &constants, *rows as usize))
        .collect::<Result<Vec<_>, _>>()?;
    compile_shared_model(&graph, &outputs)
}

fn build_ffn(
    graph: &Graph,
    hidden: usize,
    intermediate: usize,
    constants: &SharedFfnConstants,
    rows: usize,
) -> Result<Tensor, GraphError> {
    let (int8, fp16) = (DataType::Int8, DataType::Float16);
    let x = aligned_input_buffer(graph, [hidden, rows], int8, MAX_TOKENS)?;
    let tx = aligned_input_buffer(graph, [1, rows], fp16, MAX_TOKENS)?;
    let wg = aligned_input_buffer(graph, [intermediate, hidden], int8, hidden)?;
    let wu = aligned_input_buffer(graph, [intermediate, hidden], int8, hidden)?;
    let sg = aligned_input_buffer(graph, [intermediate, 1], fp16, 1)?;
    let su = aligned_input_buffer(graph, [intermediate, 1], fp16, 1)?;
    let zg = aligned_input_buffer(graph, [intermediate, 1], fp16, 1)?;
    let wd = aligned_input_buffer(graph, [hidden, intermediate], int8, intermediate)?;
    let sd = aligned_input_buffer(graph, [hidden, 1], fp16, 1)?;

    let x_dequantized = graph.dequantize(&x, &[INT8_DEQUANT_SCALE], None, None)?;
    let input = SlicedInput::new(graph, &x_dequantized)?;
    let gate = graph.multiplication(&input.matmul(&wg, intermediate)?, &sg)?;
    let value = graph.multiplication(&input.matmul(&wu, intermediate)?, &su)?;
    let gate = block_rotation(graph, &gate, &constants.up_rotation)?;
    let value = block_rotation(graph, &value, &constants.up_rotation)?;

    let scaled = graph.multiplication(&gate, &tx)?;
    let half_gate = graph.multiplication(&scaled, &zg)?;
    let tanh = graph.tanh(&half_gate)?;
    let silu = graph.multiplication(&half_gate, &graph.addition(&tanh, &constants.one)?)?;
    let state = graph.multiplication(&silu, &value)?;
    let rotated = block_rotation(graph, &state, &constants.rotation)?;

    // Per-token requantization to int8 before the down projection.
    let magnitude = graph.absolute(&rotated)?;
    let token_peak = graph.maximum(
        &graph.reduction_maximum(&magnitude, &[0])?,
        &constants.floor,
    )?;
    let inverse = graph.division(&constants.peak, &token_peak)?;
    let quantized = graph.quantize(
        &graph.multiplication(&rotated, &inverse)?,
        &[1.0],
        None,
        None,
        int8,
    )?;
    let requantized = graph.dequantize(&quantized, &[INT8_DEQUANT_SCALE], None, None)?;
    let intermediate_scale = graph.multiplication(&token_peak, &constants.unit_ratio)?;
    let down_input = SlicedInput::new(graph, &requantized)?;
    let down = graph.multiplication(&down_input.matmul(&wd, hidden)?, &sd)?;
    let result = graph.concat(&[&down, &intermediate_scale], 0, false)?;
    graph.buffer_output(&result, fp16.aligned_row_stride(MAX_TOKENS))
}

fn aligned_input_buffer(
    graph: &Graph,
    shape: [usize; 2],
    data_type: DataType,
    width: usize,
) -> Result<Tensor, GraphError> {
    graph.placeholder_buffer(shape, data_type, data_type.aligned_row_stride(width))
}

struct SlicedInput<'a> {
    graph: &'a Graph,
    slices: Vec<Tensor>,
}

impl<'a> SlicedInput<'a> {
    fn new(graph: &'a Graph, input: &Tensor) -> Result<Self, GraphError> {
        let (channels, rows) = (input.shape()[0], input.shape()[1]);
        let slices = (0..channels.div_ceil(MATMUL_CHANNELS_PER_SLICE))
            .map(|k| {
                let begin = k * MATMUL_CHANNELS_PER_SLICE;
                graph.slice(
                    input,
                    [begin, 0],
                    [MATMUL_CHANNELS_PER_SLICE.min(channels - begin), rows],
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { graph, slices })
    }

    fn matmul(&self, weights: &Tensor, output_channels: usize) -> Result<Tensor, GraphError> {
        let graph = self.graph;
        let product = |k: usize, input: &Tensor| -> Result<Tensor, GraphError> {
            let slice = graph.slice(
                weights,
                [0, k * MATMUL_CHANNELS_PER_SLICE],
                [output_channels, input.shape()[0]],
            )?;
            let dequantized = graph.dequantize(&slice, &[INT8_DEQUANT_SCALE], None, None)?;
            graph.matrix_multiplication(&dequantized, input, false, false)
        };
        let mut total = product(0, &self.slices[0])?;
        for (k, input) in self.slices.iter().enumerate().skip(1) {
            total = graph.addition(&total, &product(k, input)?)?;
        }
        Ok(total)
    }
}

/// `out[c] = sum_i weights[c][i] * input[block(c) + i]`, a grouped 1x1 convolution.
fn block_rotation(graph: &Graph, input: &Tensor, weights: &Tensor) -> Result<Tensor, GraphError> {
    let (channels, rows) = (input.shape()[0], input.shape()[1]);
    let planar = graph.reshape(input, [1, channels, 1, rows])?;
    let descriptor = Convolution2dDescriptor {
        groups: channels / weights.shape()[1],
        strides: [1, 1],
        dilations: [1, 1],
        padding: [0; 4],
        pad_mode: PadMode::Valid,
    };
    let rotated = graph.convolution_2d(&planar, weights, None, &descriptor)?;
    graph.reshape(&rotated, [channels, rows])
}

struct SharedFfnConstants {
    up_rotation: Tensor,
    rotation: Tensor,
    one: Tensor,
    floor: Tensor,
    peak: Tensor,
    unit_ratio: Tensor,
}

impl SharedFfnConstants {
    fn new(graph: &Graph, intermediate: usize) -> Result<Self, GraphError> {
        let up_rotation = signed_hadamard_blocks(&vec![1.0; intermediate], UP_ROTATION_BLOCK);
        let rotation = signed_hadamard_blocks(
            &intermediate_signs(intermediate),
            INTERMEDIATE_ROTATION_BLOCK,
        );
        Ok(Self {
            up_rotation: graph.constant(&up_rotation, [intermediate, UP_ROTATION_BLOCK, 1, 1])?,
            rotation: graph
                .constant(&rotation, [intermediate, INTERMEDIATE_ROTATION_BLOCK, 1, 1])?,
            one: graph.constant(&[1.0], [1, 1])?,
            floor: graph.constant(&[INTERMEDIATE_ABSMAX_FLOOR], [1, 1])?,
            peak: graph.constant(&[INT8_CODE_MAX], [1, 1])?,
            unit_ratio: graph.constant(&[1.0 / INT8_DEQUANT_SCALE / INT8_CODE_MAX], [1, 1])?,
        })
    }
}

fn compile_shared_model(graph: &Graph, outputs: &[Tensor]) -> Result<Vec<Executable>, Error> {
    let targets: Vec<_> = outputs
        .iter()
        .map(|output| (std::slice::from_ref(output), &[][..]))
        .collect();
    let descriptor = CompilationDescriptor {
        output_types: None,
        quality_of_service: NSQualityOfService::UserInteractive,
    };
    graph.compile_shared(&targets, Some(&descriptor))
}
