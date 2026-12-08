use metal::{
    MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLDeviceExt, MTLLanguageVersion,
    MTLLibraryExt, MTLSize,
};
use objc2::{rc::Retained, runtime::ProtocolObject};

use super::buffers::{Region, SharedTensor};

const SOURCE: &str = include_str!("../w8a8.metal");
const SIMD_WIDTH: usize = 32;
const THREADS: usize = 256;
const BLOCK_WIDTH: u32 = 512;
const SIMDGROUPS_PER_THREADGROUP: u32 = (THREADS / SIMD_WIDTH) as u32;
pub const FFN_WIDTH_ALIGNMENT: usize = BLOCK_WIDTH as usize;
pub const MAX_INPUT_WIDTH: usize = (BLOCK_WIDTH * SIMDGROUPS_PER_THREADGROUP * 2) as usize;
pub const MAX_INTERMEDIATE_WIDTH: usize = (BLOCK_WIDTH * SIMDGROUPS_PER_THREADGROUP * 5) as usize;

/// Packed 4-bit weights with one BF16 scale and 4-bit zero point per 32 weights in each row.
#[derive(Clone, Copy, Debug)]
pub struct W4 {
    pub codes: Region,
    pub scales: Region,
    pub zero_points: Region,
    pub scale_group_stride: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct LayerRegions {
    pub up_weights: W4,
    pub up_input_signs: Region,
    pub output_signs: Region,
    pub up_rows: u32,
    pub input_width: u32,
    pub output_width: u32,
    pub down: Option<DownRegions>,
}

#[derive(Clone, Copy, Debug)]
pub struct DownRegions {
    pub down_weights: W4,
    pub gate_signs: Region,
    pub down_input_sign_bits: Region,
    pub intermediate_sign_bits: Region,
}

pub struct Rows {
    pub weights: SharedTensor,
    pub scales: SharedTensor,
}

pub struct Launch<'a> {
    name: &'static str,
    pipeline: &'a ProtocolObject<dyn MTLComputePipelineState>,
    buffers: Vec<Region>,
    read_count: usize,
    constants: Vec<u32>,
    groups: [usize; 3],
}

impl<'a> Launch<'a> {
    fn new(
        name: &'static str,
        pipeline: &'a Pipeline,
        reads: &[Region],
        writes: &[Region],
        constants: &[u32],
        groups: [usize; 3],
    ) -> Self {
        let buffers = reads.iter().chain(writes).copied().collect();
        Self {
            name,
            pipeline,
            buffers,
            read_count: reads.len(),
            constants: constants.to_vec(),
            groups,
        }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn read_regions(&self) -> &[Region] {
        &self.buffers[..self.read_count]
    }

    pub fn write_regions(&self) -> &[Region] {
        &self.buffers[self.read_count..]
    }

    pub fn constants(&self) -> &[u32] {
        &self.constants
    }

    pub fn pipeline(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline
    }

    pub fn grid(&self) -> (MTLSize, MTLSize) {
        let [width, height, depth] = self.groups;
        (
            MTLSize {
                width,
                height,
                depth,
            },
            MTLSize {
                width: THREADS,
                height: 1,
                depth: 1,
            },
        )
    }
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

#[derive(Clone)]
pub struct Kernels {
    pack_blocks: [Pipeline; 2],
    transpose: Pipeline,
    unpack: Pipeline,
    write_gate_signs: Pipeline,
    up_blocks: [Pipeline; 2],
    down_blocks: [Pipeline; 5],
}

impl Kernels {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let options = MTLCompileOptions::new();
        options.set_language_version(MTLLanguageVersion::Version4_0);
        let library = device
            .new_library_with_source(SOURCE, Some(&options))
            .map_err(|error| error.to_string())?;
        let pipeline = |name: &str| -> Result<Pipeline, String> {
            let function = library
                .new_function_with_name(name)
                .ok_or(name.to_string())?;
            device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|error| error.to_string())
        };
        Ok(Self {
            pack_blocks: [
                pipeline("pack_activations_blocks_1")?,
                pipeline("pack_activations_blocks_2")?,
            ],
            transpose: pipeline("transpose_codes")?,
            unpack: pipeline("unpack_activations")?,
            write_gate_signs: pipeline("stage_gate_signs")?,
            up_blocks: [
                pipeline("stage_up_rows_blocks_1")?,
                pipeline("stage_up_rows_blocks_2")?,
            ],
            down_blocks: [
                pipeline("stage_down_rows_1")?,
                pipeline("stage_down_rows_2")?,
                pipeline("stage_down_rows_3")?,
                pipeline("stage_down_rows_4")?,
                pipeline("stage_down_rows_5")?,
            ],
        })
    }

    pub fn pack(
        &self,
        input: Region,
        signs: Region,
        codes: Region,
        x: &SharedTensor,
        tx: &SharedTensor,
        tokens: u32,
        width: u32,
    ) -> [Launch<'_>; 2] {
        let slot = ((width / BLOCK_WIDTH).div_ceil(SIMDGROUPS_PER_THREADGROUP) - 1) as usize;
        let pipeline = &self.pack_blocks[slot];
        let pack = Launch::new(
            "AnePack",
            pipeline,
            &[input, signs],
            &[codes, tx.region],
            &[width],
            [tokens as usize, 1, 1],
        );
        [
            pack,
            Launch::new(
                "AneTranspose",
                &self.transpose,
                &[codes],
                &[x.region],
                &[tokens, x.row_stride, width],
                [
                    width as usize / SIMD_WIDTH,
                    (tokens as usize).div_ceil(SIMD_WIDTH),
                    1,
                ],
            ),
        ]
    }

    pub fn unpack(
        &self,
        layer: &LayerRegions,
        y: &SharedTensor,
        tx: &SharedTensor,
        output: Region,
        tokens: u32,
    ) -> Launch<'_> {
        let constants = [
            layer.output_width,
            tokens,
            y.row_stride,
            layer.down.is_some() as u32,
        ];
        let groups = [
            layer.output_width as usize / SIMD_WIDTH,
            (tokens as usize).div_ceil(SIMD_WIDTH),
            1,
        ];
        Launch::new(
            "AneUnpack",
            &self.unpack,
            &[y.region, tx.region, layer.output_signs],
            &[output],
            &constants,
            groups,
        )
    }

    pub fn write_gate_signs(&self, signs: Region, output: &SharedTensor, rows: u32) -> Launch<'_> {
        Launch::new(
            "AneStageGateSigns",
            &self.write_gate_signs,
            &[signs],
            &[output.region],
            &[rows, output.row_stride],
            [(rows as usize).div_ceil(THREADS), 1, 1],
        )
    }

    pub fn quantize_up_weights(
        &self,
        w4: W4,
        input_signs: Region,
        rows: &Rows,
        first_row: u32,
        row_count: u32,
        width: u32,
    ) -> Launch<'_> {
        let slot = ((width / BLOCK_WIDTH).div_ceil(SIMDGROUPS_PER_THREADGROUP) - 1) as usize;
        let pipeline = &self.up_blocks[slot];
        Launch::new(
            "AneStageUp",
            pipeline,
            // The up projection does not read output signs.
            &[
                w4.codes,
                w4.scales,
                w4.zero_points,
                input_signs,
                input_signs,
            ],
            &[rows.weights.region, rows.scales.region],
            &[
                first_row,
                w4.scale_group_stride,
                rows.weights.row_stride,
                rows.scales.row_stride,
                width,
            ],
            [row_count as usize, 1, 1],
        )
    }

    pub fn quantize_down_weights(
        &self,
        down: &DownRegions,
        rows: &Rows,
        output_rows: u32,
        intermediate_width: u32,
    ) -> Launch<'_> {
        let w4 = down.down_weights;
        let constants = [
            0,
            w4.scale_group_stride,
            rows.weights.row_stride,
            rows.scales.row_stride,
            intermediate_width,
        ];
        Launch::new(
            "AneStageDown",
            &self.down_blocks[((intermediate_width / BLOCK_WIDTH)
                .div_ceil(SIMDGROUPS_PER_THREADGROUP)
                - 1) as usize],
            &[
                w4.codes,
                w4.scales,
                w4.zero_points,
                down.down_input_sign_bits,
                down.intermediate_sign_bits,
            ],
            &[rows.weights.region, rows.scales.region],
            &constants,
            [output_rows as usize, 1, 1],
        )
    }
}
