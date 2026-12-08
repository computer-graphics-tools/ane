#include <metal_stdlib>

using namespace metal;

#define THREADS 256
#define COLUMN_CHUNK_WIDTH 4096
#define SIMD_WIDTH 32
#define TILE_WIDTH 32
#define VALUES_PER_THREAD 16
#define W4_GROUP_SIZE 32
#define W4_GROUP_LANES (W4_GROUP_SIZE / VALUES_PER_THREAD)
#define W4_CODES_PER_BYTE 2
#define W4_CODES_PER_UINT 8
#define W4_CODE_BITS 4
#define W4_CODE_MASK 0xF
#define ROTATION_BLOCK (VALUES_PER_THREAD * SIMD_WIDTH)
#define INT8_SYMMETRIC_MAX 127.0f
#define INT8_DEQUANT_MULTIPLIER 128.0f
#define QUANT_PEAK_FLOOR 1e-20f
#define UNROLL _Pragma("clang loop unroll(full)")
#define INT8_ROUNDING_BIAS 12582912.0f

template <ushort count>
static void walsh_hadamard_butterfly(thread float* values) {
  UNROLL
  for (ushort span = 1; span < count; span <<= 1) {
    UNROLL
    for (ushort index = 0; index < count; ++index) {
      if (!(index & span)) {
        const float left = values[index];
        const float right = values[index + span];
        values[index] = left + right;
        values[index + span] = left - right;
      }
    }
  }
}

template <ushort lane_strides>
static void hadamard_across_simd_lanes(thread float* values, ushort lane) {
  for (ushort stride = 1; stride < lane_strides; stride <<= 1) {
    const float sign = (lane & stride) ? -1.0f : 1.0f;
    UNROLL
    for (ushort index = 0; index < VALUES_PER_THREAD; ++index) {
      values[index] = fma(values[index], sign, simd_shuffle_xor(values[index], stride));
    }
  }
}

static void rotate_simd_block(thread float* values, ushort lane) {
  walsh_hadamard_butterfly<VALUES_PER_THREAD>(values);
  hadamard_across_simd_lanes<ROTATION_BLOCK / VALUES_PER_THREAD>(values, lane);
}

static float flip_sign(float value, uint bits, ushort index) {
  return as_type<float>(as_type<uint>(value) ^ ((bits << (31 - index)) & 0x80000000u));
}

static float quantization_peak(
    float peak,
    float normalization,
    ushort lane,
    ushort simdgroup,
    threadgroup float* partials
) {
  const float local = simd_max(peak);
  if (lane == 0) {
    partials[simdgroup] = local;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return max(simd_max(lane < THREADS / SIMD_WIDTH ? partials[lane] : 0.0f) * normalization, QUANT_PEAK_FLOOR);
}

static float values_peak(const thread float* values) {
  float peak = 0.0f;
  UNROLL
  for (ushort index = 0; index < VALUES_PER_THREAD; ++index) {
    peak = max(peak, fabs(values[index]));
  }
  return peak;
}

template <ushort N>
static vec<uint, N> quantized_bits(vec<float, N> values, float inverse) {
  using Float = vec<float, N>;
  return as_type<vec<uint, N>>(clamp(
      fma(values, Float(inverse), Float(INT8_ROUNDING_BIAS)),
      Float(INT8_ROUNDING_BIAS - INT8_SYMMETRIC_MAX),
      Float(INT8_ROUNDING_BIAS + INT8_SYMMETRIC_MAX)
  ));
}

static void store_codes(device char* destination, const thread float* values, float inverse) {
  UNROLL
  for (ushort index = 0; index < VALUES_PER_THREAD; index += 4) {
    const uint4 bits =
        quantized_bits<4>(float4(values[index], values[index + 1], values[index + 2], values[index + 3]), inverse);
    uint packed = bits.w << 24;
    packed = insert_bits(packed, bits.z, 16, 8);
    packed = insert_bits(packed, bits.y, 8, 8);
    packed = insert_bits(packed, bits.x, 0, 8);
    *reinterpret_cast<device uint*>(destination + index) = packed;
  }
}

struct QuantizedRow {
  device char* codes;
  device half* scale;
};

static void store_scale(device half* scale, uint thread_id, float peak) {
  if (thread_id == 0) {
    *scale = half(peak / INT8_SYMMETRIC_MAX * INT8_DEQUANT_MULTIPLIER);
  }
}

struct ActivationRow {
  const device bfloat* activations;
  const device float* signs;

  void load(thread float* values, uint column, ushort) const {
    UNROLL
    for (ushort index = 0; index < VALUES_PER_THREAD; ++index) {
      values[index] = float(activations[column + index]) * signs[column + index];
    }
  }

  void sign_output(thread float*, uint) const {}
};

template <typename Sign>
struct W4Row {
  const device uchar* codes;
  const device bfloat* scales;
  const device uchar* zero_points;
  uint scale_stride;
  uint row;
  const device Sign* input_signs;
  const device Sign* output_signs;

  void load(thread float* values, uint column, ushort lane) const {
    const uint group = column / W4_GROUP_SIZE;
    const float scale = float(scales[ulong(group) * scale_stride + row]);
    const uchar zero_pair = zero_points[ulong(group) * (scale_stride / 2) + row / 2];
    const float zero_point = float((zero_pair >> ((row & 1) * W4_CODE_BITS)) & W4_CODE_MASK);
    const uint2 packed = *reinterpret_cast<const device uint2*>(codes + column / W4_CODES_PER_BYTE);
    UNROLL
    for (ushort index = 0; index < VALUES_PER_THREAD; ++index) {
      const uint word = index < W4_CODES_PER_UINT ? packed.x : packed.y;
      values[index] = float((word >> ((index % W4_CODES_PER_UINT) * W4_CODE_BITS)) & W4_CODE_MASK);
    }
    walsh_hadamard_butterfly<VALUES_PER_THREAD>(values);
    hadamard_across_simd_lanes<W4_GROUP_LANES>(values, lane);
    values[0] -= (lane & (W4_GROUP_LANES - 1)) ? 0.0f : float(W4_GROUP_SIZE) * zero_point;
    const float group_dequant_scale = scale * rsqrt(float(W4_GROUP_SIZE));
    if constexpr (metal::is_same_v<Sign, float>) {
      UNROLL
      for (ushort index = 0; index < VALUES_PER_THREAD; index += 4) {
        const float4 factors =
            *reinterpret_cast<const device float4*>(input_signs + column + index) * group_dequant_scale;
        values[index] *= factors.x;
        values[index + 1] *= factors.y;
        values[index + 2] *= factors.z;
        values[index + 3] *= factors.w;
      }
    } else {
      const uint bits = input_signs[column / VALUES_PER_THREAD];
      UNROLL
      for (ushort index = 0; index < VALUES_PER_THREAD; ++index) {
        values[index] = flip_sign(values[index], bits, index) * group_dequant_scale;
      }
    }
  }

  void sign_output(thread float* values, uint column) const {
    if constexpr (metal::is_same_v<Sign, ushort>) {
      const uint bits = output_signs[column / VALUES_PER_THREAD];
      UNROLL
      for (ushort index = 0; index < VALUES_PER_THREAD; ++index) {
        values[index] = flip_sign(values[index], bits, index);
      }
    }
  }
};

template <ushort SLOTS, typename Input>
static void quantize_row(
    Input input,
    QuantizedRow output,
    uint width,
    uint thread_id,
    ushort lane,
    ushort simdgroup,
    threadgroup float* partials
) {
  const uint first_column = thread_id * VALUES_PER_THREAD;
  float values[SLOTS][VALUES_PER_THREAD];
  float peak = 0.0f;
  UNROLL
  for (ushort slot = 0; slot < SLOTS; ++slot) {
    const uint column = first_column + slot * COLUMN_CHUNK_WIDTH;
    if (column < width) {
      input.load(values[slot], column, lane);
      rotate_simd_block(values[slot], lane);
      input.sign_output(values[slot], column);
      peak = max(peak, values_peak(values[slot]));
    }
  }
  const float normalization = rsqrt(float(ROTATION_BLOCK));
  peak = quantization_peak(peak, normalization, lane, simdgroup, partials);
  const float inverse = INT8_SYMMETRIC_MAX * normalization / peak;
  UNROLL
  for (ushort slot = 0; slot < SLOTS; ++slot) {
    const uint column = first_column + slot * COLUMN_CHUNK_WIDTH;
    if (column < width) {
      store_codes(output.codes + column, values[slot], inverse);
    }
  }
  store_scale(output.scale, thread_id, peak);
}

template <ushort SLOTS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void pack_activations(
    const device bfloat* input [[buffer(0)]],
    const device float* signs [[buffer(1)]],
    device char* codes [[buffer(2)]],
    device half* token_scales [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint thread_id [[thread_position_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]
) {
  threadgroup float partials[SIMD_WIDTH];
  const ulong offset = ulong(token) * width;
  const ActivationRow source{input + offset, signs};
  const QuantizedRow output{codes + offset, token_scales + token};
  quantize_row<SLOTS>(source, output, width, thread_id, lane, simdgroup, partials);
}

#define NAMED_VARIANT(KERNEL, SLOTS, NAME) template [[host_name(NAME)]] kernel decltype(KERNEL<SLOTS>) KERNEL<SLOTS>
#define VARIANT(KERNEL, SLOTS) NAMED_VARIANT(KERNEL, SLOTS, #KERNEL "_" #SLOTS)
NAMED_VARIANT(pack_activations, 1, "pack_activations_blocks_1");
NAMED_VARIANT(pack_activations, 2, "pack_activations_blocks_2");

static float orthonormal_simdgroup_hadamard(ushort lane, float value) {
  UNROLL
  for (ushort stride = 1; stride < SIMD_WIDTH; stride <<= 1) {
    const float partner = simd_shuffle_xor(value, stride);
    value = (lane & stride) ? partner - value : partner + value;
  }
  return value * rsqrt(float(SIMD_WIDTH));
}

struct TransposeArguments {
  uint tokens;
  uint row_stride;
  uint width;
};

[[kernel, max_total_threads_per_threadgroup(THREADS)]] void transpose_codes(
    const device char* token_major_codes [[buffer(0)]],
    device char* channel_major_codes [[buffer(1)]],
    constant TransposeArguments& arguments [[buffer(2)]],
    uint2 tile_index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]
) {
  // The extra column avoids bank conflicts when loading across rows.
  threadgroup ushort tile[TILE_WIDTH][TILE_WIDTH + 1];
  const uint first_channel = tile_index.x * TILE_WIDTH;
  const uint first_token = tile_index.y * TILE_WIDTH;
  for (uint token = simdgroup; token < TILE_WIDTH && first_token + token < arguments.tokens;
       token += THREADS / SIMD_WIDTH) {
    tile[lane][token] = uchar(token_major_codes[ulong(first_token + token) * arguments.width + first_channel + lane]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (first_token + lane < arguments.tokens) {
    for (uint channel = simdgroup; channel < TILE_WIDTH; channel += THREADS / SIMD_WIDTH) {
      channel_major_codes[ulong(first_channel + channel) * arguments.row_stride + first_token + lane] =
          char(tile[channel][lane]);
    }
  }
}

struct UnpackArguments {
  uint channels;
  uint tokens;
  uint row_stride;
  uint scale_row;
};

[[kernel, max_total_threads_per_threadgroup(THREADS)]] void unpack_activations(
    const device half* channel_major_activations [[buffer(0)]],
    const device half* token_scales [[buffer(1)]],
    const device float* signs [[buffer(2)]],
    device bfloat* output [[buffer(3)]],
    constant UnpackArguments& arguments [[buffer(4)]],
    uint2 tile_index [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]
) {
  threadgroup float tile[TILE_WIDTH][TILE_WIDTH + 1];
  const uint first_channel = tile_index.x * TILE_WIDTH;
  const uint first_token = tile_index.y * TILE_WIDTH;
  if (first_token + lane < arguments.tokens) {
    for (uint channel = simdgroup; channel < TILE_WIDTH; channel += THREADS / SIMD_WIDTH) {
      tile[channel][lane] =
          float(channel_major_activations[ulong(first_channel + channel) * arguments.row_stride + first_token + lane]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sign = signs[first_channel + lane];
  for (uint token = simdgroup; token < TILE_WIDTH && first_token + token < arguments.tokens;
       token += THREADS / SIMD_WIDTH) {
    const uint global_token = first_token + token;
    float scale = float(token_scales[global_token]);
    if (arguments.scale_row) {
      scale *= float(channel_major_activations[ulong(arguments.channels) * arguments.row_stride + global_token]);
    }
    const float value = orthonormal_simdgroup_hadamard(lane, tile[lane][token] * scale) * sign;
    output[ulong(global_token) * arguments.channels + first_channel + lane] = bfloat(value);
  }
}

struct GateSignsArguments {
  uint rows;
  uint row_stride;
};

[[kernel, max_total_threads_per_threadgroup(THREADS)]] void stage_gate_signs(
    const device float* signs [[buffer(0)]],
    device half* surface [[buffer(1)]],
    constant GateSignsArguments& arguments [[buffer(2)]],
    uint block [[threadgroup_position_in_grid]],
    uint thread_id [[thread_position_in_threadgroup]]
) {
  const uint row = block * THREADS + thread_id;
  if (row < arguments.rows) {
    surface[ulong(row) * arguments.row_stride] = half(0.5f * signs[row]);
  }
}

struct WeightArguments {
  uint source_row_offset;
  uint scale_stride;
  uint staged_row_stride;
  uint row_scale_stride;
  uint width;
};

template <ushort SLOTS, typename Sign>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void stage_weight_rows(
    const device uchar* weight_codes [[buffer(0)]],
    const device bfloat* weight_scales [[buffer(1)]],
    const device uchar* zero_points [[buffer(2)]],
    const device Sign* input_signs [[buffer(3)]],
    const device Sign* output_signs [[buffer(4)]],
    device char* staged [[buffer(5)]],
    device half* row_scales [[buffer(6)]],
    constant WeightArguments& arguments [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_id [[thread_position_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]
) {
  threadgroup float partials[SIMD_WIDTH];
  const uint source_row = row + arguments.source_row_offset;
  const uint width = arguments.width;
  const W4Row<Sign> source{
      weight_codes + ulong(source_row) * (width / W4_CODES_PER_BYTE),
      weight_scales,
      zero_points,
      arguments.scale_stride,
      source_row,
      input_signs,
      output_signs
  };
  const QuantizedRow output{
      staged + ulong(row) * arguments.staged_row_stride,
      row_scales + ulong(row) * arguments.row_scale_stride
  };
  quantize_row<SLOTS>(source, output, width, thread_id, lane, simdgroup, partials);
}

#define WEIGHT_VARIANT(SLOTS, SIGN, NAME)                                                                              \
  template [[host_name(NAME)]] kernel decltype(stage_weight_rows<SLOTS, SIGN>) stage_weight_rows<SLOTS, SIGN>
WEIGHT_VARIANT(1, float, "stage_up_rows_blocks_1");
WEIGHT_VARIANT(2, float, "stage_up_rows_blocks_2");
WEIGHT_VARIANT(1, ushort, "stage_down_rows_1");
WEIGHT_VARIANT(2, ushort, "stage_down_rows_2");
WEIGHT_VARIANT(3, ushort, "stage_down_rows_3");
WEIGHT_VARIANT(4, ushort, "stage_down_rows_4");
WEIGHT_VARIANT(5, ushort, "stage_down_rows_5");
