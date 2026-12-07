//! Deterministic signs and Hadamard matrices used to build W8A8 ANE graphs.

const SEED: u64 = 0x5eed_a11e_2026_1103;

pub fn random_signs(count: usize, salt: u64) -> Vec<f32> {
    let mut state = SEED ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state & 1 == 0 { 1.0 } else { -1.0 }
        })
        .collect()
}

/// Rows of the orthonormal signed Hadamard matrix `D H_block`, in grouped-convolution order.
pub fn signed_hadamard_blocks(signs: &[f32], block: usize) -> Vec<f32> {
    let norm = 1.0 / (block as f32).sqrt();
    let mut out = Vec::with_capacity(signs.len() * block);
    for (channel, sign) in signs.iter().enumerate() {
        let row = channel % block;
        for column in 0..block {
            let hadamard = if (row & column).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            out.push(sign * hadamard * norm);
        }
    }
    out
}

pub fn intermediate_signs(intermediate: usize) -> Vec<f32> {
    random_signs(intermediate, 2)
}
