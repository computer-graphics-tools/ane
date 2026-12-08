use super::{kernels::W4, rotations::random_signs};

pub struct RhtW4<'a> {
    pub w4: W4,
    pub input_signs: &'a [i32],
    pub output_signs: &'a [i32],
}

pub fn pack_signs(hidden_width: usize) -> Vec<f32> {
    random_signs(hidden_width, 1)
}

pub fn sign_bits(signs: &[f32]) -> Vec<u16> {
    signs
        .chunks(16)
        .map(|group| {
            group.iter().enumerate().fold(0, |bits, (index, sign)| {
                bits | (u16::from(*sign < 0.0) << index)
            })
        })
        .collect()
}

pub struct LayerSigns {
    pub pre_signs: Vec<f32>,
    pub output: Vec<f32>,
    pub gate: Vec<f32>,
    pub pre_sign_bits: Vec<u16>,
}

impl LayerSigns {
    pub fn new(up: &RhtW4, down: Option<&RhtW4>) -> Self {
        let to_f32 = |signs: &[i32]| -> Vec<f32> { signs.iter().map(|sign| *sign as f32).collect() };
        let mut signs = Self {
            pre_signs: up
                .input_signs
                .iter()
                .zip(pack_signs(up.input_signs.len()))
                .map(|(sign, pack)| *sign as f32 * pack)
                .collect(),
            output: to_f32(down.unwrap_or(up).output_signs),
            gate: Vec::new(),
            pre_sign_bits: Vec::new(),
        };
        if let Some(down) = down {
            let (value, gate) = up.output_signs.split_at(down.input_signs.len());
            let pre_signs: Vec<f32> = down
                .input_signs
                .iter()
                .zip(value)
                .map(|(down, value)| (down * value) as f32)
                .collect();
            signs.gate = to_f32(gate);
            signs.pre_sign_bits = sign_bits(&pre_signs);
        }
        signs
    }
}
