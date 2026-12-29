//! Rotary Positional Embeddings (3D video / 1D audio, split & interleaved).
//!
//! Port of `ltx_core/model/transformer/rope.py`.

use candle_core::{DType, Device, Result, Tensor, D};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LTXRopeType {
    Interleaved,
    Split,
}

/// Generate frequency grid `[inner_dim / (2 * max_pos_count)]` in `f32`.
pub fn generate_freq_grid(
    theta: f64,
    max_pos_count: usize,
    inner_dim: usize,
    device: &Device,
) -> Result<Tensor> {
    let n_elem = 2 * max_pos_count;
    let count = inner_dim / n_elem;
    let mut vals = Vec::with_capacity(count);
    for i in 0..count {
        let frac = if count <= 1 {
            0.0
        } else {
            i as f64 / (count - 1) as f64
        };
        let freq = theta.powf(frac) * (std::f64::consts::FRAC_PI_2);
        vals.push(freq as f32);
    }
    Tensor::from_vec(vals, count, device)
}

/// Precompute `(cos_freqs, sin_freqs)` for positions `(B, D_pos, T)`.
pub fn precompute_freqs_cis(
    indices_grid: &Tensor,
    dim: usize,
    out_dtype: DType,
    theta: f64,
    max_pos: &[usize],
    num_attention_heads: usize,
    rope_type: LTXRopeType,
) -> Result<(Tensor, Tensor)> {
    let (_, pos_dims, seq_len) = (
        indices_grid.dim(0)?,
        indices_grid.dim(1)?,
        indices_grid.dim(2)?,
    );
    let device = indices_grid.device();
    let indices = generate_freq_grid(theta, pos_dims, dim, device)?;
    let n_elem = 2 * pos_dims;
    let freq_count = dim / n_elem;

    // Fractional positions: indices_grid / max_pos[i] * 2 - 1 -> (B, T, pos_dims)
    let mut max_pos_vec = Vec::with_capacity(pos_dims);
    for i in 0..pos_dims {
        max_pos_vec.push(max_pos[i] as f32);
    }
    let max_pos_t = Tensor::from_vec(max_pos_vec, (1, pos_dims, 1), device)?;
    let grid_f32 = indices_grid.to_dtype(DType::F32)?;
    let fractional = ((grid_f32.broadcast_div(&max_pos_t)? * 2.0)? - 1.0)?; // (B, pos_dims, T)
    let fractional = fractional.transpose(1, 2)?; // (B, T, pos_dims)

    // freqs: (B, T, pos_dims, freq_count) -> (B, T, pos_dims * freq_count)
    let freqs = fractional
        .unsqueeze(D::Minus1)?
        .broadcast_mul(&indices.reshape((1, 1, 1, freq_count))?)?
        .flatten_from(2)?;

    let cos_f = freqs.cos()?;
    let sin_f = freqs.sin()?;

    let pad_size = dim / 2 - pos_dims * freq_count;
    let (cos_f, sin_f) = match rope_type {
        LTXRopeType::Interleaved => {
            // repeat_interleave(2) along last dim
            let b = cos_f.dim(0)?;
            let c = cos_f.dim(2)?;
            let cos2 = cos_f
                .unsqueeze(D::Minus1)?
                .repeat((1, 1, 1, 2))?
                .reshape((b, seq_len, c * 2))?;
            let sin2 = sin_f
                .unsqueeze(D::Minus1)?
                .repeat((1, 1, 1, 2))?
                .reshape((b, seq_len, c * 2))?;
            if pad_size > 0 {
                let ones = Tensor::ones((b, seq_len, pad_size * 2), DType::F32, device)?;
                let zeros = Tensor::zeros((b, seq_len, pad_size * 2), DType::F32, device)?;
                (
                    Tensor::cat(&[&ones, &cos2], D::Minus1)?,
                    Tensor::cat(&[&zeros, &sin2], D::Minus1)?,
                )
            } else {
                (cos2, sin2)
            }
        }
        LTXRopeType::Split => {
            let b = cos_f.dim(0)?;
            let (cos_p, sin_p) = if pad_size > 0 {
                let ones = Tensor::ones((b, seq_len, pad_size), DType::F32, device)?;
                let zeros = Tensor::zeros((b, seq_len, pad_size), DType::F32, device)?;
                (
                    Tensor::cat(&[&ones, &cos_f], D::Minus1)?,
                    Tensor::cat(&[&zeros, &sin_f], D::Minus1)?,
                )
            } else {
                (cos_f, sin_f)
            };
            let head_dim = dim / num_attention_heads;
            // (B, T, H, head_dim/2) -> (B, H, T, head_dim/2)
            let cos_h = cos_p
                .reshape((b, seq_len, num_attention_heads, head_dim / 2))?
                .transpose(1, 2)?
                .contiguous()?;
            let sin_h = sin_p
                .reshape((b, seq_len, num_attention_heads, head_dim / 2))?
                .transpose(1, 2)?
                .contiguous()?;
            (cos_h, sin_h)
        }
    };

    Ok((cos_f.to_dtype(out_dtype)?, sin_f.to_dtype(out_dtype)?))
}

/// Apply rotary embeddings to `input_tensor`.
/// For `Split`: `input_tensor` is `(B, T, inner_dim)` or `(B, H, T, head_dim)` and `cos/sin` are `(B, H, T, head_dim/2)`.
/// For `Interleaved`: `input_tensor` is `(B, T, inner_dim)` and `cos/sin` are `(B, T, inner_dim)`.
pub fn apply_rotary_emb(
    input_tensor: &Tensor,
    cos_freqs: &Tensor,
    sin_freqs: &Tensor,
    rope_type: LTXRopeType,
) -> Result<Tensor> {
    match rope_type {
        LTXRopeType::Interleaved => {
            let mut dims = input_tensor.dims().to_vec();
            let last = *dims.last().unwrap();
            dims.pop();
            dims.push(last / 2);
            dims.push(2);
            let dup = input_tensor.reshape(dims.as_slice())?;
            let t1 = dup.narrow(D::Minus1, 0, 1)?;
            let t2 = dup.narrow(D::Minus1, 1, 1)?;
            let neg_t2 = t2.neg()?;
            let rot = Tensor::cat(&[&neg_t2, &t1], D::Minus1)?.reshape(input_tensor.shape())?;
            input_tensor.broadcast_mul(cos_freqs)? + rot.broadcast_mul(sin_freqs)?
        }
        LTXRopeType::Split => {
            let needs_reshape = input_tensor.rank() != 4 && cos_freqs.rank() == 4;
            let (b_in, t_in) = (input_tensor.dim(0)?, input_tensor.dim(1)?);
            let h = cos_freqs.dim(1)?;
            let x = if needs_reshape {
                let inner = input_tensor.dim(D::Minus1)?;
                input_tensor
                    .reshape((b_in, t_in, h, inner / h))?
                    .transpose(1, 2)?
                    .contiguous()?
            } else {
                input_tensor.clone()
            };

            let (b, nh, t, hd) = x.dims4()?;
            let split = x.reshape((b, nh, t, 2, hd / 2))?;
            let first = split.narrow(3, 0, 1)?.squeeze(3)?;
            let second = split.narrow(3, 1, 1)?.squeeze(3)?;

            let out_first = (first.broadcast_mul(cos_freqs)? - second.broadcast_mul(sin_freqs)?)?;
            let out_second = (second.broadcast_mul(cos_freqs)? + first.broadcast_mul(sin_freqs)?)?;
            let out = Tensor::cat(&[&out_first, &out_second], D::Minus1)?;

            if needs_reshape {
                out.transpose(1, 2)?.contiguous()?.reshape((b_in, t_in, nh * hd))
            } else {
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_rope_preserves_norm() {
        let dev = Device::Cpu;
        let b = 1;
        let t = 4;
        let h = 2;
        let hd = 16;
        let dim = h * hd;
        // [B, 3, T]
        let grid = Tensor::arange(0f32, 12.0, &dev)
            .unwrap()
            .reshape((b, 3, t))
            .unwrap();
        let (cos_f, sin_f) = precompute_freqs_cis(
            &grid,
            dim,
            DType::F32,
            10000.0,
            &[20, 64, 64],
            h,
            LTXRopeType::Split,
        )
        .unwrap();
        let x = Tensor::ones((b, t, dim), DType::F32, &dev).unwrap();
        let y = apply_rotary_emb(&x, &cos_f, &sin_f, LTXRopeType::Split).unwrap();
        let norm_x: f32 = x.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        let norm_y: f32 = y.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        assert!((norm_x - norm_y).abs() < 1e-4);
    }
}
