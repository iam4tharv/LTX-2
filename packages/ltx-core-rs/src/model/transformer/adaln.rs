//! AdaLayerNormSingle, sinusoidal timestep embeddings, and text projection.
//!
//! Port of `ltx_core/model/transformer/adaln.py`, `timestep_embedding.py`, and `text_projection.py`.

use candle_core::{DType, Result, Tensor, D};
use candle_nn::{linear, linear_no_bias, Linear, Module, VarBuilder};

pub const ADALN_NUM_BASE_PARAMS: usize = 6;
pub const ADALN_NUM_CROSS_ATTN_PARAMS: usize = 3;

pub fn adaln_embedding_coefficient(cross_attention_adaln: bool) -> usize {
    ADALN_NUM_BASE_PARAMS
        + if cross_attention_adaln {
            ADALN_NUM_CROSS_ATTN_PARAMS
        } else {
            0
        }
}

/// Sinusoidal timestep embedding matching `diffusers` `get_timestep_embedding`.
pub fn get_timestep_embedding(
    timesteps: &Tensor,
    embedding_dim: usize,
    max_period: f64,
) -> Result<Tensor> {
    let half_dim = embedding_dim / 2;
    let exponent: Vec<f32> = (0..half_dim)
        .map(|i| (-(max_period.ln()) * (i as f64) / (half_dim as f64)).exp() as f32)
        .collect();
    let freqs = Tensor::from_vec(exponent, (1, half_dim), timesteps.device())?;
    let args = timesteps
        .to_dtype(DType::F32)?
        .unsqueeze(D::Minus1)?
        .broadcast_mul(&freqs)?;
    let cos = args.cos()?;
    let sin = args.sin()?;
    let emb = Tensor::cat(&[&cos, &sin], D::Minus1)?;
    if embedding_dim % 2 == 1 {
        let zeros = Tensor::zeros((timesteps.dim(0)?, 1), DType::F32, timesteps.device())?;
        Tensor::cat(&[&emb, &zeros], D::Minus1)
    } else {
        Ok(emb)
    }
}

pub struct TimestepEmbedding {
    linear_1: Linear,
    linear_2: Linear,
}

impl TimestepEmbedding {
    pub fn load(in_channels: usize, time_embed_dim: usize, vb: VarBuilder) -> Result<Self> {
        let linear_1 = linear(in_channels, time_embed_dim, vb.pp("linear_1"))?;
        let linear_2 = linear(time_embed_dim, time_embed_dim, vb.pp("linear_2"))?;
        Ok(Self { linear_1, linear_2 })
    }

    pub fn forward(&self, sample: &Tensor) -> Result<Tensor> {
        let x = self.linear_1.forward(sample)?;
        let x = candle_nn::ops::silu(&x)?;
        self.linear_2.forward(&x)
    }
}

pub struct PixArtAlphaCombinedTimestepSizeEmbeddings {
    timestep_embedder: TimestepEmbedding,
    outdim: usize,
}

impl PixArtAlphaCombinedTimestepSizeEmbeddings {
    pub fn load(embedding_dim: usize, vb: VarBuilder) -> Result<Self> {
        let timestep_embedder =
            TimestepEmbedding::load(256, embedding_dim, vb.pp("timestep_embedder"))?;
        Ok(Self {
            timestep_embedder,
            outdim: embedding_dim,
        })
    }

    pub fn forward(&self, timestep: &Tensor, hidden_dtype: DType) -> Result<Tensor> {
        let timesteps_proj = get_timestep_embedding(timestep, 256, 10000.0)?;
        let _ = self.outdim;
        self.timestep_embedder
            .forward(&timesteps_proj.to_dtype(hidden_dtype)?)
    }
}

pub struct AdaLayerNormSingle {
    emb: PixArtAlphaCombinedTimestepSizeEmbeddings,
    linear: Linear,
}

impl AdaLayerNormSingle {
    pub fn load(
        embedding_dim: usize,
        embedding_coefficient: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let emb = PixArtAlphaCombinedTimestepSizeEmbeddings::load(embedding_dim, vb.pp("emb"))?;
        let linear = linear(
            embedding_dim,
            embedding_coefficient * embedding_dim,
            vb.pp("linear"),
        )?;
        Ok(Self { emb, linear })
    }

    pub fn forward(&self, timestep: &Tensor, hidden_dtype: DType) -> Result<(Tensor, Tensor)> {
        let embedded_timestep = self.emb.forward(timestep, hidden_dtype)?;
        let mod_out = self
            .linear
            .forward(&candle_nn::ops::silu(&embedded_timestep)?)?;
        Ok((mod_out, embedded_timestep))
    }
}

pub struct PixArtAlphaTextProjection {
    linear_1: Linear,
    linear_2: Linear,
}

impl PixArtAlphaTextProjection {
    pub fn load(
        in_features: usize,
        hidden_size: usize,
        out_features: usize,
        bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let (linear_1, linear_2) = if bias {
            (
                linear(in_features, hidden_size, vb.pp("linear_1"))?,
                linear(hidden_size, out_features, vb.pp("linear_2"))?,
            )
        } else {
            (
                linear_no_bias(in_features, hidden_size, vb.pp("linear_1"))?,
                linear_no_bias(hidden_size, out_features, vb.pp("linear_2"))?,
            )
        };
        Ok(Self { linear_1, linear_2 })
    }

    pub fn forward(&self, caption: &Tensor) -> Result<Tensor> {
        let x = self.linear_1.forward(caption)?;
        let x = x.gelu()?;
        self.linear_2.forward(&x)
    }
}
