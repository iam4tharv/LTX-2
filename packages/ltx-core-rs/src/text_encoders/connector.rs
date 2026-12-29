//! Gemma Embeddings1DConnector (1D transformer + learnable registers).
//!
//! Port of `ltx_core/text_encoders/gemma/embeddings_connector.py`.

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use crate::model::transformer::attention::Attention;
use crate::model::transformer::feed_forward::FeedForward;
use crate::model::transformer::rope::{precompute_freqs_cis, LTXRopeType};
use crate::utils::rms_norm;

pub struct BasicTransformerBlock1D {
    attn1: Attention,
    ff: FeedForward,
    norm_eps: f64,
}

impl BasicTransformerBlock1D {
    pub fn load(
        dim: usize,
        heads: usize,
        dim_head: usize,
        rope_type: LTXRopeType,
        apply_gated_attention: bool,
        ff_bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            attn1: Attention::load(
                dim,
                None,
                heads,
                dim_head,
                1e-6,
                rope_type,
                apply_gated_attention,
                vb.pp("attn1"),
            )?,
            ff: FeedForward::load(dim, dim, 4, ff_bias, vb.pp("ff"))?,
            norm_eps: 1e-6,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
        pe: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let norm_h = rms_norm(hidden_states, None, self.norm_eps)?;
        let attn = self.attn1.forward(&norm_h, None, attention_mask, pe, None)?;
        let h = (hidden_states + attn)?;
        let norm_h2 = rms_norm(&h, None, self.norm_eps)?;
        let ff_out = self.ff.forward(&norm_h2)?;
        h + ff_out
    }
}

pub struct Embeddings1DConnector {
    transformer_1d_blocks: Vec<BasicTransformerBlock1D>,
    learnable_registers: Option<Tensor>,
    num_attention_heads: usize,
    attention_head_dim: usize,
    positional_embedding_theta: f64,
    positional_embedding_max_pos: Vec<usize>,
    rope_type: LTXRopeType,
}

impl Embeddings1DConnector {
    pub fn load(
        num_attention_heads: usize,
        attention_head_dim: usize,
        num_layers: usize,
        num_learnable_registers: Option<usize>,
        rope_type: LTXRopeType,
        vb: VarBuilder,
    ) -> Result<Self> {
        let dim = num_attention_heads * attention_head_dim;
        let mut blocks = Vec::with_capacity(num_layers);
        let blk_vb = vb.pp("transformer_1d_blocks");
        for i in 0..num_layers {
            blocks.push(BasicTransformerBlock1D::load(
                dim,
                num_attention_heads,
                attention_head_dim,
                rope_type,
                false,
                true,
                blk_vb.pp(i),
            )?);
        }
        let learnable_registers = if let Some(n_reg) = num_learnable_registers {
            Some(vb.get((n_reg, dim), "learnable_registers")?)
        } else {
            None
        };
        Ok(Self {
            transformer_1d_blocks: blocks,
            learnable_registers,
            num_attention_heads,
            attention_head_dim,
            positional_embedding_theta: 10000.0,
            positional_embedding_max_pos: vec![4096],
            rope_type,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, seq_len, _) = hidden_states.dims3()?;
        let _ = &self.learnable_registers;
        let indices: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
        let grid = Tensor::from_vec(indices, (1, 1, seq_len), hidden_states.device())?
            .repeat((b, 1, 1))?;
        let dim = self.num_attention_heads * self.attention_head_dim;
        let pe = precompute_freqs_cis(
            &grid,
            dim,
            hidden_states.dtype(),
            self.positional_embedding_theta,
            &self.positional_embedding_max_pos,
            self.num_attention_heads,
            self.rope_type,
        )?;

        let mut x = hidden_states.clone();
        for blk in &self.transformer_1d_blocks {
            x = blk.forward(&x, attention_mask, Some(&pe))?;
        }
        rms_norm(&x, None, 1e-6)
    }
}
