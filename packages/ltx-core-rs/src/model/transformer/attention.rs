//! Multi-head attention with Q/K RMSNorm, RoPE, and optional per-head gating.
//!
//! Port of `ltx_core/model/transformer/attention.py`.

use candle_core::{DType, Result, Tensor, D};
use candle_nn::{linear, Linear, Module, VarBuilder};

use super::rope::{apply_rotary_emb, LTXRopeType};
use crate::utils::rms_norm;

pub struct Attention {
    pub heads: usize,
    pub dim_head: usize,
    pub norm_eps: f64,
    pub rope_type: LTXRopeType,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_gate_logits: Option<Linear>,
    to_out: Linear,
}

impl Attention {
    pub fn load(
        query_dim: usize,
        context_dim: Option<usize>,
        heads: usize,
        dim_head: usize,
        norm_eps: f64,
        rope_type: LTXRopeType,
        apply_gated_attention: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner_dim = dim_head * heads;
        let ctx_dim = context_dim.unwrap_or(query_dim);

        let q_norm_weight = vb.pp("q_norm").get(inner_dim, "weight")?;
        let k_norm_weight = vb.pp("k_norm").get(inner_dim, "weight")?;
        let to_q = linear(query_dim, inner_dim, vb.pp("to_q"))?;
        let to_k = linear(ctx_dim, inner_dim, vb.pp("to_k"))?;
        let to_v = linear(ctx_dim, inner_dim, vb.pp("to_v"))?;
        let to_gate_logits = if apply_gated_attention {
            Some(linear(query_dim, heads, vb.pp("to_gate_logits"))?)
        } else {
            None
        };
        let to_out = linear(inner_dim, query_dim, vb.pp("to_out").pp("0"))?;

        Ok(Self {
            heads,
            dim_head,
            norm_eps,
            rope_type,
            q_norm_weight,
            k_norm_weight,
            to_q,
            to_k,
            to_v,
            to_gate_logits,
            to_out,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        mask: Option<&Tensor>,
        pe: Option<&(Tensor, Tensor)>,
        k_pe: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let ctx = context.unwrap_or(x);
        let (b, t_q, _) = x.dims3()?;
        let t_k = ctx.dim(1)?;

        let mut q = self.to_q.forward(x)?;
        let mut k = self.to_k.forward(ctx)?;
        let v = self.to_v.forward(ctx)?;

        q = rms_norm(&q, Some(&self.q_norm_weight), self.norm_eps)?;
        k = rms_norm(&k, Some(&self.k_norm_weight), self.norm_eps)?;

        if let Some((cos_f, sin_f)) = pe {
            q = apply_rotary_emb(&q, cos_f, sin_f, self.rope_type)?;
        }
        let effective_k_pe = k_pe.or(pe);
        if let Some((cos_f, sin_f)) = effective_k_pe {
            k = apply_rotary_emb(&k, cos_f, sin_f, self.rope_type)?;
        }

        // Reshape to (B, H, T, D)
        let q = q
            .reshape((b, t_q, self.heads, self.dim_head))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b, t_k, self.heads, self.dim_head))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b, t_k, self.heads, self.dim_head))?
            .transpose(1, 2)?
            .contiguous()?;

        let scale = 1.0 / (self.dim_head as f64).sqrt();
        let orig_dtype = q.dtype();
        let mut scores = (q.to_dtype(DType::F32)?.matmul(&k.to_dtype(DType::F32)?.transpose(2, 3)?)? * scale)?;
        if let Some(m) = mask {
            scores = scores.broadcast_add(&m.to_dtype(DType::F32)?)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(orig_dtype)?;
        let mut out = probs.matmul(&v)?;

        // (B, H, T_q, D) -> (B, T_q, H, D)
        out = out.transpose(1, 2)?.contiguous()?;

        if let Some(gate_proj) = &self.to_gate_logits {
            let gate_logits = gate_proj.forward(x)?; // (B, T_q, H)
            let gates = (candle_nn::ops::sigmoid(&gate_logits)? * 2.0)?.unsqueeze(D::Minus1)?;
            out = out.broadcast_mul(&gates)?;
        }

        let out = out.reshape((b, t_q, self.heads * self.dim_head))?;
        self.to_out.forward(&out)
    }
}
