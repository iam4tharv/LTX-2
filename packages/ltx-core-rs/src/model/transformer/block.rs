//! Bidirectional Audio-Video Transformer Block.
//!
//! Port of `ltx_core/model/transformer/transformer.py`.

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::adaln::adaln_embedding_coefficient;
use super::attention::Attention;
use super::feed_forward::FeedForward;
use super::rope::LTXRopeType;
use crate::utils::rms_norm;

#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub dim: usize,
    pub heads: usize,
    pub d_head: usize,
    pub context_dim: usize,
    pub apply_gated_attention: bool,
    pub cross_attention_adaln: bool,
    pub ff_bias: bool,
}

pub struct ModalityInput<'a> {
    pub x: &'a Tensor,
    pub context: &'a Tensor,
    pub context_mask: Option<&'a Tensor>,
    pub timesteps: &'a Tensor,
    pub embedded_timestep: &'a Tensor,
    pub positional_embeddings: Option<&'a (Tensor, Tensor)>,
    pub cross_positional_embeddings: Option<&'a (Tensor, Tensor)>,
    pub cross_k_positional_embeddings: Option<&'a (Tensor, Tensor)>,
    pub prompt_timestep: Option<&'a Tensor>,
}

pub struct ModalityBlock {
    pub attn1: Attention,
    pub attn2: Attention,
    pub ff: FeedForward,
    pub scale_shift_table: Tensor,
    pub prompt_scale_shift_table: Option<Tensor>,
}

pub struct BasicAVTransformerBlock {
    pub video: Option<ModalityBlock>,
    pub audio: Option<ModalityBlock>,
    pub audio_to_video_attn: Option<Attention>,
    pub video_to_audio_attn: Option<Attention>,
    pub scale_shift_table_a2v_ca_audio: Option<Tensor>,
    pub scale_shift_table_a2v_ca_video: Option<Tensor>,
    pub cross_attention_adaln: bool,
    pub norm_eps: f64,
}

impl BasicAVTransformerBlock {
    pub fn load(
        video_cfg: Option<&TransformerConfig>,
        audio_cfg: Option<&TransformerConfig>,
        rope_type: LTXRopeType,
        norm_eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let video = if let Some(v) = video_cfg {
            let sst_size = adaln_embedding_coefficient(v.cross_attention_adaln);
            Some(ModalityBlock {
                attn1: Attention::load(
                    v.dim,
                    None,
                    v.heads,
                    v.d_head,
                    norm_eps,
                    rope_type,
                    v.apply_gated_attention,
                    vb.pp("attn1"),
                )?,
                attn2: Attention::load(
                    v.dim,
                    Some(v.context_dim),
                    v.heads,
                    v.d_head,
                    norm_eps,
                    rope_type,
                    v.apply_gated_attention,
                    vb.pp("attn2"),
                )?,
                ff: FeedForward::load(v.dim, v.dim, 4, v.ff_bias, vb.pp("ff"))?,
                scale_shift_table: vb.get((sst_size, v.dim), "scale_shift_table")?,
                prompt_scale_shift_table: if v.cross_attention_adaln {
                    Some(vb.get((2, v.dim), "prompt_scale_shift_table")?)
                } else {
                    None
                },
            })
        } else {
            None
        };

        let audio = if let Some(a) = audio_cfg {
            let sst_size = adaln_embedding_coefficient(a.cross_attention_adaln);
            Some(ModalityBlock {
                attn1: Attention::load(
                    a.dim,
                    None,
                    a.heads,
                    a.d_head,
                    norm_eps,
                    rope_type,
                    a.apply_gated_attention,
                    vb.pp("audio_attn1"),
                )?,
                attn2: Attention::load(
                    a.dim,
                    Some(a.context_dim),
                    a.heads,
                    a.d_head,
                    norm_eps,
                    rope_type,
                    a.apply_gated_attention,
                    vb.pp("audio_attn2"),
                )?,
                ff: FeedForward::load(a.dim, a.dim, 4, a.ff_bias, vb.pp("audio_ff"))?,
                scale_shift_table: vb.get((sst_size, a.dim), "audio_scale_shift_table")?,
                prompt_scale_shift_table: if a.cross_attention_adaln {
                    Some(vb.get((2, a.dim), "audio_prompt_scale_shift_table")?)
                } else {
                    None
                },
            })
        } else {
            None
        };

        let (audio_to_video_attn, video_to_audio_attn, sst_a, sst_v) =
            if let (Some(v), Some(a)) = (video_cfg, audio_cfg) {
                (
                    Some(Attention::load(
                        v.dim,
                        Some(a.dim),
                        v.heads,
                        v.d_head,
                        norm_eps,
                        rope_type,
                        v.apply_gated_attention,
                        vb.pp("audio_to_video_attn"),
                    )?),
                    Some(Attention::load(
                        a.dim,
                        Some(v.dim),
                        a.heads,
                        a.d_head,
                        norm_eps,
                        rope_type,
                        a.apply_gated_attention,
                        vb.pp("video_to_audio_attn"),
                    )?),
                    Some(vb.get((5, a.dim), "scale_shift_table_a2v_ca_audio")?),
                    Some(vb.get((5, v.dim), "scale_shift_table_a2v_ca_video")?),
                )
            } else {
                (None, None, None, None)
            };

        let cross_attention_adaln = video_cfg.is_some_and(|v| v.cross_attention_adaln)
            || audio_cfg.is_some_and(|a| a.cross_attention_adaln);

        Ok(Self {
            video,
            audio,
            audio_to_video_attn,
            video_to_audio_attn,
            scale_shift_table_a2v_ca_audio: sst_a,
            scale_shift_table_a2v_ca_video: sst_v,
            cross_attention_adaln,
            norm_eps,
        })
    }

    fn ada_slice(
        table: &Tensor,
        batch_size: usize,
        modulation: &Tensor,
        start: usize,
        len: usize,
    ) -> Result<Vec<Tensor>> {
        let num_params = table.dim(0)?;
        let hidden = table.dim(1)?;
        let seq_tokens = if modulation.rank() == 3 {
            modulation.dim(1)?
        } else {
            1
        };
        let mod_reshaped = modulation
            .reshape((batch_size, seq_tokens, num_params, hidden))?
            .narrow(2, start, len)?;
        let tbl = table.narrow(0, start, len)?.reshape((1, 1, len, hidden))?;
        let combined = tbl.broadcast_add(&mod_reshaped)?;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(combined.narrow(2, i, 1)?.squeeze(2)?);
        }
        Ok(out)
    }

    fn apply_cross_attention(
        &self,
        block: &ModalityBlock,
        x: &Tensor,
        input: &ModalityInput<'_>,
        batch_size: usize,
    ) -> Result<Tensor> {
        if self.cross_attention_adaln {
            let ca = Self::ada_slice(&block.scale_shift_table, batch_size, input.timesteps, 6, 3)?;
            let (shift_q, scale_q, gate) = (&ca[0], &ca[1], &ca[2]);
            let norm_x = rms_norm(x, None, self.norm_eps)?;
            let q = (norm_x.broadcast_mul(&(scale_q + 1.0)?)? + shift_q)?;

            let mut kv = input.context.clone();
            if let (Some(p_tbl), Some(p_ts)) = (&block.prompt_scale_shift_table, input.prompt_timestep) {
                let p_vals = Self::ada_slice(p_tbl, batch_size, p_ts, 0, 2)?;
                let (shift_kv, scale_kv) = (&p_vals[0], &p_vals[1]);
                kv = (kv.broadcast_mul(&(scale_kv + 1.0)?)? + shift_kv)?;
            }
            let attn = block
                .attn2
                .forward(&q, Some(&kv), input.context_mask, None, None)?;
            x + attn.broadcast_mul(gate)?
        } else {
            let norm_x = rms_norm(x, None, self.norm_eps)?;
            let attn =
                block
                    .attn2
                    .forward(&norm_x, Some(input.context), input.context_mask, None, None)?;
            x + attn
        }
    }

    pub fn forward(
        &self,
        video_in: Option<&ModalityInput<'_>>,
        audio_in: Option<&ModalityInput<'_>>,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let mut vx_out = None;
        let mut ax_out = None;

        // 1. Self-attention + text cross-attention per modality
        if let (Some(v_blk), Some(v)) = (&self.video, video_in) {
            let b = v.x.dim(0)?;
            let vals = Self::ada_slice(&v_blk.scale_shift_table, b, v.timesteps, 0, 3)?;
            let norm_vx = rms_norm(v.x, None, self.norm_eps)?
                .broadcast_mul(&(&vals[1] + 1.0)?)?
                .broadcast_add(&vals[0])?;
            let attn = v_blk.attn1.forward(
                &norm_vx,
                None,
                None,
                v.positional_embeddings,
                None,
            )?;
            let mut vx = (v.x + attn.broadcast_mul(&vals[2])?)?;
            vx = self.apply_cross_attention(v_blk, &vx, v, b)?;
            vx_out = Some(vx);
        }

        if let (Some(a_blk), Some(a)) = (&self.audio, audio_in) {
            let b = a.x.dim(0)?;
            let vals = Self::ada_slice(&a_blk.scale_shift_table, b, a.timesteps, 0, 3)?;
            let norm_ax = rms_norm(a.x, None, self.norm_eps)?
                .broadcast_mul(&(&vals[1] + 1.0)?)?
                .broadcast_add(&vals[0])?;
            let attn = a_blk.attn1.forward(
                &norm_ax,
                None,
                None,
                a.positional_embeddings,
                None,
            )?;
            let mut ax = (a.x + attn.broadcast_mul(&vals[2])?)?;
            ax = self.apply_cross_attention(a_blk, &ax, a, b)?;
            ax_out = Some(ax);
        }

        // 2. Bidirectional Audio <-> Video cross-attention
        if let (
            Some(mut vx),
            Some(mut ax),
            Some(v),
            Some(a),
            Some(a2v),
            Some(v2a),
            Some(sst_v),
            Some(sst_a),
        ) = (
            vx_out.take(),
            ax_out.take(),
            video_in,
            audio_in,
            &self.audio_to_video_attn,
            &self.video_to_audio_attn,
            &self.scale_shift_table_a2v_ca_video,
            &self.scale_shift_table_a2v_ca_audio,
        ) {
            let b = vx.dim(0)?;
            let vx_norm3 = rms_norm(&vx, None, self.norm_eps)?;
            let ax_norm3 = rms_norm(&ax, None, self.norm_eps)?;

            let v_ca_vals = Self::ada_slice(sst_v, b, v.embedded_timestep, 0, 5)?;
            let a_ca_vals = Self::ada_slice(sst_a, b, a.embedded_timestep, 0, 5)?;

            let mod_vx_ca = vx_norm3
                .broadcast_mul(&(&v_ca_vals[1] + 1.0)?)?
                .broadcast_add(&v_ca_vals[0])?;
            let mod_ax_ca = ax_norm3
                .broadcast_mul(&(&a_ca_vals[1] + 1.0)?)?
                .broadcast_add(&a_ca_vals[0])?;

            let a2v_out = a2v.forward(
                &mod_vx_ca,
                Some(&mod_ax_ca),
                None,
                v.cross_positional_embeddings,
                a.cross_k_positional_embeddings,
            )?;
            let v2a_out = v2a.forward(
                &mod_ax_ca,
                Some(&mod_vx_ca),
                None,
                a.cross_positional_embeddings,
                v.cross_k_positional_embeddings,
            )?;

            vx = (vx + a2v_out.broadcast_mul(&v_ca_vals[4])?)?;
            ax = (ax + v2a_out.broadcast_mul(&a_ca_vals[4])?)?;
            vx_out = Some(vx);
            ax_out = Some(ax);
        }

        // 3. FeedForward
        if let (Some(v_blk), Some(v), Some(vx)) = (&self.video, video_in, vx_out.take()) {
            let b = vx.dim(0)?;
            let vals = Self::ada_slice(&v_blk.scale_shift_table, b, v.timesteps, 3, 3)?;
            let norm_vx = rms_norm(&vx, None, self.norm_eps)?
                .broadcast_mul(&(&vals[1] + 1.0)?)?
                .broadcast_add(&vals[0])?;
            let ff_out = v_blk.ff.forward(&norm_vx)?;
            vx_out = Some((vx + ff_out.broadcast_mul(&vals[2])?)?);
        }

        if let (Some(a_blk), Some(a), Some(ax)) = (&self.audio, audio_in, ax_out.take()) {
            let b = ax.dim(0)?;
            let vals = Self::ada_slice(&a_blk.scale_shift_table, b, a.timesteps, 3, 3)?;
            let norm_ax = rms_norm(&ax, None, self.norm_eps)?
                .broadcast_mul(&(&vals[1] + 1.0)?)?
                .broadcast_add(&vals[0])?;
            let ff_out = a_blk.ff.forward(&norm_ax)?;
            ax_out = Some((ax + ff_out.broadcast_mul(&vals[2])?)?);
        }

        Ok((vx_out, ax_out))
    }
}
