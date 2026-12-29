//! LTX-2.5 22B Audio-Video DiT Transformer & X0Model wrapper.
//!
//! Port of `ltx_core/model/transformer/model.py`.

use std::path::Path;

use candle_core::{Result, Tensor};
use candle_nn::{linear, Linear, Module, VarBuilder};
use serde_json::Value;

use super::adaln::{adaln_embedding_coefficient, AdaLayerNormSingle, PixArtAlphaTextProjection};
use super::block::{BasicAVTransformerBlock, ModalityInput, TransformerConfig};
use super::rope::{precompute_freqs_cis, LTXRopeType};
use crate::loader::inspect_safetensors_header;
use crate::utils::{rms_norm, to_denoised_tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LTXModelType {
    AudioVideo,
    VideoOnly,
    AudioOnly,
}

impl LTXModelType {
    pub fn is_video_enabled(self) -> bool {
        matches!(self, Self::AudioVideo | Self::VideoOnly)
    }
    pub fn is_audio_enabled(self) -> bool {
        matches!(self, Self::AudioVideo | Self::AudioOnly)
    }
}

#[derive(Debug, Clone)]
pub struct Modality {
    pub latent: Tensor,
    pub timesteps: Tensor,
    pub positions: Tensor,
    pub context: Tensor,
    pub context_mask: Option<Tensor>,
    pub sigma: Tensor,
}

#[derive(Debug, Clone)]
pub struct LTXModelConfig {
    pub model_type: LTXModelType,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub cross_attention_dim: usize,
    pub norm_eps: f64,
    pub positional_embedding_theta: f64,
    pub positional_embedding_max_pos: Vec<usize>,
    pub timestep_scale_multiplier: f64,
    pub audio_num_attention_heads: usize,
    pub audio_attention_head_dim: usize,
    pub audio_in_channels: usize,
    pub audio_out_channels: usize,
    pub audio_cross_attention_dim: usize,
    pub audio_positional_embedding_max_pos: Vec<usize>,
    pub av_ca_timestep_scale_multiplier: f64,
    pub rope_type: LTXRopeType,
    pub apply_gated_attention: bool,
    pub cross_attention_adaln: bool,
    pub ff_bias: bool,
    pub audio_ff_bias: bool,
}

impl Default for LTXModelConfig {
    fn default() -> Self {
        Self {
            model_type: LTXModelType::AudioVideo,
            num_attention_heads: 32,
            attention_head_dim: 128,
            in_channels: 128,
            out_channels: 128,
            num_layers: 48,
            cross_attention_dim: 4096,
            norm_eps: 1e-6,
            positional_embedding_theta: 10000.0,
            positional_embedding_max_pos: vec![20, 2048, 2048],
            timestep_scale_multiplier: 1000.0,
            audio_num_attention_heads: 32,
            audio_attention_head_dim: 64,
            audio_in_channels: 128,
            audio_out_channels: 128,
            audio_cross_attention_dim: 2048,
            audio_positional_embedding_max_pos: vec![20],
            av_ca_timestep_scale_multiplier: 1.0,
            rope_type: LTXRopeType::Split,
            apply_gated_attention: false,
            cross_attention_adaln: false,
            ff_bias: true,
            audio_ff_bias: true,
        }
    }
}

impl LTXModelConfig {
    /// Parse `LTXModelConfig` directly from a `.safetensors` checkpoint's `config` metadata.
    pub fn from_safetensors_metadata(path: impl AsRef<Path>) -> Result<Self> {
        let info = inspect_safetensors_header(path.as_ref())?;
        let raw_cfg = info.metadata.get("config").ok_or_else(|| {
            candle_core::Error::Msg("missing 'config' metadata in transformer safetensors".into())
        })?;
        let root: Value = serde_json::from_str(raw_cfg)
            .map_err(|e| candle_core::Error::Msg(format!("invalid transformer config JSON: {e}")))?;
        let t = root.get("transformer").unwrap_or(&root);

        let mut cfg = Self::default();
        if let Some(v) = t.get("num_attention_heads").and_then(Value::as_u64) {
            cfg.num_attention_heads = v as usize;
        }
        if let Some(v) = t.get("attention_head_dim").and_then(Value::as_u64) {
            cfg.attention_head_dim = v as usize;
        }
        if let Some(v) = t.get("in_channels").and_then(Value::as_u64) {
            cfg.in_channels = v as usize;
        }
        if let Some(v) = t.get("out_channels").and_then(Value::as_u64) {
            cfg.out_channels = v as usize;
        }
        if let Some(v) = t.get("num_layers").and_then(Value::as_u64) {
            cfg.num_layers = v as usize;
        }
        if let Some(v) = t.get("cross_attention_dim").and_then(Value::as_u64) {
            cfg.cross_attention_dim = v as usize;
        }
        if let Some(v) = t.get("norm_eps").and_then(Value::as_f64) {
            cfg.norm_eps = v;
        }
        if let Some(v) = t.get("positional_embedding_theta").and_then(Value::as_f64) {
            cfg.positional_embedding_theta = v;
        }
        if let Some(arr) = t.get("positional_embedding_max_pos").and_then(Value::as_array) {
            cfg.positional_embedding_max_pos = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect();
        }
        if let Some(v) = t.get("timestep_scale_multiplier").and_then(Value::as_f64) {
            cfg.timestep_scale_multiplier = v;
        }
        if let Some(v) = t.get("audio_num_attention_heads").and_then(Value::as_u64) {
            cfg.audio_num_attention_heads = v as usize;
        }
        if let Some(v) = t.get("audio_attention_head_dim").and_then(Value::as_u64) {
            cfg.audio_attention_head_dim = v as usize;
        }
        if let Some(v) = t.get("audio_out_channels").and_then(Value::as_u64) {
            cfg.audio_in_channels = v as usize;
            cfg.audio_out_channels = v as usize;
        }
        if let Some(v) = t.get("audio_cross_attention_dim").and_then(Value::as_u64) {
            cfg.audio_cross_attention_dim = v as usize;
        }
        if let Some(arr) = t
            .get("audio_positional_embedding_max_pos")
            .and_then(Value::as_array)
        {
            cfg.audio_positional_embedding_max_pos = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect();
        }
        if let Some(v) = t.get("av_ca_timestep_scale_multiplier").and_then(Value::as_f64) {
            cfg.av_ca_timestep_scale_multiplier = v;
        }
        if let Some(v) = t.get("apply_gated_attention").and_then(Value::as_bool) {
            cfg.apply_gated_attention = v;
        }
        if let Some(v) = t.get("cross_attention_adaln").and_then(Value::as_bool) {
            cfg.cross_attention_adaln = v;
        }
        if let Some(v) = t.get("ff_bias").and_then(Value::as_bool) {
            cfg.ff_bias = v;
        }
        if let Some(v) = t.get("audio_ff_bias").and_then(Value::as_bool) {
            cfg.audio_ff_bias = v;
        }
        Ok(cfg)
    }
}

pub struct LTXModel {
    pub config: LTXModelConfig,
    // Video
    patchify_proj: Option<Linear>,
    adaln_single: Option<AdaLayerNormSingle>,
    caption_projection: Option<PixArtAlphaTextProjection>,
    scale_shift_table: Option<Tensor>,
    proj_out: Option<Linear>,
    // Audio
    audio_patchify_proj: Option<Linear>,
    audio_adaln_single: Option<AdaLayerNormSingle>,
    audio_caption_projection: Option<PixArtAlphaTextProjection>,
    audio_scale_shift_table: Option<Tensor>,
    audio_proj_out: Option<Linear>,
    // AV cross-attention AdaLN
    av_ca_video_scale_shift_adaln_single: Option<AdaLayerNormSingle>,
    av_ca_audio_scale_shift_adaln_single: Option<AdaLayerNormSingle>,
    // Transformer blocks
    transformer_blocks: Vec<BasicAVTransformerBlock>,
}

impl LTXModel {
    pub fn load(config: LTXModelConfig, vb: VarBuilder) -> Result<Self> {
        let sst_coeff = adaln_embedding_coefficient(config.cross_attention_adaln);
        let v_inner = config.num_attention_heads * config.attention_head_dim;
        let a_inner = config.audio_num_attention_heads * config.audio_attention_head_dim;

        let (patchify_proj, adaln_single, caption_projection, scale_shift_table, proj_out) =
            if config.model_type.is_video_enabled() {
                (
                    Some(linear(config.in_channels, v_inner, vb.pp("patchify_proj"))?),
                    Some(AdaLayerNormSingle::load(
                        v_inner,
                        sst_coeff,
                        vb.pp("adaln_single"),
                    )?),
                    Some(PixArtAlphaTextProjection::load(
                        config.cross_attention_dim,
                        v_inner,
                        v_inner,
                        true,
                        vb.pp("caption_projection"),
                    )?),
                    Some(vb.get((2, v_inner), "scale_shift_table")?),
                    Some(linear(v_inner, config.out_channels, vb.pp("proj_out"))?),
                )
            } else {
                (None, None, None, None, None)
            };

        let (
            audio_patchify_proj,
            audio_adaln_single,
            audio_caption_projection,
            audio_scale_shift_table,
            audio_proj_out,
        ) = if config.model_type.is_audio_enabled() {
            (
                Some(linear(
                    config.audio_in_channels,
                    a_inner,
                    vb.pp("audio_patchify_proj"),
                )?),
                Some(AdaLayerNormSingle::load(
                    a_inner,
                    sst_coeff,
                    vb.pp("audio_adaln_single"),
                )?),
                Some(PixArtAlphaTextProjection::load(
                    config.audio_cross_attention_dim,
                    a_inner,
                    a_inner,
                    true,
                    vb.pp("audio_caption_projection"),
                )?),
                Some(vb.get((2, a_inner), "audio_scale_shift_table")?),
                Some(linear(
                    a_inner,
                    config.audio_out_channels,
                    vb.pp("audio_proj_out"),
                )?),
            )
        } else {
            (None, None, None, None, None)
        };

        let (av_v_adaln, av_a_adaln) = if config.model_type == LTXModelType::AudioVideo {
            (
                Some(AdaLayerNormSingle::load(
                    v_inner,
                    5,
                    vb.pp("av_ca_video_scale_shift_adaln_single"),
                )?),
                Some(AdaLayerNormSingle::load(
                    a_inner,
                    5,
                    vb.pp("av_ca_audio_scale_shift_adaln_single"),
                )?),
            )
        } else {
            (None, None)
        };

        let v_cfg = if config.model_type.is_video_enabled() {
            Some(TransformerConfig {
                dim: v_inner,
                heads: config.num_attention_heads,
                d_head: config.attention_head_dim,
                context_dim: v_inner,
                apply_gated_attention: config.apply_gated_attention,
                cross_attention_adaln: config.cross_attention_adaln,
                ff_bias: config.ff_bias,
            })
        } else {
            None
        };

        let a_cfg = if config.model_type.is_audio_enabled() {
            Some(TransformerConfig {
                dim: a_inner,
                heads: config.audio_num_attention_heads,
                d_head: config.audio_attention_head_dim,
                context_dim: a_inner,
                apply_gated_attention: config.apply_gated_attention,
                cross_attention_adaln: config.cross_attention_adaln,
                ff_bias: config.audio_ff_bias,
            })
        } else {
            None
        };

        let mut transformer_blocks = Vec::with_capacity(config.num_layers);
        let blocks_vb = vb.pp("transformer_blocks");
        for i in 0..config.num_layers {
            transformer_blocks.push(BasicAVTransformerBlock::load(
                v_cfg.as_ref(),
                a_cfg.as_ref(),
                config.rope_type,
                config.norm_eps,
                blocks_vb.pp(i),
            )?);
        }

        Ok(Self {
            config,
            patchify_proj,
            adaln_single,
            caption_projection,
            scale_shift_table,
            proj_out,
            audio_patchify_proj,
            audio_adaln_single,
            audio_caption_projection,
            audio_scale_shift_table,
            audio_proj_out,
            av_ca_video_scale_shift_adaln_single: av_v_adaln,
            av_ca_audio_scale_shift_adaln_single: av_a_adaln,
            transformer_blocks,
        })
    }

    pub fn forward(
        &self,
        video: Option<&Modality>,
        audio: Option<&Modality>,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let mut vx = match (video, &self.patchify_proj) {
            (Some(v), Some(proj)) => Some(proj.forward(&v.latent)?),
            _ => None,
        };
        let mut ax = match (audio, &self.audio_patchify_proj) {
            (Some(a), Some(proj)) => Some(proj.forward(&a.latent)?),
            _ => None,
        };

        let v_ts = match (video, &self.adaln_single, &vx) {
            (Some(v), Some(adaln), Some(x)) => {
                let ts = (&v.timesteps * self.config.timestep_scale_multiplier)?;
                Some(adaln.forward(&ts, x.dtype())?)
            }
            _ => None,
        };
        let a_ts = match (audio, &self.audio_adaln_single, &ax) {
            (Some(a), Some(adaln), Some(x)) => {
                let ts = (&a.timesteps * self.config.timestep_scale_multiplier)?;
                Some(adaln.forward(&ts, x.dtype())?)
            }
            _ => None,
        };

        let v_ctx = match (video, &self.caption_projection) {
            (Some(v), Some(proj)) => Some(proj.forward(&v.context)?),
            _ => None,
        };
        let a_ctx = match (audio, &self.audio_caption_projection) {
            (Some(a), Some(proj)) => Some(proj.forward(&a.context)?),
            _ => None,
        };

        let v_pe = match (video, &vx) {
            (Some(v), Some(x)) => {
                let dim = self.config.num_attention_heads * self.config.attention_head_dim;
                Some(precompute_freqs_cis(
                    &v.positions,
                    dim,
                    x.dtype(),
                    self.config.positional_embedding_theta,
                    &self.config.positional_embedding_max_pos,
                    self.config.num_attention_heads,
                    self.config.rope_type,
                )?)
            }
            _ => None,
        };
        let a_pe = match (audio, &ax) {
            (Some(a), Some(x)) => {
                let dim =
                    self.config.audio_num_attention_heads * self.config.audio_attention_head_dim;
                Some(precompute_freqs_cis(
                    &a.positions,
                    dim,
                    x.dtype(),
                    self.config.positional_embedding_theta,
                    &self.config.audio_positional_embedding_max_pos,
                    self.config.audio_num_attention_heads,
                    self.config.rope_type,
                )?)
            }
            _ => None,
        };

        // Cross-modal RoPE & AdaLN if both modalities are present
        let (v_ca_ts, a_ca_ts, a2v_q_pe, a2v_k_pe, v2a_q_pe, v2a_k_pe) =
            if vx.is_some() && ax.is_some() {
                let v_ca = match (video, &self.av_ca_video_scale_shift_adaln_single, &vx) {
                    (Some(v), Some(adaln), Some(x)) => {
                        let ts = (&v.timesteps
                            * (self.config.timestep_scale_multiplier
                                * self.config.av_ca_timestep_scale_multiplier))?;
                        Some(adaln.forward(&ts, x.dtype())?.0)
                    }
                    _ => None,
                };
                let a_ca = match (audio, &self.av_ca_audio_scale_shift_adaln_single, &ax) {
                    (Some(a), Some(adaln), Some(x)) => {
                        let ts = (&a.timesteps
                            * (self.config.timestep_scale_multiplier
                                * self.config.av_ca_timestep_scale_multiplier))?;
                        Some(adaln.forward(&ts, x.dtype())?.0)
                    }
                    _ => None,
                };
                let v_t_pos = video.unwrap().positions.narrow(1, 0, 1)?;
                let a_t_pos = audio.unwrap().positions.narrow(1, 0, 1)?;
                let v_dim = self.config.num_attention_heads * self.config.attention_head_dim;
                let a_dim =
                    self.config.audio_num_attention_heads * self.config.audio_attention_head_dim;
                let v_dtype = vx.as_ref().unwrap().dtype();
                let a_dtype = ax.as_ref().unwrap().dtype();
                let a2v_q = precompute_freqs_cis(
                    &v_t_pos,
                    v_dim,
                    v_dtype,
                    self.config.positional_embedding_theta,
                    &self.config.audio_positional_embedding_max_pos,
                    self.config.num_attention_heads,
                    self.config.rope_type,
                )?;
                let a2v_k = precompute_freqs_cis(
                    &a_t_pos,
                    v_dim,
                    v_dtype,
                    self.config.positional_embedding_theta,
                    &self.config.audio_positional_embedding_max_pos,
                    self.config.num_attention_heads,
                    self.config.rope_type,
                )?;
                let v2a_q = precompute_freqs_cis(
                    &a_t_pos,
                    a_dim,
                    a_dtype,
                    self.config.positional_embedding_theta,
                    &self.config.audio_positional_embedding_max_pos,
                    self.config.audio_num_attention_heads,
                    self.config.rope_type,
                )?;
                let v2a_k = precompute_freqs_cis(
                    &v_t_pos,
                    a_dim,
                    a_dtype,
                    self.config.positional_embedding_theta,
                    &self.config.audio_positional_embedding_max_pos,
                    self.config.audio_num_attention_heads,
                    self.config.rope_type,
                )?;
                (v_ca, a_ca, Some(a2v_q), Some(a2v_k), Some(v2a_q), Some(v2a_k))
            } else {
                (None, None, None, None, None, None)
            };

        for block in &self.transformer_blocks {
            let v_in = match (&vx, &v_ts, &v_ctx, video) {
                (Some(x), Some((ts, emb_ts)), Some(ctx), Some(v)) => Some(ModalityInput {
                    x,
                    context: ctx,
                    context_mask: v.context_mask.as_ref(),
                    timesteps: ts,
                    embedded_timestep: v_ca_ts.as_ref().unwrap_or(emb_ts),
                    positional_embeddings: v_pe.as_ref(),
                    cross_positional_embeddings: a2v_q_pe.as_ref(),
                    cross_k_positional_embeddings: v2a_k_pe.as_ref(),
                    prompt_timestep: None,
                }),
                _ => None,
            };
            let a_in = match (&ax, &a_ts, &a_ctx, audio) {
                (Some(x), Some((ts, emb_ts)), Some(ctx), Some(a)) => Some(ModalityInput {
                    x,
                    context: ctx,
                    context_mask: a.context_mask.as_ref(),
                    timesteps: ts,
                    embedded_timestep: a_ca_ts.as_ref().unwrap_or(emb_ts),
                    positional_embeddings: a_pe.as_ref(),
                    cross_positional_embeddings: v2a_q_pe.as_ref(),
                    cross_k_positional_embeddings: a2v_k_pe.as_ref(),
                    prompt_timestep: None,
                }),
                _ => None,
            };
            let (next_vx, next_ax) = block.forward(v_in.as_ref(), a_in.as_ref())?;
            vx = next_vx;
            ax = next_ax;
        }

        let out_v = match (vx, &self.scale_shift_table, &self.proj_out, &v_ts) {
            (Some(x), Some(tbl), Some(proj), Some((_, emb_ts))) => {
                let b = x.dim(0)?;
                let h = x.dim(2)?;
                let s0 = tbl.narrow(0, 0, 1)?.reshape((1, 1, h))?;
                let s1 = tbl.narrow(0, 1, 1)?.reshape((1, 1, h))?;
                let emb = if emb_ts.rank() == 3 {
                    emb_ts.clone()
                } else {
                    emb_ts.reshape((b, 1, h))?
                };
                let normed = rms_norm(&x, None, self.config.norm_eps)?;
                let modulated = normed
                    .broadcast_mul(&(emb.broadcast_add(&s1)? + 1.0)?)?
                    .broadcast_add(&emb.broadcast_add(&s0)?)?;
                Some(proj.forward(&modulated)?)
            }
            _ => None,
        };

        let out_a = match (ax, &self.audio_scale_shift_table, &self.audio_proj_out, &a_ts) {
            (Some(x), Some(tbl), Some(proj), Some((_, emb_ts))) => {
                let b = x.dim(0)?;
                let h = x.dim(2)?;
                let s0 = tbl.narrow(0, 0, 1)?.reshape((1, 1, h))?;
                let s1 = tbl.narrow(0, 1, 1)?.reshape((1, 1, h))?;
                let emb = if emb_ts.rank() == 3 {
                    emb_ts.clone()
                } else {
                    emb_ts.reshape((b, 1, h))?
                };
                let normed = rms_norm(&x, None, self.config.norm_eps)?;
                let modulated = normed
                    .broadcast_mul(&(emb.broadcast_add(&s1)? + 1.0)?)?
                    .broadcast_add(&emb.broadcast_add(&s0)?)?;
                Some(proj.forward(&modulated)?)
            }
            _ => None,
        };

        Ok((out_v, out_a))
    }
}

pub struct X0Model {
    pub velocity_model: LTXModel,
}

impl X0Model {
    pub fn new(velocity_model: LTXModel) -> Self {
        Self { velocity_model }
    }

    pub fn forward(
        &self,
        video: Option<&Modality>,
        audio: Option<&Modality>,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let (vv, av) = self.velocity_model.forward(video, audio)?;
        let vx0 = match (video, vv) {
            (Some(v), Some(vel)) => Some(to_denoised_tensor(&v.latent, &vel, &v.sigma)?),
            _ => None,
        };
        let ax0 = match (audio, av) {
            (Some(a), Some(vel)) => Some(to_denoised_tensor(&a.latent, &vel, &a.sigma)?),
            _ => None,
        };
        Ok((vx0, ax0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    #[test]
    fn tiny_av_x0_model_forward() {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);

        let cfg = LTXModelConfig {
            num_attention_heads: 2,
            attention_head_dim: 16,
            in_channels: 8,
            out_channels: 8,
            num_layers: 1,
            cross_attention_dim: 16,
            audio_num_attention_heads: 2,
            audio_attention_head_dim: 8,
            audio_in_channels: 8,
            audio_out_channels: 8,
            audio_cross_attention_dim: 16,
            ..Default::default()
        };

        let model = X0Model::new(LTXModel::load(cfg, vb).unwrap());
        let v = Modality {
            latent: Tensor::zeros((1, 4, 8), DType::F32, &dev).unwrap(),
            timesteps: Tensor::from_slice(&[0.5f32], 1, &dev).unwrap(),
            positions: Tensor::zeros((1, 3, 4), DType::F32, &dev).unwrap(),
            context: Tensor::zeros((1, 3, 16), DType::F32, &dev).unwrap(),
            context_mask: None,
            sigma: Tensor::from_slice(&[0.5f32], (1, 1, 1), &dev).unwrap(),
        };
        let a = Modality {
            latent: Tensor::zeros((1, 2, 8), DType::F32, &dev).unwrap(),
            timesteps: Tensor::from_slice(&[0.5f32], 1, &dev).unwrap(),
            positions: Tensor::zeros((1, 1, 2), DType::F32, &dev).unwrap(),
            context: Tensor::zeros((1, 3, 16), DType::F32, &dev).unwrap(),
            context_mask: None,
            sigma: Tensor::from_slice(&[0.5f32], (1, 1, 1), &dev).unwrap(),
        };

        let (vx, ax) = model.forward(Some(&v), Some(&a)).unwrap();
        assert_eq!(vx.unwrap().dims3().unwrap(), (1, 4, 8));
        assert_eq!(ax.unwrap().dims3().unwrap(), (1, 2, 8));
    }
}
