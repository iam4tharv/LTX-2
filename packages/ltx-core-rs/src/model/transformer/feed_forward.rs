//! FeedForward network with approximate GELU.
//!
//! Port of `ltx_core/model/transformer/feed_forward.py`.

use candle_core::{Result, Tensor};
use candle_nn::{linear, linear_no_bias, Linear, Module, VarBuilder};

pub struct FeedForward {
    proj_in: Linear,
    proj_out: Linear,
}

impl FeedForward {
    pub fn load(dim: usize, dim_out: usize, mult: usize, bias: bool, vb: VarBuilder) -> Result<Self> {
        let inner_dim = dim * mult;
        let net_vb = vb.pp("net");
        let (proj_in, proj_out) = if bias {
            (
                linear(dim, inner_dim, net_vb.pp("0").pp("proj"))?,
                linear(inner_dim, dim_out, net_vb.pp("2"))?,
            )
        } else {
            (
                linear_no_bias(dim, inner_dim, net_vb.pp("0").pp("proj"))?,
                linear_no_bias(inner_dim, dim_out, net_vb.pp("2"))?,
            )
        };
        Ok(Self { proj_in, proj_out })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.proj_in.forward(x)?.gelu()?;
        self.proj_out.forward(&h)
    }
}
