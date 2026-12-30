// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>

#include "layers.h"
#include "model.h"

namespace chat {

// Gated delta net, the linear-attention layer of Qwen3.5 and Qwen4: a causal
// depthwise convolution, then a recurrent state updated by the delta rule.
struct LinearAttn {
  Linear in_proj_qkv;
  Linear in_proj_z;
  Linear in_proj_a;
  Linear in_proj_b;
  Linear out_proj;
  mx::array conv1d_weight = mx::array(0.0f);
  mx::array A_log = mx::array(0.0f);
  mx::array dt_bias = mx::array(0.0f);
  mx::array norm_weight = mx::array(0.0f);
};

enum class LinearQkNorm {
  // Dense Qwen3.5, as the first MLX chat did: eps 1e-6 on unscaled q and k,
  // then the scale, and MLX's own gated delta kernel.
  Unscaled,
  // Qwen3.5 MoE and Qwen4, as mlx_lm: eps scaled with q and k, then the
  // mlx_lm gated delta kernel.
  Scaled,
};

enum class LinearOutputGate {
  PreciseSilu, // silu in float32, as mlx.nn.silu
  Silu,
  Sigmoid,
};

struct LinearAttnDims {
  int num_value_heads = 0;
  int num_key_heads = 0;
  int key_head_dim = 0;
  int value_head_dim = 0;
  int conv_kernel = 4;
  float rms_norm_eps = 1e-6f;
  LinearQkNorm qk_norm = LinearQkNorm::Scaled;
  LinearOutputGate output_gate = LinearOutputGate::PreciseSilu;
};

mx::array linear_attention(
    const LinearAttn& attn,
    const LinearAttnDims& dims,
    const mx::array& inputs,
    LayerCache& cache,
    const std::optional<mx::array>& mask = std::nullopt);

} // namespace chat
