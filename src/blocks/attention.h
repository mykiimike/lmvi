// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>

#include "layers.h"
#include "model.h"

namespace chat {

// Grouped-query attention with RMS norms on queries and keys, partial RoPE,
// and an optional output gate: q_proj returns queries and gate side by side.
// Qwen3.5 and Qwen4 full-attention layers use it.
struct GatedAttention {
  Linear q_proj;
  Linear k_proj;
  Linear v_proj;
  Linear o_proj;
  mx::array q_norm = mx::array(0.0f);
  mx::array k_norm = mx::array(0.0f);
};

struct GatedAttentionDims {
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  float rms_norm_eps = 1e-6f;
  float partial_rotary_factor = 1.0f;
  float rope_theta = 10000.0f;
};

// Without a mask, attention is causal. A mask replaces the causal mask, as
// the Qwen4 indexer does once the context passes its budget.
mx::array gated_attention(
    const GatedAttention& attn,
    const GatedAttentionDims& dims,
    const mx::array& x,
    LayerCache& cache,
    const std::optional<mx::array>& mask = std::nullopt);

} // namespace chat
