// Copyright © 2026 Michael Vergoz

#include "attention.h"

#include <cmath>
#include <string>

namespace chat {

mx::array gated_attention(
    const GatedAttention& attn,
    const GatedAttentionDims& dims,
    const mx::array& x,
    LayerCache& cache,
    const std::optional<mx::array>& mask) {
  int B = x.shape(0);
  int L = x.shape(1);

  mx::array q_proj = attn.q_proj(x);
  q_proj = mx::reshape(q_proj, {B, L, dims.num_attention_heads, -1});
  auto qg = mx::split(q_proj, 2, -1);
  mx::array queries = qg[0];
  mx::array gate = mx::reshape(qg[1], {B, L, -1});

  mx::array keys = attn.k_proj(x);
  mx::array values = attn.v_proj(x);

  queries = rms_norm(queries, attn.q_norm, dims.rms_norm_eps);
  queries = mx::transpose(queries, {0, 2, 1, 3});
  keys = mx::reshape(keys, {B, L, dims.num_key_value_heads, -1});
  keys = rms_norm(keys, attn.k_norm, dims.rms_norm_eps);
  keys = mx::transpose(keys, {0, 2, 1, 3});
  values = mx::reshape(values, {B, L, dims.num_key_value_heads, -1});
  values = mx::transpose(values, {0, 2, 1, 3});

  int offset = cache.offset;
  int rope_dims =
      static_cast<int>(dims.head_dim * dims.partial_rotary_factor);
  queries = mx::fast::rope(
      queries, rope_dims, false, dims.rope_theta, 1.0f, offset);
  keys = mx::fast::rope(keys, rope_dims, false, dims.rope_theta, 1.0f, offset);
  kv_update(cache, keys, values);

  float scale = std::pow(static_cast<float>(dims.head_dim), -0.5f);
  mx::array output = mx::array(0.0f);
  if (mask.has_value()) {
    output = mx::fast::scaled_dot_product_attention(
        queries, keys, values, scale, -1, "", mask);
  } else {
    std::string mask_mode = (L == 1) ? "" : "causal";
    output = mx::fast::scaled_dot_product_attention(
        queries, keys, values, scale, -1, mask_mode);
  }
  output = mx::transpose(output, {0, 2, 1, 3});
  output = mx::reshape(output, {B, L, -1});
  output = output * mx::sigmoid(gate);
  return attn.o_proj(output);
}

} // namespace chat
