// Copyright © 2026 Michael Vergoz

#include "linear_attention.h"

#include <cmath>
#include <vector>

#include "gated_delta.h"

namespace chat {
namespace {

mx::array softplus(const mx::array& x) {
  return mx::logaddexp(x, mx::array(0.0f, x.dtype()));
}

// g = exp(-exp(A_log) * softplus(a + dt_bias)). Compiled, as mlx.nn.softplus:
// eager logaddexp differs on bf16.
mx::array compute_g(
    const mx::array& A_log,
    const mx::array& a,
    const mx::array& dt_bias) {
  static auto fn = mx::compile(
      [](const std::vector<mx::array>& ins) -> std::vector<mx::array> {
        mx::array A = mx::astype(ins[0], mx::float32);
        return {mx::exp(mx::negative(mx::exp(A)) * softplus(ins[1] + ins[2]))};
      },
      true);
  return fn({A_log, a, dt_bias})[0];
}

mx::array precise_silu_gate(
    const mx::array& hidden,
    const mx::array& gate,
    const mx::array& x) {
  static auto fn = mx::compile(
      [](const std::vector<mx::array>& ins) -> std::vector<mx::array> {
        mx::array g = silu(mx::astype(ins[1], mx::float32));
        mx::array y = mx::astype(ins[2], mx::float32);
        return {mx::astype(g * y, ins[0].dtype())};
      },
      true);
  return fn({hidden, gate, x})[0];
}

} // namespace

mx::array linear_attention(
    const LinearAttn& attn,
    const LinearAttnDims& dims,
    const mx::array& inputs,
    LayerCache& cache,
    const std::optional<mx::array>& mask) {
  int B = inputs.shape(0);
  int S = inputs.shape(1);
  int num_v = dims.num_value_heads;
  int num_k = dims.num_key_heads;
  int dk = dims.key_head_dim;
  int dv = dims.value_head_dim;
  int key_dim = dk * num_k;
  int value_dim = dv * num_v;
  int conv_dim = key_dim * 2 + value_dim;
  int kernel = dims.conv_kernel;

  mx::array qkv = attn.in_proj_qkv(inputs);
  mx::array z = mx::reshape(attn.in_proj_z(inputs), {B, S, num_v, dv});
  mx::array b = attn.in_proj_b(inputs);
  mx::array a = attn.in_proj_a(inputs);

  mx::array conv_state = cache.conv_state.has_value()
      ? *cache.conv_state
      : mx::zeros({B, kernel - 1, conv_dim}, inputs.dtype());

  if (mask.has_value()) {
    qkv = mx::where(mx::expand_dims(*mask, -1), qkv, mx::array(0, qkv.dtype()));
  }
  mx::array conv_input = mx::concatenate({conv_state, qkv}, 1);
  int n_keep = kernel - 1;
  cache.conv_state = mx::contiguous(
      mx::slice(
          conv_input,
          {0, conv_input.shape(1) - n_keep, 0},
          {B, conv_input.shape(1), conv_dim}));

  mx::array conv_out =
      silu(mx::conv1d(conv_input, attn.conv1d_weight, 1, 0, 1, conv_dim));

  auto parts = mx::split(conv_out, mx::Shape{key_dim, 2 * key_dim}, -1);
  mx::array q = mx::reshape(parts[0], {B, S, num_k, dk});
  mx::array k = mx::reshape(parts[1], {B, S, num_k, dk});
  mx::array v = mx::reshape(parts[2], {B, S, num_v, dv});

  float inv_scale = std::pow(static_cast<float>(dk), -0.5f);
  std::vector<mx::array> outs;
  if (dims.qk_norm == LinearQkNorm::Scaled) {
    float rms_eps = 1e-6f * inv_scale * inv_scale;
    q = mx::array(inv_scale * inv_scale, q.dtype()) *
        rms_norm(q, std::nullopt, rms_eps);
    k = mx::array(inv_scale, k.dtype()) * rms_norm(k, std::nullopt, rms_eps);
    mx::array beta = mx::sigmoid(b);
    mx::array g = compute_g(attn.A_log, a, attn.dt_bias);
    outs = gated_delta_update(q, k, v, g, beta, cache.ssm_state);
  } else {
    q = rms_norm(q, std::nullopt, 1e-6f) *
        mx::array(inv_scale * inv_scale, q.dtype());
    k = rms_norm(k, std::nullopt, 1e-6f) * mx::array(inv_scale, k.dtype());
    mx::array beta = mx::sigmoid(b);
    mx::array g = compute_g(attn.A_log, a, attn.dt_bias);
    outs = mx::fast::gated_delta_update(q, k, v, g, beta, cache.ssm_state, mask);
  }
  cache.ssm_state = outs[1];

  mx::array normed = rms_norm(outs[0], attn.norm_weight, dims.rms_norm_eps);
  mx::array gated = mx::array(0.0f);
  switch (dims.output_gate) {
    case LinearOutputGate::PreciseSilu:
      gated = precise_silu_gate(outs[0], z, normed);
      break;
    case LinearOutputGate::Silu:
      gated = mx::astype(
          normed * silu(mx::astype(z, mx::float32)), outs[0].dtype());
      break;
    case LinearOutputGate::Sigmoid:
      gated = mx::astype(
          normed * mx::sigmoid(mx::astype(z, mx::float32)), outs[0].dtype());
      break;
  }
  return attn.out_proj(mx::reshape(gated, {B, S, -1}));
}

} // namespace chat
