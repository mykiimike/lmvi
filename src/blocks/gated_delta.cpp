// Copyright © 2026 Michael Vergoz

#include "gated_delta.h"

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "mlx/backend/metal/metal.h"

namespace chat {
namespace {

// mlx_lm gated_delta_kernel, not mx.fast.gated_delta_update.
// Packed Dk=128 is the default when MLX_GDN_PACKED is unset.
constexpr const char* kGatedDeltaPacked = R"(
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;

        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);

          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
)";

constexpr const char* kGatedDeltaGeneric = R"(
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem = simd_sum(kv_mem);

          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
)";

std::vector<mx::array> gated_delta_ops(
    mx::array q,
    mx::array k,
    const mx::array& v,
    const mx::array& g,
    const mx::array& beta,
    mx::array state) {
  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Hv = v.shape(2);
  if (Hv != Hk) {
    int repeat_factor = Hv / Hk;
    q = mx::repeat(q, repeat_factor, 2);
    k = mx::repeat(k, repeat_factor, 2);
  }
  std::vector<mx::array> ys;
  ys.reserve(static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) {
    mx::array qt = mx::squeeze(mx::slice(q, {0, t, 0, 0}, {B, t + 1, q.shape(2), q.shape(3)}), 1);
    mx::array kt = mx::squeeze(mx::slice(k, {0, t, 0, 0}, {B, t + 1, k.shape(2), k.shape(3)}), 1);
    mx::array vt = mx::squeeze(mx::slice(v, {0, t, 0, 0}, {B, t + 1, v.shape(2), v.shape(3)}), 1);
    mx::array gt = mx::squeeze(mx::slice(g, {0, t, 0}, {B, t + 1, g.shape(2)}), 1);
    mx::array bt = mx::squeeze(mx::slice(beta, {0, t, 0}, {B, t + 1, beta.shape(2)}), 1);
    mx::array decay = mx::expand_dims(mx::expand_dims(gt, -1), -1);
    state = state * decay;
    mx::array kv_mem = mx::sum(state * mx::expand_dims(kt, -2), -1);
    mx::array delta = (vt - kv_mem) * mx::expand_dims(bt, -1);
    state = state + mx::expand_dims(kt, -2) * mx::expand_dims(delta, -1);
    mx::array y = mx::astype(
        mx::sum(state * mx::expand_dims(qt, -2), -1), q.dtype());
    ys.push_back(y);
  }
  return {mx::stack(ys, 1), state};
}

std::vector<mx::array> gated_delta_update_impl(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    const mx::array& g,
    const mx::array& beta,
    const std::optional<mx::array>& state_in) {
  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);
  mx::array state = state_in.has_value()
      ? *state_in
      : mx::zeros({B, Hv, Dv, Dk}, mx::float32);
  bool use_kernel = mx::metal::is_available() && Dk >= 32 && Dk % 32 == 0;
  if (!use_kernel) {
    return gated_delta_ops(q, k, v, g, beta, state);
  }
  const char* packed_env = std::getenv("MLX_GDN_PACKED");
  bool packed_enabled = packed_env == nullptr || std::string(packed_env) != "0";
  bool packed = packed_enabled && Dk == 128 && Dv % 8 == 0 &&
      g.dtype() == mx::float32 && state.dtype() == mx::float32;
  static auto packed_kernel = mx::fast::metal_kernel(
      "chat_gated_delta_step_packed_btree",
      {"q", "k", "v", "g", "beta", "state_in", "T"},
      {"y", "state_out"},
      kGatedDeltaPacked);
  static auto generic_kernel = mx::fast::metal_kernel(
      "chat_gated_delta_step",
      {"q", "k", "v", "g", "beta", "state_in", "T"},
      {"y", "state_out"},
      kGatedDeltaGeneric);
  std::vector<std::pair<std::string, mx::fast::TemplateArg>> templates = {
      {"InT", q.dtype()},
      {"StT", state.dtype()},
      {"Dk", Dk},
      {"Dv", Dv},
      {"Hk", Hk},
      {"Hv", Hv},
  };
  // MLX 0.33 exposes CustomKernelFunction as std::function, so every argument
  // is required. 0.34 keeps the same 9-argument call.
  if (packed) {
    return packed_kernel(
        {q, k, v, g, beta, state, mx::array(T)},
        {{B, T, Hv, Dv}, state.shape()},
        {q.dtype(), state.dtype()},
        {32, Dv / 8, B * Hv},
        {32, 2, 1},
        templates,
        std::nullopt,
        false,
        {});
  }
  return generic_kernel(
      {q, k, v, g, beta, state, mx::array(T)},
      {{B, T, Hv, Dv}, state.shape()},
      {q.dtype(), state.dtype()},
      {32, Dv, B * Hv},
      {32, 4, 1},
      templates,
      std::nullopt,
      false,
      {});
}


} // namespace

std::vector<mx::array> gated_delta_update(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    const mx::array& g,
    const mx::array& beta,
    const std::optional<mx::array>& state) {
  return gated_delta_update_impl(q, k, v, g, beta, state);
}

} // namespace chat
