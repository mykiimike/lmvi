// Copyright © 2026 Michael Vergoz

#include "probe.h"

#include <cmath>
#include <stdexcept>

namespace chat {
namespace {

mx::array last_position(const mx::array& swiglu) {
  if (swiglu.ndim() == 3) {
    int b = swiglu.shape(0);
    int s = swiglu.shape(1);
    int n = swiglu.shape(2);
    return mx::reshape(mx::slice(swiglu, {0, s - 1, 0}, {b, s, n}), {n});
  }
  if (swiglu.ndim() == 2) {
    int s = swiglu.shape(0);
    int n = swiglu.shape(1);
    return mx::reshape(mx::slice(swiglu, {s - 1, 0}, {s, n}), {n});
  }
  if (swiglu.ndim() == 1) {
    return swiglu;
  }
  throw std::runtime_error("Unexpected SwiGLU rank in neuron probe");
}

mx::array scale_int8(const mx::array& x) {
  mx::array f = mx::astype(x, mx::float32);
  mx::array rms = mx::sqrt(mx::mean(mx::square(f)));
  mx::array denom = mx::maximum(rms * mx::array(4.0f), mx::array(1e-6f));
  mx::array scaled = mx::clip(f / denom, mx::array(-1.0f), mx::array(1.0f));
  return mx::astype(mx::round(scaled * mx::array(127.0f)), mx::int8);
}

mx::array reduce_layer(const mx::array& swiglu) {
  return scale_int8(last_position(swiglu));
}

mx::array last_moe(const mx::array& act) {
  // act: [B, L, K, inter] or [L, K, inter] or [K, inter]
  if (act.ndim() == 4) {
    int s = act.shape(1);
    return mx::reshape(
        mx::slice(
            act,
            {0, s - 1, 0, 0},
            {act.shape(0), s, act.shape(2), act.shape(3)}),
        {act.shape(2), act.shape(3)});
  }
  if (act.ndim() == 3) {
    int s = act.shape(0);
    return mx::reshape(
        mx::slice(act, {s - 1, 0, 0}, {s, act.shape(1), act.shape(2)}),
        {act.shape(1), act.shape(2)});
  }
  if (act.ndim() == 2) {
    return act;
  }
  throw std::runtime_error("Unexpected MoE activation rank in neuron probe");
}

mx::array last_indices(const mx::array& inds) {
  if (inds.ndim() == 3) {
    int s = inds.shape(1);
    return mx::reshape(
        mx::slice(inds, {0, s - 1, 0}, {inds.shape(0), s, inds.shape(2)}),
        {inds.shape(2)});
  }
  if (inds.ndim() == 2) {
    int s = inds.shape(0);
    return mx::reshape(
        mx::slice(inds, {s - 1, 0}, {s, inds.shape(1)}), {inds.shape(1)});
  }
  if (inds.ndim() == 1) {
    return inds;
  }
  throw std::runtime_error("Unexpected MoE index rank in neuron probe");
}

mx::array bin_strongest(const mx::array& neurons, int points) {
  int n = neurons.shape(0);
  int bin = (n + points - 1) / points;
  int padded = points * bin;
  mx::array x = mx::astype(neurons, mx::float32);
  if (padded != n) {
    x = mx::concatenate(
        {x, mx::zeros({padded - n}, mx::float32)}, 0);
  }
  x = mx::reshape(x, {points, bin});
  mx::array mag = mx::abs(x);
  mx::array idx = mx::argmax(mag, -1, false);
  mx::array picked = mx::take_along_axis(x, mx::expand_dims(idx, -1), -1);
  return mx::reshape(picked, {points});
}

mx::array bin_strongest_rows(const mx::array& rows, int points) {
  int experts = rows.shape(0);
  int n = rows.shape(1);
  int bin = (n + points - 1) / points;
  int padded = points * bin;
  mx::array x = mx::astype(rows, mx::float32);
  if (padded != n) {
    x = mx::concatenate(
        {x, mx::zeros({experts, padded - n}, mx::float32)}, 1);
  }
  x = mx::reshape(x, {experts, points, bin});
  mx::array mag = mx::abs(x);
  mx::array idx = mx::argmax(mag, -1, false);
  mx::array picked = mx::take_along_axis(x, mx::expand_dims(idx, -1), -1);
  return mx::reshape(picked, {experts, points});
}

} // namespace

ProbeCapture::ProbeCapture(int layers) : layers_(layers) {
  parts_.assign(static_cast<size_t>(layers_), mx::array(0));
  filled_.assign(static_cast<size_t>(layers_), 0);
}

ProbeCapture::ProbeCapture(const ModelInfo& info)
    : ProbeCapture(info.num_hidden_layers) {
  moe_experts_ = info.moe_experts;
  moe_intermediate_ = info.moe_intermediate;
  moe_points_ = info.moe_points;
  moe_shared_ = info.moe_shared;
  viewer_points_ = info.viewer_points > 0 ? info.viewer_points
                                          : info.intermediate_size;
}

NeuronProbe ProbeCapture::probe() {
  NeuronProbe p;
  p.fn = &ProbeCapture::on_layer;
  p.moe_fn = &ProbeCapture::on_moe;
  p.ctx = this;
  return p;
}

void ProbeCapture::on_layer(void* ctx, int layer, const mx::array& swiglu) {
  auto* self = static_cast<ProbeCapture*>(ctx);
  if (layer < 0 || layer >= self->layers_) {
    throw std::runtime_error("Neuron probe layer index out of range");
  }
  self->parts_[static_cast<size_t>(layer)] = reduce_layer(swiglu);
  self->filled_[static_cast<size_t>(layer)] = 1;
}

void ProbeCapture::on_moe(void* ctx, int layer, const MoeActs& acts) {
  auto* self = static_cast<ProbeCapture*>(ctx);
  if (layer < 0 || layer >= self->layers_) {
    throw std::runtime_error("Neuron probe layer index out of range");
  }
  mx::array expert_act = mx::astype(last_moe(acts.expert_act), mx::float32);
  mx::array inds = mx::astype(last_indices(acts.indices), mx::int32);
  int experts = self->moe_experts_;
  int points = self->moe_points_;
  int inter = self->moe_intermediate_;
  int k = expert_act.shape(0);
  // Scatter the k active expert rows into an [experts, inter] table.
  // Unused experts stay zero. One matmul keeps the reduction on the GPU.
  mx::array expert_ids = mx::reshape(mx::arange(experts, mx::int32), {1, experts});
  mx::array hit = mx::equal(mx::reshape(inds, {k, 1}), expert_ids);
  mx::array rows = mx::matmul(
      mx::astype(mx::transpose(hit), mx::float32), expert_act);
  mx::array binned = bin_strongest_rows(rows, points);
  std::vector<mx::array> groups = {mx::reshape(binned, {experts * points})};
  if (self->moe_shared_ && acts.shared_act.has_value()) {
    groups.push_back(bin_strongest(last_position(*acts.shared_act), points));
  } else if (self->moe_shared_) {
    groups.push_back(mx::zeros({points}, mx::float32));
  }
  self->parts_[static_cast<size_t>(layer)] =
      scale_int8(mx::concatenate(groups, 0));
  self->filled_[static_cast<size_t>(layer)] = 1;
}

mx::array ProbeCapture::finish_frame() {
  for (int i = 0; i < layers_; ++i) {
    if (!filled_[static_cast<size_t>(i)]) {
      throw std::runtime_error("Neuron probe missed a layer");
    }
  }
  mx::array stacked = mx::stack(parts_, 0);
  parts_.assign(static_cast<size_t>(layers_), mx::array(0));
  filled_.assign(static_cast<size_t>(layers_), 0);
  return stacked;
}

} // namespace chat
