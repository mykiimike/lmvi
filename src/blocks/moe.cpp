// Copyright © 2026 Michael Vergoz

#include "moe.h"

#include <algorithm>
#include <cmath>

#include "transport.h"

namespace chat {
namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
      s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

mx::array stack_expert_field(
    std::unordered_map<std::string, mx::array>& weights,
    const std::string& prefix,
    int num_experts,
    const std::string& proj,
    const std::string& field) {
  std::vector<mx::array> parts;
  parts.reserve(static_cast<size_t>(num_experts));
  for (int e = 0; e < num_experts; ++e) {
    std::string key = prefix + ".experts." + std::to_string(e) + "." + proj +
        "." + field;
    auto it = weights.find(key);
    if (it == weights.end()) {
      fail("Missing language-model weight: " + key);
    }
    parts.push_back(it->second);
    weights.erase(it);
  }
  return mx::stack(parts, 0);
}

void stack_unstacked_experts(
    std::unordered_map<std::string, mx::array>& weights,
    const std::string& prefix,
    int num_experts) {
  for (const char* proj : {"up_proj", "down_proj", "gate_proj"}) {
    std::string first =
        prefix + ".experts.0." + proj + ".weight";
    if (weights.find(first) == weights.end()) {
      continue;
    }
    for (const char* field : {"weight", "scales", "biases", "global_scale"}) {
      std::string key0 =
          prefix + ".experts.0." + proj + "." + field;
      if (weights.find(key0) == weights.end()) {
        continue;
      }
      weights.insert_or_assign(
          prefix + ".switch_mlp." + proj + "." + field,
          stack_expert_field(weights, prefix, num_experts, proj, field));
    }
  }
}

void split_fused_gate_up(
    std::unordered_map<std::string, mx::array>& weights,
    const std::string& prefix) {
  std::string gate_up = prefix + ".experts.gate_up_proj";
  auto wit = weights.find(gate_up + ".weight");
  if (wit == weights.end()) {
    // Unquantized fused tensors are stored as the weight itself.
    wit = weights.find(gate_up);
  }
  if (wit == weights.end()) {
    return;
  }
  bool packed_name = ends_with(wit->first, ".weight") || wit->first == gate_up;
  (void)packed_name;
  mx::array fused = wit->second;
  weights.erase(wit);
  int mid = fused.shape(-2) / 2;
  mx::Shape start0(fused.ndim(), 0);
  mx::Shape end_gate = fused.shape();
  end_gate[end_gate.size() - 2] = mid;
  mx::Shape start_up(fused.ndim(), 0);
  start_up[start_up.size() - 2] = mid;
  weights.insert_or_assign(
      prefix + ".switch_mlp.gate_proj.weight",
      mx::slice(fused, start0, end_gate));
  weights.insert_or_assign(
      prefix + ".switch_mlp.up_proj.weight",
      mx::slice(fused, start_up, fused.shape()));

  auto split_field = [&](const std::string& field) {
    auto it = weights.find(gate_up + "." + field);
    if (it == weights.end()) {
      return;
    }
    mx::array v = it->second;
    weights.erase(it);
    int m = v.shape(-2) / 2;
    mx::Shape s0(v.ndim(), 0);
    mx::Shape eg = v.shape();
    eg[eg.size() - 2] = m;
    mx::Shape su(v.ndim(), 0);
    su[su.size() - 2] = m;
    weights.insert_or_assign(
        prefix + ".switch_mlp.gate_proj." + field, mx::slice(v, s0, eg));
    weights.insert_or_assign(
        prefix + ".switch_mlp.up_proj." + field, mx::slice(v, su, v.shape()));
  };
  split_field("scales");
  split_field("biases");
  split_field("global_scale");

  std::string down = prefix + ".experts.down_proj";
  auto dit = weights.find(down + ".weight");
  if (dit == weights.end()) {
    dit = weights.find(down);
  }
  if (dit == weights.end()) {
    fail("Missing language-model weight: " + down);
  }
  bool down_named = ends_with(dit->first, ".weight");
  weights.insert_or_assign(
      prefix + ".switch_mlp.down_proj.weight", dit->second);
  weights.erase(dit);
  if (down_named) {
    for (const char* field : {"scales", "biases", "global_scale"}) {
      auto it = weights.find(down + "." + field);
      if (it != weights.end()) {
        weights.insert_or_assign(
            prefix + ".switch_mlp.down_proj." + field, it->second);
        weights.erase(it);
      }
    }
  }
}

std::vector<std::string> moe_prefixes(
    const std::unordered_map<std::string, mx::array>& weights) {
  std::vector<std::string> out;
  for (const auto& [k, _] : weights) {
    const std::string marker = ".mlp.";
    auto pos = k.find(marker);
    if (pos == std::string::npos) {
      continue;
    }
    std::string prefix = k.substr(0, pos + marker.size() - 1);
    if (std::find(out.begin(), out.end(), prefix) == out.end()) {
      if (k.find(".mlp.experts.") != std::string::npos ||
          k.find(".mlp.switch_mlp.") != std::string::npos) {
        out.push_back(prefix);
      }
    }
  }
  return out;
}

void gather_sort(
    const mx::array& x,
    const mx::array& indices,
    mx::array* x_out,
    mx::array* idx_out,
    mx::array* inv_order) {
  int m = indices.shape(-1);
  mx::array flat_idx = mx::flatten(indices);
  mx::array order = mx::argsort(flat_idx);
  *inv_order = mx::argsort(order);
  mx::array x_flat = mx::flatten(x, 0, x.ndim() - 3);
  mx::array gather_idx = mx::floor_divide(order, mx::array(m));
  *x_out = mx::take(x_flat, gather_idx, 0);
  *idx_out = mx::take(flat_idx, order, 0);
}

mx::array scatter_unsort(
    const mx::array& x,
    const mx::array& inv_order,
    const mx::Shape& shape) {
  mx::array y = mx::take(x, inv_order, 0);
  return mx::unflatten(y, 0, shape);
}

} // namespace

mx::array SwitchLinear::operator()(
    const mx::array& x,
    const mx::array& indices,
    bool sorted_indices) const {
  mx::array y = scales.has_value() && quant.enabled
      ? mx::gather_qmm(
            x,
            weight,
            *scales,
            biases,
            std::nullopt,
            indices,
            true,
            quant.group_size,
            quant.bits,
            quant.mode,
            global_scale,
            sorted_indices)
      : mx::gather_mm(
            x,
            mx::swapaxes(weight, -1, -2),
            std::nullopt,
            indices,
            sorted_indices);
  return y;
}

mx::array SwitchGLU::operator()(
    const mx::array& x,
    const mx::array& indices,
    mx::array* act) const {
  mx::array xin = mx::expand_dims(x, {-2, -3});
  mx::array idx = mx::stop_gradient(indices);
  bool do_sort = idx.size() >= 64;
  mx::array inv_order = mx::array(0);
  mx::Shape idx_shape = idx.shape();
  if (do_sort) {
    mx::array x_sorted = xin;
    mx::array idx_sorted = idx;
    gather_sort(xin, idx, &x_sorted, &idx_sorted, &inv_order);
    xin = std::move(x_sorted);
    idx = std::move(idx_sorted);
  }
  mx::array x_up = up_proj(xin, idx, do_sort);
  mx::array x_gate = gate_proj(xin, idx, do_sort);
  mx::array hidden = swiglu(x_gate, x_up);
  mx::array y = down_proj(hidden, idx, do_sort);
  if (do_sort) {
    y = scatter_unsort(y, inv_order, idx_shape);
    hidden = scatter_unsort(hidden, inv_order, idx_shape);
  }
  y = mx::squeeze(y, -2);
  hidden = mx::squeeze(hidden, -2);
  if (act) {
    *act = hidden;
  }
  return y;
}

mx::array sparse_moe(
    const SparseMoe& moe,
    const mx::array& x,
    MoeTrace* trace) {
  mx::array inds = mx::array(0);
  mx::array scores = mx::array(0.0f);
  if (moe.softmax_before_topk) {
    mx::array gates = mx::softmax(moe.gate(x), -1, true);
    int k = moe.top_k;
    inds = mx::argpartition(gates, -k, -1);
    mx::Shape start(inds.ndim(), 0);
    start.back() = inds.shape(-1) - k;
    inds = mx::slice(inds, start, inds.shape());
    inds = mx::stop_gradient(inds);
    scores = mx::take_along_axis(gates, inds, -1);
    if (moe.norm_topk_prob) {
      scores = scores / mx::sum(scores, -1, true);
    }
  } else {
    mx::array logits = moe.gate(mx::astype(x, mx::float32));
    int k = moe.top_k;
    inds = mx::argpartition(mx::negative(logits), k - 1, -1);
    mx::Shape start(inds.ndim(), 0);
    mx::Shape end = inds.shape();
    end.back() = k;
    inds = mx::slice(inds, start, end);
    inds = mx::stop_gradient(inds);
    scores = mx::softmax(mx::take_along_axis(logits, inds, -1), -1);
  }

  mx::array expert_act = mx::array(0.0f);
  mx::array y = moe.switch_mlp(x, inds, trace ? &expert_act : nullptr);
  y = mx::sum(y * mx::expand_dims(scores, -1), -2);
  if (moe.softmax_before_topk) {
    y = mx::astype(y, y.dtype());
  } else {
    y = mx::astype(y, x.dtype());
  }

  std::optional<mx::array> shared_act;
  if (moe.shared_expert.has_value()) {
    mx::array hidden = swiglu(
        moe.shared_expert->gate_proj(x), moe.shared_expert->up_proj(x));
    if (trace) {
      shared_act = hidden;
    }
    mx::array shared_y = moe.shared_expert->down_proj(hidden);
    if (moe.shared_expert_gate.has_value()) {
      shared_y = mx::sigmoid((*moe.shared_expert_gate)(x)) * shared_y;
    }
    y = y + shared_y;
  }
  if (trace) {
    trace->indices = inds;
    trace->expert_act = expert_act;
    trace->shared_act = shared_act;
  }
  return y;
}

void fill_moe_viewer(ModelInfo& info) {
  if (info.moe_experts <= 0) {
    info.viewer_points = info.intermediate_size;
    info.moe_points = 0;
    info.point_caption.clear();
    return;
  }
  int groups = info.moe_experts + (info.moe_shared ? 1 : 0);
  int points = std::min(64, std::max(1, info.moe_intermediate));
  while (points > 1 && groups * points > kMaxNeurons) {
    points /= 2;
  }
  if (groups * points > kMaxNeurons) {
    fail(
        "MoE viewer needs " + std::to_string(groups) +
        " expert groups; the viewer supports at most " +
        std::to_string(kMaxNeurons) + " points");
  }
  info.moe_points = points;
  info.viewer_points = groups * points;
  int bin = (info.moe_intermediate + points - 1) / points;
  info.point_caption = std::to_string(info.moe_experts) + " experts x " +
      std::to_string(points) + " groups of " + std::to_string(bin) +
      " neurons";
  if (info.moe_shared) {
    info.point_caption += ", plus the shared expert";
  }
}

void sanitize_moe_weights(
    std::unordered_map<std::string, mx::array>& weights,
    int num_experts) {
  auto prefixes = moe_prefixes(weights);
  for (const auto& prefix : prefixes) {
    if (weights.find(prefix + ".switch_mlp.gate_proj.weight") !=
        weights.end()) {
      continue;
    }
    split_fused_gate_up(weights, prefix);
    if (weights.find(prefix + ".switch_mlp.gate_proj.weight") !=
        weights.end()) {
      continue;
    }
    stack_unstacked_experts(weights, prefix, num_experts);
  }
}

SwitchLinear bind_switch(WeightBag& bag, const std::string& path) {
  SwitchLinear linear;
  linear.weight = bag.take(path + ".weight");
  linear.quant = quant_for(*bag.default_quant, *bag.overrides, path);
  bool named =
      bag.overrides && bag.overrides->find(path) != bag.overrides->end();
  if (bag.has(path + ".scales")) {
    linear.scales = bag.take(path + ".scales");
    linear.quant.enabled = true;
    if (!named) {
      infer_affine_bits(linear.quant, linear.weight, *linear.scales);
    }
    if (bag.has(path + ".biases")) {
      linear.biases = bag.take(path + ".biases");
    }
    if (bag.has(path + ".global_scale")) {
      linear.global_scale = bag.take(path + ".global_scale");
    }
  }
  return linear;
}

void eval_switch(std::vector<mx::array>& to_eval, const SwitchLinear& linear) {
  to_eval.push_back(linear.weight);
  if (linear.scales) {
    to_eval.push_back(*linear.scales);
  }
  if (linear.biases) {
    to_eval.push_back(*linear.biases);
  }
  if (linear.global_scale) {
    to_eval.push_back(*linear.global_scale);
  }
}

void eval_moe(std::vector<mx::array>& to_eval, const SparseMoe& moe) {
  eval_linear(to_eval, moe.gate);
  eval_switch(to_eval, moe.switch_mlp.gate_proj);
  eval_switch(to_eval, moe.switch_mlp.up_proj);
  eval_switch(to_eval, moe.switch_mlp.down_proj);
  if (moe.shared_expert) {
    eval_linear(to_eval, moe.shared_expert->gate_proj);
    eval_linear(to_eval, moe.shared_expert->up_proj);
    eval_linear(to_eval, moe.shared_expert->down_proj);
  }
  if (moe.shared_expert_gate) {
    eval_linear(to_eval, *moe.shared_expert_gate);
  }
}

} // namespace chat
