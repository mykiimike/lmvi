// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "layers.h"
#include "model.h"

namespace chat {

// 3-D expert linear: weight is [experts, out, in] (packed on the last axis
// when quantized). Matches mlx_lm SwitchLinear / QuantizedSwitchLinear.
struct SwitchLinear {
  mx::array weight = mx::array(0.0f);
  std::optional<mx::array> scales;
  std::optional<mx::array> biases;
  std::optional<mx::array> global_scale;
  Quantization quant;
  mx::array operator()(
      const mx::array& x,
      const mx::array& indices,
      bool sorted_indices) const;
};

struct SwitchGLU {
  SwitchLinear gate_proj;
  SwitchLinear up_proj;
  SwitchLinear down_proj;
  // y: [B, L, K, hidden]. If act is not null, the SwiGLU input of down_proj
  // is written there with the same leading shape.
  mx::array operator()(
      const mx::array& x,
      const mx::array& indices,
      mx::array* act = nullptr) const;
};

struct SparseMoe {
  Linear gate;
  SwitchGLU switch_mlp;
  std::optional<MLP> shared_expert;
  std::optional<Linear> shared_expert_gate;
  int top_k = 0;
  bool norm_topk_prob = false;
  // qwen3_moe / qwen3_5_moe: softmax(precise) then top-k of the probs.
  // qwen4_moe: top-k of the logits, then softmax of those k logits.
  bool softmax_before_topk = true;
};

struct MoeTrace {
  mx::array indices = mx::array(0);
  mx::array expert_act = mx::array(0.0f);
  std::optional<mx::array> shared_act;
};

mx::array sparse_moe(
    const SparseMoe& moe,
    const mx::array& x,
    MoeTrace* trace = nullptr);

void fill_moe_viewer(ModelInfo& info);

// Stack experts.N.*, split fused gate_up_proj, leave switch_mlp as-is.
void sanitize_moe_weights(
    std::unordered_map<std::string, mx::array>& weights,
    int num_experts);

SwitchLinear bind_switch(WeightBag& bag, const std::string& path);
void eval_switch(std::vector<mx::array>& to_eval, const SwitchLinear& linear);
void eval_moe(std::vector<mx::array>& to_eval, const SparseMoe& moe);

} // namespace chat
