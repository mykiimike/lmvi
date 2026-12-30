// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "attention.h"
#include "layers.h"
#include "linear_attention.h"
#include "model.h"
#include "moe.h"

namespace chat {

struct Qwen35Config {
  std::string model_type;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  int vocab_size = 0;
  float rms_norm_eps = 1e-6f;
  bool tie_word_embeddings = true;
  bool attention_bias = false;
  int full_attention_interval = 4;
  int max_position_embeddings = 32768;
  int linear_num_value_heads = 0;
  int linear_num_key_heads = 0;
  int linear_key_head_dim = 0;
  int linear_value_head_dim = 0;
  int linear_conv_kernel_dim = 4;
  float partial_rotary_factor = 0.25f;
  float rope_theta = 100000.0f;
  std::string rope_type = "default";
  std::vector<std::string> layer_types;
  std::vector<int> eos_token_ids;
  Quantization default_quant;
  std::unordered_map<std::string, Quantization> quant_overrides;
  mx::Dtype dtype = mx::bfloat16;
  int num_experts = 0;
  int num_experts_per_tok = 0;
  int moe_intermediate_size = 0;
  int shared_expert_intermediate_size = 0;
  bool norm_topk_prob = true;
};

struct QwenLayer {
  bool is_linear = false;
  mx::array input_layernorm = mx::array(0.0f);
  mx::array post_attention_layernorm = mx::array(0.0f);
  LinearAttn linear_attn;
  GatedAttention self_attn;
  MLP mlp;
  bool is_moe = false;
  SparseMoe moe;
};

class Qwen35Model : public Model {
 public:
  static Qwen35Model load(const std::string& model_dir);

  const ModelInfo& info() const override {
    return info_;
  }
  const Qwen35Config& config() const {
    return config_;
  }
  ModelCache make_cache() const override;
  LinearAttnDims linear_dims() const;
  GatedAttentionDims attention_dims() const;
  mx::array forward(
      const mx::array& tokens,
      ModelCache& cache,
      NeuronProbe* probe = nullptr) override;
  std::string family_name() const override {
    return info_.family.empty() ? "qwen3_5" : info_.family;
  }

 private:
  Qwen35Config config_;
  ModelInfo info_;
  Embedding embed_;
  std::optional<Linear> lm_head_;
  mx::array norm_ = mx::array(0.0f);
  std::vector<QwenLayer> layers_;
};

} // namespace chat
