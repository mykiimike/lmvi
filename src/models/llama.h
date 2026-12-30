// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "layers.h"
#include "model.h"
#include "moe.h"

namespace chat {

struct LlamaConfig {
  std::string model_type;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  int vocab_size = 0;
  float rms_norm_eps = 1e-5f;
  bool tie_word_embeddings = true;
  bool attention_bias = false;
  bool mlp_bias = false;
  bool qk_norm = false;
  bool rope_traditional = false;
  int max_position_embeddings = 32768;
  int sliding_window = 0; // 0 = none
  int max_window_layers = 0;
  std::vector<int> sliding_layers; // 1 = this layer uses sliding_window
  float rope_theta = 10000.0f;
  float rope_scale = 1.0f;
  std::string rope_type = "default";
  json rope_scaling = json::object();
  std::vector<int> eos_token_ids;
  Quantization default_quant;
  std::unordered_map<std::string, Quantization> quant_overrides;
  mx::Dtype dtype = mx::bfloat16;
  int num_experts = 0;
  int num_experts_per_tok = 0;
  int decoder_sparse_step = 1;
  int moe_intermediate_size = 0;
  bool norm_topk_prob = false;
  std::vector<int> mlp_only_layers;
};

class LlamaModel : public Model {
 public:
  static LlamaModel load_safetensors(const std::string& model_dir);
  static LlamaModel load_gguf(
      LlamaConfig cfg,
      std::unordered_map<std::string, mx::array> weights,
      std::optional<mx::array> rope_freqs);

  const ModelInfo& info() const override {
    return info_;
  }
  ModelCache make_cache() const override;
  mx::array forward(
      const mx::array& tokens,
      ModelCache& cache,
      NeuronProbe* probe = nullptr) override;
  std::string family_name() const override {
    return info_.family.empty() ? "llama" : info_.family;
  }

 private:
  LlamaConfig config_;
  ModelInfo info_;
  Embedding embed_;
  std::optional<Linear> lm_head_;
  mx::array norm_ = mx::array(0.0f);
  mx::array rope_freqs_ = mx::array(0.0f);
  bool has_rope_freqs_ = false;
  struct Layer {
    mx::array input_layernorm = mx::array(0.0f);
    mx::array post_attention_layernorm = mx::array(0.0f);
    Linear q_proj;
    Linear k_proj;
    Linear v_proj;
    Linear o_proj;
    std::optional<mx::array> q_norm;
    std::optional<mx::array> k_norm;
    MLP mlp;
    bool is_moe = false;
    SparseMoe moe;
  };
  std::vector<Layer> layers_;

  mx::array apply_rope(const mx::array& x, int offset) const;
};

LlamaConfig parse_llama_config(const fs::path& model_dir);
LlamaConfig parse_llama_gguf_config(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta);

} // namespace chat
