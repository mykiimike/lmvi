// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "layers.h"
#include "model.h"
#include "moe.h"
#include "attention.h"
#include "linear_attention.h"

namespace chat {

struct Qwen4Config {
  std::string model_type;
  int hidden_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  int vocab_size = 0;
  float rms_norm_eps = 1e-6f;
  bool tie_word_embeddings = false;
  int full_attention_interval = 4;
  int max_position_embeddings = 32768;
  int linear_num_value_heads = 0;
  int linear_num_key_heads = 0;
  int linear_key_head_dim = 0;
  int linear_value_head_dim = 0;
  int linear_conv_kernel_dim = 4;
  float partial_rotary_factor = 0.25f;
  float rope_theta = 10000000.0f;
  int num_experts = 0;
  int num_experts_per_tok = 0;
  int moe_intermediate_size = 0;
  int shared_expert_intermediate_size = 0;
  int hc_count = 4;
  int hc_lowrank = 256;
  int indexer_n_heads = 0;
  int indexer_kv_heads = 1;
  int indexer_head_dim = 0;
  int indexer_budget = 2048;
  int indexer_compress_ratio = 4;
  int ngram_size = 3;
  int heads_per_ngram = 8;
  int ngram_vocab_size_base = 10000000;
  int ple_embed_dim = 0;
  int ple_conv_kernel_size = 4;
  int seed = 1234;
  int eos_token_id = 0;
  std::string output_gate_type = "silu";
  std::vector<int> ple_layer_ids;
  std::vector<std::string> layer_types;
  std::vector<int> eos_token_ids;
  Quantization default_quant;
  std::unordered_map<std::string, Quantization> quant_overrides;
  mx::Dtype dtype = mx::bfloat16;
};

class Qwen4MoeModel : public Model {
 public:
  static Qwen4MoeModel load(const std::string& model_dir);

  const ModelInfo& info() const override {
    return info_;
  }
  ModelCache make_cache() const override;
  LinearAttnDims linear_dims() const;
  GatedAttentionDims attention_dims() const;
  mx::array forward(
      const mx::array& tokens,
      ModelCache& cache,
      NeuronProbe* probe = nullptr) override;
  std::string family_name() const override {
    return "qwen4_moe";
  }

 private:
  Qwen4Config config_;
  ModelInfo info_;
  Embedding embed_;
  std::optional<Linear> lm_head_;

 public:
  struct HeadTable {
    Embedding embed;
  };
  struct PLE {
    std::vector<HeadTable> tables;
    Linear key_proj;
    Linear value_proj;
    mx::array norm_key = mx::array(0.0f);
    mx::array norm_query = mx::array(0.0f);
    mx::array norm_conv = mx::array(0.0f);
    mx::array conv1d_weight = mx::array(0.0f);
    mx::array multipliers = mx::array(0);
    mx::array sizes = mx::array(0);
    std::vector<int> head_vocab_sizes;
    int ple_layer_index = 0;
  };
  struct Indexer {
    Linear index_qk_proj;
    mx::array q_layernorm = mx::array(0.0f);
    mx::array k_layernorm = mx::array(0.0f);
  };
  struct Hyper {
    mx::array hc_norm = mx::array(0.0f);
    Linear down;
    Linear up;
    bool use_combine = true;
  };
  struct Layer {
    bool is_linear = false;
    LinearAttn linear_attn;
    GatedAttention self_attn;
    Indexer indexer;
    SparseMoe moe;
    Hyper attn_hc;
    Hyper mlp_hc;
    std::optional<PLE> ple;
  };
  std::vector<Layer> layers_;
  Hyper mixer_;

 private:
};

} // namespace chat
