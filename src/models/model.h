// Copyright © 2026 Michael Vergoz

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "mlx/mlx.h"

namespace chat {
struct GgufFileInfo;
}

namespace mx = mlx::core;

namespace chat {

struct Quantization {
  int group_size = 64;
  int bits = 8;
  std::string mode = "affine";
  bool enabled = true;
};

// Shared by every family. Callers (generate, probe, main, viewer) read only
// this, never a family-specific config.
struct ModelInfo {
  std::string family;
  std::string model_type;
  int num_hidden_layers = 0;
  int intermediate_size = 0;
  int max_position_embeddings = 0;
  // Rows of the embedding table. Token ids at or above it are refused.
  int vocab_size = 0;
  std::vector<int> eos_token_ids;
  // Viewer: 0 = linear / other, 1 = full attention. Labels match the kind.
  std::vector<uint32_t> layer_kinds;
  std::vector<std::string> layer_labels;
  // MoE viewer: 0 experts means a dense MLP, one point per neuron.
  int moe_experts = 0;
  int moe_intermediate = 0;
  int moe_points = 0;
  bool moe_shared = false;
  int viewer_points = 0;
  std::string point_caption;
};

// Optional observer for the SwiGLU output (input of down_proj). A null
// pointer is a no-op. moe_fn is used when a layer ran a sparse MoE block.
struct MoeActs {
  mx::array indices = mx::array(0);
  mx::array expert_act = mx::array(0.0f);
  std::optional<mx::array> shared_act;
};

struct NeuronProbe {
  void (*fn)(void* ctx, int layer, const mx::array& swiglu) = nullptr;
  void (*moe_fn)(void* ctx, int layer, const MoeActs& acts) = nullptr;
  void* ctx = nullptr;
};

struct LayerCache {
  bool is_linear = false;
  std::optional<mx::array> keys;
  std::optional<mx::array> values;
  int offset = 0;
  std::optional<mx::array> conv_state;
  std::optional<mx::array> ssm_state;
  // Qwen4: indexer keys/values, PLE conv, n-gram token history.
  std::optional<mx::array> indexer_keys;
  std::optional<mx::array> indexer_values;
  int indexer_offset = 0;
  std::optional<mx::array> ple_conv_state;
  std::optional<mx::array> ngram_history;
};

// Cheap to copy: arrays are refcounted. The chat snapshots a cache by copy
// to undo a turn. Future mixture-of-experts and multi-token prediction can
// add fields here without changing the copy contract.
struct ModelCache {
  std::vector<LayerCache> layers;
  std::vector<mx::array> arrays() const;
};

class Model {
 public:
  virtual ~Model() = default;

  virtual const ModelInfo& info() const = 0;
  virtual ModelCache make_cache() const = 0;
  virtual mx::array forward(
      const mx::array& tokens,
      ModelCache& cache,
      NeuronProbe* probe = nullptr) = 0;
  virtual std::string family_name() const = 0;
};

struct ResolvedModel {
  std::string display;
  std::string dir;
  std::string gguf_file;
  bool is_gguf = false;
  std::shared_ptr<GgufFileInfo> gguf_info;

  ResolvedModel();
  ~ResolvedModel();
  ResolvedModel(const ResolvedModel&);
  ResolvedModel& operator=(const ResolvedModel&);
  ResolvedModel(ResolvedModel&&) noexcept;
  ResolvedModel& operator=(ResolvedModel&&) noexcept;
};

// Hugging Face repo id, local directory, local .gguf, or repo:file-or-quant.
ResolvedModel resolve_model(const std::string& model_arg);

std::unique_ptr<Model> load_model(const ResolvedModel& resolved);

std::vector<std::string> supported_families();

} // namespace chat
