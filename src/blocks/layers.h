// Copyright © 2026 Michael Vergoz

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "model.h"

#include <nlohmann/json.hpp>

namespace chat {

namespace fs = std::filesystem;
using json = nlohmann::json;

[[noreturn]] void fail(const std::string& msg);

std::string read_file(const fs::path& path);

mx::Dtype parse_dtype(const std::string& name);

void read_eos(const json& node, std::vector<int>& out);

Quantization parse_quant_obj(const json& q, const Quantization& fallback);

// Fails when the config declares a non-MLX quant_method (gptq, awq, ...).
// Called before the family config is read, so the reason is always clear.
void refuse_foreign_quantization(const json& root, const json& text);

// Reads `quantization` or `quantization_config`. Foreign quant_method values
// (gptq, awq, ...) are refused with a suggestion to use an MLX conversion.
void parse_quantization(
    const json& root,
    const json& text,
    Quantization& default_quant,
    std::unordered_map<std::string, Quantization>& overrides);

struct Linear {
  mx::array weight = mx::array(0.0f);
  std::optional<mx::array> scales;
  std::optional<mx::array> biases;
  std::optional<mx::array> bias;
  std::optional<mx::array> global_scale;
  Quantization quant;
  mx::array operator()(const mx::array& x) const;
};

struct MLP {
  Linear gate_proj;
  Linear up_proj;
  Linear down_proj;
};

struct Embedding {
  mx::array weight = mx::array(0.0f);
  std::optional<mx::array> scales;
  std::optional<mx::array> biases;
  std::optional<mx::array> global_scale;
  Quantization quant;
  mx::Dtype dtype = mx::bfloat16;
  mx::array encode(const mx::array& tokens) const;
  mx::array as_linear(const mx::array& x) const;
};

void kv_update(LayerCache& cache, mx::array& keys, mx::array& values);

void load_safetensors_dir(
    const fs::path& model_dir,
    std::unordered_map<std::string, mx::array>& weights,
    std::string (*remap)(std::string) = nullptr);

bool is_harmless_weight(const std::string& key);

struct WeightBag {
  std::unordered_map<std::string, mx::array> weights;
  std::unordered_set<std::string> unused;
  const Quantization* default_quant = nullptr;
  const std::unordered_map<std::string, Quantization>* overrides = nullptr;
  mx::Dtype dtype = mx::bfloat16;

  mx::array take(const std::string& key);
  bool has(const std::string& key) const;
  Linear bind_linear(const std::string& path);
  Embedding bind_embed(const std::string& path);
};

void expect_consumed(WeightBag& bag);

void eval_linear(std::vector<mx::array>& to_eval, const Linear& linear);
void eval_embed(std::vector<mx::array>& to_eval, const Embedding& embed);

mx::array silu(const mx::array& x);
mx::array swiglu(const mx::array& gate, const mx::array& x);
mx::array rms_norm(
    const mx::array& x,
    const std::optional<mx::array>& weight,
    float eps);

Quantization quant_for(
    const Quantization& fallback,
    const std::unordered_map<std::string, Quantization>& overrides,
    const std::string& path);

// mlx_lm recovers bits from the packed last axis when the config does not
// name that path. group_size stays the value already chosen for the path.
void infer_affine_bits(
    Quantization& quant,
    const mx::array& weight,
    const mx::array& scales);

} // namespace chat
