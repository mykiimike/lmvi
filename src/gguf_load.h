// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "llama.h"
#include "mlx/mlx.h"

namespace chat {

struct GgufTensorInfo {
  std::string name;
  uint32_t type = 0;
  std::vector<uint64_t> dims; // GGML order
  uint64_t offset = 0;
};

struct GgufFileInfo {
  std::unordered_map<std::string, mx::GGUFMetaData> meta;
  std::vector<GgufTensorInfo> tensors;
  uint64_t alignment = 32;
  uint64_t data_offset = 0;
};

GgufFileInfo read_gguf_info(const std::string& path);

int gguf_meta_int(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key,
    int fallback,
    bool required = false);
float gguf_meta_float(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key,
    float fallback);
bool gguf_meta_bool(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key,
    bool fallback);
std::string gguf_meta_string(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key);
const std::vector<std::string>* gguf_meta_strings(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key);
std::vector<int> gguf_meta_ints(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key);
std::vector<float> gguf_meta_floats(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key);

// True when every tensor type is one this example can decode.
bool gguf_example_supported(const GgufFileInfo& info, std::string* why);

// Load tensors one at a time. Exact ggml types are packed into MLX affine
// layout. Types whose native group size is 16 are re-quantized.
std::unordered_map<std::string, mx::array> load_gguf_weights(
    const std::string& path,
    const GgufFileInfo& info);

// Map llama.cpp tensor names onto the llama-like HF names and undo the
// llama Q/K RoPE permutation.
void prepare_gguf_llama_weights(
    LlamaConfig& cfg,
    const std::string& arch,
    const GgufFileInfo& info,
    std::unordered_map<std::string, mx::array>& weights,
    std::optional<mx::array>& rope_freqs);

} // namespace chat
