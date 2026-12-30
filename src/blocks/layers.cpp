// Copyright © 2026 Michael Vergoz

#include "layers.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace chat {
namespace {

constexpr int kKVCacheStep = 256;

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
      s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool contains(const std::string& s, const std::string& part) {
  return s.find(part) != std::string::npos;
}

} // namespace

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error(msg);
}

std::string read_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    fail("Failed to read " + path.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

mx::Dtype parse_dtype(const std::string& name) {
  if (name == "bfloat16") {
    return mx::bfloat16;
  }
  if (name == "float16") {
    return mx::float16;
  }
  if (name == "float32") {
    return mx::float32;
  }
  fail("Unsupported dtype: " + name);
}

void read_eos(const json& node, std::vector<int>& out) {
  if (!node.contains("eos_token_id")) {
    return;
  }
  const auto& e = node["eos_token_id"];
  if (e.is_number_integer()) {
    out.push_back(e.get<int>());
  } else if (e.is_array()) {
    for (const auto& v : e) {
      out.push_back(v.get<int>());
    }
  }
}

Quantization parse_quant_obj(const json& q, const Quantization& fallback) {
  Quantization out = fallback;
  if (q.is_boolean()) {
    out.enabled = q.get<bool>();
    return out;
  }
  if (!q.is_object()) {
    fail("Invalid quantization entry");
  }
  if (q.contains("group_size")) {
    out.group_size = q["group_size"].get<int>();
  }
  if (q.contains("bits")) {
    out.bits = q["bits"].get<int>();
  }
  if (q.contains("mode")) {
    out.mode = q["mode"].get<std::string>();
  }
  out.enabled = true;
  return out;
}

namespace {

json find_quantization(const json& root, const json& text) {
  json q = json::object();
  if (root.contains("quantization")) {
    q = root["quantization"];
  } else if (root.contains("quantization_config")) {
    q = root["quantization_config"];
  } else if (text.contains("quantization")) {
    q = text["quantization"];
  } else if (text.contains("quantization_config")) {
    q = text["quantization_config"];
  }
  return q;
}

} // namespace

void refuse_foreign_quantization(const json& root, const json& text) {
  json q = find_quantization(root, text);
  if (q.contains("quant_method")) {
    std::string method = q["quant_method"].get<std::string>();
    if (method != "mlx") {
      fail(
          "quantization_config.quant_method '" + method +
          "' is not an MLX quantization. Convert the weights to an MLX "
          "checkpoint (for example with mlx_lm.convert) and retry.");
    }
  }
}

void parse_quantization(
    const json& root,
    const json& text,
    Quantization& default_quant,
    std::unordered_map<std::string, Quantization>& overrides) {
  refuse_foreign_quantization(root, text);
  json q = find_quantization(root, text);
  if (q.empty()) {
    default_quant.enabled = false;
    return;
  }
  default_quant.group_size = q.value("group_size", 64);
  default_quant.bits = q.value("bits", 8);
  default_quant.mode = q.value("mode", std::string("affine"));
  default_quant.enabled = true;
  if (default_quant.mode != "affine" && default_quant.mode != "mxfp4" &&
      default_quant.mode != "mxfp8" && default_quant.mode != "nvfp4") {
    fail("Unsupported quantization mode: " + default_quant.mode);
  }
  for (auto it = q.begin(); it != q.end(); ++it) {
    if (it.key() == "group_size" || it.key() == "bits" || it.key() == "mode" ||
        it.key() == "quant_method") {
      continue;
    }
    overrides[it.key()] = parse_quant_obj(it.value(), default_quant);
  }
}

mx::array Linear::operator()(const mx::array& x) const {
  mx::array y = scales.has_value() && quant.enabled
      ? mx::quantized_matmul(
            x,
            weight,
            *scales,
            biases,
            true,
            quant.group_size,
            quant.bits,
            quant.mode,
            global_scale)
      : mx::matmul(x, mx::transpose(weight));
  if (bias.has_value()) {
    y = y + *bias;
  }
  return y;
}

mx::array Embedding::encode(const mx::array& tokens) const {
  if (scales.has_value() && quant.enabled) {
    auto ww = mx::take(weight, tokens, 0);
    auto ss = mx::take(*scales, tokens, 0);
    std::optional<mx::array> bb = std::nullopt;
    if (biases.has_value()) {
      bb = mx::take(*biases, tokens, 0);
    }
    return mx::dequantize(
        ww,
        ss,
        bb,
        quant.group_size,
        quant.bits,
        quant.mode,
        global_scale,
        dtype);
  }
  return mx::take(weight, tokens, 0);
}

mx::array Embedding::as_linear(const mx::array& x) const {
  if (scales.has_value() && quant.enabled) {
    return mx::quantized_matmul(
        x,
        weight,
        *scales,
        biases,
        true,
        quant.group_size,
        quant.bits,
        quant.mode,
        global_scale);
  }
  return mx::matmul(x, mx::transpose(weight));
}

void kv_update(LayerCache& cache, mx::array& keys, mx::array& values) {
  int prev = cache.offset;
  int steps = keys.shape(2);
  if (!cache.keys.has_value() || (prev + steps) > cache.keys->shape(2)) {
    int B = keys.shape(0);
    int n_kv = keys.shape(1);
    int k_dim = keys.shape(3);
    int v_dim = values.shape(3);
    int n_steps = (kKVCacheStep + steps - 1) / kKVCacheStep;
    mx::array new_k =
        mx::zeros({B, n_kv, n_steps * kKVCacheStep, k_dim}, keys.dtype());
    mx::array new_v =
        mx::zeros({B, n_kv, n_steps * kKVCacheStep, v_dim}, values.dtype());
    if (cache.keys.has_value()) {
      mx::array old_k = *cache.keys;
      mx::array old_v = *cache.values;
      if (prev % kKVCacheStep != 0) {
        old_k = mx::slice(old_k, {0, 0, 0, 0}, {B, n_kv, prev, k_dim});
        old_v = mx::slice(old_v, {0, 0, 0, 0}, {B, n_kv, prev, v_dim});
      }
      cache.keys = mx::concatenate({old_k, new_k}, 2);
      cache.values = mx::concatenate({old_v, new_v}, 2);
    } else {
      cache.keys = new_k;
      cache.values = new_v;
    }
  }
  cache.offset += steps;
  int B = keys.shape(0);
  int n_kv = keys.shape(1);
  cache.keys = mx::slice_update(
      *cache.keys,
      keys,
      {0, 0, prev, 0},
      {B, n_kv, cache.offset, keys.shape(3)});
  cache.values = mx::slice_update(
      *cache.values,
      values,
      {0, 0, prev, 0},
      {B, n_kv, cache.offset, values.shape(3)});
  keys = mx::slice(
      *cache.keys, {0, 0, 0, 0}, {B, n_kv, cache.offset, keys.shape(3)});
  values = mx::slice(
      *cache.values, {0, 0, 0, 0}, {B, n_kv, cache.offset, values.shape(3)});
}

void load_safetensors_dir(
    const fs::path& model_dir,
    std::unordered_map<std::string, mx::array>& weights,
    std::string (*remap)(std::string)) {
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(model_dir)) {
    auto name = entry.path().filename().string();
    if (entry.path().extension() != ".safetensors") {
      continue;
    }
    if (name.find("mmproj") != std::string::npos) {
      continue;
    }
    files.push_back(entry.path());
  }
  if (files.empty()) {
    fail("No safetensors found in " + model_dir.string());
  }
  std::sort(files.begin(), files.end());
  for (const auto& file : files) {
    auto loaded = mx::load_safetensors(file.string());
    for (auto& [k, v] : loaded.first) {
      std::string key = remap ? remap(k) : k;
      if (key.empty()) {
        continue;
      }
      weights.insert_or_assign(key, v);
    }
  }
}

bool is_harmless_weight(const std::string& key) {
  if (contains(key, "rotary_emb.inv_freq") || ends_with(key, ".inv_freq") ||
      key == "inv_freq") {
    return true;
  }
  if (contains(key, "vision_tower") || contains(key, "model.visual") ||
      contains(key, "visual.") || contains(key, "multi_modal_projector")) {
    return true;
  }
  if (contains(key, "mtp.") || key.rfind("mtp.", 0) == 0) {
    return true;
  }
  return false;
}

mx::array WeightBag::take(const std::string& key) {
  auto it = weights.find(key);
  if (it == weights.end()) {
    fail("Missing language-model weight: " + key);
  }
  unused.erase(key);
  return it->second;
}

bool WeightBag::has(const std::string& key) const {
  return weights.find(key) != weights.end();
}

Quantization quant_for(
    const Quantization& fallback,
    const std::unordered_map<std::string, Quantization>& overrides,
    const std::string& path) {
  auto it = overrides.find(path);
  if (it != overrides.end()) {
    return it->second;
  }
  return fallback;
}

void infer_affine_bits(
    Quantization& quant,
    const mx::array& weight,
    const mx::array& scales) {
  if (quant.mode != "affine" || quant.group_size <= 0) {
    return;
  }
  int groups = scales.shape(-1);
  int packed = weight.shape(-1);
  int in_dims = groups * quant.group_size;
  if (in_dims <= 0 || (packed * 32) % in_dims != 0) {
    return;
  }
  int bits = (packed * 32) / in_dims;
  if (bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
      bits == 8) {
    quant.bits = bits;
  }
}

Linear WeightBag::bind_linear(const std::string& path) {
  Linear linear;
  linear.weight = take(path + ".weight");
  linear.quant = quant_for(*default_quant, *overrides, path);
  bool named = overrides && overrides->find(path) != overrides->end();
  if (has(path + ".scales")) {
    linear.scales = take(path + ".scales");
    linear.quant.enabled = true;
    if (!named) {
      infer_affine_bits(linear.quant, linear.weight, *linear.scales);
    }
    if (has(path + ".biases")) {
      linear.biases = take(path + ".biases");
    }
    if (has(path + ".global_scale")) {
      linear.global_scale = take(path + ".global_scale");
    }
  } else if (has(path + ".bias")) {
    linear.bias = take(path + ".bias");
  }
  if (has(path + ".bias") && linear.scales.has_value()) {
    linear.bias = take(path + ".bias");
  }
  return linear;
}

Embedding WeightBag::bind_embed(const std::string& path) {
  Embedding embed;
  embed.weight = take(path + ".weight");
  embed.quant = quant_for(*default_quant, *overrides, path);
  embed.dtype = dtype;
  bool named = overrides && overrides->find(path) != overrides->end();
  if (has(path + ".scales")) {
    embed.scales = take(path + ".scales");
    embed.quant.enabled = true;
    if (!named) {
      infer_affine_bits(embed.quant, embed.weight, *embed.scales);
    }
    if (has(path + ".biases")) {
      embed.biases = take(path + ".biases");
    }
    if (has(path + ".global_scale")) {
      embed.global_scale = take(path + ".global_scale");
    }
  }
  return embed;
}

void expect_consumed(WeightBag& bag) {
  std::vector<std::string> leftover;
  for (const auto& key : bag.unused) {
    if (!is_harmless_weight(key)) {
      leftover.push_back(key);
    }
  }
  if (!leftover.empty()) {
    std::sort(leftover.begin(), leftover.end());
    std::string msg = "Unexpected language-model weights:";
    for (const auto& k : leftover) {
      msg += "\n  " + k;
    }
    fail(msg);
  }
}

void eval_linear(std::vector<mx::array>& to_eval, const Linear& linear) {
  to_eval.push_back(linear.weight);
  if (linear.scales) {
    to_eval.push_back(*linear.scales);
  }
  if (linear.biases) {
    to_eval.push_back(*linear.biases);
  }
  if (linear.bias) {
    to_eval.push_back(*linear.bias);
  }
  if (linear.global_scale) {
    to_eval.push_back(*linear.global_scale);
  }
}

void eval_embed(std::vector<mx::array>& to_eval, const Embedding& embed) {
  to_eval.push_back(embed.weight);
  if (embed.scales) {
    to_eval.push_back(*embed.scales);
  }
  if (embed.biases) {
    to_eval.push_back(*embed.biases);
  }
  if (embed.global_scale) {
    to_eval.push_back(*embed.global_scale);
  }
}

mx::array silu(const mx::array& x) {
  static auto fn = mx::compile(
      [](const std::vector<mx::array>& ins) -> std::vector<mx::array> {
        return {ins[0] * mx::sigmoid(ins[0])};
      },
      true);
  return fn({x})[0];
}

mx::array swiglu(const mx::array& gate, const mx::array& x) {
  static auto fn = mx::compile(
      [](const std::vector<mx::array>& ins) -> std::vector<mx::array> {
        return {silu(ins[0]) * ins[1]};
      },
      true);
  return fn({gate, x})[0];
}

mx::array rms_norm(
    const mx::array& x,
    const std::optional<mx::array>& weight,
    float eps) {
  return mx::fast::rms_norm(x, weight, eps);
}

std::vector<mx::array> ModelCache::arrays() const {
  std::vector<mx::array> out;
  for (const auto& layer : layers) {
    if (layer.keys.has_value()) {
      out.push_back(*layer.keys);
      out.push_back(*layer.values);
    }
    if (layer.conv_state.has_value()) {
      out.push_back(*layer.conv_state);
    }
    if (layer.ssm_state.has_value()) {
      out.push_back(*layer.ssm_state);
    }
    if (layer.indexer_keys.has_value()) {
      out.push_back(*layer.indexer_keys);
      out.push_back(*layer.indexer_values);
    }
    if (layer.ple_conv_state.has_value()) {
      out.push_back(*layer.ple_conv_state);
    }
    if (layer.ngram_history.has_value()) {
      out.push_back(*layer.ngram_history);
    }
  }
  return out;
}

} // namespace chat
