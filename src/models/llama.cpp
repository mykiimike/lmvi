// Copyright © 2026 Michael Vergoz

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "gguf_load.h"
#include "moe.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace chat {
namespace {

bool is_moe_config(const json& text) {
  std::string t = text.value("model_type", "");
  if (t.find("moe") != std::string::npos) {
    return true;
  }
  if (text.value("num_experts", 0) > 0 ||
      text.value("num_local_experts", 0) > 0 ||
      text.value("moe_intermediate_size", 0) > 0 ||
      text.value("n_routed_experts", 0) > 0) {
    return true;
  }
  return false;
}

std::string rope_type_of(const json& rope) {
  if (rope.contains("rope_type") && rope["rope_type"].is_string()) {
    return rope["rope_type"].get<std::string>();
  }
  if (rope.contains("type") && rope["type"].is_string()) {
    return rope["type"].get<std::string>();
  }
  return "default";
}

void apply_rope_config(LlamaConfig& cfg, const json& text, const json& root) {
  json rope = json::object();
  if (text.contains("rope_parameters") && text["rope_parameters"].is_object()) {
    rope = text["rope_parameters"];
  } else if (
      text.contains("rope_scaling") && text["rope_scaling"].is_object()) {
    rope = text["rope_scaling"];
  } else if (
      root.contains("rope_scaling") && root["rope_scaling"].is_object()) {
    rope = root["rope_scaling"];
  }
  cfg.rope_theta = text.value(
      "rope_theta",
      rope.value("rope_theta", root.value("rope_theta", cfg.rope_theta)));
  cfg.rope_traditional =
      text.value("rope_traditional", root.value("rope_traditional", false));
  if (rope.empty()) {
    cfg.rope_type = "default";
    cfg.rope_scale = 1.0f;
    return;
  }
  cfg.rope_scaling = rope;
  cfg.rope_type = rope_type_of(rope);
  if (cfg.rope_type == "default" || cfg.rope_type == "linear") {
    if (cfg.rope_type == "linear") {
      if (!rope.contains("factor")) {
        fail("linear RoPE scaling requires a factor");
      }
      cfg.rope_scale = 1.0f / rope["factor"].get<float>();
    } else {
      cfg.rope_scale = 1.0f;
    }
    return;
  }
  if (cfg.rope_type == "llama3") {
    cfg.rope_scale = 1.0f;
    return;
  }
  fail(
      "Unsupported RoPE type '" + cfg.rope_type +
      "'. Supported types: default, linear, llama3.");
}

mx::array llama3_freqs(const LlamaConfig& cfg) {
  const json& sc = cfg.rope_scaling;
  float factor = sc.at("factor").get<float>();
  float low_freq_factor = sc.value("low_freq_factor", 1.0f);
  float high_freq_factor = sc.value("high_freq_factor", 4.0f);
  float old_context_len = sc.value("original_max_position_embeddings", 8192.0f);
  float low_freq_wavelen = old_context_len / low_freq_factor;
  float high_freq_wavelen = old_context_len / high_freq_factor;

  int dims = cfg.head_dim;
  std::vector<float> freqs(static_cast<size_t>(dims / 2));
  for (int i = 0; i < dims / 2; ++i) {
    float freq =
        std::pow(cfg.rope_theta, (2.0f * i) / static_cast<float>(dims));
    float wavelen = 2.0f * static_cast<float>(M_PI) * freq;
    if (wavelen > low_freq_wavelen) {
      freq *= factor;
    } else if (wavelen > high_freq_wavelen) {
      float smooth = (old_context_len / wavelen - low_freq_factor) /
          (high_freq_factor - low_freq_factor);
      freq = freq / ((1.0f - smooth) / factor + smooth);
    }
    freqs[static_cast<size_t>(i)] = freq;
  }
  return mx::array(freqs.begin(), {dims / 2}, mx::float32);
}

void check_llama_like_type(const std::string& model_type) {
  if (model_type == "llama" || model_type == "mistral" ||
      model_type == "qwen2" || model_type == "qwen3") {
    return;
  }
  fail("Internal error: not a llama-like model_type '" + model_type + "'");
}

std::string strip_model_prefix(std::string key) {
  if (key.rfind("model.language_model.", 0) == 0) {
    key.replace(0, std::string("model.language_model.").size(), "model.");
  } else if (key.rfind("language_model.model.", 0) == 0) {
    key.replace(0, std::string("language_model.model.").size(), "model.");
  } else if (key.rfind("language_model.", 0) == 0) {
    key = "model." + key.substr(std::string("language_model.").size());
  }
  if (key.rfind("model.", 0) != 0 && key.rfind("lm_head.", 0) != 0) {
    key = "model." + key;
  }
  return key;
}

} // namespace

LlamaConfig parse_llama_config(const fs::path& model_dir) {
  json root = json::parse(read_file(model_dir / "config.json"));
  json text = root.contains("text_config") ? root["text_config"] : root;
  std::string model_type =
      root.value("model_type", text.value("model_type", ""));
  bool qwen3_moe = model_type == "qwen3_moe" ||
      text.value("model_type", "") == "qwen3_moe";
  if (!qwen3_moe && (is_moe_config(text) || is_moe_config(root))) {
    fail(
        "Mixture-of-experts model_type '" + model_type +
        "' is not supported yet");
  }
  if (!qwen3_moe) {
    check_llama_like_type(model_type);
  }

  LlamaConfig cfg;
  cfg.model_type = qwen3_moe ? "qwen3_moe" : model_type;
  cfg.hidden_size = text.at("hidden_size").get<int>();
  cfg.intermediate_size = qwen3_moe ? text.value("intermediate_size", 0)
                                   : text.at("intermediate_size").get<int>();
  cfg.num_hidden_layers = text.at("num_hidden_layers").get<int>();
  cfg.num_attention_heads = text.at("num_attention_heads").get<int>();
  cfg.num_key_value_heads =
      text.value("num_key_value_heads", cfg.num_attention_heads);
  cfg.vocab_size = text.at("vocab_size").get<int>();
  cfg.rms_norm_eps = text.value("rms_norm_eps", 1e-5f);
  if (model_type == "qwen2" || model_type == "qwen3" || qwen3_moe) {
    cfg.rms_norm_eps = text.value("rms_norm_eps", 1e-6f);
  }
  cfg.tie_word_embeddings = text.value(
      "tie_word_embeddings", root.value("tie_word_embeddings", true));
  if (model_type == "qwen2") {
    cfg.attention_bias = text.value("attention_bias", true);
    cfg.rope_theta = 1000000.0f;
  } else {
    cfg.attention_bias = text.value("attention_bias", false);
  }
  cfg.mlp_bias = text.value("mlp_bias", false);
  cfg.qk_norm = (model_type == "qwen3" || qwen3_moe);
  if (qwen3_moe) {
    cfg.num_experts = text.at("num_experts").get<int>();
    cfg.num_experts_per_tok = text.at("num_experts_per_tok").get<int>();
    cfg.decoder_sparse_step = text.value("decoder_sparse_step", 1);
    cfg.moe_intermediate_size = text.at("moe_intermediate_size").get<int>();
    cfg.norm_topk_prob = text.value("norm_topk_prob", false);
    if (text.contains("mlp_only_layers") && text["mlp_only_layers"].is_array()) {
      for (const auto& v : text["mlp_only_layers"]) {
        cfg.mlp_only_layers.push_back(v.get<int>());
      }
    }
    cfg.attention_bias = text.value("attention_bias", false);
    cfg.rope_theta = text.value("rope_theta", 1000000.0f);
  }
  if (text.contains("head_dim") && !text["head_dim"].is_null()) {
    cfg.head_dim = text["head_dim"].get<int>();
  } else {
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
  }
  cfg.max_position_embeddings = text.value(
      "max_position_embeddings", root.value("max_position_embeddings", 32768));
  cfg.max_window_layers =
      text.value("max_window_layers", cfg.num_hidden_layers);
  if (text.contains("layer_types") && text["layer_types"].is_array()) {
    cfg.sliding_layers.assign(static_cast<size_t>(cfg.num_hidden_layers), 0);
    int n = static_cast<int>(text["layer_types"].size());
    if (n != cfg.num_hidden_layers) {
      fail("layer_types length does not match num_hidden_layers");
    }
    for (int i = 0; i < n; ++i) {
      std::string kind = text["layer_types"][i].get<std::string>();
      cfg.sliding_layers[static_cast<size_t>(i)] =
          kind == "sliding_attention" ? 1 : 0;
    }
  }
  bool use_sliding = true;
  if (model_type == "qwen2" || model_type == "qwen3" || qwen3_moe) {
    // Absent use_sliding_window means false for these families.
    use_sliding = text.value("use_sliding_window", false);
  }
  if (use_sliding && text.contains("sliding_window") &&
      !text["sliding_window"].is_null()) {
    cfg.sliding_window = text["sliding_window"].get<int>();
  } else {
    cfg.sliding_window = 0;
  }
  if (cfg.sliding_layers.empty()) {
    cfg.sliding_layers.assign(static_cast<size_t>(cfg.num_hidden_layers), 0);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
      bool sliding = cfg.sliding_window > 0;
      if ((model_type == "qwen2" || model_type == "qwen3" || qwen3_moe) &&
          i < cfg.max_window_layers) {
        sliding = false;
      }
      cfg.sliding_layers[static_cast<size_t>(i)] = sliding ? 1 : 0;
    }
  } else if (cfg.sliding_window <= 0) {
    std::fill(cfg.sliding_layers.begin(), cfg.sliding_layers.end(), 0);
  }
  if (text.contains("dtype") && text["dtype"].is_string()) {
    cfg.dtype = parse_dtype(text["dtype"].get<std::string>());
  } else if (text.contains("torch_dtype") && text["torch_dtype"].is_string()) {
    cfg.dtype = parse_dtype(text["torch_dtype"].get<std::string>());
  }
  if (text.contains("hidden_act") && text["hidden_act"].is_string()) {
    std::string act = text["hidden_act"].get<std::string>();
    if (act != "silu" && act != "swish") {
      fail("Unsupported hidden_act '" + act + "'; expected silu");
    }
  }
  apply_rope_config(cfg, text, root);

  read_eos(text, cfg.eos_token_ids);
  read_eos(root, cfg.eos_token_ids);
  fs::path gen = model_dir / "generation_config.json";
  if (fs::exists(gen)) {
    json g = json::parse(read_file(gen));
    read_eos(g, cfg.eos_token_ids);
  }
  parse_quantization(root, text, cfg.default_quant, cfg.quant_overrides);

  if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
    fail("num_attention_heads must be divisible by num_key_value_heads");
  }
  if (cfg.sliding_window < 0) {
    fail("sliding_window must be >= 0");
  }
  return cfg;
}

LlamaConfig parse_llama_gguf_config(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta) {
  std::string arch = gguf_meta_string(meta, "general.architecture");
  if (arch.empty()) {
    fail("GGUF metadata missing general.architecture");
  }
  LlamaConfig cfg;
  if (arch == "llama" || arch == "mistral") {
    cfg.model_type = (arch == "mistral") ? "mistral" : "llama";
    cfg.rope_theta = 10000.0f;
    cfg.rms_norm_eps = 1e-5f;
  } else if (arch == "qwen2") {
    cfg.model_type = "qwen2";
    cfg.attention_bias = true;
    cfg.rope_theta = 1000000.0f;
    cfg.rms_norm_eps = 1e-6f;
  } else if (arch == "qwen3") {
    cfg.model_type = "qwen3";
    cfg.qk_norm = true;
    cfg.rope_theta = 1000000.0f;
    cfg.rms_norm_eps = 1e-6f;
  } else if (arch == "qwen3moe") {
    cfg.model_type = "qwen3_moe";
    cfg.qk_norm = true;
    cfg.rope_theta = 1000000.0f;
    cfg.rms_norm_eps = 1e-6f;
  } else if (arch.find("moe") != std::string::npos) {
    fail(
        "Mixture-of-experts GGUF architecture '" + arch +
        "' is not supported yet");
  } else {
    fail(
        "Unsupported GGUF architecture '" + arch +
        "'. Supported: llama, mistral, qwen2, qwen3, qwen3moe.");
  }

  std::string p = arch + ".";
  int experts = gguf_meta_int(meta, p + "expert_count", 0, false);
  if (arch != "qwen3moe" && experts > 0) {
    fail(
        "Mixture-of-experts GGUF architecture '" + arch +
        "' is not supported yet");
  }
  if (arch == "qwen3moe") {
    cfg.num_experts = experts;
    cfg.num_experts_per_tok =
        gguf_meta_int(meta, p + "expert_used_count", 0, true);
    cfg.moe_intermediate_size = gguf_meta_int(
        meta, p + "expert_feed_forward_length", 0, true);
    cfg.decoder_sparse_step = 1;
    cfg.norm_topk_prob = gguf_meta_bool(meta, p + "norm_top_k_prob", true);
    if (cfg.num_experts <= 0 || cfg.num_experts_per_tok <= 0) {
      fail("GGUF qwen3moe is missing expert_count or expert_used_count");
    }
  }
  cfg.hidden_size = gguf_meta_int(meta, p + "embedding_length", 0, true);
  cfg.num_hidden_layers = gguf_meta_int(meta, p + "block_count", 0, true);
  cfg.num_attention_heads =
      gguf_meta_int(meta, p + "attention.head_count", 0, true);
  cfg.num_key_value_heads = gguf_meta_int(
      meta, p + "attention.head_count_kv", cfg.num_attention_heads, false);
  cfg.intermediate_size = gguf_meta_int(
      meta, p + "feed_forward_length", cfg.moe_intermediate_size, arch != "qwen3moe");
  cfg.max_position_embeddings =
      gguf_meta_int(meta, p + "context_length", 32768, false);
  cfg.head_dim = gguf_meta_int(
      meta,
      p + "attention.key_length",
      cfg.hidden_size / cfg.num_attention_heads,
      false);
  cfg.rms_norm_eps = gguf_meta_float(
      meta, p + "attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
  cfg.rope_theta = gguf_meta_float(meta, p + "rope.freq_base", cfg.rope_theta);
  int sliding = gguf_meta_int(meta, p + "attention.sliding_window", 0, false);
  cfg.max_window_layers = gguf_meta_int(
      meta, p + "attention.max_window_layers", cfg.num_hidden_layers, false);
  bool use_sliding = true;
  if (cfg.model_type == "qwen2" || cfg.model_type == "qwen3" ||
      cfg.model_type == "qwen3_moe") {
    // Absent use_sliding_window means false, same as the HF configs.
    use_sliding = gguf_meta_bool(meta, p + "use_sliding_window", false) ||
        gguf_meta_bool(meta, p + "attention.use_sliding_window", false);
  }
  cfg.sliding_window = (use_sliding && sliding > 0) ? sliding : 0;
  cfg.vocab_size = gguf_meta_int(meta, p + "vocab_size", 0, false);
  cfg.sliding_layers.assign(static_cast<size_t>(cfg.num_hidden_layers), 0);
  if (cfg.sliding_window > 0) {
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
      bool layer_sliding = true;
      if ((cfg.model_type == "qwen2" || cfg.model_type == "qwen3" ||
           cfg.model_type == "qwen3_moe") &&
          i < cfg.max_window_layers) {
        layer_sliding = false;
      }
      cfg.sliding_layers[static_cast<size_t>(i)] = layer_sliding ? 1 : 0;
    }
  }

  std::string rope_scale_type = gguf_meta_string(meta, p + "rope.scaling.type");
  if (!rope_scale_type.empty() && rope_scale_type != "none") {
    if (rope_scale_type == "linear") {
      float factor = gguf_meta_float(meta, p + "rope.scaling.factor", 1.0f);
      cfg.rope_type = "linear";
      cfg.rope_scale = 1.0f / factor;
    } else if (rope_scale_type != "yarn") {
      // llama3 scaling is stored as rope_freqs.weight, not as a type string.
      fail("Unsupported GGUF RoPE scaling type: " + rope_scale_type);
    } else {
      fail("Unsupported GGUF RoPE scaling type: yarn");
    }
  }

  int eos = gguf_meta_int(meta, "tokenizer.ggml.eos_token_id", -1, false);
  if (eos >= 0) {
    cfg.eos_token_ids.push_back(eos);
  }
  int eot = gguf_meta_int(meta, "tokenizer.ggml.eot_token_id", -1, false);
  if (eot >= 0) {
    cfg.eos_token_ids.push_back(eot);
  }
  int eom = gguf_meta_int(meta, "tokenizer.ggml.eom_token_id", -1, false);
  if (eom >= 0) {
    cfg.eos_token_ids.push_back(eom);
  }
  cfg.default_quant.enabled = false;
  cfg.tie_word_embeddings = true;
  return cfg;
}

mx::array LlamaModel::apply_rope(const mx::array& x, int offset) const {
  if (has_rope_freqs_) {
    return mx::fast::rope(
        x,
        config_.head_dim,
        config_.rope_traditional,
        std::nullopt,
        1.0f,
        offset,
        rope_freqs_);
  }
  return mx::fast::rope(
      x,
      config_.head_dim,
      config_.rope_traditional,
      config_.rope_theta,
      config_.rope_scale,
      offset);
}

LlamaModel LlamaModel::load_safetensors(const std::string& model_dir) {
  LlamaConfig cfg = parse_llama_config(model_dir);
  std::unordered_map<std::string, mx::array> weights;
  load_safetensors_dir(model_dir, weights, nullptr);
  std::unordered_map<std::string, mx::array> remapped;
  for (auto& [k, v] : weights) {
    if (is_harmless_weight(k)) {
      continue;
    }
    remapped.emplace(strip_model_prefix(k), std::move(v));
  }
  if (cfg.tie_word_embeddings) {
    remapped.erase("lm_head.weight");
    remapped.erase("lm_head.scales");
    remapped.erase("lm_head.biases");
    remapped.erase("lm_head.bias");
  }
  if (cfg.num_experts > 0) {
    sanitize_moe_weights(remapped, cfg.num_experts);
  }
  return load_gguf(cfg, std::move(remapped), std::nullopt);
}

LlamaModel LlamaModel::load_gguf(
    LlamaConfig cfg,
    std::unordered_map<std::string, mx::array> weights,
    std::optional<mx::array> rope_freqs) {
  LlamaModel model;
  model.config_ = std::move(cfg);

  if (weights.find("lm_head.weight") != weights.end() ||
      weights.find("lm_head.scales") != weights.end()) {
    model.config_.tie_word_embeddings = false;
  }
  if (weights.find("model.embed_tokens.weight") == weights.end()) {
    fail("Missing language-model weight: model.embed_tokens.weight");
  }

  WeightBag bag;
  bag.weights = std::move(weights);
  bag.default_quant = &model.config_.default_quant;
  bag.overrides = &model.config_.quant_overrides;
  bag.dtype = model.config_.dtype;
  for (const auto& [k, _] : bag.weights) {
    bag.unused.insert(k);
  }

  const auto& c = model.config_;
  model.embed_ = bag.bind_embed("model.embed_tokens");
  model.norm_ = bag.take("model.norm.weight");
  if (!c.tie_word_embeddings) {
    model.lm_head_ = bag.bind_linear("lm_head");
  }
  if (rope_freqs.has_value()) {
    model.rope_freqs_ = *rope_freqs;
    model.has_rope_freqs_ = true;
  } else if (c.rope_type == "llama3") {
    model.rope_freqs_ = llama3_freqs(c);
    model.has_rope_freqs_ = true;
  }

  model.layers_.resize(c.num_hidden_layers);
  for (int i = 0; i < c.num_hidden_layers; ++i) {
    Layer& layer = model.layers_[static_cast<size_t>(i)];
    std::string lp = "model.layers." + std::to_string(i) + ".";
    layer.input_layernorm = bag.take(lp + "input_layernorm.weight");
    layer.post_attention_layernorm =
        bag.take(lp + "post_attention_layernorm.weight");
    layer.q_proj = bag.bind_linear(lp + "self_attn.q_proj");
    layer.k_proj = bag.bind_linear(lp + "self_attn.k_proj");
    layer.v_proj = bag.bind_linear(lp + "self_attn.v_proj");
    layer.o_proj = bag.bind_linear(lp + "self_attn.o_proj");
    if (c.qk_norm) {
      layer.q_norm = bag.take(lp + "self_attn.q_norm.weight");
      layer.k_norm = bag.take(lp + "self_attn.k_norm.weight");
    }
    bool sparse = c.num_experts > 0 &&
        (i + 1) % std::max(c.decoder_sparse_step, 1) == 0 &&
        std::find(
            c.mlp_only_layers.begin(), c.mlp_only_layers.end(), i) ==
            c.mlp_only_layers.end();
    layer.is_moe = sparse;
    if (sparse) {
      layer.moe.top_k = c.num_experts_per_tok;
      layer.moe.norm_topk_prob = c.norm_topk_prob;
      layer.moe.softmax_before_topk = true;
      layer.moe.gate = bag.bind_linear(lp + "mlp.gate");
      layer.moe.switch_mlp.gate_proj =
          bind_switch(bag, lp + "mlp.switch_mlp.gate_proj");
      layer.moe.switch_mlp.up_proj =
          bind_switch(bag, lp + "mlp.switch_mlp.up_proj");
      layer.moe.switch_mlp.down_proj =
          bind_switch(bag, lp + "mlp.switch_mlp.down_proj");
    } else {
      layer.mlp.gate_proj = bag.bind_linear(lp + "mlp.gate_proj");
      layer.mlp.up_proj = bag.bind_linear(lp + "mlp.up_proj");
      layer.mlp.down_proj = bag.bind_linear(lp + "mlp.down_proj");
    }
  }
  expect_consumed(bag);

  std::vector<mx::array> to_eval;
  eval_embed(to_eval, model.embed_);
  to_eval.push_back(model.norm_);
  if (model.has_rope_freqs_) {
    to_eval.push_back(model.rope_freqs_);
  }
  if (model.lm_head_) {
    eval_linear(to_eval, *model.lm_head_);
  }
  for (const auto& layer : model.layers_) {
    to_eval.push_back(layer.input_layernorm);
    to_eval.push_back(layer.post_attention_layernorm);
    eval_linear(to_eval, layer.q_proj);
    eval_linear(to_eval, layer.k_proj);
    eval_linear(to_eval, layer.v_proj);
    eval_linear(to_eval, layer.o_proj);
    if (layer.q_norm) {
      to_eval.push_back(*layer.q_norm);
    }
    if (layer.k_norm) {
      to_eval.push_back(*layer.k_norm);
    }
    if (layer.is_moe) {
      eval_moe(to_eval, layer.moe);
    } else {
      eval_linear(to_eval, layer.mlp.gate_proj);
      eval_linear(to_eval, layer.mlp.up_proj);
      eval_linear(to_eval, layer.mlp.down_proj);
    }
  }
  mx::eval(to_eval);

  ModelInfo info;
  info.family =
      model.config_.model_type == "qwen3_moe" ? "qwen3_moe" : "llama";
  info.model_type = model.config_.model_type;
  info.num_hidden_layers = model.config_.num_hidden_layers;
  info.intermediate_size = model.config_.num_experts > 0
      ? model.config_.moe_intermediate_size
      : model.config_.intermediate_size;
  if (model.config_.num_experts > 0) {
    info.moe_experts = model.config_.num_experts;
    info.moe_intermediate = model.config_.moe_intermediate_size;
    info.moe_shared = false;
  }
  fill_moe_viewer(info);
  info.max_position_embeddings = model.config_.max_position_embeddings;
  info.vocab_size = model.embed_.weight.shape(0);
  info.eos_token_ids = model.config_.eos_token_ids;
  info.layer_kinds.assign(
      static_cast<size_t>(model.config_.num_hidden_layers), 1u);
  info.layer_labels.assign(
      static_cast<size_t>(model.config_.num_hidden_layers), "full");
  model.info_ = std::move(info);
  return model;
}

ModelCache LlamaModel::make_cache() const {
  ModelCache cache;
  cache.layers.resize(static_cast<size_t>(config_.num_hidden_layers));
  return cache;
}

mx::array LlamaModel::forward(
    const mx::array& tokens,
    ModelCache& cache,
    NeuronProbe* probe) {
  mx::array hidden = embed_.encode(tokens);
  int B = hidden.shape(0);
  int L = hidden.shape(1);
  const auto& cfg = config_;

  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    Layer& layer = layers_[static_cast<size_t>(i)];
    LayerCache& lc = cache.layers[static_cast<size_t>(i)];
    mx::array n1 = rms_norm(hidden, layer.input_layernorm, cfg.rms_norm_eps);

    mx::array queries = layer.q_proj(n1);
    mx::array keys = layer.k_proj(n1);
    mx::array values = layer.v_proj(n1);
    queries =
        mx::reshape(queries, {B, L, cfg.num_attention_heads, cfg.head_dim});
    keys = mx::reshape(keys, {B, L, cfg.num_key_value_heads, cfg.head_dim});
    values = mx::reshape(values, {B, L, cfg.num_key_value_heads, cfg.head_dim});
    if (cfg.qk_norm) {
      queries = rms_norm(queries, layer.q_norm, cfg.rms_norm_eps);
      keys = rms_norm(keys, layer.k_norm, cfg.rms_norm_eps);
    }
    queries = mx::transpose(queries, {0, 2, 1, 3});
    keys = mx::transpose(keys, {0, 2, 1, 3});
    values = mx::transpose(values, {0, 2, 1, 3});

    int offset = lc.offset;
    queries = apply_rope(queries, offset);
    keys = apply_rope(keys, offset);
    kv_update(lc, keys, values);

    float scale = std::pow(static_cast<float>(cfg.head_dim), -0.5f);
    std::string mask_mode = (L == 1) ? "" : "causal";
    int window = -1;
    bool sliding = cfg.sliding_window > 0;
    if (!cfg.sliding_layers.empty()) {
      sliding = cfg.sliding_layers[static_cast<size_t>(i)] != 0;
    }
    if (sliding) {
      window = cfg.sliding_window;
      if (L == 1) {
        mask_mode = "";
      } else {
        mask_mode = "causal";
      }
    }
    mx::array output = mx::fast::scaled_dot_product_attention(
        queries, keys, values, scale, window, mask_mode);
    output = mx::transpose(output, {0, 2, 1, 3});
    output = mx::reshape(output, {B, L, -1});
    hidden = hidden + layer.o_proj(output);

    mx::array n2 =
        rms_norm(hidden, layer.post_attention_layernorm, cfg.rms_norm_eps);
    if (layer.is_moe) {
      MoeTrace trace;
      mx::array y = sparse_moe(layer.moe, n2, probe ? &trace : nullptr);
      if (probe && probe->moe_fn) {
        MoeActs acts;
        acts.indices = trace.indices;
        acts.expert_act = trace.expert_act;
        acts.shared_act = trace.shared_act;
        probe->moe_fn(probe->ctx, i, acts);
      }
      hidden = hidden + y;
    } else {
      mx::array sw = swiglu(layer.mlp.gate_proj(n2), layer.mlp.up_proj(n2));
      if (probe && probe->fn) {
        probe->fn(probe->ctx, i, sw);
      }
      hidden = hidden + layer.mlp.down_proj(sw);
    }
  }
  hidden = rms_norm(hidden, norm_, cfg.rms_norm_eps);
  if (cfg.tie_word_embeddings) {
    return embed_.as_linear(hidden);
  }
  return (*lm_head_)(hidden);
}

} // namespace chat
