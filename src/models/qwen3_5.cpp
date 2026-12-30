// Copyright © 2026 Michael Vergoz

#include "qwen3_5.h"

#include <cmath>
#include <unordered_set>

#include "attention.h"
#include "linear_attention.h"
#include "moe.h"

namespace chat {
namespace {

bool is_linear_layer(const Qwen35Config& cfg, int i) {
  if (!cfg.layer_types.empty()) {
    return cfg.layer_types[i] != "full_attention";
  }
  return (i + 1) % cfg.full_attention_interval != 0;
}

Qwen35Config parse_config(const fs::path& model_dir) {
  json root = json::parse(read_file(model_dir / "config.json"));
  std::string model_type = root.value("model_type", "");
  json text = root.contains("text_config") ? root["text_config"] : root;
  std::string text_type = text.value("model_type", model_type);
  bool moe = model_type == "qwen3_5_moe" || text_type == "qwen3_5_moe" ||
      text_type == "qwen3_5_moe_text" || text.value("num_experts", 0) > 0;
  if (model_type != "qwen3_5" && model_type != "qwen3_5_moe") {
    fail(
        "Unsupported model_type '" + model_type +
        "'; expected qwen3_5 or qwen3_5_moe");
  }

  Qwen35Config cfg;
  cfg.model_type = moe ? "qwen3_5_moe" : model_type;
  cfg.hidden_size = text.at("hidden_size").get<int>();
  cfg.intermediate_size = text.value("intermediate_size", 0);
  if (moe) {
    cfg.num_experts = text.at("num_experts").get<int>();
    cfg.num_experts_per_tok = text.at("num_experts_per_tok").get<int>();
    cfg.moe_intermediate_size = text.at("moe_intermediate_size").get<int>();
    cfg.shared_expert_intermediate_size =
        text.value("shared_expert_intermediate_size", 0);
    cfg.norm_topk_prob = text.value("norm_topk_prob", true);
  }
  cfg.num_hidden_layers = text.at("num_hidden_layers").get<int>();
  cfg.num_attention_heads = text.at("num_attention_heads").get<int>();
  cfg.num_key_value_heads = text.at("num_key_value_heads").get<int>();
  cfg.vocab_size = text.at("vocab_size").get<int>();
  cfg.rms_norm_eps = text.value("rms_norm_eps", 1e-6f);
  cfg.tie_word_embeddings = text.value(
      "tie_word_embeddings", root.value("tie_word_embeddings", true));
  cfg.attention_bias = text.value("attention_bias", false);
  cfg.full_attention_interval = text.value("full_attention_interval", 4);
  cfg.max_position_embeddings = text.value(
      "max_position_embeddings", root.value("max_position_embeddings", 32768));
  cfg.linear_num_value_heads = text.at("linear_num_value_heads").get<int>();
  cfg.linear_num_key_heads = text.at("linear_num_key_heads").get<int>();
  cfg.linear_key_head_dim = text.at("linear_key_head_dim").get<int>();
  cfg.linear_value_head_dim = text.at("linear_value_head_dim").get<int>();
  cfg.linear_conv_kernel_dim = text.value("linear_conv_kernel_dim", 4);
  if (text.contains("head_dim") && !text["head_dim"].is_null()) {
    cfg.head_dim = text["head_dim"].get<int>();
  } else {
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
  }
  if (text.contains("dtype")) {
    cfg.dtype = parse_dtype(text["dtype"].get<std::string>());
  }
  if (text.contains("layer_types")) {
    for (const auto& t : text["layer_types"]) {
      cfg.layer_types.push_back(t.get<std::string>());
    }
    if (static_cast<int>(cfg.layer_types.size()) != cfg.num_hidden_layers) {
      fail("layer_types length does not match num_hidden_layers");
    }
  }

  json rope = text.contains("rope_parameters") ? text["rope_parameters"]
                                               : json::object();
  cfg.partial_rotary_factor = rope.value(
      "partial_rotary_factor", text.value("partial_rotary_factor", 0.25f));
  cfg.rope_theta =
      rope.value("rope_theta", text.value("rope_theta", 100000.0f));
  if (rope.contains("rope_type")) {
    cfg.rope_type = rope["rope_type"].get<std::string>();
  } else if (rope.contains("type")) {
    cfg.rope_type = rope["type"].get<std::string>();
  }
  if (cfg.rope_type != "default" && cfg.rope_type != "linear" &&
      cfg.rope_type != "mrope") {
    fail("Unsupported RoPE type: " + cfg.rope_type);
  }

  read_eos(text, cfg.eos_token_ids);
  read_eos(root, cfg.eos_token_ids);
  fs::path gen = model_dir / "generation_config.json";
  if (fs::exists(gen)) {
    json g = json::parse(read_file(gen));
    read_eos(g, cfg.eos_token_ids);
  }

  parse_quantization(root, text, cfg.default_quant, cfg.quant_overrides);

  if (cfg.linear_num_value_heads % cfg.linear_num_key_heads != 0) {
    fail("linear_num_value_heads must be divisible by linear_num_key_heads");
  }
  return cfg;
}

std::string remap_key(std::string key) {
  if (key.rfind("vision_tower", 0) == 0 || key.rfind("model.visual", 0) == 0) {
    return "";
  }
  if (key.rfind("model.language_model", 0) == 0) {
    key.replace(
        0, std::string("model.language_model").size(), "language_model.model");
  } else if (key.rfind("language_model.", 0) != 0) {
    key = "language_model." + key;
  }
  return key;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
      s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

void sanitize_weights(
    std::unordered_map<std::string, mx::array>& weights,
    const Qwen35Config& cfg) {
  bool has_mtp = false;
  bool has_unsanitized_conv = false;
  for (const auto& [k, v] : weights) {
    if (k.find("mtp.") != std::string::npos) {
      has_mtp = true;
    }
    if (k.find("conv1d.weight") != std::string::npos && v.shape(-1) != 1) {
      has_unsanitized_conv = true;
    }
  }
  bool shift_norms = has_mtp || has_unsanitized_conv;

  std::unordered_map<std::string, mx::array> cleaned;
  cleaned.reserve(weights.size());
  for (auto& [k, v] : weights) {
    if (k.find("mtp.") != std::string::npos) {
      continue;
    }
    if (cfg.tie_word_embeddings &&
        (k == "lm_head.weight" || k == "language_model.lm_head.weight")) {
      continue;
    }
    mx::array w = v;
    if (k.find("conv1d.weight") != std::string::npos && w.shape(-1) != 1) {
      w = mx::moveaxis(w, 2, 1);
    }
    if (shift_norms && w.ndim() == 1 &&
        (ends_with(k, ".input_layernorm.weight") ||
         ends_with(k, ".post_attention_layernorm.weight") ||
         ends_with(k, "model.norm.weight") || ends_with(k, ".q_norm.weight") ||
         ends_with(k, ".k_norm.weight"))) {
      w = w + mx::array(1.0f, w.dtype());
    }
    cleaned.emplace(k, std::move(w));
  }
  weights.swap(cleaned);
  if (cfg.num_experts > 0) {
    sanitize_moe_weights(weights, cfg.num_experts);
  }
}

void load_all_weights(
    const fs::path& model_dir,
    std::unordered_map<std::string, mx::array>& weights) {
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(model_dir)) {
    auto name = entry.path().filename().string();
    if (name.rfind("model", 0) == 0 &&
        entry.path().extension() == ".safetensors") {
      files.push_back(entry.path());
    }
  }
  if (files.empty()) {
    fail("No safetensors found in " + model_dir.string());
  }
  for (const auto& file : files) {
    auto loaded = mx::load_safetensors(file.string());
    for (auto& [k, v] : loaded.first) {
      std::string key = remap_key(k);
      if (key.empty()) {
        continue;
      }
      weights.insert_or_assign(key, v);
    }
  }
}

mx::array
mlp(const MLP& weights, const mx::array& x, int layer, NeuronProbe* probe) {
  mx::array hidden = swiglu(weights.gate_proj(x), weights.up_proj(x));
  if (probe && probe->fn) {
    probe->fn(probe->ctx, layer, hidden);
  }
  return weights.down_proj(hidden);
}

ModelInfo make_info(const Qwen35Config& cfg) {
  ModelInfo info;
  info.family = cfg.num_experts > 0 ? "qwen3_5_moe" : "qwen3_5";
  info.model_type = cfg.model_type;
  info.num_hidden_layers = cfg.num_hidden_layers;
  info.intermediate_size = cfg.num_experts > 0 ? cfg.moe_intermediate_size
                                               : cfg.intermediate_size;
  if (cfg.num_experts > 0) {
    info.moe_experts = cfg.num_experts;
    info.moe_intermediate = cfg.moe_intermediate_size;
    info.moe_shared = cfg.shared_expert_intermediate_size > 0;
  }
  fill_moe_viewer(info);
  info.max_position_embeddings = cfg.max_position_embeddings;
  info.vocab_size = cfg.vocab_size;
  info.eos_token_ids = cfg.eos_token_ids;
  info.layer_kinds.resize(static_cast<size_t>(cfg.num_hidden_layers));
  info.layer_labels.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    bool linear = is_linear_layer(cfg, i);
    info.layer_kinds[static_cast<size_t>(i)] = linear ? 0u : 1u;
    info.layer_labels[static_cast<size_t>(i)] = linear ? "linear" : "full";
  }
  return info;
}

} // namespace

Qwen35Model Qwen35Model::load(const std::string& model_dir) {
  Qwen35Model model;
  model.config_ = parse_config(model_dir);
  std::unordered_map<std::string, mx::array> weights;
  load_all_weights(model_dir, weights);
  sanitize_weights(weights, model.config_);
  if (weights.empty()) {
    fail("No language-model weights found");
  }

  WeightBag bag;
  bag.weights = std::move(weights);
  bag.default_quant = &model.config_.default_quant;
  bag.overrides = &model.config_.quant_overrides;
  bag.dtype = model.config_.dtype;
  for (const auto& [k, _] : bag.weights) {
    bag.unused.insert(k);
  }

  const auto& cfg = model.config_;
  model.embed_ = bag.bind_embed("language_model.model.embed_tokens");
  model.norm_ = bag.take("language_model.model.norm.weight");
  if (!cfg.tie_word_embeddings) {
    model.lm_head_ = bag.bind_linear("language_model.lm_head");
  }

  model.layers_.resize(cfg.num_hidden_layers);
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    QwenLayer& layer = model.layers_[i];
    std::string lp = "language_model.model.layers." + std::to_string(i) + ".";
    layer.is_linear = is_linear_layer(cfg, i);
    layer.input_layernorm = bag.take(lp + "input_layernorm.weight");
    layer.post_attention_layernorm =
        bag.take(lp + "post_attention_layernorm.weight");
    layer.is_moe = cfg.num_experts > 0;
    if (layer.is_moe) {
      layer.moe.top_k = cfg.num_experts_per_tok;
      layer.moe.norm_topk_prob = cfg.norm_topk_prob;
      layer.moe.softmax_before_topk = true;
      layer.moe.gate = bag.bind_linear(lp + "mlp.gate");
      layer.moe.switch_mlp.gate_proj =
          bind_switch(bag, lp + "mlp.switch_mlp.gate_proj");
      layer.moe.switch_mlp.up_proj =
          bind_switch(bag, lp + "mlp.switch_mlp.up_proj");
      layer.moe.switch_mlp.down_proj =
          bind_switch(bag, lp + "mlp.switch_mlp.down_proj");
      if (cfg.shared_expert_intermediate_size > 0) {
        MLP shared;
        shared.gate_proj = bag.bind_linear(lp + "mlp.shared_expert.gate_proj");
        shared.up_proj = bag.bind_linear(lp + "mlp.shared_expert.up_proj");
        shared.down_proj = bag.bind_linear(lp + "mlp.shared_expert.down_proj");
        layer.moe.shared_expert = std::move(shared);
        layer.moe.shared_expert_gate =
            bag.bind_linear(lp + "mlp.shared_expert_gate");
      }
    } else {
      layer.mlp.gate_proj = bag.bind_linear(lp + "mlp.gate_proj");
      layer.mlp.up_proj = bag.bind_linear(lp + "mlp.up_proj");
      layer.mlp.down_proj = bag.bind_linear(lp + "mlp.down_proj");
    }
    if (layer.is_linear) {
      layer.linear_attn.in_proj_qkv =
          bag.bind_linear(lp + "linear_attn.in_proj_qkv");
      layer.linear_attn.in_proj_z =
          bag.bind_linear(lp + "linear_attn.in_proj_z");
      layer.linear_attn.in_proj_a =
          bag.bind_linear(lp + "linear_attn.in_proj_a");
      layer.linear_attn.in_proj_b =
          bag.bind_linear(lp + "linear_attn.in_proj_b");
      layer.linear_attn.out_proj = bag.bind_linear(lp + "linear_attn.out_proj");
      layer.linear_attn.conv1d_weight =
          bag.take(lp + "linear_attn.conv1d.weight");
      layer.linear_attn.A_log = bag.take(lp + "linear_attn.A_log");
      layer.linear_attn.dt_bias = bag.take(lp + "linear_attn.dt_bias");
      layer.linear_attn.norm_weight = bag.take(lp + "linear_attn.norm.weight");
    } else {
      layer.self_attn.q_proj = bag.bind_linear(lp + "self_attn.q_proj");
      layer.self_attn.k_proj = bag.bind_linear(lp + "self_attn.k_proj");
      layer.self_attn.v_proj = bag.bind_linear(lp + "self_attn.v_proj");
      layer.self_attn.o_proj = bag.bind_linear(lp + "self_attn.o_proj");
      layer.self_attn.q_norm = bag.take(lp + "self_attn.q_norm.weight");
      layer.self_attn.k_norm = bag.take(lp + "self_attn.k_norm.weight");
    }
  }
  expect_consumed(bag);

  std::vector<mx::array> to_eval;
  eval_embed(to_eval, model.embed_);
  to_eval.push_back(model.norm_);
  if (model.lm_head_) {
    eval_linear(to_eval, *model.lm_head_);
  }
  for (const auto& layer : model.layers_) {
    to_eval.push_back(layer.input_layernorm);
    to_eval.push_back(layer.post_attention_layernorm);
    if (layer.is_moe) {
      eval_moe(to_eval, layer.moe);
    } else {
      eval_linear(to_eval, layer.mlp.gate_proj);
      eval_linear(to_eval, layer.mlp.up_proj);
      eval_linear(to_eval, layer.mlp.down_proj);
    }
    if (layer.is_linear) {
      eval_linear(to_eval, layer.linear_attn.in_proj_qkv);
      eval_linear(to_eval, layer.linear_attn.in_proj_z);
      eval_linear(to_eval, layer.linear_attn.in_proj_a);
      eval_linear(to_eval, layer.linear_attn.in_proj_b);
      eval_linear(to_eval, layer.linear_attn.out_proj);
      to_eval.push_back(layer.linear_attn.conv1d_weight);
      to_eval.push_back(layer.linear_attn.A_log);
      to_eval.push_back(layer.linear_attn.dt_bias);
      to_eval.push_back(layer.linear_attn.norm_weight);
    } else {
      eval_linear(to_eval, layer.self_attn.q_proj);
      eval_linear(to_eval, layer.self_attn.k_proj);
      eval_linear(to_eval, layer.self_attn.v_proj);
      eval_linear(to_eval, layer.self_attn.o_proj);
      to_eval.push_back(layer.self_attn.q_norm);
      to_eval.push_back(layer.self_attn.k_norm);
    }
  }
  mx::eval(to_eval);
  model.info_ = make_info(model.config_);
  return model;
}

LinearAttnDims Qwen35Model::linear_dims() const {
  LinearAttnDims d;
  d.num_value_heads = config_.linear_num_value_heads;
  d.num_key_heads = config_.linear_num_key_heads;
  d.key_head_dim = config_.linear_key_head_dim;
  d.value_head_dim = config_.linear_value_head_dim;
  d.conv_kernel = config_.linear_conv_kernel_dim;
  d.rms_norm_eps = config_.rms_norm_eps;
  d.qk_norm =
      config_.num_experts > 0 ? LinearQkNorm::Scaled : LinearQkNorm::Unscaled;
  d.output_gate = LinearOutputGate::PreciseSilu;
  return d;
}

GatedAttentionDims Qwen35Model::attention_dims() const {
  GatedAttentionDims d;
  d.num_attention_heads = config_.num_attention_heads;
  d.num_key_value_heads = config_.num_key_value_heads;
  d.head_dim = config_.head_dim;
  d.rms_norm_eps = config_.rms_norm_eps;
  d.partial_rotary_factor = config_.partial_rotary_factor;
  d.rope_theta = config_.rope_theta;
  return d;
}

ModelCache Qwen35Model::make_cache() const {
  ModelCache cache;
  cache.layers.resize(config_.num_hidden_layers);
  for (int i = 0; i < config_.num_hidden_layers; ++i) {
    cache.layers[i].is_linear = layers_[i].is_linear;
  }
  return cache;
}

mx::array Qwen35Model::forward(
    const mx::array& tokens,
    ModelCache& cache,
    NeuronProbe* probe) {
  mx::array hidden = embed_.encode(tokens);

  for (int i = 0; i < config_.num_hidden_layers; ++i) {
    const QwenLayer& layer = layers_[i];
    mx::array n1 =
        rms_norm(hidden, layer.input_layernorm, config_.rms_norm_eps);
    mx::array r = layer.is_linear
        ? linear_attention(
              layer.linear_attn, linear_dims(), n1, cache.layers[i])
        : gated_attention(
              layer.self_attn, attention_dims(), n1, cache.layers[i]);
    hidden = hidden + r;
    mx::array n2 =
        rms_norm(hidden, layer.post_attention_layernorm, config_.rms_norm_eps);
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
      hidden = hidden + mlp(layer.mlp, n2, i, probe);
    }
  }
  hidden = rms_norm(hidden, norm_, config_.rms_norm_eps);
  if (config_.tie_word_embeddings) {
    return embed_.as_linear(hidden);
  }
  return (*lm_head_)(hidden);
}

} // namespace chat
