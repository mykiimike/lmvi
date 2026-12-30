// Copyright © 2026 Michael Vergoz

#include "qwen4_moe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>

#include "attention.h"
#include "linear_attention.h"

namespace chat {
namespace {

constexpr uint64_t kMask64 = ~uint64_t{0};
constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kM1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kM2 = 0x94D049BB133111EBULL;
constexpr int kPrime1 = 10007;

uint64_t splitmix64(uint64_t v) {
  v = (v + kGamma) & kMask64;
  v = ((v ^ (v >> 30)) * kM1) & kMask64;
  v = ((v ^ (v >> 27)) * kM2) & kMask64;
  return (v ^ (v >> 31)) & kMask64;
}

bool is_prime(int v) {
  if (v < 2) {
    return false;
  }
  if (v % 2 == 0) {
    return v == 2;
  }
  for (int d = 3; d * d <= v; d += 2) {
    if (v % d == 0) {
      return false;
    }
  }
  return true;
}

int nth_prime_after(int start, int count) {
  int p = start;
  for (int i = 0; i < count; ++i) {
    ++p;
    while (!is_prime(p)) {
      ++p;
    }
  }
  return p;
}

std::vector<int64_t> ngram_multipliers(int vocab, int ngram, int seed) {
  int64_t half = std::max<int64_t>(
      1, std::numeric_limits<int64_t>::max() / std::max(vocab, 1) / 2);
  std::vector<int64_t> out;
  for (int i = 0; i < ngram; ++i) {
    uint64_t v = (static_cast<uint64_t>(seed) + kGamma * (i + 1)) & kMask64;
    out.push_back(2 * static_cast<int64_t>(splitmix64(v) % half) + 1);
  }
  return out;
}

mx::array grouped_rms(
    const mx::array& x,
    const mx::array& weight,
    int group,
    float eps) {
  mx::Shape shape = x.shape();
  mx::Shape grouped = shape;
  grouped.back() = shape.back() / group;
  grouped.push_back(group);
  mx::array y = mx::fast::rms_norm(mx::reshape(x, grouped), std::nullopt, eps);
  y = mx::reshape(y, shape);
  return y * weight;
}

mx::array apply_rope_dims(
    const mx::array& x,
    int dims,
    float theta,
    int offset,
    float scale) {
  return mx::fast::rope(x, dims, false, theta, scale, offset);
}

bool is_linear_layer(const Qwen4Config& cfg, int i) {
  if (!cfg.layer_types.empty()) {
    return cfg.layer_types[static_cast<size_t>(i)] != "full_attention";
  }
  return (i + 1) % cfg.full_attention_interval != 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
      s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string remap_qwen4_key(std::string key) {
  if (key.rfind("mtp.", 0) == 0 || key.rfind("model.mtp.", 0) == 0) {
    return "";
  }
  if (key.rfind("model.visual.", 0) == 0 || key.rfind("visual.", 0) == 0 ||
      key.rfind("vision_tower.", 0) == 0 ||
      key.rfind("model.vision_tower.", 0) == 0) {
    return "";
  }
  if (key.rfind("model.language_model.", 0) == 0) {
    key.replace(0, std::string("model.language_model.").size(), "model.");
  } else if (key.rfind("language_model.", 0) == 0) {
    key = key.substr(std::string("language_model.").size());
  }
  return key;
}

void merge_linear_parts(
    std::unordered_map<std::string, mx::array>& weights,
    const std::string& a,
    const std::string& b,
    const std::string& target) {
  for (const char* field : {"weight", "scales", "biases"}) {
    std::string ka = a + "." + field;
    std::string kb = b + "." + field;
    if (weights.find(ka) == weights.end() || weights.find(kb) == weights.end()) {
      continue;
    }
    weights.insert_or_assign(
        target + "." + field,
        mx::concatenate({weights.find(ka)->second, weights.find(kb)->second}, -2));
    weights.erase(ka);
    weights.erase(kb);
  }
}

std::vector<mx::array> split_rows(
    const std::vector<mx::array>& shards,
    const std::vector<int>& sizes) {
  int rows = shards[0].shape(0);
  std::vector<mx::array> tables;
  int start = 0;
  for (int size : sizes) {
    int end = start + size;
    int first = start / rows;
    int last = (end - 1) / rows;
    std::vector<mx::array> pieces;
    for (int i = first; i <= last; ++i) {
      int lo = std::max(start - i * rows, 0);
      int hi = std::min(end - i * rows, rows);
      pieces.push_back(mx::slice(
          shards[static_cast<size_t>(i)],
          {lo, 0},
          {hi, shards[static_cast<size_t>(i)].shape(1)}));
    }
    tables.push_back(
        pieces.size() == 1 ? pieces[0] : mx::concatenate(pieces, 0));
    start = end;
  }
  return tables;
}

void sanitize_qwen4(
    std::unordered_map<std::string, mx::array>& weights,
    const Qwen4Config& cfg,
    const std::vector<std::vector<int>>& head_sizes) {
  bool fold = false;
  for (const auto& [k, _] : weights) {
    if (k.rfind("model.language_model.", 0) == 0 ||
        (k.rfind("language_model.", 0) == 0 &&
         k.find(".ngram_embedding.shards.") != std::string::npos)) {
      fold = true;
      break;
    }
  }
  std::unordered_map<std::string, mx::array> out;
  for (auto& [raw, v] : weights) {
    std::string k = remap_qwen4_key(raw);
    if (k.empty()) {
      continue;
    }
    if (ends_with(k, "ple_embedding.layer_multipliers") ||
        ends_with(k, "ple_embedding.ngram_heads_vocab_sizes") ||
        ends_with(k, "ple_embedding.ngram_heads_offsets")) {
      continue;
    }
    auto shard = k.find(".ngram_embedding.shard_");
    if (shard != std::string::npos) {
      auto dot = k.find('.', shard + std::string(".ngram_embedding.shard_").size());
      std::string num = k.substr(
          shard + std::string(".ngram_embedding.shard_").size(),
          dot - (shard + std::string(".ngram_embedding.shard_").size()));
      k = k.substr(0, shard) + ".ngram_embedding.shards." + num + k.substr(dot);
    }
    mx::array w = v;
    if (ends_with(k, "conv1d.weight") && w.ndim() == 3 && w.shape(1) == 1) {
      w = mx::transpose(w, {0, 2, 1});
    }
    if (fold &&
        (ends_with(k, "q_layernorm.weight") ||
         ends_with(k, "k_layernorm.weight") || ends_with(k, "q_norm.weight") ||
         ends_with(k, "k_norm.weight") || ends_with(k, "hc_norm.weight") ||
         ends_with(k, "norm_key.weight") || ends_with(k, "norm_query.weight") ||
         ends_with(k, "norm_conv.weight"))) {
      w = w + mx::array(1.0f, w.dtype());
    }
    out.emplace(k, std::move(w));
  }
  weights.swap(out);
  sanitize_moe_weights(weights, cfg.num_experts);

  std::vector<std::string> inject;
  for (const auto& [k, _] : weights) {
    if (ends_with(k, "block_inject_weight.weight")) {
      inject.push_back(k);
    }
  }
  for (const auto& k : inject) {
    std::string p = k.substr(0, k.size() - std::string("block_inject_weight.weight").size());
    merge_linear_parts(
        weights, p + "input_mix_weight_down", p + "block_inject_weight",
        p + "input_mix_weight_down");
  }

  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    std::string p = "model.layers." + std::to_string(i) +
        ".ple.ple_embedding.ngram_embedding.";
    if (weights.find(p + "shards.0.weight") == weights.end()) {
      continue;
    }
    int n = 0;
    while (weights.find(p + "shards." + std::to_string(n) + ".weight") !=
           weights.end()) {
      ++n;
    }
    const auto& sizes = head_sizes[static_cast<size_t>(i)];
    for (const char* field : {"weight", "scales", "biases"}) {
      if (weights.find(p + "shards.0." + field) == weights.end()) {
        continue;
      }
      std::vector<mx::array> shards;
      for (int s = 0; s < n; ++s) {
        shards.push_back(
            weights.find(p + "shards." + std::to_string(s) + "." + field)
                ->second);
        weights.erase(p + "shards." + std::to_string(s) + "." + field);
      }
      auto tables = split_rows(shards, sizes);
      for (size_t h = 0; h < tables.size(); ++h) {
        weights.insert_or_assign(
            p + std::to_string(h) + "." + field, tables[h]);
      }
    }
  }
}

mx::array hyper_mix(
    const Qwen4MoeModel& /*unused*/,
    const mx::array& hyper,
    const mx::array& hc_norm,
    const Linear& down,
    const Linear& up,
    int hc,
    int d,
    int lowrank,
    bool use_combine,
    float eps,
    mx::array* inject) {
  mx::array normed = grouped_rms(hyper, hc_norm, d, eps);
  mx::array down_y = down(normed);
  mx::Shape start0(down_y.ndim(), 0);
  mx::Shape end_mix = down_y.shape();
  end_mix.back() = lowrank;
  mx::array mix = mx::slice(down_y, start0, end_mix);
  // Python divides by the integer `hc`, which keeps the projection dtype.
  mx::array hc_den(hc, mix.dtype());
  mix = silu(mix / hc_den);
  mix = mx::sigmoid(up(mix));
  mx::Shape wshape = mix.shape();
  wshape.back() = hc;
  wshape.push_back(d);
  mix = mx::reshape(mix, wshape);
  mx::Shape nshape = normed.shape();
  nshape.back() = hc;
  nshape.push_back(d);
  mx::array mixed = mx::mean(mix * mx::reshape(normed, nshape), -2);
  if (use_combine && inject) {
    mx::Shape s(down_y.ndim(), 0);
    s.back() = lowrank;
    mx::array inj = mx::slice(down_y, s, down_y.shape());
    *inject = mx::array(2, inj.dtype()) *
        mx::sigmoid(inj / mx::array(hc, inj.dtype()));
  }
  return mixed;
}

mx::array inject_hyper(
    const mx::array& hyper,
    const mx::array& x,
    const mx::array& inject) {
  mx::array add = mx::expand_dims(x, -2) * mx::expand_dims(inject, -1);
  mx::Shape shape = x.shape();
  shape.back() = hyper.shape(-1);
  return hyper + mx::reshape(add, shape);
}

void indexer_update(
    LayerCache& cache,
    mx::array raw_k,
    mx::array block_rows) {
  mx::array k4 = mx::expand_dims(raw_k, 1);
  mx::array v4 = mx::expand_dims(block_rows, 1);
  int prev = cache.indexer_offset;
  int steps = k4.shape(2);
  constexpr int kStep = 256;
  if (!cache.indexer_keys.has_value() ||
      (prev + steps) > cache.indexer_keys->shape(2)) {
    int B = k4.shape(0);
    int dim = k4.shape(3);
    int n_steps = (kStep + steps - 1) / kStep;
    mx::array new_k = mx::zeros({B, 1, n_steps * kStep, dim}, k4.dtype());
    mx::array new_v = mx::zeros({B, 1, n_steps * kStep, dim}, v4.dtype());
    if (cache.indexer_keys.has_value()) {
      mx::array old_k = *cache.indexer_keys;
      mx::array old_v = *cache.indexer_values;
      if (prev % kStep != 0) {
        old_k = mx::slice(old_k, {0, 0, 0, 0}, {B, 1, prev, dim});
        old_v = mx::slice(old_v, {0, 0, 0, 0}, {B, 1, prev, dim});
      }
      cache.indexer_keys = mx::concatenate({old_k, new_k}, 2);
      cache.indexer_values = mx::concatenate({old_v, new_v}, 2);
    } else {
      cache.indexer_keys = new_k;
      cache.indexer_values = new_v;
    }
  }
  cache.indexer_offset += steps;
  int B = k4.shape(0);
  int dim = k4.shape(3);
  cache.indexer_keys = mx::slice_update(
      *cache.indexer_keys, k4, {0, 0, prev, 0}, {B, 1, cache.indexer_offset, dim});
  cache.indexer_values = mx::slice_update(
      *cache.indexer_values,
      v4,
      {0, 0, prev, 0},
      {B, 1, cache.indexer_offset, dim});
}

struct Selection {
  mx::array tok = mx::array(0);
  mx::array valid = mx::array(0);
  bool active = false;
};

Selection run_indexer(
    const Qwen4MoeModel::Indexer& idx,
    const Qwen4Config& cfg,
    const mx::array& x,
    LayerCache& cache) {
  Selection sel;
  int B = x.shape(0);
  int S = x.shape(1);
  int r = cfg.indexer_compress_ratio;
  mx::array qk = idx.index_qk_proj(x);
  int split = cfg.indexer_n_heads * cfg.indexer_head_dim;
  mx::array q = mx::reshape(
      mx::slice(qk, {0, 0, 0}, {B, S, split}),
      {B, S, cfg.indexer_n_heads, cfg.indexer_head_dim});
  mx::array raw_k = mx::reshape(
      mx::slice(qk, {0, 0, split}, {B, S, qk.shape(-1)}),
      {B, S, cfg.indexer_head_dim});

  int offset = cache.indexer_offset;
  int n = offset + S;
  int start = n - S - (r - 1);
  mx::array hist = cache.indexer_keys.has_value()
      ? mx::reshape(
            mx::slice(
                *cache.indexer_keys,
                {0, 0, 0, 0},
                {B, 1, offset, cfg.indexer_head_dim}),
            {B, offset, cfg.indexer_head_dim})
      : mx::zeros({B, 0, cfg.indexer_head_dim}, raw_k.dtype());
  mx::array keys = offset == 0 ? raw_k : mx::concatenate({hist, raw_k}, 1);
  mx::array rows = start < 0
      ? mx::concatenate(
            {mx::zeros({B, -start, cfg.indexer_head_dim}, keys.dtype()), keys},
            1)
      : mx::slice(keys, {0, start, 0}, {B, keys.shape(1), cfg.indexer_head_dim});
  int m = rows.shape(1);
  mx::array windows = mx::as_strided(
      rows,
      {B, S, r, cfg.indexer_head_dim},
      {static_cast<int64_t>(m) * cfg.indexer_head_dim,
       cfg.indexer_head_dim,
       cfg.indexer_head_dim,
       1},
      0);
  mx::array pooled = mx::astype(
      mx::mean(mx::astype(windows, mx::float32), 2), keys.dtype());
  int rope_dims = static_cast<int>(cfg.head_dim * cfg.partial_rotary_factor);
  mx::array kn = rms_norm(pooled, idx.k_layernorm, cfg.rms_norm_eps);
  mx::array block_keys =
      apply_rope_dims(kn, rope_dims, cfg.rope_theta, start, 1.0f);
  indexer_update(cache, raw_k, block_keys);

  int kv_len = keys.shape(1);
  if (kv_len <= cfg.indexer_budget) {
    return sel;
  }
  int n_blocks = kv_len / r;
  // Rows r-1, 2r-1, ... of the values buffer.
  std::vector<int> take_idx;
  for (int b = 0; b < n_blocks; ++b) {
    take_idx.push_back(r - 1 + b * r);
  }
  mx::array tix(take_idx.data(), {n_blocks}, mx::int32);
  mx::array bkeys = mx::take(
      mx::reshape(
          mx::slice(
              *cache.indexer_values,
              {0, 0, 0, 0},
              {B, 1, cache.indexer_offset, cfg.indexer_head_dim}),
          {B, cache.indexer_offset, cfg.indexer_head_dim}),
      tix,
      1);

  q = rms_norm(q, idx.q_layernorm, cfg.rms_norm_eps);
  q = mx::transpose(q, {0, 2, 1, 3});
  q = mx::astype(
      apply_rope_dims(q, rope_dims, cfg.rope_theta, offset, 1.0f), mx::float32);

  mx::array n_complete = mx::floor_divide(
      mx::array(offset + 1) + mx::arange(S), mx::array(r));
  n_complete = mx::broadcast_to(n_complete, {B, S});
  bool all_visible = offset + 1 >= n_blocks * r;
  int k = std::min(cfg.indexer_budget / r, n_blocks);
  int step = S <= 16 ? n_blocks : std::max(4096, k);
  mx::array best = mx::array(0.0f);
  mx::array ids = mx::array(0);
  bool have = false;
  for (int s0 = 0; s0 < n_blocks; s0 += step) {
    int s1 = std::min(n_blocks, s0 + step);
    mx::array kb = mx::slice(bkeys, {0, s0, 0}, {B, s1, cfg.indexer_head_dim});
    mx::array scores = mx::matmul(
        q,
        mx::swapaxes(
            mx::expand_dims(mx::astype(kb, mx::float32), 1), -1, -2));
    scores = mx::sum(mx::maximum(scores, mx::array(0.0f)), 1) /
        mx::array(std::sqrt(static_cast<float>(cfg.indexer_head_dim)));
    mx::array cols = mx::arange(s0, s1);
    if (!all_visible) {
      scores = mx::where(
          cols < mx::expand_dims(n_complete, -1),
          scores,
          mx::array(-INFINITY));
    }
    cols = mx::broadcast_to(cols, scores.shape());
    if (have) {
      scores = mx::concatenate({best, scores}, -1);
      cols = mx::concatenate({ids, cols}, -1);
    }
    mx::array top = mx::argpartition(mx::negative(scores), k - 1, -1);
    mx::Shape st(top.ndim(), 0);
    mx::Shape en = top.shape();
    en.back() = k;
    top = mx::stop_gradient(mx::slice(top, st, en));
    best = mx::take_along_axis(scores, top, -1);
    ids = mx::take_along_axis(cols, top, -1);
    have = true;
  }
  ids = mx::concatenate({ids, mx::expand_dims(n_complete, -1)}, -1);
  mx::array tok = mx::reshape(
      mx::expand_dims(ids, -1) * mx::array(r) + mx::arange(r),
      {B, S, -1});
  mx::array picked = mx::concatenate(
      {best > mx::array(-INFINITY), mx::ones({B, S, 1}, mx::bool_)}, -1);
  mx::array valid = mx::repeat(picked, r, -1);
  mx::array qpos = mx::arange(kv_len - S, kv_len);
  valid = mx::logical_and(valid, tok <= mx::reshape(qpos, {1, S, 1}));
  sel.tok = mx::minimum(tok, mx::array(kv_len - 1));
  sel.valid = mx::stop_gradient(valid);
  sel.active = true;
  return sel;
}

mx::array key_mask(const Selection& sel, int kv_len) {
  int B = sel.tok.shape(0);
  int S = sel.tok.shape(1);
  mx::array tok = mx::where(sel.valid, sel.tok, mx::array(kv_len));
  mx::array keep = mx::zeros({B, S, kv_len + 1}, mx::bool_);
  keep = mx::put_along_axis(keep, tok, mx::array(true), -1);
  return mx::expand_dims(
      mx::slice(keep, {0, 0, 0}, {B, S, kv_len}), 1);
}

mx::array ngram_embed(
    const Qwen4MoeModel::PLE& ple,
    const Qwen4Config& cfg,
    const mx::array& ids,
    LayerCache& cache) {
  int B = ids.shape(0);
  int n = cfg.ngram_size;
  mx::array prev = cache.ngram_history.has_value()
      ? *cache.ngram_history
      : mx::full({B, n - 1}, cfg.eos_token_id, ids.dtype());
  mx::array history = mx::concatenate({prev, ids}, 1);
  cache.ngram_history = mx::contiguous(
      mx::slice(history, {0, history.shape(1) - (n - 1)}, {B, history.shape(1)}));

  int new_len = ids.shape(1);
  std::vector<mx::array> tokens;
  tokens.push_back(mx::slice(history, {0, n - 1}, {B, n - 1 + new_len}));
  tokens.push_back(mx::slice(history, {0, n - 2}, {B, n - 2 + new_len}));
  for (int s = 2; s < n; ++s) {
    mx::array older =
        mx::slice(history, {0, n - 1 - s}, {B, n - 1 - s + new_len});
    tokens.push_back(mx::where(
        tokens.back() == mx::array(cfg.eos_token_id),
        mx::array(cfg.eos_token_id),
        older));
  }
  mx::array mixed = mx::astype(tokens[0], mx::int64) *
      mx::slice(ple.multipliers, {0}, {1});
  std::vector<mx::array> rows;
  for (int s = 1; s < n; ++s) {
    mixed = mx::bitwise_xor(
        mixed,
        mx::astype(tokens[static_cast<size_t>(s)], mx::int64) *
            mx::slice(ple.multipliers, {s}, {s + 1}));
    int lo = (s - 1) * cfg.heads_per_ngram;
    mx::array sizes = mx::slice(
        ple.sizes, {lo}, {lo + cfg.heads_per_ngram});
    rows.push_back(mx::remainder(mx::expand_dims(mixed, -1), sizes));
  }
  mx::array hashed = mx::concatenate(rows, -1);
  std::vector<mx::array> embs;
  int heads = (n - 1) * cfg.heads_per_ngram;
  for (int h = 0; h < heads; ++h) {
    embs.push_back(ple.tables[static_cast<size_t>(h)].embed.encode(
        mx::squeeze(mx::slice(hashed, {0, 0, h}, {B, new_len, h + 1}), -1)));
  }
  return mx::concatenate(embs, -1);
}

mx::array run_ple(
    const Qwen4MoeModel::PLE& ple,
    const Qwen4Config& cfg,
    const mx::array& hidden,
    const mx::array& ids,
    LayerCache& cache) {
  mx::array emb = ngram_embed(ple, cfg, ids, cache);
  mx::array key = grouped_rms(
      ple.key_proj(emb), ple.norm_key, cfg.hidden_size, cfg.rms_norm_eps);
  key = mx::reshape(
      key, {hidden.shape(0), hidden.shape(1), cfg.hc_count, cfg.hidden_size});
  mx::array value = ple.value_proj(emb);
  mx::array query = grouped_rms(
      hidden, ple.norm_query, cfg.hidden_size, cfg.rms_norm_eps);
  query = mx::reshape(
      query, {hidden.shape(0), hidden.shape(1), cfg.hc_count, cfg.hidden_size});
  mx::array gate = mx::sum(key * query, -1, true) /
      mx::array(std::sqrt(static_cast<float>(cfg.hidden_size)), key.dtype());
  gate = mx::sqrt(mx::maximum(
             mx::abs(gate), mx::array(1e-6f, gate.dtype()))) *
      mx::sign(gate);
  mx::array gated = mx::sigmoid(gate) * mx::expand_dims(value, -2);
  gated = mx::reshape(
      gated, {hidden.shape(0), hidden.shape(1), cfg.hc_count * cfg.hidden_size});
  mx::array conv_in = grouped_rms(
      gated, ple.norm_conv, cfg.hidden_size, cfg.rms_norm_eps);
  int nstate = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
  int hc_dim = cfg.hc_count * cfg.hidden_size;
  mx::array state = cache.ple_conv_state.has_value()
      ? *cache.ple_conv_state
      : mx::zeros({hidden.shape(0), nstate, hc_dim}, hidden.dtype());
  mx::array full = mx::concatenate({state, conv_in}, 1);
  cache.ple_conv_state = mx::contiguous(mx::slice(
      full,
      {0, full.shape(1) - nstate, 0},
      {hidden.shape(0), full.shape(1), hc_dim}));
  mx::array conv = silu(mx::conv1d(
      full,
      ple.conv1d_weight,
      1,
      0,
      cfg.ngram_size,
      hc_dim));
  return gated + conv;
}

Qwen4Config parse_qwen4(const fs::path& model_dir) {
  json root = json::parse(read_file(model_dir / "config.json"));
  json text = root.contains("text_config") ? root["text_config"] : root;
  Qwen4Config cfg;
  cfg.model_type = root.value("model_type", text.value("model_type", ""));
  cfg.hidden_size = text.at("hidden_size").get<int>();
  cfg.num_hidden_layers = text.at("num_hidden_layers").get<int>();
  cfg.num_attention_heads = text.at("num_attention_heads").get<int>();
  cfg.num_key_value_heads = text.at("num_key_value_heads").get<int>();
  cfg.head_dim = text.value("head_dim", cfg.hidden_size / cfg.num_attention_heads);
  cfg.vocab_size = text.at("vocab_size").get<int>();
  cfg.rms_norm_eps = text.value("rms_norm_eps", 1e-6f);
  cfg.tie_word_embeddings = text.value(
      "tie_word_embeddings", root.value("tie_word_embeddings", false));
  cfg.full_attention_interval = text.value("full_attention_interval", 4);
  cfg.max_position_embeddings = text.value("max_position_embeddings", 32768);
  cfg.linear_num_value_heads = text.at("linear_num_value_heads").get<int>();
  cfg.linear_num_key_heads = text.at("linear_num_key_heads").get<int>();
  cfg.linear_key_head_dim = text.at("linear_key_head_dim").get<int>();
  cfg.linear_value_head_dim = text.at("linear_value_head_dim").get<int>();
  cfg.linear_conv_kernel_dim = text.value("linear_conv_kernel_dim", 4);
  cfg.num_experts = text.at("num_experts").get<int>();
  cfg.num_experts_per_tok = text.at("num_experts_per_tok").get<int>();
  cfg.moe_intermediate_size = text.at("moe_intermediate_size").get<int>();
  cfg.shared_expert_intermediate_size =
      text.at("shared_expert_intermediate_size").get<int>();
  cfg.hc_count = text.at("hc_count").get<int>();
  cfg.hc_lowrank = text.at("hc_lowrank").get<int>();
  cfg.indexer_n_heads = text.at("indexer_n_heads").get<int>();
  cfg.indexer_kv_heads = text.value("indexer_kv_heads", 1);
  cfg.indexer_head_dim = text.at("indexer_head_dim").get<int>();
  cfg.indexer_budget = text.at("indexer_budget").get<int>();
  cfg.indexer_compress_ratio = text.at("indexer_compress_ratio").get<int>();
  cfg.ngram_size = text.at("ngram_size").get<int>();
  cfg.heads_per_ngram = text.at("heads_per_ngram").get<int>();
  cfg.ngram_vocab_size_base = text.at("ngram_vocab_size_base").get<int>();
  cfg.ple_embed_dim = text.value("ple_embed_dim", cfg.hidden_size);
  cfg.ple_conv_kernel_size = text.value("ple_conv_kernel_size", 4);
  cfg.seed = text.value("seed", 1234);
  cfg.output_gate_type = text.value(
      "output_gate_type", text.value("hidden_act", std::string("silu")));
  if (text.contains("ple_layer_ids")) {
    for (const auto& v : text["ple_layer_ids"]) {
      cfg.ple_layer_ids.push_back(v.get<int>());
    }
  }
  if (text.contains("layer_types")) {
    for (const auto& t : text["layer_types"]) {
      std::string kind = t.get<std::string>();
      if (kind == "indexed_attention") {
        kind = "full_attention";
      }
      cfg.layer_types.push_back(kind);
    }
  }
  json rope = text.contains("rope_parameters") ? text["rope_parameters"]
                                               : json::object();
  cfg.partial_rotary_factor = rope.value(
      "partial_rotary_factor", text.value("partial_rotary_factor", 0.25f));
  cfg.rope_theta = rope.value("rope_theta", text.value("rope_theta", 10000000.0f));
  if (text.contains("dtype") && text["dtype"].is_string()) {
    cfg.dtype = parse_dtype(text["dtype"].get<std::string>());
  }
  read_eos(text, cfg.eos_token_ids);
  read_eos(root, cfg.eos_token_ids);
  if (text.contains("eos_token_id")) {
    if (text["eos_token_id"].is_array()) {
      cfg.eos_token_id = text["eos_token_id"][0].get<int>();
    } else {
      cfg.eos_token_id = text["eos_token_id"].get<int>();
    }
  } else if (!cfg.eos_token_ids.empty()) {
    cfg.eos_token_id = cfg.eos_token_ids[0];
  }
  parse_quantization(root, text, cfg.default_quant, cfg.quant_overrides);
  if (cfg.indexer_kv_heads != 1) {
    fail("Qwen4 indexer_kv_heads must be 1");
  }
  return cfg;
}

} // namespace

Qwen4MoeModel Qwen4MoeModel::load(const std::string& model_dir) {
  Qwen4MoeModel model;
  model.config_ = parse_qwen4(model_dir);
  const auto& cfg = model.config_;

  std::vector<std::vector<int>> head_sizes(
      static_cast<size_t>(cfg.num_hidden_layers));
  int ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    auto it = std::find(
        cfg.ple_layer_ids.begin(), cfg.ple_layer_ids.end(), i + 1);
    if (it == cfg.ple_layer_ids.end()) {
      continue;
    }
    int ple_index = static_cast<int>(it - cfg.ple_layer_ids.begin());
    for (int h = 0; h < ngram_heads; ++h) {
      int g = ple_index * ngram_heads + h;
      head_sizes[static_cast<size_t>(i)].push_back(
          nth_prime_after(cfg.ngram_vocab_size_base - 1, g + 1));
    }
  }

  std::unordered_map<std::string, mx::array> weights;
  load_safetensors_dir(model_dir, weights, nullptr);
  sanitize_qwen4(weights, cfg, head_sizes);

  WeightBag bag;
  bag.weights = std::move(weights);
  bag.default_quant = &model.config_.default_quant;
  bag.overrides = &model.config_.quant_overrides;
  bag.dtype = model.config_.dtype;
  for (const auto& [k, _] : bag.weights) {
    bag.unused.insert(k);
  }

  model.embed_ = bag.bind_embed("model.embed_tokens");
  if (!cfg.tie_word_embeddings) {
    model.lm_head_ = bag.bind_linear("lm_head");
  }
  auto bind_hyper = [&](const std::string& p, bool combine) {
    Hyper h;
    h.use_combine = combine;
    h.hc_norm = bag.take(p + ".hc_norm.weight");
    h.down = bag.bind_linear(p + ".input_mix_weight_down");
    h.up = bag.bind_linear(p + ".input_mix_weight_up");
    return h;
  };
  model.mixer_ = bind_hyper("model.hyper_connection_mixer", false);
  model.layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    Layer& layer = model.layers_[static_cast<size_t>(i)];
    std::string lp = "model.layers." + std::to_string(i) + ".";
    layer.is_linear = is_linear_layer(cfg, i);
    layer.attn_hc = bind_hyper(lp + "attn_hyper_connection", true);
    layer.mlp_hc = bind_hyper(lp + "mlp_hyper_connection", true);
    layer.moe.top_k = cfg.num_experts_per_tok;
    layer.moe.norm_topk_prob = true;
    layer.moe.softmax_before_topk = false;
    layer.moe.gate = bag.bind_linear(lp + "mlp.gate");
    layer.moe.switch_mlp.gate_proj =
        bind_switch(bag, lp + "mlp.switch_mlp.gate_proj");
    layer.moe.switch_mlp.up_proj =
        bind_switch(bag, lp + "mlp.switch_mlp.up_proj");
    layer.moe.switch_mlp.down_proj =
        bind_switch(bag, lp + "mlp.switch_mlp.down_proj");
    MLP shared;
    shared.gate_proj = bag.bind_linear(lp + "mlp.shared_expert.gate_proj");
    shared.up_proj = bag.bind_linear(lp + "mlp.shared_expert.up_proj");
    shared.down_proj = bag.bind_linear(lp + "mlp.shared_expert.down_proj");
    layer.moe.shared_expert = std::move(shared);
    layer.moe.shared_expert_gate = bag.bind_linear(lp + "mlp.shared_expert_gate");
    if (layer.is_linear) {
      layer.linear_attn.in_proj_qkv =
          bag.bind_linear(lp + "linear_attn.in_proj_qkv");
      layer.linear_attn.in_proj_z = bag.bind_linear(lp + "linear_attn.in_proj_z");
      layer.linear_attn.in_proj_a = bag.bind_linear(lp + "linear_attn.in_proj_a");
      layer.linear_attn.in_proj_b = bag.bind_linear(lp + "linear_attn.in_proj_b");
      layer.linear_attn.out_proj = bag.bind_linear(lp + "linear_attn.out_proj");
      layer.linear_attn.conv1d_weight = bag.take(lp + "linear_attn.conv1d.weight");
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
      layer.indexer.index_qk_proj =
          bag.bind_linear(lp + "self_attn.indexer.index_qk_proj");
      layer.indexer.q_layernorm =
          bag.take(lp + "self_attn.indexer.q_layernorm.weight");
      layer.indexer.k_layernorm =
          bag.take(lp + "self_attn.indexer.k_layernorm.weight");
    }
    if (!head_sizes[static_cast<size_t>(i)].empty()) {
      PLE ple;
      auto it = std::find(
          cfg.ple_layer_ids.begin(), cfg.ple_layer_ids.end(), i + 1);
      ple.ple_layer_index = static_cast<int>(it - cfg.ple_layer_ids.begin());
      ple.head_vocab_sizes = head_sizes[static_cast<size_t>(i)];
      auto mults = ngram_multipliers(
          cfg.vocab_size,
          cfg.ngram_size,
          cfg.seed + kPrime1 * ple.ple_layer_index);
      ple.multipliers = mx::array(mults.begin(), {cfg.ngram_size}, mx::int64);
      std::vector<int64_t> sizes64(
          ple.head_vocab_sizes.begin(), ple.head_vocab_sizes.end());
      ple.sizes = mx::array(
          sizes64.begin(), {static_cast<int>(sizes64.size())}, mx::int64);
      for (int h = 0; h < ngram_heads; ++h) {
        HeadTable table;
        table.embed = bag.bind_embed(
            lp + "ple.ple_embedding.ngram_embedding." + std::to_string(h));
        ple.tables.push_back(std::move(table));
      }
      ple.key_proj = bag.bind_linear(lp + "ple.key_proj");
      ple.value_proj = bag.bind_linear(lp + "ple.value_proj");
      ple.norm_key = bag.take(lp + "ple.norm_key.weight");
      ple.norm_query = bag.take(lp + "ple.norm_query.weight");
      ple.norm_conv = bag.take(lp + "ple.norm_conv.weight");
      ple.conv1d_weight = bag.take(lp + "ple.conv1d.weight");
      layer.ple = std::move(ple);
    }
  }
  expect_consumed(bag);

  std::vector<mx::array> to_eval;
  eval_embed(to_eval, model.embed_);
  if (model.lm_head_) {
    eval_linear(to_eval, *model.lm_head_);
  }
  auto eval_hyper = [&](const Hyper& h) {
    to_eval.push_back(h.hc_norm);
    eval_linear(to_eval, h.down);
    eval_linear(to_eval, h.up);
  };
  eval_hyper(model.mixer_);
  for (const auto& layer : model.layers_) {
    eval_hyper(layer.attn_hc);
    eval_hyper(layer.mlp_hc);
    eval_moe(to_eval, layer.moe);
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
      eval_linear(to_eval, layer.indexer.index_qk_proj);
      to_eval.push_back(layer.indexer.q_layernorm);
      to_eval.push_back(layer.indexer.k_layernorm);
    }
    if (layer.ple) {
      for (const auto& t : layer.ple->tables) {
        eval_embed(to_eval, t.embed);
      }
      eval_linear(to_eval, layer.ple->key_proj);
      eval_linear(to_eval, layer.ple->value_proj);
      to_eval.push_back(layer.ple->norm_key);
      to_eval.push_back(layer.ple->norm_query);
      to_eval.push_back(layer.ple->norm_conv);
      to_eval.push_back(layer.ple->conv1d_weight);
      to_eval.push_back(layer.ple->multipliers);
      to_eval.push_back(layer.ple->sizes);
    }
  }
  mx::eval(to_eval);

  ModelInfo info;
  info.family = "qwen4_moe";
  info.model_type = cfg.model_type;
  info.num_hidden_layers = cfg.num_hidden_layers;
  info.intermediate_size = cfg.moe_intermediate_size;
  info.max_position_embeddings = cfg.max_position_embeddings;
  info.vocab_size = cfg.vocab_size;
  info.eos_token_ids = cfg.eos_token_ids;
  info.moe_experts = cfg.num_experts;
  info.moe_intermediate = cfg.moe_intermediate_size;
  info.moe_shared = true;
  fill_moe_viewer(info);
  info.layer_kinds.resize(static_cast<size_t>(cfg.num_hidden_layers));
  info.layer_labels.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    bool linear = is_linear_layer(cfg, i);
    info.layer_kinds[static_cast<size_t>(i)] = linear ? 0u : 1u;
    info.layer_labels[static_cast<size_t>(i)] = linear ? "linear" : "full";
  }
  model.info_ = std::move(info);
  return model;
}

LinearAttnDims Qwen4MoeModel::linear_dims() const {
  LinearAttnDims d;
  d.num_value_heads = config_.linear_num_value_heads;
  d.num_key_heads = config_.linear_num_key_heads;
  d.key_head_dim = config_.linear_key_head_dim;
  d.value_head_dim = config_.linear_value_head_dim;
  d.conv_kernel = config_.linear_conv_kernel_dim;
  d.rms_norm_eps = config_.rms_norm_eps;
  d.qk_norm = LinearQkNorm::Scaled;
  d.output_gate = config_.output_gate_type == "sigmoid"
      ? LinearOutputGate::Sigmoid
      : LinearOutputGate::Silu;
  return d;
}

GatedAttentionDims Qwen4MoeModel::attention_dims() const {
  GatedAttentionDims d;
  d.num_attention_heads = config_.num_attention_heads;
  d.num_key_value_heads = config_.num_key_value_heads;
  d.head_dim = config_.head_dim;
  d.rms_norm_eps = config_.rms_norm_eps;
  d.partial_rotary_factor = config_.partial_rotary_factor;
  d.rope_theta = config_.rope_theta;
  return d;
}

ModelCache Qwen4MoeModel::make_cache() const {
  ModelCache cache;
  cache.layers.resize(static_cast<size_t>(config_.num_hidden_layers));
  for (int i = 0; i < config_.num_hidden_layers; ++i) {
    cache.layers[static_cast<size_t>(i)].is_linear =
        layers_[static_cast<size_t>(i)].is_linear;
  }
  return cache;
}

mx::array Qwen4MoeModel::forward(
    const mx::array& tokens,
    ModelCache& cache,
    NeuronProbe* probe) {
  mx::array hidden = embed_.encode(tokens);
  std::vector<mx::array> tiles(
      static_cast<size_t>(config_.hc_count), hidden);
  hidden = mx::concatenate(tiles, -1);

  for (int i = 0; i < config_.num_hidden_layers; ++i) {
    Layer& layer = layers_[static_cast<size_t>(i)];
    LayerCache& lc = cache.layers[static_cast<size_t>(i)];
    if (layer.ple) {
      hidden = hidden + run_ple(*layer.ple, config_, hidden, tokens, lc);
    }
    mx::array inject = mx::array(0.0f);
    mx::array x = hyper_mix(
        *this,
        hidden,
        layer.attn_hc.hc_norm,
        layer.attn_hc.down,
        layer.attn_hc.up,
        config_.hc_count,
        config_.hidden_size,
        config_.hc_lowrank,
        true,
        config_.rms_norm_eps,
        &inject);
    if (layer.is_linear) {
      x = linear_attention(layer.linear_attn, linear_dims(), x, lc);
    } else {
      // The indexer only restricts attention past its budget.
      Selection sel = run_indexer(layer.indexer, config_, x, lc);
      std::optional<mx::array> mask;
      if (sel.active) {
        // gated_attention appends this step to the cache.
        mask = key_mask(sel, lc.offset + x.shape(1));
      }
      x = gated_attention(layer.self_attn, attention_dims(), x, lc, mask);
    }
    hidden = inject_hyper(hidden, x, inject);

    x = hyper_mix(
        *this,
        hidden,
        layer.mlp_hc.hc_norm,
        layer.mlp_hc.down,
        layer.mlp_hc.up,
        config_.hc_count,
        config_.hidden_size,
        config_.hc_lowrank,
        true,
        config_.rms_norm_eps,
        &inject);
    MoeTrace trace;
    mx::array y = sparse_moe(layer.moe, x, probe ? &trace : nullptr);
    if (probe && probe->moe_fn) {
      MoeActs acts;
      acts.indices = trace.indices;
      acts.expert_act = trace.expert_act;
      acts.shared_act = trace.shared_act;
      probe->moe_fn(probe->ctx, i, acts);
    }
    hidden = inject_hyper(hidden, y, inject);
  }
  hidden = hyper_mix(
      *this,
      hidden,
      mixer_.hc_norm,
      mixer_.down,
      mixer_.up,
      config_.hc_count,
      config_.hidden_size,
      config_.hc_lowrank,
      false,
      config_.rms_norm_eps,
      nullptr);
  if (config_.tie_word_embeddings) {
    return embed_.as_linear(hidden);
  }
  return (*lm_head_)(hidden);
}

} // namespace chat
