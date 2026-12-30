// Copyright © 2026 Michael Vergoz

#include "model.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>

#include "gguf_load.h"
#include "layers.h"
#include "llama.h"
#include "qwen3_5.h"
#include "qwen4_moe.h"

namespace fs = std::filesystem;

namespace chat {

ResolvedModel::ResolvedModel() = default;
ResolvedModel::~ResolvedModel() = default;
ResolvedModel::ResolvedModel(const ResolvedModel&) = default;
ResolvedModel& ResolvedModel::operator=(const ResolvedModel&) = default;
ResolvedModel::ResolvedModel(ResolvedModel&&) noexcept = default;
ResolvedModel& ResolvedModel::operator=(ResolvedModel&&) noexcept = default;

namespace {

fs::path hf_hub_cache() {
  if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0]) {
    return fs::path(hub);
  }
  if (const char* home = std::getenv("HF_HOME"); home && home[0]) {
    return fs::path(home) / "hub";
  }
  const char* user_home = std::getenv("HOME");
  if (!user_home) {
    fail("HOME is not set; cannot resolve HF cache");
  }
  return fs::path(user_home) / ".cache" / "huggingface" / "hub";
}

std::string repo_cache_name(const std::string& repo_id) {
  std::string name = "models--";
  for (char c : repo_id) {
    name += (c == '/') ? "--" : std::string(1, c);
  }
  return name;
}

std::string read_ref(const fs::path& repo_dir) {
  for (const char* ref : {"main", "master"}) {
    fs::path p = repo_dir / "refs" / ref;
    if (fs::exists(p)) {
      std::string rev = read_file(p);
      while (!rev.empty() && (rev.back() == '\n' || rev.back() == '\r')) {
        rev.pop_back();
      }
      return rev;
    }
  }
  fs::path snaps = repo_dir / "snapshots";
  if (fs::is_directory(snaps)) {
    for (const auto& entry : fs::directory_iterator(snaps)) {
      if (entry.is_directory()) {
        return entry.path().filename().string();
      }
    }
  }
  return "";
}

std::string to_lower(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

bool is_mmproj(const std::string& name) {
  return to_lower(name).find("mmproj") != std::string::npos;
}

bool is_split_gguf(const std::string& name) {
  std::string n = to_lower(name);
  return n.find("-of-") != std::string::npos &&
      n.find(".gguf") != std::string::npos;
}

std::vector<fs::path> list_ggufs(const fs::path& dir) {
  std::vector<fs::path> out;
  if (!fs::is_directory(dir)) {
    return out;
  }
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    auto name = entry.path().filename().string();
    if (entry.path().extension() != ".gguf") {
      continue;
    }
    if (is_mmproj(name)) {
      continue;
    }
    out.push_back(entry.path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

bool dir_has_safetensors(const fs::path& dir) {
  if (!fs::is_directory(dir)) {
    return false;
  }
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() == ".safetensors") {
      return true;
    }
  }
  return false;
}

std::string gguf_quant_tag(const std::string& filename) {
  std::string stem = filename;
  if (stem.size() > 5 && to_lower(stem.substr(stem.size() - 5)) == ".gguf") {
    stem.resize(stem.size() - 5);
  }
  auto sep = stem.find_last_of("-_.");
  std::string tag = sep == std::string::npos ? stem : stem.substr(sep + 1);
  // Tags such as Q4_K_M keep the underscores; the last separator above
  // would otherwise leave only the final piece. Walk back while the
  // remainder still looks like a quant suffix.
  std::string low = to_lower(stem);
  for (size_t i = 0; i < low.size(); ++i) {
    if (low[i] != '-' && low[i] != '.') {
      continue;
    }
    std::string cand = low.substr(i + 1);
    if (cand.rfind("q", 0) == 0 || cand.rfind("iq", 0) == 0 || cand == "f16" ||
        cand == "f32" || cand == "bf16") {
      return stem.substr(i + 1);
    }
  }
  return tag;
}

void refuse_split(const fs::path& file) {
  if (is_split_gguf(file.filename().string())) {
    fail(
        "Split GGUF files are not supported: " + file.filename().string() +
        "\nMerge the shards into a single .gguf file and retry.");
  }
}

std::string pick_gguf(
    const std::vector<fs::path>& files,
    const std::string& selector,
    const std::string& where) {
  if (files.empty()) {
    fail("No GGUF files found in " + where);
  }
  auto finish = [&](const fs::path& file) {
    refuse_split(file);
    return fs::absolute(file).string();
  };
  if (!selector.empty()) {
    std::string sel = to_lower(selector);
    std::vector<fs::path> hits;
    std::vector<fs::path> exact;
    for (const auto& f : files) {
      std::string name = f.filename().string();
      std::string low = to_lower(name);
      if (low == sel || low == sel + ".gguf" ||
          low.find(sel) != std::string::npos) {
        hits.push_back(f);
      }
      if (to_lower(gguf_quant_tag(name)) == sel || low == sel ||
          low == sel + ".gguf") {
        exact.push_back(f);
      }
    }
    if (exact.size() == 1) {
      return finish(exact[0]);
    }
    if (hits.size() == 1) {
      return finish(hits[0]);
    }
    if (hits.empty()) {
      std::string msg = "No GGUF file matching '" + selector + "' in " + where +
          ". Available files:";
      for (const auto& f : files) {
        msg += "\n  " + f.filename().string();
      }
      fail(msg);
    }
    std::string msg = "Several GGUF files match '" + selector + "':";
    for (const auto& f : hits) {
      msg += "\n  " + f.filename().string();
    }
    fail(msg);
  }
  if (files.size() == 1) {
    return finish(files[0]);
  }
  std::string msg = "Several GGUF files found in " + where + ":";
  for (const auto& f : files) {
    msg += "\n  " + f.filename().string();
  }
  msg +=
      "\nChoose one with repo/id:filename-or-quant-tag, for example "
      "Qwen/Qwen3-0.6B-GGUF:Q8_0";
  fail(msg);
}

fs::path snapshot_dir(const std::string& repo_id) {
  fs::path repo_dir = hf_hub_cache() / repo_cache_name(repo_id);
  std::string rev = fs::is_directory(repo_dir) ? read_ref(repo_dir) : "";
  fs::path snap = repo_dir / "snapshots" / rev;
  if (rev.empty() || !fs::is_directory(snap)) {
    fail(
        "Model '" + repo_id +
        "' is not in the local Hugging Face cache.\n"
        "Download it with:\n  hf download " +
        repo_id);
  }
  return snap;
}

bool looks_like_moe(const std::string& model_type) {
  return model_type.find("moe") != std::string::npos ||
      model_type.find("mixtral") != std::string::npos;
}

std::string family_list() {
  std::string s;
  auto fam = supported_families();
  for (size_t i = 0; i < fam.size(); ++i) {
    if (i) {
      s += ", ";
    }
    s += fam[i];
  }
  return s;
}

} // namespace

std::vector<std::string> supported_families() {
  return {
      "qwen3_5",
      "qwen3_5_moe",
      "qwen3_moe",
      "qwen4_moe",
      "llama",
      "mistral",
      "qwen2",
      "qwen3"};
}

ResolvedModel resolve_model(const std::string& model_arg) {
  ResolvedModel out;
  out.display = model_arg;

  std::string selector;
  std::string base = model_arg;
  fs::path full_path(model_arg);
  // A local path may contain ':'. Split a selector only when the whole
  // argument is not itself a file or a directory.
  if (!fs::exists(full_path)) {
    auto colon = model_arg.rfind(':');
    if (colon != std::string::npos && colon > 1 &&
        model_arg.find("://") == std::string::npos) {
      base = model_arg.substr(0, colon);
      selector = model_arg.substr(colon + 1);
    }
  }

  fs::path as_path(base);
  if (fs::is_regular_file(as_path) && as_path.extension() == ".gguf") {
    if (is_mmproj(as_path.filename().string())) {
      fail("mmproj GGUF files are not language models: " + base);
    }
    refuse_split(as_path);
    out.is_gguf = true;
    out.gguf_file = fs::absolute(as_path).string();
    out.dir = fs::absolute(as_path.parent_path()).string();
    return out;
  }

  auto resolve_dir = [&](const fs::path& dir) {
    out.dir = fs::absolute(dir).string();
    bool has_st = dir_has_safetensors(dir);
    auto ggufs = list_ggufs(dir);
    if (!selector.empty()) {
      out.is_gguf = true;
      out.gguf_file = pick_gguf(ggufs, selector, out.dir);
      return;
    }
    if (has_st || fs::exists(dir / "config.json")) {
      out.is_gguf = false;
      return;
    }
    if (!ggufs.empty()) {
      out.is_gguf = true;
      out.gguf_file = pick_gguf(ggufs, "", out.dir);
      return;
    }
    fail("No config.json, safetensors, or GGUF weights found in " + out.dir);
  };

  if (fs::is_directory(as_path)) {
    resolve_dir(as_path);
    return out;
  }

  if (base.find('/') == std::string::npos) {
    fail(
        "Model path not found: " + model_arg +
        "\nPass a local directory, a .gguf file, or a Hugging Face repo id.");
  }

  resolve_dir(snapshot_dir(base));
  return out;
}

std::unique_ptr<Model> load_model(const ResolvedModel& resolved) {
  if (resolved.is_gguf) {
    GgufFileInfo owned;
    const GgufFileInfo* info_ptr = resolved.gguf_info.get();
    if (!info_ptr) {
      owned = read_gguf_info(resolved.gguf_file);
      info_ptr = &owned;
    }
    const GgufFileInfo& info = *info_ptr;
    std::string why;
    if (!gguf_example_supported(info, &why)) {
      fail(why);
    }
    auto meta = info.meta;
    std::unordered_map<std::string, mx::array> weights =
        load_gguf_weights(resolved.gguf_file, info);

    LlamaConfig cfg = parse_llama_gguf_config(meta);
    std::string arch;
    auto it = meta.find("general.architecture");
    if (it != meta.end()) {
      if (const auto* s = std::get_if<std::string>(&it->second)) {
        arch = *s;
      }
    }
    std::optional<mx::array> rope_freqs;
    prepare_gguf_llama_weights(cfg, arch, info, weights, rope_freqs);
    if (weights.find("lm_head.weight") == weights.end() &&
        weights.find("lm_head.scales") == weights.end()) {
      cfg.tie_word_embeddings = true;
    }
    auto model = std::make_unique<LlamaModel>(
        LlamaModel::load_gguf(cfg, std::move(weights), rope_freqs));
    return model;
  }

  fs::path dir(resolved.dir);
  if (!fs::exists(dir / "config.json")) {
    fail("Missing config.json in " + resolved.dir);
  }
  json root = json::parse(read_file(dir / "config.json"));
  std::string model_type = root.value("model_type", "");
  json text = root.contains("text_config") ? root["text_config"] : root;
  std::string text_type = text.value("model_type", model_type);
  refuse_foreign_quantization(root, text);
  if (model_type == "qwen4_moe" || text_type == "qwen4_moe" ||
      text_type == "qwen4_moe_text") {
    return std::make_unique<Qwen4MoeModel>(Qwen4MoeModel::load(resolved.dir));
  }
  if (model_type == "qwen3_5_moe" || text_type == "qwen3_5_moe" ||
      text_type == "qwen3_5_moe_text") {
    return std::make_unique<Qwen35Model>(Qwen35Model::load(resolved.dir));
  }
  if (model_type == "qwen3_moe" || text_type == "qwen3_moe") {
    return std::make_unique<LlamaModel>(
        LlamaModel::load_safetensors(resolved.dir));
  }
  if (looks_like_moe(model_type) || looks_like_moe(text_type) ||
      text.value("num_experts", 0) > 0 ||
      text.value("num_local_experts", 0) > 0) {
    fail(
        "Mixture-of-experts model_type '" + model_type +
        "' is not supported yet");
  }
  if (model_type == "qwen3_5" || text_type == "qwen3_5" ||
      text_type == "qwen3_5_text") {
    return std::make_unique<Qwen35Model>(Qwen35Model::load(resolved.dir));
  }
  if (model_type == "llama" || model_type == "mistral" ||
      model_type == "qwen2" || model_type == "qwen3") {
    return std::make_unique<LlamaModel>(
        LlamaModel::load_safetensors(resolved.dir));
  }
  fail(
      "Unknown model_type '" + model_type +
      "'. Supported families: " + family_list());
}

} // namespace chat
