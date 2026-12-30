// Copyright © 2026 Michael Vergoz

#include "tokenizer.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "gguf_load.h"
#include "layers.h"
#include "tokenizers_cpp.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace chat {
namespace {

bool is_continuation_byte(unsigned char c) {
  return (c & 0xC0) == 0x80;
}

size_t complete_utf8_prefix(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t need = 1;
    if (c < 0x80) {
      need = 1;
    } else if ((c & 0xE0) == 0xC0) {
      need = 2;
    } else if ((c & 0xF0) == 0xE0) {
      need = 3;
    } else if ((c & 0xF8) == 0xF0) {
      need = 4;
    } else {
      ++i;
      continue;
    }
    if (i + need > s.size()) {
      break;
    }
    bool ok = true;
    for (size_t k = 1; k < need; ++k) {
      if (!is_continuation_byte(static_cast<unsigned char>(s[i + k]))) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      ++i;
      continue;
    }
    i += need;
  }
  return i;
}

constexpr char kReplacement[] = "\xEF\xBF\xBD";

std::string strip_trailing_replacements(std::string text) {
  const size_t n = sizeof(kReplacement) - 1;
  while (text.size() >= n &&
         text.compare(text.size() - n, n, kReplacement) == 0) {
    text.resize(text.size() - n);
  }
  return text;
}

std::string utf8_delta(const std::string& complete, std::string& printed) {
  if (complete.size() < printed.size() ||
      complete.compare(0, printed.size(), printed) != 0) {
    return "";
  }
  std::string delta = complete.substr(printed.size());
  printed = complete;
  return delta;
}

std::string token_string(const json& node) {
  if (node.is_string()) {
    return node.get<std::string>();
  }
  if (node.is_object() && node.contains("content")) {
    return node["content"].get<std::string>();
  }
  return "";
}

const char* pretok_regex(const std::string& name) {
  if (name == "llama-bpe" || name == "llama3" || name == "smaug-bpe") {
    return "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| "
           "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  }
  if (name == "qwen2") {
    return "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?"
           "[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  }
  if (name == "qwen35") {
    return "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{"
           "N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  }
  if (name == "default" || name == "gpt-2" || name.empty()) {
    return nullptr; // ByteLevel default
  }
  return "";
}

json sequence_split(const std::string& pattern) {
  return json{
      {"type", "Sequence"},
      {"pretokenizers",
       json::array(
           {{{"type", "Split"},
             {"pattern", {{"Regex", pattern}}},
             {"behavior", "Isolated"},
             {"invert", false}},
            {{"type", "ByteLevel"},
             {"add_prefix_space", false},
             {"trim_offsets", false},
             {"use_regex", false}}})}};
}

std::string build_bpe_json(
    const std::vector<std::string>& tokens,
    const std::vector<std::string>& merges,
    const std::vector<int>& types,
    const std::string& pre,
    int unk_id) {
  const char* regex = pretok_regex(pre);
  if (regex && regex[0] == '\0') {
    throw std::runtime_error(
        "Unsupported GGUF pre-tokenizer '" + pre +
        "'. Supported names: llama-bpe, qwen2, default.");
  }
  json vocab = json::object();
  json added = json::array();
  for (size_t i = 0; i < tokens.size(); ++i) {
    vocab[tokens[i]] = static_cast<int>(i);
    int ty = i < types.size() ? types[i] : 1;
    if (ty == 3 || ty == 4) {
      added.push_back(
          {{"id", static_cast<int>(i)},
           {"content", tokens[i]},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", false},
           {"special", ty == 3}});
    }
  }
  json merge_arr = json::array();
  for (const auto& m : merges) {
    merge_arr.push_back(m);
  }
  json pretokenizer;
  bool llama_bpe = pre == "llama-bpe" || pre == "llama3" || pre == "smaug-bpe";
  bool qwen = pre == "qwen2" || pre == "qwen35";
  if (!regex) {
    pretokenizer = {
        {"type", "ByteLevel"},
        {"add_prefix_space", false},
        {"trim_offsets", true},
        {"use_regex", true}};
  } else {
    pretokenizer = sequence_split(regex);
  }
  json normalizer = nullptr;
  if (qwen) {
    normalizer = {{"type", "NFC"}};
  }
  json root = {
      {"version", "1.0"},
      {"truncation", nullptr},
      {"padding", nullptr},
      {"added_tokens", added},
      {"normalizer", normalizer},
      {"pre_tokenizer", pretokenizer},
      {"post_processor",
       {{"type", "ByteLevel"},
        {"add_prefix_space", false},
        {"trim_offsets", false},
        {"use_regex", !qwen}}},
      {"decoder",
       {{"type", "ByteLevel"},
        {"add_prefix_space", !qwen},
        {"trim_offsets", !qwen},
        {"use_regex", !qwen}}},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token",
         unk_id >= 0 ? json(tokens[static_cast<size_t>(unk_id)])
                     : json(nullptr)},
        {"continuing_subword_prefix", qwen ? json("") : json(nullptr)},
        {"end_of_word_suffix", qwen ? json("") : json(nullptr)},
        {"fuse_unk", false},
        {"byte_fallback", false},
        {"ignore_merges", llama_bpe},
        {"vocab", vocab},
        {"merges", merge_arr}}}};
  return root.dump();
}

std::vector<size_t> utf8_offsets(const std::string& s) {
  std::vector<size_t> off;
  off.push_back(0);
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t n = 1;
    if ((c & 0xE0) == 0xC0) {
      n = 2;
    } else if ((c & 0xF0) == 0xE0) {
      n = 3;
    } else if ((c & 0xF8) == 0xF0) {
      n = 4;
    }
    i += n;
    if (i > s.size()) {
      i = s.size();
    }
    off.push_back(i);
  }
  return off;
}

// Same ranking as transformers.generate_merges(..., vocab_scores).
json spm_merges(
    const std::vector<std::string>& tokens,
    const std::vector<float>& scores,
    const std::vector<int>& types) {
  std::unordered_map<std::string, int> vocab;
  std::unordered_set<std::string> skip;
  for (size_t i = 0; i < tokens.size(); ++i) {
    vocab[tokens[i]] = static_cast<int>(i);
    int ty = i < types.size() ? types[i] : 1;
    if (ty != 1) {
      skip.insert(tokens[i]);
    }
  }
  struct Merge {
    std::string left;
    std::string right;
    float score = 0.0f;
    size_t left_len = 0;
    size_t right_len = 0;
  };
  std::vector<Merge> merges;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (skip.count(tokens[i])) {
      continue;
    }
    auto off = utf8_offsets(tokens[i]);
    size_t ncp = off.size() - 1;
    std::vector<Merge> local;
    for (size_t index = 1; index < ncp; ++index) {
      std::string left = tokens[i].substr(0, off[index]);
      std::string right = tokens[i].substr(off[index]);
      if (skip.count(left) || skip.count(right)) {
        continue;
      }
      if (vocab.find(left) == vocab.end() || vocab.find(right) == vocab.end()) {
        continue;
      }
      Merge m;
      m.left = std::move(left);
      m.right = std::move(right);
      m.score = i < scores.size() ? scores[i] : 0.0f;
      m.left_len = index;
      m.right_len = ncp - index;
      local.push_back(std::move(m));
    }
    std::sort(local.begin(), local.end(), [&](const Merge& a, const Merge& b) {
      return std::tuple<int, int>(vocab[a.left], vocab[a.right]) <
          std::tuple<int, int>(vocab[b.left], vocab[b.right]);
    });
    merges.insert(merges.end(), local.begin(), local.end());
  }
  std::sort(merges.begin(), merges.end(), [](const Merge& a, const Merge& b) {
    if (a.score != b.score) {
      return a.score > b.score;
    }
    if (a.left_len != b.left_len) {
      return a.left_len > b.left_len;
    }
    return a.right_len > b.right_len;
  });
  json out = json::array();
  for (const auto& m : merges) {
    out.push_back(m.left + " " + m.right);
  }
  return out;
}

bool scores_rank_merges(const std::vector<float>& scores) {
  if (scores.size() < 2) {
    return false;
  }
  float first = scores.front();
  for (float s : scores) {
    if (s != first) {
      return true;
    }
  }
  return false;
}

json stored_or_generated_merges(
    const std::vector<std::string>& tokens,
    const std::vector<float>& scores,
    const std::vector<int>& types,
    const std::vector<std::string>* stored) {
  // llama.cpp writes real SentencePiece scores for most files. Some
  // converters store zeros and keep the BPE merge list instead.
  if (!scores_rank_merges(scores) && stored && !stored->empty()) {
    json out = json::array();
    for (const auto& m : *stored) {
      out.push_back(m);
    }
    return out;
  }
  return spm_merges(tokens, scores, types);
}

std::string build_spm_json(
    const std::vector<std::string>& tokens,
    const std::vector<float>& scores,
    const std::vector<int>& types,
    const std::vector<std::string>* stored_merges,
    int unk_id,
    bool add_space_prefix) {
  json vocab = json::object();
  json added = json::array();
  for (size_t i = 0; i < tokens.size(); ++i) {
    vocab[tokens[i]] = static_cast<int>(i);
    int ty = i < types.size() ? types[i] : 1;
    // Type 6 is a byte fallback piece. Adding it as an added token would
    // turn the literal text "<0x0A>" into a newline.
    if (ty == 3 || ty == 4) {
      added.push_back(
          {{"id", static_cast<int>(i)},
           {"content", tokens[i]},
           {"single_word", false},
           {"lstrip", false},
           {"rstrip", false},
           {"normalized", false},
           {"special", ty == 3}});
    }
  }
  json decoders = json::array(
      {{{"type", "Replace"}, {"pattern", {{"String", "▁"}}}, {"content", " "}},
       {{"type", "ByteFallback"}},
       {{"type", "Fuse"}}});
  if (add_space_prefix) {
    decoders.push_back(
        {{"type", "Strip"}, {"content", " "}, {"start", 1}, {"stop", 0}});
  }
  json normalizer_steps = json::array();
  if (add_space_prefix) {
    normalizer_steps.push_back({{"type", "Prepend"}, {"prepend", "▁"}});
  }
  normalizer_steps.push_back(
      {{"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", "▁"}});
  json root = {
      {"version", "1.0"},
      {"truncation", nullptr},
      {"padding", nullptr},
      {"added_tokens", added},
      {"normalizer", {{"type", "Sequence"}, {"normalizers", normalizer_steps}}},
      {"pre_tokenizer", nullptr},
      {"post_processor", nullptr},
      {"decoder", {{"type", "Sequence"}, {"decoders", decoders}}},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token",
         unk_id >= 0 && unk_id < static_cast<int>(tokens.size())
             ? json(tokens[static_cast<size_t>(unk_id)])
             : json("<unk>")},
        {"continuing_subword_prefix", nullptr},
        {"end_of_word_suffix", nullptr},
        {"fuse_unk", true},
        {"byte_fallback", true},
        {"ignore_merges", false},
        {"vocab", vocab},
        {"merges",
         stored_or_generated_merges(tokens, scores, types, stored_merges)}}}};
  return root.dump();
}

std::unique_ptr<tokenizers::Tokenizer> load_dir_tokenizer(
    const fs::path& dir,
    std::string* used) {
  fs::path json_path = dir / "tokenizer.json";
  if (fs::exists(json_path)) {
    auto tok = tokenizers::Tokenizer::FromBlobJSON(read_file(json_path));
    if (!tok) {
      throw std::runtime_error("Failed to load tokenizer.json");
    }
    *used = json_path.string();
    return tok;
  }
  fs::path sp = dir / "tokenizer.model";
  if (fs::exists(sp)) {
    auto tok = tokenizers::Tokenizer::FromBlobSentencePiece(read_file(sp));
    if (tok) {
      *used = sp.string();
      return tok;
    }
  }
  throw std::runtime_error(
      "Missing tokenizer.json in " + dir.string() +
      (fs::exists(sp) ? " (tokenizer.model could not be loaded)" : "") +
      ". Provide tokenizer.json, or tokenizer.model if tokenizers-cpp can "
      "read it.");
}

} // namespace

Tokenizer::Tokenizer(const ResolvedModel& resolved) {
  fs::path dir(resolved.dir);
  std::string used;
  if (!resolved.is_gguf) {
    tok_ = load_dir_tokenizer(dir, &used);
  } else if (fs::exists(dir / "tokenizer.json") && resolved.gguf_file.empty()) {
    tok_ = load_dir_tokenizer(dir, &used);
  } else {
    GgufFileInfo owned;
    const GgufFileInfo* info_ptr = resolved.gguf_info.get();
    if (!info_ptr) {
      owned = read_gguf_info(resolved.gguf_file);
      info_ptr = &owned;
    }
    auto meta = info_ptr->meta;
    const auto* tokens = gguf_meta_strings(meta, "tokenizer.ggml.tokens");
    if (!tokens || tokens->empty()) {
      if (fs::exists(dir / "tokenizer.json")) {
        tok_ = load_dir_tokenizer(dir, &used);
      } else {
        throw std::runtime_error(
            "GGUF file has no tokenizer.ggml.tokens metadata");
      }
    } else {
      std::string model = gguf_meta_string(meta, "tokenizer.ggml.model");
      std::string pre = gguf_meta_string(meta, "tokenizer.ggml.pre");
      auto types = gguf_meta_ints(meta, "tokenizer.ggml.token_type");
      int unk = gguf_meta_int(meta, "tokenizer.ggml.unknown_token_id", 0);
      std::string blob;
      if (model == "gpt2" || model == "bpe") {
        const auto* merges = gguf_meta_strings(meta, "tokenizer.ggml.merges");
        if (!merges) {
          throw std::runtime_error("GGUF BPE tokenizer is missing merges");
        }
        if (pre.empty()) {
          std::string arch = gguf_meta_string(meta, "general.architecture");
          if (arch == "qwen2" || arch == "qwen3") {
            pre = "qwen2";
          } else if (arch == "llama" || arch == "mistral") {
            pre = "llama-bpe";
          } else {
            pre = "default";
          }
        }
        blob = build_bpe_json(*tokens, *merges, types, pre, unk);
      } else if (model == "llama" || model == "spm") {
        auto scores = gguf_meta_floats(meta, "tokenizer.ggml.scores");
        const auto* stored_merges =
            gguf_meta_strings(meta, "tokenizer.ggml.merges");
        bool add_space =
            gguf_meta_bool(meta, "tokenizer.ggml.add_space_prefix", true);
        blob = build_spm_json(
            *tokens, scores, types, stored_merges, unk, add_space);
      } else {
        throw std::runtime_error(
            "Unsupported GGUF tokenizer model '" + model +
            "'. Supported: gpt2 (BPE) and llama (SentencePiece).");
      }
      tok_ = tokenizers::Tokenizer::FromBlobJSON(blob);
      if (!tok_) {
        throw std::runtime_error(
            "Failed to build a tokenizer from GGUF metadata");
      }
    }
    bos_id_ = gguf_meta_int(meta, "tokenizer.ggml.bos_token_id", -1);
    int eos = gguf_meta_int(meta, "tokenizer.ggml.eos_token_id", -1);
    int eot = gguf_meta_int(meta, "tokenizer.ggml.eot_token_id", -1);
    int eom = gguf_meta_int(meta, "tokenizer.ggml.eom_token_id", -1);
    if (eos >= 0) {
      eos_ids_.insert(eos);
    }
    if (eot >= 0) {
      eos_ids_.insert(eot);
    }
    if (eom >= 0) {
      eos_ids_.insert(eom);
    }
    add_bos_ =
        gguf_meta_bool(meta, "tokenizer.ggml.add_bos_token", bos_id_ >= 0);
    if (bos_id_ >= 0) {
      bos_token_ = tok_->IdToToken(bos_id_);
    }
    // Interrupted turns close with the template end-of-turn token. Llama 3
    // stores that id in eot_token_id; eos_token_id is <|end_of_text|>.
    int turn = eot >= 0 ? eot : eos;
    if (turn >= 0) {
      eos_token_ = tok_->IdToToken(turn);
    }
  }

  fs::path cfg_path = dir / "tokenizer_config.json";
  if (fs::exists(cfg_path)) {
    json cfg = json::parse(read_file(cfg_path));
    if (cfg.contains("eos_token")) {
      eos_token_ = token_string(cfg["eos_token"]);
      int32_t id = tok_->TokenToId(eos_token_);
      if (id >= 0) {
        eos_ids_.insert(id);
      }
    }
    if (cfg.contains("bos_token") && !cfg["bos_token"].is_null()) {
      bos_token_ = token_string(cfg["bos_token"]);
      bos_id_ = tok_->TokenToId(bos_token_);
    }
    if (cfg.contains("add_bos_token") && cfg["add_bos_token"].is_boolean()) {
      add_bos_ = cfg["add_bos_token"].get<bool>();
    }
  }
  if (eos_token_.empty() && !eos_ids_.empty()) {
    eos_token_ = tok_->IdToToken(*eos_ids_.begin());
  }
}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
  return tok_->Encode(text);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  return tok_->Decode(ids);
}

void Tokenizer::add_eos(int32_t id) {
  eos_ids_.insert(id);
  if (eos_token_.empty()) {
    eos_token_ = tok_->IdToToken(id);
  }
}

int32_t Tokenizer::turn_eos_id() const {
  if (!eos_token_.empty()) {
    int32_t id = tok_->TokenToId(eos_token_);
    if (id >= 0) {
      return id;
    }
  }
  if (eos_ids_.empty()) {
    throw std::runtime_error("Tokenizer has no end-of-turn token");
  }
  return *eos_ids_.begin();
}

std::vector<int32_t> Tokenizer::encode_prompt(const std::string& text) const {
  std::vector<int32_t> ids = encode(text);
  if (add_bos_ && bos_id_ >= 0) {
    if (ids.empty() || ids.front() != bos_id_) {
      ids.insert(ids.begin(), bos_id_);
    }
  }
  return ids;
}

StreamDetokenizer::StreamDetokenizer(const Tokenizer& tokenizer)
    : tokenizer_(tokenizer) {}

void StreamDetokenizer::reset() {
  tokens_.clear();
  printed_.clear();
}

std::string StreamDetokenizer::add_token(int32_t token) {
  tokens_.push_back(token);
  std::string decoded = strip_trailing_replacements(tokenizer_.decode(tokens_));
  size_t n = complete_utf8_prefix(decoded);
  std::string delta = utf8_delta(decoded.substr(0, n), printed_);
  // Keep the last token as context. Tekken/SentencePiece drop a leading
  // space when a window starts at a word piece, so a bare reset would
  // print "Arcde" instead of "Arc de".
  if (tokens_.size() >= 32 && tokenizer_.decode(tokens_) == printed_) {
    int32_t last = tokens_.back();
    tokens_.assign(1, last);
    printed_ = tokenizer_.decode(tokens_);
  }
  return delta;
}

std::string StreamDetokenizer::finalize() {
  return utf8_delta(tokenizer_.decode(tokens_), printed_);
}

} // namespace chat
