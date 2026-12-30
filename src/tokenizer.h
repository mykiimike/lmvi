// Copyright © 2026 Michael Vergoz

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mlx/mlx.h"
#include "model.h"

namespace tokenizers {
class Tokenizer;
}

namespace chat {

class Tokenizer {
 public:
  explicit Tokenizer(const ResolvedModel& resolved);
  ~Tokenizer();
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  std::vector<int32_t> encode(const std::string& text) const;
  std::string decode(const std::vector<int32_t>& ids) const;

  const std::unordered_set<int32_t>& eos_ids() const {
    return eos_ids_;
  }

  void add_eos(int32_t id);

  int32_t bos_id() const {
    return bos_id_;
  }
  bool add_bos() const {
    return add_bos_;
  }
  const std::string& bos_token() const {
    return bos_token_;
  }
  const std::string& eos_token() const {
    return eos_token_;
  }
  int32_t turn_eos_id() const;

  // Prepend BOS once when the tokenizer asks for it and the rendered
  // prompt does not already start with that token.
  std::vector<int32_t> encode_prompt(const std::string& text) const;

 private:
  std::unique_ptr<tokenizers::Tokenizer> tok_;
  std::unordered_set<int32_t> eos_ids_;
  int32_t bos_id_ = -1;
  bool add_bos_ = false;
  std::string bos_token_;
  std::string eos_token_;
};

class StreamDetokenizer {
 public:
  explicit StreamDetokenizer(const Tokenizer& tokenizer);

  void reset();
  // Returns newly completed UTF-8 text. Incomplete sequences are held back.
  std::string add_token(int32_t token);
  std::string finalize();

 private:
  const Tokenizer& tokenizer_;
  std::vector<int32_t> tokens_;
  std::string printed_;
};

} // namespace chat
