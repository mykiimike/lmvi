// Copyright © 2026 Michael Vergoz

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "model.h"

namespace chat {

struct ChatMessage {
  std::string role;
  std::string content;
};

class ChatTemplate {
 public:
  ChatTemplate(
      std::string source,
      std::string bos_token,
      std::string eos_token);
  ~ChatTemplate();
  ChatTemplate(ChatTemplate&&) noexcept;
  ChatTemplate& operator=(ChatTemplate&&) noexcept;
  ChatTemplate(const ChatTemplate&) = delete;
  ChatTemplate& operator=(const ChatTemplate&) = delete;

  bool supports_thinking() const {
    return supports_thinking_;
  }
  bool supports_system_role() const {
    return supports_system_role_;
  }

  std::string render(
      const std::vector<ChatMessage>& messages,
      bool add_generation_prompt,
      bool enable_thinking) const;

  // Suffix after a closed turn already in the cache. Used by qwen3_5,
  // whose previous turns must stay as generated. A dummy history is
  // rendered with the new user message; the suffix is the text after the
  // dummy assistant end-of-turn token.
  std::string continuation_suffix(const ChatMessage& user, bool enable_thinking)
      const;

  const std::string& source() const {
    return source_;
  }
  const std::string& bos_token() const {
    return bos_token_;
  }
  const std::string& eos_token() const {
    return eos_token_;
  }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string source_;
  std::string bos_token_;
  std::string eos_token_;
  bool supports_thinking_ = false;
  bool supports_system_role_ = true;
};

ChatTemplate load_chat_template(
    const ResolvedModel& resolved,
    const std::string& bos_token,
    const std::string& eos_token);

} // namespace chat
