// Copyright © 2026 Michael Vergoz

#include "chat_template.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <utility>

#include <minja/minja.hpp>

#include "gguf_load.h"
#include "layers.h"

namespace fs = std::filesystem;

namespace chat {
namespace {

std::string template_from_json_field(const json& field) {
  if (field.is_string()) {
    return field.get<std::string>();
  }
  if (field.is_array()) {
    std::string fallback;
    for (const auto& item : field) {
      if (!item.is_object()) {
        continue;
      }
      std::string name = item.value("name", "");
      std::string text =
          item.value("template", item.value("chat_template", ""));
      if (name == "default" && !text.empty()) {
        return text;
      }
      if (fallback.empty()) {
        fallback = text;
      }
    }
    return fallback;
  }
  return "";
}

std::string find_template_in_dir(const fs::path& dir) {
  fs::path jinja = dir / "chat_template.jinja";
  if (fs::exists(jinja)) {
    return read_file(jinja);
  }
  fs::path cfg = dir / "tokenizer_config.json";
  if (fs::exists(cfg)) {
    json j = json::parse(read_file(cfg));
    if (j.contains("chat_template")) {
      std::string t = template_from_json_field(j["chat_template"]);
      if (!t.empty()) {
        return t;
      }
    }
  }
  return "";
}

std::string find_template_in_gguf(const ResolvedModel& resolved) {
  GgufFileInfo owned;
  const GgufFileInfo* info = resolved.gguf_info.get();
  if (!info) {
    owned = read_gguf_info(resolved.gguf_file);
    info = &owned;
  }
  auto it = info->meta.find("tokenizer.chat_template");
  if (it == info->meta.end()) {
    return "";
  }
  const auto* s = std::get_if<std::string>(&it->second);
  return s ? *s : "";
}

} // namespace

struct ChatTemplate::Impl {
  std::shared_ptr<minja::TemplateNode> root;
};

ChatTemplate::ChatTemplate(
    std::string source,
    std::string bos_token,
    std::string eos_token)
    : impl_(std::make_unique<Impl>()),
      source_(std::move(source)),
      bos_token_(std::move(bos_token)),
      eos_token_(std::move(eos_token)) {
  impl_->root = minja::Parser::parse(
      source_,
      {/* .trim_blocks = */ true,
       /* .lstrip_blocks = */ true,
       /* .keep_trailing_newline = */ false});
  supports_thinking_ = source_.find("enable_thinking") != std::string::npos;
  try {
    std::vector<ChatMessage> probe = {
        {"system", "SYSTEM_PROBE_TEXT"}, {"user", "USER_PROBE_TEXT"}};
    std::string rendered = render(probe, false, false);
    supports_system_role_ =
        rendered.find("SYSTEM_PROBE_TEXT") != std::string::npos;
  } catch (...) {
    supports_system_role_ = false;
  }
}

ChatTemplate::~ChatTemplate() = default;
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;

std::string ChatTemplate::render(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking) const {
  nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
  for (const auto& m : messages) {
    msgs.push_back({{"role", m.role}, {"content", m.content}});
  }
  auto context = minja::Context::make(
      nlohmann::ordered_json({
          {"messages", msgs},
          {"add_generation_prompt", add_generation_prompt},
      }));
  context->set("bos_token", bos_token_);
  context->set("eos_token", eos_token_);
  context->set("enable_thinking", enable_thinking);
  // minja has no sort filter. Qwen4's template sorts tool results with
  // `sort(attribute='position')`.
  context->set(
      "sort",
      minja::Value::callable(
          [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) {
            args.expectArgs("sort", {1, 1}, {0, 2});
            minja::Value items = args.args[0];
            if (!items.is_array()) {
              throw std::runtime_error("sort expects a list");
            }
            std::string attribute;
            if (args.has_named("attribute") &&
                !args.get_named("attribute").is_null()) {
              attribute = args.get_named("attribute").get<std::string>();
            }
            bool reverse = false;
            if (args.has_named("reverse")) {
              reverse = args.get_named("reverse").to_bool();
            }
            std::vector<minja::Value> values;
            values.reserve(items.size());
            items.for_each([&](minja::Value& item) { values.push_back(item); });
            std::stable_sort(
                values.begin(),
                values.end(),
                [&](const minja::Value& a, const minja::Value& b) {
                  minja::Value left = a;
                  minja::Value right = b;
                  if (!attribute.empty()) {
                    left = a.is_object() && a.contains(attribute)
                        ? a.at(minja::Value(attribute))
                        : minja::Value();
                    right = b.is_object() && b.contains(attribute)
                        ? b.at(minja::Value(attribute))
                        : minja::Value();
                  }
                  auto less = [](const minja::Value& x, const minja::Value& y) {
                    if (x.is_null() && y.is_null()) {
                      return false;
                    }
                    if (x.is_null()) {
                      return false;
                    }
                    if (y.is_null()) {
                      return true;
                    }
                    if (x.is_number() && y.is_number()) {
                      return x.get<double>() < y.get<double>();
                    }
                    return x.dump() < y.dump();
                  };
                  return reverse ? less(right, left) : less(left, right);
                });
            return minja::Value::array(std::move(values));
          }));
  auto now = std::chrono::system_clock::now();
  context->set(
      "strftime_now",
      minja::Value::callable([now](
                                 const std::shared_ptr<minja::Context>&,
                                 minja::ArgumentsValue& args) {
        args.expectArgs("strftime_now", {1, 1}, {0, 0});
        auto format = args.args[0].get<std::string>();
        auto time = std::chrono::system_clock::to_time_t(now);
        auto local_time = *std::localtime(&time);
        std::ostringstream ss;
        ss << std::put_time(&local_time, format.c_str());
        return minja::Value(ss.str());
      }));
  try {
    return impl_->root->render(context);
  } catch (const std::exception& e) {
    fail(std::string("Failed to render the chat template: ") + e.what());
  }
}

std::string ChatTemplate::continuation_suffix(
    const ChatMessage& user,
    bool enable_thinking) const {
  // qwen3_5 keeps previous turns in the cache as generated, including any
  // think block the model actually produced. A dummy history locates the
  // text that follows the previous end-of-turn token even when the
  // template would rewrite that earlier assistant message.
  std::string dummy_asst = "CHAT_DUMMY_ASSISTANT_B";
  if (user.content.find(dummy_asst) != std::string::npos) {
    dummy_asst = "CHAT_DUMMY_ASSISTANT_B_ALT";
  }
  std::vector<ChatMessage> full = {
      {"user", "CHAT_DUMMY_USER_A"}, {"assistant", dummy_asst}, user};
  std::string full_text = render(full, true, enable_thinking);
  if (eos_token_.empty()) {
    fail("Chat template continuation needs an end-of-turn token");
  }
  size_t sent = full_text.find(dummy_asst);
  if (sent == std::string::npos) {
    fail("Chat template dropped the previous assistant turn");
  }
  size_t eos = full_text.find(eos_token_, sent + dummy_asst.size());
  if (eos == std::string::npos) {
    fail(
        "Rendered continuation does not close the previous turn with '" +
        eos_token_ + "'");
  }
  return full_text.substr(eos + eos_token_.size());
}

ChatTemplate load_chat_template(
    const ResolvedModel& resolved,
    const std::string& bos_token,
    const std::string& eos_token) {
  std::string source;
  if (resolved.is_gguf) {
    source = find_template_in_gguf(resolved);
    if (source.empty()) {
      source = find_template_in_dir(resolved.dir);
    }
  } else {
    source = find_template_in_dir(resolved.dir);
  }
  if (source.empty()) {
    fail(
        "No chat template found. Provide chat_template.jinja, "
        "tokenizer_config.json with chat_template, or tokenizer.chat_template "
        "in the GGUF file.");
  }
  return ChatTemplate(std::move(source), bos_token, eos_token);
}

} // namespace chat
