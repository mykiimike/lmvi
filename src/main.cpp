// Copyright © 2026 Michael Vergoz

#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "chat_template.h"
#include "generate.h"
#include "gguf_load.h"
#include "mlx/mlx.h"
#include "model.h"
#include "probe.h"
#include "tokenizer.h"
#include "transport.h"

namespace {

chat::ViewerLink* g_viewer = nullptr;
volatile sig_atomic_t g_stop = 0;

void on_signal(int) {
  g_stop = 1;
  if (g_viewer) {
    g_viewer->shutdown();
  }
  _exit(130);
}

struct Args {
  std::string model;
  int max_tokens = 0; // 0 = until end-of-turn
  float temp = 0.0f;
  float top_p = 1.0f;
  std::optional<uint64_t> seed;
  std::optional<std::string> system_prompt;
  std::optional<std::string> prompt;
  bool think = false;
  bool visualize = false;
  float fade = chat::kDefaultFade;
  float rotate_speed = chat::kDefaultRotateSpeed;
  bool rotate_speed_set = false;
};

void print_help() {
  std::cerr << "The command list:\n"
            << "- 'q' to exit\n"
            << "- 'r' to reset the chat\n"
            << "- 'h' to display these commands\n";
}

void usage() {
  std::cerr << "Usage: chat --model <dir-or-repo> [options]\n"
            << "  --max-tokens N    0 = until end-of-turn (default 0)\n"
            << "  --temp T          (0 = greedy)\n"
            << "  --top-p P\n"
            << "  --seed S\n"
            << "  --system-prompt TEXT\n"
            << "  --prompt TEXT     single non-interactive turn\n"
            << "  --think           let the model reason before it answers\n"
            << "  --visualize       open the 3D neuron window\n"
            << "  --fade SECONDS    time for a neuron to go dark, 0 to 30 "
               "(default 1.5)\n"
            << "  --rotate-speed DEG  auto-rotation speed, 0 to 90 "
               "(default 10; a value > 0 turns rotation on)\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("Missing value for ") + name);
      }
      return argv[++i];
    };
    if (a == "--model") {
      args.model = need("--model");
    } else if (a == "--max-tokens") {
      args.max_tokens = std::stoi(need("--max-tokens"));
      if (args.max_tokens < 0) {
        throw std::runtime_error("--max-tokens must be >= 0");
      }
    } else if (a == "--temp") {
      args.temp = std::stof(need("--temp"));
    } else if (a == "--top-p") {
      args.top_p = std::stof(need("--top-p"));
    } else if (a == "--seed") {
      args.seed = static_cast<uint64_t>(std::stoull(need("--seed")));
    } else if (a == "--system-prompt") {
      args.system_prompt = need("--system-prompt");
    } else if (a == "--prompt") {
      args.prompt = need("--prompt");
    } else if (a == "--think") {
      args.think = true;
    } else if (a == "--visualize") {
      args.visualize = true;
    } else if (a == "--fade") {
      args.fade = std::stof(need("--fade"));
      if (!(args.fade >= 0.0f && args.fade <= chat::kMaxFade)) {
        throw std::runtime_error("--fade must be between 0 and 30 seconds");
      }
    } else if (a == "--rotate-speed") {
      args.rotate_speed = std::stof(need("--rotate-speed"));
      args.rotate_speed_set = true;
      if (!(args.rotate_speed >= 0.0f &&
            args.rotate_speed <= chat::kMaxRotateSpeed)) {
        throw std::runtime_error(
            "--rotate-speed must be between 0 and 90 degrees per second");
      }
    } else if (a == "-h" || a == "--help") {
      usage();
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown argument: " + a);
    }
  }
  if (args.model.empty()) {
    throw std::runtime_error("Missing --model");
  }
  return args;
}

void print_stats(const chat::GenerateStats& stats) {
  std::cerr << "Prompt: " << stats.prompt_tokens << " tokens, "
            << stats.prompt_tps << " tokens/s\n"
            << "Generation: " << stats.generation_tokens << " tokens, "
            << stats.generation_tps << " tokens/s\n";
}

std::string executable_path(const char* argv0) {
  char buf[PATH_MAX];
  uint32_t size = sizeof(buf);
  if (_NSGetExecutablePath(buf, &size) == 0) {
    char resolved[PATH_MAX];
    if (realpath(buf, resolved)) {
      return resolved;
    }
    return buf;
  }
  if (realpath(argv0, buf)) {
    return buf;
  }
  return argv0;
}

int32_t eos_id_of(const chat::Tokenizer& tokenizer, const chat::Model& model) {
  // The previous Qwen3.5 chat closed a truncated turn with
  // *eos_ids().begin(). tokenizer_config lists <|im_end|> first, then the
  // model config adds <|endoftext|>, and libc++ iterates the latter first.
  // Keep that id so later-turn cache tokens stay identical.
  if ((model.family_name() == "qwen3_5" ||
       model.family_name() == "qwen3_5_moe" ||
       model.family_name() == "qwen4_moe") &&
      !tokenizer.eos_ids().empty()) {
    return *tokenizer.eos_ids().begin();
  }
  return tokenizer.turn_eos_id();
}

void viewer_send_text(
    chat::ViewerLink* viewer,
    uint32_t type,
    const std::string& s) {
  if (viewer && viewer->active()) {
    viewer->sock().send_text(type, s);
  }
}

void viewer_send_u32(chat::ViewerLink* viewer, uint32_t type, uint32_t v) {
  if (viewer && viewer->active()) {
    viewer->sock().send_u32(type, v);
  }
}

void publish_idle(chat::ViewerLink* viewer, chat::ModelCache& cache) {
  if (!viewer || !viewer->active()) {
    return;
  }
  viewer->publish(nullptr, 0, 0.0f, chat::kStateIdle);
  viewer_send_u32(
      viewer,
      chat::kMsgContext,
      static_cast<uint32_t>(chat::cache_token_count(cache)));
  viewer_send_u32(viewer, chat::kMsgState, chat::kStateIdle);
}

struct WindowMsg {
  uint32_t type = 0;
  std::string text;
};

struct TurnOut {
  chat::GenerateResult result;
  std::string text;
};

bool is_prefix(
    const std::vector<int32_t>& prefix,
    const std::vector<int32_t>& full) {
  return prefix.size() <= full.size() &&
      std::equal(prefix.begin(), prefix.end(), full.begin());
}

std::vector<chat::ChatMessage> history_with_user(
    const std::vector<chat::ChatMessage>& history,
    const std::string& user) {
  std::vector<chat::ChatMessage> messages = history;
  messages.push_back({"user", user});
  return messages;
}

// Build the tokens to feed for this turn.
//
// qwen3_5 cannot truncate its cache, and the previous chat kept earlier
// turns as generated (think blocks included). Later turns therefore append
// the dummy-history suffix, which matches those cached tokens.
//
// Other families also append when the cache is a prefix of the newly
// rendered conversation: that keeps the generated token ids instead of
// decoding and re-encoding the assistant text. Templates such as Qwen3
// drop the empty <think> block from earlier assistant turns, so the
// cached ids are then not a prefix of the new render. The cache cannot
// be truncated, so it is rebuilt from the full render and stays a valid
// conversation.
std::vector<int32_t> turn_prompt_ids(
    chat::Model& model,
    chat::ModelCache& cache,
    std::vector<int32_t>& cache_ids,
    chat::Tokenizer& tokenizer,
    const chat::ChatTemplate& templ,
    const std::vector<chat::ChatMessage>& history,
    const std::string& user,
    bool thinking) {
  bool continuation = !cache_ids.empty();
  if (model.family_name() == "qwen3_5" ||
      model.family_name() == "qwen3_5_moe" ||
      model.family_name() == "qwen4_moe") {
    if (continuation) {
      return tokenizer.encode(
          templ.continuation_suffix({"user", user}, thinking));
    }
    return tokenizer.encode_prompt(
        templ.render(history_with_user(history, user), true, thinking));
  }

  std::string formatted =
      templ.render(history_with_user(history, user), true, thinking);
  std::vector<int32_t> full = tokenizer.encode_prompt(formatted);
  if (!continuation) {
    return full;
  }
  if (is_prefix(cache_ids, full) && cache_ids.size() < full.size()) {
    return std::vector<int32_t>(
        full.begin() + static_cast<std::ptrdiff_t>(cache_ids.size()),
        full.end());
  }
  cache = model.make_cache();
  cache_ids.clear();
  return full;
}

void append_ids(
    std::vector<int32_t>& cache_ids,
    const std::vector<int32_t>& ids) {
  cache_ids.insert(cache_ids.end(), ids.begin(), ids.end());
}

TurnOut run_turn(
    chat::Model& model,
    chat::ModelCache& cache,
    std::vector<int32_t>& cache_ids,
    chat::Tokenizer& tokenizer,
    const chat::ChatTemplate& templ,
    const Args& args,
    const std::vector<chat::ChatMessage>& history,
    const std::string& user,
    bool stream,
    chat::ProbeCapture* capture,
    chat::ViewerLink* viewer,
    std::deque<WindowMsg>& inbox) {
  chat::ModelCache cache_before_turn = cache;
  std::vector<int32_t> cache_ids_before_turn = cache_ids;
  mx::eval(cache_before_turn.arrays());

  std::vector<int32_t> ids = turn_prompt_ids(
      model, cache, cache_ids, tokenizer, templ, history, user, args.think);
  std::vector<int32_t> cache_ids_at_snapshot = cache_ids;

  chat::GenerateOptions opt;
  opt.max_tokens = args.max_tokens;
  opt.temp = args.temp;
  opt.top_p = args.top_p;
  opt.context_limit = model.info().max_position_embeddings;

  chat::ModelCache snapshot = cache;
  mx::eval(snapshot.arrays());

  if (viewer && viewer->active()) {
    viewer_send_text(viewer, chat::kMsgUser, user);
    viewer_send_u32(viewer, chat::kMsgState, chat::kStateGenerating);
  }

  TurnOut out;
  auto on_text = [&](const std::string& piece) {
    out.text += piece;
    if (stream) {
      std::cout << piece << std::flush;
    }
    viewer_send_text(viewer, chat::kMsgDelta, piece);
  };
  bool stop = false;
  bool window_closed = false;
  auto should_stop = [&]() { return stop || g_stop || window_closed; };
  auto on_tick = [&]() {
    if (!viewer || !viewer->active()) {
      return;
    }
    if (!viewer->viewer_alive()) {
      window_closed = true;
      return;
    }
    viewer->sock().pump();
    uint32_t type = 0;
    std::string payload;
    while (viewer->sock().recv(&type, &payload)) {
      if (type == chat::kMsgStop || type == chat::kMsgReset) {
        stop = true;
      }
      if (type != chat::kMsgStop) {
        inbox.push_back({type, payload}); // handled after this turn
      }
    }
  };

  out.result = chat::generate(
      model,
      cache,
      tokenizer,
      ids,
      opt,
      on_text,
      capture,
      viewer,
      should_stop,
      on_tick);

  int32_t eos = eos_id_of(tokenizer, model);
  if (out.result.end == chat::kEndLoop) {
    cache = snapshot;
    std::vector<int32_t> rebuild = ids;
    int keep = std::max(0, out.result.keep_tokens);
    keep = std::min(keep, static_cast<int>(out.result.tokens.size()));
    rebuild.insert(
        rebuild.end(),
        out.result.tokens.begin(),
        out.result.tokens.begin() + keep);
    rebuild.push_back(eos);
    chat::prefill_tokens(model, cache, rebuild);
    cache_ids = cache_ids_at_snapshot;
    append_ids(cache_ids, rebuild);
    const char* notice = "Stopped: the answer was repeating itself.";
    if (stream) {
      std::cout << "\n" << notice << std::endl;
    } else {
      std::cerr << notice << "\n";
    }
    viewer_send_text(viewer, chat::kMsgNotice, notice);
  } else if (out.result.end == chat::kEndContext && out.result.tokens.empty()) {
    cache = cache_before_turn;
    cache_ids = cache_ids_before_turn;
    const char* notice =
        "Stopped: the prompt is longer than the model's context length.";
    std::cerr << notice << "\n";
    viewer_send_text(viewer, chat::kMsgNotice, notice);
  } else if (out.result.end != chat::kEndEos) {
    chat::close_turn(model, cache, eos);
    append_ids(cache_ids, ids);
    append_ids(cache_ids, out.result.tokens);
    cache_ids.push_back(eos);
    if (out.result.end == chat::kEndStop) {
      const char* notice = "Stopped.";
      if (stream) {
        std::cout << std::endl;
      }
      viewer_send_text(viewer, chat::kMsgNotice, notice);
    } else if (out.result.end == chat::kEndContext) {
      const char* notice = "Stopped: the model's context length was reached.";
      if (stream) {
        std::cout << "\n" << notice << std::endl;
      }
      viewer_send_text(viewer, chat::kMsgNotice, notice);
    } else if (stream) {
      std::cout << std::endl;
    }
  } else {
    append_ids(cache_ids, ids);
    append_ids(cache_ids, out.result.tokens);
    if (out.result.stop_token >= 0) {
      cache_ids.push_back(out.result.stop_token);
    }
    if (stream) {
      std::cout << std::endl;
    }
  }

  viewer_send_text(viewer, chat::kMsgTurnEnd, "");
  publish_idle(viewer, cache);
  if (window_closed) {
    g_stop = 1;
  }
  if (stream) {
    print_stats(out.result.stats);
  }
  return out;
}

// Reads once, after poll() reported input, and splits complete lines.
// The terminal stays in blocking mode: that flag is shared with the output
// and with the shell. leftover keeps a partial tail.
bool read_stdin_lines(
    std::string& leftover,
    std::vector<std::string>& lines,
    bool* eof) {
  char buf[4096];
  ssize_t got = ::read(STDIN_FILENO, buf, sizeof(buf));
  if (got > 0) {
    leftover.append(buf, static_cast<size_t>(got));
  } else if (got == 0 || errno != EINTR) {
    *eof = true;
  }
  size_t pos = 0;
  while (true) {
    size_t nl = leftover.find('\n', pos);
    if (nl == std::string::npos) {
      break;
    }
    std::string line = leftover.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    lines.push_back(std::move(line));
    pos = nl + 1;
  }
  leftover.erase(0, pos);
  if (*eof && !leftover.empty()) {
    lines.push_back(leftover);
    leftover.clear();
  }
  return !lines.empty();
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 2 && std::string(argv[1]) == "--viewer") {
      if (argc < 4) {
        throw std::runtime_error("Missing shared memory name for --viewer");
      }
      return chat::run_viewer_process(argv[2], std::stoi(argv[3]));
    }
    Args args = parse_args(argc, argv);
    if (args.visualize) {
#ifndef CHAT_HAS_VIEWER
      throw std::runtime_error(
          "--visualize requires a macOS Metal build of the chat example");
#endif
    }
    if (args.seed) {
      mx::random::seed(*args.seed);
    }
    chat::ResolvedModel resolved = chat::resolve_model(args.model);
    if (resolved.is_gguf) {
      resolved.gguf_info = std::make_shared<chat::GgufFileInfo>(
          chat::read_gguf_info(resolved.gguf_file));
    }

    std::cerr << "Loading "
              << (resolved.is_gguf ? resolved.gguf_file : resolved.dir)
              << " ..." << std::endl;
    std::unique_ptr<chat::Model> model = chat::load_model(resolved);
    chat::Tokenizer tokenizer(resolved);
    for (int id : model->info().eos_token_ids) {
      tokenizer.add_eos(id);
    }
    chat::ChatTemplate templ = chat::load_chat_template(
        resolved, tokenizer.bos_token(), tokenizer.eos_token());
    if (args.think && !templ.supports_thinking()) {
      std::cerr << "Warning: --think ignored; this model's chat template has "
                   "no thinking switch.\n";
      args.think = false;
    }
    if (args.system_prompt && !templ.supports_system_role()) {
      throw std::runtime_error(
          "This model's chat template does not accept a system role");
    }

    chat::ViewerLink viewer;
    chat::ProbeCapture capture(model->info());
    chat::ProbeCapture* capture_ptr = nullptr;
    chat::ViewerLink* viewer_ptr = nullptr;
    if (args.visualize) {
      bool auto_rotate = args.rotate_speed_set && args.rotate_speed > 0.0f;
      viewer.start(
          executable_path(argv[0]),
          args.model,
          model->info().num_hidden_layers,
          model->info().viewer_points > 0 ? model->info().viewer_points
                                          : model->info().intermediate_size,
          model->info().layer_kinds,
          model->info().layer_labels,
          args.fade,
          args.rotate_speed,
          auto_rotate,
          templ.supports_thinking(),
          static_cast<uint32_t>(
              model->info().moe_experts + (model->info().moe_shared ? 1 : 0)),
          static_cast<uint32_t>(model->info().moe_points),
          static_cast<uint32_t>(model->info().moe_intermediate),
          model->info().moe_shared ? 1u : 0u,
          model->info().point_caption);
      viewer.publish(nullptr, 0, 0.0f, chat::kStateIdle);
      viewer_send_u32(&viewer, chat::kMsgThink, args.think ? 1u : 0u);
      g_viewer = &viewer;
      signal(SIGINT, on_signal);
      signal(SIGTERM, on_signal);
      viewer_ptr = &viewer;
      capture_ptr = &capture;
    }

    chat::ModelCache cache = model->make_cache();
    std::vector<int32_t> cache_ids;
    std::vector<chat::ChatMessage> history;
    if (args.system_prompt) {
      history.push_back({"system", *args.system_prompt});
    }

    // Warm the generation stream and decode kernels before the first turn.
    {
      chat::GenerateOptions warm;
      warm.max_tokens = 16;
      warm.temp = 0.0f;
      std::string warm_text = templ.render({{"user", "Hi"}}, true, false);
      std::vector<int32_t> warm_ids = tokenizer.encode_prompt(warm_text);
      chat::ModelCache warm_cache = model->make_cache();
      chat::generate(
          *model, warm_cache, tokenizer, warm_ids, warm, {}, nullptr);
    }

    std::deque<WindowMsg> inbox;
    if (args.prompt) {
      run_turn(
          *model,
          cache,
          cache_ids,
          tokenizer,
          templ,
          args,
          history,
          *args.prompt,
          !args.visualize,
          capture_ptr,
          viewer_ptr,
          inbox);
      if (args.visualize) {
        std::cerr << "Viewer frames dropped: " << viewer.dropped() << "\n";
      }
      viewer.shutdown();
      g_viewer = nullptr;
      return 0;
    }

    if (!viewer_ptr) {
      std::cerr << "[INFO] Starting chat session with " << args.model << ".\n";
      print_help();
    }

    std::string leftover;
    std::vector<std::string> queued;
    bool stdin_eof = false;
    bool prompt_shown = false;
    auto reset_chat = [&]() {
      cache = model->make_cache();
      cache_ids.clear();
      history.clear();
      if (args.system_prompt) {
        history.push_back({"system", *args.system_prompt});
      }
      viewer_send_text(viewer_ptr, chat::kMsgReset, "");
      publish_idle(viewer_ptr, cache);
    };

    while (!g_stop) {
      // The window is the app: closing it ends the chat.
      if (viewer_ptr && !viewer.viewer_alive()) {
        break;
      }

      if (!prompt_shown && !viewer_ptr) {
        std::cout << ">> " << std::flush;
        prompt_shown = true;
      }

      std::string query;
      bool from_window = false;

      if (!inbox.empty()) {
        WindowMsg msg = std::move(inbox.front());
        inbox.pop_front();
        if (msg.type == chat::kMsgReset) {
          reset_chat();
          if (!viewer_ptr) {
            std::cout << std::endl;
          }
          prompt_shown = false;
          continue;
        }
        if (msg.type == chat::kMsgThink && msg.text.size() >= 4) {
          uint32_t on = 0;
          std::memcpy(&on, msg.text.data(), 4);
          if (templ.supports_thinking()) {
            args.think = on != 0;
          }
          continue;
        }
        if (msg.type != chat::kMsgUser) {
          continue;
        }
        query = std::move(msg.text);
        from_window = true;
      } else if (!queued.empty()) {
        query = queued.front();
        queued.erase(queued.begin());
      } else if (!viewer_ptr) {
        if (stdin_eof || !std::getline(std::cin, query)) {
          std::cout << std::endl;
          break;
        }
        query = leftover + query;
        leftover.clear();
      } else {
        pollfd fds[2];
        fds[0].fd = STDIN_FILENO;
        fds[0].events = POLLIN;
        fds[0].revents = 0;
        fds[1].fd = viewer.sock().fd();
        fds[1].events = POLLIN;
        fds[1].revents = 0;
        int nfds = viewer.sock().fd() >= 0 ? 2 : 1;
        poll(fds, nfds, 50);
        viewer.sock().pump();
        uint32_t type = 0;
        std::string payload;
        while (viewer.sock().recv(&type, &payload)) {
          inbox.push_back({type, payload});
        }
        std::vector<std::string> lines;
        if (fds[0].revents != 0) {
          read_stdin_lines(leftover, lines, &stdin_eof);
        }
        for (auto& line : lines) {
          queued.push_back(std::move(line));
        }
        if (!inbox.empty() || !queued.empty()) {
          continue;
        }
        if (stdin_eof) {
          if (!viewer_ptr) {
            std::cout << std::endl;
          }
          break;
        }
        continue;
      }

      prompt_shown = false;
      if (!from_window) {
        if (query == "q") {
          break;
        }
        if (query == "r") {
          reset_chat();
          continue;
        }
        if (query == "h") {
          print_help();
          continue;
        }
      } else if (!viewer_ptr) {
        std::cout << query << std::endl;
      }

      if (query.empty()) {
        continue;
      }

      TurnOut turn = run_turn(
          *model,
          cache,
          cache_ids,
          tokenizer,
          templ,
          args,
          history,
          query,
          !viewer_ptr,
          capture_ptr,
          viewer_ptr,
          inbox);
      if (!(turn.result.end == chat::kEndContext &&
            turn.result.tokens.empty())) {
        history.push_back({"user", query});
        history.push_back({"assistant", turn.text});
      }
    }
    if (args.visualize && viewer_ptr) {
      std::cerr << "Viewer frames dropped: " << viewer.dropped() << "\n";
    }
    viewer.shutdown();
    g_viewer = nullptr;
    return 0;
  } catch (const std::exception& e) {
    if (g_viewer) {
      g_viewer->shutdown();
      g_viewer = nullptr;
    }
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
