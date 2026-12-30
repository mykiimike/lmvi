// Copyright © 2026 Michael Vergoz

#include "generate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <variant>

namespace chat {
namespace {

class WiredLimit {
 public:
  explicit WiredLimit(mx::ThreadLocalStream stream) : stream_(stream) {
    if (!mx::metal::is_available()) {
      return;
    }
    const auto& info = mx::gpu::device_info();
    auto it = info.find("max_recommended_working_set_size");
    if (it == info.end()) {
      return;
    }
    old_ = mx::set_wired_limit(std::get<size_t>(it->second));
    active_ = true;
  }

  ~WiredLimit() {
    if (active_) {
      mx::synchronize(stream_);
      mx::set_wired_limit(old_);
    }
  }

  WiredLimit(const WiredLimit&) = delete;
  WiredLimit& operator=(const WiredLimit&) = delete;

 private:
  mx::ThreadLocalStream stream_;
  size_t old_ = 0;
  bool active_ = false;
};

mx::array tokens_to_array(const std::vector<int32_t>& ids) {
  return mx::array(
      ids.begin(), mx::Shape{1, static_cast<int>(ids.size())}, mx::int32);
}

mx::array last_logits(const mx::array& logits) {
  int T = logits.shape(1);
  int V = logits.shape(2);
  mx::array last = mx::slice(logits, {0, T - 1, 0}, {1, T, V});
  return mx::squeeze(last, 1);
}

mx::array apply_top_p(const mx::array& logprobs, float top_p) {
  mx::array probs = mx::exp(logprobs);
  mx::array sorted_indices = mx::argsort(logprobs, -1);
  mx::array sorted_probs = mx::take_along_axis(probs, sorted_indices, -1);
  mx::array cumulative = mx::cumsum(sorted_probs, -1);
  mx::Shape idx_shape(sorted_indices.ndim(), 1);
  idx_shape.back() = sorted_indices.shape(-1);
  mx::array inverse = mx::put_along_axis(
      mx::zeros_like(sorted_indices),
      sorted_indices,
      mx::reshape(
          mx::arange(sorted_indices.shape(-1), sorted_indices.dtype()),
          idx_shape),
      -1);
  cumulative = mx::take_along_axis(cumulative, inverse, -1);
  return mx::where(
      cumulative > mx::array(1.0f - top_p, cumulative.dtype()),
      logprobs,
      mx::array(-INFINITY, logprobs.dtype()));
}

mx::array sample_token(
    const mx::array& logits,
    const GenerateOptions& options) {
  if (options.temp == 0.0f) {
    return mx::argmax(logits, -1);
  }
  mx::array logprobs = logits - mx::logsumexp(logits, -1, true);
  if (options.top_p > 0.0f && options.top_p < 1.0f) {
    logprobs = apply_top_p(logprobs, options.top_p);
  }
  return mx::random::categorical(logprobs * (1.0f / options.temp));
}

bool is_eos(const Tokenizer& tokenizer, int32_t token) {
  return tokenizer.eos_ids().count(token) > 0;
}

mx::ThreadLocalStream generation_stream() {
  // mlx_lm keeps one generation stream for the process.
  static thread_local mx::ThreadLocalStream stream =
      mx::new_thread_local_stream(mx::default_device());
  return stream;
}

bool is_number(const Tokenizer& tokenizer, int32_t token) {
  std::string text = tokenizer.decode({token});
  return !text.empty() &&
      std::all_of(text.begin(), text.end(), [](unsigned char c) {
        return c >= '0' && c <= '9';
      });
}

void publish_frame(
    ViewerLink* viewer,
    const mx::array& frame,
    float tps,
    uint32_t state) {
  if (!viewer || !viewer->active()) {
    return;
  }
  // Read only if the previous step's reduce has already completed. Never
  // wait here: a wait on the visualization frame stalls decode.
  if (!frame.is_available()) {
    viewer->note_skip();
    return;
  }
  const int8_t* data = frame.data<int8_t>();
  viewer->publish(data, static_cast<int>(frame.size()), tps, state);
}

void feed_tokens(
    Model& model,
    ModelCache& cache,
    const std::vector<int32_t>& tokens,
    int step_size,
    NeuronProbe* probe_last) {
  if (tokens.empty()) {
    return;
  }
  int processed = 0;
  int total = static_cast<int>(tokens.size());
  while (total - processed > 1) {
    int n_to_process = std::min(step_size, (total - processed) - 1);
    std::vector<int32_t> chunk(
        tokens.begin() + processed, tokens.begin() + processed + n_to_process);
    mx::array logits = model.forward(tokens_to_array(chunk), cache, nullptr);
    mx::eval(cache.arrays());
    processed += n_to_process;
    mx::clear_cache();
    (void)logits;
  }
  std::vector<int32_t> last(tokens.begin() + processed, tokens.end());
  mx::array logits = model.forward(tokens_to_array(last), cache, probe_last);
  mx::eval(cache.arrays());
  (void)logits;
}

} // namespace

int cache_token_count(const ModelCache& cache) {
  int n = 0;
  for (const auto& layer : cache.layers) {
    n = std::max(n, layer.offset);
  }
  return n;
}

void prefill_tokens(
    Model& model,
    ModelCache& cache,
    const std::vector<int32_t>& tokens,
    int step_size) {
  mx::ThreadLocalStream stream = generation_stream();
  mx::StreamContext stream_ctx(stream);
  feed_tokens(model, cache, tokens, step_size, nullptr);
}

void close_turn(Model& model, ModelCache& cache, int32_t eos_id) {
  prefill_tokens(model, cache, {eos_id}, 2048);
}

GenerateResult generate(
    Model& model,
    ModelCache& cache,
    const Tokenizer& tokenizer,
    const std::vector<int32_t>& prompt,
    const GenerateOptions& options,
    const TokenCallback& on_text,
    ProbeCapture* capture,
    ViewerLink* viewer,
    const StopFn& should_stop,
    const TickFn& on_tick) {
  NeuronProbe live_probe;
  NeuronProbe* probe = nullptr;
  if (capture) {
    live_probe = capture->probe();
    probe = &live_probe;
  }
  if (prompt.empty()) {
    throw std::runtime_error("Empty prompt");
  }
  // An out-of-range id would read past the embedding table.
  const int vocab = model.info().vocab_size;
  for (int32_t id : prompt) {
    if (id < 0 || (vocab > 0 && id >= vocab)) {
      throw std::runtime_error(
          "Token id " + std::to_string(id) + " is outside the model's " +
          std::to_string(vocab) +
          "-token vocabulary: the tokenizer does not match the model.");
    }
  }

  mx::ThreadLocalStream stream = generation_stream();
  mx::StreamContext stream_ctx(stream);
  WiredLimit wired(stream);
  GenerateResult result;
  result.stats.prompt_tokens = static_cast<int>(prompt.size());
  result.keep_tokens = 0;

  const bool unlimited = options.max_tokens <= 0;
  const int context_limit = options.context_limit;
  int used = cache_token_count(cache);

  auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> remaining = prompt;
  int processed = 0;
  int total = static_cast<int>(prompt.size());

  if (context_limit > 0 && used + total > context_limit) {
    result.end = kEndContext;
    return result;
  }

  while (total - processed > 1) {
    int n_to_process =
        std::min(options.prefill_step_size, (total - processed) - 1);
    std::vector<int32_t> chunk(
        remaining.begin(), remaining.begin() + n_to_process);
    mx::array logits = model.forward(tokens_to_array(chunk), cache, nullptr);
    mx::eval(cache.arrays());
    processed += n_to_process;
    remaining.erase(remaining.begin(), remaining.begin() + n_to_process);
    mx::clear_cache();
    (void)logits;
    if (on_tick) {
      on_tick();
    }
  }

  mx::array logits = model.forward(tokens_to_array(remaining), cache, probe);
  mx::array last = last_logits(logits);
  result.prefill_logits = last;
  mx::array y = sample_token(last, options);
  mx::array pending_frame = mx::array(0);
  bool have_frame = false;
  uint32_t pending_state = kStatePrefill;
  if (capture) {
    pending_frame = mx::contiguous(capture->finish_frame());
    have_frame = true;
    mx::async_eval({y, pending_frame});
  } else {
    mx::async_eval(y);
  }

  StreamDetokenizer detok(tokenizer);
  int n = 0;
  mx::array next_y = y;
  mx::array next_frame = mx::array(0);
  mx::array ready_frame = mx::array(0);
  bool have_ready = false;
  uint32_t ready_state = kStatePrefill;
  auto t_gen = t0;
  LoopDetector loop;

  while (true) {
    if (on_tick) {
      on_tick();
    }
    mx::array next_logits = last;
    bool have_next_frame = false;
    bool at_cap = !unlimited && n == options.max_tokens;
    if (!at_cap) {
      mx::array step_in = mx::reshape(y, {1, 1});
      mx::array step_logits = model.forward(step_in, cache, probe);
      next_logits = last_logits(step_logits);
      next_y = sample_token(next_logits, options);
      if (capture) {
        next_frame = mx::contiguous(capture->finish_frame());
        have_next_frame = true;
        mx::async_eval({next_y, next_frame});
      } else {
        mx::async_eval(next_y);
      }
    }
    if (n == 0) {
      mx::eval(y);
      auto t1 = std::chrono::steady_clock::now();
      double prompt_s = std::chrono::duration<double>(t1 - t0).count();
      result.stats.prompt_tps =
          prompt_s > 0 ? result.stats.prompt_tokens / prompt_s : 0.0;
      t_gen = t1;
    }
    if (at_cap) {
      result.end = kEndMaxTokens;
      break;
    }
    int32_t token = y.item<int32_t>();
    if (is_eos(tokenizer, token)) {
      // The loop feeds y before this check, so the cache already holds
      // the end-of-turn token.
      result.end = kEndEos;
      result.stop_token = token;
      break;
    }
    result.tokens.push_back(token);
    std::string piece = detok.add_token(token);
    if (on_text && !piece.empty()) {
      on_text(piece);
    }
    if (capture && have_ready) {
      auto now = std::chrono::steady_clock::now();
      double gen_s = std::chrono::duration<double>(now - t_gen).count();
      float tps =
          gen_s > 0 ? static_cast<float>(result.tokens.size() / gen_s) : 0.0f;
      publish_frame(viewer, ready_frame, tps, ready_state);
    }
    if (capture && have_frame) {
      ready_frame = pending_frame;
      have_ready = true;
      ready_state = pending_state;
    }
    if (loop.add(token, is_number(tokenizer, token))) {
      result.end = kEndLoop;
      result.keep_tokens = loop.keep_tokens();
      break;
    }
    if (should_stop && should_stop()) {
      result.end = kEndStop;
      break;
    }
    used = cache_token_count(cache);
    if (context_limit > 0 && used >= context_limit) {
      result.end = kEndContext;
      break;
    }
    if (!unlimited && n + 1 == options.max_tokens) {
      result.end = kEndMaxTokens;
      break;
    }
    y = next_y;
    last = next_logits;
    pending_frame = next_frame;
    have_frame = have_next_frame;
    pending_state = kStateGenerating;
    ++n;
    if (n % 256 == 0) {
      mx::clear_cache();
    }
  }

  std::string tail = detok.finalize();
  if (on_text && !tail.empty()) {
    on_text(tail);
  }
  if (capture && have_frame && viewer && viewer->active()) {
    auto now = std::chrono::steady_clock::now();
    double gen_s = std::chrono::duration<double>(now - t_gen).count();
    float tps =
        gen_s > 0 ? static_cast<float>(result.tokens.size() / gen_s) : 0.0f;
    if (!pending_frame.is_available()) {
      mx::eval(pending_frame);
    }
    publish_frame(viewer, pending_frame, tps, kStateIdle);
  }

  auto t_end = std::chrono::steady_clock::now();
  result.stats.generation_tokens = static_cast<int>(result.tokens.size());
  double gen_s = std::chrono::duration<double>(t_end - t_gen).count();
  result.stats.generation_tps =
      gen_s > 0 ? result.stats.generation_tokens / gen_s : 0.0;
  result.keep_tokens = result.end == kEndLoop
      ? result.keep_tokens
      : static_cast<int>(result.tokens.size());
  return result;
}

} // namespace chat
