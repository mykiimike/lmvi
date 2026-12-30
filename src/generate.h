// Copyright © 2026 Michael Vergoz

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "loop_detector.h"
#include "mlx/mlx.h"
#include "model.h"
#include "probe.h"
#include "tokenizer.h"
#include "transport.h"

namespace mx = mlx::core;

namespace chat {

enum GenerateEnd : uint32_t {
  kEndEos = 0,
  kEndMaxTokens = 1,
  kEndContext = 2,
  kEndStop = 3,
  kEndLoop = 4,
};

struct GenerateOptions {
  int max_tokens = 0; // 0 = until end-of-turn or the context limit
  float temp = 0.0f;
  float top_p = 1.0f;
  std::optional<uint64_t> seed;
  int prefill_step_size = 2048;
  int context_limit = 0; // 0 = no extra cap beyond the cache
};

struct GenerateStats {
  int prompt_tokens = 0;
  int generation_tokens = 0;
  double prompt_tps = 0.0;
  double generation_tps = 0.0;
};

struct GenerateResult {
  std::vector<int32_t> tokens;
  GenerateStats stats;
  GenerateEnd end = kEndEos;
  int keep_tokens = 0; // for a loop: tokens to keep from this answer
  int32_t stop_token = -1; // end-of-turn id fed into the cache, or -1
  mx::array prefill_logits = mx::array(0.0f);
};

using TokenCallback = std::function<void(const std::string&)>;
using StopFn = std::function<bool()>;
using TickFn = std::function<void()>;

int cache_token_count(const ModelCache& cache);

// Feed tokens into the cache without sampling. Used to rebuild a turn.
void prefill_tokens(
    Model& model,
    ModelCache& cache,
    const std::vector<int32_t>& tokens,
    int step_size = 2048);

// If the last generated token was not end-of-turn, append eos_id.
void close_turn(Model& model, ModelCache& cache, int32_t eos_id);

GenerateResult generate(
    Model& model,
    ModelCache& cache,
    const Tokenizer& tokenizer,
    const std::vector<int32_t>& prompt,
    const GenerateOptions& options,
    const TokenCallback& on_text = {},
    ProbeCapture* capture = nullptr,
    ViewerLink* viewer = nullptr,
    const StopFn& should_stop = {},
    const TickFn& on_tick = {});

} // namespace chat
