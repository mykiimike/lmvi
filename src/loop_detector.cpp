// Copyright © 2026 Michael Vergoz

#include "loop_detector.h"

#include <algorithm>

namespace chat {
namespace {

constexpr int32_t kNumber = -1;

int exact_copies(int period) {
  if (period <= 8) {
    return 300;
  }
  return period <= 40 ? 40 : 8;
}

int counting_copies(int period) {
  return period < 12 ? 0 : 500; // 0 = never
}

} // namespace

int LoopDetector::Stream::add(int32_t token, int (*copies)(int period)) {
  int n = static_cast<int>(tokens.size());
  tokens.push_back(token);
  int found = 0;
  int limit = std::min(kMaxPeriod, n);
  for (int p = 1; p <= limit; ++p) {
    run[p] = tokens[static_cast<size_t>(n - p)] == token ? run[p] + 1 : 0;
    int need = copies(p);
    if (found > 0 || need == 0 || run[p] < (need - 1) * p) {
      continue;
    }
    // A short phrase also repeats at every multiple of its length. Judge it
    // only by its own length, which needs more copies.
    bool shortest = true;
    for (int d = 1; d <= p / 2 && shortest; ++d) {
      shortest = p % d != 0 || run[d] < p;
    }
    if (shortest) {
      found = run[p];
    }
  }
  return found;
}

bool LoopDetector::add(int32_t token, bool is_number) {
  if (hit_) {
    return true;
  }
  ++count_;
  if (int tail = exact_.add(token, exact_copies)) {
    hit_ = true;
    keep_ = count_ - tail;
    return true;
  }
  // "12" may be one token or two, so a run of digits is a single symbol.
  if (is_number && !numbers_.tokens.empty() &&
      numbers_.tokens.back() == kNumber) {
    numbers_end_.back() = count_;
    return false;
  }
  int tail = numbers_.add(is_number ? kNumber : token, counting_copies);
  numbers_end_.push_back(count_);
  if (tail > 0) {
    hit_ = true;
    keep_ = numbers_end_[numbers_end_.size() - 1 - static_cast<size_t>(tail)];
  }
  return hit_;
}

} // namespace chat
