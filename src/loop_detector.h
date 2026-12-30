// Copyright © 2026 Michael Vergoz

#pragma once

#include <cstdint>
#include <vector>

namespace chat {

// Detects an answer that repeats itself. Call add() for every new token.
//
// Code and data repeat a lot for good reasons (arrays of zeros, identical
// markup, a switch with 64 similar cases), and letting a real loop run a
// little longer only costs seconds. So the limits are high on purpose.
//
// Exact loops, by length of the repeated span (in tokens):
//   1-8     300 copies
//   9-40    40 copies
//   41-400  8 copies
// Counting loops, where only numbers change ("Step 12: ...", "Step 13: ..."),
// read every number as the same symbol:
//   12-400  500 copies
class LoopDetector {
 public:
  // Returns true once a loop is confirmed.
  bool add(int32_t token, bool is_number);

  // Tokens to keep from the start of the answer: up to the end of the first
  // copy of the repeated span.
  int keep_tokens() const {
    return keep_;
  }

 private:
  static constexpr int kMaxPeriod = 400;

  struct Stream {
    std::vector<int32_t> tokens;
    // run[p]: how many of the latest tokens equal the one p places earlier.
    std::vector<int> run = std::vector<int>(kMaxPeriod + 1, 0);

    // Returns the length of the repeated tail after its first copy, or 0.
    int add(int32_t token, int (*copies)(int period));
  };

  Stream exact_;
  Stream numbers_;
  std::vector<int> numbers_end_; // answer length after each numbers_ symbol
  int count_ = 0;
  int keep_ = 0;
  bool hit_ = false;
};

} // namespace chat
