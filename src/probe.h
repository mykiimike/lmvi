// Copyright © 2026 Michael Vergoz

#pragma once

#include <cstdint>
#include <vector>

#include "mlx/mlx.h"
#include "model.h"

namespace mx = mlx::core;

namespace chat {

// Collects SwiGLU outputs and reduces each layer to int8 on the GPU.
class ProbeCapture {
 public:
  explicit ProbeCapture(int layers);
  explicit ProbeCapture(const ModelInfo& info);

  NeuronProbe probe();

  // Stack per-layer int8 rows into [layers, points]. Call after forward.
  mx::array finish_frame();

 private:
  static void on_layer(void* ctx, int layer, const mx::array& swiglu);
  static void on_moe(void* ctx, int layer, const MoeActs& acts);

  int layers_ = 0;
  int moe_experts_ = 0;
  int moe_intermediate_ = 0;
  int moe_points_ = 0;
  bool moe_shared_ = false;
  int viewer_points_ = 0;
  std::vector<mx::array> parts_;
  std::vector<char> filled_;
};

} // namespace chat
