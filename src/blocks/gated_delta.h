// Copyright © 2026 Michael Vergoz

#pragma once

#include <optional>
#include <vector>

#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace chat {

// mlx_lm gated_delta_kernel / gated_delta_ops. Chat never passes a padding mask.
std::vector<mx::array> gated_delta_update(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    const mx::array& g,
    const mx::array& beta,
    const std::optional<mx::array>& state);

} // namespace chat
