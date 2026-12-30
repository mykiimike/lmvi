// Copyright © 2026 Michael Vergoz

#include <iostream>
#include <stdexcept>
#include <string>

#include "transport.h"

namespace chat {

int run_viewer_process(const std::string&, int) {
  throw std::runtime_error(
      "--visualize requires a macOS Metal build of the chat example");
}

} // namespace chat
