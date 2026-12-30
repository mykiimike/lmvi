// Copyright © 2026 Michael Vergoz

#include "transport.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

extern char** environ;

namespace chat {
namespace {

size_t shm_bytes() {
  return sizeof(ViewerShm);
}

std::string make_shm_name() {
  return "/mlxchatnv" + std::to_string(getpid());
}

void set_nonblock_cloexec(int fd, bool cloexec) {
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags >= 0) {
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  }
  if (cloexec) {
    int fdflags = fcntl(fd, F_GETFD, 0);
    if (fdflags >= 0) {
      fcntl(fd, F_SETFD, fdflags | FD_CLOEXEC);
    }
  }
}

} // namespace

MsgSock::MsgSock(int fd) : fd_(fd) {
  if (fd_ >= 0) {
    set_nonblock_cloexec(fd_, true);
  }
}

MsgSock::~MsgSock() {
  close();
}

MsgSock::MsgSock(MsgSock&& other) noexcept
    : fd_(other.fd_),
      dead_(other.dead_),
      in_(std::move(other.in_)),
      out_(std::move(other.out_)) {
  other.fd_ = -1;
  other.dead_ = true;
}

MsgSock& MsgSock::operator=(MsgSock&& other) noexcept {
  if (this != &other) {
    close();
    fd_ = other.fd_;
    dead_ = other.dead_;
    in_ = std::move(other.in_);
    out_ = std::move(other.out_);
    other.fd_ = -1;
    other.dead_ = true;
  }
  return *this;
}

void MsgSock::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  dead_ = true;
}

bool MsgSock::send(uint32_t type, const void* data, uint32_t len) {
  if (!alive() || len > kMaxMsgBytes) {
    return false;
  }
  uint32_t hdr[2] = {type, len};
  out_.append(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  if (len > 0 && data) {
    out_.append(static_cast<const char*>(data), len);
  }
  pump();
  return alive();
}

bool MsgSock::send_text(uint32_t type, const std::string& text) {
  if (text.size() > kMaxMsgBytes) {
    return send(type, text.data(), kMaxMsgBytes);
  }
  return send(type, text.data(), static_cast<uint32_t>(text.size()));
}

bool MsgSock::send_u32(uint32_t type, uint32_t value) {
  return send(type, &value, sizeof(value));
}

void MsgSock::pump() {
  if (fd_ < 0 || dead_) {
    return;
  }
  while (!out_.empty()) {
    ssize_t n = ::send(fd_, out_.data(), out_.size(), 0);
    if (n > 0) {
      out_.erase(0, static_cast<size_t>(n));
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      break;
    }
    dead_ = true;
    return;
  }
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
    if (n > 0) {
      in_.append(buf, static_cast<size_t>(n));
      continue;
    }
    if (n == 0) {
      dead_ = true;
      return;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
      break;
    }
    dead_ = true;
    return;
  }
}

bool MsgSock::recv(uint32_t* type, std::string* payload) {
  pump();
  if (in_.size() < 8) {
    return false;
  }
  uint32_t hdr[2];
  std::memcpy(hdr, in_.data(), 8);
  if (hdr[1] > kMaxMsgBytes) {
    dead_ = true;
    in_.clear();
    return false;
  }
  if (in_.size() < 8 + hdr[1]) {
    return false;
  }
  *type = hdr[0];
  payload->assign(in_.data() + 8, hdr[1]);
  in_.erase(0, 8 + hdr[1]);
  return true;
}

ViewerLink::~ViewerLink() {
  shutdown();
}

void ViewerLink::unmap() {
  if (shm_) {
    munmap(shm_, shm_bytes());
    shm_ = nullptr;
  }
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
}

bool ViewerLink::viewer_alive() const {
  if (!shm_) {
    return false;
  }
  int pid =
      viewer_pid_ > 0 ? viewer_pid_ : static_cast<int>(shm_->viewer_pid.load());
  if (pid > 0 && kill(static_cast<pid_t>(pid), 0) != 0) {
    return false;
  }
  if (viewer_pid_ > 0 && !sock_.alive()) {
    return false;
  }
  return shm_->viewer_alive.load() != 0 || viewer_pid_ > 0;
}

void ViewerLink::start(
    const std::string& exe,
    const std::string& model_name,
    int n_layers,
    int n_neurons,
    const std::vector<uint32_t>& layer_kind,
    const std::vector<std::string>& layer_labels,
    float fade_seconds,
    float rotate_speed,
    bool auto_rotate,
    bool think_switchable,
    uint32_t moe_groups,
    uint32_t moe_points,
    uint32_t moe_neurons,
    uint32_t moe_shared,
    const std::string& point_caption) {
  if (n_layers <= 0 || n_layers > kMaxLayers || n_neurons <= 0 ||
      n_neurons > kMaxNeurons) {
    throw std::runtime_error(
        "Model has " + std::to_string(n_layers) + " layers and " +
        std::to_string(n_neurons) +
        " MLP neurons; the viewer supports at most " +
        std::to_string(kMaxLayers) + " layers and " +
        std::to_string(kMaxNeurons) + " neurons");
  }

  signal(SIGPIPE, SIG_IGN);
  name_ = make_shm_name();
  shm_unlink(name_.c_str());
  fd_ = shm_open(name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd_ < 0) {
    throw std::runtime_error("Failed to create viewer shared memory");
  }
  set_nonblock_cloexec(fd_, true);
  if (ftruncate(fd_, static_cast<off_t>(shm_bytes())) != 0) {
    throw std::runtime_error("Failed to size viewer shared memory");
  }
  void* mem =
      mmap(nullptr, shm_bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
  if (mem == MAP_FAILED) {
    throw std::runtime_error("Failed to map viewer shared memory");
  }
  shm_ = new (mem) ViewerShm();
  owner_ = true;
  shm_->viewer_alive.store(0);
  shm_->chat_pid.store(static_cast<uint32_t>(getpid()));
  shm_->n_layers = static_cast<uint32_t>(n_layers);
  shm_->n_neurons = static_cast<uint32_t>(n_neurons);
  shm_->fade_seconds = fade_seconds;
  shm_->rotate_speed = rotate_speed;
  shm_->auto_rotate = auto_rotate ? 1u : 0u;
  shm_->think_switchable = think_switchable ? 1u : 0u;
  for (int i = 0; i < n_layers; ++i) {
    shm_->layer_kind[i] = i < static_cast<int>(layer_kind.size())
        ? layer_kind[static_cast<size_t>(i)]
        : 0;
    const char* label = "full";
    if (i < static_cast<int>(layer_labels.size()) &&
        !layer_labels[static_cast<size_t>(i)].empty()) {
      label = layer_labels[static_cast<size_t>(i)].c_str();
    } else if (shm_->layer_kind[i] == 0) {
      label = "linear";
    }
    std::snprintf(
        shm_->layer_label[i], sizeof(shm_->layer_label[i]), "%s", label);
  }
  std::snprintf(
      shm_->model_name, sizeof(shm_->model_name), "%s", model_name.c_str());
  shm_->moe_groups = moe_groups;
  shm_->moe_points = moe_points;
  shm_->moe_neurons = moe_neurons;
  shm_->moe_shared = moe_shared;
  std::snprintf(
      shm_->point_caption,
      sizeof(shm_->point_caption),
      "%s",
      point_caption.c_str());

  int sv[2] = {-1, -1};
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
    shutdown();
    throw std::runtime_error("Failed to create viewer socket");
  }
  // Parent keeps sv[0] close-on-exec. Child inherits sv[1].
  set_nonblock_cloexec(sv[0], true);
  set_nonblock_cloexec(sv[1], false);

  posix_spawnattr_t attr;
  posix_spawnattr_init(&attr);
  std::string shm_arg = name_;
  std::string fd_arg = std::to_string(sv[1]);
  char mode[] = "--viewer";
  char* argv[] = {
      const_cast<char*>(exe.c_str()),
      mode,
      shm_arg.data(),
      fd_arg.data(),
      nullptr};
  pid_t pid = 0;
  int rc = posix_spawn(&pid, exe.c_str(), nullptr, &attr, argv, environ);
  posix_spawnattr_destroy(&attr);
  ::close(sv[1]);
  if (rc != 0) {
    ::close(sv[0]);
    shutdown();
    throw std::runtime_error("Failed to spawn the neuron viewer");
  }
  sock_ = MsgSock(sv[0]);
  viewer_pid_ = pid;
  shm_->viewer_pid.store(static_cast<uint32_t>(pid));

  // Give the viewer a moment to attach; never block generation on it.
  for (int i = 0; i < 50; ++i) {
    if (shm_->viewer_alive.load() == 1 && shm_->viewer_pid.load() != 0) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

void ViewerLink::attach(const std::string& shm_name) {
  name_ = shm_name;
  fd_ = shm_open(name_.c_str(), O_RDWR, 0600);
  if (fd_ < 0) {
    throw std::runtime_error("Failed to open viewer shared memory");
  }
  void* mem =
      mmap(nullptr, shm_bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
  if (mem == MAP_FAILED) {
    throw std::runtime_error("Failed to map viewer shared memory");
  }
  shm_ = static_cast<ViewerShm*>(mem);
  if (shm_->magic != kViewerMagic) {
    throw std::runtime_error("Viewer shared memory is invalid");
  }
  owner_ = false;
  shm_->viewer_pid.store(static_cast<uint32_t>(getpid()));
  shm_->viewer_alive.store(1);
}

void ViewerLink::publish(
    const int8_t* act,
    int act_count,
    float tps,
    uint32_t state) {
  if (!shm_ || shm_->viewer_alive.load() == 0) {
    return;
  }
  uint64_t seq = local_seq_ + 1;
  ViewerFrame& frame = shm_->frames[seq % kFrameSlots];
  int n =
      std::min(act_count, static_cast<int>(shm_->n_layers * shm_->n_neurons));
  if (act && n > 0) {
    std::memcpy(frame.act, act, static_cast<size_t>(n));
  } else {
    std::memset(
        frame.act, 0, static_cast<size_t>(shm_->n_layers * shm_->n_neurons));
  }
  frame.state = state;
  frame.tps = tps;
  frame.seq = seq;
  local_seq_ = seq;
  shm_->frame_seq.store(seq);
  sock_.pump();
}

void ViewerLink::note_skip() {
  ++skips_;
}

uint64_t ViewerLink::dropped() const {
  uint64_t shm_drops = shm_ ? shm_->frames_dropped.load() : 0;
  return shm_drops + skips_;
}

void ViewerLink::shutdown() {
  sock_.close();
  if (shm_) {
    shm_->chat_alive.store(0);
  }
  if (viewer_pid_ > 0) {
    // Reap the child: an exited but unreaped process still answers kill(0).
    bool exited = false;
    for (int i = 0; i < 80 && !exited; ++i) {
      exited = waitpid(viewer_pid_, nullptr, WNOHANG) != 0;
      if (!exited) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
      }
    }
    if (!exited) {
      kill(viewer_pid_, SIGKILL);
      waitpid(viewer_pid_, nullptr, 0);
    }
    viewer_pid_ = -1;
  }
  unmap();
  if (owner_ && !name_.empty()) {
    shm_unlink(name_.c_str());
  }
  owner_ = false;
  name_.clear();
}

} // namespace chat
