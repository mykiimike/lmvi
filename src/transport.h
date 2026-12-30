// Copyright © 2026 Michael Vergoz

#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace chat {

constexpr uint32_t kViewerMagic = 0x4E563344; // NV3D
constexpr int kMaxLayers = 64;
constexpr int kMaxNeurons = 17408;
// Enough for the viewer to read every token even when it draws slowly.
constexpr int kFrameSlots = 32;

constexpr float kDefaultFade = 1.5f;
constexpr float kMaxFade = 30.0f;
constexpr float kDefaultRotateSpeed = 10.0f;
constexpr float kMaxRotateSpeed = 90.0f;

// Length-prefixed messages on the socketpair. Lengths above this are rejected.
constexpr uint32_t kMaxMsgBytes = 1u << 20;

enum ViewerState : uint32_t {
  kStateIdle = 0,
  kStatePrefill = 1,
  kStateGenerating = 2,
};

enum MsgType : uint32_t {
  kMsgUser = 1, // viewer -> chat, or chat -> viewer (echo of a turn)
  kMsgDelta = 2, // chat -> viewer, assistant token text
  kMsgTurnEnd = 3, // chat -> viewer
  kMsgNotice = 4, // chat -> viewer
  kMsgReset = 5, // both directions
  kMsgStop = 6, // viewer -> chat
  kMsgContext = 7, // chat -> viewer, uint32 token count
  kMsgState = 8, // chat -> viewer, uint32 ViewerState
  kMsgThink = 9, // both directions, uint32: 1 = reason before answering
};

struct ViewerFrame {
  uint64_t seq = 0;
  uint32_t state = kStateIdle;
  float tps = 0.0f;
  int8_t act[kMaxLayers * kMaxNeurons] = {};
};

struct ViewerShm {
  uint32_t magic = kViewerMagic;
  uint32_t version = 3;
  std::atomic<uint32_t> chat_alive{1};
  std::atomic<uint32_t> viewer_alive{1};
  std::atomic<uint32_t> chat_pid{0};
  std::atomic<uint32_t> viewer_pid{0};
  uint32_t n_layers = 0;
  uint32_t n_neurons = 0;
  float fade_seconds = kDefaultFade;
  float rotate_speed = kDefaultRotateSpeed;
  uint32_t auto_rotate = 0;
  uint32_t think_switchable = 1;
  uint32_t layer_kind[kMaxLayers] = {};
  char layer_label[kMaxLayers][12] = {};
  char model_name[96] = {};
  uint32_t moe_groups = 0;
  uint32_t moe_points = 0;
  uint32_t moe_neurons = 0;
  uint32_t moe_shared = 0;
  char point_caption[128] = {};
  std::atomic<uint64_t> frame_seq{0};
  std::atomic<uint64_t> frames_dropped{0};
  ViewerFrame frames[kFrameSlots];
};

// Non-blocking length-prefixed messages. Incoming lengths are bounded.
class MsgSock {
 public:
  MsgSock() = default;
  explicit MsgSock(int fd);
  ~MsgSock();
  MsgSock(const MsgSock&) = delete;
  MsgSock& operator=(const MsgSock&) = delete;
  MsgSock(MsgSock&& other) noexcept;
  MsgSock& operator=(MsgSock&& other) noexcept;

  int fd() const {
    return fd_;
  }
  bool alive() const {
    return fd_ >= 0 && !dead_;
  }

  void close();
  // Queue a message. Never blocks. Chat-side queues are unbounded.
  bool send(uint32_t type, const void* data, uint32_t len);
  bool send_text(uint32_t type, const std::string& text);
  bool send_u32(uint32_t type, uint32_t value);
  // Read and write what the socket will take. Call often.
  void pump();
  bool recv(uint32_t* type, std::string* payload);

 private:
  int fd_ = -1;
  bool dead_ = false;
  std::string in_;
  std::string out_;
};

class ViewerLink {
 public:
  ViewerLink() = default;
  ~ViewerLink();
  ViewerLink(const ViewerLink&) = delete;
  ViewerLink& operator=(const ViewerLink&) = delete;

  // Chat side: create shm, spawn viewer, keep terminal focused.
  void start(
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
      uint32_t moe_groups = 0,
      uint32_t moe_points = 0,
      uint32_t moe_neurons = 0,
      uint32_t moe_shared = 0,
      const std::string& point_caption = "");

  // Viewer side: attach to existing shm.
  void attach(const std::string& shm_name);

  bool active() const {
    return shm_ != nullptr;
  }

  bool viewer_alive() const;

  ViewerShm* shm() {
    return shm_;
  }

  MsgSock& sock() {
    return sock_;
  }

  void publish(const int8_t* act, int act_count, float tps, uint32_t state);

  void note_skip();

  uint64_t dropped() const;

  void shutdown();

  const std::string& name() const {
    return name_;
  }

 private:
  void unmap();

  std::string name_;
  int fd_ = -1;
  ViewerShm* shm_ = nullptr;
  bool owner_ = false;
  int viewer_pid_ = -1;
  uint64_t local_seq_ = 0;
  uint64_t skips_ = 0;
  MsgSock sock_;
};

int run_viewer_process(const std::string& shm_name, int sock_fd);

} // namespace chat
