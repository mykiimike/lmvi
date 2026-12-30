// Copyright © 2026 Michael Vergoz

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>

#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_metal.h"
#include "transport.h"

namespace chat {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kPlaneW = 1.7f;
constexpr float kPlaneH = 1.15f;
constexpr float kDepthSpan = 2.4f;
constexpr float kSplitterW = 6.0f;
constexpr float kMinScene = 420.0f;
constexpr float kMinChat = 280.0f;

struct Uniforms {
  float mvp[16];
  float viewport[2];
  float n_layers;
  float n_neurons;
  float cols;
  float rows;
  float focus_layer;
  float pixels_per_unit;
  float depth_span;
  float plane_w;
  float plane_h;
  float highlight_layer;
  float highlight_t;
  float moe_groups;
  float moe_points;
};

// Thermal camera palette, cold to hot. Shared by the shader and the legend.
constexpr int kPaletteStops = 7;
constexpr float kPalette[kPaletteStops][4] = {
    {0.05f, 0.07f, 0.22f, 1.0f},
    {0.22f, 0.08f, 0.62f, 1.0f},
    {0.66f, 0.08f, 0.60f, 1.0f},
    {0.94f, 0.20f, 0.20f, 1.0f},
    {1.00f, 0.55f, 0.05f, 1.0f},
    {1.00f, 0.88f, 0.20f, 1.0f},
    {1.00f, 1.00f, 0.95f, 1.0f},
};

// Usage is averaged over roughly this many recent tokens.
constexpr float kUsageWindow = 200.0f;
// A neuron counts as dark once its glow falls to this share of its peak.
constexpr float kDark = 0.02f;

struct Camera {
  float yaw = 0.55f;
  float pitch = 0.28f;
  float dist = 4.0f;
  float pan_x = 0.0f;
  float pan_y = 0.0f;
  float pan_z = 0.0f;
};

struct LabelHit {
  int layer = -1;
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  float anchor_x = 0, anchor_y = 0; // top of the plane
};

struct ChatMsg {
  enum Kind { kUser, kAssistant, kNotice } kind = kUser;
  std::string text;
  std::vector<std::string> lines;
  float wrap_w = -1.0f;
  float height = 0.0f;
  // Text up to the last line break never wraps differently: keep its lines.
  size_t wrapped_bytes = 0;
  size_t done_bytes = 0;
  size_t done_lines = 0;
};

struct ViewerApp {
  GLFWwindow* window = nullptr;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLRenderPipelineState> pipeline = nil;
  id<MTLDepthStencilState> depth_state = nil;
  id<MTLBuffer> uniform_buf = nil;
  id<MTLBuffer> heat_buf = nil;
  CAMetalLayer* metal_layer = nil;
  MsgSock* sock = nullptr;

  int layers = 24;
  int neurons = 6144;
  int cols = 96;
  int rows = 64;
  int moe_groups = 0;
  int moe_points = 0;
  int moe_neurons = 0;
  int moe_shared = 0;
  std::string point_caption;
  std::vector<uint32_t> layer_kind;
  std::vector<std::string> layer_label;
  bool think_switchable = true;
  std::string model_name = "Qwen3.5";
  std::vector<int8_t> curr;
  std::vector<float> glow; // latest activity, fades out
  std::vector<float> usage; // average activity over recent tokens
  std::vector<float> scratch;
  float strength[256] = {}; // activity for each int8 value
  float usage_ref = 0.0f; // usage shown as the hottest colour
  float tokens_seen = 0.0f;
  float hottest = 0.0f;
  float fade_seconds = kDefaultFade;
  float rotate_speed = kDefaultRotateSpeed;
  float tps = 0.0f;
  uint32_t state = kStateIdle;
  uint64_t last_seq = 0;
  uint32_t context_tokens = 0;

  Camera cam;
  Camera overview;
  bool auto_rotate = false;
  bool overview_auto_rotate = false;
  bool dragging = false;
  bool panning = false;
  bool press_left = false;
  bool press_on_ui = false;
  bool dragging_split = false;
  double last_x = 0;
  double last_y = 0;
  double press_x = 0;
  double press_y = 0;
  int focus_layer = -1;
  int hover_layer = -1;
  int hover_index = -1;
  int hover_value = 0;
  int hover_heat = 0;
  int roll_layer = -1;
  int roll_keep = -1;
  float roll_t = 0.0f;
  float chat_frac = 0.35f;
  std::vector<LabelHit> labels;
  std::vector<ChatMsg> chat;
  std::string input;
  std::string pending_send;
  bool generating = false;
  bool think = false;
  bool stick_bottom = true;
  float last_chat_scroll = 0.0f;
  bool focus_input = true;
  float hud_w = 0.0f;
  float hud_h = 0.0f;
  double last_event = 0.0;
};

void grid_for(int neurons, int* cols, int* rows) {
  int c = static_cast<int>(
      std::ceil(std::sqrt(static_cast<float>(neurons) * 1.5f)));
  c = std::max(c, 1);
  int r = (neurons + c - 1) / c;
  *cols = c;
  *rows = r;
}

void mat4_mul(float* o, const float* a, const float* b) {
  float t[16];
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      t[c * 4 + r] = a[0 * 4 + r] * b[c * 4 + 0] + a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] + a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  std::memcpy(o, t, sizeof(t));
}

void mat4_perspective(float* m, float fovy, float aspect, float zn, float zf) {
  float f = 1.0f / std::tan(fovy * 0.5f);
  std::memset(m, 0, 16 * sizeof(float));
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (zf + zn) / (zn - zf);
  m[11] = -1.0f;
  m[14] = (2.0f * zf * zn) / (zn - zf);
}

void mat4_look(
    float* m,
    float ex,
    float ey,
    float ez,
    float cx,
    float cy,
    float cz) {
  float fx = cx - ex, fy = cy - ey, fz = cz - ez;
  float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
  fx /= fl;
  fy /= fl;
  fz /= fl;
  float ux = 0, uy = 1, uz = 0;
  float sx = fy * uz - fz * uy;
  float sy = fz * ux - fx * uz;
  float sz = fx * uy - fy * ux;
  float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
  sx /= sl;
  sy /= sl;
  sz /= sl;
  ux = sy * fz - sz * fy;
  uy = sz * fx - sx * fz;
  uz = sx * fy - sy * fx;
  m[0] = sx;
  m[1] = ux;
  m[2] = -fx;
  m[3] = 0;
  m[4] = sy;
  m[5] = uy;
  m[6] = -fy;
  m[7] = 0;
  m[8] = sz;
  m[9] = uz;
  m[10] = -fz;
  m[11] = 0;
  m[12] = -(sx * ex + sy * ey + sz * ez);
  m[13] = -(ux * ex + uy * ey + uz * ez);
  m[14] = fx * ex + fy * ey + fz * ez;
  m[15] = 1;
}

void camera_eye(const Camera& cam, float* ex, float* ey, float* ez) {
  *ex = cam.pan_x + cam.dist * std::cos(cam.pitch) * std::sin(cam.yaw);
  *ey = cam.pan_y + cam.dist * std::sin(cam.pitch);
  *ez = cam.pan_z + cam.dist * std::cos(cam.pitch) * std::cos(cam.yaw);
}

void camera_mvp(const Camera& cam, float aspect, float* mvp) {
  float eye_x, eye_y, eye_z;
  camera_eye(cam, &eye_x, &eye_y, &eye_z);
  float view[16], proj[16];
  mat4_look(view, eye_x, eye_y, eye_z, cam.pan_x, cam.pan_y, cam.pan_z);
  mat4_perspective(proj, 45.0f * kPi / 180.0f, aspect, 0.05f, 40.0f);
  mat4_mul(mvp, proj, view);
}

void camera_ray(
    const Camera& cam,
    float mx,
    float my,
    float vw,
    float vh,
    float* ox,
    float* oy,
    float* oz,
    float* dx,
    float* dy,
    float* dz) {
  camera_eye(cam, ox, oy, oz);
  float fx = cam.pan_x - *ox, fy = cam.pan_y - *oy, fz = cam.pan_z - *oz;
  float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
  fx /= fl;
  fy /= fl;
  fz /= fl;
  float ux = 0, uy = 1, uz = 0;
  float sx = fy * uz - fz * uy;
  float sy = fz * ux - fx * uz;
  float sz = fx * uy - fy * ux;
  float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
  sx /= sl;
  sy /= sl;
  sz /= sl;
  ux = sy * fz - sz * fy;
  uy = sz * fx - sx * fz;
  uz = sx * fy - sy * fx;
  float aspect = vh > 0 ? vw / vh : 1.0f;
  float ndc_x = vw > 0 ? (mx / vw) * 2.0f - 1.0f : 0.0f;
  float ndc_y = vh > 0 ? 1.0f - (my / vh) * 2.0f : 0.0f;
  float tan_half = std::tan(0.5f * 45.0f * kPi / 180.0f);
  float vx = ndc_x * aspect * tan_half;
  float vy = ndc_y * tan_half;
  *dx = sx * vx + ux * vy + fx;
  *dy = sy * vx + uy * vy + fy;
  *dz = sz * vx + uz * vy + fz;
}

bool project_point(
    const float* mvp,
    float x,
    float y,
    float z,
    float vw,
    float vh,
    float* sx,
    float* sy) {
  float cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
  float cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
  float cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  if (cw <= 0.001f) {
    return false;
  }
  float ndc_x = cx / cw;
  float ndc_y = cy / cw;
  *sx = (ndc_x * 0.5f + 0.5f) * vw;
  *sy = (1.0f - (ndc_y * 0.5f + 0.5f)) * vh;
  return true;
}

float layer_z(int layer, int layers, float depth_span) {
  if (layers <= 1) {
    return 0.0f;
  }
  float t = static_cast<float>(layer) / static_cast<float>(layers - 1);
  return (t - 0.5f) * depth_span;
}

void neuron_pos(
    int layer,
    int index,
    int layers,
    int cols,
    int rows,
    float plane_w,
    float plane_h,
    float depth_span,
    float* x,
    float* y,
    float* z) {
  int col = index % cols;
  int row = index / cols;
  *x = ((static_cast<float>(col) + 0.5f) / static_cast<float>(cols) - 0.5f) *
      plane_w;
  *y = (0.5f - (static_cast<float>(row) + 0.5f) / static_cast<float>(rows)) *
      plane_h;
  *z = layer_z(layer, layers, depth_span);
}

void moe_neuron_pos(
    const ViewerApp& app,
    int layer,
    int index,
    float* x,
    float* y,
    float* z) {
  int groups = std::max(app.moe_groups, 1);
  int points = std::max(app.moe_points, 1);
  int expert = index / points;
  int local = index % points;
  int gcols = 1;
  int grows = 1;
  grid_for(groups, &gcols, &grows);
  int pcols = 1;
  int prows = 1;
  grid_for(points, &pcols, &prows);
  int gx = expert % gcols;
  int gy = expert / gcols;
  int lx = local % pcols;
  int ly = local / pcols;
  float cell_w = kPlaneW / static_cast<float>(gcols);
  float cell_h = kPlaneH / static_cast<float>(grows);
  float pad_x = cell_w * 0.08f;
  float pad_y = cell_h * 0.08f;
  float inner_w = cell_w - 2.0f * pad_x;
  float inner_h = cell_h - 2.0f * pad_y;
  float x0 = -0.5f * kPlaneW + static_cast<float>(gx) * cell_w + pad_x;
  float y0 = 0.5f * kPlaneH - static_cast<float>(gy) * cell_h - pad_y;
  *x = x0 + (static_cast<float>(lx) + 0.5f) / static_cast<float>(pcols) * inner_w;
  *y = y0 - (static_cast<float>(ly) + 0.5f) / static_cast<float>(prows) * inner_h;
  *z = layer_z(layer, app.layers, kDepthSpan);
}

void point_pos(
    const ViewerApp& app,
    int layer,
    int index,
    float* x,
    float* y,
    float* z) {
  if (app.moe_groups > 0) {
    moe_neuron_pos(app, layer, index, x, y, z);
    return;
  }
  neuron_pos(
      layer,
      index,
      app.layers,
      app.cols,
      app.rows,
      kPlaneW,
      kPlaneH,
      kDepthSpan,
      x,
      y,
      z);
}

NSString* shader_source() {
  return @R"(
#include <metal_stdlib>
using namespace metal;

constant int PALETTE_STOPS = 7;

struct Uniforms {
  float4x4 mvp;
  float2 viewport;
  float n_layers;
  float n_neurons;
  float cols;
  float rows;
  float focus_layer;
  float pixels_per_unit;
  float depth_span;
  float plane_w;
  float plane_h;
  float highlight_layer;
  float highlight_t;
  float moe_groups;
  float moe_points;
};

struct VSOut {
  float4 position [[position]];
  float point_size [[point_size]];
  float4 color;
};

vertex VSOut neuron_vs(
    uint iid [[instance_id]],
    constant Uniforms& u [[buffer(0)]],
    device const float* heat [[buffer(1)]],
    constant float4* palette [[buffer(2)]]) {
  uint neurons = uint(u.n_neurons);
  uint layer = iid / neurons;
  uint index = iid % neurons;
  float x;
  float y;
  if (u.moe_groups > 0.5) {
    uint groups = uint(u.moe_groups);
    uint points = uint(u.moe_points);
    uint expert = index / points;
    uint local = index % points;
    uint gcols = uint(ceil(sqrt(float(groups) * 1.5)));
    gcols = max(gcols, 1u);
    uint grows = (groups + gcols - 1u) / gcols;
    uint pcols = uint(ceil(sqrt(float(points) * 1.5)));
    pcols = max(pcols, 1u);
    uint prows = (points + pcols - 1u) / pcols;
    uint gx = expert % gcols;
    uint gy = expert / gcols;
    uint lx = local % pcols;
    uint ly = local / pcols;
    float cell_w = u.plane_w / float(gcols);
    float cell_h = u.plane_h / float(grows);
    float pad_x = cell_w * 0.08;
    float pad_y = cell_h * 0.08;
    float inner_w = cell_w - 2.0 * pad_x;
    float inner_h = cell_h - 2.0 * pad_y;
    float x0 = -0.5 * u.plane_w + float(gx) * cell_w + pad_x;
    float y0 = 0.5 * u.plane_h - float(gy) * cell_h - pad_y;
    x = x0 + (float(lx) + 0.5) / float(pcols) * inner_w;
    y = y0 - (float(ly) + 0.5) / float(prows) * inner_h;
  } else {
    uint cols = uint(u.cols);
    uint col = index % cols;
    uint row = index / cols;
    x = ((float(col) + 0.5) / u.cols - 0.5) * u.plane_w;
    y = (0.5 - (float(row) + 0.5) / u.rows) * u.plane_h;
  }
  float z = 0.0;
  if (u.n_layers > 1.0) {
    z = (float(layer) / (u.n_layers - 1.0) - 0.5) * u.depth_span;
  }
  float t = clamp(heat[iid], 0.0, 1.0);
  bool focused = u.focus_layer >= 0.0;
  float focus = 1.0;
  if (focused && abs(float(layer) - u.focus_layer) > 0.1) {
    focus = 0.0;
  }
  float hi = clamp(u.highlight_t, 0.0, 1.0);
  bool lit = u.highlight_layer >= 0.0 && abs(float(layer) - u.highlight_layer) < 0.1;
  VSOut o;
  o.position = u.mvp * float4(x, y, z, 1.0);
  // Size follows the on-screen distance between two neighbouring neurons.
  float cell = u.plane_w / u.cols * u.pixels_per_unit / max(o.position.w, 0.05);
  o.point_size = clamp(cell * mix(0.45, 2.1, t), 2.0, 64.0);
  float rest_k = focused ? 0.90 : 0.48;
  if (!focused && hi > 0.0) {
    rest_k = lit ? mix(0.48, 1.10, hi) : mix(0.48, 0.70, hi);
  }
  float3 rest = float3(0.30, 0.36, 0.52) * rest_k;
  float s = t * float(PALETTE_STOPS - 1);
  int stop = min(int(s), PALETTE_STOPS - 2);
  float3 hue = mix(palette[stop].rgb, palette[stop + 1].rgb, s - float(stop));
  float glow = mix(1.0, lit ? 1.8 : 0.5, (!focused && hi > 0.0) ? hi : 0.0);
  o.color = float4(mix(rest, hue * 1.5, smoothstep(0.02, 0.15, t)) * glow, t) * focus;
  return o;
}

fragment float4 neuron_fs(VSOut in [[stage_in]], float2 pc [[point_coord]]) {
  float2 d = pc - float2(0.5);
  float r = length(d) * 2.0;
  if (r > 1.0) {
    discard_fragment();
  }
  float halo = exp(-3.0 * r * r) * (1.0 - r);
  float core = exp(-10.0 * r * r) * in.color.a;
  return float4(in.color.rgb * max(halo, core), 0.0);
}
)";
}

bool compile_pipeline(ViewerApp& app) {
  NSError* err = nil;
  id<MTLLibrary> lib = [app.device newLibraryWithSource:shader_source()
                                                options:nil
                                                  error:&err];
  if (!lib) {
    std::fprintf(
        stderr,
        "Viewer shader compile failed: %s\n",
        err.localizedDescription.UTF8String);
    return false;
  }
  MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
  desc.vertexFunction = [lib newFunctionWithName:@"neuron_vs"];
  desc.fragmentFunction = [lib newFunctionWithName:@"neuron_fs"];
  desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  // Overlapping neurons keep the hottest colour instead of adding to white.
  desc.colorAttachments[0].blendingEnabled = YES;
  desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationMax;
  desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
  desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
  desc.colorAttachments[0].destinationAlphaBlendFactor =
      MTLBlendFactorOneMinusSourceAlpha;
  desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  app.pipeline = [app.device newRenderPipelineStateWithDescriptor:desc
                                                            error:&err];
  if (!app.pipeline) {
    std::fprintf(
        stderr,
        "Viewer pipeline failed: %s\n",
        err.localizedDescription.UTF8String);
    return false;
  }
  MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
  dd.depthCompareFunction = MTLCompareFunctionAlways;
  dd.depthWriteEnabled = NO;
  app.depth_state = [app.device newDepthStencilStateWithDescriptor:dd];
  return true;
}

void init_heat(ViewerApp& app) {
  size_t n = static_cast<size_t>(app.layers) * app.neurons;
  app.curr.assign(n, 0);
  app.glow.assign(n, 0.0f);
  app.usage.assign(n, 0.0f);
  for (int v = -128; v < 128; ++v) {
    // Activations are heavy tailed: ignore the bulk, keep the tail.
    float x = std::clamp((std::abs(v) / 127.0f - 0.10f) / 0.70f, 0.0f, 1.0f);
    app.strength[static_cast<uint8_t>(v)] = x * x * (3.0f - 2.0f * x);
  }
}

// Adds one token's activations to the glow and the usage average.
void add_activations(ViewerApp& app, const int8_t* act) {
  std::memcpy(app.curr.data(), act, app.curr.size());
  app.tokens_seen = std::min(app.tokens_seen + 1.0f, kUsageWindow);
  float k = 1.0f / app.tokens_seen;
  for (size_t i = 0; i < app.curr.size(); ++i) {
    float s = app.strength[static_cast<uint8_t>(act[i])];
    app.glow[i] = std::max(app.glow[i], s);
    app.usage[i] += k * (s - app.usage[i]);
  }
}

// Reads every token published since the last draw. Returns true if any arrived.
bool read_frames(ViewerApp& app, ViewerShm* shm) {
  uint64_t latest = shm->frame_seq.load();
  if (latest == app.last_seq) {
    return false;
  }
  uint64_t first = app.last_seq + 1;
  // The writer may be filling the slot after `latest`, so leave it alone.
  if (latest - app.last_seq > kFrameSlots - 1) {
    first = latest - (kFrameSlots - 2);
    shm->frames_dropped.fetch_add(first - app.last_seq - 1);
  }
  for (uint64_t seq = first; seq <= latest; ++seq) {
    const ViewerFrame& fr = shm->frames[seq % kFrameSlots];
    if (fr.seq != seq) {
      shm->frames_dropped.fetch_add(1);
      continue;
    }
    // The first frame only announces the window: it carries no activations.
    if (seq > 1) {
      add_activations(app, fr.act);
    }
    if (seq == latest) {
      app.tps = fr.tps;
      app.state = fr.state;
    }
  }
  app.last_seq = latest;

  // Like a thermal camera, set the range from the scene: the top 0.5% most
  // used neurons reach the hottest colour.
  app.scratch.clear();
  for (size_t i = 0; i < app.usage.size(); i += 5) {
    app.scratch.push_back(app.usage[i]);
  }
  auto top = app.scratch.begin() + app.scratch.size() * 995 / 1000;
  std::nth_element(app.scratch.begin(), top, app.scratch.end());
  app.usage_ref = std::max(*top, 1e-3f);
  return true;
}

void cool_down(ViewerApp& app, float dt) {
  float keep = app.fade_seconds > 0.0f
      ? std::exp(std::log(kDark) * dt / app.fade_seconds)
      : 0.0f;
  for (float& g : app.glow) {
    g *= keep;
  }
}

// The glow says whether a neuron is lit, its usage says how hot it looks.
float heat_of(const ViewerApp& app, size_t i) {
  float used =
      app.usage_ref > 0 ? std::min(app.usage[i] / app.usage_ref, 1.0f) : 0.0f;
  return app.glow[i] * (0.30f + 0.70f * used);
}

void upload_heat(ViewerApp& app) {
  float* out = static_cast<float*>([app.heat_buf contents]);
  app.hottest = 0.0f;
  for (size_t i = 0; i < app.glow.size(); ++i) {
    out[i] = heat_of(app, i);
    app.hottest = std::max(app.hottest, app.glow[i]);
  }
}

void wrap_yaw(Camera& cam) {
  cam.yaw = std::remainder(cam.yaw, 2.0f * kPi);
}

void leave_focus(ViewerApp& app) {
  if (app.focus_layer < 0) {
    return;
  }
  app.focus_layer = -1;
  app.cam = app.overview;
  app.auto_rotate = app.overview_auto_rotate;
}

void reset_camera(ViewerApp& app) {
  if (app.focus_layer >= 0) {
    app.auto_rotate = app.overview_auto_rotate;
  }
  app.cam = Camera{};
  app.overview = app.cam;
  app.focus_layer = -1;
}

void focus_layer(ViewerApp& app, int layer) {
  if (app.focus_layer < 0) {
    app.overview = app.cam;
    app.overview_auto_rotate = app.auto_rotate;
  }
  app.focus_layer = layer;
  app.cam.yaw = 0.0f;
  app.cam.pitch = 0.0f;
  app.cam.dist = 1.75f;
  app.cam.pan_x = 0.0f;
  app.cam.pan_y = 0.0f;
  app.cam.pan_z = layer_z(layer, app.layers, kDepthSpan);
  app.auto_rotate = false;
  app.roll_layer = -1;
  app.roll_t = 0.0f;
}

float scene_width(const ViewerApp& app, float win_w) {
  float chat = std::clamp(win_w * app.chat_frac, kMinChat, win_w - kMinScene);
  if (win_w < kMinScene + kMinChat) {
    chat = std::max(160.0f, win_w * 0.35f);
  }
  return std::max(80.0f, win_w - chat - kSplitterW);
}

bool point_in_tri(
    float px,
    float py,
    float ax,
    float ay,
    float bx,
    float by,
    float cx,
    float cy) {
  float v0x = cx - ax, v0y = cy - ay;
  float v1x = bx - ax, v1y = by - ay;
  float v2x = px - ax, v2y = py - ay;
  float dot00 = v0x * v0x + v0y * v0y;
  float dot01 = v0x * v1x + v0y * v1y;
  float dot02 = v0x * v2x + v0y * v2y;
  float dot11 = v1x * v1x + v1y * v1y;
  float dot12 = v1x * v2x + v1y * v2y;
  float den = dot00 * dot11 - dot01 * dot01;
  if (std::fabs(den) < 1e-8f) {
    return false;
  }
  float u = (dot11 * dot02 - dot01 * dot12) / den;
  float v = (dot00 * dot12 - dot01 * dot02) / den;
  return u >= -0.001f && v >= -0.001f && (u + v) <= 1.001f;
}

bool point_in_quad(float px, float py, const float* xs, const float* ys) {
  return point_in_tri(px, py, xs[0], ys[0], xs[1], ys[1], xs[2], ys[2]) ||
      point_in_tri(px, py, xs[0], ys[0], xs[2], ys[2], xs[3], ys[3]);
}

int label_hit(const ViewerApp& app, float mx, float my) {
  for (const LabelHit& h : app.labels) {
    if (mx >= h.x0 && mx <= h.x1 && my >= h.y0 && my <= h.y1) {
      return h.layer;
    }
  }
  return -1;
}

// Shared picking: a label wins, otherwise the front-most plane under the
// cursor. Front-most is the smallest positive ray/plane hit, not the nearest
// projected centre.
int pick_layer(ViewerApp& app, float mx, float my, float vw, float vh) {
  int lab = label_hit(app, mx, my);
  if (lab >= 0) {
    return lab;
  }
  float aspect = vh > 0 ? vw / vh : 1.0f;
  float mvp[16];
  camera_mvp(app.cam, aspect, mvp);
  float ox, oy, oz, dx, dy, dz;
  camera_ray(app.cam, mx, my, vw, vh, &ox, &oy, &oz, &dx, &dy, &dz);
  int best = -1;
  float best_t = 1e9f;
  const float hx = kPlaneW * 0.5f, hy = kPlaneH * 0.5f;
  for (int layer = 0; layer < app.layers; ++layer) {
    if (app.focus_layer >= 0 && layer != app.focus_layer) {
      continue;
    }
    float z = layer_z(layer, app.layers, kDepthSpan);
    float xs[4], ys[4];
    const float cx[4] = {-hx, hx, hx, -hx};
    const float cy[4] = {hy, hy, -hy, -hy};
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
      if (!project_point(mvp, cx[i], cy[i], z, vw, vh, &xs[i], &ys[i])) {
        ok = false;
        break;
      }
    }
    bool in_quad = ok && point_in_quad(mx, my, xs, ys);
    float t = 1e9f;
    bool hit = false;
    if (std::fabs(dz) > 1e-8f) {
      t = (z - oz) / dz;
      if (t > 0.0f) {
        float px = ox + t * dx;
        float py = oy + t * dy;
        hit = std::fabs(px) <= hx + 1e-4f && std::fabs(py) <= hy + 1e-4f;
      }
    }
    if (!in_quad && !hit) {
      continue;
    }
    if (t < best_t) {
      best_t = t;
      best = layer;
    }
  }
  return best;
}

void pick_hover(ViewerApp& app, float mx, float my, float vw, float vh) {
  float aspect = vh > 0 ? vw / vh : 1.0f;
  float mvp[16];
  camera_mvp(app.cam, aspect, mvp);
  float best = 10.0f;
  int best_i = -1;
  int best_l = app.focus_layer >= 0 ? app.focus_layer : app.roll_layer;
  app.hover_layer = -1;
  if (best_l < 0) {
    return;
  }
  for (int i = 0; i < app.neurons; i += std::max(1, app.neurons / 2048)) {
    float x, y, z, sx, sy;
    point_pos(app, best_l, i, &x, &y, &z);
    if (!project_point(mvp, x, y, z, vw, vh, &sx, &sy)) {
      continue;
    }
    float d = std::hypot(sx - mx, sy - my);
    if (d < best) {
      best = d;
      best_i = i;
    }
  }
  if (best_i >= 0) {
    int i0 = std::max(0, best_i - 64);
    int i1 = std::min(app.neurons, best_i + 64);
    for (int i = i0; i < i1; ++i) {
      float x, y, z, sx, sy;
      point_pos(app, best_l, i, &x, &y, &z);
      if (!project_point(mvp, x, y, z, vw, vh, &sx, &sy)) {
        continue;
      }
      float d = std::hypot(sx - mx, sy - my);
      if (d < best) {
        best = d;
        best_i = i;
      }
    }
    app.hover_layer = best_l;
    app.hover_index = best_i;
    app.hover_value =
        app.curr[static_cast<size_t>(best_l * app.neurons + best_i)];
    app.hover_heat = static_cast<int>(std::lround(
        100.0f *
        heat_of(app, static_cast<size_t>(best_l * app.neurons + best_i))));
  }
}

size_t utf8_next(const std::string& s, size_t i) {
  if (i >= s.size()) {
    return s.size();
  }
  unsigned char c = static_cast<unsigned char>(s[i]);
  size_t n = 1;
  if ((c & 0x80) == 0) {
    n = 1;
  } else if ((c & 0xE0) == 0xC0) {
    n = 2;
  } else if ((c & 0xF0) == 0xE0) {
    n = 3;
  } else if ((c & 0xF8) == 0xF0) {
    n = 4;
  }
  return std::min(s.size(), i + n);
}

void wrap_message(ChatMsg& msg, float wrap_w) {
  if (msg.wrap_w == wrap_w && msg.wrapped_bytes == msg.text.size() &&
      !msg.lines.empty()) {
    return;
  }
  if (msg.wrap_w != wrap_w) {
    msg.done_bytes = 0;
    msg.done_lines = 0;
  }
  msg.lines.resize(msg.done_lines);
  msg.wrap_w = wrap_w;
  msg.wrapped_bytes = msg.text.size();
  ImFont* font = ImGui::GetFont();
  float size = ImGui::GetFontSize();
  std::string line;
  float line_w = 0.0f;
  size_t last_space = std::string::npos;
  auto flush = [&]() {
    msg.lines.push_back(line);
    line.clear();
    line_w = 0.0f;
    last_space = std::string::npos;
  };
  for (size_t i = msg.done_bytes; i < msg.text.size();) {
    size_t j = utf8_next(msg.text, i);
    if (msg.text[i] == '\n') {
      flush();
      i = j;
      msg.done_bytes = i;
      msg.done_lines = msg.lines.size();
      continue;
    }
    const char* begin = msg.text.c_str() + i;
    const char* end = msg.text.c_str() + j;
    float cw = font->CalcTextSizeA(size, FLT_MAX, 0.0f, begin, end).x;
    if (line_w + cw > wrap_w && !line.empty()) {
      if (last_space != std::string::npos && last_space > 0) {
        std::string rest = line.substr(last_space + 1);
        line.resize(last_space);
        flush();
        line = rest;
        line_w = font->CalcTextSizeA(size, FLT_MAX, 0.0f, line.c_str()).x;
      } else {
        flush();
      }
    }
    if (msg.text[i] == ' ') {
      last_space = line.size();
    }
    line.append(msg.text, i, j - i);
    line_w += cw;
    i = j;
  }
  msg.lines.push_back(line);
  float lh = ImGui::GetTextLineHeightWithSpacing();
  float header = msg.kind == ChatMsg::kNotice ? 0.0f : lh;
  msg.height = 12.0f + header +
      lh * static_cast<float>(std::max<size_t>(msg.lines.size(), 1)) + 10.0f;
}

void load_font() {
  ImGuiIO& io = ImGui::GetIO();
  static const ImWchar ranges[] = {
      0x0020,
      0x00FF,
      0x0100,
      0x017F,
      0x0370,
      0x03FF,
      0x0400,
      0x04FF,
      0x2000,
      0x206F,
      0x2190,
      0x21FF,
      0x2200,
      0x22FF,
      0x2500,
      0x257F,
      0,
  };
  const char* paths[] = {
      "/System/Library/Fonts/SFNS.ttf",
      "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
      "/Library/Fonts/Arial Unicode.ttf",
      "/System/Library/Fonts/Helvetica.ttc",
      "/Library/Fonts/Arial.ttf"};
  ImFont* base = nullptr;
  for (const char* p : paths) {
    if (access(p, R_OK) == 0) {
      ImFontConfig config;
      config.RasterizerDensity = 2.0f;
      base = io.Fonts->AddFontFromFileTTF(p, 16.0f, &config, ranges);
      break;
    }
  }
  if (!base) {
    io.Fonts->AddFontDefault();
    return;
  }
  auto merge = [&](const char* path, const ImWchar* r) {
    if (access(path, R_OK) != 0) {
      return;
    }
    ImFontConfig cfg;
    cfg.MergeMode = true;
    cfg.RasterizerDensity = 2.0f;
    io.Fonts->AddFontFromFileTTF(path, 16.0f, &cfg, r);
  };
  merge("/System/Library/Fonts/Apple Symbols.ttf", ranges);
  merge("/Library/Fonts/Arial Unicode.ttf", ranges);
  merge("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", ranges);
  // Full CJK ranges make the atlas and startup too heavy, so they stay off.
}

void rotate_last_text(ImDrawList* dl, int vtx0, ImVec2 origin, float angle) {
  float s = std::sin(angle), c = std::cos(angle);
  for (int i = vtx0; i < dl->VtxBuffer.Size; ++i) {
    ImVec2 p = dl->VtxBuffer[i].pos;
    float dx = p.x - origin.x, dy = p.y - origin.y;
    dl->VtxBuffer[i].pos =
        ImVec2(origin.x + dx * c - dy * s, origin.y + dx * s + dy * c);
  }
}

const char* layer_kind_name(const ViewerApp& app, int layer) {
  if (layer >= 0 && layer < static_cast<int>(app.layer_label.size()) &&
      !app.layer_label[static_cast<size_t>(layer)].empty()) {
    return app.layer_label[static_cast<size_t>(layer)].c_str();
  }
  return (layer < static_cast<int>(app.layer_kind.size()) &&
          app.layer_kind[static_cast<size_t>(layer)] != 0)
      ? "full"
      : "linear";
}

constexpr float kLabelFont = 13.0f;
constexpr float kLabelGap = 15.0f;

std::string label_text(const ViewerApp& app, int layer) {
  std::string text = "L" + std::to_string(layer);
  if (layer == app.roll_layer || layer == app.focus_layer) {
    text += std::string(" ") + layer_kind_name(app, layer);
  }
  return text;
}

// One vertical label per layer, in a single row in layer order. Labels sit
// above their plane and are pushed sideways just enough to never overlap.
void layout_labels(ViewerApp& app, float vw, float vh) {
  app.labels.clear();
  float mvp[16];
  camera_mvp(app.cam, vh > 0 ? vw / vh : 1.0f, mvp);
  bool under_hud = false;
  for (int layer = 0; layer < app.layers; ++layer) {
    if (app.focus_layer >= 0 && layer != app.focus_layer) {
      continue;
    }
    LabelHit h;
    h.layer = layer;
    float z = layer_z(layer, app.layers, kDepthSpan);
    if (!project_point(
            mvp, 0.0f, kPlaneH * 0.5f, z, vw, vh, &h.anchor_x, &h.anchor_y)) {
      continue;
    }
    float len =
        ImGui::GetFont()
            ->CalcTextSizeA(
                kLabelFont, FLT_MAX, 0.0f, label_text(app, layer).c_str())
            .x;
    h.y1 = std::clamp(h.anchor_y - 14.0f, len + 12.0f, std::max(vh, 80.0f));
    h.y0 = h.y1 - len - 8.0f;
    under_hud |= h.anchor_x < app.hud_w + 28.0f && h.y0 < app.hud_h + 16.0f;
    app.labels.push_back(h);
  }
  if (app.labels.empty()) {
    return;
  }
  if (app.labels.front().anchor_x > app.labels.back().anchor_x) {
    std::reverse(app.labels.begin(), app.labels.end());
  }
  // Least-squares placement with a minimum gap: merge neighbours that would
  // collide into blocks centred on the average of their anchors.
  struct Block {
    float sum;
    int count;
  };
  std::vector<Block> blocks;
  for (size_t i = 0; i < app.labels.size(); ++i) {
    blocks.push_back({app.labels[i].anchor_x - i * kLabelGap, 1});
    while (blocks.size() > 1) {
      Block b = blocks.back();
      Block& a = blocks[blocks.size() - 2];
      if (a.sum / a.count <= b.sum / b.count) {
        break;
      }
      a.sum += b.sum;
      a.count += b.count;
      blocks.pop_back();
    }
  }
  float span = (app.labels.size() - 1) * kLabelGap;
  float left = 12.0f;
  // Stay clear of the HUD when there is room next to it.
  if (under_hud && vw - app.hud_w - 40.0f > span) {
    left = app.hud_w + 28.0f;
  }
  float right = std::max(left, vw - 12.0f - span);
  size_t i = 0;
  for (const Block& b : blocks) {
    float base = std::clamp(b.sum / b.count, left, right);
    for (int k = 0; k < b.count; ++k, ++i) {
      float x = base + i * kLabelGap;
      app.labels[i].x0 = x - 0.5f * kLabelGap;
      app.labels[i].x1 = x + 0.5f * kLabelGap;
    }
  }
}

void draw_labels(ViewerApp& app, float vw, float vh) {
  // Behind the HUD and the chat panel, above the neurons.
  ImDrawList* dl = ImGui::GetBackgroundDrawList();
  dl->PushClipRect(ImVec2(0, 0), ImVec2(vw, vh), true);
  bool rolling = app.roll_layer >= 0 && app.focus_layer < 0;
  for (const LabelHit& h : app.labels) {
    bool hot = rolling && app.roll_layer == h.layer;
    if (rolling && !hot) {
      continue;
    }
    float x = 0.5f * (h.x0 + h.x1);
    if (app.focus_layer < 0) {
      dl->AddLine(
          ImVec2(x, h.y1),
          ImVec2(h.anchor_x, h.anchor_y),
          hot ? IM_COL32(255, 220, 120, 200) : IM_COL32(150, 160, 185, 90));
    }
    dl->AddRectFilled(
        ImVec2(h.x0 + 0.5f, h.y0),
        ImVec2(h.x1 - 0.5f, h.y1),
        IM_COL32(12, 14, 22, 225),
        3.0f);
    // Rotated by -90 degrees, the text runs up from here and its height
    // extends to the right.
    ImVec2 origin(x - 0.5f * kLabelFont, h.y1 - 4.0f);
    int first = dl->VtxBuffer.Size;
    dl->AddText(
        ImGui::GetFont(),
        kLabelFont,
        origin,
        hot ? IM_COL32(255, 226, 130, 255) : IM_COL32(225, 229, 240, 255),
        label_text(app, h.layer).c_str());
    rotate_last_text(dl, first, origin, -0.5f * kPi);
  }

  if (app.roll_layer >= 0 && app.roll_t > 0.02f && app.focus_layer < 0) {
    float aspect = vh > 0 ? vw / vh : 1.0f;
    float mvp[16];
    camera_mvp(app.cam, aspect, mvp);
    float z = layer_z(app.roll_layer, app.layers, kDepthSpan);
    const float hx = kPlaneW * 0.5f, hy = kPlaneH * 0.5f;
    ImVec2 pts[4];
    bool ok = true;
    const float cx[4] = {-hx, hx, hx, -hx};
    const float cy[4] = {hy, hy, -hy, -hy};
    for (int i = 0; i < 4; ++i) {
      float sx, sy;
      if (!project_point(mvp, cx[i], cy[i], z, vw, vh, &sx, &sy)) {
        ok = false;
        break;
      }
      pts[i] = ImVec2(sx, sy);
    }
    if (ok) {
      int a = static_cast<int>(80 + 140 * app.roll_t);
      dl->AddPolyline(
          pts, 4, IM_COL32(255, 220, 120, a), ImDrawFlags_Closed, 1.5f);
    }
  }
  dl->PopClipRect();
}

void send_chat(ViewerApp& app) {
  std::string text = app.input;
  while (!text.empty() &&
         (text.back() == ' ' || text.back() == '\n' || text.back() == '\r' ||
          text.back() == '\t')) {
    text.pop_back();
  }
  size_t b = 0;
  while (b < text.size() &&
         (text[b] == ' ' || text[b] == '\n' || text[b] == '\r' ||
          text[b] == '\t')) {
    ++b;
  }
  text = text.substr(b);
  if (text.empty()) {
    return;
  }
  if (app.generating) {
    // Goes out when the current answer ends.
    app.pending_send += (app.pending_send.empty() ? "" : "\n") + text;
    app.input.clear();
    app.focus_input = true;
    return;
  }
  if (app.sock) {
    app.sock->send_text(kMsgUser, text);
    app.generating = true;
  }
  app.stick_bottom = true;
  app.input.clear();
  app.focus_input = true;
}

void stop_chat(ViewerApp& app) {
  if (app.sock) {
    app.sock->send(kMsgStop, nullptr, 0);
  }
}

void new_chat(ViewerApp& app) {
  if (app.sock) {
    app.sock->send(kMsgReset, nullptr, 0);
  }
  app.chat.clear();
  app.pending_send.clear();
  app.stick_bottom = true;
}

void pull_messages(ViewerApp& app) {
  if (!app.sock) {
    return;
  }
  uint32_t type = 0;
  std::string payload;
  while (app.sock->recv(&type, &payload)) {
    if (type == kMsgUser) {
      ChatMsg m;
      m.kind = ChatMsg::kUser;
      m.text = payload;
      app.chat.push_back(std::move(m));
    } else if (type == kMsgDelta) {
      if (app.chat.empty() || app.chat.back().kind != ChatMsg::kAssistant) {
        ChatMsg m;
        m.kind = ChatMsg::kAssistant;
        app.chat.push_back(std::move(m));
      }
      app.chat.back().text += payload;
    } else if (type == kMsgNotice) {
      ChatMsg m;
      m.kind = ChatMsg::kNotice;
      m.text = payload;
      app.chat.push_back(std::move(m));
    } else if (type == kMsgTurnEnd) {
      app.generating = false;
      if (!app.pending_send.empty()) {
        std::string next = app.pending_send;
        app.pending_send.clear();
        app.sock->send_text(kMsgUser, next);
        app.generating = true;
      }
    } else if (type == kMsgReset) {
      app.chat.clear();
      app.generating = false;
    } else if (type == kMsgContext && payload.size() >= 4) {
      uint32_t n = 0;
      std::memcpy(&n, payload.data(), 4);
      app.context_tokens = n;
    } else if (type == kMsgThink && payload.size() >= 4) {
      uint32_t on = 0;
      std::memcpy(&on, payload.data(), 4);
      app.think = on != 0;
    } else if (type == kMsgState && payload.size() >= 4) {
      uint32_t st = 0;
      std::memcpy(&st, payload.data(), 4);
      if (st != kStateIdle) {
        app.generating = true;
      }
      app.state = st;
    }
  }
}

void draw_hud(ViewerApp& app) {
  ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_Always);
  ImGui::SetNextWindowBgAlpha(0.72f);
  ImGui::Begin(
      "hud",
      nullptr,
      ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
          ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
  ImGui::Text("%s", app.model_name.c_str());
  if (app.moe_groups > 0 && !app.point_caption.empty()) {
    ImGui::Text("%s", app.point_caption.c_str());
    ImGui::Text("%d points  |  %d layers", app.layers * app.neurons, app.layers);
  } else {
    ImGui::Text(
        "%d neurons  |  %d x %d",
        app.layers * app.neurons,
        app.layers,
        app.neurons);
  }
  const char* st = app.state == kStateGenerating
      ? "generating"
      : (app.state == kStatePrefill ? "prefill" : "idle");
  ImGui::Text("state: %s    %.1f tok/s", st, app.tps);
  ImGui::TextUnformatted("MLP activations, scaled per layer");
  {
    const float w = 230.0f, h = 10.0f;
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* bar = ImGui::GetWindowDrawList();
    auto colour = [](int i) {
      return ImGui::ColorConvertFloat4ToU32(
          ImVec4(kPalette[i][0], kPalette[i][1], kPalette[i][2], 1.0f));
    };
    float step = w / (kPaletteStops - 1);
    for (int i = 0; i + 1 < kPaletteStops; ++i) {
      bar->AddRectFilledMultiColor(
          ImVec2(p.x + i * step, p.y),
          ImVec2(p.x + (i + 1) * step, p.y + h),
          colour(i),
          colour(i + 1),
          colour(i + 1),
          colour(i));
    }
    ImGui::Dummy(ImVec2(w, h));
    ImGui::TextUnformatted("rarely used");
    ImGui::SameLine(w - ImGui::CalcTextSize("most used").x + 8.0f);
    ImGui::TextUnformatted("most used");
  }
  ImGui::SetNextItemWidth(170.0f);
  ImGui::SliderFloat(
      "fade-out",
      &app.fade_seconds,
      0.0f,
      kMaxFade,
      "%.2f s",
      ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
  if (app.focus_layer >= 0) {
    if (ImGui::Button("< Back to all layers")) {
      leave_focus(app);
    }
    ImGui::SameLine();
  }
  if (ImGui::Button("Reset view")) {
    reset_camera(app);
  }
  ImGui::Checkbox("auto-rotate", &app.auto_rotate);
  ImGui::SetNextItemWidth(170.0f);
  ImGui::SliderFloat(
      "speed",
      &app.rotate_speed,
      0.0f,
      kMaxRotateSpeed,
      "%.0f deg/s",
      ImGuiSliderFlags_AlwaysClamp);
  if (app.hover_layer >= 0) {
    ImGui::Separator();
    if (app.moe_groups > 0 && app.moe_points > 0) {
      int expert = app.hover_index / app.moe_points;
      int local = app.hover_index % app.moe_points;
      int bin = app.moe_points > 0
          ? (app.moe_neurons + app.moe_points - 1) / app.moe_points
          : 1;
      int n0 = local * bin;
      int n1 = std::min(app.moe_neurons, n0 + bin) - 1;
      if (app.moe_shared && expert == app.moe_groups - 1) {
        ImGui::Text(
            "layer %d (%s)  shared expert  neurons %d-%d  value %d  heat %d%%",
            app.hover_layer,
            layer_kind_name(app, app.hover_layer),
            n0,
            n1,
            app.hover_value,
            app.hover_heat);
      } else {
        ImGui::Text(
            "layer %d (%s)  expert %d  neurons %d-%d  value %d  heat %d%%",
            app.hover_layer,
            layer_kind_name(app, app.hover_layer),
            expert,
            n0,
            n1,
            app.hover_value,
            app.hover_heat);
      }
    } else {
      ImGui::Text(
          "layer %d (%s)  neuron %d  value %d  heat %d%%",
          app.hover_layer,
          layer_kind_name(app, app.hover_layer),
          app.hover_index,
          app.hover_value,
          app.hover_heat);
    }
  } else if (app.roll_layer >= 0) {
    ImGui::Separator();
    ImGui::Text(
        "layer %d (%s)", app.roll_layer, layer_kind_name(app, app.roll_layer));
  }
  app.hud_w = ImGui::GetWindowSize().x;
  app.hud_h = ImGui::GetWindowSize().y;
  ImGui::End();
}

void draw_chat(ViewerApp& app, float win_w, float win_h, float scene_w) {
  float x = scene_w + kSplitterW;
  float w = std::max(80.0f, win_w - x);
  ImGui::SetNextWindowPos(ImVec2(x, 0), ImGuiCond_Always);
  ImGui::SetNextWindowSize(ImVec2(w, win_h), ImGuiCond_Always);
  ImGui::Begin(
      "chat",
      nullptr,
      ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
          ImGuiWindowFlags_NoBringToFrontOnFocus);
  ImGui::Text("context: %u tokens", app.context_tokens);
  ImGui::SameLine();
  if (ImGui::Button("New chat")) {
    new_chat(app);
  }
  float bar_h = 86.0f;
  float body_h = std::max(40.0f, win_h - ImGui::GetCursorPosY() - bar_h);
  ImGui::BeginChild("history", ImVec2(0, body_h), true);
  float wrap = std::max(40.0f, ImGui::GetContentRegionAvail().x - 8.0f);
  float y = 0.0f;
  float view0 = ImGui::GetScrollY();
  float view1 = view0 + body_h;
  int msg_i = 0;
  for (ChatMsg& msg : app.chat) {
    wrap_message(msg, wrap);
    y = ImGui::GetCursorPosY();
    float y1 = y + msg.height;
    if (y1 >= view0 - 20.0f && y <= view1 + 20.0f) {
      ImVec4 col = msg.kind == ChatMsg::kUser
          ? ImVec4(0.18f, 0.28f, 0.42f, 1.0f)
          : (msg.kind == ChatMsg::kNotice ? ImVec4(0.38f, 0.28f, 0.12f, 1.0f)
                                          : ImVec4(0.16f, 0.18f, 0.22f, 1.0f));
      ImGui::PushStyleColor(ImGuiCol_ChildBg, col);
      ImGui::PushID(msg_i);
      ImGui::BeginChild(
          "msg",
          ImVec2(0, msg.height),
          true,
          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
      const char* who = msg.kind == ChatMsg::kUser
          ? "You"
          : (msg.kind == ChatMsg::kNotice ? "" : "Assistant");
      if (who[0]) {
        ImGui::TextDisabled("%s", who);
      }
      for (const std::string& line : msg.lines) {
        ImGui::TextUnformatted(line.c_str());
      }
      ImGui::EndChild();
      ImGui::PopID();
      ImGui::PopStyleColor();
    } else {
      ImGui::Dummy(ImVec2(1, msg.height));
    }
    ++msg_i;
  }
  // Any upward scroll releases the bottom, reaching it again holds it.
  float scroll_now = ImGui::GetScrollY();
  bool wheel_up = ImGui::GetIO().MouseWheel > 0.0f &&
      ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows);
  if (wheel_up || scroll_now + 1.0f < app.last_chat_scroll) {
    app.stick_bottom = false;
  } else if (scroll_now >= ImGui::GetScrollMaxY() - 2.0f) {
    app.stick_bottom = true;
  }
  if (app.stick_bottom) {
    ImGui::SetScrollHereY(1.0f);
  }
  app.last_chat_scroll = ImGui::GetScrollY();
  ImGui::EndChild();

  if (app.focus_input) {
    ImGui::SetKeyboardFocusHere();
    app.focus_input = false;
  }
  // Enter sends, Shift+Enter starts a new line.
  ImGuiInputTextFlags flags =
      ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_EnterReturnsTrue;
  if (!ImGui::GetIO().KeyShift) {
    flags |= ImGuiInputTextFlags_CtrlEnterForNewLine;
  }
  bool enter = ImGui::InputTextMultiline(
      "##input",
      app.input.data(),
      app.input.capacity() + 1,
      ImVec2(-1, 48),
      flags,
      [](ImGuiInputTextCallbackData* data) {
        if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
          auto* s = static_cast<std::string*>(data->UserData);
          s->resize(static_cast<size_t>(data->BufTextLen));
          data->Buf = s->data();
        }
        return 0;
      },
      &app.input);
  if (enter) {
    send_chat(app);
    app.focus_input = true;
  }
  // Applies from the next message sent.
  ImGui::BeginDisabled(!app.think_switchable);
  ImGui::PushStyleColor(
      ImGuiCol_Button,
      app.think ? ImVec4(0.80f, 0.45f, 0.10f, 1.0f)
                : ImVec4(0.24f, 0.26f, 0.31f, 1.0f));
  if (ImGui::Button(
          app.think ? "Think: on###think" : "Think: off###think",
          ImVec2(100, 0))) {
    app.think = !app.think;
    if (app.sock) {
      app.sock->send_u32(kMsgThink, app.think ? 1u : 0u);
    }
    app.focus_input = true;
  }
  ImGui::PopStyleColor();
  ImGui::EndDisabled();
  if (!app.think_switchable &&
      ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    ImGui::SetTooltip("This model has no thinking mode");
  }
  ImGui::SameLine();
  if (app.generating) {
    const char* label =
        app.pending_send.empty() ? "Stop" : "Stop (next message waiting)";
    if (ImGui::Button(label, ImVec2(-1, 0))) {
      stop_chat(app);
    }
  } else if (ImGui::Button("Send", ImVec2(-1, 0))) {
    send_chat(app);
  }
  ImGui::End();

  ImGui::SetNextWindowPos(ImVec2(scene_w, 0), ImGuiCond_Always);
  ImGui::SetNextWindowSize(ImVec2(kSplitterW, win_h), ImGuiCond_Always);
  ImGui::Begin(
      "split",
      nullptr,
      ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
          ImGuiWindowFlags_NoFocusOnAppearing |
          ImGuiWindowFlags_NoBringToFrontOnFocus);
  ImGui::End();
  if (app.dragging_split ||
      std::fabs(ImGui::GetIO().MousePos.x - scene_w) <= 5.0f) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
  }
}

bool chat_gone(ViewerShm* shm) {
  if (!shm) {
    return false;
  }
  if (shm->chat_alive.load() == 0) {
    return true;
  }
  uint32_t pid = shm->chat_pid.load();
  if (pid != 0 && kill(static_cast<pid_t>(pid), 0) != 0) {
    return true;
  }
  return false;
}

int run_viewer(ViewerLink& link, int sock_fd) {
  signal(SIGPIPE, SIG_IGN);
  ViewerApp app;
  ViewerShm* shm = link.shm();
  MsgSock sock(sock_fd);
  app.sock = &sock;
  app.layers = static_cast<int>(shm->n_layers);
  app.neurons = static_cast<int>(shm->n_neurons);
  app.model_name = shm->model_name;
  app.layer_kind.assign(shm->layer_kind, shm->layer_kind + app.layers);
  app.think_switchable = shm->think_switchable != 0;
  app.layer_label.resize(static_cast<size_t>(app.layers));
  for (int i = 0; i < app.layers; ++i) {
    app.layer_label[static_cast<size_t>(i)] = shm->layer_label[i];
  }
  app.moe_groups = static_cast<int>(shm->moe_groups);
  app.moe_points = static_cast<int>(shm->moe_points);
  app.moe_neurons = static_cast<int>(shm->moe_neurons);
  app.moe_shared = static_cast<int>(shm->moe_shared);
  app.point_caption = shm->point_caption;
  grid_for(app.neurons, &app.cols, &app.rows);
  app.fade_seconds = shm->fade_seconds;
  app.rotate_speed = shm->rotate_speed;
  app.auto_rotate = shm->auto_rotate != 0;
  app.overview_auto_rotate = app.auto_rotate;
  app.input.reserve(256);
  init_heat(app);
  reset_camera(app);

  if (!glfwInit()) {
    std::fprintf(stderr, "Failed to initialize GLFW\n");
    return 1;
  }
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_FALSE);
  glfwWindowHint(GLFW_COCOA_RETINA_FRAMEBUFFER, GLFW_TRUE);
  int win_w0 = 1600, win_h0 = 900;
  if (GLFWmonitor* mon = glfwGetPrimaryMonitor()) {
    int x, y, w, h;
    glfwGetMonitorWorkarea(mon, &x, &y, &w, &h);
    win_w0 = std::min(win_w0, std::max(800, w - 40));
    win_h0 = std::min(win_h0, std::max(600, h - 40));
  }
  app.window =
      glfwCreateWindow(win_w0, win_h0, "MLP neurons", nullptr, nullptr);
  if (!app.window) {
    glfwTerminate();
    std::fprintf(stderr, "Failed to create viewer window\n");
    return 1;
  }

  app.device = MTLCreateSystemDefaultDevice();
  app.queue = [app.device newCommandQueue];
  NSWindow* nswin = glfwGetCocoaWindow(app.window);
  app.metal_layer = [CAMetalLayer layer];
  app.metal_layer.device = app.device;
  app.metal_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
  app.metal_layer.framebufferOnly = YES;
  nswin.contentView.layer = app.metal_layer;
  nswin.contentView.wantsLayer = YES;

  if (!compile_pipeline(app)) {
    return 1;
  }
  app.uniform_buf =
      [app.device newBufferWithLength:(sizeof(Uniforms) + 15) & ~size_t{15}
                              options:MTLResourceStorageModeShared];
  app.heat_buf = [app.device newBufferWithLength:app.glow.size() * sizeof(float)
                                         options:MTLResourceStorageModeShared];
  upload_heat(app);

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::GetIO().IniFilename = nullptr;
  ImGui::StyleColorsDark();
  load_font();
  ImGui_ImplMetal_Init(app.device);

  glfwSetWindowUserPointer(app.window, &app);
  glfwSetMouseButtonCallback(
      app.window, [](GLFWwindow* w, int button, int action, int mods) {
        auto* app = static_cast<ViewerApp*>(glfwGetWindowUserPointer(w));
        double x, y;
        glfwGetCursorPos(w, &x, &y);
        app->last_x = x;
        app->last_y = y;
        int win_w, win_h;
        glfwGetWindowSize(w, &win_w, &win_h);
        float scene_w = scene_width(*app, static_cast<float>(win_w));
        bool on_split = std::fabs(static_cast<float>(x) - scene_w) <= 5.0f;
        if (action == GLFW_PRESS && on_split &&
            button == GLFW_MOUSE_BUTTON_LEFT) {
          app->dragging_split = true;
          app->press_on_ui = true;
          return;
        }
        if (action == GLFW_PRESS &&
            (ImGui::GetIO().WantCaptureMouse || x >= scene_w)) {
          app->press_on_ui = true;
          return;
        }
        bool shift = (mods & GLFW_MOD_SHIFT) != 0;
        if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
          app->press_on_ui = false;
          app->press_left = true;
          app->press_x = x;
          app->press_y = y;
          if (shift) {
            app->panning = true;
          } else {
            app->dragging = true;
          }
        } else if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS) {
          app->press_on_ui = false;
          app->panning = true;
        }
        if (action == GLFW_RELEASE) {
          app->dragging_split = false;
          bool ui = app->press_on_ui || ImGui::GetIO().WantCaptureMouse ||
              x >= scene_w;
          app->press_on_ui = false;
          if (button == GLFW_MOUSE_BUTTON_LEFT && app->press_left) {
            app->press_left = false;
            if (!ui && std::hypot(x - app->press_x, y - app->press_y) < 4.0) {
              int layer = pick_layer(
                  *app,
                  static_cast<float>(x),
                  static_cast<float>(y),
                  scene_w,
                  static_cast<float>(win_h));
              if (layer >= 0) {
                focus_layer(*app, layer);
              }
            }
          }
          app->dragging = false;
          app->panning = false;
        }
      });
  glfwSetCursorPosCallback(app.window, [](GLFWwindow* w, double x, double y) {
    auto* app = static_cast<ViewerApp*>(glfwGetWindowUserPointer(w));
    double dx = x - app->last_x;
    double dy = y - app->last_y;
    app->last_x = x;
    app->last_y = y;
    app->last_event = glfwGetTime();
    int win_w, win_h;
    glfwGetWindowSize(w, &win_w, &win_h);
    if (app->dragging_split) {
      float chat = static_cast<float>(win_w) - static_cast<float>(x);
      float max_chat =
          std::max(kMinChat, static_cast<float>(win_w) - kMinScene);
      chat = std::clamp(chat, kMinChat, max_chat);
      app->chat_frac = chat / std::max(1, win_w);
      return;
    }
    if (app->dragging) {
      app->cam.yaw += static_cast<float>(dx) * 0.005f;
      wrap_yaw(app->cam);
      app->cam.pitch += static_cast<float>(dy) * 0.005f;
      app->cam.pitch = std::clamp(app->cam.pitch, -1.2f, 1.2f);
    } else if (app->panning) {
      app->cam.pan_x -= static_cast<float>(dx) * 0.003f * app->cam.dist;
      app->cam.pan_y += static_cast<float>(dy) * 0.003f * app->cam.dist;
    }
  });
  glfwSetScrollCallback(app.window, [](GLFWwindow* w, double, double yoff) {
    static_cast<ViewerApp*>(glfwGetWindowUserPointer(w))->last_event =
        glfwGetTime();
    if (yoff == 0 || ImGui::GetIO().WantCaptureMouse) {
      return;
    }
    auto* app = static_cast<ViewerApp*>(glfwGetWindowUserPointer(w));
    double x, y;
    glfwGetCursorPos(w, &x, &y);
    int win_w, win_h;
    glfwGetWindowSize(w, &win_w, &win_h);
    if (x >= scene_width(*app, static_cast<float>(win_w))) {
      return;
    }
    app->cam.dist *= std::exp(-0.06f * static_cast<float>(yoff));
    app->cam.dist = std::clamp(app->cam.dist, 0.6f, 12.0f);
  });
  glfwSetKeyCallback(
      app.window, [](GLFWwindow* w, int key, int, int action, int) {
        static_cast<ViewerApp*>(glfwGetWindowUserPointer(w))->last_event =
            glfwGetTime();
        if (action != GLFW_PRESS) {
          return;
        }
        if (ImGui::GetIO().WantTextInput) {
          return;
        }
        auto* app = static_cast<ViewerApp*>(glfwGetWindowUserPointer(w));
        if (key == GLFW_KEY_R) {
          reset_camera(*app);
        } else if (key == GLFW_KEY_A) {
          app->auto_rotate = !app->auto_rotate;
        } else if (key == GLFW_KEY_ESCAPE) {
          leave_focus(*app);
        }
      });

  ImGui_ImplGlfw_InitForOther(app.window, true);

  auto t_prev = std::chrono::steady_clock::now();
  while (!glfwWindowShouldClose(app.window)) {
    if (chat_gone(shm) || !sock.alive()) {
      break;
    }
    glfwPollEvents();
    sock.pump();
    pull_messages(app);
    auto now = std::chrono::steady_clock::now();
    float dt = std::chrono::duration<float>(now - t_prev).count();
    t_prev = now;

    cool_down(app, dt);
    bool new_frame = read_frames(app, shm);
    upload_heat(app);
    bool idle = app.state == kStateIdle && !new_frame && app.hottest < kDark &&
        !app.generating;

    bool rotating = app.auto_rotate && app.rotate_speed > 0.0f;
    if (rotating && !app.dragging && !app.panning) {
      float rot_dt = std::min(dt, 0.1f);
      app.cam.yaw += rot_dt * app.rotate_speed * kPi / 180.0f;
      wrap_yaw(app.cam);
    }

    int fb_w, fb_h;
    glfwGetFramebufferSize(app.window, &fb_w, &fb_h);
    app.metal_layer.contentsScale = nswin.backingScaleFactor;
    app.metal_layer.drawableSize = CGSizeMake(fb_w, fb_h);

    double mx, my;
    glfwGetCursorPos(app.window, &mx, &my);
    int win_w, win_h;
    glfwGetWindowSize(app.window, &win_w, &win_h);
    float scene_w = scene_width(app, static_cast<float>(win_w));
    float scale = win_w > 0 ? static_cast<float>(fb_w) / win_w : 1.0f;
    float scene_fb_w = scene_w * scale;

    bool in_scene = mx >= 0 && mx < scene_w && my >= 0 && my < win_h;
    bool ui = ImGui::GetIO().WantCaptureMouse;
    if (app.focus_layer < 0 && in_scene && !ui && !app.dragging &&
        !app.panning && !app.dragging_split) {
      app.roll_layer = pick_layer(
          app,
          static_cast<float>(mx),
          static_cast<float>(my),
          scene_w,
          static_cast<float>(win_h));
    } else {
      app.roll_layer = -1;
    }
    float target = app.roll_layer >= 0 ? 1.0f : 0.0f;
    app.roll_t += (target - app.roll_t) * std::min(1.0f, dt * 10.0f);
    if (app.roll_layer >= 0) {
      app.roll_keep = app.roll_layer;
    }

    if (in_scene && !ui) {
      pick_hover(
          app,
          static_cast<float>(mx),
          static_cast<float>(my),
          scene_w,
          static_cast<float>(win_h));
    } else {
      app.hover_layer = -1;
    }

    id<CAMetalDrawable> drawable = [app.metal_layer nextDrawable];
    if (!drawable) {
      continue;
    }
    MTLRenderPassDescriptor* pass =
        [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = drawable.texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor =
        MTLClearColorMake(0.04, 0.045, 0.06, 1.0);

    Uniforms u{};
    float aspect = win_h > 0 ? scene_w / static_cast<float>(win_h) : 1.0f;
    camera_mvp(app.cam, aspect, u.mvp);
    u.viewport[0] = scene_fb_w;
    u.viewport[1] = static_cast<float>(fb_h);
    u.n_layers = static_cast<float>(app.layers);
    u.n_neurons = static_cast<float>(app.neurons);
    u.cols = static_cast<float>(app.cols);
    u.rows = static_cast<float>(app.rows);
    u.focus_layer = static_cast<float>(app.focus_layer);
    u.pixels_per_unit = 0.5f * fb_h / std::tan(0.5f * 45.0f * kPi / 180.0f);
    u.depth_span = kDepthSpan;
    u.plane_w = kPlaneW;
    u.plane_h = kPlaneH;
    u.highlight_layer =
        static_cast<float>(app.roll_keep >= 0 ? app.roll_keep : -1);
    u.highlight_t = app.roll_t;
    u.moe_groups = static_cast<float>(app.moe_groups);
    u.moe_points = static_cast<float>(app.moe_points);
    std::memcpy([app.uniform_buf contents], &u, sizeof(u));

    id<MTLCommandBuffer> cmd = [app.queue commandBuffer];
    id<MTLRenderCommandEncoder> enc =
        [cmd renderCommandEncoderWithDescriptor:pass];
    MTLViewport vp;
    vp.originX = 0;
    vp.originY = 0;
    vp.width = scene_fb_w;
    vp.height = fb_h;
    vp.znear = 0;
    vp.zfar = 1;
    [enc setViewport:vp];
    MTLScissorRect sc;
    sc.x = 0;
    sc.y = 0;
    sc.width = static_cast<NSUInteger>(std::max(1.0f, scene_fb_w));
    sc.height = static_cast<NSUInteger>(std::max(1, fb_h));
    [enc setScissorRect:sc];
    [enc setRenderPipelineState:app.pipeline];
    [enc setDepthStencilState:app.depth_state];
    [enc setVertexBuffer:app.uniform_buf offset:0 atIndex:0];
    [enc setVertexBuffer:app.heat_buf offset:0 atIndex:1];
    [enc setVertexBytes:kPalette length:sizeof(kPalette) atIndex:2];
    NSUInteger instances = static_cast<NSUInteger>(app.layers * app.neurons);
    [enc drawPrimitives:MTLPrimitiveTypePoint
            vertexStart:0
            vertexCount:1
          instanceCount:instances];

    ImGui_ImplMetal_NewFrame(pass);
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    layout_labels(app, scene_w, static_cast<float>(win_h));
    draw_hud(app);
    draw_chat(
        app, static_cast<float>(win_w), static_cast<float>(win_h), scene_w);
    draw_labels(app, scene_w, static_cast<float>(win_h));
    ImGui::Render();
    // ImGui covers the whole window, so restore a full viewport for it.
    MTLViewport full;
    full.originX = 0;
    full.originY = 0;
    full.width = fb_w;
    full.height = fb_h;
    full.znear = 0;
    full.zfar = 1;
    [enc setViewport:full];
    MTLScissorRect full_sc;
    full_sc.x = 0;
    full_sc.y = 0;
    full_sc.width = static_cast<NSUInteger>(fb_w);
    full_sc.height = static_cast<NSUInteger>(fb_h);
    [enc setScissorRect:full_sc];
    ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), cmd, enc);
    [enc endEncoding];
    [cmd presentDrawable:drawable];
    [cmd commit];
    bool throttle = idle && !app.dragging && !app.panning && !rotating &&
        !app.dragging_split && glfwGetTime() - app.last_event > 0.5;
    if (throttle) {
      glfwWaitEventsTimeout(0.18);
    } else {
      double frame_budget = 1.0 / 30.0;
      double spent =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - now)
              .count();
      if (spent < frame_budget) {
        usleep(static_cast<useconds_t>((frame_budget - spent) * 1e6));
      }
    }
  }

  {
    id<MTLCommandBuffer> flush = [app.queue commandBuffer];
    [flush commit];
    [flush waitUntilCompleted];
  }
  for (int i = 0; i < 8; ++i) {
    glfwPollEvents();
    [[NSRunLoop currentRunLoop]
           runMode:NSDefaultRunLoopMode
        beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.01]];
  }
  ImGui_ImplMetal_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(app.window);
  glfwTerminate();
  shm->viewer_alive.store(0);
  if (chat_gone(shm) && !link.name().empty()) {
    shm_unlink(link.name().c_str());
  }
  return 0;
}

} // namespace

int run_viewer_process(const std::string& shm_name, int sock_fd) {
  ViewerLink link;
  link.attach(shm_name);
  return run_viewer(link, sock_fd);
}

} // namespace chat
