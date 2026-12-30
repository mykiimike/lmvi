// Copyright © 2026 Michael Vergoz

#include "gguf_load.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace chat {
namespace {

enum GgufType : uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kBF16 = 30,
};

enum GgufValue : uint32_t {
  kU8 = 0,
  kI8 = 1,
  kU16 = 2,
  kI16 = 3,
  kU32 = 4,
  kI32 = 5,
  kF32v = 6,
  kBool = 7,
  kStr = 8,
  kArr = 9,
  kU64 = 10,
  kI64 = 11,
  kF64 = 12,
};

const char* type_name(uint32_t t) {
  switch (t) {
    case kF32:
      return "F32";
    case kF16:
      return "F16";
    case kQ4_0:
      return "Q4_0";
    case kQ4_1:
      return "Q4_1";
    case kQ5_0:
      return "Q5_0";
    case kQ5_1:
      return "Q5_1";
    case kQ8_0:
      return "Q8_0";
    case kQ2_K:
      return "Q2_K";
    case kQ3_K:
      return "Q3_K";
    case kQ4_K:
      return "Q4_K";
    case kQ5_K:
      return "Q5_K";
    case kQ6_K:
      return "Q6_K";
    case kBF16:
      return "BF16";
    default:
      return "unknown";
  }
}

bool example_gguf_reads(uint32_t t) {
  return t == kF32 || t == kF16 || t == kBF16 || t == kQ4_0 || t == kQ4_1 ||
      t == kQ5_0 || t == kQ5_1 || t == kQ8_0 || t == kQ2_K || t == kQ3_K ||
      t == kQ4_K || t == kQ5_K || t == kQ6_K;
}

bool is_exact_quant(uint32_t t) {
  return t == kQ4_0 || t == kQ4_1 || t == kQ5_0 || t == kQ5_1 || t == kQ8_0 ||
      t == kQ4_K || t == kQ5_K;
}

bool is_requant(uint32_t t) {
  return t == kQ2_K || t == kQ3_K || t == kQ6_K;
}

int exact_bits(uint32_t t) {
  if (t == kQ4_0 || t == kQ4_1 || t == kQ4_K) {
    return 4;
  }
  if (t == kQ5_0 || t == kQ5_1 || t == kQ5_K) {
    return 5;
  }
  if (t == kQ8_0) {
    return 8;
  }
  return 0;
}

int requant_bits(uint32_t t) {
  // Affine kernels accept group sizes 32, 64 and 128 only. Q2_K, Q3_K and
  // Q6_K store one scale per 16 weights, so they cannot be packed exactly.
  if (t == kQ2_K) {
    return 4;
  }
  if (t == kQ3_K || t == kQ6_K) {
    return 8;
  }
  return 0;
}

struct Cursor {
  const uint8_t* p = nullptr;
  const uint8_t* end = nullptr;

  void need(size_t n) const {
    if (p + n > end) {
      fail("Truncated GGUF file");
    }
  }

  template <typename T>
  T read() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }

  std::string read_str() {
    uint64_t n = read<uint64_t>();
    need(static_cast<size_t>(n));
    std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
    p += n;
    return s;
  }
};

size_t value_size(uint32_t t) {
  switch (t) {
    case kU8:
    case kI8:
    case kBool:
      return 1;
    case kU16:
    case kI16:
      return 2;
    case kU32:
    case kI32:
    case kF32v:
      return 4;
    case kU64:
    case kI64:
    case kF64:
      return 8;
    default:
      return 0;
  }
}

mx::GGUFMetaData read_value(Cursor& c, uint32_t type) {
  switch (type) {
    case kU8:
      return mx::array(c.read<uint8_t>(), mx::uint8);
    case kI8:
      return mx::array(c.read<int8_t>(), mx::int8);
    case kU16:
      return mx::array(c.read<uint16_t>(), mx::uint16);
    case kI16:
      return mx::array(c.read<int16_t>(), mx::int16);
    case kU32:
      return mx::array(c.read<uint32_t>(), mx::uint32);
    case kI32:
      return mx::array(c.read<int32_t>(), mx::int32);
    case kF32v:
      return mx::array(c.read<float>(), mx::float32);
    case kBool:
      return mx::array(c.read<uint8_t>() != 0, mx::bool_);
    case kStr:
      return c.read_str();
    case kU64:
      return mx::array(c.read<uint64_t>(), mx::uint64);
    case kI64:
      return mx::array(c.read<int64_t>(), mx::int64);
    case kF64:
      return mx::array(static_cast<float>(c.read<double>()), mx::float32);
    case kArr: {
      uint32_t et = c.read<uint32_t>();
      uint64_t n = c.read<uint64_t>();
      if (et == kStr) {
        std::vector<std::string> out;
        out.reserve(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
          out.push_back(c.read_str());
        }
        return out;
      }
      size_t es = value_size(et);
      if (es == 0) {
        fail("Unsupported GGUF metadata array type");
      }
      c.need(static_cast<size_t>(n) * es);
      if (et == kI32 || et == kU32) {
        std::vector<int32_t> tmp(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
          tmp[static_cast<size_t>(i)] =
              static_cast<int32_t>(c.read<uint32_t>());
        }
        return mx::array(tmp.begin(), {static_cast<int>(n)}, mx::int32);
      }
      if (et == kF32v) {
        std::vector<float> tmp(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
          tmp[static_cast<size_t>(i)] = c.read<float>();
        }
        return mx::array(tmp.begin(), {static_cast<int>(n)}, mx::float32);
      }
      c.p += static_cast<size_t>(n) * es;
      return mx::array(0.0f);
    }
    default:
      fail("Unsupported GGUF metadata value type");
  }
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = (h >> 15) & 1;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t mant = h & 0x3ff;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign << 31;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ff;
      out = (sign << 31) | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = (sign << 31) | 0x7f800000 | (mant << 13);
  } else {
    out = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

uint16_t load_f16(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return h;
}

uint32_t load_u32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

void dequant_q2_k(const uint8_t* src, float* dst, uint64_t n) {
  constexpr int kQk = 256;
  constexpr int kBlock = 84;
  if (n % kQk != 0) {
    fail("Q2_K tensor length is not a multiple of 256");
  }
  uint64_t nb = n / kQk;
  for (uint64_t i = 0; i < nb; ++i) {
    const uint8_t* block = src + i * kBlock;
    const uint8_t* scales = block;
    const uint8_t* q = block + 16;
    float d = f16_to_f32(load_f16(block + 80));
    float minv = f16_to_f32(load_f16(block + 82));
    float* y = dst + i * kQk;
    int is = 0;
    for (int n0 = 0; n0 < kQk; n0 += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        uint8_t sc = scales[is++];
        float dl = d * static_cast<float>(sc & 0xF);
        float ml = minv * static_cast<float>(sc >> 4);
        for (int l = 0; l < 16; ++l) {
          *y++ = dl * static_cast<float>((q[l] >> shift) & 3) - ml;
        }
        sc = scales[is++];
        dl = d * static_cast<float>(sc & 0xF);
        ml = minv * static_cast<float>(sc >> 4);
        for (int l = 0; l < 16; ++l) {
          *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3) - ml;
        }
        shift += 2;
      }
      q += 32;
    }
  }
}

void dequant_q3_k(const uint8_t* src, float* dst, uint64_t n) {
  constexpr int kQk = 256;
  constexpr int kBlock = 110;
  if (n % kQk != 0) {
    fail("Q3_K tensor length is not a multiple of 256");
  }
  uint64_t nb = n / kQk;
  constexpr uint32_t kmask1 = 0x03030303;
  constexpr uint32_t kmask2 = 0x0f0f0f0f;
  for (uint64_t i = 0; i < nb; ++i) {
    const uint8_t* block = src + i * kBlock;
    const uint8_t* hm = block;
    const uint8_t* q = block + 32;
    uint32_t aux[4];
    std::memcpy(aux, block + 96, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    float d_all = f16_to_f32(load_f16(block + 108));
    float* y = dst + i * kQk;
    int is = 0;
    uint8_t m = 1;
    for (int n0 = 0; n0 < kQk; n0 += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        float dl = d_all * static_cast<float>(scales[is++] - 32);
        for (int l = 0; l < 16; ++l) {
          int8_t qv =
              static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
          *y++ = dl * static_cast<float>(qv);
        }
        dl = d_all * static_cast<float>(scales[is++] - 32);
        for (int l = 0; l < 16; ++l) {
          int8_t qv = static_cast<int8_t>((q[l + 16] >> shift) & 3) -
              ((hm[l + 16] & m) ? 0 : 4);
          *y++ = dl * static_cast<float>(qv);
        }
        shift += 2;
        m = static_cast<uint8_t>(m << 1);
      }
      q += 32;
    }
  }
}

void dequant_q6_k(const uint8_t* src, float* dst, uint64_t n) {
  constexpr int kQk = 256;
  constexpr int kBlock = 210;
  if (n % kQk != 0) {
    fail("Q6_K tensor length is not a multiple of 256");
  }
  uint64_t nb = n / kQk;
  for (uint64_t i = 0; i < nb; ++i) {
    const uint8_t* block = src + i * kBlock;
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
    float d = f16_to_f32(load_f16(block + 208));
    float* y = dst + i * kQk;
    for (int n0 = 0; n0 < kQk; n0 += 128) {
      for (int l = 0; l < 32; ++l) {
        int is = l / 16;
        int8_t q1 =
            static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int8_t q2 = static_cast<int8_t>(
                        (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) -
            32;
        int8_t q3 =
            static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        int8_t q4 =
            static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) -
            32;
        y[l] = d * static_cast<float>(sc[is]) * static_cast<float>(q1);
        y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
        y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
        y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

mx::Shape mlx_shape(const std::vector<uint64_t>& ggml_dims) {
  mx::Shape shape;
  for (int i = static_cast<int>(ggml_dims.size()) - 1; i >= 0; --i) {
    shape.push_back(static_cast<int>(ggml_dims[static_cast<size_t>(i)]));
  }
  return shape;
}

uint64_t num_weights(const std::vector<uint64_t>& dims) {
  uint64_t n = 1;
  for (uint64_t d : dims) {
    n *= d;
  }
  return n;
}

uint64_t tensor_nbytes(uint32_t type, uint64_t n) {
  auto blocks = [&](uint64_t qk, uint64_t bytes) -> uint64_t {
    if (n % qk != 0) {
      fail("GGUF tensor length is not a multiple of the quant block size");
    }
    return (n / qk) * bytes;
  };
  switch (type) {
    case kF32:
      return n * 4;
    case kF16:
    case kBF16:
      return n * 2;
    case kQ4_0:
      return blocks(32, 18);
    case kQ4_1:
      return blocks(32, 20);
    case kQ5_0:
      return blocks(32, 22);
    case kQ5_1:
      return blocks(32, 24);
    case kQ8_0:
      return blocks(32, 34);
    case kQ2_K:
      return blocks(256, 84);
    case kQ3_K:
      return blocks(256, 110);
    case kQ4_K:
      return blocks(256, 144);
    case kQ5_K:
      return blocks(256, 176);
    case kQ6_K:
      return blocks(256, 210);
    case 24:
    case 25:
    case 26:
      return n * (type == 24 ? 1 : type == 25 ? 2 : 4);
    default:
      fail(std::string("Unsupported GGUF tensor type ") + type_name(type));
  }
}

void pack_codes(const uint8_t* codes, int n, int bits, uint32_t* out) {
  // Little-endian bit stream. n is a multiple of 32, so words fill exactly.
  if (bits == 8) {
    std::memcpy(out, codes, static_cast<size_t>(n));
    return;
  }
  uint64_t acc = 0;
  int filled = 0;
  for (int i = 0; i < n; ++i) {
    acc |= static_cast<uint64_t>(codes[i]) << filled;
    filled += bits;
    if (filled >= 32) {
      *out++ = static_cast<uint32_t>(acc);
      acc >>= 32;
      filled -= 32;
    }
  }
}

void extract_exact_group(
    uint32_t type,
    const uint8_t* row,
    int col,
    uint8_t* codes,
    float* scale,
    float* bias) {
  if (type == kQ4_0) {
    const uint8_t* block = row + (col / 32) * 18;
    float d = f16_to_f32(load_f16(block));
    *scale = d;
    *bias = -8.0f * d;
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
      codes[j] = qs[j] & 0x0F;
      codes[j + 16] = qs[j] >> 4;
    }
    return;
  }
  if (type == kQ4_1) {
    const uint8_t* block = row + (col / 32) * 20;
    *scale = f16_to_f32(load_f16(block));
    *bias = f16_to_f32(load_f16(block + 2));
    const uint8_t* qs = block + 4;
    for (int j = 0; j < 16; ++j) {
      codes[j] = qs[j] & 0x0F;
      codes[j + 16] = qs[j] >> 4;
    }
    return;
  }
  if (type == kQ5_0) {
    const uint8_t* block = row + (col / 32) * 22;
    float d = f16_to_f32(load_f16(block));
    *scale = d;
    *bias = -16.0f * d;
    uint32_t qh = load_u32(block + 2);
    const uint8_t* qs = block + 6;
    for (int j = 0; j < 16; ++j) {
      uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10);
      uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);
      codes[j] = static_cast<uint8_t>((qs[j] & 0x0F) | xh0);
      codes[j + 16] = static_cast<uint8_t>((qs[j] >> 4) | xh1);
    }
    return;
  }
  if (type == kQ5_1) {
    const uint8_t* block = row + (col / 32) * 24;
    *scale = f16_to_f32(load_f16(block));
    *bias = f16_to_f32(load_f16(block + 2));
    uint32_t qh = load_u32(block + 4);
    const uint8_t* qs = block + 8;
    for (int j = 0; j < 16; ++j) {
      uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10);
      uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);
      codes[j] = static_cast<uint8_t>((qs[j] & 0x0F) | xh0);
      codes[j + 16] = static_cast<uint8_t>((qs[j] >> 4) | xh1);
    }
    return;
  }
  if (type == kQ8_0) {
    const uint8_t* block = row + (col / 32) * 34;
    float d = f16_to_f32(load_f16(block));
    *scale = d;
    *bias = -128.0f * d;
    for (int j = 0; j < 32; ++j) {
      codes[j] = static_cast<uint8_t>(block[2 + j] ^ 0x80);
    }
    return;
  }
  int block_index = col / 256;
  int group = (col % 256) / 32;
  if (type == kQ4_K) {
    const uint8_t* block = row + block_index * 144;
    float d = f16_to_f32(load_f16(block));
    float minv = f16_to_f32(load_f16(block + 2));
    uint8_t sc = 0, m = 0;
    get_scale_min_k4(group, block + 4, &sc, &m);
    *scale = d * static_cast<float>(sc);
    *bias = -minv * static_cast<float>(m);
    const uint8_t* q = block + 16 + (group / 2) * 32;
    if ((group & 1) == 0) {
      for (int l = 0; l < 32; ++l) {
        codes[l] = q[l] & 0x0F;
      }
    } else {
      for (int l = 0; l < 32; ++l) {
        codes[l] = q[l] >> 4;
      }
    }
    return;
  }
  if (type == kQ5_K) {
    const uint8_t* block = row + block_index * 176;
    float d = f16_to_f32(load_f16(block));
    float minv = f16_to_f32(load_f16(block + 2));
    uint8_t sc = 0, m = 0;
    get_scale_min_k4(group, block + 4, &sc, &m);
    *scale = d * static_cast<float>(sc);
    *bias = -minv * static_cast<float>(m);
    const uint8_t* qh = block + 16;
    const uint8_t* ql = block + 48 + (group / 2) * 32;
    uint8_t u = static_cast<uint8_t>(1u << group);
    if ((group & 1) == 0) {
      for (int l = 0; l < 32; ++l) {
        codes[l] =
            static_cast<uint8_t>((ql[l] & 0x0F) + ((qh[l] & u) ? 16 : 0));
      }
    } else {
      for (int l = 0; l < 32; ++l) {
        codes[l] = static_cast<uint8_t>((ql[l] >> 4) + ((qh[l] & u) ? 16 : 0));
      }
    }
    return;
  }
  fail("Internal error: not an exact GGUF quant type");
}

int row_nbytes(uint32_t type, int cols) {
  return static_cast<int>(tensor_nbytes(type, static_cast<uint64_t>(cols)));
}

void pack_exact_tensor(
    uint32_t type,
    const uint8_t* src,
    int rows,
    int cols,
    std::vector<uint32_t>& packed,
    std::vector<float>& scales,
    std::vector<float>& biases) {
  int bits = exact_bits(type);
  if (cols % 32 != 0) {
    fail("Quantized GGUF tensor last dimension is not a multiple of 32");
  }
  if ((type == kQ4_K || type == kQ5_K) && cols % 256 != 0) {
    fail("K-quant GGUF tensor last dimension is not a multiple of 256");
  }
  int groups = cols / 32;
  int packed_cols = cols * bits / 32;
  packed.assign(static_cast<size_t>(rows * packed_cols), 0);
  scales.resize(static_cast<size_t>(rows * groups));
  biases.resize(static_cast<size_t>(rows * groups));
  int rb = row_nbytes(type, cols);
  uint8_t codes[32];
  std::vector<uint8_t> row_codes(static_cast<size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row = src + static_cast<size_t>(r) * static_cast<size_t>(rb);
    for (int g = 0; g < groups; ++g) {
      float scale = 0.0f;
      float bias = 0.0f;
      extract_exact_group(type, row, g * 32, codes, &scale, &bias);
      scales[static_cast<size_t>(r * groups + g)] = scale;
      biases[static_cast<size_t>(r * groups + g)] = bias;
      std::memcpy(row_codes.data() + g * 32, codes, 32);
    }
    pack_codes(
        row_codes.data(),
        cols,
        bits,
        packed.data() + static_cast<size_t>(r * packed_cols));
  }
}

mx::array copy_f16(const uint8_t* src, uint64_t n, const mx::Shape& shape) {
  std::vector<uint16_t> tmp(static_cast<size_t>(n));
  for (uint64_t i = 0; i < n; ++i) {
    tmp[static_cast<size_t>(i)] = load_f16(src + 2 * i);
  }
  return mx::array(tmp.begin(), shape, mx::float16);
}

mx::array copy_bf16(const uint8_t* src, uint64_t n, const mx::Shape& shape) {
  std::vector<uint16_t> tmp(static_cast<size_t>(n));
  for (uint64_t i = 0; i < n; ++i) {
    std::memcpy(&tmp[static_cast<size_t>(i)], src + 2 * i, 2);
  }
  return mx::array(tmp.begin(), shape, mx::bfloat16);
}

mx::array copy_f32(const uint8_t* src, uint64_t n, const mx::Shape& shape) {
  std::vector<float> tmp(static_cast<size_t>(n));
  std::memcpy(tmp.data(), src, tmp.size() * 4);
  return mx::array(tmp.begin(), shape, mx::float32);
}

void dequant_requant_tensor(
    uint32_t type,
    const uint8_t* src,
    uint64_t n,
    std::vector<float>& tmp) {
  tmp.resize(static_cast<size_t>(n));
  if (type == kQ2_K) {
    dequant_q2_k(src, tmp.data(), n);
  } else if (type == kQ3_K) {
    dequant_q3_k(src, tmp.data(), n);
  } else if (type == kQ6_K) {
    dequant_q6_k(src, tmp.data(), n);
  } else {
    fail("Internal error: not a re-quantized GGUF type");
  }
}

std::string weight_prefix(const std::string& name) {
  constexpr const char* kWeight = ".weight";
  if (name.size() >= 7 && name.compare(name.size() - 7, 7, kWeight) == 0) {
    return name.substr(0, name.size() - 7);
  }
  return name;
}

mx::array permute_rows(const mx::array& w, int n_head) {
  // Inverse of llama.cpp's HF->GGUF permute:
  //   reshape(n_head, 2, head_dim/2, ...).swapaxes(1, 2)
  if (w.ndim() < 1) {
    return w;
  }
  int rows = w.shape(0);
  if (n_head <= 0 || rows % n_head != 0) {
    fail("Cannot undo GGUF RoPE permutation: row count does not match heads");
  }
  int head_dim = rows / n_head;
  if (head_dim % 2 != 0) {
    fail("Cannot undo GGUF RoPE permutation: head_dim is odd");
  }
  mx::Shape rest;
  rest.push_back(n_head);
  rest.push_back(head_dim / 2);
  rest.push_back(2);
  for (int i = 1; i < w.ndim(); ++i) {
    rest.push_back(w.shape(i));
  }
  mx::array r = mx::reshape(w, rest);
  r = mx::swapaxes(r, 1, 2);
  return mx::reshape(r, w.shape());
}

void undo_llama_qk_permute(
    std::unordered_map<std::string, mx::array>& weights,
    const LlamaConfig& cfg) {
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    std::string lp = "model.layers." + std::to_string(i) + ".self_attn.";
    auto undo = [&](const std::string& path, int heads) {
      auto it = weights.find(path + ".weight");
      if (it == weights.end()) {
        fail("Missing language-model weight: " + path + ".weight");
      }
      it->second = permute_rows(it->second, heads);
      auto sit = weights.find(path + ".scales");
      if (sit != weights.end()) {
        sit->second = permute_rows(sit->second, heads);
      }
      auto bit = weights.find(path + ".biases");
      if (bit != weights.end()) {
        bit->second = permute_rows(bit->second, heads);
      }
      auto bias = weights.find(path + ".bias");
      if (bias != weights.end()) {
        bias->second = permute_rows(bias->second, heads);
      }
    };
    undo(lp + "q_proj", cfg.num_attention_heads);
    undo(lp + "k_proj", cfg.num_key_value_heads);
  }
}

std::string map_name(const std::string& name) {
  if (name == "token_embd.weight" || name == "token_embd.scales" ||
      name == "token_embd.biases") {
    return "model.embed_tokens" + name.substr(std::string("token_embd").size());
  }
  if (name == "output_norm.weight") {
    return "model.norm.weight";
  }
  if (name.rfind("output.", 0) == 0) {
    return "lm_head" + name.substr(std::string("output").size());
  }
  if (name == "rope_freqs.weight") {
    return name;
  }
  if (name.rfind("blk.", 0) != 0) {
    return name;
  }
  size_t dot = name.find('.', 4);
  if (dot == std::string::npos) {
    return name;
  }
  std::string idx = name.substr(4, dot - 4);
  std::string rest = name.substr(dot + 1);
  std::string mapped = rest;
  auto replace_prefix = [&](const char* from, const char* to) {
    std::string f(from);
    if (mapped.rfind(f, 0) == 0) {
      mapped = std::string(to) + mapped.substr(f.size());
      return true;
    }
    return false;
  };
  // Longer prefixes first: attn_q_norm starts with attn_q.
  replace_prefix("attn_norm.", "input_layernorm.") ||
      replace_prefix("ffn_norm.", "post_attention_layernorm.") ||
      replace_prefix("attn_q_norm.", "self_attn.q_norm.") ||
      replace_prefix("attn_k_norm.", "self_attn.k_norm.") ||
      replace_prefix("attn_q.", "self_attn.q_proj.") ||
      replace_prefix("attn_k.", "self_attn.k_proj.") ||
      replace_prefix("attn_v.", "self_attn.v_proj.") ||
      replace_prefix("attn_output.", "self_attn.o_proj.") ||
      replace_prefix("ffn_gate_inp.", "mlp.gate.") ||
      replace_prefix("ffn_gate_exps.", "mlp.switch_mlp.gate_proj.") ||
      replace_prefix("ffn_up_exps.", "mlp.switch_mlp.up_proj.") ||
      replace_prefix("ffn_down_exps.", "mlp.switch_mlp.down_proj.") ||
      replace_prefix("ffn_gate.", "mlp.gate_proj.") ||
      replace_prefix("ffn_down.", "mlp.down_proj.") ||
      replace_prefix("ffn_up.", "mlp.up_proj.");
  return "model.layers." + idx + "." + mapped;
}

} // namespace

int gguf_meta_int(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key,
    int fallback,
    bool required) {
  auto it = meta.find(key);
  if (it == meta.end()) {
    if (required) {
      fail("GGUF metadata missing " + key);
    }
    return fallback;
  }
  const auto* arr = std::get_if<mx::array>(&it->second);
  if (!arr) {
    fail("GGUF metadata " + key + " is not a number");
  }
  mx::array v = mx::astype(*arr, mx::int32);
  mx::eval(v);
  return v.item<int>();
}

float gguf_meta_float(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key,
    float fallback) {
  auto it = meta.find(key);
  if (it == meta.end()) {
    return fallback;
  }
  const auto* arr = std::get_if<mx::array>(&it->second);
  if (!arr) {
    fail("GGUF metadata " + key + " is not a number");
  }
  mx::array v = mx::astype(*arr, mx::float32);
  mx::eval(v);
  return v.item<float>();
}

bool gguf_meta_bool(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key,
    bool fallback) {
  auto it = meta.find(key);
  if (it == meta.end()) {
    return fallback;
  }
  const auto* arr = std::get_if<mx::array>(&it->second);
  if (!arr) {
    return fallback;
  }
  mx::array v = mx::astype(*arr, mx::bool_);
  mx::eval(v);
  return v.item<bool>();
}

std::string gguf_meta_string(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key) {
  auto it = meta.find(key);
  if (it == meta.end()) {
    return "";
  }
  const auto* s = std::get_if<std::string>(&it->second);
  if (!s) {
    fail("GGUF metadata " + key + " is not a string");
  }
  return *s;
}

const std::vector<std::string>* gguf_meta_strings(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key) {
  auto it = meta.find(key);
  if (it == meta.end()) {
    return nullptr;
  }
  return std::get_if<std::vector<std::string>>(&it->second);
}

std::vector<int> gguf_meta_ints(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key) {
  std::vector<int> out;
  auto it = meta.find(key);
  if (it == meta.end()) {
    return out;
  }
  const auto* arr = std::get_if<mx::array>(&it->second);
  if (!arr) {
    return out;
  }
  mx::array v = mx::astype(*arr, mx::int32);
  mx::eval(v);
  const int* p = v.data<int>();
  out.assign(p, p + v.size());
  return out;
}

std::vector<float> gguf_meta_floats(
    const std::unordered_map<std::string, mx::GGUFMetaData>& meta,
    const std::string& key) {
  std::vector<float> out;
  auto it = meta.find(key);
  if (it == meta.end()) {
    return out;
  }
  const auto* arr = std::get_if<mx::array>(&it->second);
  if (!arr) {
    return out;
  }
  mx::array v = mx::astype(*arr, mx::float32);
  mx::eval(v);
  const float* p = v.data<float>();
  out.assign(p, p + v.size());
  return out;
}

GgufFileInfo read_gguf_info(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    fail("Failed to open GGUF file: " + path);
  }
  struct stat st{};
  if (fstat(fd, &st) != 0) {
    ::close(fd);
    fail("Failed to stat GGUF file: " + path);
  }
  void* mem = mmap(
      nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mem == MAP_FAILED) {
    fail("Failed to map GGUF file: " + path);
  }
  Cursor c;
  c.p = static_cast<const uint8_t*>(mem);
  c.end = c.p + st.st_size;
  GgufFileInfo info;
  try {
    uint32_t magic = c.read<uint32_t>();
    if (magic != 0x46554747) {
      fail("Not a GGUF file: " + path);
    }
    uint32_t version = c.read<uint32_t>();
    if (version < 2 || version > 3) {
      fail("Unsupported GGUF version");
    }
    uint64_t n_tensors = c.read<uint64_t>();
    uint64_t n_kv = c.read<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key = c.read_str();
      uint32_t type = c.read<uint32_t>();
      info.meta.emplace(key, read_value(c, type));
      if (key == "general.alignment") {
        const auto* arr = std::get_if<mx::array>(&info.meta[key]);
        if (arr) {
          mx::array v = mx::astype(*arr, mx::uint32);
          mx::eval(v);
          info.alignment = v.item<uint32_t>();
        }
      }
    }
    info.tensors.resize(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensorInfo& t = info.tensors[static_cast<size_t>(i)];
      t.name = c.read_str();
      uint32_t nd = c.read<uint32_t>();
      t.dims.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) {
        t.dims[d] = c.read<uint64_t>();
      }
      t.type = c.read<uint32_t>();
      t.offset = c.read<uint64_t>();
    }
    uint64_t off =
        static_cast<uint64_t>(c.p - static_cast<const uint8_t*>(mem));
    uint64_t align = info.alignment ? info.alignment : 32;
    info.data_offset = (off + align - 1) / align * align;
  } catch (...) {
    munmap(mem, static_cast<size_t>(st.st_size));
    throw;
  }
  munmap(mem, static_cast<size_t>(st.st_size));
  return info;
}

bool gguf_example_supported(const GgufFileInfo& info, std::string* why) {
  for (const auto& t : info.tensors) {
    if (!example_gguf_reads(t.type)) {
      if (why) {
        *why = std::string("GGUF tensor '") + t.name +
            "' has unsupported type " + type_name(t.type) + " (" +
            std::to_string(t.type) + ")";
      }
      return false;
    }
  }
  return true;
}

std::unordered_map<std::string, mx::array> load_gguf_weights(
    const std::string& path,
    const GgufFileInfo& info) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    fail("Failed to open GGUF file: " + path);
  }
  struct stat st{};
  if (fstat(fd, &st) != 0) {
    ::close(fd);
    fail("Failed to stat GGUF file: " + path);
  }
  void* mem = mmap(
      nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mem == MAP_FAILED) {
    fail("Failed to map GGUF file: " + path);
  }
  const uint8_t* base = static_cast<const uint8_t*>(mem);
  std::unordered_map<std::string, mx::array> out;
  bool requant = false;
  try {
    for (const auto& t : info.tensors) {
      uint64_t n = num_weights(t.dims);
      uint64_t nbytes = tensor_nbytes(t.type, n);
      uint64_t start = info.data_offset + t.offset;
      if (start + nbytes > static_cast<uint64_t>(st.st_size)) {
        fail("Truncated GGUF tensor: " + t.name);
      }
      const uint8_t* src = base + start;
      mx::Shape shape = mlx_shape(t.dims);
      if (t.type == kF32) {
        mx::array a = copy_f32(src, n, shape);
        mx::eval(a);
        out.emplace(t.name, std::move(a));
        continue;
      }
      if (t.type == kF16) {
        mx::array a = copy_f16(src, n, shape);
        mx::eval(a);
        out.emplace(t.name, std::move(a));
        continue;
      }
      if (t.type == kBF16) {
        mx::array a = copy_bf16(src, n, shape);
        mx::eval(a);
        out.emplace(t.name, std::move(a));
        continue;
      }
      if (t.type == 24 || t.type == 25 || t.type == 26) {
        fail(
            "Integer GGUF tensor '" + t.name +
            "' is not a language-model weight");
      }
      if (shape.size() < 2) {
        fail("Quantized GGUF tensor '" + t.name + "' is not a matrix");
      }
      int cols = shape.back();
      int rows = 1;
      for (int i = 0; i < static_cast<int>(shape.size()) - 1; ++i) {
        rows *= shape[i];
      }
      std::string prefix = weight_prefix(t.name);
      if (is_exact_quant(t.type)) {
        std::vector<uint32_t> packed;
        std::vector<float> scales;
        std::vector<float> biases;
        pack_exact_tensor(t.type, src, rows, cols, packed, scales, biases);
        mx::Shape wshape = shape;
        wshape.back() = cols * exact_bits(t.type) / 32;
        mx::Shape sshape = shape;
        sshape.back() = cols / 32;
        mx::array w(packed.begin(), wshape, mx::uint32);
        mx::array s(scales.begin(), sshape, mx::float32);
        mx::array b(biases.begin(), sshape, mx::float32);
        mx::eval({w, s, b});
        out.emplace(t.name, std::move(w));
        out.emplace(prefix + ".scales", std::move(s));
        out.emplace(prefix + ".biases", std::move(b));
        continue;
      }
      if (is_requant(t.type)) {
        std::vector<float> tmp;
        dequant_requant_tensor(t.type, src, n, tmp);
        mx::array dense(tmp.begin(), shape, mx::float32);
        tmp.clear();
        tmp.shrink_to_fit();
        int bits = requant_bits(t.type);
        auto q = mx::quantize(dense, 32, bits, "affine");
        mx::eval(q);
        out.emplace(t.name, q[0]);
        out.emplace(prefix + ".scales", q[1]);
        if (q.size() > 2) {
          out.emplace(prefix + ".biases", q[2]);
        }
        requant = true;
        continue;
      }
      fail(
          std::string("Unsupported GGUF tensor type ") + type_name(t.type) +
          " in " + t.name);
    }
  } catch (...) {
    munmap(mem, static_cast<size_t>(st.st_size));
    throw;
  }
  munmap(mem, static_cast<size_t>(st.st_size));
  if (requant) {
    std::cerr
        << "GGUF Q2_K, Q3_K and Q6_K tensors were re-quantized to MLX affine "
           "group size 32 because those types use a scale every 16 weights.\n";
  }
  return out;
}

void prepare_gguf_llama_weights(
    LlamaConfig& cfg,
    const std::string& arch,
    const GgufFileInfo& info,
    std::unordered_map<std::string, mx::array>& weights,
    std::optional<mx::array>& rope_freqs) {
  std::unordered_map<std::string, uint32_t> types;
  for (const auto& t : info.tensors) {
    types[t.name] = t.type;
  }

  std::unordered_map<std::string, mx::array> mapped;
  for (auto& [name, arr] : weights) {
    if (name == "rope_freqs.weight" || name == "rope_freqs") {
      rope_freqs = mx::astype(arr, mx::float32);
      continue;
    }
    std::string key = map_name(name);
    mapped.emplace(key, std::move(arr));
  }
  weights.swap(mapped);

  cfg.default_quant.group_size = 32;
  cfg.default_quant.bits = 8;
  cfg.default_quant.mode = "affine";
  cfg.default_quant.enabled = false;
  cfg.quant_overrides.clear();

  auto set_quant = [&](const std::string& weight_key, int bits) {
    if (weight_key.size() < 7 ||
        weight_key.compare(weight_key.size() - 7, 7, ".weight") != 0) {
      return;
    }
    Quantization q;
    q.group_size = 32;
    q.bits = bits;
    q.mode = "affine";
    q.enabled = true;
    cfg.quant_overrides[weight_key.substr(0, weight_key.size() - 7)] = q;
  };

  for (const auto& t : info.tensors) {
    std::string key = map_name(t.name);
    if (key.size() < 7 || key.compare(key.size() - 7, 7, ".weight") != 0) {
      continue;
    }
    std::string prefix = key.substr(0, key.size() - 7);
    if (weights.find(prefix + ".scales") == weights.end()) {
      continue;
    }
    int bits = exact_bits(t.type);
    if (bits == 0) {
      bits = requant_bits(t.type);
    }
    if (bits == 0) {
      continue;
    }
    set_quant(key, bits);
  }

  if (arch == "llama" || arch == "mistral") {
    undo_llama_qk_permute(weights, cfg);
  }

  if (rope_freqs.has_value()) {
    // llama.cpp stores frequency factors. mlx_lm's RoPE periods are
    // theta^(2i/d); the factors stretch those periods.
    mx::array factors = mx::reshape(*rope_freqs, {-1});
    int n = factors.shape(0);
    std::vector<float> freqs(static_cast<size_t>(n));
    mx::array f32 = mx::astype(factors, mx::float32);
    mx::eval(f32);
    const float* fp = f32.data<float>();
    for (int i = 0; i < n; ++i) {
      float period = std::pow(
          cfg.rope_theta, (2.0f * i) / static_cast<float>(cfg.head_dim));
      freqs[static_cast<size_t>(i)] = period * fp[i];
    }
    rope_freqs = mx::array(freqs.begin(), {n}, mx::float32);
  }
}

} // namespace chat
