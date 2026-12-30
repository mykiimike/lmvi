# lmvi 1.0

lmvi runs a language model locally and shows, in a 3D window, which of its neurons activate as it writes each token. Each layer of the model is a plane, and each point is a neuron, or a small group of neurons on mixture-of-experts models.

It is written in C++ and Objective-C++ on top of [MLX](https://github.com/ml-explore/mlx), and reads the activations directly from the running model.

A walk through the window, with Llama, Qwen, Mistral and a mixture of experts, is in [Watching Language Models Think in 3D](https://michael.vergoz.ch/posts/watching-language-models-think-in-3d).

![Qwen3.5 2B while it writes an answer. Each plane is a layer, and each point is a neuron.](docs/generating.png)

## Requirements

- An Apple silicon Mac
- Xcode with the Metal toolchain
- CMake and Rust (`cargo`)
- MLX 0.33 or later (`brew install mlx cmake`)

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target chat

hf download mlx-community/Qwen3.5-2B-MLX-8bit
./build/chat --visualize --model mlx-community/Qwen3.5-2B-MLX-8bit
```

If MLX is installed outside Homebrew, pass its prefix with `-DMLX_ROOT=...`.

`--model` accepts a Hugging Face repo id already in the local cache, a local directory, or a `.gguf` file. The format is detected automatically. The binary is still named `chat`.

## Using the window

| Action | Control |
|---|---|
| Orbit, zoom, pan | Drag, scroll, right-drag or Shift-drag |
| Focus a layer | Click the plane or its label |
| Back to all layers | `Escape` or `Back to all layers` |
| Reset the camera | `R` or `Reset view` |
| Auto-rotation | `A`, speed set by the `speed` slider |
| Fade-out time | `fade-out` slider |
| Send a message | Type in the chat panel, then `Enter` or `Send` |
| Stop an answer | `Stop` |
| Reasoning mode | `Think` (models whose template supports it) |
| New conversation | `New chat` |

Closing the window quits lmvi. With the window open, the terminal only shows loading messages, warnings, and errors.

Without `--visualize`, lmvi runs as a terminal chat. `q` quits, `r` resets the conversation, `h` lists the commands.

## What the display shows

lmvi records the MLP activations of each layer: the hidden vector just before the MLP output projection, `h = silu(W_gate · x) * (W_up · x)`. Each element of `h` is one neuron.

- Each layer is scaled by its own RMS and stored on 8 bits.
- A neuron lights up when its activation is strong, whatever the sign, then fades over the `fade-out` time.
- The colour also reflects how often the neuron was active over roughly the last 200 tokens. The most active 0.5% of neurons across the model reach white.

On a mixture-of-experts model, each expert is a block of 64 points, and each point is the strongest of 8 neighbouring neurons. Experts not selected for the current token stay dark. The last block is the shared expert.

Hovering a point shows its layer, index, value, and heat.

## Models

| Model | Layers | Points per layer |
|---|---:|---:|
| `mlx-community/Qwen3.5-2B-MLX-8bit` | 24 | 6,144 |
| `mlx-community/Qwen3.5-4B-MLX-8bit` | 32 | 9,216 |
| `mlx-community/Qwen3.5-27B-8bit` | 64 | 17,408 |
| `mlx-community/Llama-3.2-1B-Instruct-4bit` | 16 | 8,192 |
| `mlx-community/Mistral-7B-Instruct-v0.3-4bit` | 32 | 14,336 |
| `mlx-community/Qwen3.5-35B-A3B-4bit` (MoE) | 40 | 16,448 |
| `mlx-community/Qwen4-35B-A3B-4bit-text` (MoE) | 40 | 16,448 |

The 2B is the easiest to read, since single neurons stand out. The MoE models show whole experts switching on and off.

Supported families: Qwen3.5, Qwen3.5 MoE, Qwen3 MoE, Qwen4 MoE, Llama, Mistral, Qwen2, and Qwen3, as MLX weights or GGUF files. Other mixture-of-experts families are refused with a message.

### Speed

M1 Ultra, greedy decoding, 300 generated tokens:

| Model | Window closed | Window open |
|---|---:|---:|
| Llama 3.2 1B | 349 tokens/s | 318 tokens/s |
| Qwen3.5 2B | 180 tokens/s | 170 tokens/s |
| Qwen3.5 4B | 96 tokens/s | 89 tokens/s |
| Mistral 7B | 86 tokens/s | 79 tokens/s |
| Qwen3.5 27B | 19 tokens/s | 18 tokens/s |
| Qwen3.5 35B MoE | 91 tokens/s | 64 tokens/s |
| Qwen4 35B MoE | 45 tokens/s | 36 tokens/s |

## Limits of the display

- Only the MLP activations are shown. Attention, recurrent states, and the residual stream are not.
- A strong activation does not mean the neuron matters for the answer: its output weights also count.
- The position of a point follows its index in the weights. Neighbouring points are not related.
- Each layer has its own scale, so brightness cannot be compared between layers.
- MoE layers look brighter than dense layers, because inactive experts lower the scale.
- Activations trail the displayed text by one token.
- `New chat` clears the conversation and keeps the colour history.
- The window supports at most 64 layers and 17,408 points per layer.

## Checks

With greedy decoding, the generated text was compared with other implementations:

- Qwen3.5 35B MoE, Qwen4 35B MoE, Llama 3.2 1B, and Mistral 7B: identical to `mlx_lm` on 4 prompts each, including one of more than 3,800 tokens. The Qwen4 reference is [mlx-lm pull request 2140](https://github.com/ml-explore/mlx-lm/pull/2140).
- GGUF: 17 of 21 answers identical to `llama.cpp`, ignoring a leading space.
- Qwen3 MoE: checked on small random models only.

## CUDA

A CUDA port is being investigated. MLX already runs on NVIDIA GPUs, but lmvi relies on Apple silicon sharing memory between the CPU and the GPU, and its window is written in Metal. On a discrete GPU, activations would have to be copied to the CPU at every token, or drawn directly from GPU memory.

## Documentation

Command-line options, supported formats, and internals are described in [REFERENCE.md](REFERENCE.md).

## License

lmvi is released under the [MIT License](LICENSE). Copyright © 2026 Michael Vergoz.

lmvi is a personal project built on MLX. It is not an official MLX or Apple project.

## Third-party software

lmvi uses the following projects. Each keeps its own license.

| Project | License | Used for |
|---|---|---|
| [MLX](https://github.com/ml-explore/mlx) | [MIT](https://github.com/ml-explore/mlx/blob/main/LICENSE) | Model runtime |
| [GLFW](https://github.com/glfw/glfw) | [zlib/libpng](https://github.com/glfw/glfw/blob/master/LICENSE.md) | Window and input |
| [Dear ImGui](https://github.com/ocornut/imgui) | [MIT](https://github.com/ocornut/imgui/blob/master/LICENSE.txt) | Chat panel |
| [nlohmann/json](https://github.com/nlohmann/json) | [MIT](https://github.com/nlohmann/json/blob/develop/LICENSE.MIT) | JSON |
| [minja](https://github.com/google/minja) | [MIT](https://github.com/google/minja/blob/main/LICENSE) | Chat templates |
| [tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp) | [Apache 2.0](https://github.com/mlc-ai/tokenizers-cpp/blob/main/LICENSE) | Tokenizer bindings |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) | [Apache 2.0](https://github.com/huggingface/tokenizers/blob/main/LICENSE) | Hugging Face tokenizers, via tokenizers-cpp |
| [SentencePiece](https://github.com/google/sentencepiece) | [Apache 2.0](https://github.com/google/sentencepiece/blob/master/LICENSE) | SentencePiece tokenizers, via tokenizers-cpp |
| [MessagePack for C++](https://github.com/msgpack/msgpack-c) | [Boost 1.0](https://github.com/msgpack/msgpack-c/blob/cpp_master/LICENSE_1_0.txt) | SentencePiece model files, via tokenizers-cpp |

SentencePiece also includes [darts-clone](https://github.com/s-yata/darts-clone) (BSD), [esaxx](https://github.com/hillbig/esaxx) (MIT), and a subset of [Protocol Buffers](https://github.com/protocolbuffers/protobuf) (BSD).
