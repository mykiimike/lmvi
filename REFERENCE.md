# lmvi 1.0 reference

Command-line options, model loading, supported formats, window behaviour, and internals. For installation and a first run, see [README.md](README.md).

lmvi links against an installed MLX C++ library (0.33 or later) and does not need the MLX source tree.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target chat
```

CMake looks for MLX in `MLX_ROOT` (option or environment variable), `$HOME/.local/opt/mlx`, Homebrew, and `/usr/local`. On macOS with a Metal build of MLX, the window is built and `mlx.metallib` is copied next to `chat`. With a CPU-only MLX, the chat builds without the window.

Dependencies fetched at configure time: GLFW 3.4, Dear ImGui v1.91.8, nlohmann/json 3.11.3, google/minja (`021c2293c187789ef13d56c6cfd89c9b134fd80f`), and tokenizers-cpp (`c586c52f93f7b060753bd2388eb96a105cb7374d`), which needs `cargo`.

## Command line

```
chat --model <model> [options]
```

| Option | Default | Description |
|---|---|---|
| `--model` | required | Repo id, directory, or `.gguf` file. See [Finding the model](#finding-the-model). |
| `--visualize` | off | Open the 3D window. |
| `--prompt TEXT` | none | Answer one message and exit. |
| `--max-tokens N` | `0` | Maximum length of an answer. `0` means until the end-of-turn token or the context length. |
| `--temp T` | `0` | Sampling temperature. `0` is greedy. |
| `--top-p P` | `1` | Nucleus sampling threshold. |
| `--seed S` | none | Random seed for sampling. |
| `--system-prompt TEXT` | none | System message. Refused if the template has no system role. |
| `--think` | off | Enable reasoning when the template has an `enable_thinking` switch. Otherwise a warning is printed and the option is ignored. |
| `--fade SECONDS` | `1.5` | Time for a point to go dark, from 0 to 30. |
| `--rotate-speed DEG` | `10` | Auto-rotation speed, from 0 to 90. A value above 0 turns auto-rotation on at startup. |

In terminal mode, `q` quits, `r` resets the conversation, and `h` lists these commands.

With `--visualize`, the terminal shows only loading messages, warnings, errors, and the number of frames the window dropped. Closing the window quits lmvi and stops the answer in progress.

## Finding the model

`--model` is resolved in this order:

1. A path to a `.gguf` file.
2. A path to a directory.
3. A Hugging Face repo id in the local cache: `HF_HUB_CACHE`, otherwise `$HF_HOME/hub`, otherwise `~/.cache/huggingface/hub`.

A directory with `config.json` or `.safetensors` files is loaded as safetensors. A directory with only `.gguf` files uses that file if there is exactly one. `mmproj` files are ignored.

When a repo or directory holds several GGUF files, lmvi lists them and stops. Add `:name` to choose one, either the file name or its quantisation tag:

```bash
./build/chat --model Qwen/Qwen2.5-0.5B-Instruct-GGUF:q8_0
./build/chat --model bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M
```

An exact tag match wins over a partial name match. Split GGUF files (`*-00001-of-00002.gguf`) are refused: merge them into one file first. A local directory whose name contains `:` is opened as a path.

The family is read from `model_type` in `config.json`, or from `general.architecture` in a GGUF file. An unknown family stops with an error that names it and lists the supported ones.

## Families and formats

| Family | `model_type` | GGUF architecture |
|---|---|---|
| Qwen3.5 | `qwen3_5` | |
| Qwen3.5 MoE | `qwen3_5_moe` | |
| Qwen3 MoE | `qwen3_moe` | `qwen3moe` |
| Qwen4 MoE | `qwen4_moe` | |
| Llama, Mistral, Qwen2, Qwen3 | `llama`, `mistral`, `qwen2`, `qwen3` | `llama`, `mistral`, `qwen2`, `qwen3` |

Other mixture-of-experts families, such as Mixtral, Qwen2 MoE, and DeepSeek, stop with a "not supported yet" error. The same applies to a GGUF `llama` file with experts.

### Safetensors

Weights can be bf16, f16, f32, or quantised by MLX. The quantisation is read from `quantization` or `quantization_config`: affine with the stored bits and group size, or `mxfp4`, `mxfp8`, `nvfp4`. Per-layer overrides are honoured, including the MoE router and the shared-expert gate. When a quantised tensor has no override, its bit width is recovered from the packed shapes, as `mlx_lm` does.

A `quant_method` other than MLX, such as `gptq` or `awq`, is refused with a suggestion to convert the model. A tokenizer whose ids exceed the model's vocabulary is refused as well.

### GGUF

Tensors are converted one at a time.

| GGUF type | Conversion |
|---|---|
| `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K` | Exact: the integer codes are repacked into MLX affine format, group size 32, with the original scale and zero point. |
| `Q2_K` | Decoded, then requantised to 4 bits, group size 32. |
| `Q3_K`, `Q6_K` | Decoded, then requantised to 8 bits, group size 32. |
| `IQ*` | Refused. |

`Q2_K`, `Q3_K`, and `Q6_K` store one scale per 16 weights, while MLX affine kernels accept groups of 32, 64, or 128. A notice is printed when requantisation happens.

For `llama` files, the rows of `q_proj` and `k_proj` are put back in Hugging Face order. Llama 3 `rope_freqs.weight` is applied as RoPE periods.

### Tokenizers

Safetensors models use `tokenizer.json`, or `tokenizer.model` if the first is missing. GGUF tokenizers are rebuilt from `tokenizer.ggml.*`:

- GPT-2 BPE with the pre-tokenizer of the family: `llama-bpe`, `qwen2` (Qwen regex and NFC normalisation), or `default`.
- Llama SentencePiece rebuilt as BPE, following the `transformers` converter.
- `add_space_prefix` controls the leading space.

An unknown pre-tokenizer is refused. BOS is added once when the tokenizer asks for it. End-of-turn tokens include `eos_token_id`, `eot_token_id`, and `eom_token_id` when present.

### Chat templates

The template is taken from the first of: `chat_template.jinja`, `chat_template` in `tokenizer_config.json`, `tokenizer.chat_template` in the GGUF. Llama 3 templates that call `strftime_now` receive the local date. Without a template, lmvi stops with an error.

## Window

The window has the 3D scene on the left and the chat panel on the right, separated by a draggable splitter.

Each layer is a plane of points, stacked in depth, with its number drawn above it. On dense models, one point is one MLP neuron. On mixture-of-experts models, each expert is a block of 64 points, each point showing the strongest of a group of neighbouring neurons, and the shared expert is the last block. The header states the layout.

| Action | Control |
|---|---|
| Orbit | Drag |
| Zoom | Scroll |
| Pan | Right-drag or Shift-drag |
| Focus a layer | Click the plane or its label |
| Back to all layers | `Escape` or `Back to all layers` |
| Reset the camera | `R` or `Reset view` |
| Auto-rotation | `A` or the `auto-rotate` checkbox, speed from 0 to 90°/s |
| Fade-out | Slider, 0 to 30 s |
| Layer or point details | Hover |

Auto-rotation is off at startup unless `--rotate-speed` is above 0. Dragging pauses it. Focusing a layer turns it off, and going back restores the previous setting.

### Colours

The palette goes from dark blue to white, like a thermal camera.

- A point lights up with the strength of its activation, whatever the sign, then fades over the fade-out time.
- Its colour also depends on its average activity over roughly the last 200 tokens. The scale is set so that the most active 0.5% of points reach white.

Every token is counted, even though the window draws at most 30 frames per second. When idle, the window draws a few frames per second unless auto-rotation is on.

### Chat panel

Messages stream in as tokens arrive. The wheel scrolls the panel. Auto-scroll follows new text only while the panel is already at the bottom. `context: N tokens` is the size of the model cache.

`Enter` or `Send` sends the message, `Shift+Enter` adds a new line. During an answer, `Send` becomes `Stop`. A message typed during an answer is sent when the answer ends. `Think` applies from the next message and is disabled when the model has no thinking mode. `New chat` resets the conversation and keeps the colour history.

Messages typed in the terminal appear in the panel. Text typed in the window is always a chat message. `R`, `A`, and `Escape` are ignored while the input field has focus.

The fonts cover Latin with accents, Greek, Cyrillic, punctuation, arrows, maths symbols, and box drawing. Chinese, Japanese, Korean, and emoji are not displayed.

## Internals

### Capture

At each decode step, the MLP activations of the last position are reduced on the GPU for every layer:

```
int8(round(clip(x / (4 * rms), -1, 1) * 127))
```

`x` is every neuron on a dense layer, and the grouped expert activations on a mixture-of-experts layer.

Frames are written to POSIX shared memory, and the chat never waits for the window. If the window falls behind, frames are dropped, which affects the display only. Text and commands travel over a non-blocking socket.

### Conversation cache

The token cache is kept between turns.

- Qwen3.5, Qwen3.5 MoE, and Qwen4 MoE keep a recurrent state that cannot be truncated. New turns are appended, and earlier answers stay exactly as generated. Recomputing the same tokens from scratch can give slightly different values.
- The other families render the full conversation again. If the cache is no longer a prefix of that rendering, it is rebuilt.

### Qwen4

Only the text weights are loaded. Vision tensors and multi-token prediction heads are ignored. On full-attention layers, the indexer is unused while the context is within `indexer_budget` tokens. Beyond that, it keeps the best `indexer_budget / indexer_compress_ratio` blocks of tokens, plus the current partial block.

### Sliding-window attention

The window is applied when the config enables it. For Qwen2 and Qwen3, `sliding_window` is ignored unless `use_sliding_window` is true.

### Loop detection

The detector watches generated token ids and stops an answer that repeats itself:

| Repeated span | Exact copies | Copies where only numbers change |
|---|---|---|
| 1 to 8 tokens | 300 | never |
| 9 to 40 tokens | 40 | 500, from 12 tokens |
| 41 to 400 tokens | 8 | 500 |

The thresholds are high because code and data often repeat legitimately. When the detector fires, a notice is shown and the cache keeps the text up to the end of the first copy.

### Limits

- The window supports at most 64 layers and 17,408 points per layer.
- Multi-token prediction is not run.

## Code layout

All sources are in `src/`.

| Path | Content |
|---|---|
| `src/blocks/` | Computations shared by several families: `layers`, `attention`, `linear_attention`, `gated_delta`, `moe`. A block takes options, never a model name. |
| `src/models/` | One file per family: config, weight names, and assembly of the blocks. `llama` also covers Mistral, Qwen2, Qwen3, and Qwen3 MoE. `model` selects the family. |
| `src/models/qwen4/` | Qwen4, with its hyper-connections, n-gram block, and attention indexer. |
| `src/` | Chat loop, generation, token cache, tokenizers, chat templates, GGUF loading, capture, transport, and the window. |
