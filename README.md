# Spec-inspector

A small desktop tool that checks your computer's hardware and recommends local
AI models to run in three tiers:

- **Recommended**: the best model that runs comfortably, with memory to spare.
- **Light**: a smaller, faster model for quick tasks or running next to other apps.
- **Stretch**: a stronger model that pushes the machine. It may or may not be pleasant to use.

Each pick comes with the runtime to use (Ollama, LM Studio or llama.cpp), a
ready-to-paste config, and step-by-step setup instructions for your OS.

Works on Windows, macOS and Linux with Python 3.10+ and no required dependencies.

![Screenshot](docs/screenshot.png)

## Run it

```
python -m spec_inspector                          # open the window
python -m spec_inspector --cli                    # print the report in the terminal
python -m spec_inspector --cli --use-case coding --ctx 16384 -o report.md
python -m spec_inspector --json                   # just the detected specs
```

Or install it: `pip install .` (add `.[accurate]` to include psutil), then run `spec-inspector`.

On Linux, the window needs Tkinter (`sudo apt install python3-tk` or your distro's
equivalent). Without it the tool prints the report instead.

In the window, choose a **use case** (general, coding, reasoning) and the
**context length** you want. The three tabs update instantly. **Copy config**
puts the Modelfile or settings on your clipboard, and **Save report…** writes
everything to a Markdown file.

## How it decides

1. **Detect** (`detect.py`): CPU and AVX support, RAM, free disk space, and every GPU with its VRAM.
   Apple Silicon GPUs are treated as sharing system RAM.

   | What | Windows | macOS | Linux |
   |---|---|---|---|
   | CPU / AVX | registry, `IsProcessorFeaturePresent` | `sysctl` | `/proc/cpuinfo` |
   | RAM | `GlobalMemoryStatusEx` | `sysctl`, `vm_stat` | `/proc/meminfo` |
   | NVIDIA | `nvidia-smi` | n/a | `nvidia-smi` |
   | Other GPUs | registry (real 64-bit VRAM), WMI fallback | `system_profiler` | sysfs, `rocm-smi`, `lspci` |

2. **Budget** (`recommend.py`): usable GPU memory is VRAM minus about 0.8 GB, or about 2/3 to 3/4 of RAM on a Mac.
   System RAM for CPU layers is 80% of RAM minus 3 GB.
3. **Estimate** each catalog model: memory = file size + KV cache for the context + 0.6 GB.
   Speed = memory bandwidth ÷ bytes read per token × 0.55. Generating text is limited by memory
   bandwidth, so this is usually within about 2× of real speed. Mixture-of-experts models only count their active weights.
4. **Pick tiers**:
   - Recommended is the highest-quality model that fits fully on one device with at least 15% headroom and 8+ tokens/s (6+ on CPU-only).
   - Light is the best model at most about half that size and at least 1.4× faster.
   - Stretch is the best model that beats Recommended on quality and still loads (partial GPU offload or a raised Mac memory limit is allowed) at 1.5+ tokens/s.
5. **Guide** (`guides.py`): this picks the runtime and writes the config and setup steps. Ollama is the default.
   LM Studio (Vulkan) is used for AMD on Windows and for Intel GPUs. llama.cpp is offered when a model is split between GPU and CPU.

## Updating the model list

`spec_inspector/catalog.json` holds the models. Each entry has the Ollama tag, download size,
layer count, KV-cache size per 1k tokens, and rough 0–100 quality scores per use case.
The scores are the main thing to adjust as new models come out. Copy an entry to add a model.

## Tests

```
python -m unittest discover -s tests
```

The macOS, Windows and NVIDIA detection tests run against sample tool output, so they pass on any machine.
