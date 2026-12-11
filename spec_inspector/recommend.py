"""Match the model catalog against detected hardware and pick three tiers.

The numbers here are estimates, not benchmarks:
- memory need = model file + KV cache for the chosen context + ~0.6 GB of buffers
- speed = memory bandwidth / bytes read per token, times an efficiency factor
  (token generation on consumer hardware is bandwidth-bound, so this is a
  reasonable first-order estimate, usually within ~2x of real numbers)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources

from .detect import GPU, SystemSpecs

USE_CASES = ("general", "coding", "reasoning")
EFFICIENCY = 0.55  # share of peak memory bandwidth real runtimes achieve
BUFFER_GB = 0.6  # compute buffers / runtime overhead

# Rough peak memory bandwidth in GB/s. Order matters: more specific patterns first.
_GPU_BANDWIDTH = [
    (r"5090", 1792), (r"5080", 960), (r"5070 ti", 896), (r"5070", 672), (r"5060 ti", 448), (r"5060", 448),
    (r"4090", 1008), (r"4080", 717), (r"4070 ti super", 672), (r"4070 ti", 504), (r"4070", 504),
    (r"4060 ti", 288), (r"4060", 272), (r"3090", 936), (r"3080", 760), (r"3070", 448),
    (r"3060 ti", 448), (r"3060", 360), (r"2080 ti", 616), (r"2080", 448), (r"2070", 448),
    (r"2060", 336), (r"1080 ti", 484), (r"1080", 320), (r"1070", 256), (r"1660", 192),
    (r"a6000", 768), (r"a100", 1555), (r"h100", 2000), (r"l40", 864), (r"a4000", 448),
    (r"9070", 640), (r"7900 xtx", 960), (r"7900 xt", 800), (r"7800 xt", 624), (r"7700 xt", 432),
    (r"7600", 288), (r"69[05]0", 512), (r"6800", 512), (r"6700", 384), (r"6600", 224),
    (r"arc a770", 560), (r"arc a750", 512), (r"arc b580", 456),
]
_APPLE_BANDWIDTH = [
    (r"m1 ultra", 800), (r"m1 max", 400), (r"m1 pro", 200), (r"m1", 68),
    (r"m2 ultra", 800), (r"m2 max", 400), (r"m2 pro", 200), (r"m2", 100),
    (r"m3 ultra", 819), (r"m3 max", 400), (r"m3 pro", 150), (r"m3", 100),
    (r"m4 max", 546), (r"m4 pro", 273), (r"m4", 120),
    (r"m5 max", 600), (r"m5 pro", 300), (r"m5", 150),
]
_CPU_BANDWIDTH = 50.0  # dual-channel DDR4/DDR5 desktop, conservative
_DEFAULT_DGPU_BANDWIDTH = 300.0


@dataclass
class Model:
    id: str
    name: str
    family: str
    ollama: str
    params_b: float
    active_b: float
    size_gb: float
    layers: int
    kv_mb_per_1k: float
    max_ctx: int
    scores: dict
    tags: list = field(default_factory=list)
    license: str = ""

    def score(self, use_case: str) -> float:
        return float(self.scores.get(use_case, self.scores.get("general", 0)))

    def memory_gb(self, ctx: int) -> float:
        ctx = min(ctx, self.max_ctx)
        return self.size_gb + self.kv_mb_per_1k * ctx / 1000 / 1024 + BUFFER_GB

    @property
    def active_gb(self) -> float:
        """Bytes of weights read per generated token (smaller for mixture-of-experts)."""
        return self.size_gb * self.active_b / self.params_b


@dataclass
class Hardware:
    """Memory budgets and bandwidths derived from SystemSpecs."""
    gpu: GPU | None
    gpu_budget_gb: float  # memory the GPU can use for a model
    ram_budget_gb: float  # extra system RAM usable for CPU layers
    gpu_bw: float
    cpu_bw: float
    unified: bool
    unified_ceiling_gb: float = 0.0  # Mac: usable after raising the GPU wired limit
    cpu_threads: int = 4

    @property
    def total_budget_gb(self) -> float:
        if self.unified:
            return self.gpu_budget_gb
        return self.gpu_budget_gb + self.ram_budget_gb


@dataclass
class Fit:
    model: Model
    memory_gb: float
    placement: str  # gpu | cpu | partial | mac_limit
    gpu_layers: int  # layers on the GPU (for llama.cpp -ngl / Ollama num_gpu)
    tokens_per_sec: float
    headroom: float  # fraction of the relevant budget left free (negative = over)
    warnings: list = field(default_factory=list)


@dataclass
class Recommendation:
    tier: str  # recommended | light | stretch
    fit: Fit | None
    why: str


def load_catalog(path: str | None = None) -> list[Model]:
    if path:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(resources.files("spec_inspector").joinpath("catalog.json").read_text("utf-8"))
    return [Model(**m) for m in data["models"]]


def _lookup(table, text: str) -> float | None:
    t = text.lower()
    for pat, bw in table:
        if re.search(pat, t):
            return float(bw)
    return None


def hardware_from_specs(specs: SystemSpecs) -> Hardware:
    ram = specs.ram_total_gb or 8.0
    threads = specs.cpu_physical_cores or specs.cpu_logical_cores or 4
    gpu = specs.best_gpu
    ram_budget = max(ram * 0.8 - 3.0, 1.0)  # leave room for the OS and apps

    if gpu and gpu.unified_memory:
        # macOS lets the GPU wire ~2/3 of RAM (<=36 GB) or ~3/4 (larger) by default.
        frac = 0.67 if ram <= 36 else 0.75
        bw = _lookup(_APPLE_BANDWIDTH, f"{specs.cpu_name} {gpu.name}") or 100.0
        return Hardware(gpu, ram * frac - 1.0, 0.0, bw, bw, True,
                        unified_ceiling_gb=ram - 6.0, cpu_threads=threads)

    if gpu and gpu.vram_gb and gpu.vram_gb >= 2 and gpu.compute_api:
        bw = _lookup(_GPU_BANDWIDTH, gpu.name) or _DEFAULT_DGPU_BANDWIDTH
        if "laptop" in gpu.name.lower() or "mobile" in gpu.name.lower():
            bw *= 0.7
        return Hardware(gpu, gpu.vram_gb - 0.8, ram_budget, bw, _CPU_BANDWIDTH, False, cpu_threads=threads)

    # CPU only (or an integrated GPU we can't size reliably).
    return Hardware(None, 0.0, ram_budget, 0.0, _CPU_BANDWIDTH, False, cpu_threads=threads)


def evaluate(model: Model, hw: Hardware, ctx: int, disk_free_gb: float | None = None) -> Fit | None:
    """How (and how fast) a model would run, or None if it can't fit at all."""
    need = model.memory_gb(ctx)
    active = model.active_gb
    warnings: list[str] = []

    if hw.unified:
        if need <= hw.gpu_budget_gb:
            placement, headroom = "gpu", 1 - need / hw.gpu_budget_gb
        elif need <= hw.unified_ceiling_gb:
            placement, headroom = "mac_limit", 1 - need / hw.unified_ceiling_gb
            warnings.append("Needs the macOS GPU memory limit raised; close other apps while it runs.")
        else:
            return None
        tps = EFFICIENCY * hw.gpu_bw / active
        layers = model.layers
    elif hw.gpu is not None:
        if need <= hw.gpu_budget_gb:
            placement, headroom, layers = "gpu", 1 - need / hw.gpu_budget_gb, model.layers
            tps = EFFICIENCY * hw.gpu_bw / active
        elif need <= hw.total_budget_gb:
            placement = "partial"
            # KV cache and buffers stay on the GPU; split the weights by layer.
            weights_on_gpu = max(hw.gpu_budget_gb - (need - model.size_gb), 0)
            gpu_frac = min(weights_on_gpu / model.size_gb, 1.0)
            layers = int(model.layers * gpu_frac)
            gpu_frac = layers / model.layers
            t = (gpu_frac * active) / (EFFICIENCY * hw.gpu_bw) + ((1 - gpu_frac) * active) / (EFFICIENCY * hw.cpu_bw)
            tps = 1 / t
            headroom = 1 - need / hw.total_budget_gb
            warnings.append(f"Only {layers}/{model.layers} layers fit in VRAM; the rest run on the CPU.")
        else:
            return None
    else:
        if need > hw.ram_budget_gb:
            return None
        placement, headroom, layers = "cpu", 1 - need / hw.ram_budget_gb, 0
        tps = EFFICIENCY * hw.cpu_bw / active

    if headroom < 0.1:
        warnings.append("Memory is tight; other apps may push it into swap.")
    if disk_free_gb is not None and disk_free_gb < model.size_gb + 2:
        warnings.append(f"Needs about {model.size_gb:.0f} GB of disk space; only {disk_free_gb:.0f} GB free.")
    return Fit(model, round(need, 1), placement, layers, round(tps, 1), round(headroom, 2), warnings)


def recommend(specs: SystemSpecs, use_case: str = "general", ctx: int = 8192,
              catalog: list[Model] | None = None) -> list[Recommendation]:
    catalog = catalog or load_catalog()
    hw = hardware_from_specs(specs)
    fits = [f for m in catalog if (f := evaluate(m, hw, ctx, specs.disk_free_gb))]
    if not fits:
        return [Recommendation(t, None, "Not enough memory for any model in the catalog.")
                for t in ("recommended", "light", "stretch")]

    def q(f: Fit) -> float:
        return f.model.score(use_case)

    # Recommended: best quality that runs fully on one device with headroom and usable speed.
    min_speed = 8.0 if hw.gpu else 6.0
    comfy = [f for f in fits if f.placement in ("gpu", "cpu") and f.headroom >= 0.15 and f.tokens_per_sec >= min_speed]
    if not comfy:  # weak machine: relax to anything that fits fully
        comfy = [f for f in fits if f.placement in ("gpu", "cpu")] or fits
    rec = max(comfy, key=lambda f: (q(f), f.tokens_per_sec))
    rec_why = (f"Best {use_case} quality that fits fully in "
               f"{'GPU memory' if rec.placement == 'gpu' else 'system RAM'} with room to spare, "
               f"at an estimated {rec.tokens_per_sec:.0f} tokens/s.")

    # Light: noticeably smaller and faster, still the best quality in that class.
    light_pool = [f for f in fits if f.model.id != rec.model.id and f.placement in ("gpu", "cpu")
                  and f.model.size_gb <= max(rec.model.size_gb * 0.55, 1.0)
                  and f.tokens_per_sec >= rec.tokens_per_sec * 1.4]
    if light_pool:
        light = max(light_pool, key=lambda f: (q(f), f.tokens_per_sec))
        light_why = (f"Uses about {light.memory_gb:.0f} GB and runs roughly "
                     f"{light.tokens_per_sec / rec.tokens_per_sec:.1f}x faster than the recommended pick; "
                     "good for quick tasks or running next to other apps.")
    else:
        others = [f for f in fits if f.model.id != rec.model.id]
        light = min(others, key=lambda f: f.model.size_gb) if others else None
        light_why = "The smallest model in the catalog; this machine has little room below the recommended pick."

    # Stretch: higher quality than recommended that still loads, ideally at >= 3 tokens/s.
    better = [f for f in fits if q(f) > q(rec) and f.model.id != rec.model.id and f.tokens_per_sec >= 1.5]
    usable = [f for f in better if f.tokens_per_sec >= 3] or better
    if usable:
        stretch = max(usable, key=lambda f: (q(f), f.tokens_per_sec))
        how = {"gpu": "fits in GPU memory but with little headroom",
               "partial": "only fits by splitting it between GPU and CPU",
               "mac_limit": "only fits after raising the macOS GPU memory limit",
               "cpu": "fits in RAM but is slow on the CPU"}[stretch.placement]
        stretch_why = (f"Higher quality than the recommended pick, but it {how}. Expect about "
                       f"{stretch.tokens_per_sec:.0f} tokens/s{' or less' if stretch.placement != 'gpu' else ''}; "
                       "it may or may not be pleasant to use.")
    else:
        stretch = None
        stretch_why = "Nothing in the catalog is better than the recommended pick and still fits on this machine."

    return [Recommendation("recommended", rec, rec_why),
            Recommendation("light", light, light_why if light else "No smaller model fits."),
            Recommendation("stretch", stretch, stretch_why)]
