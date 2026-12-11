"""Turn recommendations into tool suggestions, configs and step-by-step setup guides."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .detect import SystemSpecs
from .recommend import Fit, Hardware, Recommendation, hardware_from_specs

TIER_TITLES = {
    "recommended": "Recommended",
    "light": "Light",
    "stretch": "Stretch (may or may not work well)",
}


@dataclass
class Guide:
    tier: str
    title: str
    model_line: str
    why: str
    runtime: str
    alternatives: list[str]
    extra_tools: list[str]
    config_title: str
    config: str
    steps: list[str]
    warnings: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        out = [f"## {self.title}: {self.model_line}", "", self.why, ""]
        if self.warnings:
            out += [f"> ⚠️ {w}" for w in self.warnings] + [""]
        out += [f"**Run it with:** {self.runtime}"]
        if self.alternatives:
            out += ["", "**Alternatives:** " + "; ".join(self.alternatives)]
        if self.extra_tools:
            out += ["", "**Useful extras:** " + "; ".join(self.extra_tools)]
        out += ["", "### Setup", ""]
        out += [f"{i}. {s}" for i, s in enumerate(self.steps, 1)]
        out += ["", f"### {self.config_title}", "", "```", self.config.rstrip(), "```", ""]
        return "\n".join(out)

    def text(self) -> str:
        """Plain-text version for the UI."""
        md = self.markdown()
        for a, b in (("### ", ""), ("## ", ""), ("**", ""), ("```\n", ""), ("```", ""), ("> ⚠️ ", "! ")):
            md = md.replace(a, b)
        return md


# --------------------------------------------------------------------------- runtime choice

def _runtime(specs: SystemSpecs, hw: Hardware, fit: Fit) -> tuple[str, list[str]]:
    gpu = hw.gpu
    os_name = specs.os_name
    vendor = gpu.vendor if gpu else None
    alts: list[str] = []

    if vendor in ("intel",) or (vendor == "amd" and os_name == "Windows"):
        primary = "LM Studio (Vulkan backend works on most AMD and Intel GPUs)"
        alts.append("Ollama (AMD on Windows only works for some Radeon cards; it falls back to CPU otherwise)")
    else:
        primary = "Ollama"
        if os_name == "macOS" and hw.unified:
            alts.append("LM Studio with an MLX build of the model (often a bit faster on Apple Silicon)")
        else:
            alts.append("LM Studio (the same models in a desktop app, no terminal needed)")
    if fit.placement == "partial":
        alts.append("llama.cpp (llama-server) for exact control over how many layers go on the GPU")
    return primary, alts


def _extra_tools(use_case: str) -> list[str]:
    tools = ["Open WebUI for a ChatGPT-style browser interface on top of Ollama (pip install open-webui, then open-webui serve)"]
    if use_case == "coding":
        tools.insert(0, "Continue (VS Code / JetBrains extension) pointed at Ollama for in-editor chat and autocomplete")
    return tools


# --------------------------------------------------------------------------- steps

def _install_steps(specs: SystemSpecs, hw: Hardware, runtime: str) -> list[str]:
    os_name = specs.os_name
    steps = []
    gpu = hw.gpu
    if gpu and gpu.vendor == "nvidia":
        steps.append("Make sure a recent NVIDIA driver is installed. Running `nvidia-smi` in a terminal should list your GPU.")
    elif gpu and gpu.vendor == "amd" and os_name == "Linux":
        steps.append("AMD on Linux: Ollama's installer adds ROCm support automatically. Check that your card is on Ollama's supported-GPU list.")
    if runtime.startswith("LM Studio"):
        steps.append("Download and install LM Studio from https://lmstudio.ai.")
        return steps
    if os_name == "Windows":
        steps.append("Install Ollama: download it from https://ollama.com/download, or run `winget install Ollama.Ollama`.")
    elif os_name == "macOS":
        steps.append("Install Ollama: download the app from https://ollama.com/download, or run `brew install ollama`.")
    else:
        steps.append("Install Ollama: `curl -fsSL https://ollama.com/install.sh | sh`")
    return steps


def _ollama_modelfile(fit: Fit, ctx: int, hw: Hardware) -> str:
    m = fit.model
    lines = [f"FROM {m.ollama}", f"PARAMETER num_ctx {min(ctx, m.max_ctx)}"]
    if fit.placement == "partial":
        lines.append(f"PARAMETER num_gpu {fit.gpu_layers}")
    if fit.placement in ("cpu", "partial"):
        lines.append(f"PARAMETER num_thread {hw.cpu_threads}")
    return "\n".join(lines)


def build_guide(rec: Recommendation, specs: SystemSpecs, use_case: str = "general", ctx: int = 8192) -> Guide | None:
    fit = rec.fit
    if fit is None:
        return None
    hw = hardware_from_specs(specs)
    m = fit.model
    ctx = min(ctx, m.max_ctx)
    runtime, alts = _runtime(specs, hw, fit)
    where = {"gpu": "on the GPU", "cpu": "on the CPU", "partial": f"{fit.gpu_layers}/{m.layers} layers on the GPU",
             "mac_limit": "on the GPU after raising the memory limit"}[fit.placement]
    model_line = f"{m.name} ({fit.memory_gb:.0f} GB, ~{fit.tokens_per_sec:.0f} tokens/s, {where})"
    custom = m.id.replace(".", "-") + "-local"
    steps = _install_steps(specs, hw, runtime)

    if fit.placement == "mac_limit":
        mb = int((fit.memory_gb + 4) * 1024)
        steps.append(f"Let the GPU use more memory (resets on reboot): `sudo sysctl iogpu.wired_limit_mb={mb}`. "
                     "Close large apps first.")

    if runtime.startswith("LM Studio"):
        steps += [
            f"Open the Discover (search) tab, search for \"{m.name}\" and download the Q4_K_M GGUF build "
            f"(about {m.size_gb:.0f} GB).",
            f"Load it with context length {ctx}"
            + (f" and GPU offload set to {fit.gpu_layers} layers." if fit.placement == "partial"
               else " and GPU offload set to max." if hw.gpu else "."),
            "Chat in the app, or start the local server (Developer tab) for other tools to use.",
        ]
        config_title = "LM Studio settings"
        config = (f"Model:          {m.name}, Q4_K_M\nContext length: {ctx}\n"
                  f"GPU offload:    {fit.gpu_layers if fit.placement == 'partial' else ('max' if hw.gpu else 0)} layers\n"
                  f"CPU threads:    {hw.cpu_threads}")
    else:
        steps += [
            f"Download and try the model: `ollama run {m.ollama}` (downloads about {m.size_gb:.0f} GB the first time).",
            "Apply the tuned settings: save the config below as a file named `Modelfile`, then run "
            f"`ollama create {custom} -f Modelfile` and `ollama run {custom}`.",
            "While it's answering, run `ollama ps` in another terminal to check how much is on the GPU vs the CPU.",
        ]
        config_title = "Ollama Modelfile"
        config = _ollama_modelfile(fit, ctx, hw)

    if fit.placement == "partial":
        tip = (f"With llama.cpp instead: download the Q4_K_M GGUF of {m.name} from Hugging Face and run "
               f"`llama-server -m <file>.gguf -c {ctx} -ngl {fit.gpu_layers} -t {hw.cpu_threads}`, "
               "then open http://localhost:8080.")
        if "moe" in m.tags:
            tip += (" Because this is a mixture-of-experts model, try `-ngl 999 --n-cpu-moe N` instead, which keeps "
                    "the expert weights on the CPU and is often much faster; lower N until VRAM is full.")
        steps.append(tip)
        steps.append(f"If it runs out of memory, lower the GPU layers ({max(fit.gpu_layers - 4, 0)} is a good next try) "
                     "or the context length.")
    if "thinking" in m.tags:
        steps.append("This model 'thinks' before answering, which is slower but better on hard questions. "
                     "In Ollama you can turn it off with `/set nothink` in the chat.")
    if "vision" in m.tags:
        steps.append("It can also read images: drag an image into the chat, or pass a file path in your prompt with Ollama.")

    return Guide(rec.tier, TIER_TITLES[rec.tier], model_line, rec.why, runtime, alts,
                 _extra_tools(use_case), config_title, config, steps, list(fit.warnings))


# --------------------------------------------------------------------------- report

def build_report(specs: SystemSpecs, recs: list[Recommendation], use_case: str, ctx: int) -> str:
    out = [
        "# Spec-inspector report",
        "",
        f"_Generated {date.today().isoformat()} · use case: {use_case} · context: {ctx} tokens_",
        "",
        "## Your system",
        "",
        "```",
        specs.summary(),
        "```",
        "",
    ]
    for r in recs:
        g = build_guide(r, specs, use_case, ctx)
        if g:
            out.append(g.markdown())
        else:
            out += [f"## {TIER_TITLES[r.tier]}", "", r.why, ""]
    out += ["---", "",
            "Memory and speed figures are estimates from model size and memory bandwidth, not benchmarks. "
            "Real speed varies with the runtime version, drivers and prompt length."]
    return "\n".join(out)
