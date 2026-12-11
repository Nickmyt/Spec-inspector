"""Hardware detection for Windows, macOS and Linux.

Uses only the standard library. If `psutil` is installed it is used for a few
values (cores, memory) because it is more reliable, but it is optional.
Every probe is wrapped so a missing tool or odd system never crashes the scan;
problems are recorded in `SystemSpecs.notes` instead.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:  # optional dependency
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None

GB = 1024 ** 3


@dataclass
class GPU:
    name: str
    vendor: str  # nvidia | amd | intel | apple | unknown
    vram_gb: float | None = None  # dedicated VRAM; None if unknown
    unified_memory: bool = False  # True for Apple Silicon (GPU shares system RAM)
    driver: str | None = None
    compute_api: str | None = None  # cuda | rocm | metal | vulkan


@dataclass
class SystemSpecs:
    os_name: str
    os_version: str
    arch: str
    cpu_name: str
    cpu_physical_cores: int | None
    cpu_logical_cores: int | None
    cpu_features: list[str]  # subset of avx, avx2, avx512f, neon
    ram_total_gb: float
    ram_available_gb: float | None
    disk_free_gb: float | None
    gpus: list[GPU] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def best_gpu(self) -> GPU | None:
        """GPU with the most usable memory for models."""
        if not self.gpus:
            return None

        def usable(g: GPU) -> float:
            if g.unified_memory:
                return self.ram_total_gb
            return g.vram_gb or 0.0

        return max(self.gpus, key=usable)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"OS:     {self.os_name} {self.os_version} ({self.arch})",
            f"CPU:    {self.cpu_name}",
            f"        {self.cpu_physical_cores or '?'} cores / {self.cpu_logical_cores or '?'} threads"
            + (f", features: {', '.join(self.cpu_features)}" if self.cpu_features else ""),
            f"RAM:    {self.ram_total_gb:.1f} GB total"
            + (f", {self.ram_available_gb:.1f} GB free" if self.ram_available_gb is not None else ""),
        ]
        if self.gpus:
            for g in self.gpus:
                if g.unified_memory:
                    mem = f"unified memory (shares {self.ram_total_gb:.0f} GB RAM)"
                elif g.vram_gb:
                    mem = f"{g.vram_gb:.1f} GB VRAM"
                else:
                    mem = "VRAM unknown"
                api = f", {g.compute_api}" if g.compute_api else ""
                lines.append(f"GPU:    {g.name} ({mem}{api})")
        else:
            lines.append("GPU:    none detected (CPU-only)")
        if self.disk_free_gb is not None:
            lines.append(f"Disk:   {self.disk_free_gb:.0f} GB free")
        for n in self.notes:
            lines.append(f"Note:   {n}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- helpers

def _run(cmd: list[str], timeout: float = 8.0) -> str | None:
    """Run a command and return stdout, or None if it is missing or fails."""
    if not shutil.which(cmd[0]):
        return None
    try:
        kwargs = {}
        if os.name == "nt":  # don't flash a console window when run from the UI
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace", **kwargs,
        )
        return out.stdout if out.returncode == 0 else None
    except Exception:
        return None


def _powershell(script: str) -> str | None:
    exe = "powershell" if shutil.which("powershell") else "pwsh"
    return _run([exe, "-NoProfile", "-NonInteractive", "-Command", script], timeout=15)


def _sysctl(key: str) -> str | None:
    out = _run(["sysctl", "-n", key])
    return out.strip() if out else None


# --------------------------------------------------------------------------- OS

def _detect_os() -> tuple[str, str, str]:
    system = platform.system()
    arch = platform.machine().lower()
    if system == "Darwin":
        name, version = "macOS", platform.mac_ver()[0] or platform.release()
        # A Python built for x86 under Rosetta reports x86_64 on Apple Silicon.
        if _sysctl("sysctl.proc_translated") == "1":
            arch = "arm64"
    elif system == "Windows":
        name, version = "Windows", platform.version()
        try:
            build = int(platform.version().split(".")[-1])
            if build >= 22000:
                version = f"11 (build {build})"
        except ValueError:
            pass
    elif system == "Linux":
        name, version = "Linux", platform.release()
        try:
            data = Path("/etc/os-release").read_text()
            m = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', data, re.M)
            if m:
                version = m.group(1)
        except OSError:
            pass
    else:
        name, version = system or "Unknown", platform.release()
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(arch, arch)
    return name, version, arch


# --------------------------------------------------------------------------- CPU

def _detect_cpu(os_name: str, arch: str) -> tuple[str, int | None, int | None, list[str]]:
    name = ""
    physical = logical = None
    features: set[str] = set()

    if psutil:
        try:
            physical = psutil.cpu_count(logical=False)
            logical = psutil.cpu_count(logical=True)
        except Exception:
            pass

    if os_name == "Linux":
        try:
            info = Path("/proc/cpuinfo").read_text()
            m = re.search(r"^(model name|Model|Hardware)\s*:\s*(.+)$", info, re.M)
            if m:
                name = m.group(2).strip()
            m = re.search(r"^(flags|Features)\s*:\s*(.+)$", info, re.M)
            if m:
                flags = set(m.group(2).split())
                features |= {f for f in ("avx", "avx2", "avx512f") if f in flags}
                if "asimd" in flags or "neon" in flags:
                    features.add("neon")
            if physical is None:
                cores = set(re.findall(r"physical id\s*:\s*(\d+)\s*\n(?:.*\n)*?core id\s*:\s*(\d+)", info))
                physical = len(cores) or None
        except OSError:
            pass

    elif os_name == "macOS":
        name = _sysctl("machdep.cpu.brand_string") or ""
        if physical is None:
            v = _sysctl("hw.physicalcpu")
            physical = int(v) if v and v.isdigit() else None
        if logical is None:
            v = _sysctl("hw.logicalcpu")
            logical = int(v) if v and v.isdigit() else None
        flags = " ".join(filter(None, [
            _sysctl("machdep.cpu.features"), _sysctl("machdep.cpu.leaf7_features"),
        ])).lower()
        if "avx1.0" in flags or " avx " in f" {flags} ":
            features.add("avx")
        if "avx2" in flags:
            features.add("avx2")
        if "avx512f" in flags:
            features.add("avx512f")
        if arch == "arm64":
            features.add("neon")
            # Performance vs efficiency cores matter for llama.cpp thread count.
            p = _sysctl("hw.perflevel0.physicalcpu")
            if p and p.isdigit():
                name = f"{name} ({p} performance cores)" if name else name

    elif os_name == "Windows":
        try:
            import winreg  # type: ignore
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
        try:
            ipfp = ctypes.windll.kernel32.IsProcessorFeaturePresent  # type: ignore[attr-defined]
            # PF_AVX_INSTRUCTIONS_AVAILABLE=39, PF_AVX2=40, PF_AVX512F=41
            for code, feat in ((39, "avx"), (40, "avx2"), (41, "avx512f")):
                if ipfp(code):
                    features.add(feat)
            if arch == "arm64":
                features.add("neon")
        except Exception:
            pass
        if physical is None:
            out = _powershell("(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum")
            if out and out.strip().isdigit():
                physical = int(out.strip())

    if not name:
        name = platform.processor() or "Unknown CPU"
    if logical is None:
        logical = os.cpu_count()
    if physical is None:
        physical = logical
    order = ["avx", "avx2", "avx512f", "neon"]
    return name, physical, logical, [f for f in order if f in features]


# --------------------------------------------------------------------------- memory

def _detect_ram(os_name: str) -> tuple[float, float | None]:
    if psutil:
        try:
            vm = psutil.virtual_memory()
            return vm.total / GB, vm.available / GB
        except Exception:
            pass

    if os_name == "Linux":
        try:
            info = Path("/proc/meminfo").read_text()
            total = int(re.search(r"MemTotal:\s+(\d+)", info).group(1)) * 1024
            m = re.search(r"MemAvailable:\s+(\d+)", info)
            avail = int(m.group(1)) * 1024 if m else None
            return total / GB, (avail / GB if avail else None)
        except Exception:
            pass

    elif os_name == "macOS":
        total = _sysctl("hw.memsize")
        avail = None
        vm = _run(["vm_stat"])
        if vm:
            page = int(re.search(r"page size of (\d+)", vm).group(1)) if "page size of" in vm else 4096
            pages = 0
            for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                m = re.search(rf"{key}:\s+(\d+)", vm)
                if m:
                    pages += int(m.group(1))
            avail = pages * page / GB
        if total and total.isdigit():
            return int(total) / GB, avail

    elif os_name == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        try:
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return st.ullTotalPhys / GB, st.ullAvailPhys / GB
        except Exception:
            pass

    return 0.0, None


def _detect_disk() -> float | None:
    try:
        return shutil.disk_usage(Path.home()).free / GB
    except Exception:
        return None


# --------------------------------------------------------------------------- GPU

def _vendor_from_name(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("nvidia", "geforce", "quadro", "rtx", "tesla")):
        return "nvidia"
    if any(k in n for k in ("amd", "radeon", "ati ")):
        return "amd"
    if "intel" in n or " arc" in n:
        return "intel"
    if "apple" in n:
        return "apple"
    return "unknown"


def _api_for(vendor: str, os_name: str) -> str | None:
    if vendor == "nvidia":
        return "cuda"
    if vendor == "apple":
        return "metal"
    if vendor == "amd":
        return "rocm" if os_name == "Linux" else ("metal" if os_name == "macOS" else "vulkan")
    if vendor == "intel":
        return "metal" if os_name == "macOS" else "vulkan"
    return None


def _nvidia_smi() -> list[GPU]:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits"])
    gpus = []
    if out:
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    vram = float(parts[1]) / 1024  # MiB -> GiB
                except ValueError:
                    vram = None
                gpus.append(GPU(parts[0], "nvidia", vram, False,
                                parts[2] if len(parts) > 2 else None, "cuda"))
    return gpus


def _gpus_linux() -> list[GPU]:
    gpus: list[GPU] = []
    # sysfs works for AMD (amdgpu exposes VRAM size) and gives vendor ids for the rest.
    vendors = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]")) if Path("/sys/class/drm").exists() else []:
        dev = card / "device"
        try:
            vendor = vendors.get((dev / "vendor").read_text().strip(), "unknown")
        except OSError:
            continue
        if vendor == "nvidia":
            continue  # covered by nvidia-smi
        vram = None
        try:
            vram = int((dev / "mem_info_vram_total").read_text()) / GB
        except (OSError, ValueError):
            pass
        name = None
        try:
            slot = dev.resolve().name
            out = _run(["lspci", "-s", slot])
            if out:
                name = out.split(":", 2)[-1].strip()
        except Exception:
            pass
        # Integrated AMD/Intel graphics report a tiny VRAM carve-out; treat <1 GB as iGPU.
        gpus.append(GPU(name or f"{vendor.upper()} GPU", vendor,
                        vram if vram and vram >= 1 else None, False, None, _api_for(vendor, "Linux")))

    if not gpus:  # no sysfs (containers, WSL): fall back to lspci names only
        out = _run(["lspci"])
        if out:
            for line in out.splitlines():
                if re.search(r"VGA|3D controller|Display controller", line):
                    name = line.split(":", 2)[-1].strip()
                    vendor = _vendor_from_name(name)
                    if vendor != "nvidia":
                        gpus.append(GPU(name, vendor, None, False, None, _api_for(vendor, "Linux")))

    # ROCm gives a nicer name/VRAM for AMD cards when installed.
    if any(g.vendor == "amd" for g in gpus):
        out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
        if out:
            try:
                data = json.loads(out)
                amd = [g for g in gpus if g.vendor == "amd"]
                for g, (_, card) in zip(amd, sorted(data.items())):
                    g.name = card.get("Card series") or card.get("Card SKU") or g.name
                    total = card.get("VRAM Total Memory (B)")
                    if total:
                        g.vram_gb = int(total) / GB
            except Exception:
                pass
    return gpus


def _gpus_macos(arch: str) -> list[GPU]:
    out = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=20)
    gpus: list[GPU] = []
    if out:
        try:
            for d in json.loads(out).get("SPDisplaysDataType", []):
                name = d.get("sppci_model") or d.get("_name") or "GPU"
                vendor = _vendor_from_name(name + " " + d.get("spdisplays_vendor", ""))
                unified = arch == "arm64" and (vendor in ("apple", "unknown") or "Apple" in name)
                if unified:
                    vendor = "apple"
                vram = None
                raw = d.get("spdisplays_vram") or d.get("spdisplays_vram_shared") or ""
                m = re.match(r"(\d+)\s*(GB|MB)", raw)
                if m and not unified:
                    vram = int(m.group(1)) / (1 if m.group(2) == "GB" else 1024)
                cores = d.get("sppci_cores")
                if cores:
                    name = f"{name} ({cores}-core GPU)"
                gpus.append(GPU(name, vendor, vram, unified, None, _api_for(vendor, "macOS")))
        except Exception:
            pass
    if not gpus and arch == "arm64":
        gpus.append(GPU("Apple Silicon GPU", "apple", None, True, None, "metal"))
    return gpus


def _gpus_windows() -> list[GPU]:
    gpus: list[GPU] = []
    # The registry has the real 64-bit VRAM size; WMI's AdapterRAM caps at 4 GB.
    try:
        import winreg  # type: ignore
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as k:
                        name = winreg.QueryValueEx(k, "DriverDesc")[0]
                        try:
                            mem = winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0]
                        except OSError:
                            try:
                                raw = winreg.QueryValueEx(k, "HardwareInformation.MemorySize")[0]
                                mem = int.from_bytes(raw, "little") if isinstance(raw, bytes) else int(raw)
                            except OSError:
                                mem = None
                        try:
                            driver = winreg.QueryValueEx(k, "DriverVersion")[0]
                        except OSError:
                            driver = None
                except OSError:
                    continue
                if "basic display" in name.lower() or "remote" in name.lower():
                    continue
                vendor = _vendor_from_name(name)
                vram = mem / GB if mem else None
                gpus.append(GPU(name, vendor, vram if vram and vram >= 1 else None,
                                False, driver, _api_for(vendor, "Windows")))
    except Exception:
        pass

    if not gpus:
        out = _powershell("Get-CimInstance Win32_VideoController | "
                          "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json")
        if out:
            try:
                data = json.loads(out)
                for d in data if isinstance(data, list) else [data]:
                    name = d.get("Name") or "GPU"
                    vendor = _vendor_from_name(name)
                    ram = d.get("AdapterRAM")
                    vram = ram / GB if ram and ram > 0 else None
                    gpus.append(GPU(name, vendor, vram if vram and vram >= 1 else None,
                                    False, d.get("DriverVersion"), _api_for(vendor, "Windows")))
            except Exception:
                pass
    return gpus


def _detect_gpus(os_name: str, arch: str) -> list[GPU]:
    nvidia = _nvidia_smi()
    if os_name == "Linux":
        others = _gpus_linux()
    elif os_name == "macOS":
        others = _gpus_macos(arch)
    elif os_name == "Windows":
        others = _gpus_windows()
    else:
        others = []
    if nvidia:  # nvidia-smi is authoritative for NVIDIA cards
        others = [g for g in others if g.vendor != "nvidia"]
    return nvidia + others


# --------------------------------------------------------------------------- entry point

def detect() -> SystemSpecs:
    os_name, os_version, arch = _detect_os()
    cpu_name, physical, logical, features = _detect_cpu(os_name, arch)
    ram_total, ram_avail = _detect_ram(os_name)
    gpus = _detect_gpus(os_name, arch)

    notes = []
    if ram_total == 0:
        notes.append("Could not read system memory; recommendations will be conservative.")
    for g in gpus:
        if g.vendor == "nvidia" and g.vram_gb is None:
            notes.append(f"Could not read VRAM for {g.name}; install the NVIDIA driver so nvidia-smi is available.")
        if g.vendor == "amd" and g.vram_gb is None and not g.unified_memory:
            notes.append(f"VRAM for {g.name} unknown; it may be integrated graphics.")
    if arch == "x86_64" and "avx" not in features:
        notes.append("AVX not detected; most prebuilt local-AI runtimes need it.")
    disk = _detect_disk()

    return SystemSpecs(
        os_name=os_name, os_version=os_version, arch=arch,
        cpu_name=cpu_name, cpu_physical_cores=physical, cpu_logical_cores=logical,
        cpu_features=features, ram_total_gb=round(ram_total, 2),
        ram_available_gb=round(ram_avail, 2) if ram_avail is not None else None,
        disk_free_gb=round(disk, 1) if disk is not None else None,
        gpus=gpus, notes=notes,
    )
