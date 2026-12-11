"""Parsing tests with canned tool output, so macOS/Windows/NVIDIA paths are
exercised even on a machine that doesn't have that hardware."""

import json
import unittest
from unittest import mock

import spec_inspector.detect  # noqa: F401
import sys

d = sys.modules["spec_inspector.detect"]


class NvidiaSmiTest(unittest.TestCase):
    def test_parses_multiple_cards(self):
        out = "NVIDIA GeForce RTX 4090, 24564, 560.94\nNVIDIA GeForce RTX 3060, 12288, 560.94\n"
        with mock.patch.object(d, "_run", return_value=out):
            gpus = d._nvidia_smi()
        self.assertEqual([g.name for g in gpus], ["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 3060"])
        self.assertAlmostEqual(gpus[0].vram_gb, 24.0, places=0)
        self.assertEqual(gpus[1].compute_api, "cuda")

    def test_missing_tool(self):
        with mock.patch.object(d, "_run", return_value=None):
            self.assertEqual(d._nvidia_smi(), [])


class MacGpuTest(unittest.TestCase):
    def test_apple_silicon_is_unified(self):
        out = json.dumps({"SPDisplaysDataType": [
            {"_name": "Apple M3 Max", "sppci_model": "Apple M3 Max", "sppci_cores": "40",
             "spdisplays_vendor": "sppci_vendor_Apple"}]})
        with mock.patch.object(d, "_run", return_value=out):
            gpus = d._gpus_macos("arm64")
        self.assertTrue(gpus[0].unified_memory)
        self.assertEqual(gpus[0].compute_api, "metal")
        self.assertIn("40-core", gpus[0].name)

    def test_intel_mac_with_radeon(self):
        out = json.dumps({"SPDisplaysDataType": [
            {"sppci_model": "AMD Radeon Pro 5500M", "spdisplays_vram": "8 GB",
             "spdisplays_vendor": "sppci_vendor_amd"}]})
        with mock.patch.object(d, "_run", return_value=out):
            gpus = d._gpus_macos("x86_64")
        self.assertFalse(gpus[0].unified_memory)
        self.assertEqual(gpus[0].vram_gb, 8)

    def test_fallback_when_profiler_missing(self):
        with mock.patch.object(d, "_run", return_value=None):
            gpus = d._gpus_macos("arm64")
        self.assertEqual(gpus[0].vendor, "apple")


class WindowsFallbackTest(unittest.TestCase):
    def test_wmi_fallback(self):
        out = json.dumps([{"Name": "AMD Radeon RX 7900 XTX", "AdapterRAM": 4293918720, "DriverVersion": "31.0"},
                          {"Name": "Intel(R) UHD Graphics 770", "AdapterRAM": 134217728}])
        with mock.patch.object(d, "_powershell", return_value=out):
            gpus = d._gpus_windows()  # winreg is unavailable off Windows, so this hits WMI
        self.assertEqual(gpus[0].vendor, "amd")
        self.assertEqual(gpus[0].compute_api, "vulkan")
        self.assertIsNone(gpus[1].vram_gb)  # tiny iGPU carve-out treated as unknown


class SpecsTest(unittest.TestCase):
    def test_best_gpu_prefers_unified_on_big_mac(self):
        s = d.SystemSpecs("macOS", "15", "arm64", "Apple M2 Ultra", 24, 24, ["neon"], 192.0, 150.0, 500.0,
                          [d.GPU("Apple M2 Ultra", "apple", None, True, None, "metal")])
        self.assertEqual(s.best_gpu.name, "Apple M2 Ultra")
        self.assertIn("unified memory", s.summary())

    def test_detect_runs_here(self):
        s = d.detect()
        self.assertGreater(s.ram_total_gb, 0)
        self.assertTrue(s.cpu_logical_cores)


if __name__ == "__main__":
    unittest.main()
