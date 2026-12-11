"""Recommendation and guide tests on representative machines."""

import unittest

from spec_inspector.detect import GPU, SystemSpecs
from spec_inspector.guides import build_guide, build_report
from spec_inspector.recommend import load_catalog, recommend


def pc(ram, gpu=None, os_name="Windows"):
    return SystemSpecs(os_name, "11", "x86_64", "Test CPU", 8, 16, ["avx", "avx2"], ram, ram * 0.7, 500.0,
                       [gpu] if gpu else [])


def mac(chip, ram):
    return SystemSpecs("macOS", "15", "arm64", f"Apple {chip}", 10, 10, ["neon"], ram, ram * 0.6, 500.0,
                       [GPU(f"Apple {chip}", "apple", None, True, None, "metal")])


RTX3060 = GPU("NVIDIA GeForce RTX 3060", "nvidia", 12.0, False, None, "cuda")
RTX4090 = GPU("NVIDIA GeForce RTX 4090", "nvidia", 24.0, False, None, "cuda")
RX7900 = GPU("AMD Radeon RX 7900 XTX", "amd", 24.0, False, None, "vulkan")


class TierTest(unittest.TestCase):
    def tiers(self, specs, use_case="general"):
        return {r.tier: r for r in recommend(specs, use_case)}

    def test_catalog_loads(self):
        self.assertGreater(len(load_catalog()), 20)

    def test_three_distinct_tiers_on_gaming_pc(self):
        t = self.tiers(pc(32, RTX3060))
        ids = [t[k].fit.model.id for k in ("recommended", "light", "stretch")]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(t["recommended"].fit.placement, "gpu")
        self.assertLess(t["light"].fit.model.size_gb, t["recommended"].fit.model.size_gb)
        self.assertGreater(t["stretch"].fit.model.score("general"), t["recommended"].fit.model.score("general"))

    def test_recommended_fits_vram_with_headroom(self):
        r = self.tiers(pc(64, RTX4090))["recommended"].fit
        self.assertLessEqual(r.memory_gb, 24 * 0.9)

    def test_cpu_only_low_ram(self):
        t = self.tiers(pc(8))
        self.assertEqual(t["recommended"].fit.placement, "cpu")
        self.assertLess(t["recommended"].fit.memory_gb, 8)

    def test_coding_prefers_coder_models(self):
        r = self.tiers(pc(32, RTX3060), "coding")["recommended"].fit
        self.assertIn("coding", r.model.tags)

    def test_bigger_mac_gets_bigger_model(self):
        small = self.tiers(mac("M2", 16))["recommended"].fit.model.size_gb
        big = self.tiers(mac("M3 Max", 64))["recommended"].fit.model.size_gb
        self.assertGreater(big, small)

    def test_tiny_machine_does_not_crash(self):
        t = self.tiers(pc(2))
        self.assertIsNone(t["recommended"].fit)


class GuideTest(unittest.TestCase):
    def test_partial_offload_guide_sets_gpu_layers(self):
        specs = pc(32, RTX3060)
        stretch = [r for r in recommend(specs) if r.tier == "stretch"][0]
        g = build_guide(stretch, specs)
        self.assertEqual(stretch.fit.placement, "partial")
        self.assertIn(f"num_gpu {stretch.fit.gpu_layers}", g.config)
        self.assertTrue(any("llama-server" in s for s in g.steps))

    def test_amd_windows_uses_lm_studio(self):
        specs = pc(32, RX7900)
        g = build_guide(recommend(specs)[0], specs)
        self.assertTrue(g.runtime.startswith("LM Studio"))

    def test_linux_install_command(self):
        specs = pc(32, RTX3060, os_name="Linux")
        g = build_guide(recommend(specs)[0], specs)
        self.assertTrue(any("install.sh" in s for s in g.steps))

    def test_report_has_all_sections(self):
        specs = mac("M3 Max", 64)
        md = build_report(specs, recommend(specs), "general", 8192)
        for heading in ("## Your system", "## Recommended", "## Light", "## Stretch"):
            self.assertIn(heading, md)


if __name__ == "__main__":
    unittest.main()
