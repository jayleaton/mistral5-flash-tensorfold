"""Offline pytest tests for default readiness checks and OpenCode tool-calling harness."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recipe_kit import cli, hardware, manifest
from tensorfold_testkit import prefill_utilization_check, prefix_cache_check, readiness, receipt
from tensorfold_testkit.mock.server import Mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bench"))
import opencode_tool_tests  # noqa: E402


class ReadinessAndOpenCodeToolsTest(unittest.TestCase):
    def test_recipes_define_default_readiness_section(self) -> None:
        for sub in ("rtx6000maxq-x1", "gb10-x1"):
            rec = manifest.load(REPO_ROOT / "recipes" / sub)
            rd = rec.data.get("readiness") or {}
            self.assertEqual(rd.get("prefix_tokens"), 6144)
            self.assertEqual(rd.get("warm_ttft_ratio_max"), 0.5)
            self.assertEqual(rd.get("depths"), [2048, 8192, 16384, 32768])
            self.assertEqual(rd.get("min_tdp_pct"), 50.0)
            self.assertEqual(rd.get("max_prefill_drop_ratio"), 2.5)
            self.assertTrue(rd.get("require_parallel_tools"))

    def test_recipe_readiness_mock_for_both_targets(self) -> None:
        orig_load = hardware.load

        def _load_local(name: str, directory: Path = hardware.HARDWARE_DIR) -> hardware.Hardware:
            if (REPO_ROOT / "hardware" / f"{name}.toml").is_file():
                return orig_load(name, directory=REPO_ROOT / "hardware")
            return orig_load(name, directory=directory)

        for sub in ("gb10-x1", "rtx6000maxq-x1"):
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / f"readiness-{sub}"
                with mock.patch.object(hardware, "load", side_effect=_load_local):
                    rc = cli.main(
                        [
                            "readiness",
                            "--recipe",
                            str(REPO_ROOT / "recipes" / sub),
                            "--kit-dev",
                            "--mock",
                            "--out",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0, f"recipe readiness failed for {sub}")
                doc = readiness.load(out_dir / "readiness.json")
                self.assertEqual(doc["verdict"], "PASS")
                self.assertEqual(tuple(doc["checks"].keys()), readiness.CHECK_NAMES)
                rec = receipt.verify(out_dir / "receipt.json")
                self.assertEqual(rec["kind"], "readiness")
                self.assertEqual(rec["verdict"], "PASS")
                self.assertTrue(rec["mock"])

    def test_run_readiness_shell_wrapper_in_mock_mode(self) -> None:
        script = REPO_ROOT / "bench" / "run_readiness.sh"
        self.assertTrue(script.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            env = {
                **os.environ,
                "MOCK": "1",
                "MODEL_NAME": "mistral5-flash",
                "OUT_DIR": str(out_dir),
            }
            proc = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            loaded = readiness.load(out_dir / "readiness.json")
            self.assertEqual(loaded["verdict"], "PASS")
            self.assertEqual(loaded["model"], "mistral5-flash")
            self.assertEqual(tuple(loaded["checks"].keys()), readiness.CHECK_NAMES)

    def test_opencode_tool_tests_harness_passes_clean_and_catches_fault(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_ok = Path(tmp) / "tools-ok.json"
            rc_ok = opencode_tool_tests.main(["--mock", "--model", "mistral5-flash", "--out", str(out_ok)])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(out_ok.is_file())

            rc_bad = opencode_tool_tests.main(["--mock", "--fault", "tools", "--model", "mistral5-flash"])
            self.assertEqual(rc_bad, 1)

    def test_prefix_cache_and_prefill_power_guards_catch_regressions(self) -> None:
        with Mock(name="mistral5-flash", delay=0.002, chunk_delay=0.0001, cache_words=0, prefill_tps=1500.0) as srv:
            pc = prefix_cache_check.run_prefix_cache_check(
                srv.url,
                "mistral5-flash",
                prefix_cache_check.PrefixCacheConfig(prefix_tokens=120, extension_tokens=20, mock=False),
            )
        self.assertFalse(pc["passed"])

        low_tdp_sampler = lambda: [  # noqa: E731
            {
                "index": 0,
                "power_w": 115.0,
                "power_limit_w": 300.0,
                "tdp_pct": 38.33,
                "util_pct": 100.0,
                "vram_used_mib": 74000.0,
                "vram_total_mib": 97887.0,
                "sm_clock_mhz": 2200.0,
            }
        ]
        with Mock(name="mistral5-flash", delay=0.004, chunk_delay=0.0001, prefill_tps=8000.0) as srv:
            pu = prefill_utilization_check.run_prefill_utilization_check(
                srv.url,
                "mistral5-flash",
                prefill_utilization_check.PrefillUtilizationConfig(depths=(64, 128), sample_interval_s=0.01, mock=False),
                telemetry_sampler=low_tdp_sampler,
            )
        self.assertFalse(pu["passed"])
        self.assertTrue(any("under-utilized" in f for f in pu["failures"]), pu)


if __name__ == "__main__":
    unittest.main()
