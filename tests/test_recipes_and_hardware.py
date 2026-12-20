"""Validation tests for hardware profile, schema-2 recipes, gates, README C13, and BetterBench mock receipts."""

from __future__ import annotations

import datetime
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recipe_kit import check, cli, engine, hardware, manifest, profiles, results
from tensorfold_testkit import receipt
from tensorfold_testkit.gates import hashes

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_REV = "e5a9f1447139b2e7c7671aaa6dc2e7d7b205ec7c"
ENGINE_REV = "454e9fb76a06e76f90aaf66ec5c1cf4f38935535"
ENGINE_TREE = "66fe2badd6176f433cf6e43dc211d0fc23f581bf"
WEIGHTS_REV = "a7e493922a446aff79e747df55be4edbe2600685"


class HardwareAndRecipesTest(unittest.TestCase):
    def test_rtx6000maxqx1_hardware_profile_loads(self) -> None:
        hw = hardware.load("rtx6000maxqx1", directory=REPO_ROOT / "hardware")
        self.assertEqual(hw.arch, 120)
        self.assertEqual(hw.gpu, "sm_120")
        self.assertEqual(hw.ranks, 1)
        self.assertEqual(hw.sku, "RTX PRO 6000 Blackwell Max-Q")
        self.assertAlmostEqual(hw.memory_gib or 0.0, 95.59, places=2)
        self.assertFalse(hw.unified)
        self.assertEqual(hw.power.get("limit_w"), 300)
        self.assertTrue(hw.nvme)
        self.assertEqual(hw.roofline, {})
        self.assertEqual(hw.thermal["resume_c"], 74)
        self.assertEqual(hw.thermal["pause_c"], 84)
        self.assertEqual(hw.thermal["hard_c"], 89)

    def _assert_recipe_passes_all_kit_checks(self, recipe_dir: Path, hw_dir: Path | None) -> None:
        recipe = manifest.load(recipe_dir)
        plan = profiles.load(recipe)
        hw = hardware.load(recipe.hardware, directory=hw_dir) if hw_dir else hardware.load(recipe.hardware)
        table = hashes.load(recipe_dir / "gates" / "hashes.json")

        self.assertEqual(recipe.schema, 2)
        self.assertEqual(recipe.kit_rev, KIT_REV)
        self.assertEqual(recipe.model, "jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold")
        self.assertEqual(recipe.model_type, "mistral5")
        self.assertEqual(recipe.format, "exl3-tiered")
        self.assertEqual(recipe.ships, ("default",))
        self.assertEqual(recipe.engines["cuda"].rev, ENGINE_REV)
        self.assertEqual(recipe.engines["cuda"].tree, ENGINE_TREE)
        self.assertEqual(len(engine.patches(recipe.root, recipe.engines["cuda"].series)), 9)
        self.assertEqual(recipe.data["weights"]["rev"], WEIGHTS_REV)
        self.assertEqual(recipe.data["weights"]["sha256"], "config/pack.sha256")
        self.assertEqual(recipe.model_exacts.modalities, ("text", "image"))

        bb = recipe.data["betterbench"]
        self.assertEqual(bb["max_model_len"], 460800)
        self.assertEqual(bb["concurrency"], [1, 2, 4, 8, 16])
        self.assertEqual(bb["prefill_depths"], [2000, 8000, 16000, 32000, 64000, 131072])

        findings = check.check(
            plan,
            set(hw.all_env),
            datetime.date.today(),
            topology=recipe.topology,
            hardware_profiles={hw.name},
            model_exacts=recipe.model_exacts,
            ships=recipe.ships,
            schema=recipe.schema,
            model_type=recipe.model_type,
            hashes_prompts=table["prompts"],
            nvme_hardware={hw.name} if hw.nvme else set(),
            readme_path=recipe_dir / "README.md",
        )
        self.assertEqual(findings, [], f"Kit findings in {recipe_dir.name}: {findings}")

        rendered = profiles.render_for(recipe, plan, "default", hw)
        self.assertEqual(rendered.tp, 1)
        self.assertEqual(rendered.pp, 1)
        self.assertIn("--context", rendered.args)
        ctx_idx = rendered.args.index("--context")
        self.assertEqual(rendered.args[ctx_idx + 1], "460800")
        self.assertIn("--vision", rendered.args)
        self.assertIn("--prompt-cache-disk", rendered.args)
        self.assertIn("--mtp-depth", rendered.args)

    def test_rtx6000maxq_recipe_clean(self) -> None:
        self._assert_recipe_passes_all_kit_checks(REPO_ROOT / "recipes" / "rtx6000maxq-x1", REPO_ROOT / "hardware")

    def test_gb10_recipe_clean(self) -> None:
        self._assert_recipe_passes_all_kit_checks(REPO_ROOT / "recipes" / "gb10-x1", None)

    def test_both_recipes_share_exact_quant_and_gates(self) -> None:
        r6000 = manifest.load(REPO_ROOT / "recipes" / "rtx6000maxq-x1")
        rgb10 = manifest.load(REPO_ROOT / "recipes" / "gb10-x1")
        self.assertEqual(r6000.format, rgb10.format)
        self.assertEqual(r6000.model_exacts.quant, rgb10.model_exacts.quant)
        self.assertEqual(r6000.data["weights"], rgb10.data["weights"])
        self.assertEqual(r6000.engines["cuda"].rev, rgb10.engines["cuda"].rev)
        self.assertEqual(r6000.engines["cuda"].tree, rgb10.engines["cuda"].tree)

    def test_readmes_pass_c13_roofline_check(self) -> None:
        for path in (
            REPO_ROOT / "README.md",
            REPO_ROOT / "recipes" / "rtx6000maxq-x1" / "README.md",
            REPO_ROOT / "recipes" / "gb10-x1" / "README.md",
        ):
            self.assertIsNone(results.check_readme_roofline(path), f"C13 failed on {path}")

    def test_gates_prompts_and_requests(self) -> None:
        for sub in ("rtx6000maxq-x1", "gb10-x1"):
            gdir = REPO_ROOT / "recipes" / sub / "gates"
            table = hashes.load(gdir / "hashes.json")
            self.assertEqual(table["sampled"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
            self.assertIn("vision-swatch", table["prompts"])
            path, body = hashes.request(table, "vision-swatch", 1234, sampled=False)
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))
            _, sampled_body = hashes.request(table, "fibonacci-raw", 1234, sampled=True)
            self.assertEqual(sampled_body["temperature"], 1.0)
            self.assertEqual(sampled_body["min_p"], 0.005)
            conf = json.loads((gdir / "conformance.json").read_text(encoding="utf-8"))
            self.assertEqual(conf["sampled"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})

    def test_recipe_betterbench_mock_gb10(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bb-gb10"
            rc = cli.main(
                [
                    "betterbench",
                    "--recipe",
                    str(REPO_ROOT / "recipes" / "gb10-x1"),
                    "--kit-dev",
                    "--mock",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            rec = receipt.verify(out_dir / "receipt.json")
            self.assertEqual(rec["kind"], "betterbench")
            self.assertTrue(rec["mock"])
            self.assertEqual(rec["config"]["max_model_len"], 460800)

    def test_recipe_betterbench_mock_rtx6000maxq(self) -> None:
        orig_load = hardware.load

        def _load_local(name: str, directory: Path = hardware.HARDWARE_DIR) -> hardware.Hardware:
            if (REPO_ROOT / "hardware" / f"{name}.toml").is_file():
                return orig_load(name, directory=REPO_ROOT / "hardware")
            return orig_load(name, directory=directory)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bb-rtx6000maxq"
            with mock.patch.object(hardware, "load", side_effect=_load_local):
                rc = cli.main(
                    [
                        "betterbench",
                        "--recipe",
                        str(REPO_ROOT / "recipes" / "rtx6000maxq-x1"),
                        "--kit-dev",
                        "--mock",
                        "--out",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            rec = receipt.verify(out_dir / "receipt.json")
            self.assertEqual(rec["kind"], "betterbench")
            self.assertTrue(rec["mock"])
            self.assertEqual(rec["config"]["max_model_len"], 460800)


if __name__ == "__main__":
    unittest.main()
