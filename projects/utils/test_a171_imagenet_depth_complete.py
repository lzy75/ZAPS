"""CPU-only checks for A171 (ImageNet Gaussian deblur + 70% random inpainting K=0,1,2,4,8)."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from modules.wavelet import OrthogonalDWT2D
from utils import a170_motion
from utils import a171_depth as method
from utils import diag_a171_imagenet_depth_complete as driver
from utils import equal_nfe_feedback_runtime_r3 as ref_r3
from utils import test_a161_imagenet as fixture


def counters():
    return dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0)


class Linear(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.register_buffer("weights", torch.as_tensor(weights))

    def H(self, x):
        return x * self.weights

    def transpose(self, x):
        return x * self.weights


class MaskedLinear(torch.nn.Module):
    def __init__(self, mask):
        super().__init__()
        self._mask_cache = mask

    def H(self, x):
        return x * self._mask_cache

    def transpose(self, x):
        return x * self._mask_cache


class DepthCompleteTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_k1_bit_exact_parity_and_depth_progression_full_observation(self):
        g = torch.Generator().manual_seed(171)
        rand = lambda: torch.randn((1, 3, 16, 16), generator=g)
        zaps = SimpleNamespace(device="cpu", dwt=OrthogonalDWT2D())
        op = Linear(rand().abs() + .1)
        clean, q, residual = rand(), rand().requires_grad_(), rand()
        alpha = torch.tensor(.43)

        ref_out, ref_detail, ref_counts = ref_r3.exact_diagonal_with_native_straight_through(
            zaps, op, clean, q, residual, alpha, .05, counters()
        )
        a170_out, a170_detail, a170_counts = a170_motion.depth(
            zaps, op, clean, q, residual, alpha, .05, counters(), cap=1, pixels=False
        )
        prev_loss = None
        for cap in (1, 2, 4, 8):
            out, row, cts = method.depth(zaps, op, clean, q, residual, alpha, .05, counters(), cap=cap)
            self.assertEqual(row["updates"], cap)
            self.assertEqual(row["stop"], "budget_exhausted")
            self.assertEqual(row["measurements"], clean.numel())
            self.assertTrue(all(a > b for a, b in zip(row["proxy"], row["proxy"][1:])))
            self.assertEqual(row["proxy"][:2], [ref_detail["proxy_initial"], ref_detail["proxy_final"]])
            self.assertEqual(row["step_sizes"][0], ref_detail["eta"])
            if prev_loss is not None:
                self.assertLess(row["proxy"][-1], prev_loss)
            prev_loss = row["proxy"][-1]
            if cap == 1:
                self.assertTrue(torch.equal(ref_out, out))
                self.assertTrue(torch.equal(a170_out, out))
                self.assertEqual(ref_counts, cts)
                self.assertEqual(a170_counts, cts)
        out.sum().backward()
        torch.testing.assert_close(q.grad, torch.ones_like(q))

    def test_k1_bit_exact_parity_and_depth_progression_masked_inpainting(self):
        g = torch.Generator().manual_seed(271)
        rand = lambda: torch.randn((1, 3, 32, 32), generator=g)
        mask = (torch.rand((1, 1, 32, 32), generator=torch.Generator().manual_seed(2001000)) >= .7).float()
        op = MaskedLinear(mask)
        zaps = SimpleNamespace(device="cpu", dwt=OrthogonalDWT2D(level=3))
        clean = rand()
        q = rand().requires_grad_()
        residual = op.H(rand())
        alpha = torch.tensor(.55)

        ref_out, ref_detail, ref_counts = ref_r3.exact_diagonal_with_native_straight_through(
            zaps, op, clean, q, residual, alpha, .05, counters()
        )
        expected_m = int(mask.bool().expand_as(clean).sum())
        prev_loss = None
        for cap in (1, 2, 4, 8):
            out, row, cts = method.depth(zaps, op, clean, q, residual, alpha, .05, counters(), cap=cap)
            self.assertEqual(row["measurements"], expected_m)
            self.assertEqual(row["scalar"], ref_detail["scalar"])
            self.assertGreaterEqual(row["updates"], 1)
            self.assertTrue(all(a >= b - 1e-10 for a, b in zip(row["proxy"], row["proxy"][1:])))
            if prev_loss is not None:
                self.assertLessEqual(row["proxy"][-1], prev_loss + 1e-10)
            prev_loss = row["proxy"][-1]
            if cap == 1:
                self.assertTrue(torch.equal(ref_out, out))
                self.assertEqual(ref_counts, cts)
                self.assertEqual(row["proxy"][:2], [ref_detail["proxy_initial"], ref_detail["proxy_final"]])
        out.sum().backward()
        torch.testing.assert_close(q.grad, torch.ones_like(q))

    def test_operator_mask_and_seed_alignment_with_a114_and_a161_p0(self):
        truth = torch.linspace(-.4, .4, driver.FULL_M).reshape(1, 3, 256, 256)
        # 1. Gaussian deblurring matches A114 (61x61 sigma=3.0, measurement_seed=401000+i)
        gblur_case = dict(
            dataset="imagenet", task="gaussian_deblur", image_id="00000",
            seed=1000, measurement_seed=401000, mask_seed=None, sigma=.05,
            key="imagenet_gaussian_deblur_00000_s1000",
        )
        g_op = driver.p0.operator(gblur_case, "cpu", size=256)
        self.assertEqual((g_op.kernel_size, g_op.sigma), (61, 3.0))
        self.assertIsNone(getattr(g_op, "_mask_cache", None))
        _, g_meta, g_gate = driver.p0.observation(gblur_case, truth, op=g_op)
        self.assertEqual(g_meta["effective_measurements"], driver.FULL_M)
        self.assertEqual(g_gate["status"], "passed")
        # A114 generated CUDA noise. The preflight must load the archived tensor as-is.
        mean = g_op.H(truth)
        archived_y = mean + .05 * torch.randn(truth.shape, generator=torch.Generator().manual_seed(17))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "y.pt"
            torch.save({"y": archived_y}, path)
            gblur_case["frozen_y_archive"] = driver.paired.file_id(path)
            payload, meta, gate = driver.imagenet_observation(gblur_case, truth, op=g_op)
            self.assertTrue(torch.equal(payload["y"], archived_y))
            self.assertNotEqual(meta["y"]["sha256"], g_meta["y"]["sha256"])
            self.assertEqual(gate["status"], "passed")
            torch.save({"y": mean}, path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                driver.imagenet_observation(gblur_case, truth, op=g_op)

        # 2. Random inpainting matches A161 P0 e87e714d (70% missing, mask_seed=2001000+i, mseed=201000+i)
        inp_case = dict(
            dataset="imagenet", task="inpainting", image_id="00000",
            seed=1000, measurement_seed=201000, mask_seed=2001000, sigma=.05,
            key="imagenet_inpainting_00000_s1000",
        )
        i_op = driver.p0.operator(inp_case, "cpu", size=256)
        expected_mask = (
            torch.rand((1, 1, 256, 256), generator=torch.Generator(device="cpu").manual_seed(2001000),
                       device="cpu", dtype=torch.float32) >= .7
        ).float()
        self.assertTrue(torch.equal(i_op._mask_cache, expected_mask))
        i_tensors, i_meta, i_gate = driver.p0.observation(inp_case, truth, op=i_op)
        self.assertEqual(i_meta["effective_measurements"], int(expected_mask.bool().expand_as(truth).sum()))
        self.assertTrue(.28 <= float(expected_mask.mean()) <= .32)
        self.assertEqual(i_gate["status"], "passed")
        self.assertTrue(torch.equal(i_tensors["mask"], expected_mask))

    def test_reference_archive_hashes_and_configuration_checks(self):
        from PIL import Image

        ref = driver.reference()
        repo = driver.PROJECTS.parent
        env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
        for task, data in ref.items():
            archive = data["archive_commit"]
            for name, expected in data["sources"].items():
                historical = subprocess.check_output(["git", "-C", repo, "show", f"{archive}:{name}"], env=env)
                self.assertEqual(hashlib.sha256(historical).hexdigest(), expected)
                if name.endswith("/observation.json"):
                    key = Path(name).parent.name
                    observation = json.loads(historical)
                    self.assertEqual(
                        data["cases"][key.split("_")[-2]]["y_archive"],
                        {name: observation[name] for name in ("path", "sha256")},
                    )
            self.assertEqual(tuple(data["cases"]), driver.IMAGES)

        manifest = driver.paired.protocol.read(driver.paired.MANIFEST)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for image in driver.IMAGES:
                Image.new("RGB", (256, 256)).save(root / f"{image}.png")
            args = SimpleNamespace(imagenet_dir=root, a171_a114_parent=root)
            with patch.object(driver.paired, "file_id", side_effect=lambda p, sha: dict(path=str(p), sha256=sha)):
                gblur, inpaint = driver.configured_cells(args, manifest, driver.PRESETS)
                self.assertEqual(gblur["task"], "gaussian_deblur")
                self.assertEqual(inpaint["task"], "inpainting")
                self.assertEqual(gblur["sampler"]["lr"], .001)
                self.assertEqual(gblur["sampler"]["zeta_init"], .2)
                self.assertEqual(inpaint["sampler"]["lr"], .001)
                self.assertEqual(inpaint["sampler"]["zeta_init"], .1)
                self.assertEqual(tuple(c["image_id"] for c in gblur["cases"]), driver.IMAGES)
                self.assertEqual(tuple(c["image_id"] for c in inpaint["cases"]), driver.IMAGES)
                self.assertEqual((gblur["cases"][0]["seed"], gblur["cases"][0]["measurement_seed"],
                                  gblur["cases"][0]["mask_seed"]), (1000, 401000, None))
                self.assertEqual((inpaint["cases"][0]["seed"], inpaint["cases"][0]["measurement_seed"],
                                  inpaint["cases"][0]["mask_seed"]), (1000, 201000, 2001000))
                self.assertEqual(
                    gblur["cases"][0]["frozen_y_archive"],
                    dict(path=str(root / "observations/imagenet_gaussian_deblur_00000_s1000/y.pt"),
                         sha256=ref["gaussian_deblur"]["cases"]["00000"]["y_archive"]["sha256"]),
                )
                self.assertNotIn("frozen_y_archive", inpaint["cases"][0])

                manifest["imagenet"]["images"]["00000"] = "wrong-sha"
                with self.assertRaisesRegex(ValueError, "historical identity"):
                    driver.configured_cells(args, manifest, driver.PRESETS)

    def test_real_shared_prefix_and_five_arm_fork_both_tasks(self):
        model = fixture.SyntheticScore()
        model.sqrt_alphas_cumprod = model.alphas_cumprod.sqrt()
        model.sqrt_one_minus_alphas_cumprod = (1 - model.alphas_cumprod).sqrt()
        truth = torch.linspace(-.3, .3, driver.FULL_M).reshape(1, 3, 256, 256)
        grid = driver.paired.protocol.grid()[::-1]
        ref = driver.reference()

        for task in driver.TASKS:
            proto = dict(driver.paired.protocol.config(task), img_size=256)
            case = dict(
                dataset="imagenet", task=task, grid=grid, image_id="00000", seed=1000,
                measurement_seed=(401000 if task == "gaussian_deblur" else 201000),
                mask_seed=(2001000 if task == "inpainting" else None),
                key=f"imagenet_{task}_00000_s1000", sigma=.05,
                a171_reference=ref[task]["cases"]["00000"],
            )
            if task == "gaussian_deblur":
                op = Linear(.2 + truth.square())
                mask = None
                effective = driver.FULL_M
            else:
                mask = (torch.rand((1, 1, 256, 256), generator=torch.Generator().manual_seed(2001000)) >= .7).float()
                op = MaskedLinear(mask)
                effective = int(mask.bool().expand_as(truth).sum())
            y = op.H(truth) + .05 * torch.randn(truth.shape, generator=torch.Generator().manual_seed(91))
            cell = dict(name=f"imagenet_{task}", dataset="imagenet", task=task, sampler=proto,
                        cases=[case], replay=None, scalar_replay=None)
            adapter = driver.DepthCompleteCase(cell, case)
            adapter.operator = lambda *args, _op=op, **kwargs: _op
            with TemporaryDirectory() as tmp, patch.object(
                driver.p0, "metrics", return_value=dict(psnr=22., ssim=.6, lpips=.3, raw_mse=.02)
            ):
                root = Path(tmp)
                row = driver.p0.sample_case(
                    case, root, truth, dict(y=y, mask=mask), model,
                    dict(effective_measurements=effective), experiment=adapter,
                )
                self.assertEqual(row["counts"]["prefix"]["forwards"], 270)
                self.assertEqual(row["counts"]["prefix"]["optimizer_backward_completed"], 9)
                self.assertEqual(set(row["arms"]), set(driver.ARMS))
                self.assertEqual(sum(row["counts"][a]["forwards"] for a in driver.ARMS), 30 * 5)
                self.assertEqual(sum(row["counts"][a]["input_vjp_attempts"] for a in driver.ARMS), 0)
                self.assertEqual(sum(row["counts"][a]["input_jvp_attempts"] for a in driver.ARMS), 0)
                self.assertTrue(all(x["matched"] for x in row["pairing"]["suffix_rng_by_arm"].values()))
                self.assertGreater(adapter.work["K8"]["updates"], adapter.work["K1"]["updates"])
                self.assertEqual(adapter.work["K0"]["updates"], 0)

                # Verify representative PNG export via finish_case (mocking historical anchor metrics)
                if task == "gaussian_deblur":
                    case["a171_reference"] = dict(metrics=dict(
                        K0=dict(psnr=22., ssim=.6, lpips=.3),
                        K1=dict(psnr=22., ssim=.6, lpips=.3),
                    ))
                else:
                    case["a171_reference"] = dict(k1_minus_k0=dict(psnr=0., ssim=0., lpips=0., raw_mse=0.))
                (root / "cases" / case["key"]).mkdir(parents=True, exist_ok=True)
                driver.finish_case(root, cell, row, adapter)
                for arm in driver.ARMS:
                    png = root / "representative" / f"imagenet_{task}_00000_{arm}.png"
                    self.assertTrue(png.is_file() and png.stat().st_size > 0)

    def test_complete_and_incomplete_exports(self):
        # 1. Incomplete export keeps full 100-row schema
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            status = dict(status="incomplete", pin=driver.PARENT, wall_seconds=1.,
                          phase="reconstruct_case", case="imagenet_gaussian_deblur_00000_s1000",
                          error="Test failure")
            driver.summarize(root, status, [], {})
            with (root / "paired_per_image.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), driver.PAIR_FIELDS)
                self.assertEqual(len(list(reader)), 100)
            self.assertIn("Gate failed at reconstruct_case", (root / "SUMMARY.txt").read_text())

        # 2. Complete export reports all 100 rows, wins/10, median deltas and summary.json
        rows = []
        for task in driver.TASKS:
            for image in driver.IMAGES:
                arms, counts, work = {}, {}, {}
                for idx, arm in enumerate(driver.ARMS):
                    gain = .2 * idx if task == "gaussian_deblur" else .001 * idx
                    arms[arm] = dict(
                        metrics=dict(psnr=20. + gain, ssim=.6 + .01 * idx, lpips=.4 - .01 * idx, raw_mse=.03),
                        suffix_seconds=1. + .02 * idx,
                        method_equivalent_seconds=10. + .02 * idx,
                        method_equivalent_forwards=300,
                        method_equivalent_optimizer_backwards=10,
                    )
                    counts[arm] = dict(base_H_actions=91 + 30 * idx, base_adjoint_actions=30 + 30 * idx,
                                       input_vjp_attempts=0, input_jvp_attempts=0)
                    work[arm] = dict(cap=driver.CAPS.get(arm, 0), updates=30 * driver.CAPS.get(arm, 0))
                rows.append(dict(
                    case=dict(dataset="imagenet", task=task, image_id=image),
                    status="complete",
                    arms=arms,
                    counts=counts,
                    work=work,
                ))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            status = dict(status="complete", pin=driver.PARENT, wall_seconds=12.5)
            driver.summarize(root, status, rows, {})
            with (root / "paired_per_image.csv").open() as handle:
                data = list(csv.DictReader(handle))
            self.assertEqual(len(data), 100)
            summary = (root / "SUMMARY.txt").read_text()
            self.assertIn("A171 ImageNet depth complete | complete | 20/20 cases | ", summary)
            self.assertIn("10/10 wins", summary)
            self.assertIn("joint_screen_met", summary)
            payload = json.loads((root / "summary.json").read_text())
            self.assertEqual(payload["completed_cases"], 20)
            self.assertEqual(payload["output_rows"], 100)
            self.assertAlmostEqual(payload["tasks"]["gaussian_deblur"]["K8"]["vs_K0"]["psnr"]["mean"], .8)
            self.assertEqual(payload["tasks"]["gaussian_deblur"]["K8"]["screen"], "joint_screen_met")
            self.assertEqual(payload["tasks"]["inpainting"]["K8"]["screen"], "joint_screen_not_met")
