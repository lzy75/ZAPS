"""CPU-only checks for the A170 solver, native sampler, references and export."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from modules.wavelet import OrthogonalDWT2D
from utils import a170_motion as method
from utils import diag_a170_mechanism_ablation as driver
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


class MechanismTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_frame_metrics_with_three_channels_and_db4_details(self):
        wave = OrthogonalDWT2D(level=3)
        clean = torch.zeros((1, 3, 32, 32))
        truth = torch.ones_like(clean) * .3
        residual = torch.full_like(truth, .2)
        row = method.frame_metrics(wave, clean, truth, residual, .10)
        self.assertEqual(row["measurements"], 3*32*32)
        self.assertEqual(row["hf_coefficients"], 3*(32*32-4*4))
        self.assertAlmostEqual(row["residual_ratio"], 4., places=6)
        self.assertLess(row["hf_detail_mse"], 1e-12)
        packed = torch.zeros_like(clean)
        packed[0, 2, 12, 12] = 2.
        details = method.frame_metrics(wave, wave.synthesis(packed), clean, residual, .10)
        self.assertAlmostEqual(details["hf_detail_mse"], 4 / row["hf_coefficients"], places=7)

    def test_actual_k1_uses_unshrunk_target_below_noise_floor(self):
        zaps = SimpleNamespace(dwt=OrthogonalDWT2D())
        clean = torch.zeros((1, 3, 16, 16))
        q = torch.randn(clean.shape, generator=torch.Generator().manual_seed(7)).requires_grad_()
        points, outputs = {}, {}
        for arm in ("original", "one"):
            point = points[arm] = {}
            outputs[arm], data, _ = method.ffhq_update(arm, zaps, Linear(1.), clean, q, q.detach()*.02,
                                                        torch.tensor(.81), counters(), point)
            self.assertEqual((data["scalar"]["weight"], data["scalar"]["gamma"]), (point["w_t"], point["gamma_t"]))
        self.assertEqual(points["original"]["gram"], points["one"]["gram"])
        self.assertEqual(points["original"]["w_t"], 0.)
        self.assertEqual(points["one"]["w_t"], 1.)
        self.assertEqual(torch.count_nonzero(outputs["original"]), 0)
        self.assertGreater(torch.count_nonzero(outputs["one"]), 0)
        outputs["one"].sum().backward()
        torch.testing.assert_close(q.grad, torch.ones_like(q))

    def test_k1_replays_a164_and_budgets_can_take_eight_steps(self):
        g = torch.Generator().manual_seed(170)
        rand = lambda: torch.randn((1, 3, 16, 16), generator=g)
        zaps = SimpleNamespace(device="cpu", dwt=OrthogonalDWT2D())
        args = (zaps, Linear(rand().abs()+.1), rand(), rand(), rand(), torch.tensor(.43), .05)
        old, prior, old_counts = driver.runtime.anchored_update(None)(*args, counters())
        for cap in (1, 2, 4, 8):
            new, row, counts = method.depth(*args, counters(), cap=cap, pixels=False)
            self.assertEqual(row["updates"], cap)
            self.assertEqual(row["stop"], "budget_exhausted")
            self.assertTrue(all(a > b for a,b in zip(row["proxy"], row["proxy"][1:])))
            self.assertEqual(row["proxy"][:2], [prior["proxy_initial"], prior["proxy_final"]])
            self.assertEqual(row["step_sizes"][0], prior["eta"])
            if cap == 1:
                self.assertTrue(torch.equal(old, new))
                self.assertEqual(old_counts, counts)

    def test_pixels_real_path_updates_outside_mask_and_uses_no_wavelet(self):
        identity = lambda x: x
        zaps = SimpleNamespace(device="cpu", dwt=SimpleNamespace(analysis=identity, synthesis=identity))
        q = torch.tensor([[[[1., 0.]]]])
        r = torch.tensor([[[[1., 2.]]]])
        args = (zaps, Linear(torch.tensor([1., 2.])), torch.zeros_like(q), q, r, torch.tensor(1.), .05)
        masked, diag, _ = method.depth(*args, counters(), cap=1, pixels=False)
        with patch.object(zaps.dwt, "analysis", side_effect=AssertionError("pixel basis called DWT")), \
                patch.object(zaps.dwt, "synthesis", side_effect=AssertionError("pixel basis called inverse DWT")):
            pixels, full, counts = method.depth(*args, counters(), cap=1, pixels=True)
        self.assertEqual(masked[..., 1].item(), 0.)
        self.assertGreater(pixels[..., 1].item(), 0.)
        self.assertLess(full["proxy"][-1], diag["proxy"][-1])
        self.assertEqual((diag["support_size"], full["support_size"]), (1, 2))
        self.assertEqual(counts, dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=1))
        _, zero, _ = method.depth(*args[:4], r*0, *args[5:], counters(), cap=8, pixels=True)
        self.assertEqual((zero["stop"], zero["updates"]), ("zero_projected_gradient", 0))

    def test_real_shared_sampler_and_pairing_for_both_groups(self):
        model = fixture.SyntheticScore()
        model.sqrt_alphas_cumprod = model.alphas_cumprod.sqrt()
        model.sqrt_one_minus_alphas_cumprod = (1-model.alphas_cumprod).sqrt()
        truth = torch.linspace(-.3, .3, driver.M).reshape(1, 3, 256, 256)
        operator = Linear(.2 + truth.square())
        proto = driver.runtime.native.rules.configuration(driver.TASK)
        grid = driver.paired.protocol.grid()[::-1]
        for dataset, sigma, image in (("ffhq", .1, "00020"), ("imagenet", .05, "00000")):
            y = operator.H(truth) + sigma * torch.randn(truth.shape, generator=torch.Generator().manual_seed(91))
            case = dict(dataset=dataset, task=driver.TASK, grid=grid, image_id=image, seed=1000+int(image),
                        key=dataset, sigma=sigma)
            prefix = driver.runtime.native.train_prefix(model, operator, y, case, config=proto)
            entry = prefix["entry"]
            if dataset == "ffhq":
                case["a170_reference"] = dict(initial=driver.a157_tensor_id(entry["initial"]), entry_rng=driver.rng_hashes(
                    entry["cpu_rng"], entry["cuda_rng"], driver.a157_tensor_id))
            else:
                ids = driver.rng_hashes(entry["cpu_rng"], entry["cuda_rng"], driver.p0.tensor_id)
                case["a170_reference"] = dict(initial_sha256=driver.p0.tensor_id(entry["initial"])["sha256"],
                                             entry_cpu_rng_sha256=ids["cpu"], entry_cuda_rng_sha256="")
            adapter = driver.MotionCase(dict(dataset=dataset, sampler=proto), case)
            adapter.operator = lambda *args, **kwargs: operator
            with TemporaryDirectory() as tmp, patch.object(driver.p0, "metrics", return_value=dict(
                    psnr=20., ssim=.5, lpips=.2, raw_mse=.1)):
                root = Path(tmp)
                row = driver.p0.sample_case(case, root, truth, dict(y=y, mask=None), model,
                                            dict(effective_measurements=driver.M), experiment=adapter)
                self.assertTrue(row["pairing"]["parent_prefix_diagnostic"]["matched"])
                self.assertTrue(all(x["matched"] for x in row["pairing"]["suffix_rng_by_arm"].values()))
                self.assertEqual(set(row["arms"]), set(driver.ARMS[dataset]))
                self.assertEqual(sum(row["counts"][a]["forwards"] for a in row["arms"]), 30 * len(adapter.arms))
                if dataset == "ffhq":
                    self.assertEqual(len((root/"one_K1_frames.jsonl").read_text().splitlines()), 30)
                    self.assertTrue(all(p["a170_frame"]["w_t"] == 1. for p in adapter.traces["one_K1"]))
                else:
                    self.assertEqual(row["counts"]["pixel_K1"]["dwt_analysis"], 30)
                    self.assertGreater(row["counts"]["K1"]["dwt_analysis"], 30)

    def test_source_hashes_orders_and_a157_measurement(self):
        ref = driver.reference()
        repo = driver.PROJECTS.parent
        for dataset, data in ref.items():
            archive = data["archive_commit"]
            for name, expected in data["sources"].items():
                historical = subprocess.check_output(["git", "-C", repo, "show", f"{archive}:{name}"])
                self.assertEqual(hashlib.sha256(historical).hexdigest(), expected)
            self.assertEqual(tuple(data["cases"]), driver.IDS[dataset])
        case = dict(sigma=.1, measurement_seed=157020, a157_observation_path="/nonexistent/a157.pt")
        truth = torch.zeros((1, 3, 256, 256))
        normal = torch.randn(truth.shape, generator=torch.Generator().manual_seed(157020))
        case["a170_reference"] = dict(standard_noise=driver.a157_tensor_id(normal),
                                     observation=driver.a157_tensor_id(.1 * normal))
        with patch.object(driver.runtime, "make_operator", return_value=Linear(1.)):
            y, metadata = driver.observation(case, truth, None, "cpu", {})
            self.assertEqual(metadata["effective_measurements"], driver.M)
            self.assertTrue(torch.equal(y["y"], .1*normal))
            case["measurement_seed"] += 1
            with self.assertRaisesRegex(ValueError, "standard noise fingerprint"):
                driver.observation(case, truth, None, "cpu", {})

    def test_configuration_pairs_frozen_assets_and_rejects_identity_drift(self):
        from PIL import Image

        manifest = driver.paired.protocol.read(driver.paired.MANIFEST)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for image in (*driver.IDS["ffhq"], *driver.IDS["imagenet"]):
                Image.new("RGB", (256, 256)).save(root / f"{image}.png")
            args = SimpleNamespace(motion_parent=root/"a114", motion_kernel=None,
                                   ffhq_motion_kernel=None, a157_parent=root/"a157",
                                   imagenet_dir=root, ffhq_dir=root)

            def identify(path, sha):
                if Path(path) == driver.a162.REFERENCE:
                    return driver.p0.file_id(path, sha)
                return dict(path=str(path), sha256=sha)

            with patch.object(driver.paired, "file_id", side_effect=identify):
                ffhq, imagenet = driver.configured_cells(args, manifest, driver.PRESETS)
                for cell in (ffhq, imagenet):
                    self.assertEqual(tuple(case["image_id"] for case in cell["cases"]), driver.IDS[cell["dataset"]])
                    self.assertEqual({case["kernel_sha256"] for case in cell["cases"]}, {cell["kernel"]["sha256"]})
                first, last = imagenet["cases"][0], imagenet["cases"][-1]
                self.assertEqual((first["seed"], last["seed"], first["sigma"]), (1000, 1009, .05))
                self.assertTrue(first["frozen_y_archive"]["path"].endswith(f"{first['key']}/y.pt"))
                self.assertTrue(ffhq["cases"][0]["a157_observation_path"].endswith(
                    "a157/cases/motion_deblur/motion_deblur_00020_n100_s157020/observation.pt"))
                manifest["imagenet"]["images"]["00000"] = "wrong image hash"
                with self.assertRaisesRegex(ValueError, "A164/A114 image identity"):
                    driver.configured_cells(args, manifest, driver.PRESETS)

    def test_exports_keep_failure_and_full_expected_grids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = driver.reference()["ffhq"]["cases"]["00020"]["case"]["key"]
            folder = root/"cases"/key
            folder.mkdir(parents=True)
            frame = dict(step=1, status="failed", hf_detail_mse=float("nan"), error="Nonfinite detail")
            (folder/"one_K1_frames.jsonl").write_text(json.dumps(frame) + "\n")
            status = dict(status="incomplete", pin=driver.PARENT, wall_seconds=1., phase="reconstruct_case",
                          case=key, error="Nonfinite detail")
            driver.summarize(root, status, [], {})
            with (root/"per_frame.csv").open() as file:
                reader = csv.DictReader(file)
                self.assertEqual(tuple(reader.fieldnames), driver.FRAME_FIELDS)
                frames = list(reader)
            self.assertEqual(len(frames), 180)
            self.assertEqual(len({(p["image_id"], p["arm"], p["step"]) for p in frames}), 180)
            failed = next(p for p in frames if p["status"] == "failed")
            self.assertEqual((failed["hf_detail_mse"], failed["error"]), ("nan", "Nonfinite detail"))
            with (root/"paired_per_image.csv").open() as file:
                reader = csv.DictReader(file)
                self.assertEqual(tuple(reader.fieldnames), driver.PAIR_FIELDS)
                self.assertEqual(len(list(reader)), 66)

    def test_complete_export_reports_paired_cost_and_no_rebound(self):
        rows = []
        for dataset, ids in driver.IDS.items():
            for image in ids:
                arms, counts, work = {}, {}, {}
                for arm in driver.ARMS[dataset]:
                    seconds = 2. if arm == "pixel_K1" else 1.
                    arms[arm] = dict(metrics=dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.1),
                                     method_equivalent_seconds=seconds)
                    counts[arm] = dict(base_H_actions=91, base_adjoint_actions=30)
                    work[arm] = dict(cap=driver.CAPS.get(arm, 0), updates=0)
                rows.append(dict(case=dict(dataset=dataset, image_id=image), status="complete",
                                 arms=arms, counts=counts, work=work))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for archived in driver.reference()["ffhq"]["cases"].values():
                folder = root/"cases"/archived["case"]["key"]
                folder.mkdir(parents=True)
                contents = "".join(json.dumps(dict(step=step, status="complete", residual_ratio=.5,
                                                   hf_detail_mse=.3))+"\n" for step in range(1, 31))
                for arm in driver.ARMS["ffhq"]:
                    (folder/f"{arm}_frames.jsonl").write_text(contents)
            status = dict(status="complete", pin=driver.PARENT, wall_seconds=1.)
            driver.summarize(root, status, rows, {})
            with (root/"paired_per_image.csv").open() as handle:
                data = list(csv.DictReader(handle))
            self.assertEqual(len(data), 66)
            pixel = [r for r in data if r["arm"] == "pixel_K1"]
            self.assertEqual({r["vs_K1_ratio_method_seconds"] for r in pixel}, {"2.0"})
            self.assertEqual({r["vs_K1_psnr"] for r in pixel}, {"0.0"})
            summary = (root/"SUMMARY.txt").read_text()
            self.assertIn("trajectory screen 0/3", summary)
            self.assertIn("complete | 13/13 cases", summary)
