"""Exercise local disposable Git repositories and Python stub for A171 delivery."""
import shutil
import subprocess
from unittest import TestCase

from utils import diag_a171_imagenet_depth_complete as driver
from utils import test_a161_scalar_anchor_delivery as shared

LAUNCH = "projects/run_a171_imagenet_depth.sh"
SYNC = "projects/utils/sync_a161_scalar_anchor.sh"
HEADER = "A171 ImageNet depth complete | complete | 20/20 cases | pin=test"


class A171DeliveryTests(TestCase):
    git = shared.DeliveryTests.git
    invoke = shared.DeliveryTests.invoke
    assert_success = shared.DeliveryTests.assert_success
    setUp = shared.DeliveryTests.setUp

    def test_result_whitelist_conflict_and_transport_recovery(self):
        run = self.root / "20261214T180000Z-a171Test"
        run.mkdir()
        (run / "representative").mkdir()
        selected = {"SUMMARY.txt", "summary.json", "paired_per_image.csv"}
        for task in driver.TASKS:
            for arm in driver.ARMS:
                selected.add(f"representative/imagenet_{task}_00000_{arm}.png")
        for name in selected | {
            "status.json",
            "prefix.pt",
            "run.log",
            "representative/imagenet_gaussian_deblur_00001_K8.png",
        }:
            (run / name).write_text(HEADER + "\n" if name == "SUMMARY.txt" else name)
        args = dict(FAIL_TRANSPORT="22,443", EXPECTED_TIMEOUT="180", INJECT_RACE="1")
        sync = shared.REPO / SYNC
        self.assert_success(self.invoke(sync, run, "imagenet-depth-complete", **args))
        trace = self.trace.read_text().splitlines()
        self.assertEqual(trace[:4], ["fetch 22", "fetch 443", "fetch https", "push https"])
        self.assertEqual(trace.count("push https"), 2)
        prefix = f"synced_results/diag_a171_imagenet_depth_complete/{run.name}"
        actual = self.git("-C", self.remote, "ls-tree", "-r", "--name-only", shared.RESULTS).splitlines()
        self.assertEqual(set(actual), {"kept.txt", *(f"{prefix}/{name}" for name in selected)})
        self.assert_success(self.invoke(sync, run, "imagenet-depth-complete", **args))
        (run / "paired_per_image.csv").write_text("changed\n")
        self.assertEqual(self.invoke(sync, run, "imagenet-depth-complete", **args).returncode, 65)
        (run / "SUMMARY.txt").write_text("A171 incomplete\n")
        self.trace.write_text("")
        self.assertNotEqual(self.invoke(sync, run, "imagenet-depth-complete", **args).returncode, 0)
        self.assertEqual(self.trace.read_text(), "")
        self.assertEqual(self.git("-C", self.source, "status", "--porcelain"), "")

    def test_launcher_pin_gpu_cpu_and_exit_status(self):
        for name in (LAUNCH, SYNC):
            dest = self.source / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(shared.REPO / name, dest)
            self.assertEqual(subprocess.run(["bash", "-n", dest]).returncode, 0)
        self.git("-C", self.source, "add", LAUNCH, SYNC)
        self.git("-C", self.source, "commit", "-qm", "A171 fixture")
        pin = self.git("-C", self.source, "rev-parse", "HEAD")
        worktree = self.root / "detached"
        self.git("-C", self.source, "worktree", "add", "--detach", worktree, pin)
        python = self.root / "python-stub"
        python.write_text(
            "#!/usr/bin/env bash\n"
            "[[ $3 == imagenet-depth-complete && ${10} == imagenet-gblur-inpaint ]] || exit 99\n"
            "echo \"$4=$CUDA_VISIBLE_DEVICES\"\n"
            "if [[ $4 == preflight ]]; then exit \"${PREFLIGHT_EXIT:-0}\"; fi\n"
            f"printf \"{HEADER}\\n\" > \"$6/SUMMARY.txt\"\n"
            "printf \"{}\\n\" > \"$6/summary.json\"\n"
            "echo csv > \"$6/paired_per_image.csv\"\n"
            "mkdir \"$6/representative\"\n"
            "for task in gaussian_deblur inpainting; do\n"
            "  for arm in K0 K1 K2 K4 K8; do echo png > \"$6/representative/imagenet_${task}_00000_${arm}.png\"; done\n"
            "done\n"
            "exit \"${RUN_EXIT:-0}\"\n"
        )
        python.chmod(0o755)
        self.env.pop("A171_GPU", None)
        args = dict(A161_ANCHOR_PYTHON=str(python), FAIL_TRANSPORT="22,443,https", EXPECTED_TIMEOUT="180")
        for label, code, env in (
            ("preflight", 17, dict(PREFLIGHT_EXIT="17")),
            ("cuda", 42, dict(RUN_EXIT="42", A171_GPU="4")),
            ("uuid", 0, dict(A171_GPU="GPU-12345678-abcd-ef01-2345-6789abcdef01")),
            ("success", 0, {}),
        ):
            self.trace.write_text("")
            result = self.invoke(worktree / LAUNCH, pin, A171_OUTPUT=str(self.root / label), **args, **env)
            self.assertEqual(result.returncode, code, result.stdout + result.stderr)
            self.assertIn("preflight=\n", result.stdout)
            if label != "preflight":
                device = env.get("A171_GPU", "1")
                self.assertIn(f"run={device}\n", result.stdout)
            self.assertEqual("WARNING A171 result push failed" in result.stderr, code == 0)
            self.assertEqual(bool(self.trace.read_text()), code == 0)
        self.assertEqual(self.invoke(worktree / LAUNCH, self.base, **args).returncode, 1)
