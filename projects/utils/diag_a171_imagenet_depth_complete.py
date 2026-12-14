"""A171 ImageNet Gaussian deblurring + 70% random inpainting K=0,1,2,4,8 depth curves."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import mean, median

from utils import a171_depth as method
from utils import diag_a162_anchored_subband as a162
from utils import diag_a164_alpha_diag as a164

paired, p0, runtime = a162.paired, a162.p0, a162.runtime
require = paired.require
load_kernel, operator_ledger = paired.load_kernel, paired.operator_ledger
imagenet_artifacts, gate_summary = a164.imagenet_artifacts, a164.gate_summary
write = paired.protocol.write
PROJECTS = paired.PROJECTS

PARENT = "a29d378efa5f6942e444b1ce060ea9d7c53a8796"
P0 = "e87e714d248b6ecb9594c745416c5fe967f31570"
A114 = "45ca676dc4a91ed4f1fb9761fe714fcc10167497"
CARD = PROJECTS / "experiment_cards/A171_imagenet_depth_complete_v1.md"
REFERENCE = PROJECTS / "reports/20261214_a171_imagenet_depth_complete/paired_reference_v1.json"
PRESET = "imagenet-gblur-inpaint"
TASKS = ("gaussian_deblur", "inpainting")
PRESETS = {PRESET: (("imagenet", "gaussian_deblur"), ("imagenet", "inpainting"))}
IMAGES = a162.IMAGES
ARMS = ("K0", "K1", "K2", "K4", "K8")
CAPS = dict(K1=1, K2=2, K4=4, K8=8)
QUALITY = ("psnr", "ssim", "lpips", "raw_mse")
SIGMA = .05
STEPS = 30
FULL_M = 3 * 256 * 256
CONTROLS = dict(
    tasks=list(TASKS),
    arms=list(ARMS),
    caps=CAPS,
    sigma=SIGMA,
    support_mask="Wq != 0 (db4 level 3)",
    inpainting_mask_missing_probability=.7,
    gaussian_kernel=dict(size=61, sigma=3.0, padding=30),
    fp32_descent_eps=128,
)
SEED_OFFSETS = dict(gaussian_deblur=401000, inpainting=201000)
MASK_SEED_BASE = 2001000


def reference():
    data = paired.protocol.read(REFERENCE)
    require(
        data["gaussian_deblur"]["execution"] == A114
        and data["inpainting"]["execution"] == P0
        and all(tuple(data[t]["cases"]) == IMAGES for t in TASKS),
        "A171 reference execution or image order differs",
    )
    return data


def validate_identity(args, identity, git):
    require(
        args.preset == PRESET and git("rev-parse", "HEAD^") == PARENT,
        "A171 must be directly based on the frozen A170 execution commit",
    )
    identity.update(a170_parent=PARENT, p0_ancestor=P0, a114_protocol=A114)


def configured_cells(args, manifest, _presets):
    from PIL import Image

    ref = reference()
    grid = manifest["imagenet"]["grid"]
    require(grid == paired.protocol.grid()[::-1], "ImageNet parent grid differs")
    cells = []
    for task in TASKS:
        sampler = dict(paired.protocol.config(task), img_size=256)
        cases = []
        for image_id, archived in ref[task]["cases"].items():
            number = int(image_id)
            expected_sha = manifest["imagenet"]["images"][image_id]
            expected_seed = 1000 + number
            expected_mseed = SEED_OFFSETS[task] + number
            expected_mask_seed = MASK_SEED_BASE + number if task == "inpainting" else None
            require(
                archived["image_sha256"] == expected_sha
                and archived["seed"] == expected_seed
                and archived["measurement_seed"] == expected_mseed
                and archived.get("mask_seed") == expected_mask_seed
                and archived["sigma"] == SIGMA
                and archived["key"] == f"imagenet_{task}_{image_id}_s{expected_seed}",
                f"A171 historical identity or seed differs for {task}/{image_id}",
            )
            file = paired.file_id(Path(args.imagenet_dir) / f"{image_id}.png", expected_sha)
            with Image.open(file["path"]) as png:
                require(png.format == "PNG" and png.size == (256, 256), f"Unexpected image {file}")
                png.verify()
            case = dict(
                dataset="imagenet",
                task=task,
                image_id=image_id,
                image=file["path"],
                image_sha256=expected_sha,
                seed=expected_seed,
                measurement_seed=expected_mseed,
                mask_seed=expected_mask_seed,
                sigma=SIGMA,
                key=archived["key"],
                grid=grid,
                a171_reference=archived,
            )
            if task == "gaussian_deblur":
                archive = archived["y_archive"]
                parent = args.a171_a114_parent
                location = Path(parent) / "observations" / case["key"] / "y.pt" if parent else archive["path"]
                case["frozen_y_archive"] = paired.file_id(location, archive["sha256"])
            cases.append(case)
        cells.append(
            dict(
                name=f"imagenet_{task}",
                dataset="imagenet",
                task=task,
                sampler=sampler,
                kernel=None,
                cases=cases,
                replay=None,
                scalar_replay=None,
            )
        )
    return cells


def imagenet_observation(case, truth, *, op):
    if case["task"] == "gaussian_deblur":
        return a162.a114_observation(truth, op, case["frozen_y_archive"])

    payload, meta, gate = p0.observation(case, truth, op=op)
    expected_y = case["a171_reference"]["observation_sha256"]
    require(
        meta["y"]["sha256"] == expected_y,
        f"Historical observation y tensor differs for {case['key']}: {meta['y']['sha256']} != {expected_y}",
    )
    meta["historical_y_verified"] = True
    return payload, meta, gate


def prepare(args, root, gates, execution, identity):
    require(shutil.disk_usage(root).free >= 3 * 1024**3, "Need at least 3 GiB for A171 artifacts")
    paired.prepare_paired(
        args,
        root,
        gates,
        execution,
        identity,
        PRESETS,
        CARD,
        dict(a171=CONTROLS, reference=paired.file_id(REFERENCE)),
        configure=configured_cells,
        imagenet_observer=imagenet_observation,
    )


class DepthCompleteCase(runtime.PresetCase):
    def __init__(self, cell, case):
        super().__init__(cell, case, None)
        self.case = case
        self.task = cell["task"]
        self.arch = case["a171_reference"]
        shift = (int(case["image_id"]) + (self.task == "inpainting")) % len(ARMS)
        self.arms = ARMS[shift:] + ARMS[:shift]
        self.work = {}

    @staticmethod
    def native_arm(arm):
        return runtime.PresetCase.native_arm("scalar" if arm in ("scalar", "K0") else "K1")

    def diagonal(self, arm):
        return None

    def response_update(self, arm):
        if arm == "K0":
            return None

        def update(*args, clean_response):
            return method.depth(*args, cap=CAPS[arm])

        return update

    def check_quality(self, quality, journal, record):
        if any(not math.isfinite(v) for v in quality.values()):
            journal.setdefault("failed_quality", {})[journal["phase"]] = {
                k: v if math.isfinite(v) else str(v) for k, v in quality.items()
            }
            write(record, journal)
            raise ValueError("Nonfinite terminal quality")

    def verify_suffix(self, arm, trace, counts, observation):
        effective = observation["effective_measurements"]
        if self.task == "gaussian_deblur":
            require(effective == FULL_M, f"Unexpected gaussian_deblur measurements: {effective}")
        else:
            require(.28 * FULL_M <= effective <= .32 * FULL_M, f"Unexpected inpainting measurements: {effective}")

        if arm == "K0":
            count = super().verify_suffix("scalar", trace, counts, observation)
            self.work[arm] = dict(cap=0, updates=0, gradients=0, lines=0, stops={"K0": STEPS})
            return count

        cap = CAPS[arm]
        p0.verify_trace(self.native_arm("K0"), [dict(pt, status="CLOSED_SCALAR") for pt in trace], self.grid, effective)
        stops = Counter()
        for pt in trace:
            pt["support_size"] = int(pt["support_size"])
            k, gradients, lines = (pt[n] for n in ("updates", "gradients", "lines"))
            stop = pt["stop"]
            require(
                pt["cap"] == cap
                and pt["measurements"] == effective
                and 0 <= k <= cap
                and gradients == k + (stop != "budget_exhausted")
                and lines == k + (stop == "zero_curvature")
                and ((k == cap) == (stop == "budget_exhausted"))
                and len(pt["proxy"]) == k + 1
                and len(pt["step_sizes"]) == k
                and all(math.isfinite(e) and e > 0 for e in pt["step_sizes"])
                and 0 <= pt["support_size"] <= FULL_M,
                f"A171 depth executed a different budget, basis or stop for {self.task}/{arm}",
            )
            stops[stop] += 1
        work = {k: sum(pt[k] for pt in trace) for k in ("updates", "gradients", "lines")}
        n, g, l, k = len(trace), work["gradients"], work["lines"], work["updates"]
        expected = dict(
            base_H_actions=4 * n + l + k + 1,
            base_adjoint_actions=n + g,
            dwt_analysis=2 * n + g,
            dwt_synthesis=2 * n + l + k,
            physical_vjp_attempts=0,
            physical_vjp_completed=0,
        )
        require(all(counts[key] == value for key, value in expected.items()), f"A171 depth ledger differs: {counts} vs {expected}")
        self.work[arm] = dict(
            cap=cap,
            **work,
            stops=dict(stops),
            masked_out=sum(FULL_M - pt["support_size"] for pt in trace),
        )
        return k


def sampler_adapter(cell, case, config, parent_prefix):
    require(
        parent_prefix is None and config["a171"] == json.loads(json.dumps(CONTROLS)),
        "Unexpected A171 sampler controls",
    )
    return DepthCompleteCase(cell, case)


def replay_delta(candidate_metrics, reference_metrics, expected_delta):
    limits = {k: 2 * v for k, v in paired.REPLAY_LIMITS.items()}
    errors = {
        metric: abs((candidate_metrics[metric] - reference_metrics[metric]) - value)
        for metric, value in expected_delta.items()
    }
    return dict(errors=errors, limits=limits, passed=all(error <= limits[k] for k, error in errors.items()))


def finish_case(root, cell, row, adapter):
    case = row["case"]
    arch = case["a171_reference"]
    row["work"] = adapter.work
    if case["task"] == "gaussian_deblur":
        if arch.get("metrics"):
            row["historical_replay"] = {
                arm: paired.replay(row["arms"][arm]["metrics"], arch["metrics"][arm])
                for arm in ("K0", "K1")
            }
        else:
            row["historical_replay"] = {}
    else:
        row["historical_replay"] = {
            "K1_minus_K0": replay_delta(
                row["arms"]["K1"]["metrics"],
                row["arms"]["K0"]["metrics"],
                arch["k1_minus_k0"],
            )
        }
    write(root / "cases" / case["key"] / "run.json", row)
    require(
        all(result["passed"] for result in row["historical_replay"].values()),
        f"Historical anchor replay differs for {case['key']}: {row['historical_replay']}",
    )
    paired.finish_case(root, cell, row, adapter)


def verify_budget(rows, total):
    require(
        [(row["case"]["task"], row["case"]["image_id"]) for row in rows]
        == [(task, image) for task in TASKS for image in IMAGES]
        and total["forwards"] == total["forward_attempts"] == 8400
        and total["optimizer_backward_attempts"] == total["optimizer_backward_completed"] == 280
        and total["input_vjp_attempts"] == total["input_jvp_attempts"] == 0,
        "A171 panel or model budget differs",
    )


def summary_row(row):
    return row


PAIR_FIELDS = (
    "dataset", "task", "image_id", "arm", "status", "case_status", "error", "sigma", "seed",
    "measurement_seed", "mask_seed", "effective_measurements", "image_sha256", "observation_sha256",
    "mask_sha256", "initial_sha256", "entry_cpu_rng_sha256", "entry_cuda_rng_sha256",
    "final_cpu_rng_sha256", "final_cuda_rng_sha256", "prefix_sha256", "historical_replay",
    *QUALITY, "physical_rmse", "timing_status", "gpu_uuid", "prefix_seconds", "suffix_seconds",
    "method_seconds", "method_forwards", "method_backwards", "method_input_vjp", "method_input_jvp",
    "suffix_H", "suffix_Ht", "suffix_dwt_analysis", "suffix_dwt_synthesis", "cap", "updates",
    "gradients", "lines", "masked_out", "stops", "reference_arm", *(f"delta_{m}" for m in QUALITY),
    "delta_method_seconds", "ratio_method_seconds", *(f"vs_K1_{m}" for m in QUALITY),
    "vs_K1_ratio_method_seconds",
)


def csv_write(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def pair_rows(rows, cfg):
    attempts = {(r["case"]["task"], r["case"]["image_id"]): r for r in rows}
    configured = {(case["task"], case["image_id"]): case for cell in cfg.get("cells", []) for case in cell["cases"]}
    for task in TASKS:
        for image in IMAGES:
            key = (task, image)
            row = attempts.get(key, {})
            case = row.get("case", configured.get(key, {}))
            pair = row.get("pairing", {})
            arms = row.get("arms", {})
            obs = row.get("observation", case.get("observation", {}))
            replay_info = row.get("historical_replay", {})
            for arm in ARMS:
                ran = arms.get(arm, {})
                failed = row.get("status") == "failed" and row.get("phase") == arm
                status = "complete" if ran else "failed" if failed else "not_reached"
                actual = row.get("counts", {}).get(arm, {})
                if task == "gaussian_deblur":
                    replay_passed = replay_info.get(arm, {}).get("passed")
                else:
                    replay_passed = replay_info.get("K1_minus_K0", {}).get("passed") if arm in ("K0", "K1") else None
                point = dict(
                    dataset="imagenet",
                    task=task,
                    image_id=image,
                    arm=arm,
                    status=status,
                    case_status=row.get("status", "not_reached"),
                    error=row.get("traceback"),
                    sigma=SIGMA,
                    seed=case.get("seed"),
                    measurement_seed=case.get("measurement_seed"),
                    mask_seed=case.get("mask_seed"),
                    effective_measurements=obs.get("effective_measurements"),
                    image_sha256=case.get("image_sha256"),
                    observation_sha256=(obs.get("y") or {}).get("sha256"),
                    mask_sha256=(obs.get("mask") or {}).get("sha256"),
                    initial_sha256=(pair.get("initial_noise") or {}).get("sha256"),
                    entry_cpu_rng_sha256=(pair.get("entry_cpu_rng") or {}).get("sha256"),
                    entry_cuda_rng_sha256=":".join(d["sha256"] for d in pair.get("entry_cuda_rng", [])),
                    final_cpu_rng_sha256=(pair.get("suffix_rng_by_arm", {}).get(arm, {}).get("cpu") or {}).get("sha256"),
                    final_cuda_rng_sha256=":".join(
                        d["sha256"] for d in pair.get("suffix_rng_by_arm", {}).get(arm, {}).get("cuda", [])
                    ),
                    prefix_sha256=pair.get("prefix_artifact"),
                    historical_replay=replay_passed,
                    timing_status=row.get("timing_status"),
                    gpu_uuid=row.get("device_uuid"),
                    prefix_seconds=row.get("prefix_seconds"),
                    suffix_seconds=ran.get("suffix_seconds"),
                    method_seconds=ran.get("method_equivalent_seconds"),
                    method_forwards=ran.get("method_equivalent_forwards"),
                    method_backwards=ran.get("method_equivalent_optimizer_backwards"),
                    method_input_vjp=actual.get("input_vjp_attempts"),
                    method_input_jvp=actual.get("input_jvp_attempts"),
                    suffix_H=actual.get("base_H_actions"),
                    suffix_Ht=actual.get("base_adjoint_actions"),
                    suffix_dwt_analysis=actual.get("dwt_analysis"),
                    suffix_dwt_synthesis=actual.get("dwt_synthesis"),
                    reference_arm="K0",
                    **row.get("work", {}).get(arm, {}),
                )
                if "stops" in point:
                    point["stops"] = json.dumps(point["stops"], sort_keys=True)
                point.update(ran.get("metrics", row.get("failed_quality", {}).get(arm, {})))
                if ran and "K0" in arms:
                    control = arms["K0"]
                    point.update(
                        {f"delta_{m}": ran["metrics"][m] - control["metrics"][m] for m in QUALITY},
                        delta_method_seconds=ran["method_equivalent_seconds"] - control["method_equivalent_seconds"],
                        ratio_method_seconds=ran["method_equivalent_seconds"] / control["method_equivalent_seconds"],
                    )
                if ran and "K1" in arms:
                    control = arms["K1"]
                    point.update(
                        {f"vs_K1_{m}": ran["metrics"][m] - control["metrics"][m] for m in QUALITY},
                        vs_K1_ratio_method_seconds=ran["method_equivalent_seconds"] / control["method_equivalent_seconds"],
                    )
                yield point


def describe_stats(points):
    stats = {}
    for metric, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
        values = [p[f"delta_{metric}"] for p in points]
        worst = min(points, key=lambda p: sign * p[f"delta_{metric}"])
        stats[metric] = dict(
            mean=mean(values),
            median=median(values),
            wins=sum(sign * x > 0 for x in values),
            ties=sum(x == 0 for x in values),
            worst_image=worst["image_id"],
            worst_delta=worst[f"delta_{metric}"],
        )
    stats["median_time_ratio"] = median(p["ratio_method_seconds"] for p in points)
    return stats


def describe(points):
    stats = describe_stats(points)
    chunks = []
    for metric in ("psnr", "ssim", "lpips"):
        s = stats[metric]
        chunks.append(
            f"{metric} mean {s['mean']:+.6f} med {s['median']:+.6f} "
            f"({s['wins']}/10 wins, {s['ties']} ties, worst {s['worst_image']} {s['worst_delta']:+.6f})"
        )
    return " | ".join(chunks) + f" | median paired time {stats['median_time_ratio']:.4f}x"


def depth_screen(points):
    psnr = [p["delta_psnr"] for p in points]
    ssim = [p["delta_ssim"] for p in points]
    lpips = [p["delta_lpips"] for p in points]
    return (
        "joint_screen_met"
        if len(points) == 10
        and mean(psnr) >= .10
        and sum(v > 0 for v in psnr) >= 7
        and mean(ssim) >= 0
        and mean(lpips) <= 0
        and min(psnr) >= -.25
        and min(ssim) >= -.02
        and max(lpips) <= .03
        and median(p["ratio_method_seconds"] for p in points) <= 1.10
        else "joint_screen_not_met"
    )


def summarize(root, status, rows, config):
    pairs = list(pair_rows(rows, config))
    csv_write(root / "paired_per_image.csv", PAIR_FIELDS, pairs)
    n_complete = sum(row.get("status") == "complete" for row in rows)
    text = [
        f"A171 ImageNet depth complete | {status['status']} | {n_complete}/20 cases | pin={status['pin']}",
        f"Wall {status['wall_seconds']:.2f}s (last stage) | root={root}",
        "Clocks are CUDA-synchronized prefix + suffix; per-case GPU occupancy in paired_per_image.csv.",
        "Protocol: ZAPS 300 NFE (270F/9B shared prefix + 30F/1B terminal fork), 0 input VJP/JVP, db4 support mask Wq != 0.",
    ]
    if status["status"] != "complete":
        text.append(f"Gate failed at {status['phase']} {status['case']}: {status.get('error')}")
    else:
        require(
            n_complete == 20 and len(pairs) == 100 and all(p["status"] == "complete" for p in pairs),
            "A171 export coverage differs",
        )
    task_summaries = {}
    for task in TASKS:
        task_summaries[task] = {}
        for arm in ARMS:
            points = [p for p in pairs if p["task"] == task and p["arm"] == arm and "delta_psnr" in p]
            if not points:
                continue
            means = {m: mean(p[m] for p in points) for m in QUALITY[:3]}
            absolute = " / ".join(f"{means[m]:.6f}" for m in QUALITY[:3])
            text.append(
                f"imagenet {task} {arm} PSNR / SSIM / LPIPS {absolute} | vs K0 ({len(points)} pairs)  "
                + describe(points)
            )
            updates = sum(p["updates"] for p in points)
            max_updates = len(points) * STEPS * points[0]["cap"]
            h_total = sum(p["suffix_H"] for p in points)
            ht_total = sum(p["suffix_Ht"] for p in points)
            text.append(f"  updates {updates}/{max_updates}, suffix H/Ht {h_total}/{ht_total}")
            screen = depth_screen(points) if status["status"] == "complete" and arm != "K0" else None
            if screen is not None:
                text.append(f"  {screen}")
            task_summaries[task][arm] = dict(
                pairs=len(points),
                means=means,
                vs_K0=describe_stats(points),
                updates=updates,
                max_updates=max_updates,
                suffix_H=h_total,
                suffix_Ht=ht_total,
                screen=screen,
            )
    (root / "SUMMARY.txt").write_text("\n".join(text) + "\n")
    write(
        root / "summary.json",
        dict(
            status,
            completed_cases=n_complete,
            planned_cases=20,
            output_rows=len(pairs),
            tasks=task_summaries,
        ),
    )
