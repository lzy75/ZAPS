"""A170 paired motion-mechanism stage on the A164 runner."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, median

from utils import a170_motion as method
from utils import diag_a162_anchored_subband as a162
from utils import diag_a164_alpha_diag as a164

paired, p0, runtime = a162.paired, a162.p0, a162.runtime
require = paired.require
load_kernel, operator_ledger = paired.load_kernel, paired.operator_ledger
imagenet_artifacts, gate_summary = a164.imagenet_artifacts, a164.gate_summary
write = paired.protocol.write
PROJECTS = paired.PROJECTS
PARENT = "540bfeeeda8595b5708f6f1c8e7d84f303d12c1b"
A157 = "52939152913f0e5f21abc8f5e460958a0c2497b6"
CARD = PROJECTS / "experiment_cards/A170_mechanism_ablation_v1.md"
REFERENCE = PROJECTS / "reports/20261214_a170_mechanism_ablation/paired_reference_v1.json"
PRESET = "motion-ablation"
TASK = "motion_deblur"
PRESETS = {PRESET: (("ffhq", TASK), ("imagenet", TASK))}
IDS = {"ffhq": ("00020", "00022", "00028"), "imagenet": a162.IMAGES}
ARMS = {"ffhq": ("original_K1", "one_K1"),
        "imagenet": ("K0", "K1", "K2", "K4", "K8", "pixel_K1")}
CAPS = dict(K1=1, K2=2, K4=4, K8=8, pixel_K1=1)
QUALITY = ("psnr", "ssim", "lpips", "raw_mse")
CONTROLS = dict(arms=ARMS, caps=CAPS, sigma=dict(ffhq=.10, imagenet=.05),
                motion_adjoint="same physical adjoint", fp32_descent_eps=128)
STEPS = 30
M = 3 * 256 * 256


def reference():
    data = paired.protocol.read(REFERENCE)
    require(data["imagenet"]["execution"] == PARENT and data["ffhq"]["execution"] == A157 and
            all(tuple(data[k]["cases"]) == ids for k, ids in IDS.items()),
            "A170 reference execution or image order differs")
    return data


def validate_identity(args, identity, git):
    require(args.preset == PRESET and git("rev-parse", "HEAD^") == PARENT,
            "A170 must be directly based on the frozen A164 execution commit")
    identity.update(a164_parent=PARENT, a157_protocol=A157)


def configured_cells(args, manifest, _presets):
    from PIL import Image

    ref = reference()
    source = paired.file_id(a162.REFERENCE, a164.REFERENCE_SHA256)
    motion = paired.protocol.read(source["path"])["motion"]
    ff = ref["ffhq"]
    kernel = Path(args.motion_parent) / "motion_kernel.npy" if args.motion_parent else motion["kernel"]["path"]
    raw_cells = (
        ("ffhq", ff["sampler"], ff["grid"], args.ffhq_dir,
         paired.file_id(args.ffhq_motion_kernel or ff["kernel"]["path"], ff["kernel"]["sha256"])),
        ("imagenet", dict(paired.protocol.config(TASK), img_size=256), manifest["imagenet"]["grid"],
         args.imagenet_dir, paired.file_id(args.motion_kernel or kernel, motion["kernel"]["sha256"])))
    require(ff["checkpoint"]["sha256"] == manifest["ffhq"]["checkpoint"]["sha256"] and
            ff["sampler"] == runtime.native.rules.configuration(TASK) and tuple(motion["cases"]) == IDS["imagenet"],
            "Archived FFHQ checkpoint/sampler or ImageNet panel differs")
    cells = []
    for dataset, sampler, grid, image_dir, kernel in raw_cells:
        cases = []
        require(grid == paired.protocol.grid()[::-1], f"{dataset} parent grid differs")
        for image_id, archived in ref[dataset]["cases"].items():
            if dataset == "ffhq":
                case = dict(archived["case"])
                starting = next(c for c in manifest["ffhq"]["cells"][TASK]["cases"] if c["image_id"] == image_id)
                require(all(case[k] == starting[k] for k in ("seed", "image_sha256", "kernel_seed")) and
                        case["sigma"] == .10 and case["measurement_seed"] == 157000 + int(image_id),
                        "A157 image identity or seed differs")
                parent = args.a157_parent or Path(ff["root"])
                case["a157_observation_path"] = str(parent / "cases" / TASK / case["key"] / "observation.pt")
            else:
                frozen = motion["cases"][image_id]
                require(frozen["image_sha256"] == archived["image_sha256"] == manifest[dataset]["images"][image_id] and
                        frozen["seed"] == 1000 + int(image_id) and frozen["key"] == archived["case"],
                        "A164/A114 image identity or seed differs")
                desc = frozen["y_archive"]
                location = (Path(args.motion_parent) / "observations" / frozen["key"] / "y.pt"
                            if args.motion_parent else desc["path"])
                case = dict(image_id=image_id, task=TASK, key=frozen["key"], image_sha256=frozen["image_sha256"],
                            seed=frozen["seed"], measurement_seed=frozen["measurement_seed"], sigma=.05,
                            frozen_y_archive=paired.file_id(location, desc["sha256"]))
            file = paired.file_id(Path(image_dir) / f"{image_id}.png", case["image_sha256"])
            with Image.open(file["path"]) as png:
                require(png.format == "PNG" and png.size == (256, 256), f"Unexpected image {file}")
                png.verify()
            cases.append(dict(case, dataset=dataset, image=file["path"], grid=grid, a170_reference=archived,
                              kernel_sha256=kernel["sha256"]))
        cells.append(dict(name=f"{dataset}_{TASK}", dataset=dataset, task=TASK, sampler=sampler,
                          kernel=kernel, cases=cases, replay=None, scalar_replay=None))
    return cells


def imagenet_observation(case, truth, *, op):
    payload, meta, gate = a162.imagenet_observation(case, truth, op=op)
    require(meta["y"]["sha256"] == case["a170_reference"]["observation_sha256"],
            "A164 ImageNet historical y tensor differs")
    return payload, meta, gate


def a157_tensor_id(value):
    """A157 fingerprints dtype and shape as well as canonical tensor bytes."""
    array = value.detach().cpu().contiguous().numpy()
    array = array.astype(array.dtype.newbyteorder("<"), copy=False)
    ident = dict(dtype=str(value.dtype), shape=list(value.shape))
    payload = json.dumps(ident, sort_keys=True).encode() + b"\0"
    return dict(**ident, sha256=hashlib.sha256(payload + array.tobytes()).hexdigest())


def observation(case, truth, kernel, device, count):
    import torch

    arch = case["a170_reference"]
    op = runtime.make_operator(case, device, kernel=kernel)
    with torch.no_grad(), operator_ledger(op, count):
        clean = op.H(truth.to(device)).cpu()
    require(clean.shape == (1, 3, 256, 256) and clean.dtype == torch.float32, "Invalid FFHQ observation shape")
    generator = torch.Generator(device="cpu").manual_seed(case["measurement_seed"])
    normal = torch.randn(clean.shape, dtype=clean.dtype, device="cpu", generator=generator)
    require(a157_tensor_id(normal) == arch["standard_noise"], "A157 standard noise fingerprint differs")
    path = Path(case["a157_observation_path"])
    artifact = None
    if path.exists():
        artifact = paired.file_id(path, arch["observation_artifact_sha256"])
        saved = torch.load(artifact["path"], weights_only=True, map_location="cpu")
        require(set(saved) == {"y", "mask"} and saved["mask"] is None, "Invalid A157 motion archive")
        y = saved["y"]
    else:
        y = clean + case["sigma"] * normal
    require(a157_tensor_id(y) == arch["observation"], "A157 high-noise observation fingerprint differs")
    observed = y.double() - clean.double()
    rms = float(observed.square().mean().sqrt())
    require(abs(rms / case["sigma"] - 1.) <= .02 and
            float((observed - case["sigma"] * normal.double()).abs().max()) <= 5e-7,
            "A157 actual measurement differs from frozen noise law")
    tensors = dict(y=y, mask=None, mean=clean, standard_noise=normal)
    metadata = {k: p0.tensor_id(v) if v is not None else None for k, v in tensors.items()}
    metadata.update(effective_measurements=y.numel(), observed_noise_rms=rms, archive=artifact,
                    a157_observation=arch["observation"], origin="A157 exact archived y" if artifact
                    else "A157 exact target H(x) + sigma * CPU normal")
    return tensors, metadata


def store_observation(root, case, payload, meta):
    paired.store_observation(root, case, payload, meta)
    # The GPU hook populates target observations after the CPU config is frozen.
    case["observation"]["historical_observation_matched"] = True


def prepare(args, root, gates, execution, identity):
    require(shutil.disk_usage(root).free >= 3 * 1024**3, "Need at least 3 GiB for A170 artifacts")
    paired.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD,
                          dict(a170=CONTROLS, reference=paired.file_id(REFERENCE)),
                          configure=configured_cells, imagenet_observer=imagenet_observation)


def rng_hashes(cpu, cuda, digest):
    return dict(cpu=digest(cpu)["sha256"], cuda=[digest(x)["sha256"] for x in cuda])


class MotionCase(runtime.PresetCase):
    def __init__(self, cell, case):
        super().__init__(cell, case, None)
        self.case = case
        self.dataset = cell["dataset"]
        self.arch = case["a170_reference"]
        arms = ARMS[self.dataset]
        shift = int(case["image_id"]) % len(arms)
        self.arms = arms[shift:] + arms[:shift]
        self.work = {}
        self.final_rng = {}

    def prefix_ready(self, prefix, counts):
        super().prefix_ready(prefix, counts)
        entry = prefix["entry"]
        if self.dataset == "ffhq":
            require(a157_tensor_id(entry["initial"]) == self.arch["initial"] and
                    rng_hashes(entry["cpu_rng"], entry["cuda_rng"], a157_tensor_id) == self.arch["entry_rng"],
                    "A157 archived initial state or RNG differs")
        else:
            rng = rng_hashes(entry["cpu_rng"], entry["cuda_rng"], p0.tensor_id)
            require(p0.tensor_id(entry["initial"])["sha256"] == self.arch["initial_sha256"] and
                    rng["cpu"] == self.arch["entry_cpu_rng_sha256"] and
                    ":".join(rng["cuda"]) == self.arch["entry_cuda_rng_sha256"],
                    "A164 archived initial state or RNG differs")
        return dict(matched=True, archive="A157" if self.dataset == "ffhq" else "A164")

    def prepare_trace(self, folder, truth):
        self.folder = folder
        self.truth = truth

    @staticmethod
    def native_arm(arm):
        return runtime.PresetCase.native_arm("scalar" if arm in ("scalar", "K0") else "K1")

    def retain_rng(self, arm, rng):
        self.final_rng[arm] = rng

    def diagonal(self, arm):
        return None

    def response_update(self, arm):
        if arm == "K0":
            return None
        if self.dataset == "imagenet":
            def update(*args, clean_response):
                return method.depth(*args, cap=CAPS[arm], pixels=arm == "pixel_K1")

            return update

        step = 0
        mode = arm.split("_")[0]

        def update(zaps, op, clean, q, residual, alpha, _sigma, counts, *, clean_response):
            nonlocal step
            step += 1
            point = dict(sigma=.10, image_id=self.case["image_id"], arm=arm, step=step,
                         t=self.grid[step-1], next_t=self.grid[step] if step < STEPS else -1)
            try:
                if step == 1:
                    self.trace_truth = self.truth.to(clean.device)
                point.update(method.frame_metrics(zaps.dwt, clean, self.trace_truth, residual, .10))
                require(all(math.isfinite(value) for value in
                            (point["residual_ratio"], point["hf_detail_mse"])), "Nonfinite pre-guidance metric")
                delta, detail, counts = method.ffhq_update(mode, zaps, op, clean, q, residual, alpha, counts, point)
                require(all(math.isfinite(value) for value in (detail["proxy_initial"], detail["proxy_final"])) and
                        bool(delta.isfinite().all()), "Nonfinite FFHQ K1 proxy or correction")
                point.update(status="complete", solver_status=detail["status"])
                return delta, dict(detail, a170_frame=point), counts
            except BaseException as error:
                point.update(status="failed", error=repr(error))
                raise
            finally:
                with (self.folder / f"{arm}_frames.jsonl").open("a") as stream:
                    stream.write(json.dumps(point) + "\n")

        return update

    def first_gram(self, point):
        return point["a170_frame"]["gram"] if self.dataset == "ffhq" else point["scalar"]

    def check_quality(self, quality, journal, record):
        if any(not math.isfinite(v) for v in quality.values()):
            journal.setdefault("failed_quality", {})[journal["phase"]] = {
                k: v if math.isfinite(v) else str(v) for k, v in quality.items()}
            write(record, journal)
            raise ValueError("Nonfinite terminal quality")

    def verify_suffix(self, arm, trace, counts, observation):
        require(observation["effective_measurements"] == M, "Incorrect motion measurement dimension")
        if arm == "K0":
            count = super().verify_suffix("scalar", trace, counts, observation)
            self.work[arm] = dict(cap=0, updates=0, gradients=0, lines=0, stops={"K0": STEPS})
            return count
        if self.dataset == "ffhq":
            n = len(trace)
            require(n == STEPS and [p["t"] for p in trace] == self.grid, "Incomplete A170a trace")
            reduced = dict(counts, dwt_analysis=counts["dwt_analysis"]-n)
            runtime.check_budget(reduced, 1, self.grid, TASK, trace=trace)
            for step, row in enumerate(trace, 1):
                pt = row["a170_frame"]
                expected = method.select(arm.split("_")[0], pt["gram"][1], pt["gram"][0], *pt["gram"][2:])
                require(pt["measurements"] == M and pt["step"] == step and pt["sigma"] == .10 and
                        row["next_t"] == pt["next_t"] and row["step"] == step-1 and
                        pt["gram"][0] == pt["residual_energy"] and row["scalar"] == expected and
                        pt["w_t"] == expected["weight"] and pt["gamma_t"] == expected["gamma"],
                        "A157 target was not consumed by the actual K1 solve")
            statuses = Counter(p["status"] for p in trace)
            updates = statuses["CLOSED_DIAGONAL_ACCEPTED"]
            self.work[arm] = dict(cap=1, updates=updates, stops=dict(statuses))
            return updates

        cap, pixels = CAPS[arm], arm == "pixel_K1"
        p0.verify_trace(self.native_arm("K0"), [dict(pt, status="CLOSED_SCALAR") for pt in trace], self.grid, M)
        stops = Counter()
        for pt in trace:
            pt["support_size"] = int(pt["support_size"])
            k, gradients, lines = (pt[n] for n in ("updates", "gradients", "lines"))
            stop = pt["stop"]
            require(pt["cap"] == cap and pt["pixels"] == pixels and 0 <= k <= cap and
                    gradients == k + (stop != "budget_exhausted") and
                    lines == k + (stop == "zero_curvature") and
                    ((k == cap) == (stop == "budget_exhausted")) and
                    len(pt["proxy"]) == k+1 and len(pt["step_sizes"]) == k and
                    all(math.isfinite(e) and e > 0 for e in pt["step_sizes"]) and
                    (pt["support_size"] == M if pixels else 0 <= pt["support_size"] <= M),
                    "Motion depth executed a different budget, basis or stop")
            stops[stop] += 1
        work = {k: sum(pt[k] for pt in trace) for k in ("updates", "gradients", "lines")}
        n, g, l, k = len(trace), work["gradients"], work["lines"], work["updates"]
        expected = dict(base_H_actions=4*n+l+k+1, base_adjoint_actions=n+g,
                        dwt_analysis=n+(0 if pixels else n+g),
                        dwt_synthesis=n+(0 if pixels else n+l+k))
        require(all(counts[key] == value for key, value in expected.items()), "Motion depth work ledger differs")
        self.work[arm] = dict(cap=cap, **work, stops=dict(stops),
                              masked_out=sum(M-p["support_size"] for p in trace))
        return k


def sampler_adapter(cell, case, config, parent_prefix):
    require(parent_prefix is None and config["a170"] == json.loads(json.dumps(CONTROLS)),
            "Unexpected A170 sampler controls")
    return MotionCase(cell, case)


def finish_case(root, cell, row, adapter):
    case = row["case"]
    dataset, pairing = case["dataset"], row["pairing"]
    arch = case["a170_reference"]
    row["work"] = adapter.work
    if dataset == "ffhq":
        from utils.diag_a161_paper_table_completion import checked_observation
        frames = {arm: adapter.traces[arm][0]["a170_frame"] for arm in ARMS[dataset]}
        original, one = (frames[arm] for arm in ARMS[dataset])
        require(original["gram"] == one["gram"] and original["residual_energy"] > 0 and
                original["w_t"] < one["w_t"] == 1., "Omega ablation did not change the actual first target")
        payload = checked_observation(case)
        require(a157_tensor_id(payload["y"]) == arch["observation"], "A157 final observation identity differs")
        # The A161 journal stores raw byte hashes, A157 includes dtype and shape.
        expected = arch["final_rng"]
        require(all(rng_hashes(detail["cpu"], detail["cuda"], a157_tensor_id) == expected
                    for detail in adapter.final_rng.values()), "A157 final RNG differs")
        historical_arms = ARMS[dataset]
        row["omega_target_changed"] = True
    else:
        require(pairing["final_cpu_rng"]["sha256"] == arch["final_cpu_rng_sha256"] and
                ":".join(r["sha256"] for r in pairing["final_cuda_rng"]) == arch["final_cuda_rng_sha256"],
                "A164 final RNG differs")
        historical_arms = ("K0", "K1")
    row["historical_replay"] = {arm: paired.replay(row["arms"][arm]["metrics"],
                                                  arch["metrics"]["scalar" if arm == "K0" else arm])
                               for arm in historical_arms}
    write(root / "cases" / case["key"] / "run.json", row)
    require(all(result["passed"] for result in row["historical_replay"].values()), "Historical endpoint replay differs")
    paired.finish_case(root, cell, row, adapter)


def verify_budget(rows, total):
    require([(row["case"]["dataset"], row["case"]["image_id"]) for row in rows] ==
            [(dataset, image) for dataset, ids in IDS.items() for image in ids] and
            total["forwards"] == total["forward_attempts"] == 5490 and
            total["optimizer_backward_attempts"] == total["optimizer_backward_completed"] == 183 and
            total["input_vjp_attempts"] == total["input_jvp_attempts"] == 0,
            "A170 panel or model budget differs")


def summary_row(row):
    return row


FRAME_FIELDS = ("image_id", "arm", "step", "t", "next_t", "sigma", "status", "error", "measurements",
                "residual_energy", "physical_noise_energy", "residual_ratio", "w_t", "gamma_t",
                "hf_coefficients", "hf_detail_mse", "solver_status")
PAIR_FIELDS = ("dataset", "task", "image_id", "arm", "status", "case_status", "error", "sigma", "seed",
               "measurement_seed", "image_sha256", "kernel_sha256", "observation_sha256",
               "a157_observation_sha256", "initial_sha256", "entry_cpu_rng_sha256", "entry_cuda_rng_sha256",
               "final_cpu_rng_sha256", "final_cuda_rng_sha256", "prefix_sha256", "historical_replay",
               *QUALITY, "physical_rmse", "timing_status", "gpu_uuid", "prefix_seconds", "suffix_seconds",
               "method_seconds", "method_forwards", "method_backwards", "suffix_H", "suffix_Ht",
               "suffix_dwt_analysis", "suffix_dwt_synthesis", "cap", "updates", "gradients", "lines",
               "masked_out", "stops", "reference_arm", *(f"delta_{m}" for m in QUALITY),
               "delta_method_seconds", "ratio_method_seconds", *(f"vs_K1_{m}" for m in QUALITY),
               "vs_K1_ratio_method_seconds")


def csv_write(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def frame_rows(root, ref):
    for image, archived in ref["ffhq"]["cases"].items():
        folder = root / "cases" / archived["case"]["key"]
        grid = ref["ffhq"]["grid"]
        for arm in ARMS["ffhq"]:
            path = folder / f"{arm}_frames.jsonl"
            points = {pt["step"]: pt for pt in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
            for step, (t, next_t) in enumerate(zip(grid, grid[1:]+[-1]), 1):
                yield dict(dict(image_id=image, arm=arm, step=step, t=t, next_t=next_t, sigma=.10,
                                status="not_reached"), **points.get(step, {}))


def pair_rows(rows, cfg):
    attempts = {(r["case"]["dataset"], r["case"]["image_id"]): r for r in rows}
    configured = {(case["dataset"], case["image_id"]): case for cell in cfg.get("cells", []) for case in cell["cases"]}
    for dataset, ids in IDS.items():
        base = "original_K1" if dataset == "ffhq" else "K0"
        for image in ids:
            key = (dataset, image)
            row = attempts.get(key, {})
            case = row.get("case", configured.get(key, {}))
            pair = row.get("pairing", {})
            arms = row.get("arms", {})
            obs = row.get("observation", case.get("observation", {}))
            for arm in ARMS[dataset]:
                ran = arms.get(arm, {})
                failed = row.get("status") == "failed" and row.get("phase") == arm
                status = "complete" if ran else "failed" if failed else "not_reached"
                actual = row.get("counts", {}).get(arm, {})
                point = dict(dataset=dataset, task=TASK, image_id=image, arm=arm, status=status,
                             case_status=row.get("status", "not_reached"),
                             error=row.get("traceback"), sigma=.10 if dataset == "ffhq" else .05,
                             seed=case.get("seed"), measurement_seed=case.get("measurement_seed"),
                             image_sha256=case.get("image_sha256"), kernel_sha256=case.get("kernel_sha256"),
                             observation_sha256=obs.get("y", {}).get("sha256"),
                             a157_observation_sha256=obs.get("a157_observation", {}).get("sha256"),
                             initial_sha256=pair.get("initial_noise", {}).get("sha256"),
                             entry_cpu_rng_sha256=pair.get("entry_cpu_rng", {}).get("sha256"),
                             entry_cuda_rng_sha256=":".join(d["sha256"] for d in pair.get("entry_cuda_rng", [])),
                             final_cpu_rng_sha256=pair.get("suffix_rng_by_arm", {}).get(arm, {}).get("cpu", {}).get("sha256"),
                             final_cuda_rng_sha256=":".join(d["sha256"] for d in
                                                           pair.get("suffix_rng_by_arm", {}).get(arm, {}).get("cuda", [])),
                             prefix_sha256=pair.get("prefix_artifact"),
                             historical_replay=row.get("historical_replay", {}).get(arm, {}).get("passed"),
                             timing_status=row.get("timing_status"), gpu_uuid=row.get("device_uuid"),
                             prefix_seconds=row.get("prefix_seconds"), suffix_seconds=ran.get("suffix_seconds"),
                             method_seconds=ran.get("method_equivalent_seconds"),
                             method_forwards=ran.get("method_equivalent_forwards"),
                             method_backwards=ran.get("method_equivalent_optimizer_backwards"),
                             suffix_H=actual.get("base_H_actions"), suffix_Ht=actual.get("base_adjoint_actions"),
                             suffix_dwt_analysis=actual.get("dwt_analysis"),
                             suffix_dwt_synthesis=actual.get("dwt_synthesis"),
                             reference_arm=base, **row.get("work", {}).get(arm, {}))
                if "stops" in point:
                    point["stops"] = json.dumps(point["stops"], sort_keys=True)
                point.update(ran.get("metrics", row.get("failed_quality", {}).get(arm, {})))
                if ran and base in arms:
                    control = arms[base]
                    point.update({f"delta_{m}": ran["metrics"][m] - control["metrics"][m] for m in QUALITY},
                                 delta_method_seconds=ran["method_equivalent_seconds"]-control["method_equivalent_seconds"],
                                 ratio_method_seconds=ran["method_equivalent_seconds"]/control["method_equivalent_seconds"])
                if ran and dataset == "imagenet" and "K1" in arms:
                    control = arms["K1"]
                    point.update({f"vs_K1_{m}": ran["metrics"][m]-control["metrics"][m] for m in QUALITY},
                                 vs_K1_ratio_method_seconds=ran["method_equivalent_seconds"]/control["method_equivalent_seconds"])
                yield point


def trajectory_summary(points):
    if len(points) != STEPS or any(p["status"] != "complete" for p in points):
        return None
    last = points[19:]
    minimum = min(p["hf_detail_mse"] for p in last[:-1])
    terminal = last[-1]["hf_detail_mse"]
    return dict(below_noise=sum(p["residual_ratio"] < 1. for p in points),
                late_below_noise=sum(p["residual_ratio"] < 1. for p in last),
                late_rebound=terminal > 1.05 * minimum, late_minimum=minimum, last_hf=terminal)


def describe(points, delta, clock):
    chunks = []
    for metric, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
        key = f"{delta}_{metric}"
        values = [p[key] for p in points]
        worst = min(points, key=lambda p: sign*p[key])
        chunks.append(f"{metric} {mean(values):+.6f} ({sum(sign*x>0 for x in values)} wins, "
                      f"{sum(x==0 for x in values)} ties, worst {worst['image_id']} {worst[key]:+.6f})")
    return " | ".join(chunks) + f" | median paired time {median(p[clock] for p in points):.4f}x"


def depth_screen(points, delta, clock):
    psnr = [p[f"{delta}_psnr"] for p in points]
    ssim = [p[f"{delta}_ssim"] for p in points]
    lpips = [p[f"{delta}_lpips"] for p in points]
    return ("joint_screen_met" if len(points) == 10 and mean(psnr) >= .10 and sum(v>0 for v in psnr) >= 7
            and mean(ssim) >= 0 and mean(lpips) <= 0 and min(psnr) >= -.25 and min(ssim) >= -.02
            and max(lpips) <= .03 and median(p[clock] for p in points) <= 1.10 else "joint_screen_not_met")


def ffhq_screen(frames, pairs):
    mechanism = terminal_harm = 0
    for image in IDS["ffhq"]:
        stats = [trajectory_summary([p for p in frames if p["image_id"] == image and p["arm"] == arm])
                 for arm in ARMS["ffhq"]]
        original, one = stats
        mechanism += (one["late_below_noise"] > original["late_below_noise"] and one["late_rebound"] and
                      one["last_hf"] > 1.05 * original["last_hf"])
        endpoint = next(p for p in pairs if p["dataset"] == "ffhq" and p["image_id"] == image and p["arm"] == "one_K1")
        terminal_harm += endpoint["delta_psnr"] <= -.10 and endpoint["delta_ssim"] <= 0 and endpoint["delta_lpips"] >= 0
    return f"A170a trajectory screen {mechanism}/3 | separate terminal joint harm screen {terminal_harm}/3"


def summarize(root, status, rows, config):
    ref = reference()
    frames = list(frame_rows(root, ref))
    pairs = list(pair_rows(rows, config))
    csv_write(root / "per_frame.csv", FRAME_FIELDS, frames)
    csv_write(root / "paired_per_image.csv", PAIR_FIELDS, pairs)
    n_complete = sum(row.get("status") == "complete" for row in rows)
    frame_counts = Counter(p["status"] for p in frames)
    text = [f"A170 motion mechanism | {status['status']} | {n_complete}/13 cases | pin={status['pin']}",
            f"Wall {status['wall_seconds']:.2f}s (last stage) | A170a frames {dict(frame_counts)} | root={root}",
            "Clocks are CUDA-synchronized prefix + suffix, per-case GPU occupancy in paired_per_image.csv.",
            "A170a residual uses M=3*256*256 scalar measurements; HF uses model-domain db4 detail MSE."]
    if status["status"] != "complete":
        text.append(f"Gate failed at {status['phase']} {status['case']}: {status.get('error')}")
    else:
        require(n_complete == 13 and frame_counts == {"complete": 180} and
                len(pairs) == 66 and all(p["status"] == "complete" for p in pairs), "A170 export coverage differs")
        text.append(ffhq_screen(frames, pairs))
    for image in IDS["ffhq"]:
        for arm in ARMS["ffhq"]:
            group = [p for p in frames if p["image_id"] == image and p["arm"] == arm]
            stats = trajectory_summary(group)
            text.append(f"A170a {image} {arm}  {stats}")
    for dataset, arms in ARMS.items():
        for arm in arms:
            points = [p for p in pairs if p["dataset"] == dataset and p["arm"] == arm and "delta_psnr" in p]
            if not points:
                continue
            use_k1 = arm == "pixel_K1"
            delta, clock = ("vs_K1", "vs_K1_ratio_method_seconds") if use_k1 else ("delta", "ratio_method_seconds")
            base = "K1" if use_k1 else points[0]["reference_arm"]
            absolute = " / ".join(f"{mean(p[m] for p in points):.6f}" for m in QUALITY[:3])
            text.append(f"{dataset} {arm} PSNR / SSIM / LPIPS {absolute} | vs {base} ({len(points)} pairs)  "
                        + describe(points, delta, clock))
            if dataset == "imagenet":
                text.append(f"  updates {sum(p['updates'] for p in points)}/{len(points)*STEPS*points[0]['cap']}, "
                            f"suffix H/Ht {sum(p['suffix_H'] for p in points)}/{sum(p['suffix_Ht'] for p in points)}")
                if status["status"] == "complete" and arm != "K0":
                    text.append(f"  {depth_screen(points, delta, clock)}")
    (root / "SUMMARY.txt").write_text("\n".join(text) + "\n")
    write(root / "summary.json", dict(status, completed_cases=n_complete, frames=dict(frame_counts),
                                       output_rows=len(pairs)))
