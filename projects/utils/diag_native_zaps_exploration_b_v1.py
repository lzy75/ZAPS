"""Exploration B: passive observation of the final native ZAPS unroll."""
import argparse
import ast
import csv
import inspect
import json
import math
import subprocess
import sys
import textwrap
import time
from pathlib import Path

PROJECTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECTS), str(PROJECTS.parent)]
IDS = tuple(f"{i:05d}" for i in range(5))
BANDS = ("LL", "LH", "HL", "HH")
TASK = "motion_deblur"
SIGMA = 0.05
LATE_STEP = 21


def recording_unroll(native, record):
    """Insert one side-effect-only call after the native q assignment."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(native)))
    matches = []
    for block in ast.walk(tree):
        if not isinstance(block, ast.For):
            continue
        for index, node in enumerate(block.body):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "correction"):
                matches.append((block, index))
    if len(matches) != 1:
        raise RuntimeError("Expected one native correction assignment in the fixed unroll")
    block, index = matches[0]
    hook = ast.parse(
        "_record_step(t_curr, t_prev, sqrt_ab_t, self.zeta[i], correction, residual, x0_pred)"
    ).body[0]
    block.body.insert(index + 1, ast.copy_location(hook, block.body[index]))
    namespace = dict(native.__globals__, _record_step=record)
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(native), "exec"), namespace)
    return namespace[native.__name__]


def optimize_with_trace(model, operator, y, config):
    from modules.zaps_algorithm import ZAPS

    steps = []

    def record(t, previous, alpha, zeta, q, r, clean):
        steps.append(dict(t=t, t_prev=previous, a=float(alpha), zeta=float(zeta.detach()),
                          q=q.detach().cpu(), r=r.detach().cpu(), clean=clean.detach().cpu()))

    instrumented = recording_unroll(ZAPS._reverse_diffusion, record)

    class ObservedZAPS(ZAPS):
        unrolls = 0

        def _reverse_diffusion(self, *args, **kwargs):
            self.unrolls += 1
            if self.unrolls == self.num_epochs:
                return instrumented(self, *args, **kwargs)
            return super()._reverse_diffusion(*args, **kwargs)

    sampler = ObservedZAPS(model, operator, **config)
    losses = sampler.optimize(y, verbose=True)
    grid = sampler.tau.tolist()[::-1]
    if ([step["t"] for step in steps] != grid
            or [step["t_prev"] for step in steps] != grid[1:] + [-1]
            or sampler._last_nfe != config["num_steps"] * config["num_epochs"]):
        raise RuntimeError("Trace grid or native NFE differs from configuration")
    return sampler, steps, losses


def energy(value):
    return float(value.double().square().sum())


def grouped_coefficients(dwt, value):
    import torch
    from utils.directional_reliability import subbands

    coeff = dwt.analysis(value)
    groups = {band: torch.zeros_like(coeff) for band in BANDS}
    for label, (ys, xs) in subbands(*value.shape[-2:], dwt.level):
        groups[label[:2]][..., ys, xs] = coeff[..., ys, xs]
    return groups


def band_fit(columns, target, scalar):
    """Fit four nonnegative gains to the same target as the scalar ray."""
    import numpy as np
    from scipy.optimize import lsq_linear

    # Reduce the tall design to a small, equivalent least-squares system.
    matrix, rhs = columns.cpu().numpy(), target.cpu().numpy()
    norms = np.linalg.norm(matrix, axis=0)
    active = norms > 1e-12
    gains = np.zeros(len(BANDS))
    if active.any() and np.any(rhs):
        basis, upper = np.linalg.qr(matrix[:, active] / norms[active], mode="reduced")
        fit = lsq_linear(upper, basis.T @ rhs, bounds=(0, np.inf), method="bvls")
        if not fit.success:
            raise RuntimeError(f"Four-band optimizer failed: {fit.message}")
        gains[active] = fit.x / norms[active]
    objective = float(np.sum((matrix @ gains - rhs) ** 2))
    if objective > scalar + 1e-7 * max(scalar, float(rhs @ rhs), 1e-24):
        raise RuntimeError("Four-band fit exceeded its feasible scalar comparator")
    return gains, objective


def diagnostics(step, sampler, gt, noise, sigma):
    import torch
    from utils.directional_reliability import subbands

    r, q, clean = (step[key].to(gt.device) for key in ("r", "q", "clean"))
    dx = q / step["a"]
    op, dwt = sampler.A, sampler.dwt
    d = op.H(dx)
    r2, d2 = energy(r), energy(d)
    dot = float((r.double() * d.double()).sum())
    floor = r.numel() * sigma**2
    if not all(map(math.isfinite, (r2, d2, dot, energy(q), energy(clean)))):
        raise RuntimeError("Nonfinite native step tensors")
    w = max(0., 1. - floor / r2) if r2 > 0 else 0.
    raw_gamma = dot / d2 if d2 > 1e-24 else None
    gamma = w * max(0., raw_gamma) if raw_gamma is not None else 0.
    target = w * r.double()
    error = gamma * d.double() - target
    scalar_e = energy(error)
    groups = grouped_coefficients(dwt, dx)
    responses = op.H(dwt.synthesis(torch.cat(list(groups.values()))))
    columns = responses.flatten(1).T.double().contiguous()
    mismatch = energy(columns.sum(dim=1) - d.flatten().double())
    if mismatch > 1e-8 * max(d2, 1e-24):
        raise RuntimeError("Four band responses do not reconstruct H(q/a)")
    gains, band_e = band_fit(columns, target.flatten(), scalar_e)

    back = dwt.analysis(op.transpose(error.to(d.dtype)))
    detail_metrics = {}
    for label, (ys, xs) in subbands(*q.shape[-2:], dwt.level):
        values = back[..., ys, xs]
        detail_metrics[f"backproj_energy_{label}"] = energy(values)
        detail_metrics[f"backproj_mse_{label}"] = energy(values) / values.numel()

    # Compare the same frozen clean estimate before/after the native displacement.
    # Coefficients are linear, so the difference is evaluated without another score call.
    gt_error = dwt.analysis(clean - gt)
    displacement = dwt.analysis(dx)
    hf_delta = 0.
    for label, (ys, xs) in subbands(*q.shape[-2:], dwt.level):
        if label.startswith("LL"):
            continue
        before = gt_error[..., ys, xs].double()
        delta = displacement[..., ys, xs].double()
        hf_delta += float((delta * (2 * before + delta)).sum())

    target_e = energy(target)
    native_post = energy(r.double() - d.double())
    row = dict(t=step["t"], t_prev=step["t_prev"], sqrt_alpha_bar=step["a"],
               zeta=step["zeta"], q_norm=energy(q)**0.5, d_norm=d2**0.5, r_norm=r2**0.5,
               r_dot_d=dot, gamma_raw=raw_gamma, w=w, gamma=gamma, residual_energy=r2,
               noise_floor=floor, residual_ratio=r2/floor, native_post_ratio=native_post/floor,
               native_residual_drop_over_floor=(r2 - native_post)/floor,
               realized_noise_ratio=energy(noise)/floor,
               noise_residual_drop_over_floor=(2*float((noise.double()*d.double()).sum())-d2)/floor,
               hf_mse_change_native=hf_delta / gt.numel(), target_energy=target_e,
               scalar_error=scalar_e, band_error=band_e,
               band_gain_fraction=(1-band_e/scalar_e) if scalar_e > max(1e-24, 1e-12 * target_e) else None,
               **{f"gain_{band}": float(gain) for band, gain in zip(BANDS, gains)},
               **detail_metrics)
    return row, d.cpu()


def plot(source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    with (source / "per_step.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_image = {image: [row for row in rows if row["image"] == image] for image in IDS}
    if any(len(items) != 30 for items in by_image.values()):
        raise ValueError("Expected five complete 30-step traces")
    x = np.arange(1, 31)
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, layout="constrained")
    for image, items in by_image.items():
        def series(key):
            return np.array([float(row[key]) if row[key] else np.nan for row in items])
        line, = axes[0].plot(x, series("gamma_raw"), label=image)
        axes[1].plot(x, series("residual_ratio"), color=line.get_color())
        axes[1].plot(x, series("native_post_ratio"), linestyle="--", alpha=.65, color=line.get_color())
        axes[2].plot(x, 100 * series("band_gain_fraction"), color=line.get_color())
    axes[0].axhline(1, color="gray", linestyle="--", label="native")
    axes[0].axhline(0, color="gray", linewidth=.8)
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_ylabel("Signed optimal scale (raw r)")
    axes[0].legend(ncol=3)
    axes[1].axhline(1, color="gray", linestyle="--")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Residual / noise floor")
    axes[1].legend(handles=[
        Line2D([], [], color="black", label="Native pre-update"),
        Line2D([], [], color="black", linestyle="--", label="Frozen post-update"),
    ])
    axes[2].set_ylabel("Four-band error reduction (%)")
    axes[2].set_xlabel("Denoising step")
    axes[2].set_ylim(-1, 101)
    for ax in axes:
        ax.axvspan(LATE_STEP, 30, color="gray", alpha=.09)
        ax.grid(alpha=.2)
    fig.savefig(source / "trajectory.png", dpi=180)
    plt.close(fig)

    bands = sorted(key.removeprefix("backproj_mse_") for key in rows[0] if key.startswith("backproj_mse_"))
    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True, layout="constrained")
    maps = []
    for image in IDS:
        values = np.array([[float(row["backproj_mse_" + band]) for row in by_image[image]]
                           for band in bands])
        maps.append(np.ma.masked_where(values <= 0, np.log10(np.maximum(values, 1e-30))))
    observed = np.concatenate([values.compressed() for values in maps])
    low, high = (float(observed.min()), float(observed.max())) if observed.size else (-1, 0)
    for ax, image, values in zip(axes, IDS, maps):
        heat = ax.imshow(values, aspect="auto", interpolation="nearest", vmin=low,
                         vmax=max(high, low + .01), extent=(.5, 30.5, len(bands)-.5, -.5))
        ax.set_yticks(range(len(bands)), bands)
        ax.set_title(image, loc="left")
    axes[-1].set_xlabel("Denoising step")
    fig.colorbar(heat, ax=axes, label="log10 backprojected coefficient mean square")
    fig.savefig(source / "subbands.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.axhline(0, color="gray", linewidth=.8)
    ax.axvline(0, color="gray", linewidth=.8)
    for image, items in by_image.items():
        selected = [row for row in items if int(row["step"]) >= LATE_STEP and
                    float(row["residual_ratio"]) <= 1.1]
        ax.scatter([float(row["noise_residual_drop_over_floor"]) for row in selected],
                   [float(row["hf_mse_change_native"]) for row in selected], label=image)
    ax.set(xlabel="Frozen reduction in noise-component error / noise floor",
           ylabel="Frozen change in GT high-frequency MSE",
           title="Late steps with residual ≤ 1.1 × noise floor")
    ax.legend()
    fig.savefig(source / "late_noise.png", dpi=180)
    plt.close(fig)


def run(args):
    images = {image: args.ffhq_dir / f"{image}.png" for image in IDS}
    checkpoint = args.model_dir / "ffhq_10m.pt"
    for path in [*images.values(), checkpoint]:
        if not path.is_file():
            raise FileNotFoundError(path)

    import numpy as np
    import torch
    from modules.diffusion_model import load_ffhq_model
    from modules.dataset_loader import tensor_to_image
    from modules.main_single import load_image_as_tensor
    from utils.a67_model_freeze import frozen_network
    from utils.diag_ffhq_four_tasks_unit import original_motion_kernel
    from utils.diag_learning_rate_ablation import set_seed
    from utils.diag_noise_feasible_zaps import metrics
    from utils.historical_ffhq_runtime import precision
    from utils.native_ray_transfer import CHECKPOINT
    from utils.paper_clock_alignment import digest
    from utils.shared_prefix_feedback import configuration
    from utils.shrink_multitask_runtime import make_operator

    if digest(checkpoint) != CHECKPOINT[1]:
        raise ValueError(f"Unexpected FFHQ checkpoint: {checkpoint}")
    config = configuration(TASK)
    parent = None
    if args.a102_root is not None:
        parent = json.loads((args.a102_root / "plan.json").read_text())
        parent_summary = json.loads((args.a102_root / "summary.json").read_text())
        if (parent["experiment"] != "A102_shared_prefix_feedback"
                or parent_summary["completed_cases"] != parent_summary["planned_cases"]
                or parent["configs"][TASK] != config
                or parent["checkpoint"]["sha256"] != CHECKPOINT[1]):
            raise ValueError("A102 parent must be complete and match configuration/checkpoint")
        kernel_path = args.a102_root / "motion_kernel.npy"
        if digest(kernel_path) != parent["motion_kernel_sha256"]:
            raise ValueError("A102 motion kernel changed")
        kernel = np.load(kernel_path, allow_pickle=False)
    else:
        kernel = original_motion_kernel(0)
    args.out.mkdir(parents=True, exist_ok=False)
    np.save(args.out / "motion_kernel.npy", kernel, allow_pickle=False)
    results = dict(status="running", device=args.device, torch=torch.__version__,
                   checkpoint_sha256=CHECKPOINT[1], task=TASK, sigma=SIGMA, config=config,
                   source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                          cwd=PROJECTS, text=True).strip(),
                   script_sha256=digest(Path(__file__)),
                   motion_kernel_sha256=digest(args.out / "motion_kernel.npy"),
                   a102_root=str(args.a102_root) if parent is not None else None, images={})

    def save():
        (args.out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")

    save()
    try:
        model = load_ffhq_model(str(args.model_dir), args.device)
        with (args.out / "per_step.csv").open("w", newline="") as csv_file:
            writer = None
            with precision("LEGACY_IEEE"), frozen_network(model.model):
                for image, path in images.items():
                    seed = 1000 + int(image)
                    operator = make_operator(dict(task=TASK), model.device, kernel=kernel)
                    gt = load_image_as_tensor(str(path)).to(model.device)
                    set_seed(seed)
                    with torch.no_grad():
                        mean = operator.H(gt)
                        if parent is None:
                            y = mean + SIGMA * torch.randn_like(mean)
                        else:
                            case = next(c for c in parent["cases"] if c["image_id"] == image and c["task"] == TASK)
                            if (case["image_sha256"] != digest(path) or case["sigma"] != SIGMA
                                    or case["seed"] != seed or case["measurement_seed"] != seed):
                                raise ValueError(f"A102 case differs: {image}")
                            folder = args.a102_root / "observations" / case["key"]
                            obs = json.loads((folder / "observation.json").read_text())
                            if digest(folder / "y.pt") != obs["sha256"] or obs["sigma"] != SIGMA:
                                raise ValueError(f"A102 observation differs: {image}")
                            y = torch.load(folder / "y.pt", map_location=model.device, weights_only=True)["y"]
                    if y.shape != mean.shape:
                        raise ValueError(f"Measurement shape differs: {image}")
                    set_seed(seed)
                    sampler, steps, losses = optimize_with_trace(model, operator, y, config)
                    started = time.perf_counter()
                    if not torch.isfinite(sampler._last_opt_x0).all():
                        raise RuntimeError(f"Nonfinite native output: {image}")
                    reconstruction = sampler._last_opt_x0.cpu()
                    torch.save(reconstruction, args.out / f"{image}_native.pt")
                    tensor_to_image(reconstruction.squeeze(0), denormalize=True).save(
                        args.out / f"{image}_native.png")
                    raw, rows = [], []
                    with torch.no_grad():
                        for index, step in enumerate(steps, 1):
                            data, d = diagnostics(step, sampler, gt, y - mean, SIGMA)
                            rows.append(dict(image=image, step=index, **data))
                            raw.append({key: value for key, value in step.items() if key != "clean"} | {"d": d})
                    torch.save(dict(y=y.cpu(), noise=(y-mean).cpu(), steps=raw), args.out / f"{image}_trace.pt")
                    if writer is None:
                        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    csv_file.flush()
                    late = [row for row in rows[LATE_STEP-1:] if row["residual_ratio"] <= 1.1]
                    results["images"][image] = dict(
                        image_sha256=digest(path), seed=seed, native_nfe=sampler._last_nfe,
                        native_optimizer_steps=len(losses), losses=losses, diagnostic_nfe=0,
                        native_instrumented_wall_seconds=sampler._last_opt_sec,
                        diagnostic_wall_seconds=time.perf_counter()-started,
                        metrics=metrics(reconstruction, gt.cpu()), grid=[step["t"] for step in steps],
                        negative_direction_steps=sum(row["r_dot_d"] < 0 for row in rows),
                        raw_scale_outside_half_to_double=sum(
                            row["gamma_raw"] is not None and not .5 <= row["gamma_raw"] <= 2 for row in rows),
                        late_near_floor_steps=len(late),
                        late_residual_noise_fit_and_hf_error=sum(
                            row["native_residual_drop_over_floor"] > 0
                            and row["noise_residual_drop_over_floor"] > 0
                            and row["hf_mse_change_native"] > 0
                            for row in late),
                        four_band_gain_ge_5pct_steps=sum(
                            row["w"] > 0 and row["band_gain_fraction"] is not None
                            and row["band_gain_fraction"] >= .05 for row in rows))
                    save()
                    print(f"Completed {image}", flush=True)
        plot(args.out)
        results["status"] = "completed"
    except BaseException as exc:
        results.update(status="failed", error=repr(exc))
        raise
    finally:
        save()
    print(json.dumps(results["images"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("run")
    capture.add_argument("--ffhq-dir", type=Path, required=True)
    capture.add_argument("--model-dir", type=Path, required=True)
    capture.add_argument("--a102-root", type=Path, help="Reuse the completed A102 motion observations")
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--device", default="cpu")
    render = commands.add_parser("plot")
    render.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        plot(args.out)


if __name__ == "__main__":
    main()
