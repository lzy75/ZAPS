"""Paired final-unroll diagnostics on the five fixed A160 motion measurements."""
import argparse
from collections import defaultdict
import csv
import hashlib
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import textwrap

PROJECTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECTS), str(PROJECTS.parent)]
ARMS = ('BASE', 'SCALAR', 'OURS')
ARCHIVED = {
    '00020': 'ce136ff706701877a05e53e1570649e9e43dc3d09e0fe98506be36b811dbb1bd',
    '00021': '0cf83787d5314be84fbf40522889104e81e50fb05b2e2acf559b2d10dc9770eb',
    '00022': '80f9a313c93a73bb2b48670d685011bc3fbacdb83562ebd0eb6292fa4519558e',
    '00023': 'fecac1c91ac189f594da6baf56a2f36d766b1b092b61a2f039c761e115f8b983',
    '00024': 'ee8df4e88c63c951b17f6f5b6d44ae7054994b2ae871d5d1973020826281f678',
}
EXPECTED_GRID = [999, 916, 833, 750, 667, 666, 629, 592, 555, 518, 482, 445, 408,
                 371, 334, 333, 309, 285, 262, 238, 214, 190, 166, 143, 119, 95,
                 71, 48, 24, 0]
SIGMA = .05
LATE = 21


def read(path):
    return json.loads(path.read_text())


def tensor_sha(tensor):
    # Byte-identical to the A160 tensor fingerprint.
    array = tensor.detach().cpu().contiguous().numpy()
    header = dict(dtype=str(tensor.dtype), shape=list(tensor.shape))
    payload = json.dumps(header, sort_keys=True).encode() + b'\0'
    return hashlib.sha256(payload + array.astype(array.dtype.newbyteorder('<'), copy=False).tobytes()).hexdigest()


def inputs(root, archived=ARCHIVED):
    import numpy as np
    import torch
    from utils.paper_clock_alignment import digest
    from utils.shared_prefix_feedback import configuration

    common = read(root / 'resolved_config.json')
    cell = root / 'cells/zaps_motion_deblur'
    config = read(cell / 'resolved_config.json')
    if (common['experiment'], common['sigma'], common['precision']) != ('A160', SIGMA, 'LEGACY_IEEE'):
        raise ValueError(f'Unexpected A160 root: {root}')
    if (config['host'], config['task'], config['grid'], config['positions'], config['sampler']) != (
            'zaps', 'motion_deblur', EXPECTED_GRID, EXPECTED_GRID, configuration('motion_deblur')):
        raise ValueError('A160 motion protocol or grid differs')
    kernel_path = Path(config['kernel']['path'])
    if digest(kernel_path) != config['kernel']['sha256']:
        raise ValueError('Archived A160 motion kernel hash differs')
    kernel = np.load(kernel_path, allow_pickle=False)
    if kernel.shape != (61, 61) or kernel.dtype != np.float32 or not np.isfinite(kernel).all():
        raise ValueError('Invalid archived motion kernel')
    model_path = Path(common['checkpoint']['path'])
    if digest(model_path) != common['checkpoint']['sha256']:
        raise ValueError('Archived A160 checkpoint hash differs')
    cases = []
    for image, expected_sha in archived.items():
        case, = [c for c in config['cases'] if c['image_id'] == image]
        folder = cell / 'cases' / image
        marker = read(folder / 'completed.json')
        attempt = marker['attempt']
        if not attempt.startswith('attempt-') or Path(attempt).name != attempt:
            raise ValueError(f'Invalid attempt for {image}')
        attempt = folder / 'attempts' / attempt
        run_path = attempt / 'run.json'
        if digest(run_path) != marker['run_sha256']:
            raise ValueError(f'Archived case record changed: {image}')
        record = read(run_path)
        if (record['status'] != 'complete' or record['case'] != case
                or record['identity'] != marker['identity']
                or digest(case['image']) != case['image_sha256'] or case['sigma'] != SIGMA):
            raise ValueError(f'A160 case identity differs: {image}')
        observation = attempt / 'observation.pt'
        if digest(observation) != record['observation']['file_sha256']:
            raise ValueError(f'Archived observation file hash differs: {image}')
        saved = torch.load(observation, map_location='cpu', weights_only=True)
        if (saved['mask'] is not None or saved['y'].shape != (1, 3, 256, 256)
                or tensor_sha(saved['y']) != expected_sha
                or record['observation']['y']['sha256'] != expected_sha):
            raise ValueError(f'Historical observation tensor identity differs: {image}')
        cases.append((case, saved['y'], record))
    return config, model_path, kernel, cases


def dot(first, second):
    return float((first.double() * second.double()).sum())


def run_suffix(model, op, y, truth, config, prefix, arm):
    import torch
    from modules.zaps_algorithm import ZAPS
    from utils.a118_blur_transfer_runtime import refinement
    from utils.diag_a139_extend_late_diagonal import ObservedResponse
    from utils.directional_reliability import subbands
    from utils.noise_signal_shrink import select

    zaps = ZAPS(model, op, **config)
    entry = prefix['entry']
    if not torch.equal(zaps.tau.cpu(), entry['tau']):
        raise RuntimeError('Shared prefix grid differs')
    zaps.zeta.copy_(entry['zeta'].to(model.device))
    zaps.D.copy_(entry['D'].to(model.device))
    noise = y - op.H(truth)
    rows, raw, k1_rows = [], [], []
    view = ObservedResponse(op)
    solve = refinement(zaps.dwt, 'A118_DIAGONAL', defaultdict(int), k1_rows)
    floor = y.numel() * SIGMA**2
    layout = [(name, slc) for name, slc in subbands(*truth.shape[-2:], zaps.dwt.level)
              if not name.startswith('LL')]

    def update(clean, q, residual, ab, t, next_t):
        a = float(ab.sqrt().clamp_min(1e-8))
        d = op.H(q / a)
        dd = dot(d, d)
        rd = dot(residual, d)
        r2 = dot(residual, residual)
        gamma_unshrunk = rd / dd if dd > 1e-24 else None
        # The A160 selector evaluates the cached-state forward difference.
        selector_d = (op.H(clean + q / a) - op.H(clean)).double()
        scalar = select(dot(residual, selector_d), r2, dot(selector_d, selector_d), y.numel(), SIGMA)
        anchor = scalar['gamma'] * q
        if arm == 'OURS':
            correction = solve(view, q, residual.double().flatten(), float(ab), scalar, t)
        else:
            correction = q if arm == 'BASE' else anchor

        actual_response = d if arm == 'BASE' else op.H(correction / a)
        target = scalar['weight'] * residual.double()
        scalar_response = view.H(anchor / a)
        scalar_error = scalar_response.double() - target
        applied_error = actual_response.double() - target
        scalar_e = dot(scalar_error, scalar_error)
        applied_e = dot(applied_error, applied_error)
        if arm == 'OURS':
            gate = k1_rows[-1]
            limit = 2e-5 * max(1., gate['proxy_initial'])
            if (not math.isfinite(applied_e) or .5*applied_e > gate['proxy_initial'] + limit
                    or abs(.5*applied_e - gate['proxy_final']) > limit):
                raise RuntimeError(f'A160 K1 measured-objective gate failed at t={t}')

        base_coeff = zaps.dwt.analysis(clean - truth)
        applied_coeff = zaps.dwt.analysis(correction / a)
        scalar_back = zaps.dwt.analysis(view.Ht(scalar_error.to(y.dtype)))
        applied_back = zaps.dwt.analysis(view.Ht(applied_error.to(y.dtype)))
        detail = {}
        hf_delta, count = 0., 0
        for name, (ys, xs) in layout:
            base = base_coeff[..., ys, xs].double()
            delta = applied_coeff[..., ys, xs].double()
            hf_delta += float((delta * (2*base + delta)).sum())
            count += delta.numel()
            for label, coeff in (('scalar', scalar_back), ('applied', applied_back)):
                values = coeff[..., ys, xs]
                detail[f'{label}_backproj_mse_{name}'] = dot(values, values) / values.numel()
        r_after = residual.double() - actual_response.double()
        response2 = dot(actual_response, actual_response)
        rows.append(dict(step=len(rows)+1, t=t, t_prev=next_t, sqrt_alpha_bar=a,
                         q_norm=dot(q, q)**.5, d_norm=dd**.5, r_norm=r2**.5,
                         r_dot_d=rd, native_gamma_raw=gamma_unshrunk,
                         scalar_gamma=scalar['gamma'], weight=scalar['weight'],
                         applied_target_gamma=(dot(target, actual_response)/response2
                                               if response2 > 1e-24 else None),
                         residual_before_over_floor=r2/floor,
                         residual_after_over_floor=dot(r_after, r_after)/floor,
                         noise_fit_gain_over_floor=(2*dot(noise, actual_response)-response2)/floor,
                         hf_error_change=hf_delta/count, scalar_error=scalar_e,
                         applied_error=applied_e, **detail))
        raw.append(dict(t=t, a=a, q=q.cpu(), d=d.cpu(), r=residual.cpu(), delta=correction.cpu(),
                        applied_d=actual_response.cpu()))
        return correction

    native = ZAPS._reverse_diffusion
    source = textwrap.dedent(inspect.getsource(native))
    old = 'x = x_uncond + correction'
    new = 'x = x_uncond + update(x0_pred, correction, residual, ab_t, t_curr, t_prev)'
    if source.count(old) != 1:
        raise RuntimeError('Native final-unroll correction location differs')
    namespace = dict(native.__globals__, update=update)
    exec(compile(source.replace(old, new, 1), inspect.getfile(native), 'exec'), namespace)
    torch.set_rng_state(entry['cpu_rng'])
    if entry['cuda_rng']:
        torch.cuda.set_rng_state_all(entry['cuda_rng'])
    nfe = [0]
    out = namespace[native.__name__](zaps, y, nfe_counter=nfe, init_noise=entry['initial'])
    if nfe[0] != len(entry['tau']) or [row['t'] for row in rows] != entry['tau'].tolist()[::-1]:
        raise RuntimeError(f'Unexpected suffix grid or count: {arm}')
    rng = (torch.get_rng_state(), *(
        torch.cuda.get_rng_state_all() if str(model.device).startswith('cuda') else []))
    return out.cpu(), rows, raw, rng


def aggregate(rows):
    native = [r for r in rows if r['native_gamma_raw'] is not None]
    late = [r for r in rows if r['step'] >= LATE]
    near = [r for r in late if r['residual_before_over_floor'] <= 1.1]
    return dict(
        native_underpush=sum(r['native_gamma_raw'] > 2 for r in native),
        native_overshoot_increase=sum(0 <= r['native_gamma_raw'] < .5 for r in native),
        native_reverse=sum(r['r_dot_d'] < 0 for r in rows),
        late_near_floor=len(near),
        late_cross_below_floor=sum(r['residual_before_over_floor'] > 1 >= r['residual_after_over_floor']
                                   for r in late),
        late_near_floor_noise_and_hf_harm=sum(
            r['noise_fit_gain_over_floor'] > 0 and r['hf_error_change'] > 0 and
            r['residual_after_over_floor'] < r['residual_before_over_floor'] for r in near),
        late_noise_and_hf_harm_all=sum(r['noise_fit_gain_over_floor'] > 0 and r['hf_error_change'] > 0
                                      for r in late),
        beats_same_state_scalar_by_5pct=sum(
            r['scalar_error'] > 1e-24 and r['applied_error'] <= .95*r['scalar_error'] for r in rows))


def plot(root, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(1, 31)
    colors = dict(BASE='#2c5b82', SCALAR='#ad6529', OURS='#18766a')
    fig, ax = plt.subplots(3, 2, figsize=(13, 10), layout='constrained', sharex=True)
    columns = ('native_gamma_raw', 'residual_before_over_floor', 'residual_after_over_floor',
               'noise_fit_gain_over_floor', 'hf_error_change', 'applied_target_gamma')
    labels = ('Native direction optimal scale (raw r)', 'Pre-update residual / noise floor',
              'Frozen post-update residual / noise floor', 'Noise fitting gain / noise floor',
              'Change in GT detail MSE', 'Optimal rescale of applied step (same target)')
    for axis, column, label in zip(ax.flat, columns, labels):
        for arm in ARMS:
            series = np.array([[row[column] if row[column] is not None else np.nan for row in rows
                                if row['image'] == image and row['arm'] == arm] for image in ARCHIVED])
            for line in series:
                axis.plot(x, line, color=colors[arm], alpha=.15, linewidth=.9)
            median = np.ma.median(np.ma.masked_invalid(series), axis=0).filled(np.nan)
            axis.plot(x, median, color=colors[arm], label=arm)
        axis.axvspan(LATE, 30, color='#ddd', alpha=.3)
        axis.axhline(1 if 'residual' in column or 'gamma' in column else 0, color='#666', linestyle='--')
        axis.set_ylabel(label)
        axis.grid(alpha=.18)
    for axis in (ax[0,0], ax[2,1]):
        axis.set_yscale('symlog', linthresh=1)
    for axis in (ax[0,1], ax[1,0]):
        axis.set_yscale('log')
        axis.axhline(1.1, color='#999', linestyle=':')
    ax[0,0].legend(ncol=3)
    for axis in ax[-1]:
        axis.set_xlabel('Step in the final unroll')
    fig.savefig(root / 'trajectory.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), layout='constrained', sharex=True)
    bands = sorted(key.removeprefix('scalar_backproj_mse_') for key in rows[0]
                   if key.startswith('scalar_backproj_mse_'))
    ours = [row for row in rows if row['arm'] == 'OURS']
    maps = []
    for prefix in ('scalar', 'applied'):
        a = np.array([[np.median([r[f'{prefix}_backproj_mse_{band}'] for r in ours if r['step'] == step])
                       for step in x] for band in bands])
        maps.append(np.log10(np.maximum(a, 1e-24)))
    low, high = min(array.min() for array in maps), max(array.max() for array in maps)
    for axis, a, title in zip(axes, maps, ('Scalar only at each OURS state', 'K1 at the same states')):
        heat = axis.imshow(a, aspect='auto', interpolation='none', vmin=low, vmax=max(high, low+.01),
                           extent=(.5, 30.5, len(bands)-.5, -.5))
        axis.set_yticks(range(len(bands)), bands)
        axis.set_title(title)
    for image in ARCHIVED:
        series = [r for r in ours if r['image'] == image]
        gains = [100 * (1-r['applied_error']/r['scalar_error']) if r['scalar_error'] > 1e-24
                 else np.nan for r in series]
        axes[-1].plot(x, gains, label=image)
    axes[-1].legend(ncol=5)
    axes[-1].set_ylabel('K1 error reduction (%)')
    axes[-1].set_xlabel('Step in the final unroll')
    axes[-1].grid(alpha=.2)
    fig.colorbar(heat, ax=axes[:2], label='log10 median backprojected coefficient MSE')
    fig.savefig(root / 'subbands.png', dpi=170)
    plt.close(fig)


def run(args):
    import torch
    from modules.dataset_loader import tensor_to_image
    from modules.diffusion_model import FFHQDiffusionModel
    from modules.main_single import load_image_as_tensor
    from utils.a67_model_freeze import frozen_network
    from utils.diag_noise_feasible_zaps import metrics
    from utils.historical_ffhq_runtime import precision
    from utils.shared_prefix_feedback_runtime import make_operator, train_prefix

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the selected Python environment')
    config, model_path, kernel, cases = inputs(args.a160_root)
    if shutil.disk_usage(args.out.parent).free < 3 * 1024**3:
        raise RuntimeError('Need 3 GiB of free space for the raw traces and metrics')
    args.out.mkdir()
    summary = dict(status='running', parent=str(args.a160_root), images={},
                   suffix_optimizer_backwards=0, per_case_prefix_forwards=270,
                   per_case_total_forwards=360, per_method_effective_forwards=300)

    def write():
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')

    write()
    all_rows = []
    try:
        model = FFHQDiffusionModel(str(model_path), device='cuda:0')
        with precision('LEGACY_IEEE'), frozen_network(model.model), (
                args.out / 'per_step.csv').open('w', newline='') as stream:
            writer = None
            for case, measurement, historical in cases:
                image = case['image_id']
                print(f'A160 replay {image}: begin', flush=True)
                op = make_operator(case, model.device, kernel=kernel)
                y = measurement.to(model.device)
                truth = load_image_as_tensor(case['image']).to(model.device)
                prefix = train_prefix(model, op, y, case)
                if prefix['nfe_counter'] != 270:
                    raise RuntimeError('Incorrect shared prefix NFE')
                result = dict(observation_sha256=ARCHIVED[image], arms={})
                summary['images'][image] = result
                reference_rng = None
                for arm in ARMS:
                    with torch.no_grad():
                        output, records, raw, rng = run_suffix(
                            model, op, y, truth, config['sampler'], prefix, arm)
                    if reference_rng is None:
                        reference_rng = rng
                    if any(not torch.equal(first, second) for first, second in zip(reference_rng, rng)):
                        raise RuntimeError(f'Final paired RNG differs: {image}/{arm}')
                    if not torch.isfinite(output).all():
                        raise RuntimeError(f'Nonfinite output: {image}/{arm}')
                    torch.save(raw, args.out / f'{image}_{arm}_trace.pt')
                    tensor_to_image(output.squeeze(0), denormalize=True).save(args.out / f'{image}_{arm}.png')
                    records = [dict(image=image, arm=arm, **row) for row in records]
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                        writer.writeheader()
                    writer.writerows(records)
                    stream.flush()
                    all_rows.extend(records)
                    scores = metrics(output, truth.cpu())
                    arm_result = dict(metrics=scores, counters=aggregate(records))
                    if arm != 'SCALAR':
                        ref = historical['arms'][arm]['quality']
                        delta = {key: scores[key]-ref[key] for key in ref}
                        arm_result['archive_delta'] = delta
                        arm_result['archive_replay_close'] = all(
                            abs(delta[k]) <= tol for k, tol in
                            dict(psnr=.02, ssim=.002, lpips=.002).items())
                    result['arms'][arm] = arm_result
                    write()
                    print(image, arm, json.dumps(arm_result), flush=True)
        if len(all_rows) != 450:
            raise RuntimeError('Expected 450 paired step records')
        plot(args.out, all_rows)
        summary['archive_replay_close'] = all(
            arm['archive_replay_close'] for image in summary['images'].values()
            for name, arm in image['arms'].items() if name != 'SCALAR')
        summary['status'] = 'completed'
    except BaseException as exc:
        summary.update(status='failed', error=repr(exc))
        raise
    finally:
        write()
    print(f'Completed: {args.out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a160-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    run(parser.parse_args())
