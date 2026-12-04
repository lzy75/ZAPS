"""A160: paired native BASE vs original shrinkage, scalar anchor, and physical K1."""
import argparse
import csv
from contextlib import nullcontext
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

from utils import a156_frozen_scalar_evidence as evidence
from utils import a160_ffhq_protocol as protocol
from utils import a160_native_runtime as rt
from utils.a54_session import exclusive

ARMS, METRICS, files = rt.ARMS, rt.parent.METRICS, rt.files
GALLERY = ('GT.png', 'OBS.png', 'BASE.png', 'OURS.png')
ARTIFACTS = ('observation.pt', 'BASE_trace.json', 'OURS_trace.json')


def requested_hosts(value):
    hosts = tuple(host.strip() for host in value.split(','))
    if not hosts or len(set(hosts)) != len(hosts) or not set(hosts) <= set(rt.HOSTS):
        raise argparse.ArgumentTypeError('Use unique host names from zaps,pigdm,dps')
    return hosts


def bind_json(path, value):
    if path.exists():
        files.require(files.read(path) == value, f'A160 incompatible persisted identity: {path}')
    else:
        files.write(path, value)


def cell_path(root, name):
    return root / 'cells' / name


def qualify_session(root, hosts, images, a102, a154):
    present = set()
    cells = root / 'cells'
    if cells.exists():
        for folder in cells.iterdir():
            files.require(folder.is_dir() and folder.name in protocol.CELL_NAMES and
                          ((folder / 'resolved_config.json').is_file() or
                           all(path.name == 'resolved_config.json.tmp' for path in folder.iterdir())),
                          f'A160 unexpected or unbound cell: {folder}')
            present.add(folder.name.split('_', 1)[0])
    all_hosts = tuple(host for host in rt.HOSTS if host in present or host in hosts)
    common, configs, gate = protocol.qualify(all_hosts, images, a102, a154)
    common_path = root / 'resolved_config.json'
    if common_path.exists():
        files.require(files.read(common_path) == common, 'A160 root code, input, software or protocol changed')
    elif root.exists():
        files.require(all(path.name in ('.a160.lock', 'logs', 'resolved_config.json.tmp') for path in root.iterdir()),
                      'A160 output root has files without an A160 configuration')
    for name, (cfg, _) in configs.items():
        path = cell_path(root, name) / 'resolved_config.json'
        if path.exists():
            files.require(files.read(path) == cfg, f'A160 cell configuration or inputs changed: {name}')
    return common, configs, gate


def pair_id(common, cfg, case):
    return protocol.identity(dict(common=common, cell=cfg, case=case))


def pair_artifacts(case):
    return (*ARTIFACTS, *GALLERY) if case['image_id'] in protocol.REPRESENTATIVES else ARTIFACTS


def validate_pair(folder, row, cfg, case, expected):
    files.require(row['status'] == 'complete' and row['case'] == case and row['identity'] == expected and
                  type(row['arms']) is dict and set(row['arms']) == set(ARMS),
                  f'A160 pair identity or arms differ: {folder}')
    required = pair_artifacts(case)
    files.require(set(row['artifacts']) == set(required) and
                  all(files.digest(folder / name) == row['artifacts'][name] for name in required),
                  f'A160 completed pair artifact changed: {folder}')
    files.require(math.isfinite(row['adjoint_error']) and 0 <= row['adjoint_error'] <= 2e-5,
                  f'A160 completed pair lacks the adjoint gate: {folder}')
    base, ours = (row['arms'][arm] for arm in ARMS)
    files.require(base['pairing'] == ours['pairing'] and base['pairing']['entry'] and
                  base['observation'] == ours['observation'] == row['observation'],
                  f'A160 observation, initial state, or RNG differs: {folder}')
    for arm, record in row['arms'].items():
        rt.check_budget(cfg, record['counts'])
        files.require(record['status'] == 'complete' and math.isfinite(record['seconds']) and
                      record['seconds'] > 0 and set(record['quality']) == set(METRICS) and
                      all(math.isfinite(x) for x in record['quality'].values()) and
                      math.isfinite(record['raw_mse']) and record['raw_mse'] >= 0 and
                      math.isfinite(record['observation_mse']) and record['observation_mse'] >= 0 and
                      type(record['k1_positions']) is int and type(record['k1_updates']) is int and
                      record['k1_positions'] == (len(cfg['positions']) if arm == 'OURS' else 0) and
                      0 <= record['k1_updates'] <= record['k1_positions'], f'A160 invalid {arm} in {folder}')


def load_pair(folder, cfg, case, expected):
    pointer = folder / 'completed.json'
    if not pointer.exists():
        return None
    marker = files.read(pointer)
    attempt = marker['attempt']
    files.require(marker['identity'] == expected and attempt.startswith('attempt-') and
                  Path(attempt).name == attempt, f'A160 incompatible per-pair marker: {pointer}')
    run = folder / 'attempts' / attempt / 'run.json'
    row, ref = evidence.read_source(run)
    files.require(ref['sha256'] == marker['run_sha256'], f'A160 completed pair record changed: {run}')
    validate_pair(run.parent, row, cfg, case, expected)
    return row


def publish_pair(folder, attempt, row, cfg, case, expected):
    marker = folder / 'completed.json'
    files.require(not marker.exists(), f'A160 pair completed concurrently: {folder}')
    validate_pair(attempt, row, cfg, case, expected)
    record = attempt / 'run.json'
    files.write(record, row)
    with record.open('rb') as stream:
        os.fsync(stream.fileno())
    files.write(marker, dict(attempt=attempt.name, identity=expected, run_sha256=files.digest(record)))


def gallery(folder, host, op, y, mask, truth, outputs):
    import torch
    from modules.dataset_loader import tensor_to_image

    observation = y
    if mask is not None:
        with torch.no_grad():
            observation = op.Ht(y.to(op.device)).cpu() if host == 'pigdm' else y
        observation = observation.where(mask.cpu().bool(), -1.)
    for name, value in zip(GALLERY, (truth, observation, *(outputs[arm] for arm in ARMS))):
        tensor_to_image(value.squeeze(0), denormalize=True).save(folder / name, format='PNG')


def paired_csv_row(cfg, row):
    result = dict(host=cfg['host'], task=cfg['task'], image_id=row['case']['image_id'],
                  observation_sha256=row['observation']['y']['sha256'], gpu=row['device']['uuid'])
    for arm in ARMS:
        record = row['arms'][arm]
        counts = record['counts']
        result.update({f'{arm}_{metric}': record['quality'][metric] for metric in METRICS},
                      **{f'{arm}_raw_mse': record['raw_mse'], f'{arm}_seconds': record['seconds'],
                         f'{arm}_observation_mse': record['observation_mse'],
                         f'{arm}_F': counts['forwards'], f'{arm}_VJP': counts['input_vjp_completed'],
                         f'{arm}_optimizer_B': counts['optimizer_backward_completed'],
                         f'{arm}_physical_Ht_VJP': counts['physical_Ht_vjp_completed'],
                         f'{arm}_timing_status': record['timing_status'], f'{arm}_K1_updates': record['k1_updates']})
    for metric in METRICS:
        result[f'delta_{metric}'] = result[f'OURS_{metric}'] - result[f'BASE_{metric}']
    result['OURS_over_BASE_seconds'] = result['OURS_seconds'] / result['BASE_seconds']
    return result


def summarize(rows):
    stats = {}
    for metric in METRICS:
        delta = f'delta_{metric}'
        sign = -1 if metric == 'lpips' else 1
        worst = min(rows, key=lambda row: sign * row[delta])
        wins = sum(sign * row[delta] > 0 for row in rows)
        stats[metric] = dict(BASE=statistics.mean(row[f'BASE_{metric}'] for row in rows),
                             OURS=statistics.mean(row[f'OURS_{metric}'] for row in rows),
                             delta=statistics.mean(row[delta] for row in rows), wins=wins,
                             win_rate=wins / len(rows), ties=sum(row[delta] == 0 for row in rows),
                             worst_id=worst['image_id'], worst_delta=worst[delta])

    def mean_seconds(arm):
        return statistics.mean(row[f'{arm}_seconds'] for row in rows)

    clocks = dict(pair_ratio_median=statistics.median(row['OURS_over_BASE_seconds'] for row in rows),
                  arm_means_ratio=mean_seconds('OURS') / mean_seconds('BASE'),
                  BASE=mean_seconds('BASE'), OURS=mean_seconds('OURS'),
                  no_other_pid_pairs=sum(all(row[f'{arm}_timing_status'] == 'no_other_pid_sampled'
                                             for arm in ARMS) for row in rows),
                  gpu_uuids=sorted({row['gpu'] for row in rows}))
    counts = {arm: {key: rows[0][f'{arm}_{key}'] for key in ('F', 'VJP', 'optimizer_B')} for arm in ARMS}
    return dict(metrics=stats, timing=clocks, per_image_counts=counts)


def write_report(root, common, rows, *, error=None):
    expected = len(protocol.IDS)
    paired = [record for name in protocol.CELL_NAMES for record in rows.get(name, ())]
    total = expected * len(protocol.CELL_NAMES)
    status = 'failed' if error else ('complete' if len(paired) == total else 'partial')
    totals = {arm: {key: sum(row[f'{arm}_{key}'] for row in paired) for key in ('F', 'VJP', 'optimizer_B')}
              for arm in ARMS}
    report = dict(experiment='A160', status=status, code=common['code'], complete_pairs=len(paired),
                  planned_pairs=total, paired_totals=totals, cells={})
    lines = [f'A160 {status} | validated pairs {len(paired)}/{total}',
             f'commit={common["code"]["commit"]} parent={common["code"]["native_parent"]}',
             'FFHQ 00020–00029, sigma=0.05 in model coordinates; delta=OURS−BASE.',
             'PSNR/SSIM higher is better; LPIPS lower is better. Reported F/VJP count denoiser work.',
             'Physical adjoint VJP calls (ZAPS/DPS SR) are measured separately in paired_per_image.csv.',
             f'Validated totals BASE {totals["BASE"]}; OURS {totals["OURS"]}.',
             'Clocks include native reconstruction to CPU output; observation creation and metrics are separate.']
    if error:
        report['error'] = error
        lines.append(f'Failure: {error}')
    for name in protocol.CELL_NAMES:
        data = rows.get(name, ())
        state = 'complete' if len(data) == expected else ('partial' if data else 'pending')
        field = report['cells'][name] = dict(status=state, pairs=len(data), required=expected)
        lines.append(f'{name} | {state} {len(data)}/{expected}')
        if not data:
            continue
        group = field['group'] = summarize(data)
        if state == 'complete':
            metrics = group['metrics']
            joint = (metrics['psnr']['delta'] >= .1 and metrics['psnr']['wins'] >= 7 and
                     metrics['ssim']['delta'] >= 0 and metrics['lpips']['delta'] <= 0)
            field['joint_quality_gate'] = joint
            lines.append(f'  Joint quality gate {"PASS" if joint else "FAIL"}')
        for metric, row in group['metrics'].items():
            lines.append(f'  {metric.upper()} BASE={row["BASE"]:.6f} OURS={row["OURS"]:.6f} '
                         f'Δ={row["delta"]:+.6f} wins={row["wins"]}/{len(data)} ({row["win_rate"]:.0%}), '
                         f'ties={row["ties"]}, worst={row["worst_id"]} ({row["worst_delta"]:+.6f})')
        timing = group['timing']
        lines.append(f'  Wall BASE={timing["BASE"]:.3f}s OURS={timing["OURS"]:.3f}s '
                     f'pair median OURS/BASE={timing["pair_ratio_median"]:.4f}x, '
                     f'arm means ratio={timing["arm_means_ratio"]:.4f}x, '
                     f'no other GPU PID sampled={timing["no_other_pid_pairs"]}/{len(data)}, '
                     f'GPU={",".join(timing["gpu_uuids"])}')
        lines.append('  Per image ' + ', '.join(
            f'{arm} {counts["F"]}F/{counts["VJP"]}VJP/{counts["optimizer_B"]}B'
            for arm, counts in group['per_image_counts'].items()))
    files.write(root / 'summary.json', report)
    csv_path = root / 'paired_per_image.csv'
    temporary = csv_path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        if paired:
            writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
    temporary.replace(csv_path)
    summary_path = root / 'SUMMARY.txt'
    temporary = summary_path.with_suffix('.txt.tmp')
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(summary_path)


def run_pair(folder, common, cfg, case, kernel, model, wave, device, gpu):
    import torch

    host = cfg['host']
    expected = pair_id(common, cfg, case)
    attempts = folder / 'attempts'
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=attempts))
    row = dict(case=case, identity=expected, status='running', arms={}, device=device)
    persist = attempt / 'run.json'
    files.write(persist, row)
    try:
        files.require(files.digest(case['image']) == case['image_sha256'], 'A160 GT changed since preflight')
        truth = rt.load_truth(host, case['image'])
        op = rt.parent.operator(host, case, model.device, kernel)
        row['adjoint_error'] = rt.adjoint_gate(op, truth.to(model.device))
        y = rt.observe(op, truth.to(model.device), case)
        mask = rt.mask_of(op)
        obs_path = attempt / 'observation.pt'
        torch.save(dict(y=y, mask=None if mask is None else mask.cpu()), obs_path)
        obs_sha = files.digest(obs_path)
        row['observation'] = dict(y=rt.evidence.tensor_id(y), mask=rt.masked_identity(mask), file_sha256=obs_sha)
        outputs = {}
        order = ARMS if int(case['image_id']) % 2 == 0 else ARMS[::-1]
        for arm in order:
            result = row['arms'][arm] = dict(status='running')
            files.write(persist, row)
            synchronize = torch.cuda.synchronize if str(model.device).startswith('cuda') else lambda: None

            def sample():
                payload = torch.load(obs_path, weights_only=True, map_location='cpu')
                observed = dict(y=rt.evidence.tensor_id(payload['y']),
                                mask=rt.masked_identity(payload['mask']), file_sha256=obs_sha)
                files.require(observed == row['observation'], 'A160 loaded observation values or mask changed')
                return rt.reconstruct(cfg, case, arm, model, wave, payload['y'].to(model.device),
                                      observed['mask'], kernel, counts, progress)

            def progress(step, _counts):
                if step % (250 if host == 'dps' else 50) == 0:
                    print(f'A160 {host}/{case["key"]}/{arm} {step}/{len(cfg["grid"])}', flush=True)

            counts = {}
            try:
                files.require(files.digest(obs_path) == obs_sha, 'A160 saved observation changed')
                timing = rt.a154.confirmed.gpu_samples(gpu) if gpu is not None else nullcontext([])
                with rt.counted(model) as counts, timing as samples:
                    (out, pairing, trace), seconds = rt.clock.clocks(synchronize, sample)
                scores = rt.a154.bridge.output_metrics(out, truth)
                with torch.no_grad():
                    view = rt.panel.parent.ObservedResponse(op)
                    target = y.to(model.device)
                    fitted = view.H(out.to(model.device))
                    if view.selected is not None:
                        target = target[view.selected]
                    observation_mse = float((fitted.double() - target.double()).square().mean())
                files.write(attempt / f'{arm}_trace.json', trace)
                result.update(status='complete', quality={key: float(scores['quality'][key]) for key in METRICS},
                              raw_mse=float(scores['raw_mse']), observation_mse=observation_mse,
                              seconds=seconds, pairing=pairing,
                              observation=row['observation'], k1_positions=len(trace),
                              k1_updates=sum(item['updates'] for item in trace), gpu_samples=samples,
                              timing_status=rt.a154.confirmed.timing_status(samples))
                outputs[arm] = out
            except BaseException as error:
                result.update(status='failed', error=repr(error))
                if hasattr(error, 'trace'):
                    files.write(attempt / f'{arm}_failure_trace.json', error.trace)
                raise
            finally:
                result['counts'] = counts
                files.write(persist, row)
            print(f'A160 {host}/{case["key"]}/{arm} {result["quality"]} {seconds:.2f}s', flush=True)
        if case['image_id'] in protocol.REPRESENTATIVES:
            gallery(attempt, host, op, y, mask, truth, outputs)
        row.update(status='complete', artifacts={name: files.digest(attempt / name) for name in pair_artifacts(case)})
        publish_pair(folder, attempt, row, cfg, case, expected)
        return row
    except BaseException as error:
        if not (folder / 'completed.json').exists():
            row.update(status='failed', error=repr(error))
            files.write(persist, row)
        raise


def load_completed(root, common, configs):
    rows, pending = {}, {}
    for name, (cfg, _) in configs.items():
        rows[name], pending[name] = [], []
        folder = cell_path(root, name) / 'cases'
        if folder.exists():
            files.require({path.name for path in folder.iterdir()} <= set(protocol.IDS),
                          f'A160 unknown case directory under {folder}')
        for case in cfg['cases']:
            row = load_pair(folder / case['image_id'], cfg, case, pair_id(common, cfg, case))
            if row is None:
                pending[name].append(case)
            else:
                rows[name].append(paired_csv_row(cfg, row))
    return rows, pending


def execute(root, hosts, gpu, common, configs, gate):
    import torch
    from modules.diffusion_model import FFHQDiffusionModel
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters
    from utils.historical_ffhq_runtime import precision

    bind_json(root / 'resolved_config.json', common)
    for name, (cfg, _) in configs.items():
        bind_json(cell_path(root, name) / 'resolved_config.json', cfg)
    files.write(root / 'cpu_preflight.json', gate)
    rows, pending = load_completed(root, common, configs)
    active = [name for name in protocol.CELL_NAMES if name in pending and pending[name] and
              configs[name][0]['host'] in hosts]
    write_report(root, common, rows)
    if not active:
        print('A160 requested hosts have no remaining pairs', flush=True)
        return
    stage = 'GPU admission'
    try:
        rt.panel.admission.check(torch, root)
        with precision(common['precision']) as policy:
            device = evidence.device_environment(torch, gpu, policy)
            files.require(device['default_dtype'] == 'torch.float32', 'A160 requires native float32')
            stage = 'model load'
            model = FFHQDiffusionModel(common['checkpoint']['path'], device='cuda:0')
            files.require(all(p.dtype == torch.float32 for p in model.model.parameters()), 'A160 model dtype differs')
            wave = OrthogonalDWT2D(wave='db4', level=3).to(model.device)
            with frozen_network(model.model), rt.native.dps_reference_scope():
                for name in active:
                    cfg, kernel = configs[name]
                    mode = nullcontext() if cfg['host'] == 'zaps' else input_vjp_parameters(model.model)
                    with mode:
                        for case in pending[name]:
                            stage = f'{name}/{case["image_id"]}'
                            folder = cell_path(root, name) / 'cases' / case['image_id']
                            row = run_pair(folder, common, cfg, case, kernel, model, wave, device, gpu)
                            rows[name].append(paired_csv_row(cfg, row))
                            rows[name].sort(key=lambda item: item['image_id'])
                            write_report(root, common, rows)
    except BaseException as error:
        write_report(root, common, rows, error=f'{stage}: {error!r}')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Qualify actual input, source and operator paths on CPU')
    parser.add_argument('--hosts', type=requested_hosts, default=os.getenv('A160_HOSTS', ','.join(rt.HOSTS)))
    parser.add_argument('--gpu', type=int, default=os.getenv('A160_GPU', '0'))
    parser.add_argument('--root', type=Path, default=protocol.ROOT)
    parser.add_argument('--images', type=Path, default=protocol.IMAGES)
    parser.add_argument('--a102', type=Path, default=protocol.A102)
    parser.add_argument('--a154', type=Path, default=protocol.A154)
    args = parser.parse_args()
    root, images, a102, a154 = (getattr(args, name).resolve() for name in ('root', 'images', 'a102', 'a154'))
    a88 = rt.history.BASE / 'diag_dps_missing_tasks/A88_ffhq_20261104'
    protected = (images, a102, a154, protocol.REPO, a88, *(path.resolve() for path in rt.history.SOURCES.values()))
    if any(root.is_relative_to(path) or path.is_relative_to(root) for path in protected):
        parser.error('A160 output overlaps a code or frozen input folder')
    if args.check:
        common, configs, _ = qualify_session(root, args.hosts, images, a102, a154)
        if (root / 'resolved_config.json').exists():
            load_completed(root, common, configs)
        print(f'A160 CPU PREFLIGHT PASS | {len(configs)} cells | {common["code"]["commit"]}', flush=True)
        return
    if os.getenv('CUDA_VISIBLE_DEVICES') != str(args.gpu) or args.gpu < 0:
        parser.error('A160 GPU requires exactly CUDA_VISIBLE_DEVICES=<A160_GPU>')
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / '.a160.lock'):
        common, configs, gate = qualify_session(root, args.hosts, images, a102, a154)
        execute(root, args.hosts, args.gpu, common, configs, gate)


if __name__ == '__main__':
    main()
