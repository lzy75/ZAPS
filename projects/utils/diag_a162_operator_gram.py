"""Synthetic 256px direction probes using the native A161 CPU operators."""
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import torch

from utils import a161_anchor_runtime as runtime
from utils import a162_anchored_subband as subband
from utils.aligned_diagonal_feedback import db4_components
from utils.diagonal_feedback import BANDS as HAAR_BANDS, haar_components
from utils.diag_ffhq_four_tasks_unit import original_motion_kernel
from modules.wavelet import OrthogonalDWT2D

KERNEL_SHA256 = '1296d9174030d2e40ba8145cda0043f1bc1dd53ce9b4812339fd1eb73e064825'
DATASETS = ('imagenet', 'ffhq')
TASKS = ('super_resolution', 'gaussian_deblur', 'motion_deblur')


def kernel_array():
    array = original_motion_kernel(0)
    buffer = BytesIO()
    np.save(buffer, array, allow_pickle=False)
    assert hashlib.sha256(buffer.getvalue()).hexdigest() == KERNEL_SHA256
    return array


def groups(q, wave):
    yield 'haar4', HAAR_BANDS, haar_components(q)
    parts, labels = db4_components(q, wave)
    yield 'db4_10', labels, parts
    yield 'db4_4_scales', subband.BANDS, [parts[0], sum(parts[1:4]), sum(parts[4:7]), sum(parts[7:10])]


def geometry(q, labels, parts, op):
    responses = torch.stack([op.H(v).double().flatten() for v in parts], dim=1)
    gram = (responses.T @ responses).numpy()
    magnitude = np.sqrt(gram.diagonal())
    energy = np.sqrt([float(v.double().square().sum()) for v in parts])
    scale = float(magnitude.max())
    norms = magnitude[:, None] * magnitude
    correlations = np.divide(gram, norms, out=np.zeros_like(gram), where=norms > 0)
    eig = np.maximum(np.linalg.eigvalsh(gram), 0)
    rank = int((eig > eig[-1] * 1e-8).sum())
    condition = float(eig[-1] / eig[0]) if rank == len(eig) else None
    effective = float(eig.sum()**2 / (eig @ eig)) if scale else 0.
    resolved = magnitude > scale * 1e-3
    # Ignore self-correlations and numerical-floor columns in this headline statistic.
    off = np.triu(correlations[np.ix_(resolved, resolved)], 1)
    support = torch.stack([v.double().flatten() for v in parts])
    image_gram = support @ support.T
    norm = float(q.double().norm())
    return dict(labels=labels, gram_trace=float(np.trace(gram)), max_abs_resolved_correlation=float(
                    abs(off).max(initial=0.)), eigenvalues=eig.tolist(), effective_rank=effective,
                rank_relative_1e_8=rank, gram_condition=condition, gershgorin_ridge_condition_bound=1+len(labels)/subband.RHO,
                column_response_norms=magnitude.tolist(), column_image_norms=energy.tolist(),
                response_per_image_norm=[float(h/x) if x else None for h, x in zip(magnitude, energy)],
                zero_image=[label for label, e in zip(labels, energy) if e == 0],
                exact_zero_response=[label for label, h in zip(labels, magnitude) if h == 0],
                nonzero_column_exact_zero=[label for label, h, x in zip(labels, magnitude, energy) if h == 0 < x],
                near_zero_response=[label for label, h in zip(labels, magnitude) if 0 < h <= 1e-3 * scale],
                reconstruction_rel=float((sum(v.double() for v in parts) - q.double()).norm()) / norm,
                image_gram_max_off_diagonal=float(torch.triu(image_gram.abs(), diagonal=1).max()) / norm**2)


def sr_null_probe(op):
    # A 256x256 field depending on one axis factors into a single native 64x256 resize.
    # Construct its mathematical null using the stored FP32 operator weights evaluated in FP64.
    # A single impulse repeated along H measures the complete native 1-D row map.
    columns = []
    for start in range(0, 256, 16):
        impulses = torch.eye(256, dtype=torch.float64)[start:start+16, None, None, :].expand(-1, 3, 256, -1)
        columns.append(op.H(impulses)[:, 0, 0, :].T)
    matrix = torch.cat(columns, dim=1)
    singular = torch.linalg.svdvals(matrix)
    x = torch.randn(256, dtype=torch.float64, generator=torch.Generator().manual_seed(162))
    solution = torch.linalg.solve(matrix @ matrix.T, matrix @ x)
    null = x - matrix.T @ solution
    field = null[None, None, None, :].expand(1, 3, 256, -1).contiguous()
    return dict(shape=list(matrix.shape), singular_min=float(singular[-1]), singular_max=float(singular[0]),
                dimension=256-64, input_l2=float(field.norm()),
                residual64_over_input_l2=float(op.H(field).norm()/field.norm()),
                residual32_over_input_l2=float(op.H(field.float()).norm()/field.norm()))


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    seed = 162
    generator = torch.Generator().manual_seed(seed)
    wave = OrthogonalDWT2D()
    white = torch.randn((1, 3, 256, 256), generator=generator)
    constant = torch.ones_like(white)
    grid = torch.linspace(0, 2 * math.pi, 256)
    texture = (torch.sin(7 * grid[:, None] + 4 * grid) + .3 * torch.cos(39 * grid[:, None] - 12 * grid))
    texture = texture.expand_as(white).contiguous()
    motion = kernel_array()
    records = {}
    for dataset in DATASETS:
        for task in TASKS:
            op = runtime.make_operator({'dataset': dataset, 'task': task}, 'cpu', kernel=motion)
            measurement = op.H(texture)
            normal = torch.randn(measurement.shape, generator=torch.Generator().manual_seed(seed))
            v = op.transpose(measurement + .05 * normal)
            coeff = wave.analysis(v)
            modulation = sum(gain * subband.select_band(coeff, regions) for gain, (_, regions) in
                             zip((.24, .19, .21, .18), subband.scale_groups(coeff.shape)))
            qlike = (v + .65 * wave.synthesis(modulation)) / .35**.5
            center = torch.zeros_like(white)
            edge = torch.zeros_like(white)
            center[..., 128, 128] = 1.
            edge[..., 0, 0] = 1.
            groups_report = {tag: {name: geometry(q, labels, parts, op) for name, labels, parts in groups(q, wave)}
                             for tag, q in (('white', white), ('synthetic_native_pullback', qlike), ('constant', constant))}
            exact = getattr(op, 'base', op)
            reference = torch.randn(measurement.shape, generator=torch.Generator().manual_seed(seed + 1))
            forward = op.H(white)
            adjoint = exact.transpose(reference)
            lhs, rhs = (forward.double()*reference.double()).sum(), (adjoint.double()*white.double()).sum()
            denom = forward.double().norm()*reference.double().norm()
            native_mapping_difference = (op.transpose(reference).double()-adjoint.double()).norm() / adjoint.double().norm()
            record = dict(measurement_shape=list(measurement.shape), boundary_mass=dict(
                          center_impulse=float(op.H(center)[0, 0].double().sum()),
                          corner_impulse=float(op.H(edge)[0, 0].double().sum()),
                          corner_constant=float(op.H(constant)[0, 0, 0, 0])),
                          adjoint_bilinear_relative=float(abs(lhs-rhs)/denom),
                          native_mapping_vs_exact_relative=float(native_mapping_difference), directions=groups_report)
            if task == 'super_resolution':
                record['sr_separable_null'] = sr_null_probe(op)
            records[f'{dataset}/{task}'] = record
    return dict(scope='synthetic CPU directions; no model, GT reconstruction or learned trajectory',
                torch=str(torch.__version__), seed=seed, motion_kernel_sha256=KERNEL_SHA256, records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with args.output.open('x') as stream:
        json.dump(run(), stream, indent=2, allow_nan=False)
        stream.write('\n')
