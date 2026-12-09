"""Unanchored, coefficient-space steepest descent on the A161 SR proxy."""
from collections import Counter
import math

from utils import a161_anchor_runtime as runtime
from utils import a161_imagenet as p0
from utils import equal_nfe_feedback_runtime as closed
from utils import noise_signal_shrink as shrink
from utils.paper_clock_alignment import require

CAPS = {'K2': 2, 'K4': 4, 'K8': 8}
ARMS = ('scalar', *CAPS)
GRAD_RTOL = .01


def solve(zaps, op, clean, q, residual, alpha, sigma, counts, cap):
    import torch

    runtime.assert_devices(zaps.device, clean=clean, native_direction=q, residual=residual, alpha=alpha)
    require(all(bool(torch.isfinite(x).all()) for x in (clean, q, residual, alpha)) and float(alpha) > 0,
            'Invalid physical diagonal input')
    require(getattr(op, '_mask_cache', None) is None, 'Physical depth is frozen for unmasked ImageNet SR')
    dot = closed._dot
    scale = alpha.sqrt().clamp(min=1e-8)
    wave = zaps.dwt
    with torch.no_grad():
        base = op.H(clean)

        def response(delta):
            return (op.H(clean + delta / scale) - base).double()

        dr = response(q)
        r = residual.double()
        residual_energy = dot(r, r)
        scalar = shrink.select(dot(r, dr), residual_energy, dot(dr, dr), r.numel(), sigma)
        # The ray can be unresolved even when the residual supplies a physical target.
        omega = physical_weight(residual_energy, r.numel() * sigma * sigma)
        point = dict(status='CLOSED_DIAGONAL', scalar=scalar, physical_weight=omega,
                     physical_residual_energy=residual_energy, cap=cap, updates=0, gradient_checks=0,
                     line_probes=0, candidate_probes=0, initialized=False, relative_gradient=None,
                     gradient_norms=[], step_sizes=[], autograd_bridge='forward_exact_native_q_straight_through')
        target = omega * r
        if omega == 0.:
            point.update(stop='zero_target', proxy=[0.])
            delta = torch.zeros_like(q)
        else:
            counts['module_dwt_analysis'] += 1
            coefficients = wave.analysis(q)
            support = coefficients != 0
            if not bool(support.any()):
                point.update(stop='empty_support', proxy=[.5 * dot(target, target)])
                delta = torch.zeros_like(q)
            else:
                p = coefficients * scalar['gamma']
                counts['module_dwt_synthesis'] += 1
                delta = wave.synthesis(p)
                error = response(delta) - target
                point.update(initialized=True, proxy=[.5 * dot(error, error)])
                require(math.isfinite(point['proxy'][0]), 'Invalid initial physical proxy')
                for iteration in range(cap + 1):
                    counts['module_adjoint_actions'] += 1
                    counts['module_dwt_analysis'] += 1
                    gradient = wave.analysis(op.transpose(error.to(base.dtype)) / scale) * support
                    energy = dot(gradient, gradient)
                    require(math.isfinite(energy), 'Nonfinite projected gradient')
                    norm = math.sqrt(energy)
                    point['gradient_checks'] += 1
                    point['gradient_norms'].append(norm)
                    initial = point['gradient_norms'][0]
                    if initial == 0.:
                        point['stop'] = 'zero_initial_gradient'
                        break
                    point['relative_gradient'] = norm / initial
                    if point['relative_gradient'] <= GRAD_RTOL:
                        point['stop'] = 'criterion_met'
                        break
                    if iteration == cap:
                        point['stop'] = 'budget_exhausted'
                        break

                    counts['module_dwt_synthesis'] += 1
                    direction_response = response(wave.synthesis(gradient))
                    point['line_probes'] += 1
                    curvature = dot(direction_response, direction_response)
                    require(math.isfinite(curvature), 'Nonfinite projected curvature')
                    if curvature == 0.:
                        point['stop'] = 'zero_curvature'
                        break
                    eta = energy / curvature
                    require(math.isfinite(eta) and eta > 0., 'Invalid physical line step')
                    candidate = (p - eta * gradient) * support
                    require(bool(torch.isfinite(candidate).all()), 'Nonfinite diagonal coefficients')
                    if torch.equal(candidate, p):
                        point['stop'] = 'unchanged_candidate'
                        break
                    counts['module_dwt_synthesis'] += 1
                    proposal = wave.synthesis(candidate)
                    candidate_error = response(proposal) - target
                    point['candidate_probes'] += 1
                    loss = .5 * dot(candidate_error, candidate_error)
                    previous = point['proxy'][-1]
                    tolerance = 128 * torch.finfo(clean.dtype).eps * max(1., previous)
                    require(math.isfinite(loss) and loss <= previous + tolerance,
                            'Physical diagonal proxy increased beyond the FP32 envelope')
                    if loss >= previous:
                        point.update(stop='no_proxy_decrease', rejected_proxy=loss)
                        break
                    p, delta, error = candidate, proposal, candidate_error
                    point['updates'] += 1
                    point['step_sizes'].append(eta)
                    point['proxy'].append(loss)
    runtime.assert_devices(zaps.device, correction=delta)
    return delta + (q - q.detach()), point, counts


def physical_weight(residual_energy, noise_energy):
    return max(0., 1. - noise_energy / residual_energy) if residual_energy > 0. else 0.


def expected_work(trace, cap):
    """Reconstruct costs from the terminal branch and accepted steps at each time."""
    n = len(trace)
    updated = gradients = lines = candidates = support_checks = initialized = 0
    stops = Counter()
    for pt in trace:
        stop = pt['stop']
        k = pt['updates']
        relative = pt['relative_gradient']
        energy = pt['physical_residual_energy']
        weight = pt['physical_weight']
        require(math.isfinite(energy) and energy >= 0. and
                weight == physical_weight(energy, pt['scalar']['noise_energy']) and
                (stop == 'zero_target') == (weight == 0.), 'Invalid physical target or zero-target gate')
        require(pt['status'] == 'CLOSED_DIAGONAL' and pt['cap'] == cap and 0 <= k <= cap and
                len(pt['proxy']) == k + 1 and len(pt['step_sizes']) == k and
                all(math.isfinite(x) and x >= 0 for x in pt['proxy']) and
                all(a > b for a, b in zip(pt['proxy'], pt['proxy'][1:])) and
                all(math.isfinite(x) and x > 0 for x in pt['step_sizes']), 'Invalid diagonal step trace')
        short = stop in ('zero_target', 'empty_support')
        extra_line = int(stop in ('zero_curvature', 'unchanged_candidate', 'no_proxy_decrease'))
        extra_candidate = int(stop == 'no_proxy_decrease')
        stopped_early = extra_line or short or stop == 'zero_initial_gradient'
        require((stop == 'criterion_met' and relative is not None and 0 <= relative <= GRAD_RTOL) or
                (stop == 'budget_exhausted' and k == cap and relative is not None and relative > GRAD_RTOL) or
                (stopped_early and k < cap and
                 (k == 0 and relative is None if short or stop == 'zero_initial_gradient'
                  else relative is not None and relative > GRAD_RTOL)),
                'Invalid diagonal termination')
        checks = 0 if short else k + 1
        norms = pt['gradient_norms']
        require(pt['initialized'] == (not short) and len(norms) == checks and
                all(math.isfinite(x) and x >= 0. for x in norms) and
                (not norms or (relative is None and norms[0] == 0.) or
                 (norms[0] > 0. and relative == norms[-1] / norms[0])) and
                (pt['gradient_checks'], pt['line_probes'], pt['candidate_probes']) ==
                (checks, k + extra_line, k + extra_candidate), 'Incorrect work at diagonal termination')
        updated += k
        gradients += checks
        lines += k + extra_line
        candidates += k + extra_candidate
        support_checks += stop != 'zero_target'
        initialized += not short
        stops[stop] += 1
    h = 3 * n + initialized + lines + candidates + 1
    ht = n + gradients
    budget = dict(base_H_actions=h, base_adjoint_actions=ht, native_mapping_actions=0,
                  physical_backend_forwards=h + ht + n - 1, physical_vjp_attempts=ht,
                  physical_vjp_completed=ht, dwt_analysis=n + support_checks + gradients,
                  dwt_synthesis=n + initialized + lines + candidates)
    return budget, dict(updates=updated, gradient_checks=gradients, line_probes=lines,
                        candidate_probes=candidates, stops=dict(stops))


class SRDepthCase:
    """Callbacks for the real A161d shared-prefix sampler."""

    operator = staticmethod(runtime.make_operator)
    check_prefix = staticmethod(runtime.check_sampler)
    check_suffix = staticmethod(runtime.PresetCase.check_suffix)
    native_arm = staticmethod(runtime.PresetCase.native_arm)

    def __init__(self, cell, case, parent_prefix=None):
        self.grid, self.sampler = case['grid'], cell['sampler']
        require(case['dataset'] == 'imagenet' and case['task'] == 'super_resolution', 'Expected ImageNet SR only')
        order = int(case['image_id']) % len(ARMS)
        self.arms = ARMS[order:] + ARMS[:order]
        self.parent_prefix = parent_prefix
        self.traces, self.outputs, self.work = {}, {}, {}

    def prefix_ready(self, prefix, counts):
        import torch
        from utils.a161_anchor import audit_tree

        runtime.check_budget(counts, 9, self.grid, 'super_resolution')
        if self.parent_prefix is not None:
            parent = torch.load(self.parent_prefix, map_location='cpu', weights_only=True)
            return audit_tree(parent, prefix)
        return None

    def diagonal(self, arm):
        if arm == 'scalar':
            return None

        def update(*args):
            return solve(*args, cap=CAPS[arm])

        return update

    def verify_suffix(self, arm, trace, counts, observation):
        measurements = observation['effective_measurements']
        if arm == 'scalar':
            runtime.check_budget(counts, 1, self.grid, 'super_resolution', trace=trace)
            return p0.verify_trace(self.native_arm(arm), trace, self.grid, measurements)
        # The scalar initializer uses exactly the parent scalar rule at every time.
        scalar_trace = [dict(pt, status='CLOSED_SCALAR') for pt in trace]
        p0.verify_trace(self.native_arm('scalar'), scalar_trace, self.grid, measurements)
        budget, work = expected_work(trace, CAPS[arm])
        require(all(counts[key] == val for key, val in budget.items()),
                f'{arm} physical ledger differs: actual={counts}, expected={budget}')
        self.work[arm] = work
        return work['updates']

    def retain(self, arm, output, trace):
        self.traces[arm] = trace
        self.outputs[arm] = output
