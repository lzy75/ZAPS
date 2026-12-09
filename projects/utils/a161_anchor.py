"""Frozen scalar-anchored line solve on the original db4 K1 direction."""
from dataclasses import dataclass
import math

from utils.equal_nfe_feedback_runtime import _dot


@dataclass(frozen=True)
class Anchor:
    damping: float = .1
    radius: float = .5

    def __post_init__(self):
        if not math.isfinite(self.damping) or self.damping <= 0:
            raise ValueError('A161_ANCHOR_DAMPING must be finite and positive')
        if not math.isfinite(self.radius) or not 0 < self.radius <= 1:
            raise ValueError('A161_ANCHOR_RADIUS must be finite and in (0, 1]')

    def step(self, c_g, c_q, gradient_energy, anchor_energy):
        """Eliminate the multiplier in the 2x2 active-set KKT system.

        For the original K1 ray the unconstrained equation is h*eta=1.
        At the upper bound, h*eta + multiplier=1 and eta=cap.
        """
        damping = self.damping * max(c_g, c_q)
        h = c_g + damping
        if not all(math.isfinite(v) and v > 0 for v in (h, gradient_energy, anchor_energy)):
            return None, {}
        cap = self.radius * (math.sqrt(anchor_energy) / math.sqrt(gradient_energy))
        free = 1. / h
        active = cap < free
        eta = cap if active else free
        if not math.isfinite(eta) or eta <= 0:
            return None, {}
        return eta, dict(damping_lambda=damping, radius_hit=active, eta_cap=cap if math.isfinite(cap) else None,
                         eta_free=free if math.isfinite(free) else None,
                         kkt_multiplier=max(0., 1. - h * eta) if active else 0.)

    def audit_candidate(self, p0, gradient, candidate, scalar_delta, delta):
        import torch

        if not bool(torch.isfinite(delta).all()) or not bool(torch.isfinite(candidate).all()):
            return None, 'NONFINITE_CANDIDATE'
        unchanged = gradient == 0
        if not torch.equal(candidate[unchanged], p0[unchanged]):
            return None, 'NULL_COORDINATE_CHANGED'
        scalar_energy = _dot(scalar_delta, scalar_delta)
        if scalar_energy <= 0:
            return None, 'ZERO_IMAGE_ANCHOR'
        image_change, coeff_change = delta - scalar_delta, candidate - p0
        relative = math.sqrt(_dot(image_change, image_change) / scalar_energy)
        ratio = math.sqrt(_dot(coeff_change, coeff_change) / _dot(p0, p0))
        tolerance = 64 * torch.finfo(delta.dtype).eps
        if max(relative, ratio) > self.radius + tolerance:
            return relative, 'TRUST_RADIUS_REJECTED'
        return relative, None

    @staticmethod
    def fallback(point, scalar, old_value, reason):
        return dict(point, status='SCALAR_FALLBACK', fallback_reason=reason, scalar=scalar, eta=0.,
                    relative_displacement=0., proxy_initial=old_value,
                    proxy_final=point['scalar_proxy_linear'])


def audit_tensor_pair(reference, actual):
    """Compare numeric evidence on CPU, including CUDA Adam moment tensors."""
    import torch

    a, b = reference.detach().cpu(), actual.detach().cpu()
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(exact=False, reference_shape=list(a.shape), actual_shape=list(b.shape),
                    reference_dtype=str(a.dtype), actual_dtype=str(b.dtype))
    error = a.double() - b.double()
    return dict(exact=bool(torch.equal(a, b)), max_absolute=float(error.abs().max()) if error.numel() else 0.,
                relative_l2=float(error.norm() / a.double().norm().clamp_min(1e-30)))


def audit_tree(reference, actual):
    import torch

    if isinstance(reference, torch.Tensor) and isinstance(actual, torch.Tensor):
        return audit_tensor_pair(reference, actual)
    if isinstance(reference, dict) and isinstance(actual, dict) and reference.keys() == actual.keys():
        return {str(key): audit_tree(value, actual[key]) for key, value in reference.items()}
    if isinstance(reference, (tuple, list)) and isinstance(actual, type(reference)) and len(reference) == len(actual):
        return [audit_tree(a, b) for a, b in zip(reference, actual)]
    return dict(exact=type(reference) is type(actual) and isinstance(reference, (str, int, float, bool, type(None)))
                and reference == actual)
