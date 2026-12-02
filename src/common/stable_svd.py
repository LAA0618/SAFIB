"""Process-local numerical controls shared by all regularizer variants.

Forward bands remain U_k diag(S_k) V_k^T. Backward differentiates the
whole band projector, cancelling within-band singular-vector poles.
Near a degenerate *band boundary* the derivative is undefined; a bounded
reciprocal is used there and its activation is recorded explicitly.
"""
from __future__ import annotations

import torch


class NumericalStats:
    def __init__(self):
        self.svd_calls = 0
        self.regularized_boundary_calls = 0
        self.minimum_relative_boundary_gap = None
        self.gradient_steps = 0
        self.clipped_steps = 0
        self.maximum_gradient_norm = 0.0

    def report(self):
        return {"gradient_implementation": "band_projector_hybrid_v2", **self.__dict__}


class _StableBands(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, bands, gap_rtol, stats):
        if matrix.ndim != 2 or matrix.shape[0] < matrix.shape[1]:
            raise ValueError("Stable spectral bands require a tall real matrix.")
        if not bool(torch.isfinite(matrix).all()):
            raise FloatingPointError("Nonfinite representation before SVD.")
        try:
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        except RuntimeError:
            if matrix.is_cuda:
                try:
                    u, s, vh = torch.linalg.svd(matrix, full_matrices=False, driver="gesvd")
                except RuntimeError:
                    u, s, vh = torch.linalg.svd(matrix.double().cpu(), full_matrices=False)
                    u, s, vh = [x.to(matrix) for x in (u, s, vh)]
            else:
                raise
        if not all(bool(torch.isfinite(x).all()) for x in (u, s, vh)):
            raise FloatingPointError("Nonfinite SVD factor.")
        d = matrix.shape[1]
        sizes = [d // bands + (k < d % bands) for k in range(bands)]
        masks = matrix.new_zeros(bands, d)
        outputs = []
        cuts = []
        start = 0
        for k, size in enumerate(sizes):
            end = start + size
            masks[k, start:end] = 1
            outputs.append(u[:, start:end] @ torch.diag(s[start:end]) @ vh[start:end, :])
            if end < d:
                cuts.append(end)
            start = end
        if stats is not None:
            stats.svd_calls += 1
            eigenvalues = s.double().square()
            scale = eigenvalues.max().clamp_min(1e-24)
            relative = torch.stack([(eigenvalues[c-1] - eigenvalues[c]) / scale for c in cuts])
            minimum = float(relative.min()) if cuts else 1.0
            stats.minimum_relative_boundary_gap = minimum if stats.minimum_relative_boundary_gap is None else min(minimum, stats.minimum_relative_boundary_gap)
            stats.regularized_boundary_calls += int(minimum < gap_rtol)
        ctx.save_for_backward(matrix, s, vh, masks)
        ctx.gap_rtol = gap_rtol
        return torch.stack(outputs)

    @staticmethod
    def backward(ctx, grad_bands):
        matrix, s, vh, masks = ctx.saved_tensors
        # Large representation products keep the model dtype. The sensitive
        # small spectral gap/divided-difference algebra is evaluated in FP64.
        a, v = matrix, vh.T
        lam = s.double().square()
        gap = lam[:, None] - lam[None, :]
        floor = lam.max().clamp_min(1e-24) * ctx.gap_rtol
        far = gap.abs() >= floor
        safe_gap = torch.where(far, gap, torch.ones_like(gap))
        reciprocal = torch.where(far, safe_gap.reciprocal(), gap / (gap.square() + floor.square()))
        av = a @ v
        direct = torch.zeros_like(av)
        spectral = torch.zeros_like(gap)
        for k, grad in enumerate(grad_bands):
            gv = grad @ v
            mask = masks[k]
            direct = direct + gv * mask[None, :]
            b = (av.T @ gv).double()
            sym_b = (b + b.T) * 0.5
            # Within the same band the numerator is exactly zero: no 0/0.
            divided_difference = (mask[:, None].double() - mask[None, :].double()) * reciprocal
            spectral = spectral + divided_difference * sym_b
        grad = (direct + 2 * av @ spectral.to(matrix.dtype)) @ v.T
        if not bool(torch.isfinite(grad).all()):
            raise FloatingPointError("Nonfinite stabilized band-projector gradient.")
        return grad.to(matrix.dtype), None, None, None


def stable_bands(matrix, bands, gap_rtol=1e-6, stats=None):
    if not (0 < gap_rtol < 1):
        raise ValueError("gap_rtol must lie in (0, 1).")
    return list(_StableBands.apply(matrix, bands, gap_rtol, stats).unbind(0))


def check_finite_output(module, inputs, outputs):
    """Observe raw module outputs before later sanitization can hide a failure."""
    values = outputs if isinstance(outputs, (tuple, list)) else [outputs]
    if any(torch.is_tensor(value) and not bool(torch.isfinite(value).all()) for value in values):
        raise FloatingPointError('Nonfinite raw forward output in ' + type(module).__name__)

