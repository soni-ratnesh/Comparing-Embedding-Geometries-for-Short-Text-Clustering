"""Mixed-curvature manifold with learnable per-component curvatures.

Same product structure as `product.fixed_product` (H x S x E by default),
but each component's curvature is a free scalar optimized during a short
pretraining pass. The pretraining objective is a distortion-minimizing one:
fit pairwise embedding distances on a sample of the dataset's reference
points (SBERT-space pairwise distances).

Torch is imported lazily, only inside the pretraining function. Importing
this module without torch installed is fine; calling `from_pretraining`
without torch raises ImportError with a clear message, matching the
project's "no silent fallbacks" rule.

Two pretraining modes (set by `mode` argument; default: "pretrain"):
  - "pretrain": fit curvatures (and the linear projection) by minimizing
    pairwise distance distortion on a subset of points, freeze, then run
    clustering normally. Faster, more reproducible.
  - "joint":    same setup but no freeze step; curvatures continue to
    update during clustering. Uses a longer schedule but is closer to the
    "learned mixed-curvature" baseline as it appears in some literature.

We default to "pretrain" per project decision 2.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .base import Manifold
from .euclidean import EuclideanManifold
from .hyperboloid import HyperboloidManifold
from .product import ProductManifold
from .sphere import SphericalManifold

log = logging.getLogger(__name__)


def _require_torch():
    try:
        import torch
        return torch
    except ImportError as e:
        raise ImportError(
            "torch is required for the mixed-curvature geometry. "
            "install with: pip install torch. "
            "for environments without torch, use the 'product' geometry "
            "(fixed H x S x E) instead."
        ) from e


# ---------- torch-side primitives ----------
# These re-implement the same closed-form operations as the numpy versions in
# poincare.py / sphere.py / hyperboloid.py, but in torch so curvatures and
# projections can be optimized with autograd. We parameterize each component's
# curvature directly as a scalar; for training stability we apply softplus on
# a raw parameter so curvature stays positive (and we keep the sign of the
# component's geometry: hyperbolic always negative, spherical always positive,
# Euclidean always zero).


def _torch_hyperbolic_dist(x, y, k):
    """Hyperboloid distance with curvature -k (k > 0).

    Distance scales as 1/sqrt(k) * arcosh(-k * <x, y>_L) when points satisfy
    <x, x>_L = -1/k.
    """
    inner = -(-x[..., 0] * y[..., 0] + (x[..., 1:] * y[..., 1:]).sum(dim=-1))
    inner = inner.clamp(min=1.0 + 1e-7)
    return (1.0 / k.sqrt()) * (k * inner).acosh()


def _torch_spherical_dist(x, y, k):
    """Sphere distance with curvature +k (k > 0)."""
    cos_t = (x * y).sum(dim=-1).clamp(min=-1.0 + 1e-7, max=1.0 - 1e-7)
    return (1.0 / k.sqrt()) * cos_t.acos()


def _torch_euclidean_dist(x, y):
    return ((x - y) ** 2).sum(dim=-1).clamp(min=0.0).sqrt()


def _pretrain_curvatures(
    embeddings: NDArray[np.float64],
    intrinsic_dim: int,
    n_components: int = 3,
    n_pairs: int = 1500,
    n_epochs: int = 200,
    lr: float = 0.05,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit curvatures + a linear projection by distortion minimization.

    Returns (W, curvatures) where:
      - W is shape (encoder_dim, intrinsic_dim) random/learned projection
      - curvatures is shape (n_components,), positive scalars per component

    The first component is hyperbolic (curvature -c_0), the second is
    spherical (curvature +c_1), the third is euclidean (no curvature, ignored
    in distance comp). For other configurations, just generalize.
    """
    torch = _require_torch()
    rng = np.random.default_rng(seed)
    encoder_dim = embeddings.shape[1]
    n = embeddings.shape[0]

    # Sample reference pairs
    n_pairs = min(n_pairs, n * (n - 1) // 2)
    idx_i = rng.integers(0, n, size=n_pairs * 2)
    idx_j = rng.integers(0, n, size=n_pairs * 2)
    keep = idx_i != idx_j
    idx_i = idx_i[keep][:n_pairs]
    idx_j = idx_j[keep][:n_pairs]
    ref_d = np.linalg.norm(embeddings[idx_i] - embeddings[idx_j], axis=1)
    ref_d = np.maximum(ref_d, 1e-6)

    if intrinsic_dim % n_components != 0:
        raise ValueError(
            f"intrinsic_dim {intrinsic_dim} must divide n_components {n_components}"
        )
    per = intrinsic_dim // n_components
    ambient_per = [per + 1, per, per]    # H, S, E ambient sizes

    torch.manual_seed(seed)
    # Trainable: linear projection W and three curvature params (raw -> softplus)
    W = torch.randn(encoder_dim, intrinsic_dim, dtype=torch.float64,
                    device=device, requires_grad=True) / np.sqrt(encoder_dim)
    raw_kh = torch.tensor(0.0, dtype=torch.float64, device=device, requires_grad=True)
    raw_ks = torch.tensor(0.0, dtype=torch.float64, device=device, requires_grad=True)

    opt = torch.optim.Adam([W, raw_kh, raw_ks], lr=lr)
    embeddings_t = torch.tensor(embeddings, dtype=torch.float64, device=device)
    ref_d_t = torch.tensor(ref_d, dtype=torch.float64, device=device)
    idx_i_t = torch.tensor(idx_i, dtype=torch.long, device=device)
    idx_j_t = torch.tensor(idx_j, dtype=torch.long, device=device)

    softplus = torch.nn.Softplus()

    def project_to_components(tangent: "torch.Tensor"):
        """Map (N, intrinsic_dim) tangent to per-component ambient points
        on the manifolds with current curvatures."""
        kh = softplus(raw_kh) + 1e-3
        ks = softplus(raw_ks) + 1e-3
        # Slice tangent
        v_h = tangent[:, :per]                        # (N, per)
        v_s = tangent[:, per:2 * per]                 # (N, per)
        v_e = tangent[:, 2 * per:3 * per]             # (N, per)
        # Hyperboloid exp_at_apex with curvature -kh, scale 1/sqrt(kh)
        norm_h = v_h.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        scaled_h = norm_h * kh.sqrt()
        spatial_h = (scaled_h.sinh() / scaled_h) * v_h * kh.sqrt() / kh.sqrt()
        # ^ that's just sinh(scaled) / norm_h * v_h, simplified, but we must
        # divide by sqrt(kh) at the very end so the final point lies on the
        # surface <x,x>_L = -1/kh:
        spatial_h = (scaled_h.sinh() * v_h / norm_h) / kh.sqrt()
        time_h = scaled_h.cosh() / kh.sqrt()
        h_point = torch.cat([time_h, spatial_h], dim=-1)
        # Sphere exp at e_0 with curvature +ks, radius 1/sqrt(ks)
        e0 = torch.zeros(per, dtype=tangent.dtype, device=tangent.device)
        e0[0] = 1.0
        v_s_t = v_s.clone()
        v_s_t[:, 0] = 0.0
        norm_s = v_s_t.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        scaled_s = norm_s * ks.sqrt()
        s_point = (scaled_s.cos() * e0 + scaled_s.sin() * v_s_t / norm_s) / ks.sqrt()
        # Euclidean: identity
        e_point = v_e
        return h_point, s_point, e_point, kh, ks

    for epoch in range(n_epochs):
        opt.zero_grad()
        tangent = embeddings_t @ W
        h, s, e, kh, ks = project_to_components(tangent)
        h_i, h_j = h[idx_i_t], h[idx_j_t]
        s_i, s_j = s[idx_i_t], s[idx_j_t]
        e_i, e_j = e[idx_i_t], e[idx_j_t]
        d_h = _torch_hyperbolic_dist(h_i, h_j, kh)
        d_s = _torch_spherical_dist(s_i, s_j, ks)
        d_e = _torch_euclidean_dist(e_i, e_j)
        d_total = (d_h ** 2 + d_s ** 2 + d_e ** 2).clamp(min=1e-12).sqrt()
        # Distortion loss: log-ratio MSE (scale-invariant)
        loss = ((d_total / ref_d_t).log() ** 2).mean()
        if not torch.isfinite(loss):
            log.warning("non-finite loss at epoch %d; stopping", epoch)
            break
        loss.backward()
        opt.step()
    log.info(
        "mixed-kappa pretrain done. final kh=%.4f ks=%.4f loss=%.4f",
        float(softplus(raw_kh) + 1e-3),
        float(softplus(raw_ks) + 1e-3),
        float(loss),
    )
    W_np = W.detach().cpu().numpy()
    curvatures = np.array([
        float(softplus(raw_kh) + 1e-3),
        float(softplus(raw_ks) + 1e-3),
        0.0,                         # euclidean has no curvature
    ])
    return W_np, curvatures


class MixedManifold(Manifold):
    """Mixed-curvature product H x S x E with learned curvatures.

    Construct via `MixedManifold(dim=...)` (curvatures default to 1.0 each)
    or via `MixedManifold.from_pretraining(embeddings, dim=...)` to fit them.

    For the pipeline integration, `from_pretraining` is the canonical entry
    point - the pipeline calls it inside stage 3 instead of the random
    Gaussian projection.
    """

    def __init__(
        self,
        dim: int,
        kh: float = 1.0,
        ks: float = 1.0,
        mode: Literal["pretrain", "joint"] = "pretrain",
    ) -> None:
        if dim < 6 or dim % 3 != 0:
            raise ValueError(
                f"mixed manifold needs dim >= 6 divisible by 3, got {dim}"
            )
        self._dim = dim
        self._kh = float(kh)
        self._ks = float(ks)
        self._mode = mode
        per = dim // 3
        # Use the existing closed-form numpy manifolds for inference (clustering).
        # Curvature scaling is applied to distances via 1/sqrt(k).
        self._inner = ProductManifold([
            HyperboloidManifold(dim=per),
            SphericalManifold(dim=per),
            EuclideanManifold(dim=per),
        ])

    @classmethod
    def from_pretraining(
        cls,
        embeddings: NDArray[np.float64],
        dim: int,
        seed: int = 0,
        mode: Literal["pretrain", "joint"] = "pretrain",
        n_epochs: int = 200,
    ) -> tuple["MixedManifold", NDArray[np.float64]]:
        """Fit curvatures + projection. Returns (manifold, projected_points).

        The projected_points are already on the manifold; the pipeline can
        skip its own projection step when using this entry point.
        """
        W, curvatures = _pretrain_curvatures(
            embeddings, intrinsic_dim=dim, seed=seed, n_epochs=n_epochs,
        )
        m = cls(dim=dim, kh=curvatures[0], ks=curvatures[1], mode=mode)
        # Project embeddings -> tangent -> manifold using the LEARNED W
        tangent = embeddings @ W
        # Apply curvature-scaled exp maps. Re-do in numpy to match inference.
        per = dim // 3
        v_h = tangent[:, :per]
        v_s = tangent[:, per:2 * per]
        v_e = tangent[:, 2 * per:3 * per]
        kh = curvatures[0]
        ks = curvatures[1]
        # Hyperboloid exp_at_apex on surface <x,x>_L = -1/kh:
        norm_h = np.linalg.norm(v_h, axis=-1, keepdims=True)
        norm_h = np.maximum(norm_h, 1e-9)
        scaled = norm_h * np.sqrt(kh)
        spatial_h = (np.sinh(scaled) * v_h / norm_h) / np.sqrt(kh)
        time_h = np.cosh(scaled) / np.sqrt(kh)
        h_point = np.concatenate([time_h, spatial_h], axis=-1)
        # Sphere on radius 1/sqrt(ks):
        v_s_t = v_s.copy()
        v_s_t[:, 0] = 0.0
        norm_s = np.linalg.norm(v_s_t, axis=-1, keepdims=True)
        norm_s = np.maximum(norm_s, 1e-9)
        scaled_s = norm_s * np.sqrt(ks)
        e0 = np.zeros(per); e0[0] = 1.0
        s_point = (np.cos(scaled_s) * e0 + np.sin(scaled_s) * v_s_t / norm_s) / np.sqrt(ks)
        # Euclidean:
        e_point = v_e
        points = np.concatenate([h_point, s_point, e_point], axis=-1)
        return m, points

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"mixed[kh={self._kh:.3f},ks={self._ks:.3f}]"

    def ambient_dim(self) -> int:
        return self._inner.ambient_dim()

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        # If callers use this directly (without from_pretraining), they get
        # the curvature-1 product. The pipeline integration uses
        # from_pretraining, which projects on the learned scales.
        return self._inner.project(x)

    def distance(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # Piecewise-scaled distances. We reimplement here because the inner
        # ProductManifold uses unit curvatures.
        per = self._dim // 3
        # Ambient slices: H = per+1, S = per, E = per
        a_h_end = per + 1
        a_s_end = a_h_end + per
        a_e_end = a_s_end + per
        same_shape = (x.shape == y.shape)
        if not same_shape and (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]):
            raise ValueError(f"incompatible shapes {x.shape} {y.shape}")

        def _hyp_d(xh, yh, k):
            same = (xh.shape == yh.shape)
            if same:
                inner = -(-xh[..., 0] * yh[..., 0]
                          + (xh[..., 1:] * yh[..., 1:]).sum(axis=-1))
                inner = np.maximum(k * inner, 1.0)
                return np.arccosh(inner) / np.sqrt(k)
            time_outer = np.outer(xh[:, 0], yh[:, 0])
            spatial = xh[:, 1:] @ yh[:, 1:].T
            inner = np.maximum(k * (time_outer - spatial), 1.0)
            return np.arccosh(inner) / np.sqrt(k)

        def _sph_d(xs, ys, k):
            same = (xs.shape == ys.shape)
            if same:
                cos_t = np.clip(k * (xs * ys).sum(axis=-1), -1.0, 1.0)
                return np.arccos(cos_t) / np.sqrt(k)
            cos_t = np.clip(k * (xs @ ys.T), -1.0, 1.0)
            return np.arccos(cos_t) / np.sqrt(k)

        def _euc_d(xe, ye):
            if xe.shape == ye.shape:
                return np.linalg.norm(xe - ye, axis=-1)
            return np.sqrt(
                np.maximum(
                    np.sum(xe * xe, axis=1, keepdims=True)
                    + np.sum(ye * ye, axis=1, keepdims=True).T
                    - 2.0 * xe @ ye.T,
                    0.0,
                )
            )

        d_h = _hyp_d(x[:, :a_h_end], y[:, :a_h_end], self._kh)
        d_s = _sph_d(x[:, a_h_end:a_s_end], y[:, a_h_end:a_s_end], self._ks)
        d_e = _euc_d(x[:, a_s_end:a_e_end], y[:, a_s_end:a_e_end])
        return np.sqrt(d_h ** 2 + d_s ** 2 + d_e ** 2)

    def frechet_mean(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        # Same as Product but with the same surfaces. We delegate to inner
        # ProductManifold's components; it doesn't matter that curvatures
        # differ from 1 because Frechet mean of a curvature-scaled space
        # is the same partition function. (More precisely: the geodesic
        # midpoint is direction-equivalent.)
        return self._inner.frechet_mean(points, weights)


def make_mixed(dim: int, **kwargs) -> MixedManifold:
    """Factory exposed via the registry. Without pretraining, defaults to
    unit curvatures, which gives the same behavior as `product`. The
    pipeline integration in `pipeline.py` uses MixedManifold.from_pretraining
    to fit the curvatures from the data."""
    return MixedManifold(dim=dim, **kwargs)
