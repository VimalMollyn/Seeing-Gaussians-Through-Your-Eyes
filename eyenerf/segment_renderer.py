"""
Per-ray renderer for Spaghetti Splatting primitives.

Spaghetti Splatting (Shramko et al., arXiv:2611.12716) replaces the point at the centre of each
3D Gaussian by a line segment: a primitive is the segment a + u v, u in [0, 1], convolved with an
anisotropic Gaussian kernel. Its optical depth along a ray has a closed form in the error function
(their Eq. 19) and its opacity is 1 - exp(-optical depth). A segment of zero length is an
ordinary Gaussian.

The paper rasterizes these primitives into pinhole images, linearising the projection once per
segment (their Sec. 3.4). Rays reflected off a cornea do not come from a pinhole, so this module
evaluates the closed form exactly, for every (ray, segment) pair that can matter:

  1. cull      - directions seen from the rays' common focus are binned into an angular grid and
                 every segment is listed in the cells its footprint can touch (no gradients);
  2. search    - optical depth of each listed pair that passes a cheap distance test; the visible
                 pairs are sorted by depth along their ray, and those hidden behind opaque
                 material are dropped (no gradients);
  3. blend     - the remaining pairs are evaluated again, with gradients, and composited front
                 to back.

Everything is plain PyTorch, so gradients reach the segments and the rays (cornea poses) alike.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SQRT_PI = math.sqrt(math.pi)
# A pair is dropped when its opacity would be below 1/255, the cut-off 3D Gaussian splatting uses.
MIN_TAU = -math.log(1.0 - 1.0 / 255.0)

_nodes, _weights = np.polynomial.legendre.leggauss(6)
GL_NODES = tuple(float(x) for x in 0.5 * (_nodes + 1.0))  # Gauss-Legendre rule on [0, 1]
GL_WEIGHTS = tuple(float(w) for w in 0.5 * _weights)


def orthonormal_basis(axis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two unit vectors perpendicular to each unit vector in `axis` [..., 3] and to each other."""
    helper = torch.zeros_like(axis)
    use_x = axis[..., 0].abs() < 0.9
    helper[..., 0] = use_x.to(axis.dtype)
    helper[..., 1] = (~use_x).to(axis.dtype)
    e1 = F.normalize(torch.cross(axis, helper, dim=-1), dim=-1)
    return e1, torch.cross(axis, e1, dim=-1)


def stroke_gain(kappa: torch.Tensor) -> torch.Tensor:
    """Optical depth through the middle of a segment, seen side-on, relative to a point of equal mass.

    `kappa` is the segment length in units of sqrt(2) kernel standard deviations. Equals 1 for a
    point and falls as 1/kappa for a long segment, whose mass is spread along its length.
    """
    safe = kappa.clamp(min=1e-2)
    return torch.where(kappa < 1e-2, 1.0 - kappa * kappa / 12.0, SQRT_PI / safe * torch.erf(0.5 * safe))


def segment_line_integral(lo: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """Integral over u in [0, 1] of exp(-(s(u)^2 - m^2)), with s(u) = lo + kappa u and kappa >= 0.

    m is the smallest |s| on the segment, so the integrand is 1 at the segment point closest to
    the ray and the result is in (0, 1]. This is the bracket of the paper's Eq. 19 with the peak
    of the Gaussian factored out, written so that no branch loses precision:
      * closest point inside the segment:  sqrt(pi)/(2 kappa) [erf(hi) + erf(-lo)]
      * closest point is an end:           the same difference in scaled complementary error
                                           functions, which stays accurate far out in the tail
      * integrand nearly flat (short segment, or seen end-on): Gauss-Legendre quadrature, which
        also covers kappa -> 0 where the closed forms become 0/0.
    """
    hi = lo + kappa
    mirrored = hi < 0  # the whole segment lies on the negative side: reflect it
    lo, hi = torch.where(mirrored, -hi, lo), torch.where(mirrored, -lo, hi)
    inside = lo <= 0
    lo_pos = lo.clamp(min=0.0)
    span = kappa * (2.0 * lo_pos + kappa)  # s(1)^2 - m^2 when the closest point is an end

    base = torch.where(inside, lo * lo, torch.zeros_like(lo))
    quadrature = torch.zeros_like(lo)
    for node, weight in zip(GL_NODES, GL_WEIGHTS):
        step = kappa * node
        quadrature = quadrature + weight * torch.exp(-(base + step * (2.0 * lo + step)))

    scale = 0.5 * SQRT_PI / kappa.clamp(min=1e-4)
    closed_inside = scale * (torch.erf(hi) + torch.erf(-lo))
    closed_outside = scale * (torch.special.erfcx(lo_pos) - torch.exp(-span) * torch.special.erfcx(hi.clamp(min=0.0)))
    return torch.where(span < 1.0, quadrature, torch.where(inside, closed_inside, closed_outside))


def pair_optical_depth(
    origins: torch.Tensor,
    directions: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
    start: torch.Tensor,
    vector: torch.Tensor,
    cov: torch.Tensor,
    amplitude: torch.Tensor,
    filter_angle: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optical depth of one segment along one ray, for a batch of pairs.

    Integrating a 3D Gaussian along a ray leaves a 2D Gaussian in the plane perpendicular to the
    ray, so the problem is solved in that plane (basis e1, e2): the kernel covariance projects to
    a 2x2 matrix and the segment to a 2D segment. Along the segment the squared distance to the
    ray is quadratic in u, which gives the error-function integral.

    Args:
        origins, directions, e1, e2: [P, 3] ray origin, unit direction and perpendicular basis.
        start, vector: [P, 3] segment start point a and vector v = b - a.
        cov: [P, 6] kernel covariance (xx, xy, xz, yy, yz, zz).
        amplitude: [P] optical depth through the kernel centre for a unit-determinant projection.
        filter_angle: standard deviation (radians) of the anti-aliasing blur added to the
            projected kernel, i.e. the footprint of a ray. Because the projected kernel stays
            normalised, a primitive thinner than a ray fades instead of flickering.

    Returns:
        (optical depth [P], distance along the ray to the segment point closest to it [P]).
    """
    offset = origins - start
    q1, q2 = (e1 * offset).sum(-1), (e2 * offset).sum(-1)
    w1, w2 = (e1 * vector).sum(-1), (e2 * vector).sum(-1)
    along_offset = (directions * offset).sum(-1)
    along_vector = (directions * vector).sum(-1)

    cxx, cxy, cxz, cyy, cyz, czz = cov.unbind(-1)
    a1x = cxx * e1[:, 0] + cxy * e1[:, 1] + cxz * e1[:, 2]
    a1y = cxy * e1[:, 0] + cyy * e1[:, 1] + cyz * e1[:, 2]
    a1z = cxz * e1[:, 0] + cyz * e1[:, 1] + czz * e1[:, 2]
    a2x = cxx * e2[:, 0] + cxy * e2[:, 1] + cxz * e2[:, 2]
    a2y = cxy * e2[:, 0] + cyy * e2[:, 1] + cyz * e2[:, 2]
    a2z = cxz * e2[:, 0] + cyz * e2[:, 1] + czz * e2[:, 2]
    blur = (filter_angle * (0.5 * along_vector - along_offset).clamp(min=0.0)) ** 2
    s11 = e1[:, 0] * a1x + e1[:, 1] * a1y + e1[:, 2] * a1z + blur
    s12 = e2[:, 0] * a1x + e2[:, 1] * a1y + e2[:, 2] * a1z
    s22 = e2[:, 0] * a2x + e2[:, 1] * a2y + e2[:, 2] * a2z + blur
    det = (s11 * s22 - s12 * s12).clamp(min=1e-30)

    # M = half the inverse of the projected covariance; squared distances below are in this metric.
    m11, m12, m22 = 0.5 * s22 / det, -0.5 * s12 / det, 0.5 * s11 / det
    kappa_sq = m11 * w1 * w1 + 2.0 * m12 * w1 * w2 + m22 * w2 * w2
    cross = m11 * w1 * q1 + m12 * (w1 * q2 + w2 * q1) + m22 * w2 * q2
    kappa = torch.sqrt(kappa_sq + 1e-12)

    closest = (cross / (kappa_sq + 1e-12)).clamp(0.0, 1.0)  # segment coordinate nearest the ray
    c1, c2 = q1 - closest * w1, q2 - closest * w2
    distance_sq = m11 * c1 * c1 + 2.0 * m12 * c1 * c2 + m22 * c2 * c2

    tau = amplitude * torch.exp(-distance_sq) * segment_line_integral(-cross / kappa, kappa) / torch.sqrt(det)
    return tau, closest * along_vector - along_offset


@torch.no_grad()
def _ray_reaches_segment(
    origins: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor, start: torch.Tensor, vector: torch.Tensor, radius: torch.Tensor
) -> torch.Tensor:
    """Whether each ray passes within `radius` of its segment (all inputs per pair).

    A cheap, conservative stand-in for "the optical depth is visible": the kernel is bounded by
    a sphere of its largest standard deviation, so no covariance has to be projected.
    """
    offset = origins - start
    q1, q2 = (e1 * offset).sum(-1), (e2 * offset).sum(-1)
    w1, w2 = (e1 * vector).sum(-1), (e2 * vector).sum(-1)
    closest = ((q1 * w1 + q2 * w2) / (w1 * w1 + w2 * w2 + 1e-20)).clamp(0.0, 1.0)
    c1, c2 = q1 - closest * w1, q2 - closest * w2
    return c1 * c1 + c2 * c2 <= radius * radius


def _expand(counts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """For counts [M], the owner index and the position within its owner of each of sum(counts) items."""
    owner = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    first = torch.cumsum(counts, dim=0) - counts
    return owner, torch.arange(len(owner), device=counts.device) - first[owner]


@torch.no_grad()
def _bin_segments(
    focus: torch.Tensor,
    axis: torch.Tensor,
    origins: torch.Tensor,
    directions: torch.Tensor,
    start: torch.Tensor,
    vector: torch.Tensor,
    kernel_std: torch.Tensor,
    reach: torch.Tensor,
    cell: float,
    theta_max: float,
    filter_angle: float,
    samples: int = 4,
    max_entries: int = 30_000_000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """List, for every ray, the segments whose footprint can reach it.

    Directions from `focus` are mapped to a plane by the equidistant projection about `axis`
    (distance from the centre = angle from the axis) and the plane is cut into square cells of
    `cell` radians. Each segment is covered by `samples` spheres; a sphere seen from the focus
    is a cap on the sphere of directions, and its image in the plane is bounded by a square.
    If the lists would hold more than `max_entries` (cell, segment) entries, as happens when
    many segments span large angles, the cells are made coarser.

    Returns:
        segment index of every (cell, segment) entry, sorted by cell; first entry and number of
        entries of each ray's cell; mask of rays within `theta_max` of the axis; and for every
        segment the distance from it beyond which no ray can see it.
    """
    device = origins.device
    e1, e2 = orthonormal_basis(axis)

    def to_plane(unit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = unit @ e1, unit @ e2
        theta = torch.acos((unit @ axis).clamp(-1.0, 1.0))
        sin_theta = torch.sqrt(x * x + y * y)
        stretch = torch.where(sin_theta < 1e-6, torch.ones_like(theta), theta / sin_theta.clamp(min=1e-6))
        return x * stretch, y * stretch, theta

    grid = int(math.ceil(2.0 * theta_max / cell))
    ray_x, ray_y, ray_theta = to_plane(directions)
    in_domain = ray_theta < theta_max
    ray_ix = ((ray_x + theta_max) / cell).floor().long().clamp(0, grid - 1)
    ray_iy = ((ray_y + theta_max) / cell).floor().long().clamp(0, grid - 1)
    ray_cell = ray_iy * grid + ray_ix
    if not bool(in_domain.any()):
        empty = torch.zeros(0, dtype=torch.long, device=device)
        zeros = torch.zeros(len(origins), dtype=torch.long, device=device)
        return empty, zeros, zeros, in_domain, torch.zeros_like(kernel_std)
    occupied = torch.zeros(grid * grid, dtype=torch.bool, device=device)
    occupied[ray_cell[in_domain]] = True
    x_lo, x_hi = int(ray_ix[in_domain].min()), int(ray_ix[in_domain].max())
    y_lo, y_hi = int(ray_iy[in_domain].min()), int(ray_iy[in_domain].max())

    # The rays miss the focus by up to `slack`; widening every sphere by it keeps the listing safe.
    to_focus = focus - origins
    slack = (to_focus - (to_focus * directions).sum(-1, keepdim=True) * directions).norm(dim=-1).max()

    length = vector.norm(dim=-1)
    farthest = torch.maximum((start - focus).norm(dim=-1), (start + vector - focus).norm(dim=-1)) + slack
    visible_within = reach * torch.sqrt(kernel_std * kernel_std + (filter_angle * farthest) ** 2)
    lo_x = torch.full_like(length, float("inf"))
    lo_y = torch.full_like(length, float("inf"))
    hi_x = torch.full_like(length, float("-inf"))
    hi_y = torch.full_like(length, float("-inf"))
    for k in range(samples):
        rel = start + ((k + 0.5) / samples) * vector - focus
        dist = rel.norm(dim=-1).clamp(min=1e-9)
        std = torch.sqrt(kernel_std * kernel_std + (filter_angle * dist) ** 2)
        radius = 0.5 * length / samples + reach * std + slack
        cap = torch.asin((radius / dist).clamp(max=1.0))
        px, py, theta = to_plane(rel / dist[:, None])
        outer = theta + cap
        everywhere = (radius >= dist) | (outer > 2.8)  # too close to the focus, or behind it
        half = cap * outer / torch.sin(outer.clamp(max=2.8)).clamp(min=1e-6)
        half = torch.where(everywhere, torch.full_like(half, float("inf")), half)
        lo_x, hi_x = torch.minimum(lo_x, px - half), torch.maximum(hi_x, px + half)
        lo_y, hi_y = torch.minimum(lo_y, py - half), torch.maximum(hi_y, py + half)

    def cells(lo: torch.Tensor, hi: torch.Tensor, first: int, last: int) -> Tuple[torch.Tensor, torch.Tensor]:
        low = ((lo + theta_max) / cell).floor().clamp(first, last + 1).long()
        high = ((hi + theta_max) / cell).floor().clamp(first - 1, last).long()
        return low, high

    ix0, ix1 = cells(lo_x, hi_x, x_lo, x_hi)
    iy0, iy1 = cells(lo_y, hi_y, y_lo, y_hi)
    width, height = (ix1 - ix0 + 1).clamp(min=0), (iy1 - iy0 + 1).clamp(min=0)
    if int((width * height).sum()) > max_entries and cell < 0.3:
        return _bin_segments(
            focus, axis, origins, directions, start, vector, kernel_std, reach, 2.0 * cell, theta_max, filter_angle, samples, max_entries
        )
    segment, local = _expand(width * height)
    cell_id = (iy0[segment] + local // width[segment]) * grid + ix0[segment] + local % width[segment]
    keep = occupied[cell_id]
    segment, cell_id = segment[keep], cell_id[keep]
    order = torch.argsort(cell_id)
    segment = segment[order]
    per_cell = torch.bincount(cell_id, minlength=grid * grid)
    first = torch.cumsum(per_cell, dim=0) - per_cell
    count = torch.where(in_domain, per_cell[ray_cell], torch.zeros_like(ray_cell))
    return segment, first[ray_cell], count, in_domain, visible_within


def render_segments(
    origins: torch.Tensor,
    directions: torch.Tensor,
    segments: Dict[str, torch.Tensor],
    colors: torch.Tensor,
    background: torch.Tensor,
    focus: torch.Tensor,
    axis: torch.Tensor,
    cell: float = 0.02,
    theta_max: float = 2.4,
    filter_angle: float = 0.003,
    max_pairs: int = 6_000_000,
    max_candidates: int = 0,
    max_blend_pairs: int = 0,
    min_transmittance: float = 1e-4,
    min_depth: float = 0.01,
) -> Dict[str, torch.Tensor]:
    """Render Spaghetti Splatting primitives along arbitrary rays that share an approximate focus.

    Args:
        origins, directions: [R, 3] rays (unit directions).
        segments: per-primitive tensors
            start [N, 3], vector [N, 3]: segment a + u v;
            cov [N, 6]: kernel covariance; amplitude [N]: see `pair_optical_depth`;
            kernel_std [N]: largest standard deviation of the kernel;
            reach [N]: distance, in standard deviations, beyond which the primitive is invisible.
        colors: [N, 3] colour of each primitive for this set of rays.
        background: [3] colour behind everything.
        focus, axis: the point the rays (nearly) pass through and their mean direction; they
            only steer the culling, the optical depths use the true rays.
        cell: angular size (radians) of a culling cell.
        theta_max: rays further than this from `axis` are not rendered.
        max_pairs: candidate (ray, segment) pairs examined at once; bounds memory of the search.
        max_candidates, max_blend_pairs: if > 0, at most this many candidate pairs are examined
            and at most this many pairs are blended with gradients; when the rays need more, a
            random subset of them is rendered instead. Together they bound the time and memory
            of a training step whatever the scene looks like.
        min_transmittance: pairs hidden behind this little remaining light are skipped, like
            the early stop of a splatting rasterizer.

    Returns:
        rgb [R, 3], accumulation [R], depth [R] (expected distance along the ray),
        covered [R] (False for rays that were not rendered: they hold the background colour),
        pairs (number of blended pairs, a Python int).
    """
    num_rays = len(origins)
    device = origins.device
    start, vector, cov, amplitude = segments["start"], segments["vector"], segments["cov"], segments["amplitude"]
    e1, e2 = orthonormal_basis(directions)

    # ---- search, without gradients: which pairs are visible, and in which order along each ray
    with torch.no_grad():
        listed, first, count, covered, visible_within = _bin_segments(
            focus, axis, origins, directions, start, vector, segments["kernel_std"], segments["reach"],
            cell, theta_max, filter_angle,
        )
        if 0 < max_candidates < int(count.sum()):
            shuffled = torch.randperm(num_rays, device=device)
            fits = torch.cumsum(count[shuffled], dim=0) <= max_candidates
            fits[0] = True
            rendered = torch.zeros(num_rays, dtype=torch.bool, device=device)
            rendered[shuffled[fits]] = True
            covered = covered & rendered
            count = torch.where(rendered, count, torch.zeros_like(count))
        found = []
        cumulative = torch.cumsum(count, dim=0)
        lo = 0
        while lo < num_rays:  # runs of rays whose candidate lists hold at most `max_pairs` pairs
            done = int(cumulative[lo - 1]) if lo > 0 else 0
            hi = int(torch.searchsorted(cumulative, torch.tensor(done + max_pairs, device=device), right=True))
            hi = min(max(hi, lo + 1), num_rays)
            owner, local = _expand(count[lo:hi])
            ray = owner + lo
            seg = listed[first[ray] + local]
            lo = hi
            # Most listed pairs are near misses: discard them with a cheap distance test first.
            near = _ray_reaches_segment(origins[ray], e1[ray], e2[ray], start[seg], vector[seg], visible_within[seg])
            ray, seg = ray[near], seg[near]
            tau, along = pair_optical_depth(
                origins[ray], directions[ray], e1[ray], e2[ray], start[seg], vector[seg], cov[seg], amplitude[seg], filter_angle
            )
            keep = (tau > MIN_TAU) & (along > min_depth)
            found.append((ray[keep], seg[keep], tau[keep], along[keep]))
        ray, seg, tau, along = (torch.cat(parts) for parts in zip(*found))
        order = torch.argsort(ray.double() * 1e4 + along.clamp(max=9e3).double())
        ray, seg, tau = ray[order], seg[order], tau[order].double()
        ray_first = torch.searchsorted(ray, torch.arange(num_rays, device=device))  # first pair of each ray
        if len(ray) > 0:
            before = torch.cumsum(tau, dim=0) - tau
            before = before - before[ray_first.clamp(max=len(ray) - 1)][ray]  # optical depth in front of each pair
            lit = before < -math.log(min_transmittance)
            ray, seg = ray[lit], seg[lit]
        if 0 < max_blend_pairs < len(ray):
            shuffled = torch.randperm(num_rays, device=device)
            per_ray = torch.bincount(ray, minlength=num_rays)[shuffled]
            fits = torch.cumsum(per_ray, dim=0) <= max_blend_pairs
            fits[0] = True
            rendered = torch.zeros(num_rays, dtype=torch.bool, device=device)
            rendered[shuffled[fits]] = True
            covered = covered & rendered
            wanted = rendered[ray]
            ray, seg = ray[wanted], seg[wanted]
        ray_first = torch.searchsorted(ray, torch.arange(num_rays, device=device))

    rgb = torch.zeros(num_rays, 3, device=device)
    accumulation = torch.zeros(num_rays, device=device)
    depth = torch.zeros(num_rays, device=device)
    if len(ray) > 0:
        # ---- blend, with gradients. With opacity 1 - exp(-tau), the light surviving the pairs in
        # front of a pair is exp(-(sum of their tau)): a running sum within each ray.
        tau, along = pair_optical_depth(
            origins[ray], directions[ray], e1[ray], e2[ray], start[seg], vector[seg], cov[seg], amplitude[seg], filter_angle
        )
        tau = tau.double()
        before = torch.cumsum(tau, dim=0) - tau
        before = before - before[ray_first.clamp(max=len(ray) - 1)][ray]
        weight = (torch.exp(-before) * -torch.expm1(-tau)).float()
        rgb = rgb.index_add(0, ray, weight[:, None] * colors[seg])
        accumulation = accumulation.index_add(0, ray, weight)
        depth = depth.index_add(0, ray, weight * along)

    rgb = rgb + (1.0 - accumulation)[:, None] * background
    return {
        "rgb": rgb,
        "accumulation": accumulation,
        "depth": depth / accumulation.clamp(min=1e-6),
        "covered": covered,
        "pairs": len(ray),
    }
