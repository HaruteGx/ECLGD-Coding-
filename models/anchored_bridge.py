"""Time interpolation and endpoint projection for multi-anchor diffusion."""

import torch


def gather_frames(sequence, indices):
    b = torch.arange(sequence.shape[0], device=sequence.device)[:, None]
    return sequence[b, indices]


def bridge_curve(source, anchors, mask, source_time, times):
    """Interpolate each pair of anchors in physical time and hold the tail prior.

    Coordinates must use the cache's continuous periodic image convention.
    The diffusion model generates residual motion in the unanchored tail.
    """
    B, T = mask.shape
    grid = torch.arange(1, T + 1, device=mask.device).expand(B, -1)
    left = torch.where(mask, grid, 0).cummax(dim=1).values
    right = torch.where(mask, grid, T + 1).flip(1).cummin(dim=1).values.flip(1)
    right = torch.where(right > T, left, right)
    full_times = torch.cat((source_time[:, None], times), dim=1).float()
    left_time, right_time = full_times.gather(1, left), full_times.gather(1, right)
    fraction = ((times - left_time) / (right_time - left_time).clamp_min(1.0e-6)).clamp(0, 1)
    fraction = fraction.reshape((B, T) + (1,) * (anchors.ndim - 2))
    full_values = torch.cat((source[:, None], anchors), dim=1)
    start, end = gather_frames(full_values, left), gather_frames(full_values, right)
    return torch.lerp(start, end, fraction.to(start))


def project_bridge(values, anchor_curve, mask, source_time, times):
    """Spread endpoint error over its segment, then pin the endpoints exactly."""
    correction = bridge_curve(torch.zeros_like(values[:, 0]), anchor_curve - values, mask, source_time, times)
    expanded = mask.reshape(mask.shape + (1,) * (values.ndim - 2))
    return torch.where(expanded, anchor_curve, values + correction)


def bridge_conditions(plan, source_coords, source_bb, source_time, times):
    grid = torch.arange(times.shape[1], device=times.device)
    membership = (plan["key_positions"][:, :, None] == grid) & plan["key_mask"][:, :, None]
    mask = membership.any(dim=1)
    slots = membership.to(torch.long).argmax(dim=1)
    dense_coords = gather_frames(plan["key_coords"], slots)
    dense_bb = gather_frames(plan["key_bb"], slots)
    dense_energy = gather_frames(plan["key_energy_delta"], slots)
    coords = bridge_curve(source_coords, dense_coords, mask, source_time, times)
    backbone = bridge_curve(source_bb, dense_bb, mask, source_time, times)
    energy = bridge_curve(torch.zeros_like(dense_energy[:, 0]), dense_energy, mask, source_time, times)
    return coords, backbone, mask, energy
