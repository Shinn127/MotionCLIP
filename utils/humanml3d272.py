from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def _accumulate_rotations(relative_rotations: np.ndarray) -> np.ndarray:
    if len(relative_rotations) == 0:
        return relative_rotations
    total = [relative_rotations[0]]
    for rotation in relative_rotations[1:]:
        total.append(np.matmul(rotation, total[-1]))
    return np.asarray(total)


def recover_from_272(final_x: np.ndarray, njoints: int = 22) -> np.ndarray:
    nframes, _ = final_x.shape
    positions_no_heading = final_x[:, 8:8 + 3 * njoints].reshape(nframes, njoints, 3)
    root_xy_velocity = final_x[:, :2]
    global_heading_diff_rot = final_x[:, 2:8]

    heading_rot = rotation_6d_to_matrix(torch.from_numpy(global_heading_diff_rot)).cpu().numpy()
    global_heading_rot = _accumulate_rotations(heading_rot)
    inv_global_heading_rot = np.transpose(global_heading_rot, (0, 2, 1))

    positions_with_heading = np.matmul(
        np.repeat(inv_global_heading_rot[:, None, :, :], njoints, axis=1),
        positions_no_heading[..., None],
    ).squeeze(-1)

    root_velocity_xyz = np.zeros((root_xy_velocity.shape[0], 3), dtype=final_x.dtype)
    root_velocity_xyz[:, 0] = root_xy_velocity[:, 0]
    root_velocity_xyz[:, 2] = root_xy_velocity[:, 1]
    if len(root_velocity_xyz) > 1:
        root_velocity_xyz[1:, :] = np.matmul(
            inv_global_heading_rot[:-1], root_velocity_xyz[1:, :, None]
        ).squeeze(-1)

    root_translation = np.cumsum(root_velocity_xyz, axis=0)
    positions_with_heading[:, :, 0] += root_translation[:, 0:1]
    positions_with_heading[:, :, 2] += root_translation[:, 2:3]
    return positions_with_heading


def denormalize_272(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return features * std + mean


def recover_joints_from_normalized_272(
    normalized_features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    njoints: int = 22,
) -> np.ndarray:
    features = denormalize_272(normalized_features, mean, std)
    return recover_from_272(features, njoints=njoints)

