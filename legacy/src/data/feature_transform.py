"""
Feature Transform Module (WP5)
==============================
Transforms raw 96×75×4 landmark sequences into enhanced feature 
representations for confusion repair. All transforms are toggleable.

Usage in dataset:
    from data.feature_transform import FeatureTransformConfig, apply_transforms
    
    config = FeatureTransformConfig(
        velocity=True,
        wrist_relative_hands=True,
        torso_relative=True,
    )
    # x shape: (96, 75, 4)
    x_enhanced, new_feature_dim = apply_transforms(x, mask, config)
    # x_enhanced shape: (96, new_feature_dim)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeatureTransformConfig:
    # Original features (75 × 4 = 300)
    keep_original: bool = True

    # Velocity: frame-to-frame difference of xyz (75 × 3 = 225)
    velocity: bool = False

    # Acceleration: diff of velocity (75 × 3 = 225)
    acceleration: bool = False

    # Wrist-relative hand coordinates (42 × 3 = 126)
    # Left hand (21 lm) relative to left wrist, right hand (21 lm) relative to right wrist
    wrist_relative_hands: bool = False

    # Torso-relative + shoulder-normalized coordinates (75 × 3 = 225)
    torso_relative: bool = False

    # Hand-to-head distance features (4 scalars: left/right × mean_dist/min_dist)
    hand_to_head: bool = False

    # Bone-length features for hands (40 scalars: 20 bones × 2 hands)
    bone_lengths: bool = False

    # Visibility-weighted masking (multiply xyz by visibility)
    visibility_weight: bool = False

    def compute_feature_dim(self) -> int:
        """Compute the total feature dimension with all enabled transforms."""
        dim = 0
        if self.keep_original:
            dim += 75 * 4  # 300
        if self.velocity:
            dim += 75 * 3  # 225
        if self.acceleration:
            dim += 75 * 3  # 225
        if self.wrist_relative_hands:
            dim += 42 * 3  # 126
        if self.torso_relative:
            dim += 75 * 3  # 225
        if self.hand_to_head:
            dim += 4
        if self.bone_lengths:
            dim += 40
        if self.visibility_weight:
            dim += 75 * 3  # 225
        return dim


# ---- Landmark index constants ----
# Pose: 0-32, Left hand: 33-53, Right hand: 54-74
LEFT_WRIST_IDX = 15     # pose landmark
RIGHT_WRIST_IDX = 16    # pose landmark
LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
NOSE_IDX = 0

LEFT_HAND_SLICE = slice(33, 54)   # 21 landmarks
RIGHT_HAND_SLICE = slice(54, 75)  # 21 landmarks

# Hand bone connectivity (parent -> child index within hand, 0-indexed)
# MediaPipe hand landmarks: 0=WRIST, 1-4=THUMB, 5-8=INDEX, 9-12=MIDDLE, 13-16=RING, 17-20=PINKY
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (0, 9), (9, 10), (10, 11), (11, 12),  # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
]


def _compute_velocity(xyz: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Compute frame-to-frame velocity.
    xyz: (T, 75, 3)
    mask: (T,) uint8
    Returns: (T, 75, 3) with first frame zero-padded
    """
    T = xyz.shape[0]
    vel = np.zeros_like(xyz)
    if T < 2:
        return vel
    vel[1:] = xyz[1:] - xyz[:-1]
    # Zero out velocity for invalid frames
    for t in range(1, T):
        if mask[t] == 0 or mask[t - 1] == 0:
            vel[t] = 0.0
    return vel


def _compute_acceleration(vel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Compute acceleration from velocity.
    vel: (T, 75, 3)
    mask: (T,) uint8
    Returns: (T, 75, 3) with first two frames zero-padded
    """
    T = vel.shape[0]
    acc = np.zeros_like(vel)
    if T < 3:
        return acc
    acc[2:] = vel[2:] - vel[1:-1]
    for t in range(2, T):
        if mask[t] == 0 or mask[t - 1] == 0 or mask[t - 2] == 0:
            acc[t] = 0.0
    return acc


def _compute_wrist_relative_hands(landmarks: np.ndarray) -> np.ndarray:
    """
    Compute hand landmarks relative to their respective wrist.
    landmarks: (T, 75, 4)
    Returns: (T, 42, 3) - 21 left + 21 right hand landmarks in wrist-relative xyz
    """
    T = landmarks.shape[0]
    left_wrist_xyz = landmarks[:, LEFT_WRIST_IDX, :3][:, np.newaxis, :]  # (T, 1, 3)
    right_wrist_xyz = landmarks[:, RIGHT_WRIST_IDX, :3][:, np.newaxis, :]

    left_hand_xyz = landmarks[:, LEFT_HAND_SLICE, :3]  # (T, 21, 3)
    right_hand_xyz = landmarks[:, RIGHT_HAND_SLICE, :3]  # (T, 21, 3)

    left_rel = left_hand_xyz - left_wrist_xyz
    right_rel = right_hand_xyz - right_wrist_xyz

    return np.concatenate([left_rel, right_rel], axis=1)  # (T, 42, 3)


def _compute_torso_relative(landmarks: np.ndarray) -> np.ndarray:
    """
    Compute all landmarks relative to torso center, scaled by shoulder distance.
    landmarks: (T, 75, 4)
    Returns: (T, 75, 3) torso-normalized xyz
    """
    left_sh = landmarks[:, LEFT_SHOULDER_IDX, :3]  # (T, 3)
    right_sh = landmarks[:, RIGHT_SHOULDER_IDX, :3]  # (T, 3)
    torso_center = (left_sh + right_sh) / 2.0  # (T, 3)
    shoulder_dist = np.linalg.norm(left_sh - right_sh, axis=1, keepdims=True)  # (T, 1)
    scale = np.maximum(shoulder_dist, 1e-6)[:, np.newaxis, :]  # (T, 1, 1)

    all_xyz = landmarks[:, :, :3]  # (T, 75, 3)
    relative = all_xyz - torso_center[:, np.newaxis, :]
    normalized = relative / scale
    return normalized


def _compute_hand_to_head(landmarks: np.ndarray) -> np.ndarray:
    """
    Compute hand-to-head distance features.
    landmarks: (T, 75, 4)
    Returns: (T, 4) [left_mean_dist, left_min_dist, right_mean_dist, right_min_dist]
    """
    T = landmarks.shape[0]
    nose = landmarks[:, NOSE_IDX, :3]  # (T, 3)

    left_hand = landmarks[:, LEFT_HAND_SLICE, :3]  # (T, 21, 3)
    right_hand = landmarks[:, RIGHT_HAND_SLICE, :3]  # (T, 21, 3)

    left_dists = np.linalg.norm(left_hand - nose[:, np.newaxis, :], axis=2)  # (T, 21)
    right_dists = np.linalg.norm(right_hand - nose[:, np.newaxis, :], axis=2)  # (T, 21)

    features = np.zeros((T, 4), dtype=np.float32)
    features[:, 0] = np.mean(left_dists, axis=1)
    features[:, 1] = np.min(left_dists, axis=1)
    features[:, 2] = np.mean(right_dists, axis=1)
    features[:, 3] = np.min(right_dists, axis=1)

    return features


def _compute_bone_lengths(landmarks: np.ndarray) -> np.ndarray:
    """
    Compute bone lengths for both hands.
    landmarks: (T, 75, 4)
    Returns: (T, 40) - 20 bones × 2 hands
    """
    T = landmarks.shape[0]
    features = np.zeros((T, 40), dtype=np.float32)

    for hand_idx, hand_slice in enumerate([LEFT_HAND_SLICE, RIGHT_HAND_SLICE]):
        hand = landmarks[:, hand_slice, :3]  # (T, 21, 3)
        for bone_idx, (parent, child) in enumerate(HAND_BONES):
            bone_vec = hand[:, child, :] - hand[:, parent, :]
            features[:, hand_idx * 20 + bone_idx] = np.linalg.norm(bone_vec, axis=1)

    return features


def _compute_visibility_weighted(landmarks: np.ndarray) -> np.ndarray:
    """
    Multiply xyz by visibility to create visibility-weighted features.
    landmarks: (T, 75, 4)
    Returns: (T, 75, 3)
    """
    xyz = landmarks[:, :, :3]
    vis = landmarks[:, :, 3:4]  # (T, 75, 1)
    return xyz * vis


def apply_transforms(
    sequence: np.ndarray,
    temporal_mask: np.ndarray,
    config: FeatureTransformConfig,
) -> tuple[np.ndarray, int]:
    """
    Apply all enabled transforms and concatenate into a flat feature vector per frame.

    Args:
        sequence: (96, 75, 4) float32 landmark sequence
        temporal_mask: (96,) uint8 temporal mask
        config: transform configuration

    Returns:
        (96, feature_dim) float32 enhanced feature array
        feature_dim: the total feature dimension
    """
    T = sequence.shape[0]
    parts: list[np.ndarray] = []

    if config.keep_original:
        # Flatten 75×4 -> 300
        parts.append(sequence.reshape(T, -1))

    xyz = sequence[:, :, :3]  # (T, 75, 3)

    if config.velocity:
        vel = _compute_velocity(xyz, temporal_mask)
        parts.append(vel.reshape(T, -1))

    if config.acceleration:
        vel = _compute_velocity(xyz, temporal_mask)
        acc = _compute_acceleration(vel, temporal_mask)
        parts.append(acc.reshape(T, -1))

    if config.wrist_relative_hands:
        wrist_rel = _compute_wrist_relative_hands(sequence)
        parts.append(wrist_rel.reshape(T, -1))

    if config.torso_relative:
        torso_rel = _compute_torso_relative(sequence)
        parts.append(torso_rel.reshape(T, -1))

    if config.hand_to_head:
        h2h = _compute_hand_to_head(sequence)
        parts.append(h2h)

    if config.bone_lengths:
        bones = _compute_bone_lengths(sequence)
        parts.append(bones)

    if config.visibility_weight:
        vis_w = _compute_visibility_weighted(sequence)
        parts.append(vis_w.reshape(T, -1))

    if not parts:
        # Fallback to original
        parts.append(sequence.reshape(T, -1))

    result = np.concatenate(parts, axis=1).astype(np.float32)
    return result, result.shape[1]
