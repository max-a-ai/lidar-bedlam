"""Mesh inverse kinematics of LiDAR-HMR, sync-free and CUDA-graph safe.

LiDAR-HMR regresses free vertices and then fits SMPL to them: a
Procrustes rotation per joint, found from the vertices skinned to that
joint, walked through the joints in index order (``meshik`` in its
HybrIK-derived SMPL layer). The original builds the rest-pose
transforms on the CPU and copies them to the GPU in every one of the 23
steps, masks with boolean indexing and runs the pelvis SVD on the CPU,
which costs ~18 ms per call regardless of the batch size.

This port keeps everything on the device with static shapes and no
host round trip:

* the 3x3 Procrustes problems are solved with a fixed number of Jacobi
  sweeps instead of cuSOLVER's SVD (which syncs with the host and cannot
  be captured in a CUDA graph); the result equals the SVD solution to
  ~1e-5 including the reflection rule (see ``tests/test_lidar_hmr_port``);
* joints are processed in stages of several joints at once, grouped so
  that every joint still sees exactly the transforms the original had
  computed before it (a joint's vertices carry LBS weights of other
  joints, and the original adds those transforms only when their index
  is smaller), so the maths is unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

NUM_JOINTS = 24
NUM_BETAS = 10
JACOBI_SWEEPS = 4


def jacobi_eigh3(
    a: Tensor, sweeps: int = JACOBI_SWEEPS
) -> tuple[Tensor, Tensor]:
    """Eigenvalues (M, 3) and eigenvectors (M, 3, 3, columns) of symmetric
    3x3 matrices by cyclic Jacobi rotations; only elementwise ops, a fixed
    number of them, so it captures into a CUDA graph. Four sweeps already
    match an SVD to ~1e-5 on the IK's matrices."""
    m = a.shape[0]
    one = a.new_ones(m)
    zero = a.new_zeros(m)
    v = torch.eye(3, dtype=a.dtype, device=a.device).expand(m, 3, 3)
    for _ in range(sweeps):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            theta = 0.5 * torch.atan2(2 * a[:, p, q], a[:, p, p] - a[:, q, q])
            c, s = torch.cos(theta), torch.sin(theta)
            cells = [[one, zero, zero], [zero, one, zero], [zero, zero, one]]
            cells[p][p], cells[q][q] = c, c
            cells[p][q], cells[q][p] = -s, s
            flat = [x for row in cells for x in row]
            g = torch.stack(flat, 1).reshape(m, 3, 3)
            a = g.transpose(1, 2) @ a @ g
            v = v @ g
    return torch.stack([a[:, 0, 0], a[:, 1, 1], a[:, 2, 2]], 1), v


def _unit(x: Tensor, eps: float = 1e-12) -> Tensor:
    unit: Tensor = x / x.norm(dim=1, keepdim=True).clamp_min(eps)
    return unit


def procrustes_rotation(s: Tensor) -> Tensor:
    """Rotation R = V diag(1, 1, det(V Uᵀ)) Uᵀ of the 3x3 correlation
    matrices ``s`` (M, 3, 3), i.e. the Kabsch solution of the original;
    identity where ``s`` sums to zero (its degenerate-case rule).

    V comes from the Jacobi eigenvectors of SᵀS with det V = +1 and U
    from the columns S v_i; the third column of U is u_1 x u_2, which
    folds the reflection correction into the product.
    """
    lam, v = jacobi_eigh3(s.transpose(1, 2) @ s)
    order = lam.argsort(1, descending=True)
    v = v.gather(2, order[:, None, :].expand(-1, 3, -1))
    det_v = (v[:, :, 0] * torch.cross(v[:, :, 1], v[:, :, 2], dim=1)).sum(1)
    v = torch.cat([v[:, :, :2], v[:, :, 2:] * det_v.sign()[:, None, None]], 2)
    b = s @ v
    u1 = _unit(b[:, :, 0])
    b2 = b[:, :, 1]
    b2 = b2 - (b2 * u1).sum(1, keepdim=True) * u1
    # a rank-1 S leaves u_2 free: any unit vector orthogonal to u_1
    ex = torch.zeros_like(u1)
    ex[:, 0] = 1.0
    ey = torch.zeros_like(u1)
    ey[:, 1] = 1.0
    alt_x, alt_y = torch.cross(u1, ex, dim=1), torch.cross(u1, ey, dim=1)
    longer = alt_x.norm(dim=1, keepdim=True) > alt_y.norm(dim=1, keepdim=True)
    alt = torch.where(longer, alt_x, alt_y)
    u2 = torch.where(
        b2.norm(dim=1, keepdim=True) > 1e-6, _unit(b2), _unit(alt)
    )
    u = torch.stack([u1, u2, torch.cross(u1, u2, dim=1)], 2)
    rot = v @ u.transpose(1, 2)
    eye = torch.eye(3, dtype=s.dtype, device=s.device).expand_as(rot)
    return torch.where((s.sum((1, 2)) == 0)[:, None, None], eye, rot)


def procrustes_rotation_svd(s: Tensor) -> Tensor:
    """The original's SVD formulation (reference for tests; syncs)."""
    u, _, vh = torch.linalg.svd(s)
    v = vh.transpose(-1, -2)
    det = torch.det(torch.matmul(v, u.transpose(-1, -2)))
    fix = torch.ones_like(s[:, 0])
    fix[:, 2] = det
    rot = torch.matmul(v * fix[:, None, :], u.transpose(-1, -2))
    eye = torch.eye(3, dtype=s.dtype, device=s.device).expand_as(rot)
    return torch.where((s.sum((1, 2)) == 0)[:, None, None], eye, rot)


def transform_mat(rot: Tensor, t: Tensor) -> Tensor:
    """Homogeneous (..., 4, 4) from rot (..., 3, 3) and t (..., 3, 1)."""
    return torch.cat(
        [F.pad(rot, [0, 0, 0, 1]), F.pad(t, [0, 0, 0, 1], value=1.0)], -1
    )


def matrix_to_axis_angle(mat: Tensor) -> Tensor:
    """Axis-angle (..., 3) of rotation matrices (..., 3, 3), the acos
    formula the baseline runner uses in place of pytorch3d."""
    r = mat.reshape(-1, 3, 3)
    cos = ((r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2] - 1.0) / 2.0).clamp(-1, 1)
    angle = torch.acos(cos)
    axis = torch.stack(
        [
            r[:, 2, 1] - r[:, 1, 2],
            r[:, 0, 2] - r[:, 2, 0],
            r[:, 1, 0] - r[:, 0, 1],
        ],
        dim=-1,
    )
    sin = torch.sin(angle)
    scale = torch.where(
        sin.abs() < 1e-6, 0.5, angle / (2.0 * sin.clamp_min(1e-12))
    )
    return (axis * scale[:, None]).reshape(*mat.shape[:-2], 3)


def axis_angle_theta(rot_mats: Tensor) -> Tensor:
    """SMPL theta (B, 72) from rotation matrices (B, 24, 3, 3)."""
    return matrix_to_axis_angle(rot_mats).reshape(rot_mats.shape[0], -1)


def ik_stages(
    parents: list[int],
    weights: NDArray[np.floating[Any]],
    idx_sets: Sequence[NDArray[np.integer[Any]]],
) -> list[list[int]]:
    """Joints 1..23 grouped into stages that reproduce the original's
    index-order semantics: a joint runs after every lower-index joint
    whose LBS weight touches its vertices (and after its parent), and
    not after any higher-index one that does."""
    touches = [
        set(np.flatnonzero(weights[idx].max(0) > 0).tolist())
        for idx in idx_sets
    ]
    stage = [0] * NUM_JOINTS
    lower_bound = [1] * NUM_JOINTS
    for i in range(1, NUM_JOINTS):
        deps = [k for k in touches[i] if 1 <= k < i]
        if parents[i] >= 1:
            deps.append(parents[i])
        earliest = 1 + max((stage[k] for k in deps), default=0)
        stage[i] = max(earliest, lower_bound[i])
        for k in touches[i]:
            if k > i:
                lower_bound[k] = max(lower_bound[k], stage[i])
    groups: dict[int, list[int]] = {}
    for i in range(1, NUM_JOINTS):
        groups.setdefault(stage[i], []).append(i)
    return [groups[s] for s in sorted(groups)]


def tree_levels(parents: list[int]) -> list[list[int]]:
    """Joints 1..23 grouped by depth in the kinematic tree."""
    depth = [0] * NUM_JOINTS
    for i in range(1, NUM_JOINTS):
        depth[i] = depth[parents[i]] + 1
    groups: dict[int, list[int]] = {}
    for i in range(1, NUM_JOINTS):
        groups.setdefault(depth[i], []).append(i)
    return [groups[d] for d in sorted(groups)]


class MeshIK(nn.Module):
    """SMPL fitted to predicted vertices by per-joint Procrustes.

    ``smpl`` holds the buffers of the original layer (``v_template``,
    ``shapedirs``, ``posedirs``, ``J_regressor``, ``parents``,
    ``children_map``, ``lbs_weights``) and ``indx_vert`` the vertex
    indices skinned to each joint.
    """

    v_template: Tensor
    shapedirs: Tensor
    posedirs: Tensor
    J_regressor: Tensor
    lbs_weights: Tensor
    parents_t: Tensor
    root_children_t: Tensor
    template_bones: Tensor

    def __init__(
        self, smpl: dict[str, Tensor], indx_vert: list[Tensor]
    ) -> None:
        super().__init__()
        names = (
            "v_template",
            "shapedirs",
            "posedirs",
            "J_regressor",
            "lbs_weights",
        )
        for name in names:
            self.register_buffer(name, smpl[name].float(), persistent=False)
        parents = smpl["parents"].long()
        children = smpl["children_map"].long()
        self.parents: list[int] = parents.tolist()
        self.register_buffer("parents_t", parents, persistent=False)
        root_children = [int(children[0])]
        root_children += [
            i
            for i in range(1, NUM_JOINTS)
            if self.parents[i] == 0 and i not in root_children
        ]
        self.register_buffer(
            "root_children_t", torch.tensor(root_children), persistent=False
        )
        if len(indx_vert) != NUM_JOINTS:
            msg = f"need {NUM_JOINTS} vertex index sets, got {len(indx_vert)}"
            raise ValueError(msg)
        weights = smpl["lbs_weights"].float()
        idx_np = [ix.long().numpy() for ix in indx_vert]
        self.stages = ik_stages(self.parents, weights.numpy(), idx_np)
        self.levels = tree_levels(self.parents)
        for s, joints in enumerate(self.stages):
            n = max(len(idx_np[j]) for j in joints)
            idx = torch.zeros(len(joints), n, dtype=torch.long)
            w = torch.zeros(len(joints), n, NUM_JOINTS)
            for r, j in enumerate(joints):
                k = len(idx_np[j])
                idx[r, :k] = indx_vert[j].long()
                w[r, :k] = weights[indx_vert[j].long()]
            own = torch.stack([w[r, :, j] for r, j in enumerate(joints)])
            self.register_buffer(f"stage_idx_{s}", idx, persistent=False)
            self.register_buffer(f"stage_w_{s}", w, persistent=False)
            self.register_buffer(f"stage_own_{s}", own, persistent=False)
            self.register_buffer(
                f"stage_joints_{s}", torch.tensor(joints), persistent=False
            )
            self.register_buffer(
                f"stage_parents_{s}",
                torch.tensor([self.parents[j] for j in joints]),
                persistent=False,
            )
        for d, joints in enumerate(self.levels):
            self.register_buffer(
                f"level_joints_{d}", torch.tensor(joints), persistent=False
            )
            self.register_buffer(
                f"level_parents_{d}",
                torch.tensor([self.parents[j] for j in joints]),
                persistent=False,
            )
        template_joints = (
            smpl["J_regressor"].float() @ smpl["v_template"].float()
        )
        rel = template_joints[1:] - template_joints[parents[1:]]
        self.register_buffer(
            "template_bones", rel.norm(dim=-1), persistent=False
        )

    def joints(self, verts: Tensor) -> Tensor:
        """SMPL joints (B, 24, 3) of vertices (B, V, 3)."""
        joints: Tensor = torch.einsum("jv,bvk->bjk", self.J_regressor, verts)
        return joints

    def bone_lengths(self, verts: Tensor) -> Tensor:
        """Lengths (B, 23) of the bones of the regressed skeleton."""
        j = self.joints(verts)
        lengths: Tensor = (j[:, 1:] - j[:, self.parents_t[1:]]).norm(dim=-1)
        return lengths

    def _buf(self, name: str) -> Tensor:
        buf: Tensor = getattr(self, name)
        return buf

    def forward(
        self, betas: Tensor, pred_verts: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Fitted vertices (B, 6890, 3), rotation matrices (B, 24, 3, 3)
        and the pelvis offset (B, 3) of the fit to ``pred_verts``."""
        b = pred_verts.shape[0]
        par_t = self.parents_t[1:]
        v_shaped = self.v_template + torch.einsum(
            "bl,mkl->bmk", betas, self.shapedirs
        )
        rest_j = self.joints(v_shaped)
        pose_j = self.joints(pred_verts)
        trans_diff = pose_j[:, :1] - rest_j[:, :1]
        rel_rest = rest_j.clone()
        rel_rest[:, 1:] -= rest_j[:, par_t]
        rel_pose = pose_j.clone()
        rel_pose[:, 1:] = pose_j[:, 1:] - pose_j[:, par_t]
        rel_pose[:, 0] = rel_rest[:, 0]
        # pelvis orientation from its three children
        rest_mat = rel_rest[:, self.root_children_t].transpose(1, 2)
        target_mat = rel_pose[:, self.root_children_t].transpose(1, 2)
        global_orient = procrustes_rotation(
            rest_mat @ target_mat.transpose(1, 2)
        )

        eye3 = torch.eye(3, dtype=pred_verts.dtype, device=pred_verts.device)
        rot_chain = eye3.expand(b, NUM_JOINTS, 3, 3).clone()
        rot_local = rot_chain.clone()
        rot_chain[:, 0] = global_orient
        rot_local[:, 0] = global_orient
        rel_rot_rest = pred_verts.new_zeros(b, NUM_JOINTS, 4, 4)
        rel_rot_rest[:, 0] = transform_mat(
            global_orient, rel_rest[:, 0, :, None]
        )
        a_rest = pred_verts.new_zeros(b, NUM_JOINTS, 16)
        joints_h = F.pad(rest_j[..., None], [0, 0, 0, 1])  # (B, 24, 4, 1)
        for s in range(len(self.stages)):
            idx = self._buf(f"stage_idx_{s}")  # (J, n)
            w = self._buf(f"stage_w_{s}")  # (J, n, 24)
            own = self._buf(f"stage_own_{s}")  # (J, n)
            joints = self._buf(f"stage_joints_{s}")  # (J,)
            par = self._buf(f"stage_parents_{s}")  # (J,)
            nj = idx.shape[0]
            local_vert = pred_verts[:, idx] - pose_j[:, joints, None]
            local_rest = v_shaped[:, idx] - rest_j[:, joints, None]
            r_parent = rot_chain[:, par]  # (B, J, 3, 3)
            wa = torch.einsum("jnk,bkm->bjnm", w, a_rest).reshape(
                b, nj, -1, 4, 4
            )
            wt = own[None, ..., None] * local_rest
            wat = wa[..., :3, :3] @ local_rest[..., None]
            rwat = r_parent[:, :, None] @ wat
            p0 = local_vert - rwat[..., 0]
            s_mat = torch.einsum("bjnc,bjnd->bjcd", wt, p0)
            rot = procrustes_rotation(s_mat.reshape(-1, 3, 3)).reshape(
                b, nj, 3, 3
            )
            rot = r_parent.transpose(-1, -2) @ rot
            rot_chain[:, joints] = r_parent @ rot
            rot_local[:, joints] = rot
            t = transform_mat(rot, rel_rest[:, joints, :, None])
            rel_rot = rel_rot_rest[:, par] @ t
            rel_rot_rest[:, joints] = rel_rot
            shift = (rel_rot @ joints_h[:, joints])[..., :3, 0]
            rel_t = rel_rot.clone()
            rel_t[..., :3, 3] -= shift
            a_rest[:, joints] = rel_t.reshape(b, nj, 16)
        verts = self.skin(rot_local, v_shaped, rest_j) + trans_diff
        return verts, rot_local, trans_diff[:, 0]

    def skin(
        self, rot_mats: Tensor, v_shaped: Tensor, rest_j: Tensor
    ) -> Tensor:
        """Linear blend skinning with pose blend shapes (SMPL forward)."""
        b = rot_mats.shape[0]
        rel_joints = rest_j.clone()
        rel_joints[:, 1:] -= rest_j[:, self.parents_t[1:]]
        transforms = transform_mat(rot_mats, rel_joints[..., None])
        chain = transforms.clone()
        for d in range(len(self.levels)):
            joints = self._buf(f"level_joints_{d}")
            par = self._buf(f"level_parents_{d}")
            chain[:, joints] = chain[:, par] @ transforms[:, joints]
        joints_h = F.pad(rest_j[..., None], [0, 0, 0, 1])
        a = chain - F.pad(
            torch.matmul(chain, joints_h), [3, 0, 0, 0, 0, 0, 0, 0]
        )
        eye = torch.eye(3, dtype=rot_mats.dtype, device=rot_mats.device)
        pose_feature = (rot_mats[:, 1:] - eye).reshape(b, -1)
        v_posed = v_shaped + torch.matmul(pose_feature, self.posedirs).reshape(
            b, -1, 3
        )
        t = torch.matmul(self.lbs_weights, a.reshape(b, NUM_JOINTS, 16))
        t = t.reshape(b, -1, 4, 4)
        v_h = F.pad(v_posed, [0, 1], value=1.0)
        return torch.matmul(t, v_h[..., None])[:, :, :3, 0]
