"""
Qualitative and quantitative evaluation of the SE(3) latent space learned by PoseEncoder.

Generates a publication-quality single ECCV PDF figure combining:
  (a) Trajectory Tracing (0 -> 2pi Y-axis Orbit via kNN)
  (b) Local Latent Arithmetic (Delta Vector Transfer via kNN)

Coordinate convention
---------------------
All poses are 4x4 OpenCV W2C matrices (same as training).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("PDF")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from sklearn.neighbors import KNeighborsRegressor
from sklearn.manifold import TSNE
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pnp_transformer.models.pose_pipeline import PosePipeline
from pnp_transformer.utils.transforms import invert_transform_matrix


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "text.usetex": False,  # Clean fallback rendering
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.titlesize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _icosahedron_vertices() -> np.ndarray:
    """12 unit-sphere vertices of a regular icosahedron."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1,  t,  0], [ 1,  t,  0], [-1, -t,  0], [ 1, -t,  0],
        [ 0, -1,  t], [ 0,  1,  t], [ 0, -1, -t], [ 0,  1, -t],
        [ t,  0, -1], [ t,  0,  1], [-t,  0, -1], [-t,  0,  1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    return verts


_ICOSA_FACES = [
    (0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),
    (1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
    (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),
    (4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1),
]


def _subdivide(verts: np.ndarray, faces: List[Tuple]) -> Tuple[np.ndarray, List[Tuple]]:
    """One round of midpoint subdivision + re-projection to unit sphere."""
    edge_mid: Dict[Tuple[int,int], int] = {}
    new_verts = list(verts)
    new_faces: List[Tuple] = []

    def mid(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in edge_mid:
            m = (new_verts[a] + new_verts[b]) / 2.0
            m /= np.linalg.norm(m)
            edge_mid[key] = len(new_verts)
            new_verts.append(m)
        return edge_mid[key]

    for a, b, c in faces:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]

    return np.array(new_verts, dtype=np.float64), new_faces


def sample_icosphere_directions(n_subdiv: int = 1, upper_hemi_only: bool = True) -> np.ndarray:
    """Return unit-sphere directions from an icosphere."""
    verts = _icosahedron_vertices()
    faces = list(_ICOSA_FACES)
    for _ in range(n_subdiv):
        verts, faces = _subdivide(verts, faces)

    if upper_hemi_only:
        verts = verts[verts[:, 2] > 1e-6]

    return verts.astype(np.float32)


def look_at_opencv(eye: np.ndarray, target: np.ndarray = None) -> np.ndarray:
    """Build a 4x4 OpenCV W2C matrix (world->camera) for camera at `eye`."""
    if target is None:
        target = np.zeros(3, dtype=np.float64)
    eye = np.asarray(eye, dtype=np.float64)
    
    f = target - eye
    f /= np.linalg.norm(f)

    world_up = np.array([0.0, 0.0, 1.0])
    s = np.cross(f, world_up)
    if np.linalg.norm(s) < 1e-6:
        s = np.array([1.0, 0.0, 0.0])
    s /= np.linalg.norm(s)
    
    u = np.cross(f, s)
    u /= np.linalg.norm(u)

    R = np.stack([s, u, f], axis=0)
    t = -R @ eye
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T.astype(np.float32)


def build_icosphere_poses(n_subdiv: int = 1, radius: float = 1.2, upper_hemi_only: bool = True) -> np.ndarray:
    """Sample icosphere viewpoints and return (N,4,4) OpenCV W2C matrices."""
    dirs = sample_icosphere_directions(n_subdiv, upper_hemi_only)
    poses = []
    for d in dirs:
        eye = d * radius
        poses.append(look_at_opencv(eye))
    return np.stack(poses, axis=0)


def pose_labels(poses_w2c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract azimuth, elevation, radius from W2C pose batch."""
    R = poses_w2c[:, :3, :3]
    t = poses_w2c[:, :3, 3]
    cam_pos = -(R.transpose(0, 2, 1) @ t[:, :, None]).squeeze(-1)

    azimuth = np.arctan2(cam_pos[:, 0], cam_pos[:, 1])
    elevation = np.arctan2(cam_pos[:, 2], np.sqrt(cam_pos[:, 0]**2 + cam_pos[:, 1]**2))
    radius = np.linalg.norm(cam_pos, axis=1)
    return azimuth, elevation, radius


def rodrigues_torch(axis: torch.Tensor, angle_rad: float) -> torch.Tensor:
    """Rodrigues rotation as 4x4 hom matrix."""
    axis = F.normalize(axis.float(), dim=0)
    K = torch.zeros(3, 3)
    K[0, 1], K[1, 0] = -axis[2],  axis[2]
    K[0, 2], K[2, 0] =  axis[1], -axis[1]
    K[1, 2], K[2, 1] = -axis[0],  axis[0]
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    R = torch.eye(3) + s * K + (1 - c) * (K @ K)
    T = torch.eye(4)
    T[:3, :3] = R
    return T


@torch.no_grad()
def encode_poses(pose_encoder, poses_np: np.ndarray, device: str, batch_size: int = 256) -> torch.Tensor:
    """Run PoseEncoder on (N,4,4) numpy poses -> (N, d_latent) tensor."""
    T = torch.from_numpy(poses_np).float().to(device)
    chunks = T.split(batch_size)
    zs = [pose_encoder(c) for c in chunks]
    return torch.cat(zs, dim=0).cpu()


def run_tsne(Z: torch.Tensor, perplexity: float = 30.0, seed: int = 42) -> np.ndarray:
    """Run t-SNE reduction to 2D."""
    Z_np = Z.numpy()
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca")
    return tsne.fit_transform(Z_np)


def run_scenario_icosphere_poses(pose_encoder, poses_w2c: np.ndarray, device: str, seed: int) -> Tuple[torch.Tensor, np.ndarray, KNeighborsRegressor]:
    """
    Scenario 1: Build the background manifold, run t-SNE, and fit the kNN regressor.
    """
    print("  [Scenario 1] Running t-SNE on background manifold...")
    Z_bg = encode_poses(pose_encoder, poses_w2c, device)
    Z2d_bg = run_tsne(Z_bg, perplexity=20.0, seed=seed)

    knn = KNeighborsRegressor(n_neighbors=5, weights="distance")
    knn.fit(Z_bg.numpy(), Z2d_bg)

    return Z_bg, Z2d_bg, knn


def run_scenario_trajectory(pose_encoder, poses_w2c: np.ndarray, knn: KNeighborsRegressor, 
                           device: str, ax: plt.Axes, fig: plt.Figure, Z2d_bg: np.ndarray, 
                           n_traj: int) -> None:
    """
    Scenario 2: Trajectory Tracing (0 -> 2pi Y-axis orbit) projected via kNN.
    Renders the trajectory path using an aesthetic Emerald Teal (Start) and Rose Coral (End) scheme.
    """
    print("  [Scenario 2] Computing Trajectory Tracing...")
    T_seed = torch.from_numpy(poses_w2c[1]).float()
    traj_poses = []
    for i in range(n_traj):
        angle = 2 * math.pi * i / n_traj
        R_rot = rodrigues_torch(torch.tensor([0.0, 1.0, 0.0]), angle)
        T_traj_i = T_seed @ R_rot.inverse()
        traj_poses.append(T_traj_i.numpy())
    traj_poses = np.stack(traj_poses, axis=0)

    Z_traj = encode_poses(pose_encoder, traj_poses, device)
    Z2d_traj = knn.predict(Z_traj.numpy())

    az, _, _ = pose_labels(poses_w2c)

    # 1. Background Manifold Scatter
    ax.scatter(Z2d_bg[:, 0], Z2d_bg[:, 1], c=az, cmap="hsv",
               s=10, alpha=0.30, linewidths=0)
    
    # 2. Charcoal Trajectory Path Line
    ax.plot(np.append(Z2d_traj[:, 0], Z2d_traj[0, 0]),
            np.append(Z2d_traj[:, 1], Z2d_traj[0, 1]),
            color="#2B2B2B", lw=1.0, alpha=0.75, zorder=4)

    # 3. Intermediate Trajectory Nodes
    ax.scatter(Z2d_traj[:, 0], Z2d_traj[:, 1], c="#4A4A4A",
               s=14, zorder=5, edgecolors="k", linewidths=0.2)

    # 4. Aesthetic Markers for Start (Emerald) and End (Rose Coral)
    c_start = "#10B981"  # Emerald Teal
    c_end   = "#F43F5E"  # Rose Coral

    ax.scatter(Z2d_traj[0, 0], Z2d_traj[0, 1], c=c_start, edgecolors="black",
               linewidths=0.8, s=60, zorder=7, label=r"Start ($t=0$)")
    ax.scatter(Z2d_traj[-1, 0], Z2d_traj[-1, 1], c=c_end, edgecolors="black",
               linewidths=0.8, s=60, zorder=7, label=r"End ($t=2\pi$)")

    # Subplot Formatting
    ax.set_title(r"(a) Trajectory Tracing ($0 \to 2\pi$)", fontsize=10)
    ax.set_xlabel("t-SNE Dim 1")
    ax.set_ylabel("t-SNE Dim 2")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)
    ax.axis("equal")
    ax.grid(True, linestyle=":", alpha=0.35)


def run_scenario_additivity(Z_bg: torch.Tensor, poses_w2c: np.ndarray, knn: KNeighborsRegressor, 
                            ax: plt.Axes, fig: plt.Figure, Z2d_bg: np.ndarray, 
                            k_neighbors: int) -> plt.cm.ScalarMappable:
    """
    Scenario 3: Latent Additivity projected via kNN.
    Returns the background ScalarMappable for the shared azimuth colorbar.
    """
    print("  [Scenario 3] Computing Latent Additivity...")
    idx_a = 1
    dists = torch.norm(Z_bg - Z_bg[idx_a], dim=-1)
    dists[idx_a] = float("inf")
    # take the most frequent 5 nearest neighbors
    idx_b = torch.topk(dists, k=5, largest=False).indices[1]

    delta_z = Z_bg[idx_b] - Z_bg[idx_a]
    top_k_indices = torch.topk(dists, k=k_neighbors, largest=False).indices

    z_starts = Z_bg[top_k_indices]
    z_exp = z_starts + delta_z.unsqueeze(0)

    p2d_starts = knn.predict(z_starts.numpy())
    p2d_exp    = knn.predict(z_exp.numpy())
    p2d_a      = knn.predict(Z_bg[idx_a:idx_a+1].numpy())[0]
    p2d_b      = knn.predict(Z_bg[idx_b:idx_b+1].numpy())[0]

    az, _, _ = pose_labels(poses_w2c)

    # 1. Background Manifold Scatter
    sc = ax.scatter(Z2d_bg[:, 0], Z2d_bg[:, 1], c=az, cmap="hsv",
                    s=10, alpha=0.30, linewidths=0)

    # 2. Transferred Local Vectors (Crimson)
    for i in range(k_neighbors):
        ax.annotate("", xy=(p2d_exp[i, 0], p2d_exp[i, 1]),
                    xytext=(p2d_starts[i, 0], p2d_starts[i, 1]),
                    arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2, alpha=0.85))
        ax.scatter(p2d_starts[i, 0], p2d_starts[i, 1], c="black", s=14, zorder=6)
        ax.scatter(p2d_exp[i, 0],    p2d_exp[i, 1],    c="crimson", s=14, zorder=6)

    # 3. Source Generator Pair (Royal Blue)
    ax.annotate("", xy=(p2d_b[0], p2d_b[1]), xytext=(p2d_a[0], p2d_a[1]),
                arrowprops=dict(arrowstyle="->", color="royalblue", lw=2.2, zorder=7))
    
    ax.scatter(p2d_a[0], p2d_a[1], c="black", edgecolors="royalblue", 
               linewidths=1.5, s=48, zorder=8, label=r"Source $\mathbf{z}_A$")
    ax.scatter(p2d_b[0], p2d_b[1], c="royalblue", edgecolors="black", 
               linewidths=0.4, s=48, zorder=8, label=r"Source $\mathbf{z}_B$")

    # 4. Formula Box Annotation
    formula_text = r"$\Delta \mathbf{z} = \mathbf{z}_B - \mathbf{z}_A$" + "\n" + r"$\mathbf{z}_{\mathrm{exp}} = \mathbf{z}_{\mathrm{start}} + \Delta \mathbf{z}$"
    ax.text(
        0.03, 0.97, formula_text, 
        transform=ax.transAxes, 
        fontsize=8, 
        linespacing=1.1,                 # Controls spacing between lines cleanly
        verticalalignment='top',
        horizontalalignment='left',
        bbox=dict(
            boxstyle="round,pad=0.2",   # Tightens internal padding around text
            facecolor="white", 
            edgecolor="lightgray", 
            alpha=0.9
        )
    )


    # Subplot Titles & Formatting
    ax.set_title(r"(b) Latent Additivity", fontsize=10)
    ax.set_xlabel("t-SNE Dim 1")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95, handletextpad=0.2)
    ax.axis("equal")
    ax.grid(True, linestyle=":", alpha=0.35)

    return sc


def create_eccv_combined_pdf(pose_encoder, poses_w2c: np.ndarray, device: str, 
                             out_dir: str, n_traj: int, k_neighbors: int, label: str, seed: int) -> None:
    """
    Orchestrates Scenario 1, Scenario 2, and Scenario 3 to produce 
    a publication-ready ECCV multi-panel figure.
    """
    print(f"\n[ECCV Figure] Generating combined PDF figure [{label}]...")

    # Scenario 1: Background Manifold & kNN Model
    Z_bg, Z2d_bg, knn = run_scenario_icosphere_poses(pose_encoder, poses_w2c, device, seed=seed)

    # Setup 1x2 Subplots with Shared Y-Axis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=300, sharey=True)

    # Scenario 2: Trajectory Tracing
    run_scenario_trajectory(pose_encoder, poses_w2c, knn, device, ax1, fig, Z2d_bg, n_traj)

    # Scenario 3: Latent Additivity
    sc_azimuth = run_scenario_additivity(Z_bg, poses_w2c, knn, ax2, fig, Z2d_bg, k_neighbors)

    # Single Shared Vertical Colorbar on Far Right
    cbar_right = fig.colorbar(sc_azimuth, ax=[ax1, ax2], fraction=0.022, pad=0.03)
    cbar_right.set_label("Azimuth (rad)", fontsize=8.5)
    cbar_right.ax.tick_params(labelsize=8)

    # Save PDF & PNG
    pdf_path = os.path.join(out_dir, f"latent_space_{label}.pdf")
    png_path = os.path.join(out_dir, f"latent_space_{label}.png")
    
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"  [SUCCESS] Saved Vector PDF Figure: {pdf_path}")
    print(f"  [SUCCESS] Saved Preview PNG Figure: {png_path}")


def parse_args():
    p = argparse.ArgumentParser(description="SE(3) latent space evaluation for ECCV paper")
    p.add_argument("--ckpt", required=True, help="Path to PosePipelineLightning .ckpt")
    p.add_argument("--n-subdiv", type=int, default=2,
                   help="Icosphere subdivision level (0->12, 1->42, 2->162 viewpoints)")
    p.add_argument("--radius", type=float, default=1.2,
                   help="Camera sphere radius in metres")
    p.add_argument("--out-dir", default="results/latent_eval")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-traj", type=int, default=120)
    p.add_argument("--k-neighbors", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_model(ckpt: str, device: str):
    print(f"Loading checkpoint: {ckpt}")
    model = PosePipeline.from_pretrained(ckpt, device=device)
    model.eval()
    if not getattr(model, "pnp_transformer", None):
        raise RuntimeError("Checkpoint does not contain a PnPTransformer.")
    pose_encoder = model.pnp_transformer.pose_encoder.eval().to(device)
    pnp_decoder = model.pnp_transformer.pose_decoder.eval().to(device)
    return pose_encoder, pnp_decoder


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    pose_encoder, pnp_decoder = load_model(args.ckpt, args.device)

    print(f"\nBuilding icosphere (n_subdiv={args.n_subdiv}, radius={args.radius}m) ...")
    poses_global = build_icosphere_poses(args.n_subdiv, args.radius, upper_hemi_only=True)
    
    # Sort by elevation descending
    _, el, _ = pose_labels(poses_global)
    sort_idx = np.argsort(-el)
    poses_global = poses_global[sort_idx]
    
    T_fixed = torch.from_numpy(poses_global[0]).float()
    T_fixed_inv = torch.from_numpy(invert_transform_matrix(T_fixed.numpy())).float()
    T_global_t  = torch.from_numpy(poses_global).float()
    
    poses_relative = torch.bmm(
        T_global_t, T_fixed_inv.unsqueeze(0).expand(len(poses_global), -1, -1)
    ).numpy()

    modes = []

    for label, poses in modes:
        create_eccv_combined_pdf(
            pose_encoder, poses, args.device, args.out_dir, 
            n_traj=args.n_traj, k_neighbors=args.k_neighbors, label=label, seed=args.seed
        )

    print(f"\nAll publication outputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()