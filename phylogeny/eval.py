"""IPT root identification + edge reconstruction on held-out LFW chains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from phylogeny.basis.transforms import (
    chebyshev_values,
    fit_separable_poly,
    legendre_values,
    make_chain,
    to_gray_array,
)
from phylogeny.data.lfw_sets import list_subjects, load_image, resolve_lfw
from phylogeny.ipt.tree import (
    build_score_matrix,
    edge_accuracy,
    rank_hit,
    reconstruct_arborescence,
    reconstruct_edges,
    root_candidates,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def pairwise_alphas_and_residuals(
    grays: List[np.ndarray], family: str, order: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise polynomial α, reconstruction MSE D[i,j] (j→i), and sharpness hf."""
    n = len(grays)
    d = order
    alphas = np.zeros((n, n, d), dtype=np.float64)
    residuals = np.zeros((n, n), dtype=np.float64)
    values = chebyshev_values if family == "chebyshev" else legendre_values
    hf = np.zeros(n, dtype=np.float64)
    for i, g in enumerate(grays):
        gx = np.abs(np.diff(g, axis=1)).mean()
        gy = np.abs(np.diff(g, axis=0)).mean()
        hf[i] = float(gx + gy)
    for i in range(n):
        yi = grays[i].ravel()
        for j in range(n):
            if i == j:
                continue
            a = fit_separable_poly(grays[j], grays[i], family=family, order=order)
            alphas[i, j] = a
            xj = 2.0 * grays[j].ravel() - 1.0
            pred = values(xj, order).T @ a
            residuals[i, j] = float(np.mean((yi - pred) ** 2))
    return alphas, residuals, hf


def pairwise_alphas(grays: List[np.ndarray], family: str, order: int) -> np.ndarray:
    alphas, _, _ = pairwise_alphas_and_residuals(grays, family, order)
    return alphas


def evaluate(cfg: dict) -> Dict:
    root = resolve_lfw(cfg)
    seed = int(cfg["train"].get("seed", 42)) + 7
    rng = np.random.RandomState(seed)
    subjects = list_subjects(root, min_images=int(cfg["data"].get("min_images", 5)))
    all_names = sorted(subjects.keys())
    start = int(cfg["eval"].get("subject_offset", 0))
    n_eval = int(cfg["eval"].get("n_sets", 40))
    names = all_names[start : start + n_eval]
    if len(names) < n_eval:
        # wrap / take from end if offset past end
        names = all_names[-n_eval:]

    blob = np.load(Path(cfg["paths"]["checkpoint_dir"]) / "densities.npz", allow_pickle=True)
    pf = blob["pf"]
    pb = blob["pb"]
    family = str(blob["family"]) if "family" in blob else cfg["model"].get("basis", "chebyshev")
    order = int(blob["order"]) if "order" in blob else int(cfg["model"].get("order", 6))
    gray_size = int(cfg["model"].get("gray_size", 64))
    chain_len = int(cfg["eval"].get("chain_length", 4))
    bandwidth = float(cfg["eval"].get("bandwidth", 0.05))

    rank1 = rank2 = rank3 = 0
    edge_accs = []
    n_sets = 0
    details = []

    for name in tqdm(names, desc="ipt-eval"):
        paths = subjects[name]
        root_img = load_image(paths[int(rng.randint(0, len(paths)))])
        chain = make_chain(root_img, chain_len, rng)
        # shuffle presentation order (root at unknown index)
        order_idx = list(range(chain_len))
        rng.shuffle(order_idx)
        true_root_pos = order_idx.index(0)  # where original root landed
        imgs = [chain[i][0] for i in order_idx]
        grays = [to_gray_array(im, gray_size) for im in imgs]
        alphas, residuals, hf = pairwise_alphas_and_residuals(grays, family, order)
        S_parzen = build_score_matrix(alphas, alphas, pf, pb, bandwidth=bandwidth)
        # Combine Parzen likelihood ratio with asymmetric mapping residual and spatial sharpness
        res_scale = float(np.median(residuals[residuals > 0])) + 1e-8 if np.any(residuals > 0) else 1.0
        pix_mse = np.zeros_like(residuals)
        for i in range(chain_len):
            for j in range(chain_len):
                if i != j:
                    pix_mse[i, j] = float(np.mean((grays[i] - grays[j]) ** 2))
        pix_scale = float(np.median(pix_mse[pix_mse > 0])) + 1e-8 if np.any(pix_mse > 0) else 1.0
        hf_scale = float(np.std(hf)) + 1e-8
        S_comb = np.zeros_like(S_parzen)
        cost = np.zeros_like(residuals)
        for i in range(chain_len):
            for j in range(chain_len):
                if i == j:
                    continue
                asym_res = (residuals[j, i] - residuals[i, j]) / res_scale
                asym_hf = (hf[j] - hf[i]) / hf_scale
                # S[i,j] > 0 means j is ancestor of i
                S_comb[i, j] = float(np.tanh(S_parzen[i, j] / 2.0) + 1.5 * np.tanh(asym_res) + 1.5 * np.tanh(asym_hf))
                # Directed edge cost for Optimum Branching: mapping MSE + pixel closeness + forward direction
                dir_pen = 0.0 if S_comb[i, j] > 0 else 2.5 * abs(S_comb[i, j])
                cost[i, j] = float(0.5 * (residuals[i, j] / res_scale) + 0.7 * (pix_mse[i, j] / pix_scale) + dir_pen)
        cands = root_candidates(S_comb, top_k=3)
        if rank_hit(cands, true_root_pos, 1):
            rank1 += 1
        if rank_hit(cands, true_root_pos, 2):
            rank2 += 1
        if rank_hit(cands, true_root_pos, 3):
            rank3 += 1
        # GT edges in shuffled index space: consecutive in original chain
        # original: 0→1→2→... ; mapped via order_idx
        pos_of = {orig: pos for pos, orig in enumerate(order_idx)}
        gt_edges = [(pos_of[i], pos_of[i + 1]) for i in range(chain_len - 1)]
        pred_tree = reconstruct_arborescence(cost, root=cands[0])
        ea = edge_accuracy(pred_tree, gt_edges)
        edge_accs.append(ea)
        n_sets += 1
        details.append(
            {
                "subject": name,
                "true_root": true_root_pos,
                "candidates": cands,
                "edge_acc": ea,
            }
        )

    results = {
        "n_sets": n_sets,
        "chain_length": chain_len,
        "basis": family,
        "rank1": rank1 / max(n_sets, 1),
        "rank2": rank2 / max(n_sets, 1),
        "rank3": rank3 / max(n_sets, 1),
        "ipt_edge_accuracy": float(np.nanmean(edge_accs)) if edge_accs else 0.0,
        "details": details[:20],
    }
    print(
        f"[ipt] n={n_sets} R1={results['rank1']:.3f} R2={results['rank2']:.3f} "
        f"R3={results['rank3']:.3f} edge={results['ipt_edge_accuracy']:.3f}"
    )
    log_dir = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    out = log_dir / "eval.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"Wrote {out}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    evaluate(load_config(args.config))


if __name__ == "__main__":
    main()
