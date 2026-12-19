"""Exact K=2 brute-force global optimum (all C(196,2)=19,110 pairs) and Optimality Gap audit."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import PatchManager
from src.models import ModelEvaluator
from src.solvers import build_solver
from src.solvers.permutation_ops import hamming_distance, identity_permutation, validate_permutation


class ExactK2TableEvaluator:
    """Zero-GPU-overhead exact lookup evaluator backed by all 19,110 K=2 float32 margins."""

    def __init__(self, clean_margin: float, clean_fooled: bool, pair_margins: np.ndarray,
                 pair_fooled: np.ndarray, max_queries: int = 2000):
        self.num_patches = 196
        self.max_queries = max_queries
        self.movable_region = np.arange(196, dtype=np.int64)
        self.max_hamming_k = 2
        self.clean_margin = float(clean_margin)
        self.clean_correct = not bool(clean_fooled)
        self.clean_logits = True
        self.pair_margins = pair_margins  # (196, 196) symmetric float32
        self.pair_fooled = pair_fooled    # (196, 196) symmetric bool
        self.nfe_used = 0
        self.best_margin = self.clean_margin
        self.best_perm = identity_permutation(196)
        self.best_fooled = bool(clean_fooled)
        self.best_fooled_k = 0 if self.best_fooled else None
        self.best_fooled_perm = self.best_perm.copy() if self.best_fooled else None
        self.best_fooled_margin = self.clean_margin if self.best_fooled else None
        self.convergence_trace = [(0, self.clean_margin)]
        self.wall_time_sec = 0.0

    @property
    def remaining_queries(self) -> int:
        return self.max_queries - self.nfe_used

    def evaluate_clean(self):
        return {"clean_margin": self.clean_margin, "clean_correct": self.clean_correct}

    def evaluate(self, perms: np.ndarray):
        perms = np.asarray(perms, dtype=np.int64)
        if perms.ndim == 1:
            perms = perms[None, :]
        take = min(len(perms), self.remaining_queries)
        if take <= 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
        margins = np.empty(take, dtype=np.float32)
        fooled = np.empty(take, dtype=bool)
        arange = np.arange(196, dtype=np.int64)
        for idx in range(take):
            perm = perms[idx]
            validate_permutation(perm, 196, self.movable_region, 2)
            diff = np.flatnonzero(perm != arange)
            if len(diff) == 0:
                m, f = self.clean_margin, not self.clean_correct
            else:
                u, v = int(diff[0]), int(diff[1])
                m, f = float(self.pair_margins[u, v]), bool(self.pair_fooled[u, v])
            self.nfe_used += 1
            margins[idx], fooled[idx] = m, f
            if m > self.best_margin:
                self.best_margin, self.best_perm, self.best_fooled = m, perm.copy(), f
                self.convergence_trace.append((self.nfe_used, m))
            if f or m > 0:
                k = hamming_distance(perm)
                if self.best_fooled_k is None or k < self.best_fooled_k or (k == self.best_fooled_k and m > self.best_fooled_margin):
                    self.best_fooled_k, self.best_fooled_perm, self.best_fooled_margin = k, perm.copy(), m
        return margins, fooled


def enumerate_exact_k2(ev: ModelEvaluator, pm: PatchManager, img_path: str, label: int,
                       pairs: np.ndarray, all_perms_t: torch.Tensor, batch_size: int = 512):
    img = Image.open(img_path).convert("RGB")
    patches = pm.image_to_patches(img).to(ev.device)
    clean_img = pm.reconstruct_from_patches(patches, np.arange(196, dtype=np.int64))
    clean_logits = ev.get_logits(clean_img)
    clean_m, clean_f = ev.compute_cw_margin(clean_logits, label)

    m = ev.model
    margins_list, fooled_list = [], []
    with torch.inference_mode():
        base_tok = m.patch_embed(clean_img)[0]
        for s in range(0, len(pairs), batch_size):
            toks = base_tok[all_perms_t[s:s + batch_size]]
            x = m._pos_embed(toks)
            x = m.patch_drop(x)
            x = m.norm_pre(x)
            x = m.blocks(x)
            x = m.norm(x)
            logits = m.forward_head(x)
            bm, bf = ev.compute_cw_margin(logits, label)
            margins_list.append(bm)
            fooled_list.append(bf)
    all_m = np.concatenate(margins_list)
    all_f = np.concatenate(fooled_list)

    pair_margins = np.full((196, 196), float(clean_m[0]), dtype=np.float32)
    pair_fooled = np.full((196, 196), bool(clean_f[0]), dtype=bool)
    pair_margins[pairs[:, 0], pairs[:, 1]] = all_m
    pair_margins[pairs[:, 1], pairs[:, 0]] = all_m
    pair_fooled[pairs[:, 0], pairs[:, 1]] = all_f
    pair_fooled[pairs[:, 1], pairs[:, 0]] = all_f
    return float(clean_m[0]), bool(clean_f[0]), pair_margins, pair_fooled, all_m, all_f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out-file", required=True)
    args = parser.parse_args()

    ksweep_rows = {}
    for p in ["results/course_project/ksweep50_part1/records.jsonl",
              "results/course_project/ksweep50_part2/records.jsonl"]:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "completed" and r["K"] == 2 and r["problem"] == "A":
                ksweep_rows[(r["image_id"], r["solver"])] = r

    manifest = json.loads(Path("results/course_project/manifests/course_deit_tiny_clean_100.json").read_text())
    samples = manifest["samples"] if isinstance(manifest, dict) and "samples" in manifest else manifest
    k2_ids = {k[0] for k in ksweep_rows}
    selected = [s for s in samples if s["image_id"] in k2_ids]
    assert len(selected) == 50, f"Expected 50 ksweep images, got {len(selected)}"
    shard = selected[args.start:args.end]

    ev = ModelEvaluator("deit_tiny_patch16_224", pretrained=True, device="cuda:0", eval_batch_size=64)
    pm = PatchManager(transform=ev.transform, image_size=224, patch_size=16)

    pairs = np.array([(u, v) for u in range(196) for v in range(u + 1, 196)], dtype=np.int64)
    all_perms = np.tile(np.arange(196, dtype=np.int64), (len(pairs), 1))
    all_perms[np.arange(len(pairs)), pairs[:, 0]] = pairs[:, 1]
    all_perms[np.arange(len(pairs)), pairs[:, 1]] = pairs[:, 0]
    all_perms_t = torch.from_numpy(all_perms).to(ev.device)

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    t_start = time.perf_counter()

    for idx, sample in enumerate(shard, start=args.start):
        t0 = time.perf_counter()
        img_id = sample["image_id"]
        label = int(sample["true_label"])
        clean_m, clean_f, pair_m, pair_f, all_m, all_f = enumerate_exact_k2(
            ev, pm, sample["image_path"], label, pairs, all_perms_t, args.batch_size
        )
        best_idx = int(np.argmax(all_m))
        opt_margin = max(clean_m, float(all_m[best_idx]))
        opt_fooled = bool(clean_f or np.any(all_f))
        opt_pair = [int(pairs[best_idx, 0]), int(pairs[best_idx, 1])]
        num_fooling_pairs = int(np.sum(all_f))

        # Run all 6 solvers on the exact K=2 lookup table at Q=2000 (seed=42+idx) AND include exact ksweep records for SA/Memetic GA
        solver_metrics = {}
        for s_name in ("budgeted_random", "hill_climbing", "sa", "pmx_repair", "sparse_ga", "sparse_memetic_ga"):
            if (img_id, s_name) in ksweep_rows:
                rec = ksweep_rows[(img_id, s_name)]
                alg_m = float(rec["best_margin"])
                alg_f = bool(rec["fooled"])
                source = "ksweep50"
            else:
                te = ExactK2TableEvaluator(clean_m, clean_f, pair_m, pair_f, max_queries=2000)
                solver = build_solver(s_name)
                res = solver.solve(te, problem="A", rng=np.random.default_rng(42 + idx))
                alg_m = float(res.best_margin)
                alg_f = bool(res.fooled)
                source = "exact_table_sim"
            denom = opt_margin - clean_m
            ratio = 1.0 if denom <= 1e-8 else float(np.clip((alg_m - clean_m) / denom, 0.0, 1.0))
            solver_metrics[s_name] = {
                "best_margin": alg_m,
                "fooled": alg_f,
                "approx_ratio": ratio,
                "opt_gap": 1.0 - ratio,
                "abs_margin_gap": max(0.0, opt_margin - alg_m),
                "exact_hit": bool(abs(opt_margin - alg_m) <= 1e-4),
                "source": source,
            }

        row = {
            "index": idx,
            "image_id": img_id,
            "true_label": label,
            "clean_margin": clean_m,
            "opt_margin": opt_margin,
            "opt_fooled": opt_fooled,
            "opt_pair": opt_pair,
            "num_fooling_pairs": num_fooling_pairs,
            "enum_time_sec": time.perf_counter() - t0,
            "solvers": solver_metrics,
        }
        results.append(row)
        print(f"[{idx+1:2d}/50] {img_id}: clean={clean_m:+.3f}, OPT={opt_margin:+.3f} (fooled={opt_fooled}, {num_fooling_pairs} pairs), "
              f"SA_rho={solver_metrics['sa']['approx_ratio']:.3f}, GA_rho={solver_metrics['sparse_memetic_ga']['approx_ratio']:.3f} ({row['enum_time_sec']:.2f}s)", flush=True)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Finished shard [{args.start}:{args.end}] in {time.perf_counter() - t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
