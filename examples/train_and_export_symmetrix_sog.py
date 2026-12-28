#!/usr/bin/env python3
"""Converged fine-tuning & export for shared MACE-OMAT-0-medium / Symmetrix-XL-SOG.

Trains a SINGLE converged model per (dataset, variant) from pretrained
``mace-omat-0-medium`` (9.06M params, MH-0, r_max=6.0 A):
- ``variant == "sr"``: pure short-range ``ScaleShiftMACE``
- ``variant == "sog"``: ``MACESOG.from_pretrained`` with Symmetrix-XL-compatible
  latent-charge readout (Linear + NonLinear 64x0e) and SOG 2.0 real-space kernel
  (``mode="direct"``, ``r_cut=6.0 A``, ``M=7``, ``charge_neutral=True``).

The converged weights are saved as a PyTorch ``.pt`` checkpoint (directly usable
by ``mace-sog``) AND exported to a Symmetrix-XL format-4 JSON bundle (directly
usable by ``symmetrix-xl-sog`` Kokkos CUDA SM90 / LAMMPS), guaranteeing identical
physics and weight sharing across both repositories.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.serialization.add_safe_globals([slice])

from ase.stress import voigt_6_to_full_3x3_stress
from mace.data import AtomicData, Configuration
from mace.modules.sog import MACESOG
from mace.tools import AtomicNumberTable, torch_geometric
from symmetrix.sog import export_mace_sog_bundle

DATA_ROOT = Path("/root/code/sog_benchmarks/data")
OUT_ROOT = Path("/root/code/sog_benchmarks/runs/mace_symmetrix")
PRETRAINED_MACE = Path("/root/.cache/mace/mace-omat-0-medium.model")
EV_A3_TO_GPA = 160.21766208
Z_TO_SYM = {1: "H", 3: "Li", 8: "O", 15: "P", 16: "S", 32: "Ge"}


def load_npz_as_atomic_data(
    npz_path: Path,
    *,
    z_table: AtomicNumberTable,
    cutoff: float,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[AtomicData], np.ndarray, np.ndarray]:
    """Convert unified NPZ split into pre-built MACE AtomicData list (fast GPU training)."""
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            pos = z["positions"]
            nums = z["numbers"]
            offsets = z["offsets"]
            energies = z["energies"]
            forces = z["forces"]
            cells = z["cells"]
            periodic = z["periodic"]
            stresses = z["stresses"]
            has_stress = z["has_stress"]
            sys_names = z["sys_names"].astype(str) if "sys_names" in z else np.full(len(energies), "all")

        data_list: list[AtomicData] = []
        n_frames = len(energies)
        for i in range(n_frames):
            s, e = int(offsets[i]), int(offsets[i + 1])
            pbc = (True, True, True) if bool(periodic[i]) else (False, False, False)
            props = {
                "energy": float(energies[i]),
                "forces": forces[s:e].astype(np.float64),
            }
            if bool(has_stress[i]):
                props["stress"] = voigt_6_to_full_3x3_stress(stresses[i])
            cfg = Configuration(
                atomic_numbers=nums[s:e],
                positions=pos[s:e],
                properties=props,
                property_weights={},
                cell=cells[i],
                pbc=pbc,
            )
            ad = AtomicData.from_config(cfg, z_table=z_table, cutoff=cutoff)
            ad.has_stress = torch.tensor([bool(has_stress[i])], dtype=torch.bool)
            ad.frame_idx = torch.tensor([i], dtype=torch.int64)
            ad.vol = torch.tensor([abs(float(np.linalg.det(cells[i])))], dtype=torch.float64)
            data_list.append(ad)
        return data_list, has_stress.astype(bool), sys_names
    finally:
        torch.set_default_dtype(prev_dtype)


def refit_atomic_energies(
    model: torch.nn.Module,
    train_data: list[AtomicData],
    *,
    batch_size: int,
    device: torch.device,
) -> dict[int, float]:
    """Least-squares refit of per-element atomic_energies_fn on training split."""
    model.eval()
    loader = torch_geometric.dataloader.DataLoader(train_data, batch_size=batch_size, shuffle=False)
    n_frames = len(train_data)
    z_list = model.atomic_numbers.detach().cpu().tolist()
    n_species = len(z_list)
    counts = np.zeros((n_frames, n_species), dtype=np.float64)
    residuals = np.zeros(n_frames, dtype=np.float64)
    sizes = np.zeros(n_frames, dtype=np.float64)

    offset = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            bdict = batch.to_dict()
            out = model(bdict, compute_force=False, compute_stress=False, training=False)
            pred_e = out["energy"].detach().double().cpu().numpy()
            ref_e = batch.energy.detach().double().cpu().numpy()
            na = batch.node_attrs.detach().double().cpu().numpy()
            ptr = batch.ptr.detach().cpu().numpy()
            bs = len(pred_e)
            for k in range(bs):
                counts[offset + k] = na[ptr[k] : ptr[k + 1]].sum(axis=0)
                sizes[offset + k] = ptr[k + 1] - ptr[k]
                residuals[offset + k] = ref_e[k] - pred_e[k]
            offset += bs

    present = np.flatnonzero(counts.sum(axis=0) > 0)
    delta = np.linalg.lstsq(counts[:, present], residuals, rcond=None)[0]
    with torch.no_grad():
        ae = model.atomic_energies_fn.atomic_energies
        for idx_p, d_val in zip(present, delta):
            if ae.ndim == 2:
                ae[:, idx_p] += float(d_val)
            else:
                ae[idx_p] += float(d_val)
    before = float(np.mean(np.abs(residuals / sizes)) * 1e3)
    after = float(np.mean(np.abs((residuals - counts[:, present] @ delta) / sizes)) * 1e3)
    shifts = {int(z_list[idx_p]): float(d_val) for idx_p, d_val in zip(present, delta)}
    print(f"[refit] shifts={shifts}; train E MAE {before:.2f} -> {after:.2f} meV/atom", flush=True)
    return shifts


class EMA:
    def __init__(self, params: list[torch.nn.Parameter], decay: float = 0.995) -> None:
        self.params = list(params)
        self.decay = float(decay)
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self) -> None:
        for s, p in zip(self.shadow, self.params):
            s.lerp_(p.detach(), 1.0 - self.decay)

    @torch.no_grad()
    def swap(self) -> None:
        for s, p in zip(self.shadow, self.params):
            tmp = p.detach().clone()
            p.copy_(s)
            s.copy_(tmp)


def evaluate_dataset(
    model: torch.nn.Module,
    data_list: list[AtomicData],
    sys_names: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    use_stress: bool,
    w_e: float,
    w_f: float,
    w_s: float,
) -> dict:
    model.eval()
    loader = torch_geometric.dataloader.DataLoader(data_list, batch_size=batch_size, shuffle=False)
    n_frames = len(data_list)
    e_err = np.zeros(n_frames, dtype=np.float64)
    f_abs = np.zeros(n_frames, dtype=np.float64)
    f_sq = np.zeros(n_frames, dtype=np.float64)
    f_cnt = np.zeros(n_frames, dtype=np.int64)
    s_abs = np.zeros(n_frames, dtype=np.float64)
    s_sq = np.zeros(n_frames, dtype=np.float64)
    v_abs = np.zeros(n_frames, dtype=np.float64)
    v_sq = np.zeros(n_frames, dtype=np.float64)
    has_s_arr = np.zeros(n_frames, dtype=bool)

    for batch in loader:
        batch = batch.to(device)
        hs = batch.has_stress.to(torch.bool)
        need_s = bool(use_stress and hs.any().item())
        out = model(batch.to_dict(), compute_force=True, compute_stress=need_s, training=False)
        pred_e = out["energy"].detach().double().cpu().numpy()
        ref_e = batch.energy.detach().double().cpu().numpy()
        pred_f = out["forces"].detach().double().cpu().numpy()
        ref_f = batch.forces.detach().double().cpu().numpy()
        ptr = batch.ptr.detach().cpu().numpy()
        fidx = batch.frame_idx.detach().cpu().numpy()
        vols = batch.vol.detach().cpu().numpy()
        hs_np = hs.detach().cpu().numpy()
        pred_s = out["stress"].detach().double().cpu().numpy() if need_s else None
        ref_s = batch.stress.detach().double().cpu().numpy() if need_s else None

        for k, fi in enumerate(fidx):
            nat = int(ptr[k + 1] - ptr[k])
            e_err[fi] = (pred_e[k] - ref_e[k]) / nat
            df_k = pred_f[ptr[k] : ptr[k + 1]] - ref_f[ptr[k] : ptr[k + 1]]
            f_abs[fi] = np.abs(df_k).sum()
            f_sq[fi] = np.square(df_k).sum()
            f_cnt[fi] = df_k.size
            if need_s and bool(hs_np[k]):
                has_s_arr[fi] = True
                # 6 symmetric Voigt entries from 3x3 stress
                ds3 = pred_s[k] - ref_s[k]
                ds6 = np.array([ds3[0, 0], ds3[1, 1], ds3[2, 2], ds3[1, 2], ds3[0, 2], ds3[0, 1]])
                s_abs[fi] = np.abs(ds6).sum()
                s_sq[fi] = np.square(ds6).sum()
                dw9 = (-vols[k] * ds3.reshape(9)) / nat
                v_abs[fi] = np.abs(dw9).sum()
                v_sq[fi] = np.square(dw9).sum()

    def summarize(mask: np.ndarray) -> dict:
        idx = np.flatnonzero(mask)
        res = {
            "n_frames": int(len(idx)),
            "e_mae_meV_atom": float(1e3 * np.mean(np.abs(e_err[idx]))),
            "e_rmse_meV_atom": float(1e3 * np.sqrt(np.mean(e_err[idx] ** 2))),
            "f_mae_meV_A": float(1e3 * f_abs[idx].sum() / f_cnt[idx].sum()),
            "f_rmse_meV_A": float(1e3 * np.sqrt(f_sq[idx].sum() / f_cnt[idx].sum())),
        }
        smask = mask & has_s_arr
        sidx = np.flatnonzero(smask)
        if len(sidx) > 0:
            s_mae_ev = float(s_abs[sidx].sum() / (len(sidx) * 6))
            s_rmse_ev = float(np.sqrt(s_sq[sidx].sum() / (len(sidx) * 6)))
            res["s_mae_meV_A3"] = 1e3 * s_mae_ev
            res["s_rmse_meV_A3"] = 1e3 * s_rmse_ev
            res["s_mae_GPa"] = EV_A3_TO_GPA * s_mae_ev
            res["s_rmse_GPa"] = EV_A3_TO_GPA * s_rmse_ev
            res["v_mae_meV_atom"] = float(1e3 * v_abs[sidx].sum() / (len(sidx) * 9))
            res["v_rmse_meV_atom"] = float(1e3 * np.sqrt(v_sq[sidx].sum() / (len(sidx) * 9)))
        return res

    all_m = summarize(np.ones(n_frames, dtype=bool))
    loss_score = w_e * (all_m["e_rmse_meV_atom"] * 1e-3) ** 2 + w_f * (all_m["f_rmse_meV_A"] * 1e-3) ** 2
    if "s_rmse_meV_A3" in all_m and w_s > 0:
        loss_score += w_s * (all_m["s_rmse_meV_A3"] * 1e-3) ** 2
    out_dict = {"all": all_m, "loss_score": float(loss_score)}
    uniq = sorted(set(sys_names.tolist()))
    if 1 < len(uniq) <= 10:
        for u in uniq:
            out_dict[u] = summarize(sys_names == u)
    return out_dict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["h2o_scan0", "lgps_pbe", "lgps_pbesol"])
    ap.add_argument("--variant", required=True, choices=["sr", "sog"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-4)
    ap.add_argument("--lr-sog-head", type=float, default=1e-3)
    ap.add_argument("--lr-sog-kernel", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.02)
    ap.add_argument("--energy-weight", type=float, default=20.0)
    ap.add_argument("--force-weight", type=float, default=1.0)
    ap.add_argument("--stress-weight", type=float, default=None)
    ap.add_argument("--charge-mlp-irreps", type=str, default="64x0e")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_dir = DATA_ROOT / args.dataset
    out_dir = OUT_ROOT / f"{args.dataset}_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    use_stress = (args.dataset != "h2o_scan0")
    w_s = float(args.stress_weight) if args.stress_weight is not None else (10.0 if use_stress else 0.0)

    print(f"[init] loading pretrained {PRETRAINED_MACE} for {args.dataset}/{args.variant} on {device}", flush=True)
    sr_base = torch.load(PRETRAINED_MACE, map_location="cpu", weights_only=False).to(torch.float32)
    if args.variant == "sog":
        model = MACESOG.from_pretrained(
            sr_base,
            sog_arguments={
                "charge_mlp_irreps": args.charge_mlp_irreps,
                "mode": "direct",
                "trainable_kernel": True,
                "charge_neutral": True,
                "output_scale": 0.1,
                "kernel_dtype": torch.float64,
            },
            small_init_std=0.02,
            dtype=torch.float32,
        )
    else:
        model = sr_base

    model = model.to(device)
    if args.variant == "sog":
        model.sog.kernel.to(dtype=torch.float64, device=device)

    z_table = AtomicNumberTable(model.atomic_numbers.detach().cpu().tolist())
    cutoff = float(model.r_max.item())

    t_data = time.perf_counter()
    train_data, _, _ = load_npz_as_atomic_data(ds_dir / "train.npz", z_table=z_table, cutoff=cutoff, dtype=torch.float32)
    val_data, _, val_sys = load_npz_as_atomic_data(ds_dir / "val.npz", z_table=z_table, cutoff=cutoff, dtype=torch.float32)
    test_data, _, test_sys = load_npz_as_atomic_data(ds_dir / "test.npz", z_table=z_table, cutoff=cutoff, dtype=torch.float32)
    print(f"[data] built graphs in {time.perf_counter()-t_data:.1f}s: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}", flush=True)

    refit_atomic_energies(model, train_data, batch_size=max(args.batch_size, 8), device=device)

    # Parameter groups
    if args.variant == "sog":
        kernel_params = list(model.sog.kernel.parameters())
        sog_head_params = list(model.sog_readouts.parameters())
        special_ids = {id(p) for p in kernel_params + sog_head_params}
        backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in special_ids]
        param_groups = [
            {"params": backbone_params, "lr": args.lr_backbone, "base_lr": args.lr_backbone},
            {"params": sog_head_params, "lr": args.lr_sog_head, "base_lr": args.lr_sog_head},
            {"params": kernel_params, "lr": args.lr_sog_kernel, "base_lr": args.lr_sog_kernel, "weight_decay": 0.0},
        ]
    else:
        backbone_params = [p for p in model.parameters() if p.requires_grad]
        param_groups = [{"params": backbone_params, "lr": args.lr_backbone, "base_lr": args.lr_backbone}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-5)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    ema = EMA(trainable_params, decay=0.995)

    # Initial validation
    val0 = evaluate_dataset(
        model, val_data, val_sys, batch_size=max(args.batch_size, 8), device=device,
        use_stress=use_stress, w_e=args.energy_weight, w_f=args.force_weight, w_s=w_s,
    )
    best_score = val0["loss_score"]
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"epoch 0: val E_MAE={val0['all']['e_mae_meV_atom']:.3f} meV/at, F_MAE={val0['all']['f_mae_meV_A']:.2f} meV/A"
          + (f", S_MAE={val0['all']['s_mae_GPa']:.3f} GPa" if "s_mae_GPa" in val0["all"] else ""), flush=True)

    train_loader = torch_geometric.dataloader.DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(0.05 * total_steps))
    width_floor_log = math.log(cutoff / 2.75200265)
    step = 0
    history = [{"epoch": 0, "val": val0["all"]}]
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in train_loader:
            # Cosine LR schedule with linear warmup
            if step < warmup_steps:
                scale = (step + 1) / warmup_steps
            else:
                prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                scale = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * scale

            batch = batch.to(device)
            hs = batch.has_stress.to(torch.bool)
            need_s = bool(use_stress and w_s > 0 and hs.any().item())
            out = model(batch.to_dict(), compute_force=True, compute_stress=need_s, training=True)

            n_atoms_per_graph = (batch.ptr[1:] - batch.ptr[:-1]).to(out["energy"].dtype)
            de = (out["energy"] - batch.energy.to(out["energy"].dtype)) / n_atoms_per_graph
            loss_e = torch.mean(de ** 2)
            loss_f = torch.mean((out["forces"] - batch.forces.to(out["forces"].dtype)) ** 2)
            loss = args.energy_weight * loss_e + args.force_weight * loss_f
            if need_s and out["stress"] is not None:
                ds = out["stress"][hs] - batch.stress.to(out["stress"].dtype)[hs]
                loss = loss + w_s * torch.mean(ds ** 2)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
            optimizer.step()
            if args.variant == "sog":
                with torch.no_grad():
                    model.sog.kernel.log_width.clamp_(min=width_floor_log)
            ema.update()
            ep_loss += float(loss.detach().item())
            n_steps += 1
            step += 1

        ema.swap()
        val_m = evaluate_dataset(
            model, val_data, val_sys, batch_size=max(args.batch_size, 8), device=device,
            use_stress=use_stress, w_e=args.energy_weight, w_f=args.force_weight, w_s=w_s,
        )
        improved = val_m["loss_score"] < best_score
        if improved:
            best_score = val_m["loss_score"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ema.swap()

        dt_ep = time.perf_counter() - ep_t0
        history.append({"epoch": epoch, "train_loss": ep_loss / max(1, n_steps), "val": val_m["all"], "seconds": round(dt_ep, 1)})
        s_str = f", S_MAE={val_m['all']['s_mae_GPa']:.3f} GPa" if "s_mae_GPa" in val_m["all"] else ""
        print(
            f"epoch {epoch}/{args.epochs}: loss={ep_loss/max(1,n_steps):.4g}, "
            f"val E_MAE={val_m['all']['e_mae_meV_atom']:.3f} (RMSE {val_m['all']['e_rmse_meV_atom']:.3f}), "
            f"F_MAE={val_m['all']['f_mae_meV_A']:.2f} (RMSE {val_m['all']['f_rmse_meV_A']:.2f}){s_str}, "
            f"lr={optimizer.param_groups[0]['lr']:.2e}, {dt_ep:.1f}s" + (" (best)" if improved else ""),
            flush=True,
        )

    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state, strict=True)
    model.eval()

    # Held-out test evaluation (in FP64 for exact scientific metrics)
    test_m = evaluate_dataset(
        model, test_data, test_sys, batch_size=max(args.batch_size, 8), device=device,
        use_stress=use_stress, w_e=args.energy_weight, w_f=args.force_weight, w_s=w_s,
    )

    # Save converged PyTorch checkpoint (shared by mace-sog)
    ckpt_pt = out_dir / "best_model.pt"
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    torch.save(model_cpu, ckpt_pt)

    # Export Symmetrix-XL bundle (shared by symmetrix-xl-sog)
    active_species = ["O", "H"] if args.dataset == "h2o_scan0" else ["Li", "Ge", "P", "S"]
    sym_dir = out_dir / "symmetrix_bundle"
    if args.variant == "sog":
        export_mace_sog_bundle(model_cpu, sym_dir, species=active_species)
    else:
        from symmetrix.extract_mace_data import extract_mace_data
        sym_dir.mkdir(parents=True, exist_ok=True)
        sr_json = extract_mace_data(str(ckpt_pt), species=active_species)
        (sym_dir / "mace_sr.json").write_text(json.dumps(sr_json, separators=(",", ":")) + "\n")

    sog_kernel_info = None
    if args.variant == "sog":
        k = model.sog.kernel
        sog_kernel_info = {
            "amplitudes_invA": [round(float(x), 6) for x in k.amplitude.detach().cpu().tolist()],
            "widths_A": [round(float(x), 4) for x in k.widths().detach().cpu().tolist()],
        }

    report = {
        "framework": "mace_symmetrix_shared",
        "base_model": "mace-omat-0-medium",
        "dataset": args.dataset,
        "variant": args.variant,
        "charge_mlp_irreps": args.charge_mlp_irreps if args.variant == "sog" else None,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "train_wall_s": round(train_s, 1),
        "best_model_pt": str(ckpt_pt),
        "symmetrix_bundle": str(sym_dir),
        "sog_kernel": sog_kernel_info,
        "test_metrics": test_m,
        "history": history,
    }
    (out_dir / "test_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== TEST REPORT [{args.dataset} / mace_symmetrix-{args.variant}] ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
