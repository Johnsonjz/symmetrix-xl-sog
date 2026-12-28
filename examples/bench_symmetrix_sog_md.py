#!/usr/bin/env python3
"""Unified MD & freeze benchmark across all 4 model families (SR vs SOG 2.0):
  1. DPA-4C (deepmd-kit-sog AOTI .pt2 in LAMMPS Kokkos)
  2. HyFF mat-flash (FastEngine GPU CUDA Graph + LAMMPS NVE/NPT)
  3. MACE-OMAT-0-medium (PyTorch GPU CUDA Graph + LAMMPS NVE/NPT, shared weights)
  4. Symmetrix-XL-SOG (Kokkos SM90 FP32 staged + LAMMPS NVE/NPT, shared weights)

Systems benchmarked (dt = 0.5 fs for water, dt = 1.0 fs for LGPS):
  - H2O-SCAN0: 192 atoms (1x1x1) and 1,536 atoms (2x2x2)
  - LGPS-PBE:  400 atoms and 3,200 atoms (exact cells from /root/code/dp_train/lgps/md/cells/)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

torch.serialization.add_safe_globals([slice])

from ase import Atoms
from ase.io import read as ase_read

BENCH_ROOT = Path("/root/code/sog_benchmarks")
DATA_ROOT = BENCH_ROOT / "data"
LGPS_CELLS = Path("/root/code/dp_train/lgps/md/cells")
LMP_BIN = Path("/root/code/sog_h20/lmp_kokkos_install/bin/lmp")
DP_PLUGIN = Path("/root/code/sog_h20/dp_perf_install/lib/libdeepmd_lmp.so")


def load_h2o_atoms(supercell: tuple[int, int, int] = (1, 1, 1)) -> Atoms:
    with np.load(DATA_ROOT / "h2o_scan0" / "test.npz", allow_pickle=False) as z:
        s, e = int(z["offsets"][0]), int(z["offsets"][1])
        atoms = Atoms(
            numbers=z["numbers"][s:e],
            positions=z["positions"][s:e],
            cell=z["cells"][0],
            pbc=(True, True, True),
        )
    if supercell != (1, 1, 1):
        atoms = atoms.repeat(supercell)
    return atoms


def load_lgps_atoms(n_atoms: int = 400) -> Atoms:
    lmp_file = LGPS_CELLS / f"lgps_pbe_{n_atoms}.lmp"
    # Type map in lgps_pbe_*.lmp: 1=Li(3), 2=Ge(32), 3=P(15), 4=S(16)
    atoms = ase_read(str(lmp_file), format="lammps-data", style="charge", Z_of_type={1: 3, 2: 32, 3: 15, 4: 16})
    atoms.pbc = (True, True, True)
    return atoms


def write_lmp_data(atoms: Atoms, path: Path, type_order: list[int]) -> None:
    masses = {1: 1.008, 3: 6.941, 8: 15.9994, 15: 30.97376, 16: 32.065, 32: 72.63}
    z_to_t = {z: i + 1 for i, z in enumerate(type_order)}
    cell = atoms.cell.array
    lx, ly, lz = float(cell[0, 0]), float(cell[1, 1]), float(cell[2, 2])
    lines = [
        f"LAMMPS data ({len(atoms)} atoms)\n",
        f"{len(atoms)} atoms",
        f"{len(type_order)} atom types\n",
        f"0.0 {lx:.10f} xlo xhi",
        f"0.0 {ly:.10f} ylo yhi",
        f"0.0 {lz:.10f} zlo zhi\n",
        "Masses\n",
    ]
    for i, z in enumerate(type_order, 1):
        lines.append(f"{i} {masses[z]}")
    lines.append("\nAtoms # atomic\n")
    for idx, (z, pos) in enumerate(zip(atoms.numbers, atoms.positions), 1):
        lines.append(f"{idx} {z_to_t[int(z)]} {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}")
    path.write_text("\n".join(lines) + "\n")


def run_lammps_python_driver(
    atoms: Atoms,
    type_order: list[int],
    callback_fn,
    *,
    dt_ps: float,
    temp_K: float,
    n_warmup: int = 20,
    n_prod: int = 60,
    ensemble: str = "nve",
) -> dict:
    import lammps

    lammps.__version__ = 0
    with tempfile.TemporaryDirectory() as td:
        data_file = Path(td) / "init.lmp"
        write_lmp_data(atoms, data_file, type_order)
        lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"])
        try:
            lmp.commands_string(
                f"""
                units metal
                dimension 3
                boundary p p p
                atom_style atomic
                atom_modify map yes
                read_data {data_file}
                pair_style zero 6.0
                pair_coeff * *
                fix ext all external pf/callback 1 1
                fix_modify ext energy yes virial yes
                timestep {dt_ps}
                velocity all create {temp_K} 42 mom yes rot yes dist gaussian
                """
            )
            lmp.set_fix_external_callback("ext", callback_fn, lmp)
            if ensemble == "nve":
                lmp.command("fix int all nve")
            else:
                lmp.command(f"fix int all npt temp {temp_K} {temp_K} {100*dt_ps} iso 1.0 1.0 {1000*dt_ps}")

            # Warmup
            lmp.command(f"run {n_warmup} post no")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            etots, vols, temps = [], [], []
            t0 = time.perf_counter()
            step_chunk = 5
            for _ in range(n_prod // step_chunk):
                lmp.command(f"run {step_chunk} pre no post no")
                etots.append(float(lmp.get_thermo("etotal")))
                vols.append(float(lmp.get_thermo("vol")))
                temps.append(float(lmp.get_thermo("temp")))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_wall = time.perf_counter() - t0
            steps = (n_prod // step_chunk) * step_chunk
            ms_step = 1e3 * dt_wall / steps
            ns_day = (dt_ps * 1e-3) * (86400.0 / (dt_wall / steps))
            et_arr = np.asarray(etots, dtype=np.float64) / len(atoms)
            # Detrended energy fluctuation (meV/atom)
            x = np.arange(len(et_arr), dtype=np.float64)
            slope, intercept = np.polyfit(x, et_arr, 1) if len(et_arr) > 2 else (0.0, et_arr[0])
            resid_std = float(np.std(et_arr - (slope * x + intercept)) * 1e3)
            return {
                "ms_per_step": round(ms_step, 4),
                "ns_per_day": round(ns_day, 3),
                "dt_fs": round(dt_ps * 1e3, 2),
                "temp_mean_K": round(float(np.mean(temps)), 1),
                "etot_detrended_std_meV_atom": round(resid_std, 4),
                "vol_start_end_A3": [round(vols[0], 2), round(vols[-1], 2)],
                "finite": bool(np.isfinite(et_arr).all()),
            }
        finally:
            lmp.close()


def bench_hyff(dataset: str, variant: str) -> dict:
    import hyff
    from hyff.lammps_driver import HyFFLAMMPSDriver

    w_dir = BENCH_ROOT / "runs" / "hyff" / f"{dataset}_{variant}" / "best"
    if not (w_dir / "weights.safetensors").exists():
        raise FileNotFoundError(f"Missing converged HyFF weights at {w_dir}")

    if dataset == "h2o_scan0":
        cases = [("water_192", load_h2o_atoms((1, 1, 1)), [8, 1], 0.0005, 300.0),
                 ("water_1536", load_h2o_atoms((2, 2, 2)), [8, 1], 0.0005, 300.0)]
    else:
        cases = [("lgps_400", load_lgps_atoms(400), [3, 32, 15, 16], 0.001, 300.0),
                 ("lgps_3200", load_lgps_atoms(3200), [3, 32, 15, 16], 0.001, 300.0)]

    out = {"framework": "hyff", "dataset": dataset, "variant": variant, "weights": str(w_dir), "systems": {}}
    for name, atoms, type_order, dt_ps, temp_K in cases:
        # 1. GPU FastEngine CUDA Graph timing (NVE nostrain & NPT strain)
        eng_nve = hyff.create_engine(weights=str(w_dir), device="cuda", strain=False)
        eng_npt = hyff.create_engine(weights=str(w_dir), device="cuda", strain=True)
        pos = torch.as_tensor(atoms.positions, dtype=torch.float64, device="cuda")
        z = torch.as_tensor(atoms.numbers, dtype=torch.int64, device="cuda")
        cell = torch.as_tensor(atoms.cell.array, dtype=torch.float64, device="cuda")

        def time_engine(eng, n_warm=20, n_rep=100):
            for _ in range(n_warm):
                eng.step(pos, z, cell=cell)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_rep):
                eng.step(pos, z, cell=cell)
            torch.cuda.synchronize()
            ms = 1e3 * (time.perf_counter() - t0) / n_rep
            ns_d = (dt_ps * 1e-3) * (86400.0 / (ms * 1e-3))
            return {"ms_per_step": round(ms, 4), "ns_per_day": round(ns_d, 3)}

        gpu_nve = time_engine(eng_nve)
        gpu_npt = time_engine(eng_npt)
        del eng_nve, eng_npt
        torch.cuda.empty_cache()

        # 2. Real LAMMPS NVE & NPT
        drv_nve = HyFFLAMMPSDriver(weights=str(w_dir), type_to_z=type_order, device="cuda")
        lmp_nve = run_lammps_python_driver(atoms, type_order, drv_nve, dt_ps=dt_ps, temp_K=temp_K, ensemble="nve")
        drv_npt = HyFFLAMMPSDriver(weights=str(w_dir), type_to_z=type_order, device="cuda")
        lmp_npt = run_lammps_python_driver(atoms, type_order, drv_npt, dt_ps=dt_ps, temp_K=temp_K, ensemble="npt")
        del drv_nve, drv_npt
        torch.cuda.empty_cache()

        out["systems"][name] = {
            "n_atoms": len(atoms),
            "gpu_cuda_graph_nve": gpu_nve,
            "gpu_cuda_graph_npt": gpu_npt,
            "lammps_nve": lmp_nve,
            "lammps_npt": lmp_npt,
        }
        print(f"[hyff-{variant} {name}] GPU_NVE={gpu_nve['ms_per_step']}ms, LMP_NVE={lmp_nve['ms_per_step']}ms, LMP_NPT={lmp_npt['ms_per_step']}ms", flush=True)
    return out


def bench_mace(dataset: str, variant: str) -> dict:
    from ase.neighborlist import primitive_neighbor_list
    from mace.modules.sog import MACESOGDeployable
    from mace.tools import AtomicNumberTable

    run_dir = BENCH_ROOT / "runs" / "mace_symmetrix" / f"{dataset}_{variant}"
    ckpt_pt = run_dir / "best_model.pt"
    model = torch.load(ckpt_pt, map_location="cuda", weights_only=False).to(dtype=torch.float32, device="cuda").eval()
    if variant == "sog":
        model.sog.kernel.to(dtype=torch.float64, device="cuda")
        deployable = MACESOGDeployable(model, backend="op", mesh_backend="midtown", force_mode="ad", order=6, accuracy=1e-5).to("cuda")
    else:
        deployable = None

    z_table = AtomicNumberTable(model.atomic_numbers.detach().cpu().tolist())
    r_max = float(model.r_max.item())

    if dataset == "h2o_scan0":
        cases = [("water_192", load_h2o_atoms((1, 1, 1)), [8, 1], 0.0005, 300.0),
                 ("water_1536", load_h2o_atoms((2, 2, 2)), [8, 1], 0.0005, 300.0)]
    else:
        cases = [("lgps_400", load_lgps_atoms(400), [3, 32, 15, 16], 0.001, 300.0),
                 ("lgps_3200", load_lgps_atoms(3200), [3, 32, 15, 16], 0.001, 300.0)]

    def make_mace_tensors(atoms: Atoms):
        i_idx, j_idx, S = primitive_neighbor_list("ijS", atoms.pbc, atoms.cell.array, atoms.positions, r_max)
        pos = torch.as_tensor(atoms.positions, dtype=torch.float32, device="cuda")
        cell = torch.as_tensor(atoms.cell.array, dtype=torch.float32, device="cuda")
        shifts = torch.as_tensor(S @ atoms.cell.array, dtype=torch.float32, device="cuda")
        edge_index = torch.as_tensor(np.vstack([i_idx, j_idx]), dtype=torch.int64, device="cuda")
        n = len(atoms)
        n_sp = len(z_table.zs)
        na = torch.zeros((n, n_sp), dtype=torch.float32, device="cuda")
        for idx_a, z_a in enumerate(atoms.numbers):
            na[idx_a, z_table.z_to_index(int(z_a))] = 1.0
        batch = torch.zeros(n, dtype=torch.int64, device="cuda")
        ptr = torch.tensor([0, n], dtype=torch.int64, device="cuda")
        return pos, cell, shifts, edge_index, na, batch, ptr

    def make_lammps_cb(type_order: list[int]):
        z_map = np.asarray(type_order, dtype=np.int64)
        def cb(lmp, ntimestep, nlocal, tag, x, fext):
            order = np.argsort(np.asarray(tag[:nlocal], dtype=np.int64))
            types = np.ctypeslib.as_array(lmp.gather_atoms("type", 0, 1))
            zs = z_map[types - 1]
            coords = np.asarray(x[:nlocal], dtype=np.float64)[order]
            boxlo, boxhi, xy, yz, xz, _, _ = lmp.extract_box()
            cell_np = np.array([
                [boxhi[0] - boxlo[0], 0.0, 0.0],
                [xy, boxhi[1] - boxlo[1], 0.0],
                [xz, yz, boxhi[2] - boxlo[2]],
            ], dtype=np.float64)
            atoms_cur = Atoms(numbers=zs, positions=coords, cell=cell_np, pbc=(True, True, True))
            pos, cell, shifts, edge_index, na, batch, ptr = make_mace_tensors(atoms_cur)
            if variant == "sog":
                box_pin = torch.as_tensor(cell_np.reshape(1, 9), dtype=torch.float64).pin_memory()
                res = deployable.forward_1f1b(
                    positions=pos, node_attrs=na, edge_index=edge_index, shifts=shifts,
                    cell=cell, box=box_pin, batch=batch, ptr=ptr,
                )
                e_val = float(res["energy"].item())
                f_np = res["force"].detach().cpu().numpy()
                w_np = res["virial"].detach().cpu().numpy().reshape(3, 3)
            else:
                bdict = {
                    "positions": pos, "node_attrs": na, "edge_index": edge_index,
                    "shifts": shifts, "cell": cell, "batch": batch, "ptr": ptr,
                    "pbc": torch.ones((1, 3), dtype=torch.bool, device="cuda"),
                    "head": torch.zeros((1,), dtype=torch.int64, device="cuda"),
                }
                res = model(bdict, compute_force=True, compute_stress=True, training=False)
                e_val = float(res["energy"].item())
                f_np = res["forces"].detach().cpu().numpy()
                vol = abs(float(np.linalg.det(cell_np)))
                w_np = -vol * res["stress"].detach().cpu().numpy()[0]
            inv_order = np.empty_like(order)
            inv_order[order] = np.arange(nlocal)
            fext[:nlocal] = f_np[inv_order]
            lmp.fix_external_set_energy_global("ext", e_val)
            lmp.fix_external_set_virial_global("ext", [w_np[0,0], w_np[1,1], w_np[2,2], w_np[0,1], w_np[0,2], w_np[1,2]])
        return cb

    out = {"framework": "mace", "dataset": dataset, "variant": variant, "ckpt": str(ckpt_pt), "systems": {}}
    for name, atoms, type_order, dt_ps, temp_K in cases:
        pos, cell, shifts, edge_index, na, batch, ptr = make_mace_tensors(atoms)
        box_pin = torch.as_tensor(atoms.cell.array.reshape(1, 9), dtype=torch.float64).pin_memory()
        n = len(atoms)
        node_mask = torch.ones(n, dtype=torch.bool, device="cuda")
        n_node = torch.tensor([n], dtype=torch.int64, device="cuda")
        tot_q = torch.zeros(1, dtype=torch.float64, device="cuda")
        bdict_sr = {
            "positions": pos, "node_attrs": na, "edge_index": edge_index,
            "shifts": shifts, "cell": cell, "batch": batch, "ptr": ptr,
            "pbc": torch.ones((1, 3), dtype=torch.bool, device="cuda"),
            "head": torch.zeros((1,), dtype=torch.int64, device="cuda"),
        }

        def eval_once():
            if variant == "sog":
                return deployable.forward_1f1b(
                    positions=pos, node_attrs=na, edge_index=edge_index, shifts=shifts,
                    cell=cell, box=box_pin, batch=batch, ptr=ptr,
                    node_mask=node_mask, n_node_per_frame=n_node, total_charge=tot_q,
                )
            return model(bdict_sr, compute_force=True, compute_stress=True, training=False)

        for _ in range(5):
            eval_once()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(25):
            eval_once()
        torch.cuda.synchronize()
        eager_ms = 1e3 * (time.perf_counter() - t0) / 25

        # CUDA Graph timing
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _out_g = eval_once()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            g.replay()
        torch.cuda.synchronize()
        cg_ms = 1e3 * (time.perf_counter() - t0) / 40
        cg_ns = (dt_ps * 1e-3) * (86400.0 / (cg_ms * 1e-3))

        cb = make_lammps_cb(type_order)
        lmp_nve = run_lammps_python_driver(atoms, type_order, cb, dt_ps=dt_ps, temp_K=temp_K, n_warmup=5, n_prod=25, ensemble="nve")
        lmp_npt = run_lammps_python_driver(atoms, type_order, cb, dt_ps=dt_ps, temp_K=temp_K, n_warmup=5, n_prod=25, ensemble="npt")
        out["systems"][name] = {
            "n_atoms": n,
            "gpu_eager_ms": round(eager_ms, 4),
            "gpu_cuda_graph_ms": round(cg_ms, 4),
            "gpu_cuda_graph_ns_day": round(cg_ns, 3),
            "lammps_nve": lmp_nve,
            "lammps_npt": lmp_npt,
        }
        print(f"[mace-{variant} {name}] CG={cg_ms:.3f}ms, LMP_NVE={lmp_nve['ms_per_step']}ms, LMP_NPT={lmp_npt['ms_per_step']}ms", flush=True)
    return out


def bench_symmetrix(dataset: str, variant: str) -> dict:
    from symmetrix.calculator import Symmetrix
    from symmetrix.sog import SymmetrixSOGEvaluator, SymmetrixSOGLAMMPSDriver

    os.environ.setdefault("SYMMETRIX_JIT_CACHE", "/tmp/symmetrix_jit_cache")
    os.environ.setdefault("SYMMETRIX_JIT_PUBLISH", "lock-fallback")

    bdir = BENCH_ROOT / "runs" / "mace_symmetrix" / f"{dataset}_{variant}" / "symmetrix_bundle"
    if dataset == "h2o_scan0":
        cases = [("water_192", load_h2o_atoms((1, 1, 1)), [8, 1], 0.0005, 300.0),
                 ("water_1536", load_h2o_atoms((2, 2, 2)), [8, 1], 0.0005, 300.0)]
    else:
        cases = [("lgps_400", load_lgps_atoms(400), [3, 32, 15, 16], 0.001, 300.0),
                 ("lgps_3200", load_lgps_atoms(3200), [3, 32, 15, 16], 0.001, 300.0)]

    out = {"framework": "symmetrix_xl", "dataset": dataset, "variant": variant, "bundle": str(bdir), "systems": {}}
    if variant == "sog":
        ev = SymmetrixSOGEvaluator(bdir, dtype="float32", execution_pipeline="staged", accuracy=1e-5)
    else:
        calc_sr = Symmetrix(str(bdir / "mace_sr.json"), dtype="float32", execution_pipeline="staged")

    for name, atoms, type_order, dt_ps, temp_K in cases:
        n = len(atoms)
        # Direct evaluation speed
        if variant == "sog":
            for _ in range(10):
                ev.evaluate(atoms)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(40):
                ev.evaluate(atoms)
            torch.cuda.synchronize()
            eval_ms = 1e3 * (time.perf_counter() - t0) / 40
            # Also time standalone sogkspace op for Route 2 native 1F+1B projection
            q_t = torch.randn((n, 1), dtype=torch.float64, device="cuda") * 0.1
            r_t = torch.as_tensor(atoms.positions, dtype=torch.float64, device="cuda")
            box_pin = torch.as_tensor(atoms.cell.array.reshape(1, 9), dtype=torch.float64).pin_memory()
            ev._ensure_sog_buffers(n)
            for _ in range(10):
                ev.sog_solver.solve(r_t, q_t, box=box_pin, node_mask=ev._node_mask, n_node_per_frame=ev._n_node, total_charge=ev._total_charge)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                ev.sog_solver.solve(r_t, q_t, box=box_pin, node_mask=ev._node_mask, n_node_per_frame=ev._n_node, total_charge=ev._total_charge)
            torch.cuda.synchronize()
            op_ms = 1e3 * (time.perf_counter() - t0) / 50

            drv = SymmetrixSOGLAMMPSDriver(ev, type_to_z=type_order)
            lmp_nve = run_lammps_python_driver(atoms, type_order, drv, dt_ps=dt_ps, temp_K=temp_K, n_warmup=10, n_prod=40, ensemble="nve")
            lmp_npt = run_lammps_python_driver(atoms, type_order, drv, dt_ps=dt_ps, temp_K=temp_K, n_warmup=10, n_prod=40, ensemble="npt")
        else:
            from ase.calculators.calculator import all_changes
            for _ in range(10):
                calc_sr.calculate(atoms, properties=["energy", "forces", "stress"], system_changes=all_changes)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                calc_sr.calculate(atoms, properties=["energy", "forces", "stress"], system_changes=all_changes)
            torch.cuda.synchronize()
            eval_ms = 1e3 * (time.perf_counter() - t0) / 50
            op_ms = 0.0

            z_map = np.asarray(type_order, dtype=np.int64)
            def sr_cb(lmp, ntimestep, nlocal, tag, x, fext):
                order = np.argsort(np.asarray(tag[:nlocal], dtype=np.int64))
                types = np.ctypeslib.as_array(lmp.gather_atoms("type", 0, 1))
                zs = z_map[types - 1]
                coords = np.asarray(x[:nlocal], dtype=np.float64)[order]
                boxlo, boxhi, xy, yz, xz, _, _ = lmp.extract_box()
                cell_np = np.array([
                    [boxhi[0] - boxlo[0], 0.0, 0.0],
                    [xy, boxhi[1] - boxlo[1], 0.0],
                    [xz, yz, boxhi[2] - boxlo[2]],
                ], dtype=np.float64)
                ac = Atoms(numbers=zs, positions=coords, cell=cell_np, pbc=(True, True, True))
                calc_sr.calculate(ac, properties=["energy", "forces", "stress"], system_changes=all_changes)
                f_np = calc_sr.results["forces"]
                s_v = calc_sr.results["stress"]
                vol = abs(float(np.linalg.det(cell_np)))
                w_v = -vol * s_v
                inv_order = np.empty_like(order)
                inv_order[order] = np.arange(nlocal)
                fext[:nlocal] = f_np[inv_order]
                lmp.fix_external_set_energy_global("ext", float(calc_sr.results["energy"]))
                lmp.fix_external_set_virial_global("ext", [w_v[0], w_v[1], w_v[2], w_v[5], w_v[4], w_v[3]])

            lmp_nve = run_lammps_python_driver(atoms, type_order, sr_cb, dt_ps=dt_ps, temp_K=temp_K, n_warmup=10, n_prod=40, ensemble="nve")
            lmp_npt = run_lammps_python_driver(atoms, type_order, sr_cb, dt_ps=dt_ps, temp_K=temp_K, n_warmup=10, n_prod=40, ensemble="npt")

        out["systems"][name] = {
            "n_atoms": n,
            "eval_ms": round(eval_ms, 4),
            "eval_ns_day": round((dt_ps * 1e-3) * (86400.0 / (eval_ms * 1e-3)), 3),
            "sog_op_only_ms": round(op_ms, 4),
            "lammps_nve": lmp_nve,
            "lammps_npt": lmp_npt,
        }
        print(f"[symmetrix-{variant} {name}] eval={eval_ms:.3f}ms (op={op_ms:.3f}ms), LMP_NVE={lmp_nve['ms_per_step']}ms, LMP_NPT={lmp_npt['ms_per_step']}ms", flush=True)
    return out


def bench_dpa4c(dataset: str, variant: str) -> dict:
    """Benchmark frozen DPA4C-Plus (.pt2) in real Kokkos LAMMPS on the exact same cells."""
    if dataset == "h2o_scan0":
        pt2 = Path("/root/code/sog_h20/frozen_sm90") / ("dpa4c-plus-sog-mid6ad.pt2" if variant == "sog" else "dpa4c-plus.pt2")
        cases = [("water_192", load_h2o_atoms((1, 1, 1)), [8, 1], 0.0005, 300.0),
                 ("water_1536", load_h2o_atoms((2, 2, 2)), [8, 1], 0.0005, 300.0)]
    else:
        tag = "pbe" if dataset == "lgps_pbe" else "pbesol"
        pt2 = Path("/root/code/dp_train/lgps/frozen") / (f"{tag}_dpa4c_sog.pt2" if variant == "sog" else f"{tag}_dpa4c.pt2")
        cases = [("lgps_400", load_lgps_atoms(400), [3, 32, 15, 16], 0.001, 300.0),
                 ("lgps_3200", load_lgps_atoms(3200), [3, 32, 15, 16], 0.001, 300.0)]

    out = {"framework": "dpa4c", "dataset": dataset, "variant": variant, "pt2": str(pt2), "systems": {}}
    for name, atoms, type_order, dt_ps, temp_K in cases:
        sys_res = {"n_atoms": len(atoms)}
        for ensemble in ("nve", "npt"):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                data_f = td_p / "init.lmp"
                write_lmp_data(atoms, data_f, type_order)
                in_f = td_p / "in.lmp"
                fix_line = "fix int all nve" if ensemble == "nve" else f"fix int all npt temp {temp_K} {temp_K} {100*dt_ps} iso 1.0 1.0 {1000*dt_ps}"
                in_f.write_text(
                    f"""
                    plugin load {DP_PLUGIN}
                    units metal
                    boundary p p p
                    atom_style atomic
                    read_data {data_f}
                    pair_style deepmd/kk {pt2}
                    pair_coeff * *
                    neighbor 2.0 bin
                    neigh_modify every 10 delay 0 check no
                    timestep {dt_ps}
                    velocity all create {temp_K} 42 mom yes rot yes dist gaussian
                    {fix_line}
                    thermo 200
                    run 200
                    run 1000
                    """
                )
                cmd = [str(LMP_BIN), "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half", "-in", str(in_f), "-log", str(td_p / "log.lammps")]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                perf_lines = [l for l in proc.stdout.splitlines() if "Performance:" in l]
                if not perf_lines:
                    raise RuntimeError(f"LAMMPS failed for {name}/{ensemble}: {proc.stderr[-500:]}\n{proc.stdout[-500:]}")
                # Parse Performance: XX ns/day, ..., YY timesteps/s
                last = perf_lines[-1]
                parts = last.split(",")
                ns_day = float(parts[0].split()[1])
                steps_s = float(parts[2].split()[0])
                ms_step = 1e3 / steps_s
                sys_res[f"lammps_{ensemble}"] = {
                    "ms_per_step": round(ms_step, 4),
                    "ns_per_day": round(ns_day, 3),
                    "dt_fs": round(dt_ps * 1e3, 2),
                }
        out["systems"][name] = sys_res
        print(f"[dpa4c-{variant} {name}] LMP_NVE={sys_res['lammps_nve']['ms_per_step']}ms ({sys_res['lammps_nve']['ns_per_day']} ns/d), LMP_NPT={sys_res['lammps_npt']['ms_per_step']}ms", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["dpa4c", "hyff", "mace", "symmetrix"])
    ap.add_argument("--dataset", required=True, choices=["h2o_scan0", "lgps_pbe", "lgps_pbesol"])
    ap.add_argument("--variant", required=True, choices=["sr", "sog"])
    args = ap.parse_args()

    fn = {"dpa4c": bench_dpa4c, "hyff": bench_hyff, "mace": bench_mace, "symmetrix": bench_symmetrix}[args.family]
    res = fn(args.dataset, args.variant)
    out_dir = BENCH_ROOT / "md_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"{args.family}_{args.dataset}_{args.variant}.json"
    out_f.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[saved] {out_f}", flush=True)


if __name__ == "__main__":
    main()
