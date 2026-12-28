"""SOG 2.0 real-space long-range electrostatics integration for Symmetrix-XL.

Bridges trained PyTorch ``MACESOG`` models (``mace.modules.sog.MACESOG``) onto
Symmetrix-XL's native C++/Kokkos CUDA/CPU MACE engine (``MACEKokkos``) coupled
with ``sog.v2.LongRangeSolver`` (``sogkspace::latent_charge_sum`` CUDA op):

1. :func:`export_mace_sog_bundle`: exports a trained ``MACESOG`` checkpoint into
   a portable Symmetrix-XL bundle directory containing:
   - ``mace_sr.json``: compact format-4 Symmetrix-XL short-range MACE backbone;
   - ``mace_q.json``: compact format-4 Symmetrix-XL latent-charge readout model
     (sharing the identical MACE backbone, ``atomic_energies = 0``,
     ``scale_shift = identity``, ``readouts = mace_sog.sog_readouts``);
   - ``sog_kernel.json``: real-space ``SOGKernel`` / ``LESKernel`` parameters
     and charge-constraint metadata.
2. :class:`SymmetrixSOGEvaluator`: evaluates exact conservative energy, forces,
   and periodic stress/virial using native Symmetrix-XL Kokkos CUDA kernels plus
   ``sogkspace::latent_charge_sum`` (``midtown`` CubeS2 / ``quads`` / ``bspline``).
   Exact charge-response force and affine virial are obtained on the native
   Kokkos device without PyTorch autograd through the MACE backbone via linear
   node-weight shifting:
   ``w_i^+ = dq_i + c > 0`` with ``c = -min(dq) + 1``, giving
   ``F_resp = F(w^+) - c * F(1)`` and ``W_resp = W(w^+) - c * W(1)``.
3. :class:`SymmetrixSOGCalculator`: drop-in ASE ``Calculator`` (also publishing
   ``sog_energy`` and ``latent_charges``).
4. :class:`SymmetrixSOGLAMMPSDriver`: real LAMMPS ``fix external pf/callback``
   driver in ``units metal`` (supporting fixed-cell NVE/NVT and variable-cell
   NPT with full periodic virials).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress

from sog.v2 import BaseInteractionKernel, LongRangeSolver, SolverSettings, vir9_to_3x3

from .calculator import Symmetrix
from .extract_mace_data import extract_mace_data


def _clone_as_scale_shift_mace(
    mace_sog: torch.nn.Module,
    *,
    use_sog_readouts: bool,
) -> torch.nn.Module:
    """Clone a ``MACESOG`` (constructed from scratch or ``from_pretrained``) into a pure ``ScaleShiftMACE``."""
    from mace.modules.models import ScaleShiftMACE

    # Shallow-clone plain ScaleShiftMACE shell, deep-copying only ScaleShiftMACE modules/buffers.
    base = ScaleShiftMACE.__new__(ScaleShiftMACE)
    torch.nn.Module.__init__(base)
    skip_attrs = {"sog", "sog_readouts", "_sog_arguments", "_mace_init_kwargs", "sog_n_channels", "sog_output_scale"}
    for k, v in mace_sog.__dict__.items():
        if k in ("_modules", "_parameters", "_buffers") or k in skip_attrs:
            continue
        base.__dict__[k] = copy.deepcopy(v)
    for k, v in mace_sog._parameters.items():
        if k in skip_attrs:
            continue
        base._parameters[k] = copy.deepcopy(v)
    for k, v in mace_sog._buffers.items():
        if k in skip_attrs:
            continue
        base._buffers[k] = copy.deepcopy(v)
    for k, v in mace_sog._modules.items():
        if k in skip_attrs:
            continue
        if use_sog_readouts and k == "readouts":
            base._modules[k] = copy.deepcopy(mace_sog.sog_readouts)
        else:
            base._modules[k] = copy.deepcopy(v)
    base = base.to(device="cpu", dtype=torch.float64)
    if use_sog_readouts:
        with torch.no_grad():
            if hasattr(base, "atomic_energies_fn") and hasattr(base.atomic_energies_fn, "atomic_energies"):
                base.atomic_energies_fn.atomic_energies.zero_()
            if hasattr(base, "scale_shift"):
                base.scale_shift.scale.fill_(float(getattr(mace_sog, "sog_output_scale", 1.0)))
                base.scale_shift.shift.zero_()
    base.eval()
    return base


def export_mace_sog_bundle(
    mace_sog: torch.nn.Module,
    output_dir: str | Path,
    *,
    species: list[str] | list[int] | None = None,
    num_spline_points: int | None = None,
) -> Path:
    """Export a trained ``MACESOG`` model to a Symmetrix-XL + SOG 2.0 bundle."""
    import tempfile

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if getattr(mace_sog, "sog_n_channels", 1) != 1:
        raise NotImplementedError(
            "Symmetrix-XL charge-head export currently supports single-channel "
            "scalar latent charges (n_channels == 1)."
        )

    sr_model = _clone_as_scale_shift_mace(mace_sog, use_sog_readouts=False)
    q_model = _clone_as_scale_shift_mace(mace_sog, use_sog_readouts=True)

    with tempfile.TemporaryDirectory() as tmp:
        sr_pt = str(Path(tmp) / "mace_sr.pt")
        q_pt = str(Path(tmp) / "mace_q.pt")
        torch.save(sr_model, sr_pt)
        torch.save(q_model, q_pt)
        extract_kw: dict[str, Any] = {}
        if species is not None:
            extract_kw["species"] = species
        if num_spline_points is not None:
            extract_kw["num_spline_points"] = num_spline_points
        sr_json = extract_mace_data(sr_pt, **extract_kw)
        q_json = extract_mace_data(q_pt, **extract_kw)

    (out / "mace_sr.json").write_text(
        json.dumps(sr_json, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (out / "mace_q.json").write_text(
        json.dumps(q_json, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    # 3. Serialize SOG 2.0 real-space kernel & constraint metadata.
    sog_mod = mace_sog.sog
    k_state = {}
    for k, v in sog_mod.kernel.to_state_dict().items():
        if isinstance(v, torch.Tensor):
            k_state[k] = v.detach().cpu().tolist()
        else:
            k_state[k] = v
    k_state["trainable"] = False
    meta = {
        "schema": "symmetrix.model.mace_sog",
        "version": 1,
        "r_max": float(mace_sog.r_max.item()),
        "n_channels": int(sog_mod.n_out),
        "charge_neutral": bool(sog_mod.charge_neutral),
        "constrained_channel": int(sog_mod.constrained_channel),
        "prefactor": float(sog_mod.prefactor),
        "kspace_tolerance": float(sog_mod.solver.kspace_tolerance),
        "kernel": k_state,
    }
    (out / "sog_kernel.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out


class SymmetrixSOGEvaluator:
    """Native Symmetrix-XL (CUDA/CPU Kokkos) + SOG 2.0 (``sogkspace::latent_charge_sum``)."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        dtype: str = "float32",
        execution_pipeline: str = "direct",
        neighbor_skin: float = 0.5,
        mesh_backend: str = "midtown",
        force_mode: str = "ad",
        order: int = 6,
        accuracy: float = 1e-5,
        sog_backend: str = "auto",
        device: str = "cuda",
    ) -> None:
        bundle = Path(bundle_dir)
        self.bundle_dir = bundle
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.meta = json.loads((bundle / "sog_kernel.json").read_text(encoding="utf-8"))

        # Native Symmetrix-XL evaluators (SR energy + latent charge readout).
        # Note: staged FP32 is Symmetrix-XL's fastest path; direct FP64 works for
        # double-precision FD & oracle parity checks.
        calc_kw: dict[str, Any] = dict(
            dtype=dtype,
            neighbor_skin=neighbor_skin,
        )
        if execution_pipeline == "staged":
            calc_kw["execution_pipeline"] = "staged"
        else:
            calc_kw["streamed_edges"] = "direct"

        self.calc_sr = Symmetrix(str(bundle / "mace_sr.json"), **calc_kw)
        self.calc_q = Symmetrix(str(bundle / "mace_q.json"), **calc_kw)

        self.kernel = BaseInteractionKernel.from_state_dict(
            self.meta["kernel"], trainable=False
        )
        ch = (
            int(self.meta["constrained_channel"])
            if bool(self.meta["charge_neutral"])
            else -1
        )
        self.sog_solver = LongRangeSolver(
            kernel=self.kernel,
            settings=SolverSettings(
                mesh_backend=mesh_backend,
                force_mode=force_mode,
                order=int(order),
                accuracy=float(accuracy),
                channel=ch,
                prefactor=float(self.meta["prefactor"]),
                kspace_tolerance=float(self.meta["kspace_tolerance"]),
            ),
            backend=sog_backend,
        )
        self._box_pinned = torch.empty((1, 9), dtype=torch.float64)
        if self.device.type == "cuda":
            self._box_pinned = self._box_pinned.pin_memory()
        self._n_cached = -1
        self._node_mask = None
        self._n_node = None
        self._total_charge = None
        self._ones_edges: np.ndarray | None = None

    def _ensure_sog_buffers(self, n_atoms: int) -> None:
        if self._n_cached != n_atoms:
            self._n_cached = n_atoms
            self._node_mask = torch.ones(n_atoms, dtype=torch.bool, device=self.device)
            self._n_node = torch.tensor([n_atoms], dtype=torch.int64, device=self.device)
            self._total_charge = torch.zeros(1, dtype=torch.float64, device=self.device)

    def _eval_weighted_q(
        self,
        atoms: Atoms,
        node_weights: np.ndarray,
        *,
        compute_stress: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run native Symmetrix-XL Kokkos evaluation of ``sum_i w_i q_i`` (w_i > 0)."""
        calc = self.calc_q
        ev = calc.evaluator
        n_atoms = len(atoms)
        gen = int(ev.factorized_graph_generation)
        n_edges = int(ev.execution_active_edge_count)
        if self._ones_edges is None or self._ones_edges.shape[0] != n_edges:
            self._ones_edges = np.ones(n_edges, dtype=np.float64)
        ones_nodes = np.ones(n_atoms, dtype=np.float64)
        nw = np.ascontiguousarray(node_weights, dtype=np.float64)
        ev._set_alchemical_weights(gen, nw, self._ones_edges)
        try:
            family = calc._resolved_family_entry()
            from . import family_registry

            explicit_cache = getattr(calc, "_explicit_factorized_graph_cache", None)
            nb_cache = getattr(calc, "_neighbor_cache", None)
            if explicit_cache is not None and int(explicit_cache.generation) == gen:
                (compute_prepared,) = family_registry.require_surface(
                    family, ev, "prepared"
                )
                xyz_flat = np.ascontiguousarray(explicit_cache.xyz, dtype=np.float64).reshape(-1)
                compute_prepared(gen, xyz_flat, explicit_cache.distances)
                i_list = np.ascontiguousarray(explicit_cache.receivers, dtype=np.int32)
                j_list = np.ascontiguousarray(explicit_cache.sources, dtype=np.int32)
                xyz_arg = np.ascontiguousarray(explicit_cache.xyz, dtype=np.float64)
            else:
                (compute_positions,) = family_registry.require_surface(
                    family, ev, "prepared_positions"
                )
                pos_flat = np.ascontiguousarray(atoms.positions, dtype=np.float64).reshape(-1)
                compute_positions(gen, pos_flat)
                i_list = (
                    np.ascontiguousarray(nb_cache.i_list, dtype=np.int32)
                    if nb_cache is not None and getattr(nb_cache, "i_list", None) is not None
                    else np.empty(0, dtype=np.int32)
                )
                j_list = (
                    np.ascontiguousarray(nb_cache.j_list, dtype=np.int32)
                    if nb_cache is not None and getattr(nb_cache, "j_list", None) is not None
                    else np.empty(0, dtype=np.int32)
                )
                xyz_arg = np.empty(0, dtype=np.float64)
            forces = np.asarray(
                ev._reduce_atom_forces(n_atoms, i_list, j_list, gen), dtype=np.float64
            ).reshape(n_atoms, 3)
            virial_3x3 = None
            if compute_stress:
                vol = abs(float(np.linalg.det(atoms.cell.array)))
                stress_3x3 = np.asarray(
                    ev._reduce_stress(vol, xyz_arg, gen), dtype=np.float64
                ).reshape(3, 3)
                # Symmetrix-XL returns ASE stress sigma = +(1/V) dE/deps -> W = -V * sigma
                virial_3x3 = -vol * stress_3x3
            return forces, virial_3x3
        finally:
            clear_fn = getattr(ev, "_clear_alchemical_weights", None) or getattr(
                ev, "clear_alchemical_weights", None
            )
            if callable(clear_fn):
                clear_fn()
            else:
                ev._set_alchemical_weights(gen, ones_nodes, self._ones_edges)

    def evaluate(
        self,
        atoms: Atoms,
        *,
        total_charge: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate total energy (eV), forces (eV/A), virial (3x3 eV), stress (6 Voigt eV/A^3)."""
        n = len(atoms)
        periodic = bool(np.all(atoms.pbc))
        if np.any(atoms.pbc) and not periodic:
            raise ValueError("SymmetrixSOGEvaluator requires all-periodic or all-nonperiodic pbc")

        props = ["energy", "energies", "forces", "stress"] if periodic else ["energy", "energies", "forces"]

        # 1. Short-range MACE via native Symmetrix-XL Kokkos
        self.calc_sr.calculate(atoms, properties=props, system_changes=all_changes)
        e_sr = float(self.calc_sr.results["energy"])
        f_sr = np.asarray(self.calc_sr.results["forces"], dtype=np.float64)
        w_sr = None
        if periodic:
            vol = abs(float(np.linalg.det(atoms.cell.array)))
            w_sr = -vol * voigt_6_to_full_3x3_stress(self.calc_sr.results["stress"])

        # 2. Latent charges q_raw + unit-weighted gradient (F_1, W_1) via native Symmetrix-XL
        self.calc_q.calculate(atoms, properties=props, system_changes=all_changes)
        q_raw = np.asarray(self.calc_q.results["energies"], dtype=np.float64).reshape(n, 1)
        f_q1 = np.asarray(self.calc_q.results["forces"], dtype=np.float64)
        w_q1 = (
            -vol * voigt_6_to_full_3x3_stress(self.calc_q.results["stress"])
            if periodic
            else None
        )

        # 3. SOG 2.0 long-range solve (sogkspace::latent_charge_sum on CUDA)
        self._ensure_sog_buffers(n)
        self._total_charge.fill_(float(total_charge))
        pos_t = torch.as_tensor(atoms.positions, dtype=torch.float64, device=self.device)
        q_t = torch.as_tensor(q_raw, dtype=torch.float32, device=self.device)
        box_arg = None
        if periodic:
            cell_arr = np.asarray(atoms.cell.array, dtype=np.float64).reshape(1, 9)
            self._box_pinned.copy_(torch.from_numpy(cell_arr))
            box_arg = self._box_pinned
        sol = self.sog_solver.solve(
            pos_t,
            q_t,
            box=box_arg,
            node_mask=self._node_mask,
            n_node_per_frame=self._n_node,
            total_charge=self._total_charge,
        )
        e_lr = float(sol.energy().item())
        dq_raw = sol.charge_gradient.detach().double().cpu().numpy().reshape(n)
        f_dir = sol.force.detach().double().cpu().numpy().reshape(n, 3)
        w_dir = vir9_to_3x3(sol.virial[0].detach().double()).cpu().numpy() if periodic else None

        # 4. Exact charge-response (F_resp, W_resp) via shifted positive node weights:
        #    w_i^+ = dq_i + c >= 1.0  =>  F_resp = F(w^+) - c * F(1), W_resp = W(w^+) - c * W(1)
        shift = float(-np.min(dq_raw) + 1.0)
        w_pos = dq_raw + shift
        f_qpos, w_qpos = self._eval_weighted_q(atoms, w_pos, compute_stress=periodic)
        f_resp = f_qpos - shift * f_q1
        w_resp = (w_qpos - shift * w_q1) if periodic else None

        # 5. Compose exact conservative totals
        e_tot = e_sr + e_lr
        f_tot = f_sr + f_resp + f_dir
        w_tot = (0.5 * ((w_sr + w_resp + w_dir) + (w_sr + w_resp + w_dir).T)) if periodic else None
        s_voigt = full_3x3_to_voigt_6_stress(-w_tot / vol) if periodic else None
        return dict(
            energy=e_tot,
            sr_energy=e_sr,
            sog_energy=e_lr,
            forces=f_tot,
            virial=w_tot,
            stress=s_voigt,
            latent_charges=q_raw.reshape(n),
        )


class SymmetrixSOGCalculator(Calculator):
    """ASE Calculator backed by :class:`SymmetrixSOGEvaluator`."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, bundle_dir: str | Path, **kwargs: Any) -> None:
        super().__init__()
        self.evaluator = SymmetrixSOGEvaluator(bundle_dir, **kwargs)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        charge = float(atoms.info.get("charge", 0.0))
        out = self.evaluator.evaluate(atoms, total_charge=charge)
        self.results = {
            "energy": out["energy"],
            "free_energy": out["energy"],
            "forces": out["forces"],
            "sr_energy": out["sr_energy"],
            "sog_energy": out["sog_energy"],
            "latent_charges": out["latent_charges"],
        }
        if out["stress"] is not None:
            self.results["stress"] = out["stress"]


class SymmetrixSOGLAMMPSDriver:
    """LAMMPS ``fix external pf/callback`` driver (``units metal``) for Symmetrix-XL + SOG 2.0."""

    def __init__(
        self,
        bundle_dir: str | Path,
        type_to_atomic_number: dict[int, int],
        *,
        fix_id: str = "symmetrix",
        charge: float = 0.0,
        **evaluator_kwargs: Any,
    ) -> None:
        self.evaluator = SymmetrixSOGEvaluator(bundle_dir, **evaluator_kwargs)
        self.type_map = {int(k): int(v) for k, v in type_to_atomic_number.items()}
        self.fix_id = str(fix_id)
        self.charge = float(charge)
        self._atoms: Atoms | None = None

    def callback(self, lmp, ntimestep, nlocal, tag, x, fext):
        boxlo, boxhi, xy, yz, xz, pbc, _ = lmp.extract_box()
        periodic = all(bool(p) for p in pbc)
        cell = np.array(
            [
                [boxhi[0] - boxlo[0], 0.0, 0.0],
                [xy, boxhi[1] - boxlo[1], 0.0],
                [xz, yz, boxhi[2] - boxlo[2]],
            ],
            dtype=np.float64,
        )
        types = np.ctypeslib.as_array(lmp.extract_atom("type", 0), shape=(nlocal,))
        pos = np.asarray(x, dtype=np.float64).reshape(nlocal, 3)
        if self._atoms is None or len(self._atoms) != nlocal:
            nums = [self.type_map[int(t)] for t in types]
            self._atoms = Atoms(numbers=nums, positions=pos, cell=cell, pbc=periodic)
        else:
            self._atoms.set_positions(pos)
            if periodic:
                self._atoms.set_cell(cell, scale_atoms=False)
        out = self.evaluator.evaluate(self._atoms, total_charge=self.charge)
        fext[:] = out["forces"]
        lmp.fix_external_set_energy_global(self.fix_id, float(out["energy"]))
        if out["virial"] is not None:
            w = out["virial"]
            # LAMMPS global virial order: [xx, yy, zz, xy, xz, yz] in eV
            lmp.fix_external_set_virial_global(
                self.fix_id, [w[0, 0], w[1, 1], w[2, 2], w[0, 1], w[0, 2], w[1, 2]]
            )


__all__ = [
    "SymmetrixSOGCalculator",
    "SymmetrixSOGEvaluator",
    "SymmetrixSOGLAMMPSDriver",
    "export_mace_sog_bundle",
]
