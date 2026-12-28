"""End-to-end verification tests for Symmetrix-XL + SOG 2.0 integration."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

torch.serialization.add_safe_globals([slice])

from ase.build import bulk
from ase.stress import full_3x3_to_voigt_6_stress


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Symmetrix-XL SM90 staged tests")
def test_symmetrix_sog_export_parity_and_fd(tmp_path: Path) -> None:
    os.environ.setdefault("SYMMETRIX_JIT_CACHE", "/tmp/symmetrix_jit_cache")
    os.environ.setdefault("SYMMETRIX_JIT_PUBLISH", "lock-fallback")

    from e3nn import o3
    from mace.data import AtomicData, config_from_atoms
    from mace.modules.blocks import RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock
    from mace.modules.sog import MACESOG
    from mace.tools import AtomicNumberTable, torch_geometric
    from symmetrix.sog import SymmetrixSOGCalculator, SymmetrixSOGEvaluator, export_mace_sog_bundle

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(7)
        model = MACESOG(
            r_max=5.0,
            num_bessel=8,
            num_polynomial_cutoff=5,
            max_ell=3,
            interaction_cls=RealAgnosticResidualInteractionBlock,
            interaction_cls_first=RealAgnosticInteractionBlock,
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("64x0e + 64x1o"),
            MLP_irreps=o3.Irreps("16x0e"),
            atomic_energies=np.array([0.0, 0.0], dtype=np.float64),
            avg_num_neighbors=10.0,
            atomic_numbers=[1, 8],
            correlation=3,
            gate=torch.nn.functional.silu,
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
            sog_arguments={"charge_mlp_irreps": "64x0e", "mode": "direct", "output_scale": 0.1},
        ).to(dtype=torch.float64, device="cuda").eval()

        atoms = bulk("Li", "bcc", a=3.6).repeat((2, 2, 2))
        atoms.numbers = np.array([8 if i % 2 == 0 else 1 for i in range(len(atoms))])
        atoms.rattle(0.12, seed=3)
        # Apply slight triclinic shear
        cell = atoms.cell.array.copy()
        cell[0, 1] += 0.25
        cell[1, 2] -= 0.18
        atoms.set_cell(cell, scale_atoms=True)

        z_table = AtomicNumberTable([1, 8])
        ad = AtomicData.from_config(config_from_atoms(atoms), z_table=z_table, cutoff=5.0)
        batch = next(iter(torch_geometric.dataloader.DataLoader([ad], batch_size=1))).to("cuda")
        out_pt = model(batch.to_dict(), compute_force=True, compute_stress=True, training=False)
        e_pt = float(out_pt["energy"].item())
        f_pt = out_pt["forces"].detach().cpu().numpy()
        s_pt = full_3x3_to_voigt_6_stress(out_pt["stress"].detach().cpu().numpy()[0])

        bdir = export_mace_sog_bundle(model, tmp_path / "bundle", species=["H", "O"])
        ev64 = SymmetrixSOGEvaluator(bdir, dtype="float64", execution_pipeline="direct", accuracy=1e-6)
        r64 = ev64.evaluate(atoms)
        assert abs(r64["energy"] - e_pt) < 1e-4
        assert np.max(np.abs(r64["forces"] - f_pt)) < 2e-3
        assert np.max(np.abs(r64["stress"] - s_pt)) < 2e-5

        # Central finite-difference check on triclinic energy/forces
        h = 1e-5
        a_p = atoms.copy()
        a_m = atoms.copy()
        a_p.positions[0, 0] += h
        a_m.positions[0, 0] -= h
        f_fd = -(ev64.evaluate(a_p)["energy"] - ev64.evaluate(a_m)["energy"]) / (2.0 * h)
        assert abs(f_fd - r64["forces"][0, 0]) < 1e-6

        # ASE Calculator interface check (FP32 staged)
        calc = SymmetrixSOGCalculator(bdir, dtype="float32", execution_pipeline="staged", accuracy=1e-5)
        atoms.calc = calc
        assert abs(atoms.get_potential_energy() - e_pt) < 5e-4
        assert "sog_energy" in calc.results and "latent_charges" in calc.results
    finally:
        torch.set_default_dtype(prev_dtype)
