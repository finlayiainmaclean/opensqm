#!/usr/bin/env python
"""Benchmark the MMGBSA protomer-funnel score against a Wang FEP-set target.

Given a system name (e.g. ``Tyk2``) this:

* reads the ligands + experimental affinities from
  ``data/inputs/Wang/<System>/protein.csv`` and the fixed protein referenced in
  that CSV,
* scores each ligand with explicit-solvent MMGBSA (interaction energy +
  protonation penalty), or with ``--singlepoint`` / ``--minimize`` a fast
  implicit-solvent score on the input poses,
* converts the experimental ``pX`` column to ΔG,
* and reports Pearson R, R^2 vs experiment, updated after EVERY ligand so you
  get an early signal.

Everything is cached under ``--cache-dir`` (one subdir per ligand), and the
running table is written to ``benchmark_<System>_<pass>.csv`` there, so the
script is fully resumable and can run outside an interactive session:

    pixi run python scripts/benchmark_wang.py Tyk2 --platform mps
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from openmm import unit

from opensqm.md.platforms import set_platform

REPO_ROOT = Path(__file__).resolve().parent.parent
WANG_ROOT = REPO_ROOT / "data" / "inputs" / "Wang"


def exp_dg_from_px(value: float) -> float:
    """Experimental ΔG (kcal/mol) from the CSV 'pX' column.

    NB: despite its name, the 'pX' column stores -ΔG in kcal/mol (e.g. 9.78 means
    ΔG = -9.78 kcal/mol), NOT a pKi/pIC50 -- so ΔG is simply its negation.
    """
    return -float(value)


def metrics(pred: np.ndarray, exp: np.ndarray) -> dict:
    """Pearson R, R^2, MUE and RMSE of ``pred`` vs ``exp`` over finite pairs."""
    pred = np.asarray(pred, dtype=np.float64)
    exp = np.asarray(exp, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(exp)
    pred, exp = pred[ok], exp[ok]
    n = int(pred.size)
    out = {"n": n, "r": math.nan, "r2": math.nan, "mue": math.nan, "rmse": math.nan}
    if n >= 1:
        out["mue"] = float(np.mean(np.abs(pred - exp)))
        out["rmse"] = float(np.sqrt(np.mean((pred - exp) ** 2)))
    if n >= 2 and np.std(pred) > 0 and np.std(exp) > 0:
        r = float(np.corrcoef(pred, exp)[0, 1])
        out["r"], out["r2"] = r, r * r
    return out


def load_system(system: str) -> tuple[Path, pd.DataFrame]:
    """Return (fixed protein path, ligand dataframe with columns lig_id/sdf/pX/exp_dg)."""
    sysdir = WANG_ROOT / system
    csv = sysdir / "protein.csv"
    if not csv.exists():
        raise FileNotFoundError(f"No protein.csv for system '{system}' at {csv}")
    df = pd.read_csv(csv)
    protein = REPO_ROOT / df.iloc[0]["protein"]
    rows = pd.DataFrame(
        {
            "lig_id": [Path(p).stem for p in df["ligand"]],
            "sdf": [str(REPO_ROOT / p) for p in df["ligand"]],
            "pX": df["pX"].astype(float),
            "exp_dg": [exp_dg_from_px(x) for x in df["pX"]],
        }
    )
    return protein, rows


def _report_mmgbsa(rows: list[dict], n_replicas: int, production_ps: float, *, final: bool) -> None:
    """Log running/final correlation of BOTH interaction_energy and mmgbsa_score vs exp."""
    rdf = pd.DataFrame(rows)
    exp = rdf["exp_dg"].to_numpy()
    ie = metrics(rdf["interaction_energy"].to_numpy(), exp)
    mg = metrics(rdf["mmgbsa_score"].to_numpy(), exp)
    if final:
        logger.info("=" * 78)
        logger.info(
            f"FINAL MMGBSA BENCHMARK ({len(rdf)} ligands, {n_replicas}x{production_ps:.0f} ps)"
        )
        logger.info(
            rdf[["lig_id", "exp_dg", "interaction_energy", "protonation_penalty", "mmgbsa_score"]]
            .round(2)
            .to_string(index=False)
        )
        logger.info(f"interaction_energy vs exp ΔG: R2={ie['r2']:.3f}  R={ie['r']:.3f}")
        logger.info(f"mmgbsa_score       vs exp ΔG: R2={mg['r2']:.3f}  R={mg['r']:.3f}")
        logger.info("=" * 78)
    else:
        logger.info(
            f"  RUNNING ({len(rows)} ligands)  "
            f"interaction_energy: R2={ie['r2']:.2f} R={ie['r']:.2f} | "
            f"mmgbsa_score: R2={mg['r2']:.2f} R={mg['r']:.2f}"
        )


def run_mmgbsa_pass(
    system: str,
    protein: Path,
    ligands: pd.DataFrame,
    cache: Path,
    *,
    n_replicas: int,
    production_ps: float,
) -> None:
    """MMGBSA-only benchmark: ``n_replicas`` x ``production_ps`` production per
    ligand, correlating BOTH the raw interaction energy and the
    corrected mmgbsa_score (interaction + protonation penalty) against exp ΔG."""
    from opensqm.md.run_mmgbsa import MMGBSASettings, run_mmgbsa

    results_csv = cache / f"benchmark_{system}_mmgbsa.csv"
    rows_by_id: dict[str, dict] = {}
    if results_csv.exists():
        prev = pd.read_csv(results_csv)
        rows_by_id = {r["lig_id"]: r for r in prev.to_dict("records")}
        logger.info(f"Resuming: {len(rows_by_id)} ligand(s) already in {results_csv}")

    for _, lig in ligands.iterrows():
        lig_id = lig["lig_id"]
        cached = rows_by_id.get(lig_id)
        if cached is not None and pd.notna(cached.get("interaction_energy")):
            logger.info(f"[{lig_id}] cached MMGBSA, skipping")
            continue
        logger.info(
            f"=== {lig_id}  MMGBSA {n_replicas}x{production_ps:.0f}ps  "
            f"(exp ΔG = {lig['exp_dg']:.2f}) ==="
        )
        try:
            result = run_mmgbsa(
                str(protein),
                lig["sdf"],
                output=str(cache / lig_id / "mmgbsa_only"),
                config=MMGBSASettings(
                    production_time=production_ps * unit.picosecond,
                    n_replicas=n_replicas,
                    protomer_ph=7.0,
                    protonation_penalty=3.0 * unit.kilocalories_per_mole,
                ),
            )
            s = result.scores
            rec = {
                "lig_id": lig_id,
                "pX": lig["pX"],
                "exp_dg": lig["exp_dg"],
                "interaction_energy": float(s["interaction_energy"]),
                "interaction_energy_std": float(s["interaction_energy_std"]),
                "protonation_penalty": float(s["protonation_penalty"]),
                "mmgbsa_score": float(s["mmgbsa_score"]),
                "n_replicas": int(s["n_replicas"]),
            }
        except Exception as exc:  # one bad ligand must not kill the benchmark
            logger.exception(f"[{lig_id}] MMGBSA FAILED: {exc}")
            continue
        rows_by_id[lig_id] = rec
        rows = list(rows_by_id.values())
        pd.DataFrame(rows).to_csv(results_csv, index=False)
        logger.info(
            f"[{lig_id}] interaction={rec['interaction_energy']:.2f}"
            f"+/-{rec['interaction_energy_std']:.2f}  penalty={rec['protonation_penalty']:.2f}  "
            f"mmgbsa_score={rec['mmgbsa_score']:.2f}"
        )
        _report_mmgbsa(rows, n_replicas, production_ps, final=False)

    rows = list(rows_by_id.values())
    if rows:
        _report_mmgbsa(rows, n_replicas, production_ps, final=True)
        logger.info(f"Results: {results_csv}")
    else:
        logger.warning("No ligands completed; nothing to report.")


def run_singlepoint_pass(
    system: str,
    protein: Path,
    ligands: pd.DataFrame,
    cache: Path,
    *,
    minimize: bool = False,
) -> None:
    """Single-point MMGBSA benchmark: one interaction-energy evaluation per pose
    (no protomer enumeration, no MD), correlated against exp ΔG.

    The pose is scored against the PDBFixer-protonated protein in GBn2 implicit
    solvent, so this is the fastest possible ranking signal -- seconds per ligand.
    With ``minimize=True`` the complex is relaxed by a local energy minimisation
    (still no MD) before scoring, to relieve steric clashes in the raw pose."""
    from opensqm.md.run_mmgbsa import run_singlepoint

    label = "minimised MMGBSA" if minimize else "single-point MMGBSA"
    suffix = "singlepoint_min" if minimize else "singlepoint"
    results_csv = cache / f"benchmark_{system}_{suffix}.csv"
    rows_by_id: dict[str, dict] = {}
    if results_csv.exists():
        prev = pd.read_csv(results_csv)
        rows_by_id = {r["lig_id"]: r for r in prev.to_dict("records")}
        logger.info(f"Resuming: {len(rows_by_id)} ligand(s) already in {results_csv}")

    for _, lig in ligands.iterrows():
        lig_id = lig["lig_id"]
        cached = rows_by_id.get(lig_id)
        if cached is not None and pd.notna(cached.get("interaction_energy")):
            logger.info(f"[{lig_id}] cached {label}, skipping")
            continue
        logger.info(f"=== {lig_id}  {label}  (exp ΔG = {lig['exp_dg']:.2f}) ===")
        try:
            # protein is the CSV's already-fixed PDB, so skip re-fixing.
            ie = run_singlepoint(str(protein), lig["sdf"], fix_protein=False, minimize=minimize)
        except Exception as exc:  # one bad ligand must not kill the benchmark
            logger.exception(f"[{lig_id}] {label} FAILED: {exc}")
            continue
        rec = {
            "lig_id": lig_id,
            "pX": lig["pX"],
            "exp_dg": lig["exp_dg"],
            "interaction_energy": float(ie),
        }
        rows_by_id[lig_id] = rec
        rows = list(rows_by_id.values())
        pd.DataFrame(rows).to_csv(results_csv, index=False)
        rdf = pd.DataFrame(rows)
        m = metrics(rdf["interaction_energy"].to_numpy(), rdf["exp_dg"].to_numpy())
        logger.info(
            f"[{lig_id}] interaction={ie:.2f}  |  RUNNING ({len(rows)}): "
            f"R2={m['r2']:.2f} R={m['r']:.2f}"
        )

    rows = list(rows_by_id.values())
    if not rows:
        logger.warning("No ligands completed; nothing to report.")
        return
    rdf = pd.DataFrame(rows)
    m = metrics(rdf["interaction_energy"].to_numpy(), rdf["exp_dg"].to_numpy())
    logger.info("=" * 78)
    logger.info(f"FINAL {label.upper()}: {system}  ({len(rdf)} ligands)")
    logger.info(rdf[["lig_id", "exp_dg", "interaction_energy"]].round(2).to_string(index=False))
    logger.info(f"interaction_energy vs exp ΔG: R2={m['r2']:.3f}  R={m['r']:.3f}")
    logger.info("=" * 78)
    logger.info(f"Results: {results_csv}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("system", help="Wang target name, e.g. Tyk2 (dir under data/inputs/Wang/).")
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="Persistent cache/work dir (default: benchmark_runs/<sys>).",
    )
    ap.add_argument(
        "--platform", choices=["cuda", "mps"], default=None, help="Force OpenMM platform."
    )
    ap.add_argument(
        "--singlepoint",
        action="store_true",
        help="Single-point MMGBSA on the input poses (no minimise, no MD); fastest pass.",
    )
    ap.add_argument(
        "--minimize",
        action="store_true",
        help="Like --singlepoint but relax the complex (implicit-solvent minimise, no MD) first.",
    )
    ap.add_argument("--mmgbsa-replicas", type=int, default=3, help="MMGBSA production replicas.")
    ap.add_argument(
        "--mmgbsa-production-ps",
        type=float,
        default=100.0,
        help="MMGBSA production time, ps.",
    )
    args = ap.parse_args()

    set_platform(args.platform)
    protein, ligands = load_system(args.system)
    logger.info(
        f"{args.system}: {len(ligands)} ligands, protein {protein.name}; "
        f"exp ΔG range [{ligands['exp_dg'].min():.2f}, {ligands['exp_dg'].max():.2f}] kcal/mol "
        f"(ΔG = -1 * 'pX' column)"
    )

    cache = Path(args.cache_dir or REPO_ROOT / "benchmark_runs" / args.system)
    cache.mkdir(parents=True, exist_ok=True)

    if args.singlepoint or args.minimize:
        run_singlepoint_pass(args.system, protein, ligands, cache, minimize=args.minimize)
    else:
        run_mmgbsa_pass(
            args.system,
            protein,
            ligands,
            cache,
            n_replicas=args.mmgbsa_replicas,
            production_ps=args.mmgbsa_production_ps,
        )


if __name__ == "__main__":
    main()
