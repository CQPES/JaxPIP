import argparse
import re
import sys
from importlib.metadata import PackageNotFoundError, version


def _parse_scpip_schedule(text: str) -> dict[int, int]:
    """Parse ``"2:6,3:5,4:4"`` into ``{2: 6, 3: 5, 4: 4}``."""
    out: dict[int, int] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        out[int(k)] = int(v)
    return out


def _fmt_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{n} B"


def _add_scpip_global_args(parser: argparse.ArgumentParser) -> None:
    from jaxpip.basis.scpip.filters import RULES

    parser.add_argument(
        "spec",
        help=(
            'Stoichiometry: element counts ("2 1 1", "2_1_1") or element '
            'symbols ("H H O F"); same-element atoms must be contiguous'
        ),
    )
    parser.add_argument(
        "--rule",
        default="hub_sc",
        choices=list(RULES),
        help="structural rule (default: hub_sc)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--d-max", type=int, help="uniform max total degree")
    group.add_argument(
        "--d-max-by-k",
        type=_parse_scpip_schedule,
        help='degree-by-body-order schedule, e.g. "2:6,3:5,4:4"',
    )
    parser.add_argument(
        "--k-max", type=int, default=None, help="max body order (with --d-max)"
    )


def _add_scpip_centered_args(parser: argparse.ArgumentParser) -> None:
    from jaxpip.basis.scpip.centered import CENTERED_RULES

    parser.add_argument(
        "spec",
        help='Cluster counts with singleton center first, e.g. "1 4 2" or "1_35_18"',
    )
    parser.add_argument(
        "--rule",
        default="connected",
        choices=list(CENTERED_RULES),
        help="centered structural rule (default: connected)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--d-max", type=int, help="uniform max total degree")
    group.add_argument(
        "--d-max-by-k",
        type=_parse_scpip_schedule,
        help='degree-by-body-order schedule, e.g. "2:5,3:4,4:3"',
    )
    parser.add_argument(
        "--k-max", type=int, default=None, help="max body order (with --d-max)"
    )
    parser.add_argument(
        "--max-chords",
        type=int,
        default=None,
        help="optional cap on rim chords (edges not incident to center 0)",
    )


def _add_nrpip_args(parser: argparse.ArgumentParser) -> None:
    from jaxpip.basis.nrpip import NRPIP_PREFERENCES

    parser.add_argument(
        "spec",
        help=(
            'Stoichiometry: element counts ("3 1", "3_1") or element '
            'symbols ("H H H S"); same-element atoms must be contiguous'
        ),
    )
    parser.add_argument(
        "--d-max",
        type=int,
        default=None,
        help="max total degree (optional for small groups N <= 5, |G| <= 24)",
    )
    parser.add_argument(
        "--k-max",
        type=int,
        default=None,
        help="optional max body order filter on surviving NR-PIP generators",
    )
    parser.add_argument(
        "--prefer",
        default="elementary",
        choices=list(NRPIP_PREFERENCES),
        help="generator selection priority (default: elementary)",
    )


def get_version() -> str:
    try:
        return version("jaxpip")
    except PackageNotFoundError:
        return "unknown-dev"


def main() -> None:
    current_version = get_version()

    parser = argparse.ArgumentParser(
        prog="jaxpip",
        description="Permutation Invariant Polynomials (PIPs) in JAX.",
    )

    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {current_version}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        help="Sub-commands",
    )

    bas2json_parser = subparsers.add_parser(
        "bas2json",
        help="Convert MSA .BAS to JaxPIP .json",
    )

    bas2json_parser.add_argument(
        "bas_file",
        help="Path to MSA .BAS file",
    )

    bas2json_parser.add_argument(
        "json_file",
        nargs="?",
        help="Output path (optional)",
    )

    bas2json_parser.add_argument(
        "--gz",
        action="store_true",
        help="Compress with gzip",
    )

    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert a basis file between .BAS, .json, .json.gz, and .npz",
    )

    convert_parser.add_argument(
        "input_file",
        help="Input basis file (.BAS, .json, .json.gz, or .npz)",
    )

    convert_parser.add_argument(
        "output_file",
        help="Output basis file (.json, .json.gz, or .npz)",
    )

    compress_parser = subparsers.add_parser(
        "compress",
        help="Compress a .json, .json.gz, or flat .npz basis into scpip_reps_v1 .npz",
    )

    compress_parser.add_argument(
        "input_file",
        help="Input basis file (.json, .json.gz, or flat .npz)",
    )

    compress_parser.add_argument(
        "output_file",
        help="Output scpip_reps_v1 .npz path (.npz appended if missing)",
    )

    compress_parser.add_argument(
        "--mol",
        default=None,
        metavar="COUNTS",
        help="Optional contiguous element counts, e.g. --mol 10_8 (inferred if omitted)",
    )

    show_parser = subparsers.add_parser(
        "show",
        help="Show JaxPIP basis info",
    )

    show_parser.add_argument(
        "basis_file", help="Path to JaxPIP basis file, .json, .json.gz, or .npz"
    )

    gen_parser = subparsers.add_parser(
        "gen",
        help="Generate an MSA PIP basis directly (no .BAS / MSA binary)",
    )

    gen_parser.add_argument(
        "--mol",
        required=True,
        metavar="COUNTS",
        help="Atoms per element, e.g. --mol 2_1 for H2O, --mol 4_1 for CH4",
    )

    gen_parser.add_argument(
        "--degree",
        required=True,
        type=int,
        help="Maximum total polynomial degree",
    )

    gen_parser.add_argument(
        "json_file",
        nargs="?",
        help="Output path (optional; .json, .json.gz, or .npz)",
    )

    gen_parser.add_argument(
        "--gz",
        action="store_true",
        help="Compress with gzip",
    )

    gen_parser.add_argument(
        "--npz",
        action="store_true",
        help="Write a compressed flat .npz basis (B uint8, s int32) instead of JSON",
    )

    scpip_parser = subparsers.add_parser(
        "scpip",
        help="Global and centered Spoke-Chord PIP (SC-PIP) planner & generator",
    )
    scpip_sub = scpip_parser.add_subparsers(
        dest="scpip_command",
        required=True,
        help="SC-PIP sub-commands",
    )

    scpip_plan = scpip_sub.add_parser(
        "plan",
        help="exact dry-run for a Global SC-PIP basis (N_p / N_mu / memory, no allocation)",
    )
    _add_scpip_global_args(scpip_plan)

    scpip_build = scpip_sub.add_parser(
        "build",
        help="build a Global SC-PIP basis and export flat .npz, JSON, or zero-mat --reps .npz",
    )
    _add_scpip_global_args(scpip_build)
    scpip_build.add_argument("out", help="output path (.npz appended if missing)")
    scpip_build.add_argument(
        "--reps",
        action="store_true",
        help=(
            "export zero-materialization scpip_reps_v1 .npz (CSR orbit "
            "representatives only, skipping flat (B, s) allocation)"
        ),
    )
    scpip_build.add_argument(
        "--json",
        action="store_true",
        help="also write JaxPIP InvariantBasis JSON (.json.gz) next to the .npz",
    )
    scpip_build.add_argument(
        "--max-rows",
        type=int,
        default=50_000_000,
        help="guard threshold on N_mu before flat allocation (default: 50000000)",
    )
    scpip_build.add_argument(
        "--compresslevel",
        type=int,
        default=9,
        choices=range(10),
        metavar="{0..9}",
        help="gzip compression level for --json output (default: 9)",
    )

    scpip_plan_c = scpip_sub.add_parser(
        "plan-centered",
        help="exact dry-run for a centered local-cluster SC-PIP basis, no allocation",
    )
    _add_scpip_centered_args(scpip_plan_c)

    scpip_build_c = scpip_sub.add_parser(
        "build-centered",
        help="build zero-materialization centered_scpip_reps_v1 .npz for JaxPIPEMP",
    )
    _add_scpip_centered_args(scpip_build_c)
    scpip_build_c.add_argument("out", help="output path (.npz appended if missing)")

    nrpip_parser = subparsers.add_parser(
        "nrpip",
        help="Non-Redundant single-orbit PIP (NR-PIP) planner & generator",
    )
    nrpip_sub = nrpip_parser.add_subparsers(
        dest="nrpip_command",
        required=True,
        help="NR-PIP sub-commands",
    )

    nrpip_plan = nrpip_sub.add_parser(
        "plan",
        help="exact dry-run for an NR-PIP basis (Molien & NR counts, no allocation)",
    )
    _add_nrpip_args(nrpip_plan)

    nrpip_build = nrpip_sub.add_parser(
        "build",
        help="build an NR-PIP basis and export flat .npz, JSON, or zero-mat --reps .npz",
    )
    _add_nrpip_args(nrpip_build)
    nrpip_build.add_argument("out", help="output path (.npz appended if missing)")
    nrpip_build.add_argument(
        "--reps",
        action="store_true",
        help=(
            "export zero-materialization scpip_reps_v1 .npz (CSR orbit "
            "representatives only, skipping flat (B, s) allocation)"
        ),
    )
    nrpip_build.add_argument(
        "--json",
        action="store_true",
        help="also write JaxPIP InvariantBasis JSON (.json.gz) next to the .npz",
    )
    nrpip_build.add_argument(
        "--max-rows",
        type=int,
        default=50_000_000,
        help="guard threshold on N_mu before flat allocation (default: 50000000)",
    )
    nrpip_build.add_argument(
        "--compresslevel",
        type=int,
        default=9,
        choices=range(10),
        metavar="{0..9}",
        help="gzip compression level for --json output (default: 9)",
    )

    args = parser.parse_args()

    if args.command == "bas2json":
        from jaxpip.basis import get_basis_info
        from jaxpip.utils import bas2json

        target_path = args.json_file

        if not target_path:
            target_path = args.bas_file.rsplit(".", 1)[0] + ".json"
            if args.gz and not target_path.endswith(".gz"):
                target_path += ".gz"

        basis_set = bas2json(
            bas_file=args.bas_file,
            json_file=target_path,
            gz=args.gz,
        )

        print(f"Converted JaxPIP basis: {target_path}")

        basis_info = get_basis_info(basis_set)

        print(basis_info)
    elif args.command == "convert":
        from jaxpip.utils import convert_basis

        basis_info = convert_basis(
            input_file=args.input_file,
            output_file=args.output_file,
        )

        print(f"Converted JaxPIP basis: {args.output_file}")
        print(basis_info)
    elif args.command == "compress":
        from jaxpip.basis import compress_basis_to_reps

        counts = (
            [int(x) for x in args.mol.replace(",", "_").split("_")]
            if args.mol is not None
            else None
        )
        target_path = args.output_file
        if not target_path.endswith(".npz"):
            target_path += ".npz"
        basis_info = compress_basis_to_reps(
            src_path=args.input_file,
            dst_path=target_path,
            counts=counts,
        )
        print(f"Compressed JaxPIP basis (scpip_reps_v1): {target_path}")
        print(basis_info)
    elif args.command == "show":
        if args.basis_file.endswith(".npz"):
            import math

            import numpy as np

            from jaxpip.descriptor._validation import _validate_flat_basis
            from jaxpip.types import BasisInfo

            with np.load(args.basis_file, allow_pickle=False) as z:
                keys = z.files
                if "format" in keys and str(z["format"]) == "centered_scpip_reps_v1":
                    counts = [int(c) for c in np.asarray(z["cluster_counts"]).tolist()]
                    orbit_sizes = np.asarray(z["orbit_sizes"], dtype=np.int64)
                    poly_deg = np.asarray(z["poly_degree"], dtype=np.uint8)
                    basis_info = BasisInfo(
                        num_atoms=sum(counts),
                        num_flat_mono=int(orbit_sizes.sum()),
                        num_poly=int(orbit_sizes.shape[0]),
                        max_degree=int(poly_deg.max()) if poly_deg.size else 0,
                    )
                    print(basis_info)
                elif (
                    ("format" in keys and str(z["format"]) == "scpip_reps_v1")
                    or ("rep_offsets" in keys and "rep_edges" in keys)
                ):
                    counts = [int(c) for c in np.asarray(z["counts"]).tolist()]
                    orbit_lens = np.asarray(z["orbit_lens"], dtype=np.int64)
                    rep_offsets = np.asarray(z["rep_offsets"], dtype=np.int64)
                    rep_exps = np.asarray(z["rep_exps"], dtype=np.uint8)
                    n_orb = int(orbit_lens.shape[0])
                    if "poly_of_orbit" in keys:
                        n_poly = int(np.asarray(z["poly_of_orbit"]).max()) + 1
                    else:
                        n_poly = n_orb
                    max_deg = max(
                        (
                            int(rep_exps[rep_offsets[i] : rep_offsets[i + 1]].sum())
                            for i in range(n_orb)
                        ),
                        default=0,
                    )
                    basis_info = BasisInfo(
                        num_atoms=sum(counts),
                        num_flat_mono=int(orbit_lens.sum()),
                        num_poly=n_poly,
                        max_degree=max_deg,
                    )
                    print(basis_info)
                else:
                    b_key = "B" if "B" in keys else "basis_matrix"
                    s_key = "s" if "s" in keys else "poly_seg_ids"
                    if b_key not in keys or s_key not in keys:
                        raise KeyError(
                            "expected keys ('B', 's') or "
                            f"('basis_matrix', 'poly_seg_ids'), got {keys}"
                        )
                    B, s = _validate_flat_basis(z[b_key], z[s_key])

                    # Compute the info directly in flat form (no nested list expansion).
                    num_dist = int(B.shape[1])
                    basis_info = BasisInfo(
                        num_atoms=(1 + math.isqrt(1 + 8 * num_dist)) // 2,
                        num_flat_mono=int(B.shape[0]),
                        num_poly=int(s.max()) + 1,
                        max_degree=int(B.sum(axis=1, dtype=np.int32).max()),
                    )
                    print(basis_info)
        else:
            from jaxpip.basis import get_basis_info, load_basis

            basis_set = load_basis(args.basis_file)
            basis_info = get_basis_info(basis_set)

            print(basis_info)
    elif args.command == "gen":
        import gzip
        import json as json_lib

        from jaxpip.basis import get_basis_info
        from jaxpip.basis.msa import generate

        counts = [int(x) for x in args.mol.replace(",", "_").split("_")]
        basis_set = generate(counts, args.degree)

        target_path = args.json_file
        use_npz = bool(args.npz) or (target_path or "").endswith(".npz")
        if not target_path:
            label = "MOL_" + "_".join(str(c) for c in counts)
            ext = ".npz" if use_npz else ".json"
            target_path = f"{label}_{args.degree}{ext}"

        if use_npz:
            import numpy as np

            from jaxpip.basis import flatten_basis

            if not target_path.endswith(".npz"):
                target_path += ".npz"
            exponents, segments = flatten_basis(basis_set)
            np.savez_compressed(
                target_path,
                B=np.asarray(exponents, dtype=np.uint8),
                s=np.asarray(segments, dtype=np.int32),
            )
        else:
            if args.gz and not target_path.endswith(".gz"):
                target_path += ".gz"

            if target_path.endswith(".json.gz"):
                with gzip.open(target_path, "wt") as f:
                    json_lib.dump(basis_set, f)
            else:
                with open(target_path, "w") as f:
                    json_lib.dump(basis_set, f)

        print(f"Generated JaxPIP basis: {target_path}")

        basis_info = get_basis_info(basis_set)

        print(basis_info)
    elif args.command == "scpip":
        from jaxpip.basis.scpip import (
            build_centered_orbit_reps,
            build_global_sc_pip,
            build_orbit_reps,
            plan_centered_sc_pip,
            plan_global_sc_pip,
            save_basis_json,
            save_basis_npz,
            save_centered_reps_npz,
            save_reps_npz,
        )

        kwargs = dict(
            d_max=args.d_max,
            k_max=args.k_max,
            d_max_by_k=args.d_max_by_k,
            rule=args.rule,
        )
        try:
            if args.scpip_command == "plan":
                plan = plan_global_sc_pip(args.spec, **kwargs)
                print(
                    f"Global SC-PIP plan: rule={plan.rule}  spec={args.spec!r}  "
                    f"N={plan.N}  N_d={plan.N_d}"
                )
                print(
                    f"N_p={plan.N_p}  N_mu={plan.N_mu}  "
                    f"B (uint8) ~ {_fmt_bytes(plan.estimated_B_bytes)}"
                )
                if plan.N_p > 2**31 - 1:
                    print("warning: N_p exceeds the int32 segment-id range", file=sys.stderr)
                for row in plan.breakdown:
                    print(
                        f"  k={row['k']}  stoich={row['stoichiometry']}  "
                        f"partition={row['partition']}  n_p={row['n_p']}  "
                        f"n_comb={row['n_comb']}  rows={row['n_rows']}"
                    )
            elif args.scpip_command == "plan-centered":
                cplan = plan_centered_sc_pip(
                    args.spec, max_chords=args.max_chords, **kwargs
                )
                print(
                    f"Centered SC-PIP plan: rule={cplan.rule}  spec={args.spec!r}  "
                    f"n_cluster={cplan.n_cluster}  n_pairs={cplan.n_pairs}  "
                    f"max_chords={cplan.max_chords}"
                )
                print(
                    f"N_p={cplan.N_p}  N_mu={cplan.N_mu}  "
                    f"eff_degree={cplan.eff_degree}  "
                    f"edge_idx (int32) ~ {_fmt_bytes(cplan.estimated_edge_idx_bytes)}"
                )
                for row in cplan.breakdown:
                    print(
                        f"  k={row['k']}  stoich={row['stoichiometry']}  "
                        f"partition={row['partition']}  n_p={row['n_p']}  "
                        f"n_comb={row['n_comb']}  rows={row['n_rows']}"
                    )
            elif args.scpip_command == "build-centered":
                creps = build_centered_orbit_reps(
                    args.spec, max_chords=args.max_chords, **kwargs
                )
                out_path = save_centered_reps_npz(args.out, creps)
                print(
                    f"saved {out_path}  (centered_scpip_reps_v1, N_p={creps.N_p}, "
                    f"N_mu={creps.N_mu}, rule={creps.rule})"
                )
            else:
                if args.reps and args.json:
                    raise ValueError(
                        "--reps cannot be combined with --json "
                        "(scpip_reps_v1 avoids flat (B, s) expansion)"
                    )
                if args.reps:
                    reps = build_orbit_reps(args.spec, **kwargs)
                    npz_path = save_reps_npz(args.out, reps)
                    print(
                        f"saved {npz_path}  (scpip_reps_v1, N_p={reps.N_p}, "
                        f"N_mu={reps.N_mu}, rule={reps.rule})"
                    )
                else:
                    basis = build_global_sc_pip(
                        args.spec, max_rows=args.max_rows, **kwargs
                    )
                    npz_path = save_basis_npz(args.out, basis)
                    print(
                        f"saved {npz_path}  (N_p={basis.N_p}, N_mu={basis.N_mu}, "
                        f"rule={basis.rule})"
                    )
                    if args.json:
                        json_path = re.sub(r"\.npz$", "", npz_path) + ".json.gz"
                        json_path = save_basis_json(
                            json_path, basis, gz=True, compresslevel=args.compresslevel
                        )
                        print(f"saved {json_path}  (JaxPIP InvariantBasis)")
        except (ValueError, OverflowError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2)
    elif args.command == "nrpip":
        from jaxpip.basis.nrpip import (
            build_nrpip,
            build_nrpip_reps,
            plan_nrpip,
            save_basis_json,
            save_basis_npz,
            save_reps_npz,
        )

        nr_kwargs = dict(
            d_max=args.d_max,
            k_max=args.k_max,
            prefer=args.prefer,
        )
        try:
            if args.nrpip_command == "plan":
                plan = plan_nrpip(args.spec, **nr_kwargs)
                print(
                    f"NR-PIP plan: prefer={plan.prefer}  spec={args.spec!r}  "
                    f"N={plan.N}  N_d={plan.N_d}  d_max={plan.d_max}  "
                    f"eff_d_max={plan.eff_d_max}  k_max={plan.k_max}  "
                    f"ring_complete={plan.is_ring_complete}"
                )
                print(
                    f"N_p={plan.N_p}  N_mu={plan.N_mu}  "
                    f"B (uint8) ~ {_fmt_bytes(plan.estimated_B_bytes)}"
                )
                if plan.N_p > 2**31 - 1:
                    print("warning: N_p exceeds the int32 segment-id range", file=sys.stderr)
                for deg in range(1, plan.d_max + 1):
                    print(
                        f"  d={deg}  full_orbits={plan.per_degree_full[deg]}  "
                        f"nr_orbits={plan.per_degree_nr[deg]}"
                    )
            else:
                if args.reps and args.json:
                    raise ValueError(
                        "--reps cannot be combined with --json "
                        "(scpip_reps_v1 avoids flat (B, s) expansion)"
                    )
                if args.reps:
                    reps = build_nrpip_reps(args.spec, **nr_kwargs)
                    npz_path = save_reps_npz(args.out, reps)
                    print(
                        f"saved {npz_path}  (scpip_reps_v1, N_p={reps.N_p}, "
                        f"N_mu={reps.N_mu}, rule={reps.rule})"
                    )
                else:
                    basis = build_nrpip(
                        args.spec, max_rows=args.max_rows, **nr_kwargs
                    )
                    npz_path = save_basis_npz(args.out, basis)
                    print(
                        f"saved {npz_path}  (N_p={basis.N_p}, N_mu={basis.N_mu}, "
                        f"rule={basis.rule})"
                    )
                    if args.json:
                        json_path = re.sub(r"\.npz$", "", npz_path) + ".json.gz"
                        json_path = save_basis_json(
                            json_path, basis, gz=True, compresslevel=args.compresslevel
                        )
                        print(f"saved {json_path}  (JaxPIP InvariantBasis)")
        except (ValueError, OverflowError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
