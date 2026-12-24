import argparse
from importlib.metadata import PackageNotFoundError, version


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
                if (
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
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
