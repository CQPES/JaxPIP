"""CLI smoke tests: gen / show / bas2json roundtrip."""

import json

import pytest

from jaxpip.cli.entries import main


def run_cli(capsys, argv):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sys.argv", ["jaxpip"] + argv)
        main()
    return capsys.readouterr().out


def test_gen_and_show_roundtrip(capsys, tmp_path):
    out = str(tmp_path / "MOL_2_1_5.json")
    run_cli(capsys, ["gen", "--mol", "2_1", "--degree", "5", out])

    from jaxpip.basis.msa import generate

    with open(out) as f:
        assert json.load(f) == generate((2, 1), 5)

    out2 = run_cli(capsys, ["show", out])
    assert "num_atoms=3" in out2
    assert "num_poly=34" in out2
    assert "num_flat_mono=56" in out2


def test_gen_default_filename_and_gz(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_cli(capsys, ["gen", "--mol", "4_1", "--degree", "3", "--gz"])
    produced = tmp_path / "MOL_4_1_3.json.gz"
    assert produced.exists()

    import gzip

    with gzip.open(produced, "rt") as f:
        basis = json.load(f)
    assert len(basis) == 30
    assert sum(len(o) for o in basis) == 286


def test_gen_npz_and_show_roundtrip(capsys, tmp_path):
    """gen --npz / .npz output writes flat (B, s); show reads .npz in flat form."""
    import numpy as np

    from jaxpip.basis.msa import generate
    from jaxpip.descriptor import PolynomialDescriptor

    basis = generate((2, 1), 5)
    B_ref = np.asarray([m for orb in basis for m in orb], dtype=np.uint8)
    s_ref = np.repeat(
        np.arange(len(basis)), [len(orb) for orb in basis]
    ).astype(np.int32)

    # --npz flag with an explicit path, and a .npz extension without the flag.
    out_flag = str(tmp_path / "flag.npz")
    run_cli(capsys, ["gen", "--mol", "2_1", "--degree", "5", "--npz", out_flag])
    out_ext = str(tmp_path / "ext.npz")
    run_cli(capsys, ["gen", "--mol", "2_1", "--degree", "5", out_ext])
    for path in (out_flag, out_ext):
        with np.load(path, allow_pickle=False) as z:
            assert z["B"].dtype == np.uint8
            assert z["s"].dtype == np.int32
            np.testing.assert_array_equal(z["B"], B_ref)
            np.testing.assert_array_equal(z["s"], s_ref)
        desc = PolynomialDescriptor.from_file(path)
        assert desc.feature_dim == len(basis)
        info = run_cli(capsys, ["show", path])
        assert "num_atoms=3" in info
        assert "num_poly=34" in info
        assert "num_flat_mono=56" in info
        assert "max_degree=5" in info

    # Default filename with --npz.
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path)
        run_cli(capsys, ["gen", "--mol", "4_1", "--degree", "3", "--npz"])
    produced = tmp_path / "MOL_4_1_3.npz"
    assert produced.exists()
    info = run_cli(capsys, ["show", str(produced)])
    assert "num_atoms=5" in info
    assert "num_poly=30" in info
    assert "num_flat_mono=286" in info

    # show also accepts the alternate key naming.
    alt = str(tmp_path / "alt.npz")
    np.savez(alt, basis_matrix=B_ref, poly_seg_ids=s_ref)
    info = run_cli(capsys, ["show", alt])
    assert "num_poly=34" in info

    # Default JSON behavior is unchanged.
    out_json = str(tmp_path / "plain.json")
    run_cli(capsys, ["gen", "--mol", "2_1", "--degree", "5", out_json])
    with open(out_json) as f:
        assert json.load(f) == basis


def test_convert_all_formats_and_roundtrips(capsys, tmp_path):
    """convert handles .BAS, .json, .json.gz, and .npz with identical fingerprints."""
    import gzip

    import numpy as np

    from jaxpip.basis.msa import generate
    from jaxpip.descriptor import PolynomialDescriptor

    basis = generate((2, 1), 4)
    bas_path = tmp_path / "MOL_2_1_4.BAS"
    lines = []
    for orb_id, orb in enumerate(basis):
        for mono in orb:
            lines.append(f"{orb_id} 1 : {' '.join(str(x) for x in mono)}\n")
    bas_path.write_text("".join(lines))

    # .BAS -> .npz, .BAS -> .json.gz, .json.gz -> .npz, .npz -> .json, .npz -> .json.gz, .json -> .npz
    npz_from_bas = str(tmp_path / "from_bas.npz")
    gz_from_bas = str(tmp_path / "from_bas.json.gz")
    npz_from_gz = str(tmp_path / "from_gz.npz")
    json_from_npz = str(tmp_path / "from_npz.json")
    gz_from_npz = str(tmp_path / "from_npz.json.gz")
    npz_from_json = str(tmp_path / "from_json.npz")
    npz_from_npz = str(tmp_path / "from_npz.npz")

    out = run_cli(capsys, ["convert", str(bas_path), npz_from_bas])
    assert "num_atoms=3" in out and f"num_poly={len(basis)}" in out
    run_cli(capsys, ["convert", str(bas_path), gz_from_bas])
    run_cli(capsys, ["convert", gz_from_bas, npz_from_gz])
    run_cli(capsys, ["convert", npz_from_bas, json_from_npz])
    run_cli(capsys, ["convert", npz_from_bas, gz_from_npz])
    run_cli(capsys, ["convert", json_from_npz, npz_from_json])
    run_cli(capsys, ["convert", npz_from_bas, npz_from_npz])

    with open(json_from_npz) as f:
        assert json.load(f) == basis
    with gzip.open(gz_from_npz, "rt") as f:
        assert json.load(f) == basis

    ref_fp = PolynomialDescriptor.from_file(gz_from_bas)._plan.basis_fingerprint()
    for path in (
        npz_from_bas,
        npz_from_gz,
        json_from_npz,
        gz_from_npz,
        npz_from_json,
        npz_from_npz,
    ):
        desc = PolynomialDescriptor.from_file(path)
        assert desc._plan.basis_fingerprint() == ref_fp
        if path.endswith(".npz"):
            with np.load(path, allow_pickle=False) as z:
                assert set(z.files) == {"B", "s"}
                assert z["B"].dtype == np.uint8
                assert z["s"].dtype == np.int32

    # Alternate .npz key naming converts cleanly back to JSON.
    alt_npz = str(tmp_path / "alt.npz")
    with np.load(npz_from_bas, allow_pickle=False) as z:
        np.savez(alt_npz, basis_matrix=z["B"], poly_seg_ids=z["s"])
    json_from_alt = str(tmp_path / "from_alt.json")
    run_cli(capsys, ["convert", alt_npz, json_from_alt])
    with open(json_from_alt) as f:
        assert json.load(f) == basis

    # Existing bas2json command remains backward-compatible.
    legacy_gz = str(tmp_path / "legacy.json.gz")
    run_cli(capsys, ["bas2json", str(bas_path), legacy_gz, "--gz"])
    assert PolynomialDescriptor.from_file(legacy_gz)._plan.basis_fingerprint() == ref_fp

    # Unsupported formats fail clearly.
    with pytest.raises(ValueError, match="Unsupported input basis format"):
        run_cli(capsys, ["convert", str(tmp_path / "x.txt"), npz_from_bas])
    with pytest.raises(ValueError, match="Unsupported output basis format"):
        run_cli(capsys, ["convert", npz_from_bas, str(tmp_path / "x.npy")])


def test_compress_cli_show_and_convert_guard(capsys, tmp_path):
    """compress writes scpip_reps_v1 .npz, show inspects it, convert rejects it cleanly."""
    import numpy as np

    from jaxpip.descriptor import PolynomialDescriptor

    flat_npz = str(tmp_path / "MOL_3_1_4.npz")
    run_cli(capsys, ["gen", "--mol", "3_1", "--degree", "4", "--npz", flat_npz])

    reps_out = str(tmp_path / "MOL_3_1_4_reps.npz")
    out = run_cli(capsys, ["compress", flat_npz, reps_out])
    assert "scpip_reps_v1" in out
    assert "num_atoms=4" in out

    # Explicit --mol and auto-appended .npz suffix
    reps_out2 = str(tmp_path / "MOL_3_1_4_reps_mol")
    out2 = run_cli(capsys, ["compress", flat_npz, reps_out2, "--mol", "3_1"])
    assert (tmp_path / "MOL_3_1_4_reps_mol.npz").exists()
    assert "num_atoms=4" in out2

    show_out = run_cli(capsys, ["show", reps_out])
    assert "num_atoms=4" in show_out

    desc_flat = PolynomialDescriptor.from_file(flat_npz)
    desc_reps = PolynomialDescriptor.from_file(reps_out)
    xyz = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 1.3, 0.1], [-0.3, 0.2, 1.4]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        np.asarray(desc_reps(xyz)), np.asarray(desc_flat(xyz)), rtol=1e-12, atol=1e-12
    )

    # convert rejects scpip_reps_v1 with a clear ValueError (not a bare KeyError)
    with pytest.raises(ValueError, match="scpip_reps_v1"):
        run_cli(capsys, ["convert", reps_out, str(tmp_path / "out.json")])


def test_scpip_cli_plan_build_reps_and_centered(capsys, tmp_path):
    """jaxpip scpip {plan, build, plan-centered, build-centered} + show integration."""
    from jaxpip.descriptor import PolynomialDescriptor

    out_plan = run_cli(capsys, ["scpip", "plan", "10 8", "--d-max", "5", "--rule", "hub_sc"])
    assert "N_p=243" in out_plan

    flat_out = str(tmp_path / "fh2o_d3")
    out_build = run_cli(
        capsys, ["scpip", "build", "2 1 1", flat_out, "--d-max", "3", "--rule", "hub_sc", "--json"]
    )
    assert "N_p=38" in out_build
    assert (tmp_path / "fh2o_d3.npz").exists()
    assert (tmp_path / "fh2o_d3.json.gz").exists()
    desc_flat = PolynomialDescriptor.from_file(flat_out + ".npz")
    assert desc_flat.feature_dim == 38

    # Zero-mat --reps build for 194-atom C64H130 d=5 (13.8B flat monomials -> KB)
    reps_out = str(tmp_path / "c64h130_d5_hub")
    out_reps = run_cli(
        capsys,
        ["scpip", "build", "64 130", reps_out, "--d-max", "5", "--k-max", "4", "--rule", "hub_sc", "--reps"],
    )
    assert "scpip_reps_v1" in out_reps
    assert "N_p=187" in out_reps
    assert "N_mu=6112425222" in out_reps
    show_reps = run_cli(capsys, ["show", reps_out + ".npz"])
    assert "num_atoms=194" in show_reps and "num_poly=187" in show_reps

    # Centered plan & zero-mat build-centered + show + convert guard
    out_cplan = run_cli(
        capsys, ["scpip", "plan-centered", "1 30 18 30 27", "--d-max", "5", "--k-max", "4"]
    )
    assert "N_p=3060" in out_cplan
    creps_out = str(tmp_path / "c132_d5")
    out_cbuild = run_cli(
        capsys, ["scpip", "build-centered", "1 3 2", creps_out, "--d-max", "5", "--k-max", "4"]
    )
    assert "centered_scpip_reps_v1" in out_cbuild
    show_c = run_cli(capsys, ["show", creps_out + ".npz"])
    assert "num_atoms=6" in show_c
    with pytest.raises(ValueError, match="centered_scpip_reps_v1"):
        run_cli(capsys, ["convert", creps_out + ".npz", str(tmp_path / "bad.json")])

    # --reps cannot be combined with --json
    with pytest.raises(SystemExit) as exc:
        run_cli(capsys, ["scpip", "build", "2 1 1", str(tmp_path / "bad"), "--d-max", "3", "--reps", "--json"])
    assert exc.value.code == 2


def test_nrpip_cli_plan_build_reps_and_guards(capsys, tmp_path):
    """jaxpip nrpip {plan, build} + show + descriptor handoff."""
    import gzip

    import numpy as np

    from jaxpip.descriptor import PolynomialDescriptor

    # Auto-complete plan on H3S (Lu & Li 2016 PES-III: 1 const + 9 NR-PIPs, N_mu = 27)
    out_plan = run_cli(capsys, ["nrpip", "plan", "3 1"])
    assert "N_p=10" in out_plan
    assert "N_mu=27" in out_plan
    assert "ring_complete=True" in out_plan

    # Flat .npz + .json.gz export
    flat_base = str(tmp_path / "h3s_nr")
    out_build = run_cli(capsys, ["nrpip", "build", "H H H S", flat_base, "--json"])
    assert "N_p=10" in out_build
    assert (tmp_path / "h3s_nr.npz").exists()
    assert (tmp_path / "h3s_nr.json.gz").exists()
    with gzip.open(tmp_path / "h3s_nr.json.gz", "rt") as fh:
        inv = json.load(fh)
    assert len(inv) == 10 and inv[0] == [[0, 0, 0, 0, 0, 0]]

    # Zero-mat --reps build on 194-atom C64H130 d=4 k=4
    reps_base = str(tmp_path / "c64h130_d4_nr")
    out_reps = run_cli(
        capsys,
        ["nrpip", "build", "64 130", reps_base, "--d-max", "4", "--k-max", "4", "--reps"],
    )
    assert "scpip_reps_v1" in out_reps
    show_reps = run_cli(capsys, ["show", reps_base + ".npz"])
    assert "num_atoms=194" in show_reps

    # Descriptor parity between flat JSON, flat .npz, and from_nrpip on H3S
    d_json = PolynomialDescriptor.from_file(flat_base + ".json.gz", alpha=1.0)
    d_npz = PolynomialDescriptor.from_file(flat_base + ".npz", alpha=1.0)
    d_mem = PolynomialDescriptor.from_nrpip("3 1", alpha=1.0)
    xyz = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [-0.3, 1.2, 0.1], [0.1, -0.2, 1.4]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.asarray(d_json(xyz)), np.asarray(d_npz(xyz)), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(d_json(xyz)), np.asarray(d_mem(xyz)), rtol=1e-13, atol=1e-13)

    # Error guards: missing --d-max on large group, and --reps + --json
    with pytest.raises(SystemExit) as exc1:
        run_cli(capsys, ["nrpip", "plan", "10 8"])
    assert exc1.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        run_cli(capsys, ["nrpip", "build", "3 1", str(tmp_path / "bad_nr"), "--reps", "--json"])
    assert exc2.value.code == 2
