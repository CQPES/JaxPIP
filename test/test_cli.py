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
