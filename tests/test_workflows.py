"""Exercise the quick start and the file boundaries between commands."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from experiments import restore
from experiments.paths import ROOT
from experiments.pysr.aggregate import combine
from experiments.search import generate_all_combos, sample_random_combos, tuning_results


def run_module(directory, module, *args, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GRIDFREQ_")}
    env.update(
        GRIDFREQ_OUTPUT_DIR=str(directory),
        GRIDFREQ_NOMINAL_HZ="50",
        GRIDFREQ_EMPIRICAL=str(directory / "synthetic" / "data" / "example.csv"),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(directory / "mpl"),
    )
    result = subprocess.run(
        [sys.executable, "-m", f"experiments.{module}", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if check and result.returncode:
        pytest.fail(result.stdout + result.stderr)
    return result


def test_quick_start_on_50_hz_grid(tmp_path):
    run_module(tmp_path, "synthetic.generate", "--samples", "7200", "--example-csv")
    directory = tmp_path / "synthetic" / "data"
    frame = pd.read_csv(directory / "example.csv")
    assert len(frame) == 7200
    assert json.loads((directory / "ground_truth_params.json").read_text())["nominal_freq_hz"] == 50
    with np.load(directory / "synthetic_with_wiener.npz", allow_pickle=False) as arrays:
        np.testing.assert_allclose(frame.freq, 50 + arrays["omega"] / (2 * np.pi), atol=1e-12)
    duplicate = run_module(
        tmp_path, "synthetic.generate", "--samples", "7200", "--example-csv", check=False
    )
    assert duplicate.returncode and "--overwrite" in duplicate.stderr
    report = run_module(tmp_path, "empirical.inspect_data")
    assert "24" in report.stdout.split("After interpolation and quality flag updates")[1]
    run_module(tmp_path, "analysis.recording")
    stats = json.loads((tmp_path / "figures/recording/summary.json").read_text())
    assert stats["date"] == "2024-01-01"
    assert stats["lag_minutes"] == 119
    assert stats["mean"] == pytest.approx(frame.freq.mean())
    for dataset in ["synthetic", "empirical"]:
        command = f"sindy.{dataset}"
        run_module(tmp_path, command + ".run", "--run-name", "demo", "--end-chunk", "3")
        run_module(tmp_path, command + ".aggregate", "--run-name", "demo")
        folder = tmp_path / dataset / "sindy"
        if dataset == "synthetic":
            folder = folder / "noisy_5min"
        summary = json.loads((folder / "demo" / "aggregated_summary.json").read_text())
        assert summary["total_chunks"] == 4
        assert (
            sum(summary[k] for k in ("stable_chunks", "divergent_chunks", "sim_fail_chunks")) == 4
        )
        assert summary["stable_chunks"] > 0
        assert np.isfinite(summary["sim_rmse_omega_stable"]["mean"])
        assert len(pd.read_csv(folder / "demo" / "all_chunks_combined.csv")) == 4


def test_swing_equation_tutorial(tmp_path):
    run_module(
        tmp_path,
        "synthetic.generate",
        "--paper-coefficients",
        "--samples",
        "3600",
        "--seed",
        "42",
        "--example-csv",
    )
    root = tmp_path / "synthetic"
    params = json.loads((root / "data/ground_truth_params.json").read_text())
    assert params["source"] == "paper_coefficients"
    assert params["n_5min_chunks"] == 12
    assert params["c_1"] == -9.07e-3
    assert params["c_2"] == -1.52e-5
    for args in (["--noiseless"], []):
        run_module(tmp_path, "sindy.synthetic.full", "--samples", "3600", "--sigma", "0", *args)
    summaries = [json.loads(p.read_text()) for p in (root / "sindy/full").glob("summary_*.json")]
    fits = {s["config"]["dataset"]: s for s in summaries}
    for dataset, expected in {
        "synthetic_without_wiener": (-9.10376e-3, -1.52694e-5),
        "synthetic_with_wiener": (-4.04986e-3, -8.58181e-6),
    }.items():
        fit = fits[dataset]
        assert fit["config"]["n_samples"] == 3600
        assert fit["config"]["sigma"] == 0
        assert "theta" in fit["equations"]["d_omega_dt"]
        for term, param, value in zip(["Coeff_Omega", "Coeff_Theta"], ["c_1", "c_2"], expected):
            comparison = fit["ground_truth_comparison"][term]
            assert comparison["ground_truth"] == params[param]
            assert comparison["sindy_value"] == pytest.approx(value, rel=1e-5)
        assert fit["forward_simulation"]["status"] == "diverged"
    assert not list(tmp_path.rglob("*.png"))


@pytest.mark.parametrize("args", [["--sigma", "15"], ["--estimate"]])
def test_paper_coefficients_exclude_other_parameter_sources(tmp_path, args):
    result = run_module(tmp_path, "synthetic.generate", "--paper-coefficients", *args, check=False)
    assert result.returncode == 2 and "--paper-coefficients" in result.stderr
    assert not (tmp_path / "synthetic/data").exists()


def test_reference_views_and_missing_verification_inputs(tmp_path):
    report = run_module(tmp_path, "analysis.table", "--with-baselines")
    assert "74,958" in report.stdout
    assert "0.088290" in report.stdout
    assert "0.212136" in report.stdout
    missing = run_module(tmp_path, "analysis.table", "--verify", check=False)
    assert missing.returncode and "Missing study result" in missing.stderr
    run_module(tmp_path, "analysis.coefficients")
    assert (tmp_path / "figures" / "coefficients.pdf").read_bytes().startswith(b"%PDF")


def test_combining_overlapping_pysr_jobs(tmp_path):
    path = tmp_path / "merged.csv"
    pd.DataFrame(dict(chunk_id=[1, 2], t_start=["a", "b"], loss=[1.0, 2.0])).to_csv(
        tmp_path / "results_chunks_1_3.csv", index=False
    )
    other = tmp_path / "results_chunks_2_3.csv"
    pd.DataFrame(dict(chunk_id=[2], t_start=["b"], loss=[0.1])).to_csv(other, index=False)
    combine(tmp_path, path)
    assert pd.read_csv(path).loss.tolist() == [1.0, 0.1]
    pd.DataFrame(dict(chunk_id=[2], t_start=["c"], loss=[0.0])).to_csv(other, index=False)
    with pytest.raises(ValueError, match="multiple start times"):
        combine(tmp_path, path)


def test_bundled_fits_work_without_git(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    run_module(tmp_path, "restore", "--method", "pysr")
    assert {p.name for p in (tmp_path / "empirical").iterdir()} == {"pysr"}
    assert (tmp_path / "empirical/pysr/archived_coefficients.csv").is_file()
    assert not (tmp_path / "synthetic").exists()
    run_module(tmp_path, "restore", "--dataset", "synthetic")
    synthetic = tmp_path / "synthetic"
    assert len(list(synthetic.rglob("*.csv"))) == 615
    assert len(list(synthetic.rglob("combo_*.json"))) == 105
    assert restore.unpack_fits("synthetic", tmp_path, "pysr") == (4, 0)


def test_damaged_archive_is_rejected_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(restore, "REFERENCE", tmp_path)
    (tmp_path / "empirical").mkdir()
    (tmp_path / "empirical/fits.tar.xz").write_bytes(b"partial download")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore.unpack_fits("empirical", tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_restoration_leaves_existing_runs_intact(tmp_path):
    destination = tmp_path / "synthetic/pysr/noiseless_60min/results_all_combined.csv"
    destination.parent.mkdir(parents=True)
    destination.write_text("custom")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        restore.unpack_fits("synthetic", tmp_path, "pysr")
    assert destination.read_text() == "custom"
    assert list(tmp_path.rglob("*.csv")) == [destination]


def test_pysr_reanalysis_preserves_archives_and_separates_scores(tmp_path):
    root = tmp_path / "empirical" / "pysr"
    root.mkdir(parents=True)
    sample = tmp_path / "synthetic" / "data"
    sample.mkdir(parents=True)
    time = pd.date_range("2024-01-01", periods=300, freq="s")
    pd.DataFrame(dict(timestamp=time, freq=50.02)).to_csv(sample / "example.csv", index=False)
    pd.DataFrame(
        [
            dict(chunk_id=0, t_start=time[0], equation="(x1*x1)*(x1*x1)", loss=0.1, sim_ok=True),
        ]
    ).to_csv(root / "results_all_combined.csv", index=False)
    archive = root / "archived_coefficients.csv"
    archive.write_text("original data\n")
    run_module(tmp_path, "pysr.empirical.recompute")
    assert archive.read_text() == "original data\n"
    assert (root / "results_recomputed_coefs.csv").is_file()
    summary = root / "aggregated_summary.json"
    contents = summary.read_bytes()
    assert json.loads(contents)["stable_chunks"] == 1
    run_module(tmp_path, "pysr.empirical.recompute", "--full-expressions")
    complete = json.loads((root / "full_expression_summary.json").read_text())
    assert complete["representation"] == "expression"
    assert complete["stable_chunks"] == 0
    assert summary.read_bytes() == contents
    run_module(tmp_path, "pysr.empirical.six_term")
    assert json.loads((root / "six_term_summary.json").read_text())["stable_chunks"] == 1


def test_seeded_grid_index_order():
    space = dict(a=[0, 1, 2], b=["A", "B", "C"])
    assert generate_all_combos(space)[1] == dict(a=0, b="B")
    assert sample_random_combos(space, 3) == [dict(a=1, b="A"), dict(a=0, b="A"), dict(a=2, b="B")]


@pytest.mark.parametrize("first_label", [0, 1])
def test_local_and_slurm_tuning_have_identical_task_ids(tmp_path, first_label):
    local, array = tmp_path / "local", tmp_path / "array"
    local.mkdir()
    array.mkdir()
    table = pd.DataFrame(
        dict(Combo_Index=[first_label, first_label + 1], Mean_RMSE_Omega=[0.01, 0.03])
    )
    table.to_csv(local / "hp_tuning_20260101_120000.csv", index=False)
    for i in range(2):
        table.iloc[[i]].to_csv(array / f"hp_tuning_combo_{i:03d}.csv", index=False)
    # A previous aggregate must never be treated as another tuning result.
    table.to_csv(array / "hp_tuning_study_all.csv", index=False)
    local_df, _ = tuning_results(local, first_label=first_label)
    array_df, _ = tuning_results(array, first_label=first_label)
    pd.testing.assert_frame_equal(local_df, array_df)
    assert array_df.Task_ID.tolist() == [0, 1]


@pytest.mark.skipif(not shutil.which("bash"), reason="Slurm launcher uses Bash")
@pytest.mark.parametrize("method,exclusive", [("pysr", True), ("sindy", False), ("svise", False)])
def test_slurm_index_ranges_cover_each_window_once(tmp_path, method, exclusive):
    fake = tmp_path / "print_arguments"
    fake.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n")
    fake.chmod(0o755)
    launcher = ROOT / "slurm" / "run.sh"
    env = dict(
        os.environ,
        PYTHON=str(fake),
        SLURM_ARRAY_TASK_MIN="3",
        SLURM_ARRAY_TASK_MAX="5",
        SLURM_ARRAY_TASK_COUNT="3",
        SLURM_SUBMIT_DIR=str(ROOT),
    )
    covered = []
    for task in range(3, 6):
        env["SLURM_ARRAY_TASK_ID"] = str(task)
        args = subprocess.check_output(
            ["bash", launcher, "chunks", "10", method + ".empirical.run"], text=True, env=env
        ).splitlines()
        assert args[:3] == ["-u", "-m", "experiments." + method + ".empirical.run"]
        start = int(args[args.index("--start-chunk") + 1])
        stop = int(args[args.index("--end-chunk") + 1])
        covered.extend(range(start, stop + (not exclusive)))
        tuning = subprocess.check_output(
            ["bash", launcher, "tune", method + ".empirical.tune"], text=True, env=env
        ).splitlines()
        assert tuning[tuning.index("--combo-index") + 1] == str(task - 3)
    assert covered == list(range(10))
    env["SLURM_ARRAY_TASK_MAX"] = "9"
    bad = subprocess.run(
        ["bash", launcher, "chunks", "10", method + ".empirical.run"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode and "contiguous" in bad.stderr


def test_paper_hour_replays_without_training(tmp_path):
    result = run_module(tmp_path, "synthetic.paper_hour")
    assert '"c_omega": -0.009471' in result.stdout
    assert '"sim_status": "diverged"' in result.stdout
    path = tmp_path / "synthetic" / "paper_hour" / "synthetic_with_wiener.npz"
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays["omega"].shape == arrays["theta"].shape == (3600,)
    run_module(tmp_path, "synthetic.paper_hour")
    np.savez(path, omega=np.ones(3600), theta=np.zeros(3600))
    conflict = run_module(tmp_path, "synthetic.paper_hour", check=False)
    assert conflict.returncode and "Refusing to overwrite" in conflict.stderr


def test_failed_fit_does_not_count_as_stable(tmp_path):
    folder = tmp_path / "synthetic" / "data"
    folder.mkdir(parents=True)
    file = folder / "example.csv"
    pd.DataFrame(
        dict(timestamp=pd.date_range("2024-01-01", periods=300, freq="s"), freq=50.0)
    ).to_csv(file, index=False)
    run_module(
        tmp_path,
        "sindy.empirical.run",
        "--run-name",
        "constant",
        "--degree",
        "2",
        "--threshold",
        "1e-10",
    )
    run_module(tmp_path, "sindy.empirical.aggregate", "--run-name", "constant")
    out = tmp_path / "empirical" / "sindy" / "constant"
    summary = json.loads((out / "aggregated_summary.json").read_text())
    assert summary["config"]["degree"] == 2
    assert summary["stable_chunks"] == 0 and summary["sim_fail_chunks"] == 1
