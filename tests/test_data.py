"""Exercise the data contracts without access to any grid measurements."""

import numpy as np
import pandas as pd
import pytest

from experiments import paths
from experiments.empirical import data
from experiments.synthetic.data import load_synthetic_data, load_trace, prepare_synthetic_chunk
from experiments.synthetic.generate import paper_parameters, saved_parameters, simulate
from experiments.synthetic.pointwise import compute_pointwise_error


def frame(count=900):
    index = pd.date_range("2024-01-01 09:00:00", periods=count, freq="s")
    return pd.DataFrame({"freq": 60 + np.arange(count) / 10000, "QI": 0}, index=index)


def test_recording_path_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "DATA", tmp_path)
    monkeypatch.delenv("GRIDFREQ_EMPIRICAL", raising=False)
    with pytest.raises(FileNotFoundError, match="GRIDFREQ_EMPIRICAL"):
        data.read_recording()
    frame(300).to_parquet(tmp_path / "recording.parquet")
    assert len(data.read_recording()) == 300
    frame(600).to_csv(tmp_path / "recording.csv", index_label="timestamp")
    assert len(data.read_recording()) == 600
    other = tmp_path / "custom.parquet"
    frame(900).rename_axis("timestamp").reset_index().to_parquet(other, index=False)
    monkeypatch.setenv("GRIDFREQ_EMPIRICAL", str(other))
    assert len(data.read_recording()) == 900
    assert len(data.read_recording(tmp_path / "recording.csv")) == 600


def test_gap_rules_and_window_ids(tmp_path):
    recording = frame()
    recording.iloc[1, 1] = 2
    recording.iloc[10:20, 0] = np.nan
    recording.iloc[310:321, 0] = np.nan
    file = tmp_path / "test.parquet"
    recording.to_parquet(file)
    raw = data.read_recording(file)
    assert len(data.valid_rows(raw)) == 878
    prepared = data.load_data(file)
    assert prepared.freq.isna().sum() == 1
    assert prepared.QI.iloc[1] == 0
    assert prepared.QI.iloc[320] == 2
    assert prepared.freq.iloc[15] == pytest.approx(60.0015)
    chunks = data.get_all_valid_chunks(prepared)
    assert [time for time, _ in chunks] == list(recording.index[[0, 600]])
    table = pd.DataFrame({"Chunk_Index": [1], "Chunk_Start_Time": [recording.index[600]]})
    data.check_alignment(table, chunks)
    table.loc[0, "Chunk_Start_Time"] = recording.index[300]
    with pytest.raises(ValueError, match="does not match"):
        data.check_alignment(table, chunks)


def test_clock_windows_and_tuning_pool():
    recording = frame(3900).iloc[1:]
    windows = data.get_all_valid_chunks(recording)
    assert windows[0][0].minute == 5
    assert len(windows) == 12
    pool = data.get_valid_chunks_9_to_10(recording, max_chunks=300)
    assert len(pool) == 11
    assert max(window.index.max().hour for window in pool) == 9
    first = data.get_valid_chunks_9_to_10(recording, max_chunks=3, seed=5)
    second = data.get_valid_chunks_9_to_10(recording, max_chunks=3, seed=5)
    assert [w.index[0] for w in first] == [w.index[0] for w in second]


@pytest.mark.parametrize(
    ("timestamps", "reason"),
    [
        (["00:00:01", "00:00:01"], "sorted and unique"),
        (["00:00:01", "00:00:00"], "sorted and unique"),
        (["00:00:00.500", "00:00:01.500"], "whole seconds"),
        (["00:00:00+00:00", "00:00:01+00:00"], "time zone"),
    ],
)
def test_bad_timestamps(tmp_path, timestamps, reason):
    path = tmp_path / "data.csv"
    pd.DataFrame(dict(timestamp=["2024-01-01 " + s for s in timestamps], freq=[60, 60])).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match=reason):
        data.read_recording(path)


def test_missing_seconds_are_not_fabricated(tmp_path):
    path = tmp_path / "gap.csv"
    frame(301).drop(pd.Timestamp("2024-01-01 09:03:00")).to_csv(path, index_label="timestamp")
    with pytest.raises(ValueError, match="No complete"):
        data.get_all_valid_chunks(data.load_data(path))


@pytest.mark.parametrize("nominal", [0.0, 50.0, 60.0])
def test_frequency_conversion_and_phase_reset(monkeypatch, nominal):
    monkeypatch.setattr(data, "NOMINAL_HZ", nominal)
    chunk = pd.DataFrame({"freq": [nominal + 0.125, nominal - 0.125, nominal]})
    time, state, raw = data.prepare_data(chunk, sigma=0)
    np.testing.assert_array_equal(time, [0, 1, 2])
    np.testing.assert_allclose(raw, [np.pi / 4, -np.pi / 4, 0])
    np.testing.assert_allclose(state[:, 0], [np.pi / 4, 0, 0])
    np.testing.assert_array_equal(state[:, 1], raw)


def test_archived_model_and_dispatch():
    params = dict(saved_parameters(60), t_final=43201)
    assert params["c_1"] * params["c_2_decay"] == pytest.approx(params["c_2"])
    omega, theta, forcing = simulate(params, False)
    np.testing.assert_allclose(
        omega[[0, 1, 7, 299, 7199]],
        [
            -0.013826430117118465,
            -0.008153051193551584,
            0.02482562352136048,
            0.46363337796410803,
            1.1092919052768657e-7,
        ],
        rtol=1e-10,
    )
    np.testing.assert_allclose(theta[1:], theta[:-1] + omega[:-1], rtol=1e-12)
    np.testing.assert_array_equal(
        np.sign(forcing[[1, 21599, 21600, 43199, 43200]]), [1, 1, -1, -1, 1]
    )
    noisy, phase, _ = simulate(params, True)
    np.testing.assert_allclose(
        noisy[[0, 1, 7, 299, 7199]],
        [
            -0.013826430117118465,
            0.00849858766655717,
            0.06155971053724353,
            0.4852054430872293,
            0.025668771719343737,
        ],
        rtol=1e-11,
    )
    assert phase[0] == theta[0]


def test_swing_equation_euler_maruyama_steps():
    params = dict(paper_parameters(), t_final=3600, seed=42)
    assert params["c_1"] == -9.07e-3
    assert params["c_2"] == -1.52e-5
    assert params["c_1"] * params["c_2_decay"] == pytest.approx(params["c_2"])
    assert params["delta_t"] == 1
    defaults = saved_parameters(60)
    assert params["Delta_P"] == defaults["Delta_P"]
    assert params["epsilon"] == defaults["epsilon"]

    # Both traces use the same starting state and the same one-hour dispatch.
    rng = np.random.RandomState(42)
    initial = rng.normal(size=2) / 10
    increments = rng.normal(size=3600)[1:]
    for noisy in (False, True):
        omega, theta, driving = simulate(params, noisy)
        np.testing.assert_array_equal([theta[0], omega[0]], initial)
        np.testing.assert_array_equal(driving[1:], params["Delta_P"])
        np.testing.assert_allclose(theta[1:], theta[:-1] + omega[:-1], atol=1e-13, rtol=0)
        drift = -9.07e-3 * omega[:-1] - 1.52e-5 * theta[:-1] + params["Delta_P"]
        diffusion = params["epsilon"] * increments if noisy else 0
        np.testing.assert_allclose(np.diff(omega), drift + diffusion, atol=1e-15, rtol=0)


def test_filtered_windows_keep_their_original_ids(tmp_path):
    path = tmp_path / "simulation.npz"
    np.savez(
        path, omega=np.r_[np.zeros(300), np.linspace(-0.1, 0.1, 300), 0.1], theta=np.arange(601)
    )
    [chunk] = load_synthetic_data(path, 300, min_omega_std=1e-4)
    assert chunk["chunk_index"] == 1
    _, state, _ = prepare_synthetic_chunk(chunk)
    np.testing.assert_array_equal(state[:, 0], np.arange(300, 600))
    _, smooth, raw = prepare_synthetic_chunk(chunk, sigma=15)
    np.testing.assert_array_equal(raw, chunk["omega"])
    np.testing.assert_allclose(smooth[:, 0], np.cumsum(smooth[:, 1]))


def test_trace_validation_and_pointwise_metrics(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, omega=[0, 1])
    with pytest.raises(ValueError, match="omega.*theta"):
        load_trace(path)
    np.savez(path, omega=["zero", "one"], theta=[1, 2])
    with pytest.raises(ValueError, match="real numbers"):
        load_trace(path)
    np.savez(path, omega=[0, 1], theta=[1])
    with pytest.raises(ValueError, match="equal length"):
        load_trace(path)
    np.savez(path, omega=[0, np.inf], theta=[1, 2])
    with pytest.raises(ValueError, match="finite"):
        load_trace(path)
    scores = compute_pointwise_error(np.array([1.0, 4.0, 5.0]), np.array([0.0, 1.0]))
    assert scores["rmse"] == pytest.approx(np.sqrt(5))
    assert scores["median_absolute_error_medae"] == 2
    assert scores["mean_absolute_error_mae"] == 2
