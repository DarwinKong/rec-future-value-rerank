import json

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from conftest import TARGET
from rec_future_value import evaluate, train
from rec_future_value.data.dataset import FeatureTokenizer, RequestDataset, collate_requests
from rec_future_value.data.features import tabular_features
from rec_future_value.data.sharded import ShardedSplit
from rec_future_value.data.sharded_batches import ShardedBatches, fit_tokenizer, frame_batches


def test_sharded_training_and_evaluation(tmp_path, monkeypatch, policy_frame_factory):
    torch.set_num_threads(1)
    root = tmp_path / "data"
    manifest = {"schema_version": 3, "config": {"proxy_slate_size": 3},
                "files": {}, "written_rows": {}}
    expected = []
    for group, split in enumerate(("train", "validation", "test")):
        for shard in range(3):
            frame = policy_frame_factory(split, offset=group * 100 + shard * 10)
            frame["session_id"] = frame.session_id + f"_{shard}"
            frame["hour_sin"] = np.arange(4) / 4 + shard
            frame[TARGET] = np.arange(4, dtype=float) + shard * 4
            if split == "train":
                expected.append(frame)
            else:
                frame["stage_candidate_video_ids"] = [[901, 902, 903, 904]] * len(frame)
            directory = root / "shards" / f"{shard:06d}"
            directory.mkdir(parents=True, exist_ok=True)
            for kind, table in (("features", frame.drop(columns=[TARGET])),
                                ("labels", frame[["request_id", "session_id", TARGET]].iloc[::-1])):
                name = f"{split}_{kind}"
                path = directory / f"{name}.parquet"
                table.to_parquet(path, index=False)
                manifest["files"].setdefault(name, []).append(str(path.relative_to(root)))
                manifest["written_rows"][name] = manifest["written_rows"].get(name, 0) + len(table)
    (root / "manifest.json").write_text(json.dumps(manifest))

    expected = pd.concat(expected, ignore_index=True)
    split = ShardedSplit(root, manifest, "train", TARGET, chunk_rows=2)
    actual = pd.concat(list(split.frames()), ignore_index=True)
    assert actual[TARGET].tolist() == expected[TARGET].tolist()
    old = FeatureTokenizer.fit(expected)
    new = fit_tokenizer(split)
    assert new.state["vocab"] == old.state["vocab"]
    assert "901" not in new.state["vocab"]["video_ids"]
    # Pandas can report tiny nonzero spread for a floating-point constant.
    table = tabular_features(expected)[old.state["numeric"]]
    for i, column in enumerate(table):
        if table[column].nunique() == 1:
            old.state["mean"][i] = table[column].iloc[0]
            old.state["std"][i] = 1.0
    for name in ("mean", "std"):
        np.testing.assert_allclose(new.state[name], old.state[name])
    thresholds = [0., 2.]
    want = collate_requests(RequestDataset(expected.iloc[:2], old, TARGET, thresholds))
    got = next(frame_batches(next(split.frames()), new, TARGET, thresholds, 2))
    for name, value in want.items():
        if isinstance(value, dict):
            for key in value:
                torch.testing.assert_close(value[key], got[name][key])
        else:
            torch.testing.assert_close(value, got[name])

    dataset = ShardedBatches(split, new, thresholds, batch_size=2, seed=7)
    loader = dataset.loader(num_workers=2, timeout=20)
    seen = np.sort(np.concatenate([batch["target"] for batch in loader])).tolist()
    assert seen == expected[TARGET].tolist()

    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump({
        "data_dir": str(root), "runs_dir": str(tmp_path / "runs"),
        "target": TARGET, "model": "dnn",
        "neural": {"epochs": 1, "batch_size": 4, "chunk_rows": 4, "embedding_dim": 4,
                   "hidden_dim": 8, "mlp_dims": [8]},
    }))
    monkeypatch.setattr("sys.argv", ["train", "--config", str(config)])
    train.main()
    run_dir, = (tmp_path / "runs").iterdir()
    run = json.loads((run_dir / "run.json").read_text())
    assert run["train_rows"] == run["validation_rows"] == 12
    assert len(run["training_inputs_sha256"]) == 12
    monkeypatch.setattr("sys.argv", ["evaluate", "--run-dir", str(run_dir)])
    evaluate.main()
    predictions = pd.read_csv(run_dir / "test_predictions.csv")
    assert len(predictions) == predictions.request_id.nunique() == 12
    assert np.isfinite(predictions.prediction).all()
