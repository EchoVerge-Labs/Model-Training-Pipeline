"""End-to-end train(): tiny local HuBERT, real Shar shards + label file, on the GPU.
Covers the actual loop (normalisation, head LR groups, metrics, atomic
checkpoints) and that relaunching resumes instead of restarting."""

import gzip
import json

import numpy as np
import pytest

pytest.importorskip("lhotse")
import soundfile as sf
import torch
from lhotse import CutSet, MonoCut, Recording
from transformers import HubertConfig, HubertModel, Wav2Vec2FeatureExtractor

from pipeline.common.checkpoints import STATE_FILE, latest_checkpoint
from pipeline.common.schema import (
    ClusterConfig,
    Params,
    PretrainConfig,
    SelectConfig,
    ShardConfig,
)
from pipeline.common.tracking import RUN_FILE, run_record
from pipeline.training.masked_prediction import train
from tests.data_records import record_labels, shard_with_record

K = 6


def _setup(tmp_path):
    base = tmp_path / "base"
    torch.manual_seed(0)
    HubertModel(
        HubertConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            conv_dim=(32, 32),
            conv_kernel=(10, 3),
            conv_stride=(5, 2),
            layerdrop=0.1,  # like hubert-large; pretrain.layerdrop overrides it
        )
    ).save_pretrained(base)
    Wav2Vec2FeatureExtractor(do_normalize=True, sampling_rate=16000).save_pretrained(base)
    model = HubertModel.from_pretrained(base)

    raw = tmp_path / "raw"
    raw.mkdir()
    cuts, labels = [], {}
    rng = np.random.default_rng(0)
    for i in range(8):
        n = 12000 + 500 * i
        path = raw / f"{i}.wav"
        sf.write(path, (rng.standard_normal(n) * 0.1).astype("float32"), 16000)
        rec = Recording.from_file(path, recording_id=f"c{i}")
        cuts.append(MonoCut(id=f"c{i}", start=0, duration=rec.duration, channel=0, recording=rec))
        frames = int(model._get_feat_extract_output_lengths(n))
        labels[f"c{i}"] = rng.integers(0, K, frames).tolist()
    shars = tmp_path / "shars"
    shard_with_record(CutSet.from_cuts(cuts), shars, tmp_path / "manifest", "si-1h", 4)
    labels_path = tmp_path / "labels.jsonl.gz"
    with gzip.open(labels_path, "wt", encoding="utf-8") as f:
        for cid, lab in labels.items():
            f.write(json.dumps({"id": cid, "labels": lab}) + "\n")
    record_labels(labels_path, shars, tmp_path / "km.joblib")
    return base, shars, labels_path


def _params(tmp_path, base, shars, labels_path, max_updates, model_key="hubert"):
    return Params(
        model_key=model_key,
        select=SelectConfig(
            seed=1,
            target_hours=1.0,
            language_mix={"sinhala": 1.0},
            min_segment_seconds=1.0,
            max_segment_seconds=30.0,
            max_hours_per_channel=10.0,
            holdout_hours=0.1,
            catalog_path="unused",
            exclude_channels_file="unused",
            drive_root="unused",
            drive_index_path="unused",
            manifest_dir=str(tmp_path / "manifest"),
        ),
        shard=ShardConfig(
            shard_size=4,
            min_cut_seconds=5.0,
            target_cut_seconds=15.0,
            max_cut_seconds=30.0,
            output_dir=str(shars),
        ),
        cluster=ClusterConfig(
            layer=1,
            num_clusters=K,
            seed=1,
            sample_hours=1.0,
            max_frames=1000,
            kmeans_output=str(tmp_path / "km.joblib"),
            labels_output=str(labels_path),
        ),
        pretrain=PretrainConfig(
            base_model=str(base),
            precision="fp32",
            max_updates=max_updates,
            warmup_updates=1,
            peak_lr=1e-3,
            hold_ratio=0.4,
            adam_betas=[0.9, 0.98],
            adam_eps=1e-6,
            weight_decay=0.01,
            max_grad_norm=1.0,
            layerdrop=0.0,  # overrides the checkpoint's 0.1 (see the assert below)
            # the large models' values; activation 0.0 differs from this base's 0.1
            hidden_dropout=0.1,
            attention_dropout=0.1,
            activation_dropout=0.0,
            feat_proj_dropout=0.1,
            head_lr_mult=10.0,
            target_batch_seconds=2,
            per_device_max_seconds=1,
            num_workers=0,
            mask_time_prob=0.65,
            mask_time_length=10,
            labels_path=str(labels_path),
            save_every_updates=2,
            eval_every_updates=2,
            keep_last_n_checkpoints=5,
            milestone_checkpoints=[],
            output_dir=str(tmp_path / "out"),
        ),
    )


def _report(tmp_path, name):
    """A file in the run's own reports/<run name>/ folder (the only run in this test)."""
    runs = [d for d in (tmp_path / "reports").iterdir() if d.is_dir()]
    assert len(runs) == 1, runs
    return runs[0] / name


def test_train_runs_checkpoints_atomically_and_resumes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)

    train(_params(tmp_path, base, shars, labels_path, max_updates=4))
    out = tmp_path / "out"
    assert latest_checkpoint(out)[0] == 4
    assert not list(out.glob("*.tmp"))
    ckpt = out / "checkpoint-4"
    assert (ckpt / "masked_prediction_head.pt").exists() and (ckpt / STATE_FILE).exists()
    assert (ckpt / "preprocessor_config.json").exists()
    state = torch.load(ckpt / STATE_FILE, map_location="cpu")
    lrs = sorted({g["lr_mult"] for g in state["optimizer"]["param_groups"]})
    assert lrs == [1.0, 10.0]  # head trains at head_lr_mult x the encoder LR
    saved = HubertModel.from_pretrained(out).config
    assert saved.layerdrop == 0.0  # pretrain.layerdrop applied
    assert saved.activation_dropout == 0.0  # and the dropouts (the base has 0.1)

    curves = _report(tmp_path, "pretrain_curves.csv").read_text().splitlines()
    assert curves[0].startswith("step,loss,masked_accuracy,unmasked_accuracy,pred_perplexity")
    assert [int(r.split(",")[0]) for r in curves[1:]] == [2, 4]

    capsys.readouterr()
    first = _params(tmp_path, base, shars, labels_path, max_updates=4)
    longer = _params(tmp_path, base, shars, labels_path, max_updates=6)
    # a longer schedule is another config with its own name (-u6, not -u4): continue the
    # first run's folder and name deliberately
    longer = longer.model_copy(update={"run_name": first.run})
    (tmp_path / "out" / RUN_FILE).write_text(json.dumps(run_record(longer)))
    train(longer)
    printed = capsys.readouterr().out
    assert "Resuming from" in printed and "step 4" in printed
    assert latest_checkpoint(out)[0] == 6
    curves = _report(tmp_path, "pretrain_curves.csv").read_text().splitlines()
    assert [int(r.split(",")[0]) for r in curves[1:]] == [2, 4, 6]  # appended, not restarted
    assert "Waveform normalisation (do_normalize): True" in printed


def test_each_model_key_writes_its_own_report_files(tmp_path, monkeypatch):
    """mHuBERT-147 runs through the same trainer; its reports go to its own run folder."""
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    params = _params(tmp_path, base, shars, labels_path, max_updates=2, model_key="mhubert147")
    assert params.run.startswith("mhubert147-copt-")
    train(params)
    assert (tmp_path / "reports" / params.run / "pretrain_curves.csv").exists()
    assert (tmp_path / "reports" / params.run / "pretrain_metrics.json").exists()
    assert [d.name for d in (tmp_path / "reports").iterdir()] == [params.run]


def test_a_contrastive_model_key_is_rejected(tmp_path):
    import pytest

    base, shars, labels_path = _setup(tmp_path)
    params = _params(tmp_path, base, shars, labels_path, max_updates=2)
    params.model_key = "xlsr"
    with pytest.raises(ValueError, match="contrastive"):
        train(params)


def test_a_pe_copt_method_refuses_an_encoder_it_cannot_patch(tmp_path):
    import pytest

    from pipeline.pecopt import PECoPTConfig

    base, shars, labels_path = _setup(tmp_path)
    params = _params(tmp_path, base, shars, labels_path, max_updates=2)
    # every method is implemented for WavLM and XLS-R / wav2vec 2.0 only, not HuBERT
    for method, message in (
        ("residual_adapter", "residual adapters are implemented for"),
        ("lora", "LoRA is implemented for"),
    ):
        params.pretrain.pecopt = PECoPTConfig(method=method)
        params.pretrain.output_dir = str(tmp_path / method)  # another method, another run folder
        with pytest.raises(NotImplementedError, match=message):
            train(params)


def test_final_loss_is_the_last_logged_loss_not_null(tmp_path, monkeypatch):
    """max_updates is a multiple of eval_every_updates, so the accumulators are freshly reset
    when training ends; final_loss used to come out null every time."""
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    train(_params(tmp_path, base, shars, labels_path, max_updates=4))
    metrics = json.loads(_report(tmp_path, "pretrain_metrics.json").read_text())
    last_row = _report(tmp_path, "pretrain_curves.csv").read_text().splitlines()[-1]
    assert metrics["final_step"] == 4 and metrics["completed"] is True
    assert metrics["final_loss"] is not None
    assert metrics["final_loss"] == pytest.approx(float(last_row.split(",")[1]), abs=1e-4)


def test_resume_drops_curve_rows_logged_after_the_checkpoint(tmp_path, monkeypatch):
    """A crash after logging step 4 but before the step-6 checkpoint used to leave step 4
    twice in the curve CSV once the run resumed from 2."""
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    train(_params(tmp_path, base, shars, labels_path, max_updates=4))
    import shutil

    shutil.rmtree(tmp_path / "out" / "checkpoint-4")  # as if training died after logging 4
    train(_params(tmp_path, base, shars, labels_path, max_updates=4))
    curves = _report(tmp_path, "pretrain_curves.csv").read_text()
    assert [int(r.split(",")[0]) for r in curves.splitlines()[1:]] == [2, 4]


def test_resume_from_and_no_resume_select_the_checkpoint(tmp_path, monkeypatch):
    """The masked trainer honours --resume-from / --no-resume like the contrastive one."""
    from pipeline.training.masked_prediction import resume_point

    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    train(_params(tmp_path, base, shars, labels_path, max_updates=4))
    out = tmp_path / "out"

    # auto-resume picks the newest complete checkpoint
    assert resume_point(None, out, auto_resume=True)[0] == 4
    # --no-resume ignores it
    assert resume_point(None, out, auto_resume=False) is None
    # --resume-from names one explicitly
    assert resume_point(out / "checkpoint-4", out, auto_resume=True)[0] == 4
    # a bad --resume-from is rejected, not silently ignored
    with pytest.raises(FileNotFoundError, match="not a complete checkpoint"):
        resume_point(tmp_path / "nope", out, auto_resume=True)
