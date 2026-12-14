import os
import subprocess
import sys

import pytest
import torch
import yaml

import evaluate
from constrained_neural_operators import training
from constrained_neural_operators.config import load_config
from constrained_neural_operators.data import change_statistics, channel_statistics, load_trajectories
from constrained_neural_operators.models import build_model, load_model
from constrained_neural_operators.training import learning_rate, train

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CONFIG = os.path.join(ROOT, "configs", "test_tiny.yaml")


def make_config(data_dir, checkpoint_dir, **overrides):
    return load_config(
        CONFIG,
        path_template=str(data_dir / "traj_seed{seed}.pt"),
        train_seeds=[0, 2],
        val_seeds=[2, 3],
        checkpoint_dir=str(checkpoint_dir),
        **overrides,
    )


@pytest.fixture(scope="module")
def pretrained(data_dir, tmp_path_factory):
    """Single-step training without constraints, as a starting point for the other tests."""
    return train(make_config(data_dir, tmp_path_factory.mktemp("checkpoints"), name="pretrain"))


def test_config_rejects_unknown_and_missing_parameters(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("path_template: x\ntrain_seeds: [0, 1]\nval_seeds: [1, 2]\nnum_stpes: 2\n")
    with pytest.raises(ValueError, match="num_stpes"):
        load_config(path)
    path.write_text("num_steps: 2\n")
    with pytest.raises(ValueError, match="path_template"):
        load_config(path)


def test_learning_rate_schedule(data_dir, tmp_path):
    config = make_config(data_dir, tmp_path, learning_rate=1e-3, final_learning_rate=1e-5)
    assert learning_rate(config, 0.0) == pytest.approx(1e-3)
    assert learning_rate(config, 0.5) == pytest.approx(0.5 * (1e-3 + 1e-5))
    assert learning_rate(config, 1.0) == pytest.approx(1e-5)


def test_checkpoint(pretrained):
    assert os.path.basename(pretrained) == "pretrain.ckpt"
    checkpoint = torch.load(pretrained, weights_only=False)
    assert checkpoint["epoch"] == 2
    assert checkpoint["config"]["name"] == "pretrain"
    assert checkpoint["data_mean"].shape == (1, 3, 1, 1)
    assert 0 < checkpoint["val_loss"] < float("inf")


def test_training_refuses_to_overwrite_a_checkpoint(pretrained, data_dir):
    with pytest.raises(FileExistsError):
        train(make_config(data_dir, os.path.dirname(pretrained), name="pretrain"))


def test_resumed_training_matches_uninterrupted_training(pretrained, data_dir, tmp_path, monkeypatch):
    """A run that dies in its second epoch and is resumed ends with the weights of a run that was not interrupted."""
    config = make_config(data_dir, tmp_path, name="pretrain")
    validate = training.validate
    calls = []

    def failing_validate(*args):
        calls.append(None)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return validate(*args)

    monkeypatch.setattr(training, "validate", failing_validate)
    with pytest.raises(KeyboardInterrupt):
        train(config)
    assert torch.load(tmp_path / "pretrain.ckpt", weights_only=False)["epoch"] == 1

    monkeypatch.setattr(training, "validate", validate)
    resumed = torch.load(train(config, resume=True), weights_only=False)
    reference = torch.load(pretrained, weights_only=False)
    assert resumed["epoch"] == 2
    assert resumed["val_loss"] == reference["val_loss"]
    for key, value in reference["model"].items():
        assert torch.equal(resumed["model"][key], value), key

    # Nothing is left to do for a finished run, and a different configuration is not resumed
    assert train(config, resume=True) == str(tmp_path / "pretrain.ckpt")
    with pytest.raises(ValueError, match="differs"):
        train(make_config(data_dir, tmp_path, name="pretrain", num_epochs=3), resume=True)


def test_constrained_training_from_pretrained_weights(pretrained, data_dir, tmp_path, trajectories):
    """Two-step training with constraints starts from the pre-trained weights and data statistics."""
    config = make_config(
        data_dir, tmp_path, name="two_step_constrained", init_checkpoint=pretrained, num_steps=2, constraints=True,
        num_epochs=1, learning_rate=1e-5, final_learning_rate=1e-6, num_spinup_steps=1,
    )  # fmt: skip
    path = train(config)

    checkpoint = torch.load(path, weights_only=False)
    initial = torch.load(pretrained, weights_only=False)
    assert checkpoint["epoch"] == 1
    # The standardization is inherited, although this run drops a snapshot of each trajectory
    assert torch.equal(checkpoint["data_mean"], initial["data_mean"])
    # The constraints have no state in the checkpoint, and with this learning rate the weights barely move
    assert checkpoint["model"].keys() == initial["model"].keys()
    key = "backbone.encoder.0.weight"
    assert not torch.equal(checkpoint["model"][key], initial["model"][key])
    torch.testing.assert_close(checkpoint["model"][key], initial["model"][key], atol=1e-3, rtol=0)

    net = load_model(path)
    assert net.constraints is None and net.num_steps == 1

    # The barely trained model predicts huge increments. Shrink them to the regime of a trained model, where a
    # single Gauss-Newton step is enough to satisfy the constraints.
    with torch.no_grad():
        for param in net.backbone.decoder.parameters():
            param.mul_(1e-2)

    net.init_constraints()
    net.num_steps = 3
    x = ((trajectories[2][4:6] - net.data_mean) / net.data_std).float()
    with torch.no_grad():
        unconstrained = x + net.backbone(x)
        prediction = net(x)
    assert prediction.shape == (2, 3, 3, 32, 64)

    # The reference is the input, and every step of the rollout is projected back onto its constraint manifold
    assert net.constraints.violation(unconstrained).abs().max() > 1e-5
    assert net.constraints.violation(prediction[:, -1]).abs().max() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compares the GPU with the CPU")
def test_model_is_the_same_function_on_gpu_and_cpu(monkeypatch):
    """
    The GPU's single-precision inverse FFT does not ignore an imaginary part of the zonal-mean coefficients once it
    transforms a few thousand rows at a time. If the model let one through, its output would depend on the device.
    """
    # cuDNN would otherwise run the convolutions with a 10-bit mantissa, which alone makes a difference of 1e-4
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    config = load_config(
        CONFIG, path_template="unused", train_seeds=[0, 1], val_seeds=[1, 2], nlat=64, nlon=128, embed_dim=16
    )
    torch.manual_seed(0)
    net = build_model(config.as_dict(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1))
    x = torch.randn(8, 3, 64, 128)
    with torch.no_grad():
        on_cpu = net(x)
        on_gpu = net.cuda()(x.cuda()).cpu()
    assert (on_gpu - on_cpu).abs().max() < 1e-5 * on_cpu.abs().max()


def test_training_and_evaluation_on_winds(data_dir, tmp_path):
    """Pre-training, constrained training and evaluation of a model of (geopotential, u, v)."""
    pretrained = train(
        make_config(data_dir, tmp_path, name="winds", variables="winds", data_scale="change", num_epochs=1)
    )
    checkpoint = torch.load(pretrained, weights_only=False)
    assert checkpoint["config"]["variables"] == "winds"
    net = load_model(pretrained)
    assert net.variables == "winds"

    # The data are scaled by the size of their change over a step, and the network by that of the fields
    winds = load_trajectories(str(data_dir / "traj_seed{seed}.pt"), [0, 2], variables="winds")
    field_std = channel_statistics(winds)[1]
    torch.testing.assert_close(checkpoint["data_std"], change_statistics(winds))
    torch.testing.assert_close(net.input_scale * field_std, checkpoint["data_std"])
    assert "input_scale" not in checkpoint["model"]

    # Weights are tied to the variables and the scale they were trained with
    for other in (dict(), dict(variables="winds")):
        with pytest.raises(ValueError, match="other variables or with another data scale"):
            train(make_config(data_dir, tmp_path, name="mismatch", init_checkpoint=pretrained, num_epochs=1, **other))

    constrained = train(
        make_config(
            data_dir, tmp_path, name="winds_constrained", variables="winds", data_scale="change",
            init_checkpoint=pretrained, num_steps=2, constraints=True, num_epochs=1,
            learning_rate=1e-5, final_learning_rate=1e-6,
        )
    )  # fmt: skip
    assert torch.equal(torch.load(constrained, weights_only=False)["input_scale"], checkpoint["input_scale"])
    args = evaluate_args(
        data_dir, tmp_path, [pretrained, constrained], ["unconstrained", "constrained"], ["false", "true"],
        "--seeds", "1", "3", "--num-spinup-steps", "2", "--num-steps", "3",
    )  # fmt: skip
    results = evaluate.main(args)
    assert results["variables"] == "winds"
    assert torch.isfinite(results["errors"]["constrained"]).all()
    # Converted to winds, the truth still conserves mass
    assert results["violations"]["truth"][..., 0].abs().max() < 1e-12


def test_distributed_training(data_dir, tmp_path):
    """Two processes launched with torchrun train together and the first one writes the checkpoint."""
    overrides = dict(num_steps=2, constraints=True, rng_seed=3)
    # On the CPU unless every process can have its own GPU
    env = dict(os.environ) if torch.cuda.device_count() >= 2 else {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    def run(name, batch_size, *launcher):
        config = make_config(data_dir, tmp_path, name=name, batch_size=batch_size, **overrides)
        config_path = tmp_path / f"{name}.yaml"
        config_path.write_text(yaml.safe_dump(config.as_dict()))
        result = subprocess.run(
            [*launcher, "train.py", str(config_path)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600
        )
        assert result.returncode == 0, result.stderr[-3000:]
        return result.stdout, torch.load(tmp_path / f"{name}.ckpt", weights_only=False)

    torchrun = os.path.join(os.path.dirname(sys.executable), "torchrun")
    stdout, checkpoint = run("distributed", 1, torchrun, "--nproc_per_node=2")
    assert "batch size: 1 x 2 processes" in stdout
    # 20 two-step training samples, split between two processes with batch size 1, for 2 epochs
    assert stdout.count("epoch ") == 2
    assert checkpoint["world_size"] == 2 and checkpoint["epoch"] == 2
    assert not any(key.startswith(("module.", "constraints.")) for key in checkpoint["model"])
    load_model(tmp_path / "distributed.ckpt")

    # Two processes with batch size 1 see the same samples in every step as one process with batch size 2, and the
    # averaged gradient is that of the larger batch, so both runs must arrive at the same weights. Compared as a
    # whole, because Adam turns rounding differences in near-zero gradients into visible ones for single weights.
    _, reference = run("single", 2, sys.executable)

    def flat(model):
        return torch.cat([torch.view_as_real(w).flatten() if w.is_complex() else w.flatten() for w in model.values()])

    weights, reference = flat(checkpoint["model"]), flat(reference["model"])
    relative_difference = ((weights - reference).norm() / reference.norm()).item()
    assert relative_difference < 1e-4, relative_difference


def evaluate_args(data_dir, tmp_path, checkpoints, names, constrained, *extra):
    return evaluate.parse_args(
        [
            "--checkpoints", *checkpoints,
            "--names", *names,
            "--constrained", *constrained,
            "--path-template", str(data_dir / "traj_seed{seed}.pt"),
            "--out", str(tmp_path / "results.pt"),
            *extra,
        ]
    )  # fmt: skip


def test_evaluate(pretrained, data_dir, tmp_path, trajectories):
    """Evaluate the same weights with and without the projection at inference time."""
    args = evaluate_args(
        data_dir, tmp_path, [pretrained] * 2, ["unconstrained", "constrained"], ["false", "true"],
        "--seeds", "1", "3", "--num-spinup-steps", "2", "--num-steps", "3",
        "--example-seed", "2", "--example-steps", "1", "3",
    )  # fmt: skip
    results = evaluate.main(args)
    assert results["constrained"] == [False, True]

    # Trajectories have 13 snapshots: 11 after spin-up, giving 3 non-overlapping 3-step forecasts each
    assert results["seeds"].tolist() == [1, 1, 1, 2, 2, 2]
    assert results["start_indices"].tolist() == [2, 5, 8, 2, 5, 8]
    for name in ("unconstrained", "constrained"):
        assert results["errors"][name].shape == (6, 3)
        assert results["channel_errors"][name].shape == (6, 3, 3)
        assert torch.isfinite(results["errors"][name]).all()
    assert results["violations"]["truth"].shape == (6, 3, 3)
    # The solver conserves mass exactly
    assert results["violations"]["truth"][..., 0].abs().max() < 1e-12
    assert torch.load(tmp_path / "results.pt", weights_only=False)["names"] == ["unconstrained", "constrained"]

    # The states of the first forecast from one trajectory are kept for plotting: 1 and 3 steps after snapshot 2
    example = results["example"]
    assert (example["seed"], example["steps"]) == (2, [1, 3])
    assert example["states"].keys() == {"truth", "unconstrained", "constrained"}
    torch.testing.assert_close(example["states"]["truth"], trajectories[2][[3, 5]].float())
    assert example["states"]["constrained"].shape == (2, 3, 32, 64)
    assert not torch.equal(example["states"]["constrained"], example["states"]["unconstrained"])


def test_evaluation_error_matches_validation_loss(pretrained, data_dir, tmp_path):
    """The one-step error reported by evaluate.py is the quantity that is averaged in the validation loss."""
    args = evaluate_args(
        data_dir, tmp_path, [pretrained], ["model"], ["false"], "--seeds", "2", "3", "--num-steps", "1", "--stride", "1"
    )
    results = evaluate.main(args)
    val_loss = torch.load(pretrained, weights_only=False)["val_loss"]
    assert results["errors"]["model"].mean().item() == pytest.approx(val_loss, rel=1e-4)
