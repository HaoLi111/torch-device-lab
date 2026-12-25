import argparse
import csv
import gc
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openvino as ov
import openvino.frontend.pytorch.torchdynamo.execute as ov_exec
import openvino.torch
import torch
import torch.nn as nn
import torch_directml

from src.time_series_transformer import TimeSeriesTransformer


DEFAULT_D_MODEL_DIMS = [256, 512, 1024]
DEFAULT_INPUT_DIMS = [16, 48, 96]
DEFAULT_BATCH_SIZES = [4, 64, 256]
DEFAULT_SEQUENCE_LENGTH = 512
DEFAULT_TRAINING_STEPS = 20
DEFAULT_INFERENCE_RUNS = 20
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


@dataclass
class SweepResult:
    d_model: int
    input_dim: int
    batch_size: int
    sequence_length: int
    npu_status: str = "not run"
    npu_first_call_seconds: float | None = None
    npu_mean_inference_ms: float | None = None
    npu_samples_per_second: float | None = None
    npu_artifacts: str = ""
    npu_error: str = ""
    gpu_status: str = "not run"
    gpu_training_seconds: float | None = None
    gpu_mean_step_ms: float | None = None
    gpu_samples_per_second: float | None = None
    gpu_final_loss: float | None = None
    gpu_error: str = ""


def create_model(input_dim: int, d_model: int) -> TimeSeriesTransformer:
    torch.manual_seed(0)
    return TimeSeriesTransformer(input_dim=input_dim, d_model=d_model, output_dim=1)


def run_npu_case(
    result: SweepResult,
    available_devices: list[str],
    compiled_dir: Path,
    inference_runs: int,
) -> None:
    if "NPU" not in available_devices:
        result.npu_status = "unavailable"
        result.npu_error = "OpenVINO did not report an NPU device."
        return

    sample = torch.randn(
        result.batch_size, result.sequence_length, result.input_dim
    )
    compiled_dir.mkdir(parents=True, exist_ok=True)
    ov_exec.compiled_cache.clear()

    try:
        model = create_model(result.input_dim, result.d_model).eval()
        compiled_model = torch.compile(
            model,
            backend="openvino",
            options={"device": "NPU", "aot_autograd": True},
        )

        start = time.perf_counter()
        with torch.no_grad():
            compiled_model(sample)
        result.npu_first_call_seconds = time.perf_counter() - start

        exported_paths = []
        export_errors = []
        for partition, openvino_model in ov_exec.compiled_cache.items():
            artifact_path = compiled_dir / (
                f"transformer_d{result.d_model}_i{result.input_dim}_"
                f"b{result.batch_size}_s{result.sequence_length}_p{partition}.blob"
            )
            try:
                artifact_path.write_bytes(openvino_model.export_model())
                exported_paths.append(str(artifact_path.relative_to(compiled_dir.parent)))
            except Exception as error:
                export_errors.append(f"partition {partition}: {type(error).__name__}: {error}")
        result.npu_artifacts = ";".join(exported_paths)
        if export_errors:
            result.npu_error = "Artifact export failed: " + " | ".join(export_errors)
        if not exported_paths:
            result.npu_error = result.npu_error or "No compiled partitions were available to export."

        with torch.no_grad():
            for _ in range(2):
                compiled_model(sample)
            start = time.perf_counter()
            for _ in range(inference_runs):
                compiled_model(sample)
            elapsed = time.perf_counter() - start

        result.npu_mean_inference_ms = elapsed * 1000 / inference_runs
        result.npu_samples_per_second = result.batch_size * inference_runs / elapsed
        result.npu_status = "completed"
    except Exception as error:
        result.npu_status = "failed"
        result.npu_error = f"{type(error).__name__}: {error}"
    finally:
        ov_exec.compiled_cache.clear()
        gc.collect()


def run_gpu_training_case(result: SweepResult, training_steps: int) -> None:
    try:
        device = torch_directml.device()
        model = create_model(result.input_dim, result.d_model).to(device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        inputs = torch.randn(
            result.batch_size, result.sequence_length, result.input_dim
        ).to(device)
        targets = torch.randn(result.batch_size, 1).to(device)

        def train_step() -> torch.Tensor:
            optimizer.zero_grad()
            predictions = model(inputs)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            return loss

        warmup_loss = train_step()
        warmup_loss.item()

        start = time.perf_counter()
        for _ in range(training_steps):
            loss = train_step()
            result.gpu_final_loss = loss.item()
        elapsed = time.perf_counter() - start

        result.gpu_training_seconds = elapsed
        result.gpu_mean_step_ms = elapsed * 1000 / training_steps
        result.gpu_samples_per_second = result.batch_size * training_steps / elapsed
        result.gpu_status = "completed"
    except Exception as error:
        result.gpu_status = "failed"
        result.gpu_error = f"{type(error).__name__}: {error}"
    finally:
        gc.collect()


def write_results(results: list[SweepResult], csv_path: Path) -> None:
    if not results:
        return
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def plot_results(
    results: list[SweepResult],
    d_model_dims: list[int],
    input_dims: list[int],
    batch_sizes: list[int],
    output_path: Path,
) -> None:
    metrics = [
        ("npu_first_call_seconds", "NPU first-call / compile latency (s)", "lower is better"),
        ("npu_mean_inference_ms", "NPU mean inference latency (ms)", "lower is better"),
        ("gpu_samples_per_second", "DirectML training throughput (samples/s)", "higher is better"),
    ]
    figure, axes = plt.subplots(
        len(metrics),
        len(input_dims),
        figsize=(5 * len(input_dims), 12),
        squeeze=False,
    )

    for metric_row, (field, title, direction) in enumerate(metrics):
        finite_values = [
            value
            for result in results
            if (value := getattr(result, field)) is not None and math.isfinite(value)
        ]
        minimum = min(finite_values) if finite_values else 0
        maximum = max(finite_values) if finite_values else 1
        if minimum == maximum:
            maximum = minimum + 1

        for input_column, input_dim in enumerate(input_dims):
            axis = axes[metric_row][input_column]
            matrix = np.full((len(d_model_dims), len(batch_sizes)), np.nan)
            for result in results:
                if result.input_dim != input_dim:
                    continue
                if result.d_model not in d_model_dims or result.batch_size not in batch_sizes:
                    continue
                value = getattr(result, field)
                if value is not None and math.isfinite(value):
                    matrix[d_model_dims.index(result.d_model), batch_sizes.index(result.batch_size)] = value

            image = axis.imshow(
                np.ma.masked_invalid(matrix),
                aspect="auto",
                cmap="viridis",
                vmin=minimum,
                vmax=maximum,
            )
            axis.set_xticks(range(len(batch_sizes)), labels=batch_sizes)
            axis.set_yticks(range(len(d_model_dims)), labels=d_model_dims)
            axis.set_xlabel("Batch size")
            axis.set_ylabel("Model dimension (d_model)")
            axis.set_title(f"{title} - input_dim={input_dim}\n({direction})")
            for row_index in range(len(d_model_dims)):
                for column_index in range(len(batch_sizes)):
                    value = matrix[row_index, column_index]
                    label = f"{value:.2f}" if math.isfinite(value) else "N/A"
                    axis.text(column_index, row_index, label, ha="center", va="center")
            figure.colorbar(image, ax=axis, label=title)

    figure.suptitle("Transformer hardware sweep", fontsize=16)
    figure.tight_layout(rect=(0.04, 0, 1, 0.97))
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep transformer dimensions and batch sizes on OpenVINO NPU and DirectML GPU."
    )
    parser.add_argument("--d-models", type=int, nargs="+", default=DEFAULT_D_MODEL_DIMS)
    parser.add_argument("--input-dims", type=int, nargs="+", default=DEFAULT_INPUT_DIMS)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--training-steps", type=int, default=DEFAULT_TRAINING_STEPS)
    parser.add_argument("--inference-runs", type=int, default=DEFAULT_INFERENCE_RUNS)
    parser.add_argument("--skip-npu", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    if min(args.d_models + args.input_dims + args.batch_sizes) < 1:
        parser.error("Dimensions and batch sizes must all be positive.")
    if args.sequence_length < 1 or args.training_steps < 1 or args.inference_runs < 1:
        parser.error("Sequence length, training steps, and inference runs must be positive.")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    compiled_dir = args.output_dir / "compiled"
    core = ov.Core()
    available_devices = core.available_devices
    combinations = list(
        itertools.product(args.d_models, args.input_dims, args.batch_sizes)
    )
    print(f"OpenVINO devices: {available_devices}")
    print(f"Running {len(combinations)} configurations; output: {args.output_dir}")
    print(
        f"Shape grid: d_model={args.d_models}, input_dim={args.input_dims}, "
        f"batch_size={args.batch_sizes}, sequence_length={args.sequence_length}"
    )

    device_names = {}
    for device in available_devices:
        try:
            device_names[device] = core.get_property(device, "FULL_DEVICE_NAME")
        except Exception:
            device_names[device] = "name unavailable"
    try:
        gpu_device = str(torch_directml.device()) if not args.skip_gpu else "skipped"
    except Exception as error:
        gpu_device = f"unavailable: {type(error).__name__}: {error}"
    metadata = {
        "openvino_version": ov.__version__,
        "openvino_devices": device_names,
        "d_model_dims": args.d_models,
        "input_dims": args.input_dims,
        "batch_sizes": args.batch_sizes,
        "sequence_length": args.sequence_length,
        "gpu_training_steps": args.training_steps,
        "npu_inference_runs": args.inference_runs,
        "gpu_device": gpu_device,
    }
    (args.output_dir / "sweep_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    results = []
    csv_path = args.output_dir / "transformer_grid.csv"
    for index, (d_model, input_dim, batch_size) in enumerate(combinations, start=1):
        result = SweepResult(
            d_model=d_model,
            input_dim=input_dim,
            batch_size=batch_size,
            sequence_length=args.sequence_length,
        )
        print(
            f"[{index}/{len(combinations)}] d_model={d_model}, "
            f"input_dim={input_dim}, batch_size={batch_size}"
        )
        if args.skip_npu:
            result.npu_status = "skipped"
        else:
            run_npu_case(result, available_devices, compiled_dir, args.inference_runs)
            print(
                f"  NPU: {result.npu_status}; first call={result.npu_first_call_seconds}; "
                f"mean inference ms={result.npu_mean_inference_ms}"
            )
            if result.npu_error:
                print(f"  NPU note: {result.npu_error}")

        if args.skip_gpu:
            result.gpu_status = "skipped"
        else:
            run_gpu_training_case(result, args.training_steps)
            print(
                f"  GPU training: {result.gpu_status}; "
                f"samples/s={result.gpu_samples_per_second}"
            )
            if result.gpu_error:
                print(f"  GPU error: {result.gpu_error}")

        results.append(result)
        write_results(results, csv_path)

    plot_results(
        results,
        args.d_models,
        args.input_dims,
        args.batch_sizes,
        args.output_dir / "transformer_grid.png",
    )
    print(f"Saved measurements: {csv_path}")
    print(f"Saved plot: {args.output_dir / 'transformer_grid.png'}")
    print(f"Saved exported NPU compiled models under: {compiled_dir}")


if __name__ == "__main__":
    main()
