# Torch Device Lab

Windows examples for checking OpenVINO devices, benchmarking PyTorch inference,
training a small time-series transformer, and running an Intel NPU stress test.

## Set up the environment

Use Python 3.12 on Windows. From the project root, create and activate a virtual
environment in PowerShell, then install the project dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements pin PyTorch and TorchVision to versions compatible with the
DirectML package used by the training example. If PowerShell blocks activation,
run the commands below in the same terminal instead:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Verify the installation

Run the device and backend check from the project root:

```powershell
python -m src.check_devices
```

This prints the OpenVINO devices visible on the machine and checks whether the
PyTorch OpenVINO backend registered. NPU execution requires supported hardware
and its driver. DirectML training uses a compatible GPU when available and
otherwise falls back to CPU.

### Verified on this computer

The setup and CPU benchmark smoke tests were run on:

- Python 3.12.10, PyTorch 2.4.1, OpenVINO 2026.2.0
- CPU: Intel(R) Core(TM) Ultra 7 155H
- GPU: Intel(R) Arc(TM) Graphics (iGPU)
- NPU: Intel(R) AI Boost

OpenVINO detected all three devices and registered its PyTorch backend. The
`mlp` benchmark on CPU completed successfully with one warmup and one timed
run: PyTorch CPU measured 0.45 ms, and OpenVINO CPU measured 0.55 ms (0.82x
relative speed). This is a smoke-test result from this machine, not a
representative performance comparison; GPU and NPU benchmarks were not run.

## Run examples

```powershell
# Benchmark a small PyTorch model against OpenVINO
python -m src.benchmark_inference --device CPU --model mlp

# Benchmark the shared time-series transformer on CPU or NPU
python -m src.benchmark_inference --device CPU --model transformer

# Train the demo model, then compile it for NPU inference
python -m scripts.train_and_deploy_transformer

# Optional, sustained NPU load test
python -m scripts.stress_test_npu

# Full NPU compile/inference and DirectML training dimension sweep
python -m scripts.benchmark_transformer_grid
```

The training script writes `transformer_model.pth` in the current directory.
The sweep defaults to a 4x-expanded grid: `d_model` 256/512/1024,
`input_dim` 16/48/96, batch sizes 4/64/256, and sequence length 512. It records
the NPU first-call (lazy compile plus first inference) and warmed inference
timings, along with DirectML training throughput over 20 steps per case.

The sweep writes `transformer_grid.csv`, `transformer_grid.png`, metadata, and
device-specific NPU `.blob` compiled models under `results/`. NPU blobs can be
imported only on a compatible OpenVINO NPU device. Failed or unsupported cases
are recorded so the rest of the sweep can continue. Use `--d-models`,
`--input-dims`, `--batch-sizes`, `--training-steps`, or `--inference-runs` to
override the defaults. Generated models, plots, measurements, and diagnostic
output are ignored by Git.


full grid:

```


.\.venv\Scripts\python.exe -m scripts.benchmark_transformer_grid --output-dir .\results
```
