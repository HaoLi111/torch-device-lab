import argparse
import time
import sys
import torch
import openvino as ov
import openvino.torch  # registers the 'openvino' backend for torch.compile
from src.time_series_transformer import TimeSeriesTransformer

class SimpleMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(28 * 28, 512)
        self.relu1 = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(512, 256)
        self.relu2 = torch.nn.ReLU()
        self.fc3 = torch.nn.Linear(256, 10)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

def run_benchmark(device, model_name, num_warmup, num_runs):
    # Disable gradients globally for inference benchmarking
    torch.set_grad_enabled(False)
    
    if model_name == "mlp":
        print("Loading simple MLP model...")
        model = SimpleMLP()
    elif model_name == "transformer":
        print("Loading time-series transformer model...")
        model = TimeSeriesTransformer(input_dim=12, d_model=128, output_dim=1)
    else:
        print(f"Loading torchvision model: {model_name}...")
        try:
            if model_name == "resnet18":
                from torchvision.models import resnet18, ResNet18_Weights
                model = resnet18(weights=ResNet18_Weights.DEFAULT)
            elif model_name == "shufflenet":
                from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
                model = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.DEFAULT)
            elif model_name == "mobilenet":
                from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
                model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
            else:
                print(f"Unknown model name: {model_name}. Using resnet18.")
                from torchvision.models import resnet18, ResNet18_Weights
                model = resnet18(weights=ResNet18_Weights.DEFAULT)
        except Exception as e:
            print(f"Error loading model weights: {e}. Attempting fallback without weights...")
            if model_name == "shufflenet":
                from torchvision.models import shufflenet_v2_x1_0
                model = shufflenet_v2_x1_0()
            elif model_name == "mobilenet":
                from torchvision.models import mobilenet_v2
                model = mobilenet_v2()
            else:
                from torchvision.models import resnet18
                model = resnet18()

    model.eval()
    
    # Dummy input
    if model_name == "mlp":
        dummy_input = torch.randn(1, 28 * 28)
    elif model_name == "transformer":
        dummy_input = torch.randn(1, 128, 12)
    else:
        dummy_input = torch.randn(1, 3, 224, 224)
    
    # --- 1. Standard PyTorch (CPU) Inference ---
    print("\n--- Standard PyTorch (CPU) Inference ---")
    print("Running warmup...")
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
            
    print(f"Running benchmark ({num_runs} runs)...")
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    torch_duration = time.perf_counter() - start_time
    torch_avg_latency = (torch_duration / num_runs) * 1000  # ms
    torch_fps = num_runs / torch_duration
    print(f"Average Latency: {torch_avg_latency:.2f} ms")
    print(f"Throughput: {torch_fps:.2f} FPS")
    
    # --- 2. OpenVINO PyTorch Backend Inference ---
    print(f"\n--- OpenVINO backend Inference (Device: {device}) ---")
    print(f"Compiling model with backend='openvino' and device='{device}'...")
    
    try:
        # Compile model using torch.compile with OpenVINO backend
        compiled_model = torch.compile(
            model,
            backend="openvino",
            options={"device": device, "aot_autograd": True}
        )
        
        # Warmup (First run is compiling/graph optimizing, which takes time)
        print("Running warmup runs (includes initial compilation)...")
        start_warmup = time.perf_counter()
        with torch.no_grad():
            for i in range(num_warmup):
                warmup_start = time.perf_counter()
                _ = compiled_model(dummy_input)
                warmup_duration = time.perf_counter() - warmup_start
                if i == 0:
                    print(f"  First warmup run (compilation time): {warmup_duration:.2f} seconds")
        print(f"Total warmup completed in {time.perf_counter() - start_warmup:.2f} seconds.")
        
        # Verify and print actual executing devices
        import openvino.frontend.pytorch.torchdynamo.execute as ov_exec
        if ov_exec.compiled_cache:
            for part_id, compiled_m in ov_exec.compiled_cache.items():
                # Try 'EXECUTION_DEVICES' first, then 'EXEC_DEVICES' as a fallback
                exec_devices = None
                for prop in ["EXECUTION_DEVICES", "EXEC_DEVICES"]:
                    try:
                        exec_devices = compiled_m.get_property(prop)
                        break
                    except Exception:
                        pass
                
                if exec_devices is not None:
                    print(f"  [OpenVINO Runtime] Compiled partition {part_id} is executing on: {exec_devices}")
                else:
                    print(f"  [OpenVINO Runtime] Compiled partition {part_id} target device: {device}")
        else:
            print("  [OpenVINO Runtime] No compiled models found in execution cache (using disk cache/fs cached model).")
        
        # Benchmark
        print(f"Running benchmark ({num_runs} runs)...")
        start_time = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = compiled_model(dummy_input)
        ov_duration = time.perf_counter() - start_time
        ov_avg_latency = (ov_duration / num_runs) * 1000  # ms
        ov_fps = num_runs / ov_duration
        print(f"Average Latency: {ov_avg_latency:.2f} ms")
        print(f"Throughput: {ov_fps:.2f} FPS")
        
        # Speedup comparison
        speedup = torch_avg_latency / ov_avg_latency
        print(f"\nResult: OpenVINO is {speedup:.2f}x faster than standard PyTorch (CPU)")
        
    except Exception as e:
        print(f"Compilation or inference failed on device '{device}'. Error: {e}")
        print("Make sure the hardware driver is installed and the device name is correct.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyTorch OpenVINO Backend Benchmark")
    parser.add_argument(
        "--device", 
        type=str, 
        default="CPU", 
        help="Device to compile model for (e.g. CPU, GPU, NPU)"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default="shufflenet", 
        choices=["resnet18", "shufflenet", "mobilenet", "mlp", "transformer"], 
        help="Torchvision model to benchmark"
    )
    parser.add_argument(
        "--warmup", 
        type=int, 
        default=5, 
        help="Number of warmup inference runs"
    )
    parser.add_argument(
        "--runs", 
        type=int, 
        default=50, 
        help="Number of timed benchmark inference runs"
    )
    args = parser.parse_args()
    
    # Check device availability beforehand
    core = ov.Core()
    print(f"System detected OpenVINO devices: {core.available_devices}")
    if args.device not in core.available_devices:
        print(f"Warning: Requesting device '{args.device}', but it is not listed in available devices.")
        
    run_benchmark(args.device, args.model, args.warmup, args.runs)
