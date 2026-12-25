import time
import torch
import openvino as ov
import openvino.torch  # registers OpenVINO backend

class StressModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Large matrix operations (GEMM) are highly optimized for NPU execution
        self.fc1 = torch.nn.Linear(2048, 4096)
        self.relu1 = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(4096, 4096)
        self.relu2 = torch.nn.ReLU()
        self.fc3 = torch.nn.Linear(4096, 4096)
        self.relu3 = torch.nn.ReLU()
        self.fc4 = torch.nn.Linear(4096, 2048)
        self.relu4 = torch.nn.ReLU()
        self.fc5 = torch.nn.Linear(2048, 1000)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.relu3(x)
        x = self.fc4(x)
        x = self.relu4(x)
        x = self.fc5(x)
        return x

def main():
    print("========================================")
    print("      Intel NPU Stress Test Tool")
    print("========================================")
    
    # Check device availability
    core = ov.Core()
    print(f"Detected OpenVINO Devices: {core.available_devices}")
    if "NPU" not in core.available_devices:
        print("Error: NPU device was not found on this machine! Exiting.")
        return
        
    print("Initializing StressModel (Large MLP)...")
    model = StressModel().eval()
    
    # Disable gradients globally for inference
    torch.set_grad_enabled(False)
    
    # Compile model for NPU
    print("Compiling model for NPU (this takes a few seconds)...")
    t0 = time.time()
    compiled_model = torch.compile(
        model, 
        backend="openvino", 
        options={"device": "NPU", "aot_autograd": True}
    )
    
    # Large batch size to maximize execution concurrency and NPU load
    batch_size = 256
    dummy_input = torch.randn(batch_size, 2048)
    
    # Warmup run to trigger final backend graph creation
    print("Running warmup run...")
    _ = compiled_model(dummy_input)
    print(f"Compilation and warmup finished in {time.time() - t0:.2f} seconds.")
    
    # Verify execution device
    import openvino.frontend.pytorch.torchdynamo.execute as ov_exec
    if ov_exec.compiled_cache:
        for part_id, compiled_m in ov_exec.compiled_cache.items():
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
                print(f"  [OpenVINO Runtime] Compiled partition {part_id} target device: NPU")
    else:
        print("  [OpenVINO Runtime] No compiled models found in execution cache.")
    
    print("\n========================================")
    print("Starting 20-second NPU Stress Test loop.")
    print(">>> Open Windows Task Manager, select the Performance tab,")
    print(">>> and look at the NPU graph to see NPU usage! <<<")
    print("========================================")
    
    duration = 20.0
    start_time = time.time()
    batch_count = 0
    
    # Stress loop
    while time.time() - start_time < duration:
        _ = compiled_model(dummy_input)
        batch_count += 1
        elapsed = time.time() - start_time
        if batch_count % 10 == 0:
            print(f"  Processed {batch_count} batches... ({elapsed:.1f}s elapsed)")
            
    total_time = time.time() - start_time
    fps = (batch_count * batch_size) / total_time
    print("\n========================================")
    print("Stress test completed successfully!")
    print(f"Total batches processed: {batch_count}")
    print(f"Total time elapsed: {total_time:.2f} seconds")
    print(f"Overall throughput: {fps:.2f} frames/sec")
    print("========================================")

if __name__ == "__main__":
    main()
