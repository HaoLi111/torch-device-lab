import time
import torch
import torch.nn as nn
import numpy as np
import openvino as ov
import openvino.torch
import openvino.frontend.pytorch.torchdynamo.execute as ov_exec
import torch_directml
from src.time_series_transformer import TimeSeriesTransformer

def main():
    print("========================================")
    print("    Transformer Time-Series Demo")
    print("      Training on CPU -> Inference on NPU")
    print("========================================")
    
    # 2. Generate Synthetic Time Series Data
    # Batch size: 64, Sequence length: 24 (e.g. 24 hours), Input features: 4
    batch_size = 128
    seq_len = 128
    input_dim = 12
    d_model = 128
    output_dim = 1
    
    print("Generating synthetic time-series data...")
    # Generate some fake sinusoidal time series data
    t = np.linspace(0, 100, 1000)
    data = np.stack([
        np.sin(t),
        np.cos(t),
        np.sin(2*t),
        np.cos(2*t)
    ] * 3, axis=-1).astype(np.float32)
    
    # Prepare training sequences
    X_train = []
    y_train = []
    for i in range(len(data) - seq_len - 1):
        X_train.append(data[i:i+seq_len])
        # Predict the next value of the first channel
        y_train.append([data[i+seq_len, 0]])
        
    X_train = torch.tensor(np.array(X_train))
    y_train = torch.tensor(np.array(y_train))
    
    # 3. Train Model on GPU via DirectML (Standard PyTorch Training Loop)
    print("\n--- Training Model on GPU via DirectML ---")
    try:
        dml_device = torch_directml.device()
        print(f"DirectML initialized. Training on device: {dml_device} (Intel Arc GPU)")
    except Exception as e:
        dml_device = torch.device("cpu")
        print(f"Could not load DirectML, falling back to CPU for training. Error: {e}")
        
    model = TimeSeriesTransformer(input_dim=input_dim, d_model=d_model, output_dim=output_dim).to(dml_device)
    model.train()
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    epochs = 5
    dataset_size = len(X_train)
    
    t_start = time.time()
    for epoch in range(epochs):
        epoch_loss = 0.0
        # Simple mini-batching
        permutation = torch.randperm(dataset_size)
        for i in range(0, dataset_size, batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X_train[indices].to(dml_device), y_train[indices].to(dml_device)
            
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_x)
            
        print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {epoch_loss / dataset_size:.6f}")
    
    print(f"Training completed in {time.time() - t_start:.2f} seconds.")
    
    # Move model back to CPU for saving weights and compiling with OpenVINO
    model = model.to("cpu")
    
    # Save the trained model state
    torch.save(model.state_dict(), "transformer_model.pth")
    print("Saved trained weights to 'transformer_model.pth'.")
    
    # 4. Deploy Model on NPU for Inference
    print("\n--- Deploying Model on NPU for Inference ---")
    # Make sure we check device availability
    core = ov.Core()

    device = "NPU"
        
    # Switch model to evaluation mode
    model.eval()
    
    # Compile the trained model using OpenVINO backend targeting NPU
    print(f"Compiling model for device: {device}...")
    torch.set_grad_enabled(False)
    compiled_model = torch.compile(
        model,
        backend="openvino",
        options={"device": device, "aot_autograd": True}
    )
    
    test_input = torch.randn(4096, seq_len, input_dim)
    
    # First inference triggers compiling
    print("Running warmup pass to build NPU graph...")
    t_comp_start = time.time()
    _ = compiled_model(test_input)
    print(f"Warmup & compilation completed in {time.time() - t_comp_start:.2f} seconds.")
    
    # Verify execution device
    ov_exec.compiled_cache.clear() # clear to get fresh execution details if cached
    _ = compiled_model(test_input)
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
                print(f"  [OpenVINO Runtime] Compiled partition {part_id} target device: {device}")
    else:
         print(f"  [OpenVINO Runtime] Executed successfully (using device {device})")
         
    # Run performance timing on NPU
    print("\nRunning inference on NPU...")
    t_infer_start = time.time()
    out = compiled_model(test_input)
    t_infer_duration = time.time() - t_infer_start
    
    print(f"Inference completed in: {t_infer_duration:.4f} seconds")
    print(f"Inference Latency: {t_infer_duration * 1000:.2f} ms")
    print(f"Sample prediction output: {out[-1].item():.4f}")
    print("========================================")

if __name__ == "__main__":
    main()
