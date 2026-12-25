import sys
import torch

print("========================================")
print("System & Python Environment Information")
print("========================================")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")

try:
    import openvino as ov
    print(f"OpenVINO version: {ov.__version__}")
except ImportError as e:
    print(f"Error: OpenVINO could not be imported. Details: {e}")
    sys.exit(1)

print("\n========================================")
print("Detecting Available OpenVINO Devices")
print("========================================")
try:
    core = ov.Core()
    devices = core.available_devices
    print(f"Available hardware devices: {devices}")
    
    for device in devices:
        try:
            device_name = core.get_property(device, "FULL_DEVICE_NAME")
            print(f"  - Device: {device} | Full Name: {device_name}")
        except Exception:
            print(f"  - Device: {device} | Full Name: Query failed or not supported")
except Exception as e:
    print(f"Error listing available devices: {e}")

print("\n========================================")
print("Checking PyTorch Compile Backends")
print("========================================")
try:
    import openvino.torch
    print("Successfully imported openvino.torch (backend registered).")
except ImportError as e:
    print(f"Warning: Could not import openvino.torch. Details: {e}")

try:
    import torch._dynamo
    backends = torch._dynamo.list_backends()
    print("Registered Dynamo Backends:")
    for b in sorted(backends):
        if "openvino" in b.lower():
            print(f"  * [FOUND] {b}")
        else:
            print(f"    - {b}")
except Exception as e:
    print(f"Error checking Dynamo backends: {e}")

print("\nDiagnostic check finished.")
print("========================================")
