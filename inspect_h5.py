from pathlib import Path
import h5py
import numpy as np

p = Path("data/raw/mp_omp/mp_25atoms.h5")
with h5py.File(p, "r") as f:
    print("Root keys:", list(f.keys()))
    print("File attrs:", dict(f.attrs))
    obj = f[list(f.keys())[0]]
    print("Group/Dataset attrs:", dict(obj.attrs))
    for col in ["position", "frequency", "scale", "energy", "phase_sin", "phase_cos"]:
        arr = obj[col][:50000]
        print(f"  {col:10s} | min={np.min(arr):.4f}, max={np.max(arr):.4f}, mean={np.mean(arr):.4f}")
