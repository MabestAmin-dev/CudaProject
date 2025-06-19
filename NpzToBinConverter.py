"""
NpzToBinConverter.py

Converts a graph from NPZ CSR format to a binary file for CUDA-based PageRank.

Usage:
    python3 NpzToBinConverter.py
"""
import numpy as np

# Load .npz file (make sure it's uploaded to the same folder)
graph = np.load("graph_data.npz")

# Convert each component
indptr = graph["indptr"].astype(np.int32)
indices = graph["indices"].astype(np.int32)
data = graph["data"].astype(np.float32)

# Save to CUDA-friendly binary format
with open("graph_data.bin", "wb") as f:
    for array in [indptr, indices, data]:
        f.write(np.array([len(array)], dtype=np.int32).tobytes())  # length prefix
        f.write(array.tobytes())  # raw data

print("graph_data.bin successfully written.")
