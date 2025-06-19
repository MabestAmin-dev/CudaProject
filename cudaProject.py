# graph_generator.py
import networkx as nx
import numpy as np
import scipy.sparse as sp

def generate_graph(num_nodes=10000, p=0.0005, output='graph_data'):
    # Generate an Erdős–Rényi graph
    G = nx.fast_gnp_random_graph(num_nodes, p, directed=True)

    # Convert to CSR format
    adj = nx.adjacency_matrix(G, nodelist=sorted(G.nodes()))
    adj = adj.astype(np.float32)

    # Save CSR components for CUDA
    np.savez(output,
             indptr=adj.indptr.astype(np.int32),
             indices=adj.indices.astype(np.int32),
             data=adj.data)

    print(f"Graph saved to {output}.npz")
    
if __name__ == '__main__':
    generate_graph()
