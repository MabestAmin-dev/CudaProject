/**
 * PageRank.cu
 * -----------
 * CUDA implementation of the PageRank algorithm using a push-based approach.
 *
 * This program reads a graph in Compressed Sparse Row (CSR) format from a binary file,
 * computes the PageRank values over multiple iterations using a CUDA kernel, and outputs
 * the top-ranked nodes. Each CUDA thread processes one node and distributes its rank 
 * contribution to its out-neighbors using atomic operations.
 *
 * Features:
 * - Input: CSR graph loaded from 'graph_data.bin' (generated from .npz)
 * - Push-based kernel with atomicAdd for rank updates
 * - Fixed number of iterations (MAX_ITER = 50)
 * - Uses cudaEvent_t for measuring GPU kernel execution time
 *
 * To compile on Google Colab (Tesla T4 GPU):
 *     !nvcc -arch=sm_75 -o pagerank PageRank.cu
 *
 * Example output:
 *     Top 10 nodes by rank:
 *     Node 5016: 0.000334
 *     ...
 *     My CUDA PageRank Elapsed Time: 5.88 ms
 *
 * Author: Mabest Amin
 * Final Project – Topics in System Software
 * June 2025
 */

%%writefile pagerank.cu
#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>

#define MAX_ITER 50
#define DAMPING 0.85f

__global__ void pagerank_push_kernel(
    const int* indptr, const int* indices,
    const float* rank_old, float* rank_new,
    int num_nodes)
{
    int src = blockDim.x * blockIdx.x + threadIdx.x;
    if (src >= num_nodes) return;

    int start = indptr[src];
    int end = indptr[src + 1];
    int out_degree = end - start;

    if (out_degree == 0) return;

    float contribution = rank_old[src] / out_degree;

    for (int j = start; j < end; ++j) {
        int dst = indices[j];
        atomicAdd(&rank_new[dst], contribution);
    }
}

void load_csr(const char* filename,
              std::vector<int>& indptr,
              std::vector<int>& indices,
              std::vector<float>& data) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        std::cerr << "Error opening file\n";
        exit(1);
    }

    int n;
    fread(&n, sizeof(int), 1, f);
    indptr.resize(n); fread(indptr.data(), sizeof(int), n, f);

    fread(&n, sizeof(int), 1, f);
    indices.resize(n); fread(indices.data(), sizeof(int), n, f);

    fread(&n, sizeof(int), 1, f);
    data.resize(n); fread(data.data(), sizeof(float), n, f);

    fclose(f);
}

int main() {
    std::vector<int> h_indptr, h_indices;
    std::vector<float> h_data;

    load_csr("graph_data.bin", h_indptr, h_indices, h_data);

    int num_nodes = h_indptr.size() - 1;

    float *d_rank_old, *d_rank_new;
    int *d_indptr, *d_indices;
    float *d_data;

    std::vector<float> h_rank(num_nodes, 1.0f / num_nodes);

    cudaMalloc(&d_indptr, sizeof(int) * h_indptr.size());
    cudaMalloc(&d_indices, sizeof(int) * h_indices.size());
    cudaMalloc(&d_data, sizeof(float) * h_data.size());
    cudaMalloc(&d_rank_old, sizeof(float) * num_nodes);
    cudaMalloc(&d_rank_new, sizeof(float) * num_nodes);

    cudaMemcpy(d_indptr, h_indptr.data(), sizeof(int) * h_indptr.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_indices, h_indices.data(), sizeof(int) * h_indices.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_data, h_data.data(), sizeof(float) * h_data.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rank_old, h_rank.data(), sizeof(float) * num_nodes, cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (num_nodes + blockSize - 1) / blockSize;

    // CUDA timing setup
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    for (int iter = 0; iter < MAX_ITER; ++iter) {
        cudaMemset(d_rank_new, 0, sizeof(float) * num_nodes);

        pagerank_push_kernel<<<gridSize, blockSize>>>(
            d_indptr, d_indices, d_rank_old, d_rank_new, num_nodes);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "CUDA Error at iteration " << iter << ": " << cudaGetErrorString(err) << "\n";
            break;
        }

        cudaMemcpy(h_rank.data(), d_rank_new, sizeof(float) * num_nodes, cudaMemcpyDeviceToHost);
        for (int i = 0; i < num_nodes; ++i) {
            h_rank[i] = (1.0f - DAMPING) / num_nodes + DAMPING * h_rank[i];
        }
        cudaMemcpy(d_rank_old, h_rank.data(), sizeof(float) * num_nodes, cudaMemcpyHostToDevice);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(h_rank.data(), d_rank_old, sizeof(float) * num_nodes, cudaMemcpyDeviceToHost);

    std::vector<std::pair<int, float>> ranked_nodes;
    for (int i = 0; i < num_nodes; ++i) {
        ranked_nodes.emplace_back(i, h_rank[i]);
    }

    std::sort(ranked_nodes.begin(), ranked_nodes.end(),
              [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                  return a.second > b.second;
              });

    std::cout << "Top 10 nodes by rank:\n";
    for (int i = 0; i < 10 && i < num_nodes; ++i) {
        std::cout << "Node " << ranked_nodes[i].first << ": " << ranked_nodes[i].second << "\n";
    }

    std::cout << "My CUDA PageRank Elapsed Time: " << milliseconds << " ms\n";

    cudaFree(d_indptr);
    cudaFree(d_indices);
    cudaFree(d_data);
    cudaFree(d_rank_old);
    cudaFree(d_rank_new);

    return 0;
}