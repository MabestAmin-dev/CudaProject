GPU PageRank Project - README
=============================

This project demonstrates a custom CUDA implementation of the PageRank algorithm
and compares its performance to Gunrock, a highly optimized GPU graph processing framework.

---

HOW TO RUN: Custom CUDA PageRank
--------------------------------

1. Convert the graph from NPZ to binary format:

   Run the following Python script to convert the provided `graph_data.npz` into 
   `graph_data.bin` (which is used by the CUDA kernel):

       python3 NpzToBinConverter.py

   You should see:
       "graph_data.bin successfully written."

2. Compile the CUDA PageRank code using nvcc:

   If you're using Google Colab (Tesla T4 GPU), compile with:

       !nvcc -arch=sm_75 -o pagerank PageRank.cu

3. Run the compiled executable:

       !./pagerank

4. Sample Output:

Top 10 nodes by rank:
Node 5016: 0.000334027
Node 9070: 0.000328956
...
My CUDA PageRank Elapsed Time: 5.88 ms


---

HOW TO RUN: Gunrock PageRank
----------------------------

1. Clone the Gunrock GitHub repository:

    !git clone --recursive https://github.com/gunrock/gunrock.git
    !mkdir -p gunrock/build
    %cd gunrock/build
    !cmake .. -DCMAKE_CUDA_ARCHITECTURES=75
    !make pr -j

2. Upload your `.mtx` graph file:

In Colab, run:

    from google.colab import files
    uploaded = files.upload()  # Upload `graph_data.mtx` here

3. Move the `.mtx` file and run Gunrock:

    !mkdir -p ../dataset/large
    !mv graph_data.mtx ../dataset/large/
    !./bin/pr --market=../dataset/large/graph_data.mtx --num_runs=3

This will benchmark Gunrock's implementation of PageRank and return timing + results.

---

Project Author: Mabest Amin  
Final Project – Topics in System Software  
June 2025
