#include <cstdlib>
#include <ctime>
#include <stdio.h>
#define ARRAY_SIZE 1000000
#define BLOCK_SIZE 1024
#define BLOCK_SIZE_MATMUL 32
#define M 1024
#define N 1024
#define K 1024

void vector_add_cpu(float *a, float *b, float *c, int n) {
  for (int i = 0; i < n; i++) {
    c[i] = a[i] + b[i];
  }
}

void matmul_naive_cpu(float *A, float *B, float *C, int m, int n, int k) {
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      float sum = 0.0f;
      for (int l = 0; l < k; l++) {
        sum += A[i * k + l] * B[l * n + j];
      }
      C[i * n + j] = sum;
    }
  }
}

__global__ void vector_add_cu(float *a, float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

__global__ void matmul_naive_cu(float *A, float *B, float *C, int m, int n,
                                int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < m && col < n) {
    float sum = 0.0f;
    for (int l = 0; l < k; l++) {
      sum += A[row * k + l] * B[l * n + col];
    }
    C[row * n + col] = sum;
  }
}

void random_vector(float *v, int n) {
  for (int i = 0; i < n; i++)
    v[i] = (float)rand() / RAND_MAX;
}

void random_matrix(float *A, int m, int n) {
  for (int i = 0; i < m * n; i++)
    A[i] = (float)rand() / RAND_MAX;
}

double getTime() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main() {
  float *h_a, *h_b, *h_cpu, *h_cu, *h_A, *h_B, *h_CPU, *h_CU;
  float *d_a, *d_b, *d_c, *d_A, *d_B, *d_C;

  size_t size = ARRAY_SIZE * sizeof(float);

  size_t size_A = M * K * sizeof(float);
  size_t size_B = K * N * sizeof(float);
  size_t size_C = M * N * sizeof(float);

  h_a = (float *)malloc(size);
  h_b = (float *)malloc(size);
  h_cpu = (float *)malloc(size);
  h_cu = (float *)malloc(size);

  h_A = (float *)malloc(size_A);
  h_B = (float *)malloc(size_B);
  h_CPU = (float *)malloc(size_C);
  h_CU = (float *)malloc(size_C);

  srand(time(NULL));
  random_vector(h_a, ARRAY_SIZE);
  random_vector(h_b, ARRAY_SIZE);

  random_matrix(h_A, M, K);
  random_matrix(h_B, K, N);

  cudaMalloc(&d_a, size);
  cudaMalloc(&d_b, size);
  cudaMalloc(&d_c, size);

  cudaMalloc(&d_A, size_A);
  cudaMalloc(&d_B, size_B);
  cudaMalloc(&d_C, size_C);

  cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

  cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice);

  int num_blocks = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;

  printf("====== For Vector Addition ======\n");
  // Perform Warmup Runs
  printf("Doing the warmup!\n");
  for (int i = 0; i < 3; i++) {
    vector_add_cpu(h_a, h_b, h_cpu, ARRAY_SIZE);
    vector_add_cu<<<num_blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, ARRAY_SIZE);
    cudaDeviceSynchronize();
  }

  // Benchmarking
  int epochs = 20;
  double total_cpu_time = 0.0;
  for (int i = 0; i < epochs; i++) {
    double start = getTime();
    vector_add_cpu(h_a, h_b, h_cpu, ARRAY_SIZE);
    cudaDeviceSynchronize();
    double end = getTime();
    total_cpu_time += end - start;
  }
  printf("Average CPU Time: %fms\n", 1000 * total_cpu_time / epochs);

  double total_cu_time = 0.0;
  for (int i = 0; i < epochs; i++) {
    double start = getTime();
    vector_add_cu<<<num_blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, ARRAY_SIZE);
    cudaDeviceSynchronize();
    double end = getTime();
    total_cu_time += end - start;
  }
  printf("Average CUDA Time: %fms\n", 1000 * total_cu_time / epochs);

  // Verification
  cudaMemcpy(h_cu, d_c, size, cudaMemcpyDeviceToHost);
  bool correct = true;
  for (int i = 0; i < ARRAY_SIZE; i++) {
    if (fabs(h_cpu[i] - h_cu[i]) > 1e-5) {
      correct = false;
      printf("There is a discrpency between CPU & CUDA\n");
      break;
    }
  }

  printf("Speedup: (CPU vs GPU): %fx\n", total_cpu_time / total_cu_time);

  dim3 blockDim(BLOCK_SIZE_MATMUL, BLOCK_SIZE_MATMUL);
  dim3 gridDim((N + BLOCK_SIZE_MATMUL - 1) / BLOCK_SIZE_MATMUL,
               (M + BLOCK_SIZE_MATMUL - 1) / BLOCK_SIZE_MATMUL);

  printf("====== For MatMul ======\n");
  // Perform Warmup Runs
  printf("Doing the warmup!\n");
  for (int i = 0; i < 3; i++) {
    matmul_naive_cpu(h_A, h_B, h_CPU, M, N, K);
    matmul_naive_cu<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();
  }

  // Benchmarking
  double total_cpu_time_2 = 0.0;
  for (int i = 0; i < epochs; i++) {
    double start = getTime();
    matmul_naive_cpu(h_A, h_B, h_CPU, M, N, K);
    cudaDeviceSynchronize();
    double end = getTime();
    total_cpu_time_2 += end - start;
  }
  printf("Average CPU Time: %fms\n", 1000 * total_cpu_time_2 / epochs);

  double total_cu_time_2 = 0.0;
  for (int i = 0; i < epochs; i++) {
    double start = getTime();
    matmul_naive_cu<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();
    double end = getTime();
    total_cu_time_2 += end - start;
  }
  printf("Average CUDA Time: %fms\n", 1000 * total_cu_time_2 / epochs);

  // Verification
  cudaMemcpy(h_CU, d_C, size_C, cudaMemcpyDeviceToHost);
  bool correct2 = true;
  for (int i = 0; i < M * N; i++) {
    if (fabs(h_CU[i] - h_CPU[i]) > 1e-3) {
      correct2 = false;
      printf("There is a discrpency between CPU & CUDA\n");
      break;
    }
  }

  printf("Speedup: (CPU vs GPU): %fx\n", total_cpu_time_2 / total_cu_time_2);

  free(h_a);
  free(h_b);
  free(h_cpu);
  free(h_cu);
  free(h_A);
  free(h_B);
  free(h_CU);
  free(h_CPU);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
  return 0;
}
