#if !defined(__CUDACC__)

#include <iostream>

int main() {
    std::cerr << "CUDA build requires nvcc and the CUDA Toolkit.\n";
    return 1;
}

#else

#include "scaler_common.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace {

constexpr int kThreadsPerBlock = 256;

void check_cuda(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
    }
}

__global__ void stats_kernel(const double* data,
                             std::size_t rows,
                             std::size_t cols,
                             double* partial_sum,
                             double* partial_sumsq,
                             double* partial_min,
                             double* partial_max) {
    extern __shared__ double shared[];
    double* s_sum = shared;
    double* s_sumsq = s_sum + blockDim.x;
    double* s_min = s_sumsq + blockDim.x;
    double* s_max = s_min + blockDim.x;

    const std::size_t col = static_cast<std::size_t>(blockIdx.x);
    const int tid = threadIdx.x;

    double sum = 0.0;
    double sumsq = 0.0;
    double min_value = INFINITY;
    double max_value = -INFINITY;

    for (std::size_t row = static_cast<std::size_t>(tid); row < rows; row += blockDim.x) {
        const double value = data[row * cols + col];
        sum += value;
        sumsq += value * value;
        min_value = fmin(min_value, value);
        max_value = fmax(max_value, value);
    }

    s_sum[tid] = sum;
    s_sumsq[tid] = sumsq;
    s_min[tid] = min_value;
    s_max[tid] = max_value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sumsq[tid] += s_sumsq[tid + stride];
            s_min[tid] = fmin(s_min[tid], s_min[tid + stride]);
            s_max[tid] = fmax(s_max[tid], s_max[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sum[col] = s_sum[0];
        partial_sumsq[col] = s_sumsq[0];
        partial_min[col] = s_min[0];
        partial_max[col] = s_max[0];
    }
}

__global__ void scale_kernel(double* data,
                             std::size_t elements,
                             std::size_t cols,
                             const double* mean,
                             const double* stddev,
                             const double* min_values,
                             const double* max_values,
                             int mode) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t pos = idx; pos < elements; pos += stride) {
        const std::size_t col = pos % cols;
        const double value = data[pos];
        if (mode == 0) {
            const double denom = stddev[col] == 0.0 ? 1.0 : stddev[col];
            data[pos] = (value - mean[col]) / denom;
        } else {
            const double range = max_values[col] - min_values[col];
            const double denom = range == 0.0 ? 1.0 : range;
            data[pos] = (value - min_values[col]) / denom;
        }
    }
}

void accumulate_partial_stats(const std::vector<double>& partial_sum,
                              const std::vector<double>& partial_sumsq,
                              const std::vector<double>& partial_min,
                              const std::vector<double>& partial_max,
                              scaler::Stats& stats) {
    for (std::size_t j = 0; j < stats.sum.size(); ++j) {
        stats.sum[j] += partial_sum[j];
        stats.sumsq[j] += partial_sumsq[j];
        stats.min[j] = std::min(stats.min[j], partial_min[j]);
        stats.max[j] = std::max(stats.max[j], partial_max[j]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = scaler::parse_options(argc, argv);
        scaler::validate_input_file(options);

        const auto cols = static_cast<std::size_t>(options.cols);
        const auto max_elements = scaler::checked_element_count(options.block_rows, options.cols);
        std::vector<double> block(max_elements);
        auto stats = scaler::make_stats(cols);

        double* d_block = nullptr;
        double* d_sum = nullptr;
        double* d_sumsq = nullptr;
        double* d_min = nullptr;
        double* d_max = nullptr;
        double* d_mean = nullptr;
        double* d_stddev = nullptr;

        check_cuda(cudaMalloc(&d_block, max_elements * sizeof(double)), "cudaMalloc d_block");
        check_cuda(cudaMalloc(&d_sum, cols * sizeof(double)), "cudaMalloc d_sum");
        check_cuda(cudaMalloc(&d_sumsq, cols * sizeof(double)), "cudaMalloc d_sumsq");
        check_cuda(cudaMalloc(&d_min, cols * sizeof(double)), "cudaMalloc d_min");
        check_cuda(cudaMalloc(&d_max, cols * sizeof(double)), "cudaMalloc d_max");
        check_cuda(cudaMalloc(&d_mean, cols * sizeof(double)), "cudaMalloc d_mean");
        check_cuda(cudaMalloc(&d_stddev, cols * sizeof(double)), "cudaMalloc d_stddev");

        std::vector<double> partial_sum(cols);
        std::vector<double> partial_sumsq(cols);
        std::vector<double> partial_min(cols);
        std::vector<double> partial_max(cols);

        std::ifstream input(options.input_path, std::ios::binary);
        if (!input) {
            throw std::runtime_error("Cannot open input file: " + options.input_path);
        }

        const double stats_start = scaler::now_seconds();
        std::uint64_t processed = 0;
        while (processed < options.rows) {
            const auto rows = scaler::rows_in_next_block(processed, options.rows, options.block_rows);
            const auto elements = scaler::checked_element_count(rows, options.cols);
            scaler::read_exact(input, block.data(), elements);

            check_cuda(cudaMemcpy(d_block, block.data(), elements * sizeof(double), cudaMemcpyHostToDevice),
                       "cudaMemcpy input block H2D");
            const std::size_t shared_bytes = 4 * kThreadsPerBlock * sizeof(double);
            stats_kernel<<<static_cast<unsigned int>(cols), kThreadsPerBlock, shared_bytes>>>(
                d_block, rows, cols, d_sum, d_sumsq, d_min, d_max);
            check_cuda(cudaGetLastError(), "stats_kernel launch");
            check_cuda(cudaDeviceSynchronize(), "stats_kernel synchronize");

            check_cuda(cudaMemcpy(partial_sum.data(), d_sum, cols * sizeof(double), cudaMemcpyDeviceToHost),
                       "cudaMemcpy partial sum D2H");
            check_cuda(cudaMemcpy(partial_sumsq.data(), d_sumsq, cols * sizeof(double), cudaMemcpyDeviceToHost),
                       "cudaMemcpy partial sumsq D2H");
            check_cuda(cudaMemcpy(partial_min.data(), d_min, cols * sizeof(double), cudaMemcpyDeviceToHost),
                       "cudaMemcpy partial min D2H");
            check_cuda(cudaMemcpy(partial_max.data(), d_max, cols * sizeof(double), cudaMemcpyDeviceToHost),
                       "cudaMemcpy partial max D2H");

            accumulate_partial_stats(partial_sum, partial_sumsq, partial_min, partial_max, stats);
            processed += rows;
        }
        scaler::finalize_stats(stats, options.rows);
        const double stats_seconds = scaler::now_seconds() - stats_start;

        check_cuda(cudaMemcpy(d_mean, stats.mean.data(), cols * sizeof(double), cudaMemcpyHostToDevice),
                   "cudaMemcpy mean H2D");
        check_cuda(cudaMemcpy(d_stddev, stats.stddev.data(), cols * sizeof(double), cudaMemcpyHostToDevice),
                   "cudaMemcpy stddev H2D");
        check_cuda(cudaMemcpy(d_min, stats.min.data(), cols * sizeof(double), cudaMemcpyHostToDevice),
                   "cudaMemcpy min H2D");
        check_cuda(cudaMemcpy(d_max, stats.max.data(), cols * sizeof(double), cudaMemcpyHostToDevice),
                   "cudaMemcpy max H2D");

        input.clear();
        input.seekg(0, std::ios::beg);
        std::ofstream output(options.output_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("Cannot open output file: " + options.output_path);
        }

        const double transform_start = scaler::now_seconds();
        processed = 0;
        while (processed < options.rows) {
            const auto rows = scaler::rows_in_next_block(processed, options.rows, options.block_rows);
            const auto elements = scaler::checked_element_count(rows, options.cols);
            scaler::read_exact(input, block.data(), elements);
            check_cuda(cudaMemcpy(d_block, block.data(), elements * sizeof(double), cudaMemcpyHostToDevice),
                       "cudaMemcpy transform block H2D");

            const int grid = 256;
            const int mode = options.mode == scaler::Mode::Standard ? 0 : 1;
            scale_kernel<<<grid, kThreadsPerBlock>>>(
                d_block, elements, cols, d_mean, d_stddev, d_min, d_max, mode);
            check_cuda(cudaGetLastError(), "scale_kernel launch");
            check_cuda(cudaDeviceSynchronize(), "scale_kernel synchronize");

            check_cuda(cudaMemcpy(block.data(), d_block, elements * sizeof(double), cudaMemcpyDeviceToHost),
                       "cudaMemcpy output block D2H");
            scaler::write_exact(output, block.data(), elements);
            processed += rows;
        }
        const double transform_seconds = scaler::now_seconds() - transform_start;

        cudaFree(d_block);
        cudaFree(d_sum);
        cudaFree(d_sumsq);
        cudaFree(d_min);
        cudaFree(d_max);
        cudaFree(d_mean);
        cudaFree(d_stddev);

        scaler::print_timing("cuda", options, stats_seconds, transform_seconds);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

#endif  // __CUDACC__
