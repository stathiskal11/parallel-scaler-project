#include "scaler_common.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include <omp.h>

namespace {

struct ThreadStats {
    std::vector<double> sum;
    std::vector<double> sumsq;
    std::vector<double> min;
    std::vector<double> max;

    ThreadStats(int threads, std::size_t cols)
        : sum(static_cast<std::size_t>(threads) * cols),
          sumsq(static_cast<std::size_t>(threads) * cols),
          min(static_cast<std::size_t>(threads) * cols),
          max(static_cast<std::size_t>(threads) * cols) {}

    void reset() {
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(sumsq.begin(), sumsq.end(), 0.0);
        std::fill(min.begin(), min.end(), std::numeric_limits<double>::infinity());
        std::fill(max.begin(), max.end(), -std::numeric_limits<double>::infinity());
    }
};

void compute_stats_block_omp(const double* block,
                             std::size_t rows,
                             std::size_t cols,
                             ThreadStats& local,
                             scaler::Stats& global) {
    local.reset();

#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        double* thread_sum = local.sum.data() + static_cast<std::size_t>(tid) * cols;
        double* thread_sumsq = local.sumsq.data() + static_cast<std::size_t>(tid) * cols;
        double* thread_min = local.min.data() + static_cast<std::size_t>(tid) * cols;
        double* thread_max = local.max.data() + static_cast<std::size_t>(tid) * cols;

#pragma omp for schedule(static)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(rows); ++i) {
            const double* row = block + static_cast<std::size_t>(i) * cols;
#pragma omp simd
            for (std::size_t j = 0; j < cols; ++j) {
                const double value = row[j];
                thread_sum[j] += value;
                thread_sumsq[j] += value * value;
                thread_min[j] = value < thread_min[j] ? value : thread_min[j];
                thread_max[j] = value > thread_max[j] ? value : thread_max[j];
            }
        }
    }

    const int threads = omp_get_max_threads();
    for (int t = 0; t < threads; ++t) {
        const auto offset = static_cast<std::size_t>(t) * cols;
        for (std::size_t j = 0; j < cols; ++j) {
            global.sum[j] += local.sum[offset + j];
            global.sumsq[j] += local.sumsq[offset + j];
            global.min[j] = std::min(global.min[j], local.min[offset + j]);
            global.max[j] = std::max(global.max[j], local.max[offset + j]);
        }
    }
}

void transform_block_omp(double* data,
                         std::size_t rows,
                         std::size_t cols,
                         const scaler::Stats& stats,
                         scaler::Mode mode) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(rows); ++i) {
        double* row = data + static_cast<std::size_t>(i) * cols;
        if (mode == scaler::Mode::Standard) {
#pragma omp simd
            for (std::size_t j = 0; j < cols; ++j) {
                const double denom = stats.stddev[j] == 0.0 ? 1.0 : stats.stddev[j];
                row[j] = (row[j] - stats.mean[j]) / denom;
            }
        } else {
#pragma omp simd
            for (std::size_t j = 0; j < cols; ++j) {
                const double range = stats.max[j] - stats.min[j];
                const double denom = range == 0.0 ? 1.0 : range;
                row[j] = (row[j] - stats.min[j]) / denom;
            }
        }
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
        ThreadStats local(omp_get_max_threads(), cols);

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
            compute_stats_block_omp(block.data(), rows, cols, local, stats);
            processed += rows;
        }
        scaler::finalize_stats(stats, options.rows);
        const double stats_seconds = scaler::now_seconds() - stats_start;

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
            transform_block_omp(block.data(), rows, cols, stats, options.mode);
            scaler::write_exact(output, block.data(), elements);
            processed += rows;
        }
        const double transform_seconds = scaler::now_seconds() - transform_start;

        scaler::print_timing("openmp", options, stats_seconds, transform_seconds);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
