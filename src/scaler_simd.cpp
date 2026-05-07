#include "scaler_common.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void compute_stats_block_simd(const double* block,
                              std::size_t rows,
                              std::size_t cols,
                              scaler::Stats& stats) {
    for (std::size_t i = 0; i < rows; ++i) {
        const double* row = block + i * cols;
#pragma omp simd
        for (std::size_t j = 0; j < cols; ++j) {
            const double value = row[j];
            stats.sum[j] += value;
            stats.sumsq[j] += value * value;
            stats.min[j] = value < stats.min[j] ? value : stats.min[j];
            stats.max[j] = value > stats.max[j] ? value : stats.max[j];
        }
    }
}

void transform_block_simd(double* data,
                          std::size_t rows,
                          std::size_t cols,
                          const scaler::Stats& stats,
                          scaler::Mode mode) {
    for (std::size_t i = 0; i < rows; ++i) {
        double* row = data + i * cols;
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
            compute_stats_block_simd(block.data(), rows, cols, stats);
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
            transform_block_simd(block.data(), rows, cols, stats, options.mode);
            scaler::write_exact(output, block.data(), elements);
            processed += rows;
        }
        const double transform_seconds = scaler::now_seconds() - transform_start;

        scaler::print_timing("simd", options, stats_seconds, transform_seconds);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
