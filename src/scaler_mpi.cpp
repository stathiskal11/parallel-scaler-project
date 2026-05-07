#include "scaler_common.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

namespace {

struct RowRange {
    std::uint64_t start = 0;
    std::uint64_t count = 0;
};

RowRange distribute_rows(std::uint64_t rows, int rank, int size) {
    const auto base = rows / static_cast<std::uint64_t>(size);
    const auto extra = rows % static_cast<std::uint64_t>(size);
    const auto rank_u = static_cast<std::uint64_t>(rank);

    RowRange range;
    range.count = base + (rank_u < extra ? 1 : 0);
    range.start = rank_u * base + std::min(rank_u, extra);
    return range;
}

std::uint64_t ceil_div(std::uint64_t value, std::uint64_t divisor) {
    return value == 0 ? 0 : 1 + (value - 1) / divisor;
}

MPI_Offset byte_offset(std::uint64_t row, std::uint64_t cols) {
    const auto max = static_cast<std::uint64_t>(std::numeric_limits<MPI_Offset>::max());
    if (row != 0 && cols > max / row) {
        throw std::overflow_error("MPI file offset overflow");
    }
    const auto elements = row * cols;
    if (elements > max / sizeof(double)) {
        throw std::overflow_error("MPI file offset overflow");
    }
    return static_cast<MPI_Offset>(elements * sizeof(double));
}

int mpi_count(std::size_t elements) {
    if (elements > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            "MPI count exceeds INT_MAX; reduce block_rows or use a derived datatype");
    }
    return static_cast<int>(elements);
}

void check_mpi(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        throw std::runtime_error(std::string("MPI failure during ") + operation);
    }
}

std::uint64_t max_collective_blocks(std::uint64_t local_rows, std::uint64_t block_rows) {
    const unsigned long long local_blocks =
        static_cast<unsigned long long>(ceil_div(local_rows, block_rows));
    unsigned long long max_blocks = 0;
    check_mpi(MPI_Allreduce(&local_blocks,
                            &max_blocks,
                            1,
                            MPI_UNSIGNED_LONG_LONG,
                            MPI_MAX,
                            MPI_COMM_WORLD),
              "MPI_Allreduce max block count");
    return static_cast<std::uint64_t>(max_blocks);
}

void read_block(MPI_File file,
                std::uint64_t global_start_row,
                std::uint64_t cols,
                double* block,
                std::size_t elements) {
    check_mpi(MPI_File_read_at_all(file,
                                   byte_offset(global_start_row, cols),
                                   block,
                                   mpi_count(elements),
                                   MPI_DOUBLE,
                                   MPI_STATUS_IGNORE),
              "MPI_File_read_at_all");
}

void write_block(MPI_File file,
                 std::uint64_t global_start_row,
                 std::uint64_t cols,
                 const double* block,
                 std::size_t elements) {
    check_mpi(MPI_File_write_at_all(file,
                                    byte_offset(global_start_row, cols),
                                    const_cast<double*>(block),
                                    mpi_count(elements),
                                    MPI_DOUBLE,
                                    MPI_STATUS_IGNORE),
              "MPI_File_write_at_all");
}

void compute_stats_block(const double* block,
                         std::size_t rows,
                         std::size_t cols,
                         scaler::Stats& local) {
    for (std::size_t i = 0; i < rows; ++i) {
        const double* row = block + i * cols;
        for (std::size_t j = 0; j < cols; ++j) {
            const double value = row[j];
            local.sum[j] += value;
            local.sumsq[j] += value * value;
            local.min[j] = std::min(local.min[j], value);
            local.max[j] = std::max(local.max[j], value);
        }
    }
}

void allreduce_stats(const scaler::Stats& local,
                     scaler::Stats& global,
                     std::size_t cols,
                     std::uint64_t rows) {
    if (cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("D exceeds MPI int count limit");
    }
    const int count = static_cast<int>(cols);
    check_mpi(MPI_Allreduce(local.sum.data(), global.sum.data(), count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce sum");
    check_mpi(MPI_Allreduce(local.sumsq.data(), global.sumsq.data(), count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce sumsq");
    check_mpi(MPI_Allreduce(local.min.data(), global.min.data(), count, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD),
              "MPI_Allreduce min");
    check_mpi(MPI_Allreduce(local.max.data(), global.max.data(), count, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
              "MPI_Allreduce max");
    scaler::finalize_stats(global, rows);
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    try {
        const auto options = scaler::parse_options(argc, argv);
        scaler::validate_input_file(options);

        const auto cols = static_cast<std::size_t>(options.cols);
        const auto range = distribute_rows(options.rows, rank, size);
        const auto collective_blocks = max_collective_blocks(range.count, options.block_rows);
        const auto max_local_block_rows = std::min<std::uint64_t>(options.block_rows,
                                                                  std::max<std::uint64_t>(range.count, 1));
        const auto max_elements = scaler::checked_element_count(max_local_block_rows, options.cols);
        std::vector<double> block(max_elements);

        auto local = scaler::make_stats(cols);
        auto global = scaler::make_stats(cols);

        MPI_File input_file;
        check_mpi(MPI_File_open(MPI_COMM_WORLD,
                                options.input_path.c_str(),
                                MPI_MODE_RDONLY,
                                MPI_INFO_NULL,
                                &input_file),
                  "MPI_File_open input");

        MPI_Barrier(MPI_COMM_WORLD);
        const double stats_start = MPI_Wtime();
        for (std::uint64_t block_index = 0; block_index < collective_blocks; ++block_index) {
            const std::uint64_t processed = block_index * options.block_rows;
            const auto rows = processed < range.count
                                  ? scaler::rows_in_next_block(processed, range.count, options.block_rows)
                                  : static_cast<std::size_t>(0);
            const auto elements = scaler::checked_element_count(rows, options.cols);
            const auto global_row = range.start + std::min(processed, range.count);
            read_block(input_file, global_row, options.cols, block.data(), elements);
            if (rows > 0) {
                compute_stats_block(block.data(), rows, cols, local);
            }
        }
        allreduce_stats(local, global, cols, options.rows);
        MPI_Barrier(MPI_COMM_WORLD);
        const double stats_seconds = MPI_Wtime() - stats_start;

        MPI_File output_file;
        check_mpi(MPI_File_open(MPI_COMM_WORLD,
                                options.output_path.c_str(),
                                MPI_MODE_CREATE | MPI_MODE_WRONLY,
                                MPI_INFO_NULL,
                                &output_file),
                  "MPI_File_open output");
        check_mpi(MPI_File_set_size(output_file, byte_offset(options.rows, options.cols)),
                  "MPI_File_set_size output");

        MPI_Barrier(MPI_COMM_WORLD);
        const double transform_start = MPI_Wtime();
        for (std::uint64_t block_index = 0; block_index < collective_blocks; ++block_index) {
            const std::uint64_t processed = block_index * options.block_rows;
            const auto rows = processed < range.count
                                  ? scaler::rows_in_next_block(processed, range.count, options.block_rows)
                                  : static_cast<std::size_t>(0);
            const auto elements = scaler::checked_element_count(rows, options.cols);
            const auto global_row = range.start + std::min(processed, range.count);
            read_block(input_file, global_row, options.cols, block.data(), elements);
            if (rows > 0) {
                scaler::transform_block(block.data(), rows, cols, global, options.mode);
            }
            write_block(output_file, global_row, options.cols, block.data(), elements);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        const double transform_seconds = MPI_Wtime() - transform_start;

        check_mpi(MPI_File_close(&input_file), "MPI_File_close input");
        check_mpi(MPI_File_close(&output_file), "MPI_File_close output");

        if (rank == 0) {
            scaler::print_timing("mpi", options, stats_seconds, transform_seconds);
        }

        MPI_Finalize();
        return 0;
    } catch (const std::exception& error) {
        if (rank == 0) {
            std::cerr << "error: " << error.what() << '\n';
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
