#include "scaler_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace scaler {
namespace {

std::uint64_t parse_u64(const char* text, const char* name) {
    try {
        std::string value(text);
        std::size_t pos = 0;
        const auto parsed = std::stoull(value, &pos, 10);
        if (pos != value.size() || parsed == 0) {
            throw std::invalid_argument("invalid integer");
        }
        return parsed;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid ") + name + ": " + text);
    }
}

Mode parse_mode(const std::string& text) {
    if (text == "standard") {
        return Mode::Standard;
    }
    if (text == "minmax") {
        return Mode::MinMax;
    }
    throw std::invalid_argument("Mode must be either 'standard' or 'minmax'");
}

std::uint64_t checked_byte_count(std::uint64_t rows, std::uint64_t cols) {
    const auto max = std::numeric_limits<std::uint64_t>::max();
    if (rows != 0 && cols > max / rows) {
        throw std::overflow_error("N * D overflows uint64_t");
    }
    const auto elements = rows * cols;
    if (elements > max / sizeof(double)) {
        throw std::overflow_error("N * D * sizeof(double) overflows uint64_t");
    }
    return elements * sizeof(double);
}

void print_usage(const char* program) {
    std::cerr
        << "Usage: " << program << " input.bin output.bin N D mode [block_rows]\n"
        << "  mode: standard | minmax\n"
        << "  block_rows default: 100000\n";
}

}

Options parse_options(int argc, char** argv) {
    if (argc != 6 && argc != 7) {
        print_usage(argv[0]);
        throw std::invalid_argument("Wrong number of arguments");
    }

    Options options;
    options.input_path = argv[1];
    options.output_path = argv[2];
    options.rows = parse_u64(argv[3], "N");
    options.cols = parse_u64(argv[4], "D");
    options.mode = parse_mode(argv[5]);
    if (argc == 7) {
        options.block_rows = parse_u64(argv[6], "block_rows");
    }

    checked_element_count(options.block_rows, options.cols);
    return options;
}

Stats make_stats(std::size_t cols) {
    Stats stats;
    stats.sum.assign(cols, 0.0);
    stats.sumsq.assign(cols, 0.0);
    stats.min.assign(cols, std::numeric_limits<double>::infinity());
    stats.max.assign(cols, -std::numeric_limits<double>::infinity());
    stats.mean.assign(cols, 0.0);
    stats.variance.assign(cols, 0.0);
    stats.stddev.assign(cols, 0.0);
    return stats;
}

void validate_input_file(const Options& options) {
    if (options.input_path == options.output_path) {
        throw std::runtime_error("Input and output files must be different paths");
    }

    std::ifstream input(options.input_path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("Input file does not exist: " + options.input_path);
    }

    const auto expected = checked_byte_count(options.rows, options.cols);
    const auto end = input.tellg();
    if (end < 0) {
        throw std::runtime_error("Could not determine input file size: " + options.input_path);
    }
    const auto actual = static_cast<std::uint64_t>(end);
    if (actual != expected) {
        throw std::runtime_error(
            "Input file size mismatch: expected " + std::to_string(expected) +
            " bytes, got " + std::to_string(actual) + " bytes");
    }
}

void finalize_stats(Stats& stats, std::uint64_t rows) {
    const auto n = static_cast<double>(rows);
    for (std::size_t j = 0; j < stats.sum.size(); ++j) {
        stats.mean[j] = stats.sum[j] / n;
        const double ex2 = stats.sumsq[j] / n;
        double variance = ex2 - stats.mean[j] * stats.mean[j];
        if (variance < 0.0 && variance > -1e-12) {
            variance = 0.0;
        }
        stats.variance[j] = variance;
        stats.stddev[j] = std::sqrt(std::max(0.0, variance));
    }
}

std::size_t checked_element_count(std::uint64_t rows, std::uint64_t cols) {
    const auto max = static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    if (rows != 0 && cols > max / rows) {
        throw std::overflow_error("Block element count overflows size_t");
    }
    return static_cast<std::size_t>(rows * cols);
}

std::size_t rows_in_next_block(std::uint64_t processed,
                               std::uint64_t total_rows,
                               std::uint64_t block_rows) {
    const auto remaining = total_rows - processed;
    return static_cast<std::size_t>(std::min(remaining, block_rows));
}

void read_exact(std::ifstream& input, double* destination, std::size_t values) {
    auto* out = reinterpret_cast<char*>(destination);
    std::size_t bytes_left = values * sizeof(double);
    while (bytes_left > 0) {
        const auto chunk = static_cast<std::streamsize>(
            std::min<std::size_t>(bytes_left,
                                  static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())));
        input.read(out, chunk);
        if (input.gcount() != chunk) {
            throw std::runtime_error("Unexpected end of input file");
        }
        out += chunk;
        bytes_left -= static_cast<std::size_t>(chunk);
    }
}

void write_exact(std::ofstream& output, const double* source, std::size_t values) {
    const auto* in = reinterpret_cast<const char*>(source);
    std::size_t bytes_left = values * sizeof(double);
    while (bytes_left > 0) {
        const auto chunk = static_cast<std::streamsize>(
            std::min<std::size_t>(bytes_left,
                                  static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())));
        output.write(in, chunk);
        if (!output) {
            throw std::runtime_error("Failed while writing output file");
        }
        in += chunk;
        bytes_left -= static_cast<std::size_t>(chunk);
    }
}

void transform_block(double* data,
                     std::size_t rows,
                     std::size_t cols,
                     const Stats& stats,
                     Mode mode) {
    for (std::size_t i = 0; i < rows; ++i) {
        double* row = data + i * cols;
        for (std::size_t j = 0; j < cols; ++j) {
            if (mode == Mode::Standard) {
                const double denom = stats.stddev[j] == 0.0 ? 1.0 : stats.stddev[j];
                row[j] = (row[j] - stats.mean[j]) / denom;
            } else {
                const double range = stats.max[j] - stats.min[j];
                const double denom = range == 0.0 ? 1.0 : range;
                row[j] = (row[j] - stats.min[j]) / denom;
            }
        }
    }
}

double now_seconds() {
    using clock = std::chrono::steady_clock;
    const auto now = clock::now().time_since_epoch();
    return std::chrono::duration<double>(now).count();
}

std::string mode_name(Mode mode) {
    return mode == Mode::Standard ? "standard" : "minmax";
}

void print_timing(const std::string& version,
                  const Options& options,
                  double stats_seconds,
                  double transform_seconds) {
    std::cout
        << "version=" << version
        << " mode=" << mode_name(options.mode)
        << " N=" << options.rows
        << " D=" << options.cols
        << " block_rows=" << options.block_rows
        << " stats_seconds=" << stats_seconds
        << " transform_seconds=" << transform_seconds
        << " total_seconds=" << (stats_seconds + transform_seconds)
        << '\n';
}

}
