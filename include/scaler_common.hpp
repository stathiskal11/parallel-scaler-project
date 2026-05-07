#ifndef SCALER_COMMON_HPP
#define SCALER_COMMON_HPP

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace scaler {

enum class Mode {
    Standard,
    MinMax
};

struct Options {
    std::string input_path;
    std::string output_path;
    std::uint64_t rows = 0;
    std::uint64_t cols = 0;
    Mode mode = Mode::Standard;
    std::uint64_t block_rows = 100000;
};

struct Stats {
    std::vector<double> sum;
    std::vector<double> sumsq;
    std::vector<double> min;
    std::vector<double> max;
    std::vector<double> mean;
    std::vector<double> variance;
    std::vector<double> stddev;
};

Options parse_options(int argc, char** argv);
Stats make_stats(std::size_t cols);
void validate_input_file(const Options& options);
void finalize_stats(Stats& stats, std::uint64_t rows);

std::size_t checked_element_count(std::uint64_t rows, std::uint64_t cols);
std::size_t rows_in_next_block(std::uint64_t processed,
                               std::uint64_t total_rows,
                               std::uint64_t block_rows);

void read_exact(std::ifstream& input, double* destination, std::size_t values);
void write_exact(std::ofstream& output, const double* source, std::size_t values);
void transform_block(double* data,
                     std::size_t rows,
                     std::size_t cols,
                     const Stats& stats,
                     Mode mode);

double now_seconds();
std::string mode_name(Mode mode);
void print_timing(const std::string& version,
                  const Options& options,
                  double stats_seconds,
                  double transform_seconds);

}  // namespace scaler

#endif  // SCALER_COMMON_HPP
