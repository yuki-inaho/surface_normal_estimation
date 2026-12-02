#pragma once

#include <cstddef>
#include <cstdint>

namespace patchnormals {

enum class Status : std::uint8_t {
    ok = 0,
    invalid_center = 1,
    insufficient_support = 2,
    ill_conditioned = 3,
    nonpositive_fit = 4,
    numerical_failure = 5,
};

enum class Kernel { direct, optimized };

// Non-owning arrays. The binding validates their layout and extents before entry.
struct Input {
    const double* rho; // Source depth if input_is_depth is set, otherwise inverse depth.
    const double* confidence; // nullptr denotes unit confidence.
    const std::uint8_t* valid; // nullptr denotes unrestricted input.
    const std::int32_t* offsets;
    const double* spatial_weights;
    const double* pair_weights;  // nullptr means no per-pixel pair weights.
    std::size_t height;
    std::size_t width;
    std::size_t support_size;
    bool input_is_depth;
};

struct Options {
    double fx;
    double fy;
    double cx;
    double cy;
    double skew;
    double range_sigma;
    double path_sigma;
    double path_tau;
    double min_eigen_ratio;
    int threads;
    Kernel kernel;
};

// Channels per pixel: all diagnostics, or the unit normal alone.
inline constexpr std::size_t diagnostic_channels = 10;
inline constexpr std::size_t normal_channels = 3;

struct Output {
    double* values;  // (height, width, channels), documented by the Python API.
    std::uint8_t* status;
    // With normal_channels, only the normal is stored and the diagnostics that
    // do not decide the status (effective samples, exact small residuals) are skipped.
    std::size_t channels = diagnostic_channels;
    float* normals_float32 = nullptr;  // Alternative to values for compact normal output.
};

// Python-independent entry point; safe to call while the GIL is released.
// All allocations occur before entering the OpenMP work loop.
struct Workspace;
void compute(const Input& input, const Options& options, Output output, Workspace* workspace = nullptr);

bool openmp_enabled() noexcept;
int openmp_version() noexcept;
int available_processors() noexcept;
bool hardware_fma_enabled() noexcept;

}  // namespace patchnormals
