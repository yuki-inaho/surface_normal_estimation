#include "core.hpp"
#include "workspace.hpp"
#include "geometry.hpp"
#include "ndarray.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace {

using depth_normals::binding::Array;
using depth_normals::binding::MemoryRange;
using depth_normals::binding::checked_product;
using depth_normals::binding::memory_range;
using depth_normals::binding::overlaps;

void compute(
    Array<const double, 2> rho, Array<const double, 2> confidence,
    Array<const std::uint8_t, 2> valid, Array<const std::int32_t, 2> offsets,
    Array<const double, 1> spatial_weights, Array<const double, 3> pair_weights,
    double fx, double fy, double cx, double cy, double skew,
    double range_sigma, double path_sigma, double path_tau, double min_eigen_ratio,
    int threads, const std::string& kernel,
    nb::ndarray<nb::ndim<3>, nb::c_contig, nb::device::cpu> out, Array<std::uint8_t, 2> status, bool input_is_depth,
    patchnormals::Workspace* workspace) {
    const auto height = rho.shape(0);
    const auto width = rho.shape(1);
    if (height == 0 || width == 0) {
        throw std::invalid_argument("rho must have non-empty image dimensions");
    }
    const auto pixels = checked_product(height, width, "image");
    const auto channels = out.shape(2);
    if (channels != patchnormals::diagnostic_channels && channels != patchnormals::normal_channels) {
        throw std::invalid_argument("out must have 10 diagnostic channels or 3 normal channels");
    }
    const bool single_precision = out.dtype() == nb::dtype<float>();
    if (!single_precision && out.dtype() != nb::dtype<double>()) {
        throw nb::type_error("out dtype must be float32 or float64");
    }
    if (single_precision && channels != patchnormals::normal_channels) {
        throw std::invalid_argument("diagnostic output requires float64");
    }
    const auto alignment = single_precision ? alignof(float) : alignof(double);
    if (reinterpret_cast<std::uintptr_t>(out.data()) % alignment != 0) {
        throw std::invalid_argument("out must have aligned storage");
    }
    const auto output_count = checked_product(pixels, channels, "output");
    const bool no_confidence = confidence.shape(0) == 0 && confidence.shape(1) == 0;
    const bool no_mask = valid.shape(0) == 0 && valid.shape(1) == 0;
    if ((!no_confidence && (confidence.shape(0) != height || confidence.shape(1) != width)) ||
        (!no_mask && (valid.shape(0) != height || valid.shape(1) != width))) {
        throw std::invalid_argument("confidence and valid must match rho.shape");
    }
    if (offsets.shape(1) != 2) {
        throw std::invalid_argument("offsets must have shape (M, 2)");
    }
    const auto support_size = offsets.shape(0);
    checked_product(support_size, std::size_t{2}, "offsets");
    if (spatial_weights.shape(0) != support_size) {
        throw std::invalid_argument("spatial_weights must have shape (M,)");
    }
    const bool no_pair_weights = pair_weights.shape(0) == 0 &&
                                 pair_weights.shape(1) == 0 && pair_weights.shape(2) == 0;
    if (!no_pair_weights && (pair_weights.shape(0) != height ||
        pair_weights.shape(1) != width || pair_weights.shape(2) != support_size)) {
        throw std::invalid_argument("pair_weights must have shape (H, W, M), or (0, 0, 0)");
    }
    const auto pair_count = no_pair_weights ? 0 : checked_product(pixels, support_size, "pair weights");
    if (out.shape(0) != height || out.shape(1) != width ||
        status.shape(0) != height || status.shape(1) != width) {
        throw std::invalid_argument("out must have shape (H, W, 10) or (H, W, 3), status (H, W)");
    }
    if (!(std::isfinite(fx) && fx > 0 && std::isfinite(fy) && fy > 0 &&
          std::isfinite(cx) && std::isfinite(cy) && std::isfinite(skew))) {
        throw std::invalid_argument("camera parameters must be finite, with fx and fy positive");
    }
    if (!(std::isfinite(range_sigma) && range_sigma >= 0 &&
          std::isfinite(path_sigma) && path_sigma >= 0 &&
          std::isfinite(path_tau) && path_tau > 0 &&
          std::isfinite(min_eigen_ratio) && min_eigen_ratio >= 0 && min_eigen_ratio < 1)) {
        throw std::invalid_argument("invalid weight scale or min_eigen_ratio");
    }
    if (threads < 1) {
        throw std::invalid_argument("threads must be at least 1");
    }
    patchnormals::Kernel selected;
    if (kernel == "direct") {
        selected = patchnormals::Kernel::direct;
    } else if (kernel == "optimized") {
        selected = patchnormals::Kernel::optimized;
    } else {
        throw std::invalid_argument("kernel must be 'direct' or 'optimized'");
    }

    // Output conversion is disabled below. Reject aliasing that would overwrite
    // inputs during a released-GIL or multi-threaded invocation.
    const auto out_range = memory_range(out.data(), output_count, out.itemsize());
    const auto status_range = memory_range(status.data(), pixels, sizeof(std::uint8_t));
    const std::vector<MemoryRange> inputs = {
        memory_range(rho.data(), pixels, sizeof(double)),
        memory_range(confidence.data(), no_confidence ? 0 : pixels, sizeof(double)),
        memory_range(valid.data(), no_mask ? 0 : pixels, sizeof(std::uint8_t)),
        memory_range(offsets.data(), support_size * 2, sizeof(std::int32_t)),
        memory_range(spatial_weights.data(), support_size, sizeof(double)),
        memory_range(pair_weights.data(), pair_count, sizeof(double)),
    };
    if (overlaps(out_range, status_range)) {
        throw std::invalid_argument("out and status must not overlap");
    }
    for (const auto range : inputs) {
        if (overlaps(out_range, range) || overlaps(status_range, range)) {
            throw std::invalid_argument("output arrays must not overlap inputs");
        }
    }
    const patchnormals::Input input{
        rho.data(), no_confidence ? nullptr : confidence.data(), no_mask ? nullptr : valid.data(),
        offsets.data(), spatial_weights.data(), no_pair_weights ? nullptr : pair_weights.data(),
        height, width, support_size, input_is_depth};
    const patchnormals::Options options{
        fx, fy, cx, cy, skew, range_sigma, path_sigma, path_tau, min_eigen_ratio, threads, selected};
    const patchnormals::Output output{
        single_precision ? nullptr : static_cast<double*>(out.data()), status.data(), channels,
        single_precision ? static_cast<float*>(out.data()) : nullptr};
    {
        nb::gil_scoped_release release;
        patchnormals::compute(input, options, output, workspace);
    }
}

}  // namespace

void bind_methods(nb::module_& mod);

NB_MODULE(_native, module) {
    nb::class_<patchnormals::Workspace>(module, "Workspace").def(nb::init<>());
    bind_methods(module);
    module.doc() = "Validated C++17 kernels for weighted inverse-depth plane regression.";
    module.def("compute", &compute,
        nb::arg("rho").noconvert(), nb::arg("confidence").noconvert(),
        nb::arg("valid").noconvert(), nb::arg("offsets").noconvert(),
        nb::arg("spatial_weights").noconvert(), nb::arg("pair_weights").noconvert(),
        nb::arg("fx"), nb::arg("fy"), nb::arg("cx"), nb::arg("cy"), nb::arg("skew"),
        nb::arg("range_sigma"), nb::arg("path_sigma"), nb::arg("path_tau"),
        nb::arg("min_eigen_ratio"), nb::arg("threads"), nb::arg("kernel"),
        nb::arg("out").noconvert(), nb::arg("status").noconvert(), nb::arg("input_is_depth") = false,
        nb::arg("workspace").none() = nb::none());
    module.def("build_info", [] {
        nb::dict result;
        result["compiler"] = std::string(PATCHNORMALS_COMPILER_ID) + " " + PATCHNORMALS_COMPILER_VERSION;
        result["compiler_id"] = PATCHNORMALS_COMPILER_ID;
        result["compiler_version"] = PATCHNORMALS_COMPILER_VERSION;
        result["build_type"] = PATCHNORMALS_BUILD_TYPE;
        result["cpp_standard"] = 17;
        result["core_optimization"] = PATCHNORMALS_CORE_OPTIMIZATION;
        result["fast_math"] = false;
        result["wls_fma"] = patchnormals::hardware_fma_enabled() ? "hardware" : "portable";
        result["radius_pca_unweighted"] = depth_normals::radius_avx2_available() ? "avx2" : "scalar";
        result["openmp"] = patchnormals::openmp_enabled();
        result["openmp_version"] = patchnormals::openmp_version();
        result["available_processors"] = patchnormals::available_processors();
        result["thread_policy"] = "per-call; capped by available processors and image rows";
        return result;
    });
}
