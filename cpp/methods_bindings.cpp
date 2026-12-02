#include "geometry.hpp"
#include "ndarray.hpp"
#include "tftn/core/surface_normal_estimator.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;
namespace {
using depth_normals::Camera;
using depth_normals::NormalImage;
using depth_normals::Status;
using depth_normals::binding::Array;
using depth_normals::binding::validate_normal_arrays;

void validate_camera(Camera c) {
    if (!(std::isfinite(c.fx) && c.fx > 0 && std::isfinite(c.fy) && c.fy > 0 &&
          std::isfinite(c.cx) && std::isfinite(c.cy) && std::isfinite(c.skew))) {
        throw std::invalid_argument("invalid pinhole camera");
    }
}

void local_geometry(Array<const double, 2> depth, double fx, double fy, double cx, double cy,
                    double skew, bool cross, double tau, double cutoff, int threads,
                    Array<double, 3> normals, Array<std::uint8_t, 2> status) {
    validate_normal_arrays(depth, normals, status);
    const Camera camera{fx, fy, cx, cy, skew};
    validate_camera(camera);
    if (!std::isfinite(tau) || tau < 0 || !std::isfinite(cutoff) || cutoff <= 0 ||
        (cross && tau != 0) || threads < 1) {
        throw std::invalid_argument("invalid gradient parameters or thread count");
    }
    const auto h = static_cast<int>(depth.shape(0));
    const auto w = static_cast<int>(depth.shape(1));
    nb::gil_scoped_release release;
    depth_normals::local_geometry({depth.data(), w, h}, camera, cross, tau, cutoff, threads,
                                 {normals.data(), status.data()});
}

void radius_pca(Array<const double, 2> depth, double fx, double fy, double cx, double cy, double skew,
                double radius, double sigma, double min_gap, int threads, bool scalar, Array<double, 3> normals,
                Array<std::uint8_t, 2> status, Array<double, 2> planarity,
                Array<std::uint64_t, 2> support) {
    using depth_normals::binding::checked_product;
    using depth_normals::binding::memory_range;
    using depth_normals::binding::overlaps;
    validate_normal_arrays(depth, normals, status);
    const auto h = depth.shape(0), w = depth.shape(1);
    if (planarity.shape(0) != h || planarity.shape(1) != w ||
        support.shape(0) != h || support.shape(1) != w) {
        throw std::invalid_argument("planarity and support must match depth");
    }
    const auto pixels = checked_product(h, w, "image");
    const auto planar = memory_range(planarity.data(), pixels, sizeof(double));
    const auto count = memory_range(support.data(), pixels, sizeof(std::uint64_t));
    if (overlaps(planar, count)) {
        throw std::invalid_argument("planarity and support must not overlap");
    }
    for (auto range : {memory_range(depth.data(), pixels, sizeof(double)),
                       memory_range(normals.data(), checked_product(pixels, 3, "normal"), sizeof(double)),
                       memory_range(status.data(), pixels, sizeof(std::uint8_t))}) {
        if (overlaps(planar, range) || overlaps(count, range)) {
            throw std::invalid_argument("planarity and support must not overlap other arrays");
        }
    }
    const Camera camera{fx, fy, cx, cy, skew};
    validate_camera(camera);
    if (!std::isfinite(radius) || radius <= 0 || !std::isfinite(sigma) || sigma < 0 ||
        !std::isfinite(min_gap) || min_gap <= 0 || min_gap >= 1 || threads < 1) {
        throw std::invalid_argument("invalid radius PCA parameters or thread count");
    }
    nb::gil_scoped_release release;
    depth_normals::radius_pca({depth.data(), static_cast<int>(w), static_cast<int>(h)}, camera,
        radius, sigma, min_gap, threads, scalar, {normals.data(), status.data(), planarity.data()}, support.data());
}

using Mode = tftn::core::EstimationMode;

Mode filter_mode(const std::string& mode) {
    if (mode == "3f2n") return Mode::kThreeF2N;
    if (mode == "3f2n+") return Mode::kThreeF2NPlus;
    if (mode == "3f2n+corr") return Mode::kThreeF2NPlusCorrelation;
    if (mode == "3f2n+ddm") return Mode::kThreeF2NPlusDdm;
    throw std::invalid_argument("unknown 3F2N mode");
}

void three_filters(Array<const float, 2> depth, double fx, double fy, double cx, double cy,
                   const std::string& mode, bool sobel, bool median, int threads,
                   Array<double, 3> normals, Array<std::uint8_t, 2> status,
                   float ddm_sigma, float ddm_lambda, int ddm_iterations) {
    validate_normal_arrays(depth, normals, status);
    const auto h = depth.shape(0);
    const auto w = depth.shape(1);
    namespace tftn_core = tftn::core;
    tftn_core::EstimatorOptions options;
    if (threads < 1) {
        throw std::invalid_argument("threads must be positive");
    }
    options.threads = depth_normals::row_workers(threads, static_cast<int>(h));
    options.mode = filter_mode(mode);
    options.ddm.sigma = ddm_sigma;
    options.ddm.lambda = ddm_lambda;
    options.ddm.iterations = ddm_iterations;
    options.gradient = sobel ? tftn_core::GradientOperator::kSobel3x3
                             : tftn_core::GradientOperator::kFiniteDifference;
    options.aggregation = median ? tftn_core::AggregationMethod::kMedian
                                 : tftn_core::AggregationMethod::kMean;
    options.minimum_valid_depth = 0;
    // DDM compares signed vector distances before the final output orientation.
    options.orientation = options.mode == Mode::kThreeF2NPlusDdm
        ? tftn_core::NormalOrientation::kTowardViewingRay
        : tftn_core::NormalOrientation::kUnchanged;
    const Camera camera{fx, fy, cx, cy, 0.0};
    const NormalImage output{normals.data(), status.data()};
    const tftn_core::SurfaceNormalEstimator estimator({fx, fy, cx, cy}, options);
    nb::gil_scoped_release release;
    const auto store = [&](std::size_t v, std::size_t u, tftn_core::Normal3f n, bool valid) {
        const auto index = v * w + u;
        if (!depth_normals::valid_depth(depth.data()[index])) {
            output.invalidate(index, Status::invalid_center);
        } else if (!valid) {
            output.invalidate(index, Status::insufficient_support);
        } else {
            output.store(index, {n.x, n.y, n.z}, camera.ray(u, v));
        }
    };
    if (options.mode == Mode::kThreeF2N && w >= 3 && h >= 3) {
        estimator.estimate_base_into({depth.data(), w, h}, store);
        return;
    }
    const auto estimate = w >= 3 && h >= 3
        ? estimator.estimate({depth.data(), w, h}) : tftn_core::EstimationResult{};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(options.threads) if(options.threads > 1)
#endif
    for (int v = 0; v < static_cast<int>(h); ++v) {
        for (std::size_t u = 0; u < w; ++u) {
            const auto index = v * w + u;
            const bool valid = !estimate.valid_mask.empty() && estimate.valid_mask[index];
            store(v, u, valid ? estimate.normals[index] : tftn_core::Normal3f{}, valid);
        }
    }
}

}  // namespace

void bind_methods(nb::module_& mod) {
    mod.def("radius_pca", &radius_pca, nb::arg("depth").noconvert(),
            nb::arg("fx"), nb::arg("fy"), nb::arg("cx"), nb::arg("cy"), nb::arg("skew"),
            nb::arg("radius"), nb::arg("sigma"), nb::arg("min_gap"), nb::arg("threads"), nb::arg("scalar"),
            nb::arg("normals").noconvert(), nb::arg("status").noconvert(),
            nb::arg("planarity").noconvert(), nb::arg("support").noconvert());
    mod.def("local_geometry", &local_geometry, nb::arg("depth").noconvert(),
            nb::arg("fx"), nb::arg("fy"), nb::arg("cx"), nb::arg("cy"), nb::arg("skew"),
            nb::arg("cross"), nb::arg("tau"), nb::arg("cutoff"), nb::arg("threads"),
            nb::arg("normals").noconvert(), nb::arg("status").noconvert());
    mod.def("three_filters", &three_filters,
            nb::arg("depth").noconvert(), nb::arg("fx"), nb::arg("fy"), nb::arg("cx"), nb::arg("cy"),
            nb::arg("mode"), nb::arg("sobel"), nb::arg("median"), nb::arg("threads"),
            nb::arg("normals").noconvert(), nb::arg("status").noconvert(), nb::arg("ddm_sigma") = 1.0F,
            nb::arg("ddm_lambda") = 1.0F, nb::arg("ddm_iterations") = 1);
}
