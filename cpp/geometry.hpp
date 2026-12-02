#pragma once

#include "core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace depth_normals {

struct Vector3 {
    double x, y, z;
};

inline Vector3 cross(Vector3 a, Vector3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct Camera {
    double fx, fy, cx, cy, skew;

    Vector3 ray(double u, double v) const noexcept {
        const double y = (v - cy) / fy;
        return {(u - cx - skew * y) / fx, y, 1.0};
    }
};

template <typename T>
struct DepthImage {
    const T* values;
    int width, height;
};

using patchnormals::Status;

struct NormalImage {
    double* normals;
    std::uint8_t* status;
    double* planarity = nullptr;

    void invalidate(std::size_t index, Status code) const noexcept {
        status[index] = static_cast<std::uint8_t>(code);
        const auto nan = std::numeric_limits<double>::quiet_NaN();
        auto* out = normals + 3 * index;
        out[0] = out[1] = out[2] = nan;
        if (planarity) {
            planarity[index] = nan;
        }
    }

    bool store(std::size_t index, Vector3 vector, Vector3 ray) const noexcept {
        double norm2 = vector.x * vector.x + vector.y * vector.y + vector.z * vector.z;
        if (!(norm2 >= std::numeric_limits<double>::min() && std::isfinite(norm2))) {
            const double peak = std::max({std::abs(vector.x), std::abs(vector.y), std::abs(vector.z)});
            if (!(peak > 0 && std::isfinite(peak))) {
                invalidate(index, Status::numerical_failure);
                return false;
            }
            vector = {vector.x / peak, vector.y / peak, vector.z / peak};
            norm2 = vector.x * vector.x + vector.y * vector.y + vector.z * vector.z;
        }
        const double norm = std::sqrt(norm2);
        const double dot = vector.x * ray.x + vector.y * ray.y + vector.z;
        if (!std::isfinite(dot)) {
            invalidate(index, Status::numerical_failure);
            return false;
        }
        const double scale = (dot > 0 ? -1.0 : 1.0) / norm;
        auto* out = normals + 3 * index;
        out[0] = vector.x * scale;
        out[1] = vector.y * scale;
        out[2] = vector.z * scale;
        status[index] = static_cast<std::uint8_t>(Status::ok);
        return true;
    }
};

inline bool valid_depth(double value) noexcept {
    return value > 0 && std::isfinite(value);
}

inline int row_workers(int requested, int height) noexcept {
    return std::min({requested, height, patchnormals::available_processors()});
}

void local_geometry(DepthImage<double> image, Camera camera, bool tangent_cross,
                    double dag_tau_m, double dag_cutoff_m, int threads, NormalImage output);

bool radius_avx2_available() noexcept;

void radius_pca(DepthImage<double> image, Camera camera, double radius_m, double depth_sigma_m,
                double min_gap, int threads, bool scalar, NormalImage output, std::uint64_t* support);

}  // namespace depth_normals
