#include "geometry.hpp"

#include <algorithm>
#include <vector>

namespace depth_normals {
namespace {

Vector3 scale(Vector3 p, double factor) {
    return {p.x * factor, p.y * factor, p.z * factor};
}

Vector3 subtract(Vector3 a, Vector3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

std::vector<double> depth_roughness(DepthImage<double> image) {
    const auto width = static_cast<std::size_t>(image.width);
    const auto* z = image.values;
    std::vector<double> roughness(width * image.height, std::numeric_limits<double>::infinity());
    for (int v = 1; v + 1 < image.height; ++v) {
        for (int u = 1; u + 1 < image.width; ++u) {
            const auto i = v * width + u;
            if (valid_depth(z[i]) && valid_depth(z[i - 1]) && valid_depth(z[i + 1]) &&
                valid_depth(z[i - width]) && valid_depth(z[i + width])) {
                roughness[i] = std::abs((z[i - 1] - z[i]) + (z[i + 1] - z[i]) +
                                        (z[i - width] - z[i]) + (z[i + width] - z[i]));
            }
        }
    }
    return roughness;
}

double dag_gradient(double backward, double forward, double before, double after,
                    double tau, double cutoff) {
    // Infinite roughness marks a direction without all samples for its Laplacian.
    if (!std::isfinite(before)) {
        return std::isfinite(after) ? forward : std::numeric_limits<double>::quiet_NaN();
    }
    if (!std::isfinite(after)) {
        return backward;
    }
    const double difference = after - before;
    if (std::abs(difference) > cutoff) {
        return difference > 0 ? backward : forward;
    }
    // Subtract the minimum before exponentiating to keep the softmin well scaled.
    const double weight = std::exp(-std::abs(difference) / tau);
    return difference > 0 ? (backward + weight * forward) / (1 + weight)
                          : (weight * backward + forward) / (1 + weight);
}

}  // namespace

void local_geometry(DepthImage<double> image, Camera camera, bool tangent_cross,
                    double dag_tau_m, double dag_cutoff_m, int threads, NormalImage output) {
    const bool dag = dag_tau_m > 0;
    const auto roughness = dag ? depth_roughness(image) : std::vector<double>{};
    const auto width = static_cast<std::size_t>(image.width);
    const auto* z = image.values;
    [[maybe_unused]] const int workers = row_workers(threads, image.height);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#endif
    for (int v = 0; v < image.height; ++v) {
        for (int u = 0; u < image.width; ++u) {
            const auto i = v * width + u;
            const double center = z[i];
            if (!valid_depth(center)) {
                output.invalidate(i, Status::invalid_center);
                continue;
            }
            if (u == 0 || v == 0 || u + 1 == image.width || v + 1 == image.height) {
                output.invalidate(i, Status::insufficient_support);
                continue;
            }

            const double left = z[i - 1], right = z[i + 1];
            const double up = z[i - width], down = z[i + width];
            if (!dag && !(valid_depth(left) && valid_depth(right) &&
                          valid_depth(up) && valid_depth(down))) {
                output.invalidate(i, Status::insufficient_support);
                continue;
            }
            const auto ray = camera.ray(u, v);
            if (tangent_cross) {
                const auto u_axis = subtract(scale(camera.ray(u + 1, v), right),
                                             scale(camera.ray(u - 1, v), left));
                const auto v_axis = subtract(scale(camera.ray(u, v + 1), down),
                                             scale(camera.ray(u, v - 1), up));
                output.store(i, cross(u_axis, v_axis), ray);
                continue;
            }

            const double du = dag ? dag_gradient(center - left, right - center, roughness[i - 1],
                                                roughness[i + 1], dag_tau_m, dag_cutoff_m)
                                  : (right - left) * 0.5;
            const double dv = dag ? dag_gradient(center - up, down - center, roughness[i - width],
                                                roughness[i + width], dag_tau_m, dag_cutoff_m)
                                  : (down - up) * 0.5;
            if (dag && !(std::isfinite(du) && std::isfinite(dv))) {
                output.invalidate(i, Status::insufficient_support);
                continue;
            }
            const Vector3 normal{camera.fx * du, camera.skew * du + camera.fy * dv,
                                 -(center + (u - camera.cx) * du + (v - camera.cy) * dv)};
            output.store(i, normal, ray);
        }
    }
}

}  // namespace depth_normals
