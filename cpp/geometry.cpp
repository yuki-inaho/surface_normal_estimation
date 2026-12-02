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

template <class Real>
std::vector<Real> depth_roughness(DepthImage<double> image, bool& overflow) {
    const auto width = static_cast<std::size_t>(image.width);
    const auto* z = image.values;
    std::vector<Real> roughness(width * image.height, std::numeric_limits<Real>::infinity());
    for (int v = 1; v + 1 < image.height; ++v) {
        for (int u = 1; u + 1 < image.width; ++u) {
            const auto i = v * width + u;
            if (valid_depth(z[i]) && valid_depth(z[i - 1]) && valid_depth(z[i + 1]) &&
                valid_depth(z[i - width]) && valid_depth(z[i + width])) {
                const Real center = z[i];
                roughness[i] = std::abs((z[i - 1] - center) + (z[i + 1] - center) +
                                        (z[i - width] - center) + (z[i + width] - center));
                overflow |= !std::isfinite(roughness[i]);
            }
        }
    }
    return roughness;
}

template <class Real>
double dag_gradient(double backward, double forward, Real before, Real after,
                    double tau, double cutoff) {
    // Infinite roughness marks a direction without all samples for its Laplacian.
    if (!std::isfinite(before)) {
        return std::isfinite(after) ? forward : std::numeric_limits<double>::quiet_NaN();
    }
    if (!std::isfinite(after)) {
        return backward;
    }
    const Real difference = after - before;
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
    bool overflow = false;
    const auto roughness = dag ? depth_roughness<double>(image, overflow) : std::vector<double>{};
    // Keep missing supports (infinity) distinct from a finite, very large Laplacian.
    const auto wide = overflow ? depth_roughness<long double>(image, overflow)
                               : std::vector<long double>{};
    const auto gradient = [&](std::size_t before, std::size_t after, double center) {
        const double backward = center - image.values[before], forward = image.values[after] - center;
        return wide.empty()
            ? dag_gradient(backward, forward, roughness[before], roughness[after], dag_tau_m, dag_cutoff_m)
            : dag_gradient(backward, forward, wide[before], wide[after], dag_tau_m, dag_cutoff_m);
    };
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
                // Independently scaling each secant preserves its direction and keeps
                // the cross product representable at extreme metric scales.
                double l = left, r = right, t = up, b = down;
                const double su = std::max(left, right), sv = std::max(up, down);
                if (su < 0x1p-220 || su > 0x1p220 || sv < 0x1p-220 || sv > 0x1p220) {
                    l /= su;
                    r /= su;
                    t /= sv;
                    b /= sv;
                }
                const auto u_axis = subtract(scale(camera.ray(u + 1, v), r),
                                             scale(camera.ray(u - 1, v), l));
                const auto v_axis = subtract(scale(camera.ray(u, v + 1), b),
                                             scale(camera.ray(u, v - 1), t));
                output.store(i, cross(u_axis, v_axis), ray);
                continue;
            }

            const double du = dag ? gradient(i - 1, i + 1, center) : (right - left) * 0.5;
            const double dv = dag ? gradient(i - width, i + width, center) : (down - up) * 0.5;
            if (dag && !(std::isfinite(du) && std::isfinite(dv))) {
                output.invalidate(i, Status::insufficient_support);
                continue;
            }
            double z0 = center, gu = du, gv = dv;
            const double magnitude = std::max({center, std::abs(du), std::abs(dv)});
            if (magnitude < 0x1p-220 || magnitude > 0x1p220) {
                z0 /= magnitude;
                gu /= magnitude;
                gv /= magnitude;
            }
            const Vector3 normal{camera.fx * gu, camera.skew * gu + camera.fy * gv,
                                 -(z0 + (u - camera.cx) * gu + (v - camera.cy) * gv)};
            output.store(i, normal, ray);
        }
    }
}

}  // namespace depth_normals
