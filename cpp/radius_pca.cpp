#include "geometry.hpp"

#include <array>
#include <type_traits>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define DEPTH_NORMALS_HAS_AVX2_TARGET 1
#endif

namespace depth_normals {
namespace {

struct Covariance {
    double xx, xy, xz, yy, yz, zz;
};

double squared_norm(Vector3 p) {
    return p.x * p.x + p.y * p.y + p.z * p.z;
}

template <class Real>
struct TypedMoments {
    std::uint64_t count = 0;
    Real w = 0, x = 0, y = 0, z = 0;
    Real xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;

    void add(Real weight, Real dx, Real dy, Real dz) {
        ++count;
        w += weight;
        const Real wx = weight * dx, wy = weight * dy, wz = weight * dz;
        x += wx;
        y += wy;
        z += wz;
        xx += wx * dx;
        xy += wx * dy;
        xz += wx * dz;
        yy += wy * dy;
        yz += wy * dz;
        zz += wz * dz;
    }

    Covariance covariance() const {
        const Real a = x / w, b = y / w, c = z / w;
        const std::array<Real, 6> cov{xx / w - a * a, xy / w - a * b, xz / w - a * c,
                                      yy / w - b * b, yz / w - b * c, zz / w - c * c};
        if constexpr (std::is_same_v<Real, double>) {
            return {cov[0], cov[1], cov[2], cov[3], cov[4], cov[5]};
        } else {
            // Eigenvectors and relative eigenvalue gaps are invariant to this scale.
            const Real largest = std::max({cov[0], cov[3], cov[5]});
            if (!(largest > 0)) return {};
            return {double(cov[0] / largest), double(cov[1] / largest), double(cov[2] / largest),
                    double(cov[3] / largest), double(cov[4] / largest), double(cov[5] / largest)};
        }
    }
};

using Moments = TypedMoments<double>;

struct Fit {
    Vector3 normal{};
    double planarity{};
    Status status = Status::ill_conditioned;
};

// acos loses the separation of the two smallest eigenvalues near a repeated root.
// Use orthogonal Jacobi rotations in that small part of the spectrum.
Fit close_axes(Covariance a, double min_gap) {
    double m[3][3] = {{a.xx, a.xy, a.xz}, {a.xy, a.yy, a.yz}, {a.xz, a.yz, a.zz}};
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 8; ++sweep) {
        bool changed = false;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                const double off = m[p][q];
                if (off == 0) continue;
                changed = true;
                const double delta = (m[q][q] - m[p][p]) / 2;
                const double t = off / (delta + std::copysign(std::hypot(delta, off), delta));
                const double c = 1 / std::sqrt(1 + t * t), s = t * c;
                m[p][p] -= t * off;
                m[q][q] += t * off;
                m[p][q] = m[q][p] = 0;
                const int k = 3 - p - q;
                const double kp = m[k][p], kq = m[k][q];
                m[k][p] = m[p][k] = c * kp - s * kq;
                m[k][q] = m[q][k] = s * kp + c * kq;
                for (int i = 0; i < 3; ++i) {
                    const double vp = v[i][p], vq = v[i][q];
                    v[i][p] = c * vp - s * vq;
                    v[i][q] = s * vp + c * vq;
                }
            }
        }
        if (!changed) break;
    }
    std::array<int, 3> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](int l, int r) { return m[l][l] < m[r][r]; });
    const int i = order[0], j = order[1], k = order[2];
    if (!(m[k][k] > 0 && m[j][j] - m[i][i] > min_gap * m[k][k])) return {};
    return {{v[0][i], v[1][i], v[2][i]},
            std::clamp((m[j][j] - m[i][i]) / m[k][k], 0.0, 1.0), Status::ok};
}

Fit smallest_axis(Covariance a, double min_gap) {
    // Closed form for the ordered eigenvalues of a real symmetric 3×3 matrix.
    const double mean = (a.xx + a.yy + a.zz) / 3;
    const double x = a.xx - mean, y = a.yy - mean, z = a.zz - mean;
    const double scale = std::sqrt((x * x + y * y + z * z +
                          2 * (a.xy * a.xy + a.xz * a.xz + a.yz * a.yz)) / 6);
    if (scale == 0) {
        return {};
    }
    if (!std::isfinite(scale)) {
        return {{}, 0, Status::numerical_failure};
    }
    const double x0 = x / scale, y0 = y / scale, z0 = z / scale;
    const double b = a.xy / scale, c = a.xz / scale, d = a.yz / scale;
    const double determinant = x0 * (y0 * z0 - d * d) - b * (b * z0 - d * c)
                               + c * (b * d - y0 * c);
    if (determinant > 2 - 1e-7) {
        return close_axes(a, min_gap);
    }
    constexpr double two_pi_over_three = 2.0943951023931954923;
    const double angle = std::acos(std::clamp(determinant / 2, -1.0, 1.0)) / 3;
    const double smallest = mean + 2 * scale * std::cos(angle + two_pi_over_three);
    const double largest = mean + 2 * scale * std::cos(angle);
    const double gap = 3 * mean - largest - 2 * smallest;
    if (!(largest > 0 && gap > min_gap * largest)) {
        return {};
    }
    // The cross product of the two most independent rows of (A − λI) spans its nullspace.
    const Vector3 row0{(a.xx - smallest) / largest, a.xy / largest, a.xz / largest};
    const Vector3 row1{row0.y, (a.yy - smallest) / largest, a.yz / largest};
    const Vector3 row2{row0.z, row1.z, (a.zz - smallest) / largest};
    const std::array axes{cross(row0, row1), cross(row0, row2), cross(row1, row2)};
    const auto axis = std::max_element(axes.begin(), axes.end(), [](Vector3 l, Vector3 r) {
        return squared_norm(l) < squared_norm(r);
    });
    return {*axis, std::clamp(gap / largest, 0.0, 1.0), Status::ok};
}

struct Points {
    std::vector<double> x, y;
    const double* z;
};

Points backproject(DepthImage<double> image, Camera camera, int workers) {
    const auto width = static_cast<std::size_t>(image.width);
    Points cloud{std::vector<double>(width * image.height), std::vector<double>(width * image.height),
                 image.values};
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    static_cast<void>(workers);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#endif
    for (int v = 0; v < image.height; ++v) {
        for (int u = 0; u < image.width; ++u) {
            const auto i = v * width + u;
            const auto d = image.values[i];
            const auto ray = camera.ray(u, v);
            cloud.x[i] = valid_depth(d) ? ray.x * d : nan;
            cloud.y[i] = valid_depth(d) ? ray.y * d : nan;
        }
    }
    return cloud;
}

struct Interval {
    int first, stop;
};

Interval centered_interval(int coordinate, int length, std::int64_t extent) {
    return {static_cast<int>(std::max<std::int64_t>(0, coordinate - extent)),
            static_cast<int>(std::min<std::int64_t>(length, coordinate + extent + 1))};
}

struct Projection {
    Interval rows, cols;
    std::int64_t sum_min, sum_max, diff_min, diff_max;

    Interval columns(int row) const {
        const auto first = std::max<std::int64_t>({cols.first, sum_min - row, diff_min + row});
        const auto stop = std::min<std::int64_t>({cols.stop, sum_max - row, diff_max + row});
        if (first >= stop) {
            return {0, 0};
        }
        return {static_cast<int>(first), static_cast<int>(stop)};
    }
};

std::int64_t integer_extent(double extent, double slack, std::int64_t limit) {
    // Add roundoff slack before excluding the next integer pixel. Clamp before conversion.
    const double bound = extent * (1 + 64 * std::numeric_limits<double>::epsilon()) + slack;
    return bound < limit ? static_cast<std::int64_t>(bound) : limit;
}

template <bool Weighted>
Moments spherical_moments(const Points& cloud, std::size_t origin, int width,
                          const Projection& search, double radius2, double sigma) {
    const double cx = cloud.x[origin], cy = cloud.y[origin], cz = cloud.z[origin];
    Moments moments;
    for (int v = search.rows.first; v < search.rows.stop; ++v) {
        const auto cols = search.columns(v);
        const auto base = static_cast<std::size_t>(v) * width;
        for (int u = cols.first; u < cols.stop; ++u) {
            const auto i = base + u;
            const double dx = cloud.x[i] - cx, dy = cloud.y[i] - cy, dz = cloud.z[i] - cz;
            if (dx * dx + dy * dy + dz * dz <= radius2) {
                double weight = 1;
                if constexpr (Weighted) {
                    const double scaled = dz / sigma;
                    weight = std::exp(-0.5 * scaled * scaled);
                }
                moments.add(weight, dx, dy, dz);
            }
        }
    }
    return moments;
}

// When squared metric distances or fourth powers in the eigensolver can leave
// double range, use the same projected support and preserve the metric in wider arithmetic.
TypedMoments<long double> wide_moments(DepthImage<double> image, Camera camera, int u, int v,
                                       const Projection& search, long double radius, double sigma) {
    TypedMoments<long double> moments;
    const auto width = static_cast<std::size_t>(image.width);
    const long double z = image.values[v * width + u];
    const auto ray = camera.ray(u, v);
    const long double x = ray.x * z, y = ray.y * z;
    for (int row = search.rows.first; row < search.rows.stop; ++row) {
        const auto cols = search.columns(row);
        for (int col = cols.first; col < cols.stop; ++col) {
            const long double qz = image.values[row * width + col];
            if (!valid_depth(qz)) continue;
            const auto q = camera.ray(col, row);
            const long double dx = q.x * qz - x, dy = q.y * qz - y, dz = qz - z;
            if (dx * dx + dy * dy + dz * dz > radius * radius) continue;
            const long double scaled = sigma > 0 ? dz / sigma : 0;
            moments.add(sigma > 0 ? std::exp(-0.5L * scaled * scaled) : 1, dx, dy, dz);
        }
    }
    return moments;
}

template <class Real>
Fit fit_moments(const TypedMoments<Real>& moments, double min_gap, std::uint64_t& support) {
    support = moments.count;
    if (support < 3) return {{}, 0, Status::insufficient_support};
    return smallest_axis(moments.covariance(), min_gap);
}

#ifdef DEPTH_NORMALS_HAS_AVX2_TARGET
#include "radius_avx2.inc"
#endif

}  // namespace

bool radius_avx2_available() noexcept {
#ifdef DEPTH_NORMALS_HAS_AVX2_TARGET
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

void radius_pca(DepthImage<double> image, Camera camera, double radius_m, double depth_sigma_m,
                double min_gap, int threads, bool scalar, NormalImage output, std::uint64_t* support) {
    const auto stride = static_cast<std::size_t>(image.width);
    const int workers = row_workers(threads, image.height);
    const Points cloud = backproject(image, camera, workers);
    // For neighbour q = p + δ, u_q − u_p = (fx δx + skew δy − (u−cx) δz) / q_z.
    // This identity also holds for v and for u±v by adding/subtracting the two rows of K.
    // Cauchy–Schwarz and q_z >= p_z − r give four strips whose intersection encloses the ball.
    const auto diagonal_size = stride + static_cast<std::size_t>(image.height) - 1;
    std::vector<double> extent_x(image.width), extent_y(image.height);
    std::vector<double> extent_sum(diagonal_size), extent_diff(diagonal_size);
    for (int u = 0; u < image.width; ++u) {
        extent_x[u] = std::hypot(camera.fx, camera.skew, u - camera.cx);
    }
    for (int v = 0; v < image.height; ++v) {
        extent_y[v] = std::hypot(camera.fy, v - camera.cy);
    }
    const auto row_offset = image.height - 1;
    for (std::size_t k = 0; k < diagonal_size; ++k) {
        const auto d = static_cast<double>(k);
        extent_sum[k] = std::hypot(camera.fx, camera.skew + camera.fy, d - camera.cx - camera.cy);
        extent_diff[k] = std::hypot(camera.fx, camera.skew - camera.fy, d - row_offset - camera.cx + camera.cy);
    }
    const double slack = 64 * std::numeric_limits<double>::epsilon() *
        (1 + diagonal_size + std::abs(camera.cx) + std::abs(camera.cy) +
         std::abs(camera.skew / camera.fy) * (image.height + std::abs(camera.cy)));
    auto accumulate = depth_sigma_m > 0 ? spherical_moments<true> : spherical_moments<false>;
    static_cast<void>(scalar);
#ifdef DEPTH_NORMALS_HAS_AVX2_TARGET
    if (!scalar && depth_sigma_m == 0 && radius_avx2_available()) {
        accumulate = spherical_moments_avx2;
    }
#endif
    const bool wide_radius = radius_m < 0x1p-220 || radius_m > 0x1p220;
    const double radius2 = wide_radius ? 0 : radius_m * radius_m;
#if defined(_OPENMP)
#pragma omp parallel for schedule(guided) num_threads(workers) if(workers > 1)
#endif
    for (int v = 0; v < image.height; ++v) {
        for (int u = 0; u < image.width; ++u) {
            const auto i = v * stride + u;
            const double z = image.values[i];
            if (!valid_depth(z)) {
                support[i] = 0;
                output.invalidate(i, Status::invalid_center);
                continue;
            }
            const double nearest = z - radius_m;
            const double inv = nearest > 0 ? radius_m / nearest : std::numeric_limits<double>::infinity();
            const auto x = integer_extent(extent_x[u] * inv, slack, image.width);
            const auto y = integer_extent(extent_y[v] * inv, slack, image.height);
            const std::int64_t sum = static_cast<std::int64_t>(u) + v;
            const std::int64_t diff = static_cast<std::int64_t>(u) - v;
            const auto plus = integer_extent(extent_sum[sum] * inv, slack, diagonal_size);
            const auto minus = integer_extent(extent_diff[diff + row_offset] * inv, slack, diagonal_size);
            const Projection search{
                centered_interval(v, image.height, y), centered_interval(u, image.width, x),
                sum - plus, sum + plus + 1, diff - minus, diff + minus + 1};
            const Fit fit = (wide_radius || z < 0x1p-220 || z > 0x1p220)
                ? fit_moments(wide_moments(image, camera, u, v, search, radius_m, depth_sigma_m),
                              min_gap, support[i])
                : fit_moments(accumulate(cloud, i, image.width, search, radius2, depth_sigma_m),
                              min_gap, support[i]);
            if (fit.status != Status::ok) {
                output.invalidate(i, fit.status);
            } else if (output.store(i, fit.normal, camera.ray(u, v))) {
                output.planarity[i] = fit.planarity;
            }
        }
    }
}

}  // namespace depth_normals
