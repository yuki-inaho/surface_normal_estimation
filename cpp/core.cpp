#include "core.hpp"
#include "workspace.hpp"

#include <algorithm>
#ifdef PATCHNORMALS_FMA_VARIANT
#include <immintrin.h>
#endif
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PATCHNORMALS_INLINE inline __attribute__((always_inline))
#define PATCHNORMALS_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define PATCHNORMALS_INLINE __forceinline
#define PATCHNORMALS_RESTRICT __restrict
#else
#define PATCHNORMALS_INLINE inline
#define PATCHNORMALS_RESTRICT
#endif

namespace patchnormals {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double roundoff = 128 * std::numeric_limits<double>::epsilon();

// A reciprocal that is used only when it is exactly representable as a
// finite scale; subnormal denominators keep the division.
PATCHNORMALS_INLINE double reciprocal_or_zero(double value) noexcept {
    return value >= std::numeric_limits<double>::min() ? 1 / value : 0;
}

PATCHNORMALS_INLINE double scaled(double value, double denominator, double inverse) noexcept {
    return inverse > 0 ? value * inverse : value / denominator;
}

struct Offset {
    std::int64_t du;
    std::int64_t dv;
    std::int64_t linear;
    double x;
    double y;
    double spatial;
};

struct Observation {
    double x;
    double y;
    double target;  // rho(q) - rho(p), not the large absolute inverse depth.
    double weight;
};

struct Moments {
    double maximum_weight = 0;
    double inverse_maximum_weight = 0;
    double weight = 0;
    double weight2 = 0;
    double x = 0;
    double y = 0;
    double xx = 0;
    double xy = 0;
    double yy = 0;
    double target = 0;
    double xt = 0;
    double yt = 0;
    double tt = 0;
    std::size_t count = 0;

    void set_weight_scale(double maximum) noexcept {
        maximum_weight = maximum;
        // Division remains the fallback for a subnormal maximum whose inverse
        // would overflow. Ordinary weights use one cached reciprocal.
        inverse_maximum_weight = maximum >= std::numeric_limits<double>::min() ? 1 / maximum : 0;
    }

    double normalized_weight(double weight_value) const noexcept {
        return inverse_maximum_weight > 0 ? weight_value * inverse_maximum_weight :
                                           weight_value / maximum_weight;
    }

    template <bool SecondMoments>
    void add_at_current_scale(const Observation& sample) noexcept {
        const double w = normalized_weight(sample.weight);
        const double wx = w * sample.x;
        const double wy = w * sample.y;
        const double wt = w * sample.target;
        weight += w;
        weight2 += w * w;
        x += wx;
        y += wy;
        target += wt;
        if constexpr (SecondMoments) {
            xx += wx * sample.x;
            xy += wx * sample.y;
            yy += wy * sample.y;
            xt += wx * sample.target;
            yt += wy * sample.target;
            tt += wt * sample.target;
        }
        ++count;
    }

    // All moments use w / max(w). A rising maximum rescales accumulated
    // statistics, preserving the objective without a separate maximum pass.
    template <bool SecondMoments>
    void add(const Observation& sample) noexcept {
        if (sample.weight > maximum_weight) {
            const double factor = maximum_weight / sample.weight;
            weight *= factor;
            weight2 *= factor * factor;
            x *= factor;
            y *= factor;
            target *= factor;
            if constexpr (SecondMoments) {
                xx *= factor;
                xy *= factor;
                yy *= factor;
                xt *= factor;
                yt *= factor;
                tt *= factor;
            }
            set_weight_scale(sample.weight);
        }
        add_at_current_scale<SecondMoments>(sample);
    }
};

struct Centered {
    double xx = 0;
    double xy = 0;
    double yy = 0;
    double xt = 0;
    double yt = 0;
    double tt = 0;
};

// Every caller has validated weight > 0. Normalized weights make it at least
// one, so the reciprocal path is the ordinary one.
PATCHNORMALS_INLINE Centered center_moments(const Moments& m, double inverse_weight) noexcept {
    const double mean_x = scaled(m.x, m.weight, inverse_weight);
    const double mean_y = scaled(m.y, m.weight, inverse_weight);
    const double mean_target = scaled(m.target, m.weight, inverse_weight);
    return {
        std::fma(-mean_x, m.x, m.xx),
        std::fma(-mean_x, m.y, m.xy),
        std::fma(-mean_y, m.y, m.yy),
        std::fma(-mean_x, m.target, m.xt),
        std::fma(-mean_y, m.target, m.yt),
        std::fma(-mean_target, m.target, m.tt),
    };
}

// Geometry is scaled before its eigenvalues and solve are evaluated. This
// avoids a squared determinant overflow and tiny common-weight underflow.
struct Geometry {
    Status status = Status::ill_conditioned;
    double condition = infinity;
    double scale = 0;
    double a = 0;
    double b = 0;
    double d = 0;
    double determinant = 0;
    // Zero when the matching denominator is subnormal; see scaled().
    double inverse_scale = 0;
    double inverse_determinant = 0;
};

Geometry analyze_geometry(const Centered& c, double minimum_ratio) noexcept {
    Geometry result;
    if (!(std::isfinite(c.xx) && std::isfinite(c.xy) && std::isfinite(c.yy))) {
        result.status = Status::numerical_failure;
        result.condition = nan;
        return result;
    }
    result.scale = std::max({std::abs(c.xx), std::abs(c.xy), std::abs(c.yy)});
    if (!(result.scale > 0 && c.xx > 0 && c.yy > 0)) {
        return result;
    }
    result.inverse_scale = reciprocal_or_zero(result.scale);
    result.a = scaled(c.xx, result.scale, result.inverse_scale);
    result.b = scaled(c.xy, result.scale, result.inverse_scale);
    result.d = scaled(c.yy, result.scale, result.inverse_scale);
    result.determinant = std::fma(result.a, result.d, -result.b * result.b);
    // |a|, |b|, |d| <= 1 after scaling, so the discriminant cannot overflow.
    // A positive determinant implies max(a, d) = 1, which bounds any underflow.
    const double difference = result.a - result.d;
    const double discriminant = std::sqrt(std::fma(difference, difference, 4 * result.b * result.b));
    const double largest = 0.5 * (result.a + result.d + discriminant);
    if (!(result.determinant > 0 && largest > 0)) {
        return result;
    }
    result.inverse_determinant = reciprocal_or_zero(result.determinant);
    const double ratio = result.determinant / (largest * largest);
    result.condition = 1 / ratio;
    if (ratio > minimum_ratio) {
        result.status = Status::ok;
    }
    return result;
}

struct Bounds {
    std::int64_t left;
    std::int64_t right;
    std::int64_t top;
    std::int64_t bottom;
    std::size_t width;

    std::size_t index(std::int64_t u, std::int64_t v) const noexcept {
        return static_cast<std::size_t>(v - top) * width +
               static_cast<std::size_t>(u - left);
    }
};

struct Worker {
    std::vector<Observation> samples;
    std::vector<double> distances;
};

struct Context {
    Input input;  // input.rho may refer to the leased inverse-depth buffer.
    const Options& options;
    const double sqrt_tau, path_scale;
    std::vector<Offset> offsets;
    std::uint8_t* valid = nullptr;
    std::vector<double> horizontal_cost;
    std::vector<double> vertical_cost;
    std::vector<std::size_t> invalid_prefix;
    std::int64_t radius = 0;
    std::int64_t minimum_u = 0;
    std::int64_t maximum_u = 0;
    std::int64_t minimum_v = 0;
    std::int64_t maximum_v = 0;
    bool all_valid = false;
    bool extreme_depth_range = false;
    bool fixed_geometry = false;
    double known_center_maximum = 0;
    Moments fixed_moments;
    Geometry fixed_matrix;

    Context(const Input& input_value, const Options& options_value)
        : input(input_value), options(options_value), sqrt_tau(std::sqrt(options.path_tau)),
          path_scale(options.path_sigma * sqrt_tau) {}
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&&) noexcept = default;
};

double edge_cost(double a, double b, const Context& context) noexcept {
    // Accumulate D/tau: (delta/sigma)^2 can overflow before division by tau,
    // even when the final exponent is small. Split an unrepresentable scale.
    const double delta = a - b;
    const double difference = std::isnormal(context.path_scale) ? delta / context.path_scale :
        (delta / context.sqrt_tau) / context.options.path_sigma;
    return difference * difference;
}

std::size_t image_index(const Input& input, std::int64_t u, std::int64_t v) noexcept {
    return static_cast<std::size_t>(v) * input.width + static_cast<std::size_t>(u);
}

template <bool Cached>
double connection_cost(const Context& context, std::size_t a, std::size_t b,
                       bool horizontal) noexcept {
    if constexpr (Cached) {
        // Invalid endpoint costs are already infinity in these shared arrays.
        return horizontal ? context.horizontal_cost[std::min(a, b)]
                          : context.vertical_cost[std::min(a, b)];
    }
    if (!context.valid[a] || !context.valid[b]) {
        return infinity;
    }
    return edge_cost(context.input.rho[a], context.input.rho[b], context);
}

Bounds patch_bounds(const Context& context, std::int64_t u, std::int64_t v) noexcept {
    const auto left = std::max<std::int64_t>(0, u - context.radius);
    const auto right = std::min<std::int64_t>(context.input.width - 1, u + context.radius);
    const auto top = std::max<std::int64_t>(0, v - context.radius);
    const auto bottom = std::min<std::int64_t>(context.input.height - 1, v + context.radius);
    return {left, right, top, bottom, static_cast<std::size_t>(right - left + 1)};
}

// Each horizontal/vertical sweep follows the outward DAG's topological order.
// The clipped rectangle is equivalent to the full square with out-of-image
// nodes removed, and uses at most H*W storage even for huge integer offsets.
template <bool Cached>
void compute_distances(const Context& context, Worker& worker, const Bounds& bounds,
                       std::int64_t u, std::int64_t v) noexcept {
    auto& distances = worker.distances;
    const auto& input = context.input;
    distances[bounds.index(u, v)] = 0;

    for (int direction : {-1, 1}) {
        for (std::int64_t x = u + direction; x >= bounds.left && x <= bounds.right;
             x += direction) {
            const auto q = image_index(input, x, v);
            const auto parent = image_index(input, x - direction, v);
            distances[bounds.index(x, v)] = distances[bounds.index(x - direction, v)] +
                connection_cost<Cached>(context, q, parent, true);
        }
    }
    for (int vertical_direction : {-1, 1}) {
        for (std::int64_t y = v + vertical_direction; y >= bounds.top && y <= bounds.bottom;
             y += vertical_direction) {
            const auto q_center = image_index(input, u, y);
            const auto parent_center = image_index(input, u, y - vertical_direction);
            distances[bounds.index(u, y)] = distances[bounds.index(u, y - vertical_direction)] +
                connection_cost<Cached>(context, q_center, parent_center, false);
            for (int horizontal_direction : {-1, 1}) {
                for (std::int64_t x = u + horizontal_direction;
                     x >= bounds.left && x <= bounds.right; x += horizontal_direction) {
                    const auto q = image_index(input, x, y);
                    const auto horizontal_parent = image_index(input, x - horizontal_direction, y);
                    const auto vertical_parent = image_index(input, x, y - vertical_direction);
                    const double horizontal = distances[bounds.index(x - horizontal_direction, y)] +
                        connection_cost<Cached>(context, q, horizontal_parent, true);
                    const double vertical = distances[bounds.index(x, y - vertical_direction)] +
                        connection_cost<Cached>(context, q, vertical_parent, false);
                    distances[bounds.index(x, y)] = std::min(horizontal, vertical);
                }
            }
        }
    }
}

template <typename Function>
bool for_each_observation(const Context& context, const Worker& worker, const Bounds& bounds,
                          std::int64_t u, std::int64_t v, double origin, Function&& function) noexcept {
    const auto& input = context.input;
    const auto center = image_index(input, u, v);
    const double center_rho = input.rho[center];
    const double* pair = input.pair_weights == nullptr ? nullptr :
                         input.pair_weights + center * input.support_size;
    for (std::size_t k = 0; k < context.offsets.size(); ++k) {
        const auto& offset = context.offsets[k];
        const auto qu = u + offset.du;
        const auto qv = v + offset.dv;
        if (qu < 0 || qv < 0 || qu >= static_cast<std::int64_t>(input.width) ||
            qv >= static_cast<std::int64_t>(input.height)) {
            continue;
        }
        const auto q = image_index(input, qu, qv);
        if (!context.valid[q]) {
            continue;
        }
        double weight = input.confidence ? offset.spatial * input.confidence[q] : offset.spatial;
        if (context.options.range_sigma > 0) {
            const double difference = (input.rho[q] - center_rho) / context.options.range_sigma;
            weight *= std::exp(-0.5 * difference * difference);
        }
        if (context.options.path_sigma > 0) {
            const double distance = worker.distances[bounds.index(qu, qv)];
            weight *= std::exp(-distance);
        }
        if (pair != nullptr) {
            weight *= pair[k];
        }
        if (!std::isfinite(weight)) {
            return false;
        }
        if (weight > 0) {
            function(Observation{offset.x, offset.y, input.rho[q] - origin, weight});
        }
    }
    return true;
}

void add_centered(Centered& centered, const Observation& observation, const Moments& m) noexcept {
    const double weight = m.normalized_weight(observation.weight);
    const double x = observation.x - m.x / m.weight;
    const double y = observation.y - m.y / m.weight;
    const double target = observation.target - m.target / m.weight;
    centered.xx += weight * x * x;
    centered.xy += weight * x * y;
    centered.yy += weight * y * y;
    centered.xt += weight * x * target;
    centered.yt += weight * y * target;
    centered.tt += weight * target * target;
}

bool cancellation_risk(const Moments& m, const Centered& c, const Geometry& geometry,
                       double minimum_ratio) noexcept {
    const bool lost_variance = (m.xx > 0 && c.xx <= roundoff * m.xx) ||
                               (m.yy > 0 && c.yy <= roundoff * m.yy);
    const double ratio = 1 / geometry.condition;
    const bool near_threshold = minimum_ratio > 0 && ratio > minimum_ratio / 2 &&
                                 ratio < minimum_ratio * 2;
    return lost_variance || near_threshold;
}

void set_status(Output output, std::size_t pixel, Status status) noexcept {
    output.status[pixel] = static_cast<std::uint8_t>(status);
}

bool interior(const Context& context, std::int64_t u, std::int64_t v) noexcept {
    return u + context.minimum_u >= 0 && v + context.minimum_v >= 0 &&
           u + context.maximum_u < static_cast<std::int64_t>(context.input.width) &&
           v + context.maximum_v < static_cast<std::int64_t>(context.input.height);
}

bool fully_valid_support(const Context& context, std::int64_t u, std::int64_t v) noexcept {
    if (context.invalid_prefix.empty()) {
        // Rectangle fallback uses the general fit without building a prefix.
        return context.all_valid;
    }
    const auto stride = context.input.width + 1;
    const auto left = static_cast<std::size_t>(u + context.minimum_u);
    const auto right = static_cast<std::size_t>(u + context.maximum_u + 1);
    const auto top = static_cast<std::size_t>(v + context.minimum_v);
    const auto bottom = static_cast<std::size_t>(v + context.maximum_v + 1);
    const auto& prefix = context.invalid_prefix;
    // Differences are ordered so unsigned arithmetic cannot underflow.
    const auto full = prefix[bottom * stride + right] - prefix[top * stride + right];
    const auto before = prefix[bottom * stride + left] - prefix[top * stride + left];
    return full == before;
}

bool validate_moments(const Moments& moments, double* destination, Output output,
                      std::size_t pixel) noexcept {
    // The weight sum also decides numerical_failure below.
    destination[9] = moments.maximum_weight * moments.weight;
    if (output.channels == diagnostic_channels) {
        destination[7] = moments.count == 0 ? 0 :
                         (moments.weight / moments.weight2) * moments.weight;
    }
    if (moments.count < 3) {
        set_status(output, pixel, Status::insufficient_support);
        return false;
    }
    if (!(moments.weight > 0 && std::isfinite(moments.weight) &&
          std::isfinite(moments.target) && std::isfinite(destination[9]))) {
        set_status(output, pixel, Status::numerical_failure);
        return false;
    }
    return true;
}

// Evaluate the calibrated unit normal with power-safe component scaling.
PATCHNORMALS_INLINE bool store_normal(const Options& options, std::int64_t u, std::int64_t v,
                                      double gu, double gv, double fitted_rho,
                                      double* destination, Output output, std::size_t pixel) {
    if (!(fitted_rho > 0)) {
        set_status(output, pixel, Status::nonpositive_fit);
        return false;
    }
    const double mx = options.fx * gu;
    const double my = std::fma(options.skew, gu, options.fy * gv);
    const double mz = std::fma(options.cx - static_cast<double>(u), gu,
        std::fma(options.cy - static_cast<double>(v), gv, fitted_rho));
    if (!(std::isfinite(mx) && std::isfinite(my) && std::isfinite(mz))) {
        set_status(output, pixel, Status::numerical_failure);
        return false;
    }
    const double normal_scale = std::max({std::abs(mx), std::abs(my), std::abs(mz)});
    if (!(normal_scale > 0)) {
        set_status(output, pixel, Status::numerical_failure);
        return false;
    }
    const double inverse_normal_scale = reciprocal_or_zero(normal_scale);
    const double sx = scaled(mx, normal_scale, inverse_normal_scale);
    const double sy = scaled(my, normal_scale, inverse_normal_scale);
    const double sz = scaled(mz, normal_scale, inverse_normal_scale);
    // One component has magnitude one after this scaling, up to one rounding,
    // so the sum cannot overflow and the magnitude is close to [1, sqrt(3)].
    const double inverse_magnitude = 1 / std::sqrt(sx * sx + sy * sy + sz * sz);
    destination[0] = -sx * inverse_magnitude;
    destination[1] = -sy * inverse_magnitude;
    destination[2] = -sz * inverse_magnitude;
    set_status(output, pixel, Status::ok);
    return true;
}

PATCHNORMALS_INLINE double solve_plane(const Moments& moments, const Centered& centered,
                                       const Geometry& geometry, double inverse_weight,
                                       double& local_u, double& local_v) noexcept {
    const double bx = scaled(centered.xt, geometry.scale, geometry.inverse_scale);
    const double by = scaled(centered.yt, geometry.scale, geometry.inverse_scale);
    local_u = scaled(std::fma(geometry.d, bx, -geometry.b * by),
                                  geometry.determinant, geometry.inverse_determinant);
    local_v = scaled(std::fma(geometry.a, by, -geometry.b * bx),
                                  geometry.determinant, geometry.inverse_determinant);
    return scaled(moments.target - local_u * moments.x - local_v * moments.y,
                                    moments.weight, inverse_weight);
}

template <class Recompute>
void finish_fit(const Context& context, const Moments& moments, const Centered& centered,
                const Geometry& geometry, std::int64_t u, std::int64_t v, double* destination,
                Output output, double origin, bool force_residual, double extra_tolerance, double slope_u, double slope_v,
                Recompute&& recompute) {
    const auto pixel = image_index(context.input, u, v);
    destination[6] = geometry.condition;
    if (geometry.status != Status::ok) {
        set_status(output, pixel, geometry.status);
        return;
    }
    const double inverse_weight = reciprocal_or_zero(moments.weight);
    double local_u, local_v;
    const double intercept = solve_plane(moments, centered, geometry, inverse_weight, local_u, local_v);
    const double gu = local_u + slope_u, gv = local_v + slope_v;
    const double fitted_rho = origin + intercept;
    if (!(std::isfinite(gu) && std::isfinite(gv) && std::isfinite(fitted_rho))) {
        set_status(output, pixel, Status::numerical_failure);
        return;
    }

    double squared_residual = std::fma(-local_u, centered.xt, std::fma(-local_v, centered.yt, centered.tt));
    const double residual_tolerance = roundoff * (std::abs(centered.tt) +
        std::abs(local_u * centered.xt) + std::abs(local_v * centered.yt) + std::abs(moments.tt));
    const bool unresolved = !std::isfinite(squared_residual) ||
                            squared_residual <= std::max(residual_tolerance, extra_tolerance);
    if (force_residual ||
        (unresolved && (output.channels == diagnostic_channels || !std::isfinite(squared_residual)))) {
        squared_residual = recompute(intercept, gu, gv);
    } else if (unresolved) {
        // Without diagnostics the RMS is not reported. A finite closed form at
        // roundoff level only stands for a residual that is finite and small.
        squared_residual = 0;
    }
    const double rms = std::sqrt(scaled(squared_residual, moments.weight, inverse_weight));
    if (!std::isfinite(rms)) {
        set_status(output, pixel, Status::numerical_failure);
        return;
    }
    destination[8] = rms;
    if (!store_normal(context.options, u, v, gu, gv, fitted_rho, destination, output, pixel)) return;
    destination[3] = gu;
    destination[4] = gv;
    destination[5] = fitted_rho;
}
// Writes all diagnostic channels to destination and the status to output.
void process_pixel_into(const Context& context, Worker& worker, std::int64_t u, std::int64_t v,
                        double* destination, Output output) noexcept {
    const auto pixel = image_index(context.input, u, v);
    std::fill_n(destination, diagnostic_channels, nan);
    set_status(output, pixel, Status::invalid_center);
    if (!context.valid[pixel]) {
        return;
    }
    const bool direct = context.options.kernel == Kernel::direct;
    Bounds bounds{0, 0, 0, 0, 0};
    if (context.options.path_sigma > 0) {
        bounds = patch_bounds(context, u, v);
        if (direct) {
            compute_distances<false>(context, worker, bounds, u, v);
        } else {
            compute_distances<true>(context, worker, bounds, u, v);
        }
    }
    const bool fixed = !direct && context.fixed_geometry && interior(context, u, v) &&
                       fully_valid_support(context, u, v);
    double origin = context.input.rho[pixel];
    if (context.extreme_depth_range) {
        // A zero- or negligibly weighted outlier at the centre can erase all
        // differences between the actual observations when subtracted from them.
        // Select an observed target with maximal weight, breaking ties by depth.
        double peak_weight = 0;
        for_each_observation(context, worker, bounds, u, v, 0, [&](const Observation& sample) {
            if (sample.weight > peak_weight || (sample.weight == peak_weight && sample.target < origin)) {
                peak_weight = sample.weight;
                origin = sample.target;
            }
        });
    }
    Moments moments;
    if (fixed) {
        moments = context.fixed_moments;
        for (const auto& offset : context.offsets) {
            if (!(offset.spatial > 0)) {
                continue;
            }
            const auto q = static_cast<std::size_t>(static_cast<std::int64_t>(pixel) + offset.linear);
            const double target = context.input.rho[q] - origin;
            const double weight = moments.normalized_weight(offset.spatial);
            const double weighted_target = weight * target;
            moments.target += weighted_target;
            // The geometry is constant here. Accumulating the centered rhs
            // directly avoids subtracting two large first moments later.
            moments.xt += weighted_target * (offset.x - moments.x / moments.weight);
            moments.yt += weighted_target * (offset.y - moments.y / moments.weight);
            moments.tt += weighted_target * target;
        }
    } else {
        worker.samples.clear();
        bool arithmetic_ok;
        if (direct) {
            arithmetic_ok = for_each_observation(context, worker, bounds, u, v, origin,
                [&](const Observation& sample) {
                    worker.samples.push_back(sample);  // capacity reserved before OpenMP.
                    moments.add<false>(sample);
                });
        } else if (context.known_center_maximum > 0) {
            // The center's range and path factors are exactly 1. If its spatial
            // weight is maximal and confidence=1, it is the exact local maximum
            // even when other image pixels are missing.
            moments.set_weight_scale(context.known_center_maximum);
            arithmetic_ok = for_each_observation(context, worker, bounds, u, v, origin,
                [&](const Observation& sample) { moments.add_at_current_scale<true>(sample); });
        } else {
            arithmetic_ok = for_each_observation(context, worker, bounds, u, v, origin,
                [&](const Observation& sample) {
                    moments.add<true>(sample);
                });
        }
        if (!arithmetic_ok) {
            set_status(output, pixel, Status::numerical_failure);
            return;
        }
    }
    if (!validate_moments(moments, destination, output, pixel)) {
        return;
    }
    Centered centered;
    Geometry geometry;
    if (direct) {
        for (const auto& sample : worker.samples) {
            add_centered(centered, sample, moments);
        }
        geometry = analyze_geometry(centered, context.options.min_eigen_ratio);
    } else {
        centered = center_moments(moments, reciprocal_or_zero(moments.weight));
        if (fixed) {
            centered.xt = moments.xt;
            centered.yt = moments.yt;
        }
        geometry = fixed ? context.fixed_matrix :
                           analyze_geometry(centered, context.options.min_eigen_ratio);
        if (!fixed && cancellation_risk(moments, centered, geometry, context.options.min_eigen_ratio)) {
            centered = {};
            for_each_observation(context, worker, bounds, u, v, origin,
                [&](const Observation& sample) { add_centered(centered, sample, moments); });
            geometry = analyze_geometry(centered, context.options.min_eigen_ratio);
        }
    }
    finish_fit(context, moments, centered, geometry, u, v, destination, output, origin,
               direct || context.extreme_depth_range, 0, 0, 0,
               [&](double intercept, double gu, double gv) {
        double sum = 0;
        const auto accumulate_residual = [&](const Observation& sample) {
            const double residual = sample.target - intercept - gu * sample.x - gv * sample.y;
            sum += moments.normalized_weight(sample.weight) * residual * residual;
        };
        if (direct) {
            for (const auto& sample : worker.samples) {
                accumulate_residual(sample);
            }
        } else if (fixed) {
            for (const auto& offset : context.offsets) {
                if (offset.spatial > 0) {
                    const auto q = static_cast<std::size_t>(static_cast<std::int64_t>(pixel) + offset.linear);
                    accumulate_residual({offset.x, offset.y,
                        context.input.rho[q] - origin, offset.spatial});
                }
            }
        } else {
            for_each_observation(context, worker, bounds, u, v, origin, accumulate_residual);
        }
        return sum;
    });
}

// Full diagnostics go straight to the output image; a normal-only output
// collects the channels in registers or the stack and stores three values.
template <class Compute>
PATCHNORMALS_INLINE void with_destination(Output output, std::size_t pixel, Compute&& compute) {
    if (output.channels == diagnostic_channels) {
        compute(output.values + pixel * diagnostic_channels);
    } else {
        double values[diagnostic_channels];
        compute(values);
        if (output.normals_float32) {
            std::copy_n(values, normal_channels, output.normals_float32 + pixel * normal_channels);
        } else {
            std::copy_n(values, normal_channels, output.values + pixel * normal_channels);
        }
    }
}

void process_pixel(const Context& context, Worker& worker, std::int64_t u, std::int64_t v,
                   Output output) noexcept {
    with_destination(output, image_index(context.input, u, v), [&](double* destination) {
        process_pixel_into(context, worker, u, v, destination, output);
    });
}

#include "rectangle.inc"

void validate_weight(double weight, const char* name) {
    if (!(std::isfinite(weight) && weight >= 0)) {
        throw std::invalid_argument(name);
    }
}

#ifdef PATCHNORMALS_FMA_VARIANT
#include "prepare_avx.inc"
#endif

template <bool Detrend>
bool prepare_image(Context& context, const Input& input, [[maybe_unused]] int threads,
                   Workspace& workspace, Rectangle& rect) {
    const auto pixels = input.width * input.height;
    context.valid = workspace.valid.acquire(pixels);
    double* inverse_depth = input.input_is_depth ? workspace.inverse_depth.acquire(pixels) : nullptr;
    if (inverse_depth) context.input.rho = inverse_depth;
    if constexpr (Detrend) rect.targets = workspace.targets.acquire(pixels);
    int all_valid = 1, all_confidence_one = 1, invalid_confidence = 0;
    double min_rho = infinity, max_rho = 0, peak = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1) reduction(&:all_valid,all_confidence_one) reduction(|:invalid_confidence) reduction(min:min_rho) reduction(max:max_rho,peak)
#endif
    for (std::int64_t v = 0; v < static_cast<std::int64_t>(input.height); ++v) {
        const double y_part = (static_cast<double>(v) - rect.base_v) * rect.slope_v;
        std::size_t first = 0;
#ifdef PATCHNORMALS_FMA_VARIANT
        if (inverse_depth && !input.valid && !input.confidence && input.width <= (std::uint64_t{1} << 53)) {
            const auto base = v * input.width;
            first = prepare_plain_row<Detrend>(input.rho + base, inverse_depth + base,
                context.valid + base, rect, Detrend ? rect.targets + base : nullptr,
                input.width, y_part, all_valid, min_rho, max_rho, peak);
        }
#endif
        for (std::size_t u = first; u < input.width; ++u) {
            const auto i = v * input.width + u;
            const double rho = observed_inverse_depth(input, i);
            const bool valid = rho > 0;
            if (inverse_depth) inverse_depth[i] = rho;
            context.valid[i] = static_cast<std::uint8_t>(valid);
            all_valid &= valid;
            if (valid) {
                min_rho = std::min(min_rho, rho);
                max_rho = std::max(max_rho, rho);
                if constexpr (Detrend) {
                    const double delta = (rho - rect.anchor) - y_part -
                        (static_cast<double>(u) - rect.base_u) * rect.slope_u;
                    rect.targets[i] = delta;
                    peak = std::max(peak, std::abs(delta));
                }
            } else if constexpr (Detrend) {
                rect.targets[i] = 0;  // Compact rows evaluate every SIMD lane.
            }
            if (input.confidence) {
                const double weight = input.confidence[i];
                invalid_confidence |= !(std::isfinite(weight) && weight >= 0);
                all_confidence_one &= weight == 1;
            }
        }
    }
    if (invalid_confidence) {
        throw std::invalid_argument("confidence must contain finite nonnegative values");
    }
    context.all_valid = all_valid != 0;
    context.extreme_depth_range = min_rho < max_rho * std::sqrt(std::numeric_limits<double>::epsilon());
    if constexpr (Detrend) {
        rect.peak = peak;
        if (min_rho < rect.anchor / 16 || max_rho > 16 * rect.anchor || !all_confidence_one) {
            rect.radius = 0;
        }
    }
    return all_confidence_one != 0;
}

Context prepare(const Input& input, const Options& options, int thread_count,
                Workspace& workspace, Rectangle& rectangle) {
    Context context(input, options);
    const auto pixels = input.height * input.width;
    context.offsets.reserve(input.support_size);
    double center_spatial = 0;
    double maximum_spatial = 0;
    std::unordered_set<std::uint64_t> unique_offsets;
    unique_offsets.reserve(input.support_size);
    for (std::size_t k = 0; k < input.support_size; ++k) {
        const auto du32 = input.offsets[2 * k];
        const auto dv32 = input.offsets[2 * k + 1];
        const auto packed = (std::uint64_t{static_cast<std::uint32_t>(du32)} << 32) |
                             static_cast<std::uint32_t>(dv32);
        if (!unique_offsets.insert(packed).second) {
            throw std::invalid_argument("offsets must be unique");
        }
        const auto du = static_cast<std::int64_t>(du32);
        const auto dv = static_cast<std::int64_t>(dv32);
        validate_weight(input.spatial_weights[k], "spatial_weights must be finite and nonnegative");
        maximum_spatial = std::max(maximum_spatial, input.spatial_weights[k]);
        if (du == 0 && dv == 0) {
            center_spatial = input.spatial_weights[k];
        }
        context.radius = std::max({context.radius, std::abs(du), std::abs(dv)});
        context.minimum_u = std::min(context.minimum_u, du);
        context.maximum_u = std::max(context.maximum_u, du);
        context.minimum_v = std::min(context.minimum_v, dv);
        context.maximum_v = std::max(context.maximum_v, dv);
        const bool reachable = std::abs(du) < static_cast<std::int64_t>(input.width) &&
                               std::abs(dv) < static_cast<std::int64_t>(input.height);
        const auto linear = reachable ? dv * static_cast<std::int64_t>(input.width) + du : 0;
        context.offsets.push_back({du, dv, linear, static_cast<double>(du), static_cast<double>(dv),
                                   input.spatial_weights[k]});
    }
    // Beyond the image extent, clipping already removes every additional node.
    context.radius = std::min<std::int64_t>(context.radius, std::max(input.width - 1, input.height - 1));
    if (input.pair_weights != nullptr) {
        for (std::size_t i = 0; i < pixels * input.support_size; ++i) {
            validate_weight(input.pair_weights[i], "pair_weights must be finite and nonnegative");
        }
    }
    if (input.pair_weights == nullptr && center_spatial > 0 &&
        center_spatial == maximum_spatial) {
        context.known_center_maximum = center_spatial;
    }
    rectangle = rectangular_support(context);
    const bool detrend = rectangle.radius > 0 && prepare_trend(rectangle, input);
    if (!detrend) rectangle.radius = 0;
    const bool all_confidence_one = detrend
        ? prepare_image<true>(context, input, thread_count, workspace, rectangle)
        : prepare_image<false>(context, input, thread_count, workspace, rectangle);
    if (!all_confidence_one) context.known_center_maximum = 0;
    context.fixed_geometry = options.kernel == Kernel::optimized &&
                             all_confidence_one && input.pair_weights == nullptr &&
                             options.range_sigma == 0 && options.path_sigma == 0;
    if (context.fixed_geometry) {
        for (const auto& offset : context.offsets) {
            if (offset.spatial > 0) {
                context.fixed_moments.add<true>({offset.x, offset.y, 0, offset.spatial});
            }
        }
        if (context.fixed_moments.count >= 3) {
            Centered centered;
            // One stable centering pass is shared by all interior pixels.
            for (const auto& offset : context.offsets) {
                if (offset.spatial > 0) {
                    add_centered(centered, {offset.x, offset.y, 0, offset.spatial}, context.fixed_moments);
                }
            }
            context.fixed_matrix = analyze_geometry(centered, options.min_eigen_ratio);
        }
    }
    if (options.path_sigma > 0 && options.kernel == Kernel::optimized) {
        context.horizontal_cost.assign(pixels, infinity);
        context.vertical_cost.assign(pixels, infinity);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(thread_count) if(thread_count > 1)
#endif
        for (std::int64_t v = 0; v < static_cast<std::int64_t>(input.height); ++v) {
            for (std::size_t u = 0; u < input.width; ++u) {
                const auto p = static_cast<std::size_t>(v) * input.width + u;
                if (!context.valid[p]) {
                    continue;
                }
                if (u + 1 < input.width && context.valid[p + 1]) {
                    context.horizontal_cost[p] = edge_cost(context.input.rho[p], context.input.rho[p + 1], context);
                }
                if (static_cast<std::size_t>(v) + 1 < input.height && context.valid[p + input.width]) {
                    context.vertical_cost[p] = edge_cost(context.input.rho[p], context.input.rho[p + input.width], context);
                }
            }
        }
    }
#ifndef _OPENMP
    (void) thread_count;
#endif
    return context;
}

// Only the per-pixel kernel tests rectangular supports for holes; the
// sliding rectangle tracks the valid count directly and never needs this.
void build_invalid_prefix(Context& context) {
    if (!context.fixed_geometry || context.all_valid) {
        return;
    }
    // A rectangle test is conservative for arbitrary sparse supports:
    // it may miss an optimization opportunity but never include a hole.
    // (H+1)*(W+1) <= 4*H*W for nonempty dimensions, and the binding has
    // checked H*W*24 output bytes, so this element count cannot overflow.
    const auto& input = context.input;
    const auto stride = input.width + 1;
    context.invalid_prefix.assign((input.height + 1) * stride, 0);
    for (std::size_t v = 0; v < input.height; ++v) {
        std::size_t row_invalid = 0;
        for (std::size_t u = 0; u < input.width; ++u) {
            row_invalid += context.valid[v * input.width + u] == 0;
            context.invalid_prefix[(v + 1) * stride + u + 1] =
                context.invalid_prefix[v * stride + u + 1] + row_invalid;
        }
    }
}

std::size_t patch_extent(std::size_t image_extent, std::int64_t radius) noexcept {
    const auto r = static_cast<std::size_t>(radius);
    return r >= image_extent / 2 ? image_extent : 2 * r + 1;
}

}  // namespace

static void compute_impl(const Input& input, const Options& options, Output output, Workspace& workspace) {
    // The public binding checks dimensions, scalar options, and address products.
    // Clamp per-call parallelism without changing any OpenMP global settings.
    const int thread_count = std::min({options.threads, available_processors(),
        static_cast<int>(std::min<std::size_t>(input.height, std::numeric_limits<int>::max()))});
    Rectangle rectangle;
    auto context = prepare(input, options, thread_count, workspace, rectangle);
    if (rectangle.radius > 0) {
        // For complete uniform windows all geometric moments depend only on
        // the clipped pixel extents. Only three depth sums need to move.
        if (rectangle.uniform && context.all_valid && output.channels == normal_channels &&
            rectangle.radius <= 16 &&
            input.width > 2 * static_cast<std::size_t>(rectangle.radius) &&
            input.height > 2 * static_cast<std::size_t>(rectangle.radius) &&
            options.min_eigen_ratio < 0.1) {
            process_rectangle<true, true>(context, rectangle, thread_count, output);
        } else if (rectangle.uniform) {
            process_rectangle<true>(context, rectangle, thread_count, output);
        } else {
            process_rectangle<false>(context, rectangle, thread_count, output);
        }
        return;
    }
    build_invalid_prefix(context);
    std::vector<Worker> workers(static_cast<std::size_t>(thread_count));
    const auto distance_count = options.path_sigma > 0 ?
        patch_extent(input.width, context.radius) * patch_extent(input.height, context.radius) : 0;
    for (auto& worker : workers) {
        if (options.kernel == Kernel::direct) {
            worker.samples.reserve(input.support_size);
        }
        worker.distances.resize(distance_count);
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(thread_count) if(thread_count > 1)
    {
        auto& worker = workers[static_cast<std::size_t>(omp_get_thread_num())];
#pragma omp for schedule(static)
        for (std::int64_t v = 0; v < static_cast<std::int64_t>(input.height); ++v) {
            for (std::int64_t u = 0; u < static_cast<std::int64_t>(input.width); ++u) {
                process_pixel(context, worker, u, v, output);
            }
        }
    }
#else
    auto& worker = workers[0];
    for (std::int64_t v = 0; v < static_cast<std::int64_t>(input.height); ++v) {
        for (std::int64_t u = 0; u < static_cast<std::int64_t>(input.width); ++u) {
            process_pixel(context, worker, u, v, output);
        }
    }
#endif
}

#ifdef PATCHNORMALS_FMA_VARIANT
void compute_fma(const Input& input, const Options& options, Output output, Workspace& workspace) {
    compute_impl(input, options, output, workspace);
}
#else
#ifdef PATCHNORMALS_DISPATCH_FMA
void compute_fma(const Input&, const Options&, Output, Workspace&);
#endif

bool hardware_fma_enabled() noexcept {
#ifdef PATCHNORMALS_DISPATCH_FMA
    return __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

void compute(const Input& input, const Options& options, Output output, Workspace* retained) {
    // Concurrent calls on the same estimator use private scratch while its cache is busy.
    Workspace local;
    std::unique_lock<std::mutex> lease;
    if (retained) lease = std::unique_lock<std::mutex>(retained->mutex, std::try_to_lock);
    Workspace& workspace = lease.owns_lock() ? *retained : local;
#ifdef PATCHNORMALS_DISPATCH_FMA
    if (hardware_fma_enabled()) {
        compute_fma(input, options, output, workspace);
        return;
    }
#endif
    compute_impl(input, options, output, workspace);
}

bool openmp_enabled() noexcept {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

int openmp_version() noexcept {
#ifdef _OPENMP
    return _OPENMP;
#else
    return 0;
#endif
}

int available_processors() noexcept {
#ifdef _OPENMP
    return std::max(1, omp_get_num_procs());
#else
    return 1;
#endif
}

#endif  // PATCHNORMALS_FMA_VARIANT
}  // namespace patchnormals
