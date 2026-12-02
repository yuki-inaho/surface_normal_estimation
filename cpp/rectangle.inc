// Included inside core.cpp's implementation namespace. Uses the common fit and diagnostics.

struct RowMoments {
    std::size_t count;
    double weight, weight2, x, xx, t, xt, tt;

    void add(double offset, double target, double w, bool remove = false) {
        const double sign = remove ? -1 : 1;
        const double mass = sign * w;
        if (remove) --count;
        else ++count;
        weight += mass;
        weight2 += mass * w;
        x += mass * offset;
        xx += mass * offset * offset;
        t += mass * target;
        xt += mass * offset * target;
        tt += mass * target * target;
    }

    void move_right() {
        xx += weight - 2 * x;
        xt -= t;
        x -= weight;
    }
};

constexpr std::int64_t tile_width = 128;

// Row sums of one image row for each column of a tile, stored by field so the
// vertical pass streams over contiguous columns.
struct RowColumns {
    std::size_t count[tile_width];
    double weight[tile_width], weight2[tile_width], x[tile_width], xx[tile_width];
    double t[tile_width], xt[tile_width], tt[tile_width];

    void store(std::int64_t column, const RowMoments& row) noexcept {
        count[column] = row.count;
        weight[column] = row.weight;
        weight2[column] = row.weight2;
        x[column] = row.x;
        xx[column] = row.xx;
        t[column] = row.t;
        xt[column] = row.xt;
        tt[column] = row.tt;
    }
};

// Window sums for each column of a tile, in the same field layout.
struct ColumnSums {
    std::size_t count[tile_width];
    double weight[tile_width], weight2[tile_width], x[tile_width], y[tile_width];
    double xx[tile_width], xy[tile_width], yy[tile_width], target[tile_width];
    double xt[tile_width], yt[tile_width], tt[tile_width];

    void clear(std::int64_t columns) noexcept {
        for (std::int64_t c = 0; c < columns; ++c) {
            count[c] = 0;
            weight[c] = weight2[c] = x[c] = y[c] = xx[c] = xy[c] = yy[c] = 0;
            target[c] = xt[c] = yt[c] = tt[c] = 0;
        }
    }

    Moments at(std::int64_t column) const noexcept {
        Moments m;
        m.count = count[column];
        m.weight = weight[column];
        m.weight2 = weight2[column];
        m.x = x[column];
        m.y = y[column];
        m.xx = xx[column];
        m.xy = xy[column];
        m.yy = yy[column];
        m.target = target[column];
        m.xt = xt[column];
        m.yt = yt[column];
        m.tt = tt[column];
        return m;
    }
};

// Adds (or removes) one row of row sums at vertical offset dy to every column.
// Each column performs the same operations in the same order as a scalar
// accumulation; only independent columns are processed together.
template <bool Remove, bool DenseNormals>
void add_rows(ColumnSums* PATCHNORMALS_RESTRICT m, const RowColumns* PATCHNORMALS_RESTRICT row,
              std::int64_t columns, double dy, double weight) noexcept {
    const double mass = Remove ? -weight : weight;
    const double mass_weight = mass * weight;
    for (std::int64_t c = 0; c < columns; ++c) {
        const double t = mass * row->t[c];
        if constexpr (!DenseNormals) {
            const double n = mass * row->weight[c];
            const double x = mass * row->x[c];
            if (Remove) m->count[c] -= row->count[c];
            else m->count[c] += row->count[c];
            m->weight[c] += n;
            m->weight2[c] += mass_weight * row->weight2[c];
            m->x[c] += x;
            m->y[c] += n * dy;
            m->xx[c] += mass * row->xx[c];
            m->xy[c] += x * dy;
            m->yy[c] += n * dy * dy;
            m->tt[c] += mass * row->tt[c];
        }
        m->target[c] += t;
        m->xt[c] += mass * row->xt[c];
        m->yt[c] += t * dy;
    }
}

template <bool DenseNormals>
void move_down(ColumnSums* PATCHNORMALS_RESTRICT m, std::int64_t columns) noexcept {
    for (std::int64_t c = 0; c < columns; ++c) {
        m->yt[c] -= m->target[c];
        if constexpr (!DenseNormals) {
            m->yy[c] += m->weight[c] - 2 * m->y[c];
            m->xy[c] -= m->x[c];
            m->y[c] -= m->weight[c];
        }
    }
}

struct Rectangle {
    std::int64_t radius = 0;
    double peak = 0;
    double slope_u = 0, slope_v = 0;
    std::size_t base_u = 0, base_v = 0;
    double anchor = 0;
    std::vector<double> x, y;
    double* targets = nullptr;  // Written for valid pixels only, and only read there.
    bool uniform = true;
};

Rectangle rectangular_support(const Context& context) {
    const auto& options = context.options;
    const auto r = context.maximum_u;
    if (options.kernel != Kernel::optimized || context.known_center_maximum != 1 ||
        options.range_sigma != 0 || options.path_sigma != 0 || r < 1 || r > 999 ||
        context.minimum_u != -r || context.minimum_v != -r || context.maximum_v != r ||
        context.offsets.size() != static_cast<std::size_t>((2 * r + 1) * (2 * r + 1))) {
        return {};
    }
    Rectangle rect;
    rect.radius = r;
    rect.x.resize(2 * r + 1);
    rect.y.resize(2 * r + 1);
    for (const auto& offset : context.offsets) {
        if (!(offset.spatial > 0)) {
            return {};
        }
        if (offset.dv == 0) rect.x[offset.du + r] = offset.spatial;
        if (offset.du == 0) rect.y[offset.dv + r] = offset.spatial;
        rect.uniform = rect.uniform && offset.spatial == 1;
    }
    // Weight normalization fixes the center to one. The center row and column
    // then define any separable stencil without introducing a scale factor.
    for (const auto& offset : context.offsets) {
        const auto factored = rect.x[offset.du + r] * rect.y[offset.dv + r];
        if (std::abs(factored - offset.spatial) >
                16 * std::numeric_limits<double>::epsilon() * offset.spatial) {
            return {};
        }
    }
    return rect;
}

inline double observed_inverse_depth(const Input& input, std::size_t i) {
    const double value = input.rho[i];
    if ((input.valid && !input.valid[i]) || !(value > 0 && std::isfinite(value))) return 0;
    const double rho = input.input_is_depth ? 1 / value : value;
    return std::isfinite(rho) ? rho : 0;
}

// Pick the same first valid anchor and the furthest valid samples in its
// row and column as the detrending pass. Reading them ahead of time allows
// inverse-depth conversion and detrending to share a single image sweep.
bool prepare_trend(Rectangle& rect, const Input& input) {
    const auto pixels = input.width * input.height;
    std::size_t first = 0;
    while (first < pixels && (rect.anchor = observed_inverse_depth(input, first)) == 0) ++first;
    if (first == pixels || rect.anchor < 1e-100 || rect.anchor > 1e100) return false;
    rect.base_u = first % input.width;
    rect.base_v = first / input.width;
    for (auto u = input.width - 1; u > rect.base_u; --u) {
        const double rho = observed_inverse_depth(input, rect.base_v * input.width + u);
        if (rho > 0) {
            rect.slope_u = (rho - rect.anchor) / (u - rect.base_u);
            break;
        }
    }
    for (auto v = input.height - 1; v > rect.base_v; --v) {
        const double rho = observed_inverse_depth(input, v * input.width + rect.base_u);
        if (rho > 0) {
            rect.slope_v = (rho - rect.anchor) / (v - rect.base_v);
            break;
        }
    }
    return true;
}

template <bool Uniform, bool DenseNormals>
void horizontal_moments(const Context& context, const Rectangle& rect, std::int64_t v,
                        std::int64_t first, std::int64_t stop, RowColumns& horizontal) {
    const auto& image = context.input;
    const auto w = static_cast<std::int64_t>(image.width);
    const auto r = rect.radius;
    const auto base = v * w;
    RowMoments rolling{};
    const auto add = [&](RowMoments& row, std::int64_t u, std::int64_t dx, bool remove = false) {
        const auto i = base + u;
        if constexpr (DenseNormals) {
            const double t = remove ? -rect.targets[i] : rect.targets[i];
            row.t += t;
            row.xt += dx * t;
        } else if (context.valid[i]) {
            const auto w_x = Uniform ? 1 : rect.x[dx + r];
            row.add(static_cast<double>(dx), rect.targets[i], w_x, remove);
        }
    };
    if constexpr (Uniform) {
        for (auto x = std::max<std::int64_t>(0, first - r); x <= std::min(first + r, w - 1); ++x) {
            add(rolling, x, x - first);
        }
    }
    for (std::int64_t u = first; u < stop; ++u) {
        if constexpr (Uniform) {
            if constexpr (DenseNormals) {
                horizontal.t[u - first] = rolling.t;
                horizontal.xt[u - first] = rolling.xt;
            } else {
                horizontal.store(u - first, rolling);
            }
            if (u >= r) {
                add(rolling, u - r, -r, true);
            }
            if constexpr (DenseNormals) rolling.xt -= rolling.t;
            else rolling.move_right();
            if (u + r + 1 < w) {
                add(rolling, u + r + 1, r);
            }
        } else {
            RowMoments row{};
            for (auto x = std::max<std::int64_t>(0, u - r); x < std::min(w, u + r + 1); ++x) {
                add(row, x, x - u);
            }
            horizontal.store(u - first, row);
        }
    }
}

template <bool Uniform>
double rectangular_residual(const Context& context, std::int64_t u, std::int64_t v, const Rectangle& rect,
                            double intercept, double gu, double gv, bool complete) {
    const auto& image = context.input;
    const auto w = static_cast<std::int64_t>(image.width);
    const auto h = static_cast<std::int64_t>(image.height);
    const auto r = rect.radius;
    const double center = image.rho[image_index(image, u, v)];
    const auto left = std::max<std::int64_t>(0, u - r);
    const auto right = std::min(w, u + r + 1);
    double squared = 0;
    for (auto y = std::max<std::int64_t>(0, v - r); y < std::min(h, v + r + 1); ++y) {
        const auto base = y * w;
        const double v_term = intercept + gv * static_cast<double>(y - v);
        // On complete uniform support the residual loop has no branches or weighting.
        if constexpr (Uniform) {
            if (complete) {
#ifdef _OPENMP
#pragma omp simd reduction(+:squared)
#endif
                for (auto x = left; x < right; ++x) {
                    const double residual =
                        (image.rho[base + x] - center) - (v_term + gu * static_cast<double>(x - u));
                    squared += residual * residual;
                }
                continue;
            }
        }
        for (auto x = left; x < right; ++x) {
            if (context.valid[base + x]) {
                const double residual =
                    (image.rho[base + x] - center) - (v_term + gu * static_cast<double>(x - u));
                const double weight = Uniform ? 1 : rect.x[x - u + r] * rect.y[y - v + r];
                squared += weight * residual * residual;
            }
        }
    }
    return squared;
}

// The clipped supports have just (2r+1) possible shapes on either axis.
// Raw integer coordinate moments are exact for the small radii dispatched
// here. Use the same centering and scaled solve as the diagnostic path.
struct UniformFit {
    Moments moments;
    Geometry geometry;
    double inverse_weight, mean_x, mean_y;
};

std::int64_t clipped_shape(std::int64_t p, std::int64_t extent, std::int64_t radius) {
    return std::min(p, radius) + std::max<std::int64_t>(0, p + radius + 1 - extent);
}

struct AxisMoments { double count, sum, squares; };

AxisMoments axis_moments(std::int64_t shape, std::int64_t r) {
    const auto lo = -std::min(shape, r);
    const auto hi = std::min(r, 2 * r - shape);
    const auto square_sum = [](std::int64_t n) { return n * (n + 1) * (2 * n + 1) / 6; };
    const double n = static_cast<double>(hi - lo + 1);
    return {n, n * (hi + lo) / 2, static_cast<double>(square_sum(-lo) + square_sum(hi))};
}

std::vector<UniformFit> uniform_fits(const Context& context, std::int64_t r) {
    const auto side = 2 * r + 1;
    std::vector<UniformFit> fits(side * side);
    for (std::int64_t y = 0; y < side; ++y) {
        const auto ay = axis_moments(y, r);
        for (std::int64_t x = 0; x < side; ++x) {
            const auto ax = axis_moments(x, r);
            auto& fit = fits[y * side + x];
            auto& m = fit.moments;
            m.weight = ax.count * ay.count;
            m.x = ax.sum * ay.count;
            m.y = ax.count * ay.sum;
            m.xx = ax.squares * ay.count;
            m.xy = ax.sum * ay.sum;
            m.yy = ax.count * ay.squares;
            fit.inverse_weight = 1 / m.weight;
            fit.mean_x = m.x * fit.inverse_weight;
            fit.mean_y = m.y * fit.inverse_weight;
            fit.geometry = (x == r && y == r) ? context.fixed_matrix :
                analyze_geometry(center_moments(m, fit.inverse_weight), context.options.min_eigen_ratio);
        }
    }
    return fits;
}

// For an unclipped uniform window the coordinate means and cross term
// vanish. The fitted centre is the average positive inverse depth. When
// intrinsics are bounded, the scaled normal is finite without lane-wise
// failure branches. Keep the scalar solve's operation order for parity.
template <class T>
void dense_interior_row(const Context& context, const Rectangle& rect, const UniformFit& fit,
                        const ColumnSums& sums, std::int64_t first, std::int64_t v,
                        int begin, int end, T* PATCHNORMALS_RESTRICT out) {
    const auto base = image_index(context.input, first, v);
    const auto& options = context.options;
    const auto& g = fit.geometry;
    const auto* rho = context.input.rho + base;
    const auto* detrended = rect.targets + base;
    const auto cy = options.cy - v;
    const auto first_u = static_cast<double>(first);
#ifdef _OPENMP
#pragma omp simd simdlen(4)
#endif
    for (auto c = begin; c < end; ++c) {
        const double gu = (g.d * (sums.xt[c] * g.inverse_scale)) * g.inverse_determinant + rect.slope_u;
        const double gv = (g.a * (sums.yt[c] * g.inverse_scale)) * g.inverse_determinant + rect.slope_v;
        const double intercept = std::fma(-fit.moments.weight, detrended[c], sums.target[c]) * fit.inverse_weight;
        const double mx = options.fx * gu;
        const double my = std::fma(options.skew, gu, options.fy * gv);
        const double mz = std::fma(options.cx - (first_u + c), gu, std::fma(cy, gv, rho[c] + intercept));
        const double inv_scale = 1 / std::max(std::max(std::abs(mx), std::abs(my)), std::abs(mz));
        const double x = mx * inv_scale, y = my * inv_scale, z = mz * inv_scale;
        const double inv_length = 1 / std::sqrt(x * x + y * y + z * z);
        out[3 * c] = static_cast<T>(-x * inv_length);
        out[3 * c + 1] = static_cast<T>(-y * inv_length);
        out[3 * c + 2] = static_cast<T>(-z * inv_length);
    }
}

#include "compact_rectangle.inc"

template <bool Uniform, bool DenseNormals = false>
void process_rectangle(const Context& context, const Rectangle& rect,
                        [[maybe_unused]] int threads, Output output) {
    const auto& image = context.input;
    const auto w = static_cast<std::int64_t>(image.width);
    const auto h = static_cast<std::int64_t>(image.height);
    const auto r = rect.radius;
    // Inverse-depth squared sums can lose small residuals after subtracting large terms.
    // Bound roundoff over both sweeps, then recompute RMS from local samples when needed.
    const double residual_bound = 16 * std::numeric_limits<double>::epsilon() *
                                  (w + h) * rect.peak * rect.peak;
    const auto tile_height = std::max<std::int64_t>(48, 2 * r + 1);
    const auto columns = (w + tile_width - 1) / tile_width;
    const auto tiles = columns * ((h + tile_height - 1) / tile_height);
    const auto workers = static_cast<int>(std::min<std::int64_t>(threads, tiles));
    // Rectangle selection already bounds inverse depth to [1e-102, 1e102].
    // These camera bounds leave ample exponent range for the calibrated
    // components and for the inverse of their largest absolute value.
    const auto& camera = context.options;
    const bool bounded_camera = camera.fx > 1e-20 && camera.fy > 1e-20 &&
        std::max({camera.fx, camera.fy, std::abs(camera.skew), std::abs(camera.cx), std::abs(camera.cy)}) < 1e20;
    std::vector<UniformFit> fits;
    if constexpr (DenseNormals) fits = uniform_fits(context, r);
    const auto ring_rows = std::min(h, 2 * r + 1);
    // Allocate before entering OpenMP. Each worker retains only the rows in
    // its current stencil and reuses the same ring for all of its tiles.
    auto scratch = std::unique_ptr<RowColumns[]>(new RowColumns[workers * ring_rows]);
    // Tiles are independent; dynamic assignment keeps all workers busy when
    // tiles differ in cost or another process preempts one of the threads.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if(workers > 1)
#endif
    for (std::int64_t tile = 0; tile < tiles; ++tile) {
        const auto first = (tile % columns) * tile_width;
        const auto stop = std::min(w, first + tile_width);
        const auto top = (tile / columns) * tile_height;
        const auto bottom = std::min(h, top + tile_height);
        const auto span = stop - first;
        RowColumns* ring = scratch.get();
#ifdef _OPENMP
        ring += omp_get_thread_num() * ring_rows;
#endif
        const auto row = [&](std::int64_t y) -> RowColumns& { return ring[y % ring_rows]; };
        std::int64_t shapes[tile_width];
        if constexpr (DenseNormals) {
            for (auto u = first; u < stop; ++u) shapes[u - first] = clipped_shape(u, w, r);
        }
        ColumnSums sums;
        sums.clear(span);
        Worker general;
        const auto accumulate = [&](std::int64_t y, std::int64_t dy, double weight, bool remove = false) {
            if (remove) {
                add_rows<true, DenseNormals>(&sums, &row(y), span, static_cast<double>(dy), weight);
            } else {
                add_rows<false, DenseNormals>(&sums, &row(y), span, static_cast<double>(dy), weight);
            }
        };
        for (auto y = std::max<std::int64_t>(0, top - r); y <= std::min(h - 1, top + r); ++y) {
            horizontal_moments<Uniform, DenseNormals>(context, rect, y, first, stop, row(y));
            if constexpr (Uniform) accumulate(y, y - top, 1);
        }
        for (auto v = top; v < bottom; ++v) {
            if (v > top) {
                // Consume the outgoing row before the incoming row reuses its slot.
                if constexpr (Uniform) {
                    if (v > r) accumulate(v - r - 1, -r, 1, true);
                    move_down<DenseNormals>(&sums, span);
                }
                if (v + r < h) {
                    horizontal_moments<Uniform, DenseNormals>(context, rect, v + r, first, stop, row(v + r));
                    if constexpr (Uniform) accumulate(v + r, r, 1);
                }
            }
            if constexpr (!Uniform) {
                sums.clear(span);
                for (auto y = std::max<std::int64_t>(0, v - r); y < std::min(h, v + r + 1); ++y) {
                    accumulate(y, y - v, rect.y[y - v + r]);
                }
            }
            if constexpr (DenseNormals) {
                const auto* fit_row = fits.data() + clipped_shape(v, h, r) * (2 * r + 1);
                const auto left = std::max(first, r), right = std::min(stop, w - r);
                const bool vector_interior = bounded_camera && v >= r && v < h - r && left < right;
                if (vector_interior) {
                    const auto pixel = image_index(image, first, v);
                    const auto run = [&](auto* dst) {
                        dense_interior_row(context, rect, fit_row[r], sums, first, v,
                                           left - first, right - first, dst + normal_channels * pixel);
                    };
                    if (output.normals_float32) run(output.normals_float32);
                    else run(output.values);
                    std::fill(output.status + pixel + left - first, output.status + pixel + right - first,
                              static_cast<std::uint8_t>(Status::ok));
                }
                for (auto u = first; u < stop; ++u) {
                    if (vector_interior && u == left) {
                        u = right;
                        if (u == stop) break;
                    }
                    const auto c = u - first;
                    const auto& fit = fit_row[shapes[c]];
                    const auto pixel = image_index(image, u, v);
                    auto moments = fit.moments;
                    const double t = sums.target[c];
                    moments.target = std::fma(-moments.weight, rect.targets[pixel], t);
                    Centered centered;
                    centered.xt = std::fma(-fit.mean_x, t, sums.xt[c]);
                    centered.yt = std::fma(-fit.mean_y, t, sums.yt[c]);
                    double local_u, local_v;
                    const double intercept = solve_plane(moments, centered, fit.geometry,
                                                         fit.inverse_weight, local_u, local_v);
                    const double rho = image.rho[pixel] + intercept;
                    // With n >= r+1 points on both axes the eigenvalue ratio
                    // exceeds 1/4; bounded rectangular targets keep RMS finite.
                    with_destination(output, pixel, [&](double* destination) {
                        std::fill_n(destination, normal_channels, nan);
                        store_normal(context.options, u, v, local_u + rect.slope_u,
                                     local_v + rect.slope_v, rho, destination, output, pixel);
                    });
                }
                continue;
            }
            const auto write_pixel = [&](std::int64_t u) {
                const auto sum = sums.at(u - first);
                const auto pixel = image_index(image, u, v);
                with_destination(output, pixel, [&](double* destination) {
                    std::fill_n(destination, diagnostic_channels, nan);
                    set_status(output, pixel, Status::invalid_center);
                    if (!context.valid[pixel]) {
                        return;
                    }
                    auto moments = sum;
                    moments.set_weight_scale(1);
                    if (!validate_moments(moments, destination, output, pixel)) {
                        return;
                    }
                    const auto centered = center_moments(moments, reciprocal_or_zero(moments.weight));
                    const bool complete = moments.count == context.offsets.size();
                    const auto geometry = complete ? context.fixed_matrix
                        : analyze_geometry(centered, context.options.min_eigen_ratio);
                    if (!complete &&
                        cancellation_risk(moments, centered, geometry, context.options.min_eigen_ratio)) {
                        process_pixel_into(context, general, u, v, destination, output);
                        return;
                    }
                    const auto local_rho = rect.targets[pixel];
                    moments.target = std::fma(-sum.weight, local_rho, sum.target);
                    finish_fit(context, moments, centered, geometry, u, v, destination,
                        output, image.rho[pixel], false, residual_bound * sum.weight, rect.slope_u, rect.slope_v,
                        [&](double intercept, double gu, double gv) {
                            return rectangular_residual<Uniform>(context, u, v, rect, intercept, gu, gv, complete);
                        });
                });
            };
            if constexpr (Uniform && !DenseNormals) {
                if (r <= 12 && output.channels == normal_channels && context.options.min_eigen_ratio < 0.02) {
                    if (output.normals_float32) {
                        compact_uniform_row(context, rect, sums, first, stop, v, write_pixel, output,
                                            output.normals_float32);
                    } else {
                        compact_uniform_row(context, rect, sums, first, stop, v, write_pixel, output,
                                            output.values);
                    }
                    continue;
                }
            }
            for (auto u = first; u < stop; ++u) write_pixel(u);
        }
    }
}
