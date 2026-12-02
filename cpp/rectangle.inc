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
template <bool Remove>
void add_rows(ColumnSums* PATCHNORMALS_RESTRICT m, const RowColumns* PATCHNORMALS_RESTRICT row,
              std::int64_t columns, double dy, double weight) noexcept {
    const double mass = Remove ? -weight : weight;
    const double mass_weight = mass * weight;
    for (std::int64_t c = 0; c < columns; ++c) {
        const double n = mass * row->weight[c];
        const double x = mass * row->x[c];
        const double t = mass * row->t[c];
        if (Remove) m->count[c] -= row->count[c];
        else m->count[c] += row->count[c];
        m->weight[c] += n;
        m->weight2[c] += mass_weight * row->weight2[c];
        m->x[c] += x;
        m->y[c] += n * dy;
        m->xx[c] += mass * row->xx[c];
        m->xy[c] += x * dy;
        m->yy[c] += n * dy * dy;
        m->target[c] += t;
        m->xt[c] += mass * row->xt[c];
        m->yt[c] += t * dy;
        m->tt[c] += mass * row->tt[c];
    }
}

void move_down(ColumnSums* PATCHNORMALS_RESTRICT m, std::int64_t columns) noexcept {
    for (std::int64_t c = 0; c < columns; ++c) {
        m->yy[c] += m->weight[c] - 2 * m->y[c];
        m->xy[c] -= m->x[c];
        m->yt[c] -= m->target[c];
        m->y[c] -= m->weight[c];
    }
}

struct Rectangle {
    std::int64_t radius = 0;
    double peak = 0;
    double slope_u = 0, slope_v = 0;
    std::vector<double> x, y;
    FrameBuffer<double> targets;  // Written for valid pixels only, and only read there.
    bool uniform = true;
};

Rectangle rectangular_support(const Context& context, [[maybe_unused]] int threads) {
    const auto& input = context.input;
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
    const auto first = std::find(context.valid.begin(), context.valid.end(), 1);
    if (first == context.valid.end()) {
        return {};
    }
    const auto anchor = input.rho[first - context.valid.begin()];
    // Extreme inverse-depth scales use stable local statistics from the general kernel.
    if (anchor < 1e-100 || anchor > 1e100) {
        return {};
    }
    const auto base = static_cast<std::size_t>(first - context.valid.begin());
    const auto base_u = base % input.width, base_v = base / input.width;
    for (auto u = input.width - 1; u > base_u; --u) {
        const auto i = base_v * input.width + u;
        if (context.valid[i]) {
            rect.slope_u = (input.rho[i] - anchor) / (u - base_u);
            break;
        }
    }
    for (auto v = input.height - 1; v > base_v; --v) {
        const auto i = v * input.width + base_u;
        if (context.valid[i]) {
            rect.slope_v = (input.rho[i] - anchor) / (v - base_v);
            break;
        }
    }
    // Subtracting one global affine term does not change the WLS residual or support.
    // On a plane this keeps the squared target sums close to the sensor's rounding scale.
    // Restore its two slopes only after the regression over the detrended values.
    rect.targets.resize(context.valid.size());
    std::vector<double> row_peaks(input.height);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
    for (std::int64_t v = 0; v < static_cast<std::int64_t>(input.height); ++v) {
        double peak = 0;
        const double y_part = (static_cast<double>(v) - base_v) * rect.slope_v;
        for (std::size_t u = 0; u < input.width; ++u) {
            const auto i = v * input.width + u;
            if (!context.valid[i]) {
                continue;
            }
            const double rho = input.rho[i];
            if (rho < anchor / 16 || rho > 16 * anchor) {
                peak = infinity;
                break;
            }
            const double delta = (rho - anchor) - y_part - (static_cast<double>(u) - base_u) * rect.slope_u;
            rect.targets[i] = delta;
            peak = std::max(peak, std::abs(delta));
        }
        row_peaks[v] = peak;
    }
    rect.peak = *std::max_element(row_peaks.begin(), row_peaks.end());
    if (!std::isfinite(rect.peak)) return {};
    return rect;
}

template <bool Uniform>
void horizontal_moments(const Context& context, const Rectangle& rect, std::int64_t v,
                        std::int64_t first, std::int64_t stop, RowColumns& horizontal) {
    const auto& image = context.input;
    const auto w = static_cast<std::int64_t>(image.width);
    const auto r = rect.radius;
    const auto base = v * w;
    RowMoments rolling{};
    const auto add = [&](RowMoments& row, std::int64_t u, std::int64_t dx, bool remove = false) {
        const auto i = base + u;
        if (context.valid[i]) {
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
            horizontal.store(u - first, rolling);
            if (u >= r) {
                add(rolling, u - r, -r, true);
            }
            rolling.move_right();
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

template <bool Uniform>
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
        ColumnSums sums;
        sums.clear(span);
        Worker general;
        const auto accumulate = [&](std::int64_t y, std::int64_t dy, double weight, bool remove = false) {
            if (remove) {
                add_rows<true>(&sums, &row(y), span, static_cast<double>(dy), weight);
            } else {
                add_rows<false>(&sums, &row(y), span, static_cast<double>(dy), weight);
            }
        };
        for (auto y = std::max<std::int64_t>(0, top - r); y <= std::min(h - 1, top + r); ++y) {
            horizontal_moments<Uniform>(context, rect, y, first, stop, row(y));
            if constexpr (Uniform) accumulate(y, y - top, 1);
        }
        for (auto v = top; v < bottom; ++v) {
            if (v > top) {
                // Consume the outgoing row before the incoming row reuses its slot.
                if constexpr (Uniform) {
                    if (v > r) accumulate(v - r - 1, -r, 1, true);
                    move_down(&sums, span);
                }
                if (v + r < h) {
                    horizontal_moments<Uniform>(context, rect, v + r, first, stop, row(v + r));
                    if constexpr (Uniform) accumulate(v + r, r, 1);
                }
            }
            if constexpr (!Uniform) {
                sums.clear(span);
                for (auto y = std::max<std::int64_t>(0, v - r); y < std::min(h, v + r + 1); ++y) {
                    accumulate(y, y - v, rect.y[y - v + r]);
                }
            }
            for (auto u = first; u < stop; ++u) {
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
            }
        }
    }
}
