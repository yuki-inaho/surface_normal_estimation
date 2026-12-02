// Unit weights give integer coordinate moments even when the window has holes.
// For r <= 12 the products used in the centered 2x2 determinant fit in the
// 53-bit significand. Handle well-conditioned windows together; the usual
// local fit decides marginal rank, intercept and exceptional camera scales.
template <class Real, class Fallback>
void compact_uniform_row(const Context& context, const Rectangle& rect, const ColumnSums& sums,
                         std::int64_t first, std::int64_t stop, std::int64_t v,
                         const Fallback& slow_fit, Output output, Real* PATCHNORMALS_RESTRICT normals) {
    const auto base = image_index(context.input, first, v);
    const int span = static_cast<int>(stop - first);  // At most tile_width.
    const double first_u = static_cast<double>(first);
    const auto& camera = context.options;
    double rank_margin[tile_width], fitted_depth_inverse[tile_width], squared_length[tile_width];
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int c = 0; c < span; ++c) {
        const auto pixel = base + c;
        const double n = sums.weight[c], x = sums.x[c], y = sums.y[c], t = sums.target[c];
        const double a = n * sums.xx[c] - x * x;
        const double b = n * sums.xy[c] - x * y;
        const double d = n * sums.yy[c] - y * y;
        const double det = a * d - b * b;
        const double trace = a + d;
        // det/trace^2 = ratio/(1+ratio)^2. At the dispatch threshold
        // (minimum ratio < .02), .05 leaves ample margin for the eigensolver.
        rank_margin[c] = det - 0.05 * trace * trace;
        // A zero determinant or empty window is handled in the second loop.
        // Use one as its temporary denominator so every lane can be evaluated.
        const double inv_det = 1 / (det + (det == 0));
        const double tx = std::fma(n, sums.xt[c], -x * t);
        const double ty = std::fma(n, sums.yt[c], -y * t);
        const double local_u = std::fma(d, tx, -b * ty) * inv_det;
        const double local_v = std::fma(a, ty, -b * tx) * inv_det;
        const double center = rect.targets[pixel];
        const double intercept = (std::fma(-n, center, t) - local_u * x - local_v * y) /
                                 (n + (n == 0));
        const double rho = context.input.rho[pixel] + intercept;
        fitted_depth_inverse[c] = rho;
        const double gu = local_u + rect.slope_u, gv = local_v + rect.slope_v;
        const double mx = camera.fx * gu, my = std::fma(camera.skew, gu, camera.fy * gv);
        const double mz = std::fma(camera.cx - (first_u + c), gu,
                                   std::fma(camera.cy - static_cast<double>(v), gv, rho));
        const double length2 = mx * mx + my * my + mz * mz;
        squared_length[c] = length2;
        const double scale = -1 / std::sqrt(length2 + (length2 == 0));
        normals[3 * pixel] =  static_cast<Real>(mx * scale);
        normals[3 * pixel + 1] = static_cast<Real>(my * scale);
        normals[3 * pixel + 2] = static_cast<Real>(mz * scale);
    }
    for (int c = 0; c < span; ++c) {
        const auto pixel = base + c;
        if (!context.valid[pixel]) {
            std::fill_n(normals + 3 * pixel, 3, static_cast<Real>(nan));
            set_status(output, pixel, Status::invalid_center);
        } else if (rank_margin[c] > 0 && fitted_depth_inverse[c] > roundoff * rect.anchor &&
                   squared_length[c] >= std::numeric_limits<double>::min() &&
                   squared_length[c] < std::numeric_limits<double>::max()) {
            set_status(output, pixel, Status::ok);
        } else {
            slow_fit(first + c);
        }
    }
}
