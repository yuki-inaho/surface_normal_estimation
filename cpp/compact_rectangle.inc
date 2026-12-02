// Unit weights give integer coordinate moments even when the window has holes.
// For r <= 12 the products used in the centered 2x2 determinant fit in the
// 53-bit significand. Handle well-conditioned windows together; the usual
// local fit decides marginal rank, intercept and exceptional camera scales.
template <class Real, class Fallback>
void compact_uniform_row(const Context& context, const Rectangle& rect, const ColumnSums& sums,
                         std::int64_t first, std::int64_t stop, std::int64_t v, const Fallback& slow_fit,
                         Output output, Real* normals) {
    const auto base = image_index(context.input, first, v);
    const auto span = stop - first;
    const auto& camera = context.options;
    std::uint8_t fallback[tile_width];
#ifdef _OPENMP
#pragma omp simd
#endif
    for (std::int64_t c = 0; c < span; ++c) {
        const auto pixel = base + c;
        const double n = sums.weight[c], x = sums.x[c], y = sums.y[c], t = sums.target[c];
        const double a = n * sums.xx[c] - x * x;
        const double b = n * sums.xy[c] - x * y;
        const double d = n * sums.yy[c] - y * y;
        const double det = a * d - b * b;
        const double trace = a + d;
        // det/trace^2 = ratio/(1+ratio)^2. At the dispatch threshold
        // (minimum ratio < .02), .05 leaves ample margin for the eigensolver.
        const bool conditioned = det > 0.05 * trace * trace;
        const double inv_det = 1 / (conditioned ? det : 1);
        const double tx = std::fma(n, sums.xt[c], -x * t);
        const double ty = std::fma(n, sums.yt[c], -y * t);
        const double local_u = std::fma(d, tx, -b * ty) * inv_det;
        const double local_v = std::fma(a, ty, -b * tx) * inv_det;
        const bool valid = context.valid[pixel] != 0;
        const double center = valid ? rect.targets[pixel] : 0;
        const double intercept = (std::fma(-n, center, t) - local_u * x - local_v * y) /
                                 std::max(1.0, n);
        const double rho = context.input.rho[pixel] + intercept;
        const double gu = local_u + rect.slope_u, gv = local_v + rect.slope_v;
        const double mx = camera.fx * gu, my = std::fma(camera.skew, gu, camera.fy * gv);
        const double mz = std::fma(camera.cx - static_cast<double>(first + c), gu,
                                   std::fma(camera.cy - static_cast<double>(v), gv, rho));
        const double length2 = mx * mx + my * my + mz * mz;
        const bool bounded = length2 >= std::numeric_limits<double>::min() &&
                             length2 < std::numeric_limits<double>::max();
        const bool ok = valid && conditioned && rho > roundoff * rect.anchor && bounded;
        const double scale = -1 / std::sqrt(bounded ? length2 : 1);
        normals[3 * pixel]     = static_cast<Real>(ok ? mx * scale : nan);
        normals[3 * pixel + 1] = static_cast<Real>(ok ? my * scale : nan);
        normals[3 * pixel + 2] = static_cast<Real>(ok ? mz * scale : nan);
        output.status[pixel] = static_cast<std::uint8_t>(ok ? Status::ok : Status::invalid_center);
        fallback[c] = valid && !ok;
    }
    for (std::int64_t c = 0; c < span; ++c) {
        if (fallback[c]) slow_fit(first + c);
    }
}
