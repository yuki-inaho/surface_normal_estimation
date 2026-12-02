// Four independent source depths. The portable loop handles the trailing
// columns and inputs with separate masks or per-pixel confidence.
template <bool Detrend>
std::size_t prepare_plain_row(const double* depth, double* inverse, std::uint8_t* valid_bytes,
                              const Rectangle& rect, double* targets, std::size_t width,
                              double y_part, int& all_valid, double& min_rho,
                              double& max_rho, double& peak) {
    const auto zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1);
    const auto inf = _mm256_set1_pd(infinity);
    auto minimum = inf, maximum = zero, peak_abs = zero;
    const auto anchor = _mm256_set1_pd(rect.anchor), slope = _mm256_set1_pd(rect.slope_u);
    const auto base = _mm256_set1_pd(static_cast<double>(rect.base_u));
    auto columns = _mm256_setr_pd(0, 1, 2, 3);
    const auto stop = width - width % 4;
    for (std::size_t u = 0; u < stop; u += 4) {
        const auto z = _mm256_loadu_pd(depth + u);
        const auto positive = _mm256_cmp_pd(z, zero, _CMP_GT_OQ);
        const auto rho = _mm256_div_pd(one, _mm256_blendv_pd(inf, z, positive));
        const auto valid = _mm256_and_pd(_mm256_cmp_pd(rho, zero, _CMP_GT_OQ),
                                         _mm256_cmp_pd(rho, inf, _CMP_LT_OQ));
        const auto value = _mm256_and_pd(rho, valid);
        _mm256_storeu_pd(inverse + u, value);
        minimum = _mm256_min_pd(minimum, _mm256_blendv_pd(inf, rho, valid));
        maximum = _mm256_max_pd(maximum, value);
        const unsigned mask = static_cast<unsigned>(_mm256_movemask_pd(valid));
        all_valid &= mask == 15;
        for (unsigned lane = 0; lane < 4; ++lane)
            valid_bytes[u + lane] = static_cast<std::uint8_t>((mask >> lane) & 1U);
        if constexpr (Detrend) {
            const auto t = _mm256_sub_pd(_mm256_sub_pd(value, anchor), _mm256_set1_pd(y_part));
            const auto delta = _mm256_and_pd(valid, _mm256_sub_pd(t, _mm256_mul_pd(_mm256_sub_pd(columns, base), slope)));
            _mm256_storeu_pd(targets + u, delta);
            peak_abs = _mm256_max_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), delta), peak_abs);
            columns = _mm256_add_pd(columns, _mm256_set1_pd(4));
        }
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, minimum);
    min_rho = std::min(min_rho, *std::min_element(lanes, lanes + 4));
    _mm256_storeu_pd(lanes, maximum);
    max_rho = std::max(max_rho, *std::max_element(lanes, lanes + 4));
    if constexpr (Detrend) {
        _mm256_storeu_pd(lanes, peak_abs);
        peak = std::max(peak, *std::max_element(lanes, lanes + 4));
    }
    return stop;
}
