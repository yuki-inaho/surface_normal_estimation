// AVX2 is selected at runtime. The wheel's baseline instruction set remains portable.

__attribute__((target("avx2")))
double reduce4(__m256d data) {
    alignas(32) double values[4];
    _mm256_store_pd(values, data);
    return (values[0] + values[1]) + (values[2] + values[3]);
}

__attribute__((target("avx2")))
Moments spherical_moments_avx2(const Points& cloud, std::size_t origin, int width,
                              const Projection& search, double radius2, double) {
    const double cx = cloud.x[origin], cy = cloud.y[origin], cz = cloud.z[origin];
    const auto x0 = _mm256_set1_pd(cx), y0 = _mm256_set1_pd(cy), z0 = _mm256_set1_pd(cz);
    const auto r2 = _mm256_set1_pd(radius2), one = _mm256_set1_pd(1);
    auto count = _mm256_setzero_pd();
    auto x = count, y = count, z = count, xx = count, xy = count, xz = count;
    auto yy = count, yz = count, zz = count;
    Moments tail;
    for (int v = search.rows.first; v < search.rows.stop; ++v) {
        auto cols = search.columns(v);
        // Expand to complete SIMD groups within this row. The exact 3D test still rejects
        // every extra lane, and scalar cleanup is needed only at an unaligned image edge.
        cols.first -= cols.first % 4;
        cols.stop += std::min((4 - cols.stop % 4) % 4, width - cols.stop);
        const auto base = static_cast<std::size_t>(v) * width;
        int u = cols.first;
        for (; u <= cols.stop - 4; u += 4) {
            const auto i = base + u;
            auto dx = _mm256_sub_pd(_mm256_loadu_pd(cloud.x.data() + i), x0);
            auto dy = _mm256_sub_pd(_mm256_loadu_pd(cloud.y.data() + i), y0);
            auto dz = _mm256_sub_pd(_mm256_loadu_pd(cloud.z + i), z0);
            const auto x2 = _mm256_mul_pd(dx, dx);
            const auto y2 = _mm256_mul_pd(dy, dy);
            const auto z2 = _mm256_mul_pd(dz, dz);
            const auto distance = _mm256_add_pd(_mm256_add_pd(x2, y2), z2);
            const auto mask = _mm256_cmp_pd(distance, r2, _CMP_LE_OQ);
            dx = _mm256_and_pd(dx, mask);
            dy = _mm256_and_pd(dy, mask);
            dz = _mm256_and_pd(dz, mask);
            count = _mm256_add_pd(count, _mm256_and_pd(one, mask));
            x = _mm256_add_pd(x, dx);
            y = _mm256_add_pd(y, dy);
            z = _mm256_add_pd(z, dz);
            xx = _mm256_add_pd(xx, _mm256_and_pd(x2, mask));
            yy = _mm256_add_pd(yy, _mm256_and_pd(y2, mask));
            zz = _mm256_add_pd(zz, _mm256_and_pd(z2, mask));
            xy = _mm256_add_pd(xy, _mm256_mul_pd(dx, dy));
            xz = _mm256_add_pd(xz, _mm256_mul_pd(dx, dz));
            yz = _mm256_add_pd(yz, _mm256_mul_pd(dy, dz));
        }
        for (; u < cols.stop; ++u) {
            const auto i = base + u;
            const double dx = cloud.x[i] - cx, dy = cloud.y[i] - cy, dz = cloud.z[i] - cz;
            if (dx * dx + dy * dy + dz * dz <= radius2) {
                tail.add(1, dx, dy, dz);
            }
        }
    }
    const double n = reduce4(count);
    tail.count += static_cast<std::uint64_t>(n);
    tail.w += n;
    tail.x += reduce4(x);
    tail.y += reduce4(y);
    tail.z += reduce4(z);
    tail.xx += reduce4(xx);
    tail.xy += reduce4(xy);
    tail.xz += reduce4(xz);
    tail.yy += reduce4(yy);
    tail.yz += reduce4(yz);
    tail.zz += reduce4(zz);
    return tail;
}
