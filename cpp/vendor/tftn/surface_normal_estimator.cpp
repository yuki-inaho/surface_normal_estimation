#include "tftn/core/surface_normal_estimator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace tftn {
namespace core {
namespace {

constexpr std::array<std::pair<int, int>, 8> kEightNeighbors{{
    {-1, -1}, {0, -1}, {1, -1}, {-1, 0},
    {1, 0},   {-1, 1}, {0, 1},  {1, 1},
}};

constexpr std::array<std::pair<int, int>, 5> kCrossCandidates{{
    {0, 0}, {0, -1}, {-1, 0}, {1, 0}, {0, 1},
}};

constexpr std::array<std::pair<int, int>, 9> kFullCandidates{{
    {0, 0},  {-1, -1}, {0, -1}, {1, -1}, {-1, 0},
    {1, 0},  {-1, 1},  {0, 1},  {1, 1},
}};

bool IsFinitePositive(double value) {
  return std::isfinite(value) && value > 0.0;
}

bool IsValidDepth(float depth, float minimum_valid_depth) {
  return std::isfinite(depth) && depth > minimum_valid_depth;
}

std::size_t CheckedPixelCount(std::size_t width, std::size_t height) {
  if (height != 0 &&
      width > std::numeric_limits<std::size_t>::max() / height) {
    throw std::invalid_argument("Image dimensions overflow the address space");
  }
  return width * height;
}

void ValidateImageDimensions(ImageView<const float> image) {
  if (image.empty()) {
    throw std::invalid_argument("Depth image must not be empty");
  }
  if (image.width() < 3 || image.height() < 3) {
    throw std::invalid_argument(
        "Depth image must be at least 3x3 pixels for 3F2N");
  }
  const auto maximum_indexable_dimension =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (image.width() > maximum_indexable_dimension ||
      image.height() > maximum_indexable_dimension) {
    throw std::invalid_argument(
        "Depth image dimensions exceed the supported index range");
  }
  (void)CheckedPixelCount(image.width(), image.height());
}

void ValidateViewDimensions(const char* name,
                            std::size_t width,
                            std::size_t height,
                            bool required,
                            bool empty,
                            std::size_t actual_width,
                            std::size_t actual_height) {
  if (empty) {
    if (required) {
      throw std::invalid_argument(std::string(name) + " view is required");
    }
    return;
  }
  if (actual_width != width || actual_height != height) {
    throw std::invalid_argument(std::string(name) +
                                " view dimensions do not match input");
  }
}

Normal3f NormalizeAndOrient(Normal3f normal,
                            NormalOrientation orientation,
                            const CameraIntrinsics& camera,
                            std::size_t x, std::size_t y,
                            float magnitude_epsilon,
                            bool* valid) {
  const double squared_magnitude =
      static_cast<double>(normal.x) * normal.x +
      static_cast<double>(normal.y) * normal.y +
      static_cast<double>(normal.z) * normal.z;

  const double squared_epsilon =
      static_cast<double>(magnitude_epsilon) * magnitude_epsilon;
  if (!std::isfinite(squared_magnitude) ||
      squared_magnitude <= squared_epsilon) {
    *valid = false;
    return {};
  }

  const float inverse_magnitude =
      static_cast<float>(1.0 / std::sqrt(squared_magnitude));
  normal.x *= inverse_magnitude;
  normal.y *= inverse_magnitude;
  normal.z *= inverse_magnitude;

  bool should_flip =
      (orientation == NormalOrientation::kTowardCamera && normal.z > 0.0F) ||
      (orientation == NormalOrientation::kAwayFromCamera && normal.z < 0.0F);
  if (orientation == NormalOrientation::kTowardViewingRay) {
    const double ray_x = (static_cast<double>(x) - camera.cx) / camera.fx;
    const double ray_y = (static_cast<double>(y) - camera.cy) / camera.fy;
    should_flip = normal.x * ray_x + normal.y * ray_y + normal.z > 0.0;
  }
  if (should_flip) {
    normal.x = -normal.x;
    normal.y = -normal.y;
    normal.z = -normal.z;
  }

  *valid = true;
  return normal;
}

float Aggregate(std::array<float, 8>* values,
                std::size_t count,
                AggregationMethod method) {
  if (count == 0) {
    return std::numeric_limits<float>::quiet_NaN();
  }

  if (method == AggregationMethod::kMean) {
    double sum = 0.0;
    for (std::size_t index = 0; index < count; ++index) {
      sum += (*values)[index];
    }
    return static_cast<float>(sum / static_cast<double>(count));
  }

  // At most eight candidates are present. A bounded insertion sort is simple,
  // deterministic, allocation-free, and avoids depending on iterator range
  // analysis for a runtime-sized prefix of std::array.
  for (std::size_t index = 1; index < count; ++index) {
    const float value = (*values)[index];
    std::size_t insertion = index;
    while (insertion > 0 && (*values)[insertion - 1] > value) {
      (*values)[insertion] = (*values)[insertion - 1];
      --insertion;
    }
    (*values)[insertion] = value;
  }
  const std::size_t middle = count / 2;
  if ((count % 2U) != 0U) {
    return (*values)[middle];
  }
  return 0.5F * ((*values)[middle - 1] + (*values)[middle]);
}

Normal3f PointAt(std::size_t x,
                 std::size_t y,
                 float depth,
                 const CameraIntrinsics& camera) {
  return {
      static_cast<float>((static_cast<double>(x) - camera.cx) * depth /
                         camera.fx),
      static_cast<float>((static_cast<double>(y) - camera.cy) * depth /
                         camera.fy),
      depth,
  };
}

bool ComputeGradient(ImageView<const float> depth,
                     std::size_t x,
                     std::size_t y,
                     const CameraIntrinsics& camera,
                     const EstimatorOptions& options,
                     float* nx,
                     float* ny) {
  const auto inverse_depth = [&](std::size_t sample_x,
                                 std::size_t sample_y,
                                 float* result) {
    const float value = depth(sample_y, sample_x);
    if (!IsValidDepth(value, options.minimum_valid_depth)) {
      return false;
    }
    *result = 1.0F / value;
    return std::isfinite(*result);
  };

  if (options.gradient == GradientOperator::kFiniteDifference) {
    float left = 0.0F;
    float right = 0.0F;
    float up = 0.0F;
    float down = 0.0F;
    if (!inverse_depth(x - 1, y, &left) ||
        !inverse_depth(x + 1, y, &right) ||
        !inverse_depth(x, y - 1, &up) ||
        !inverse_depth(x, y + 1, &down)) {
      return false;
    }

    // Sign and scale intentionally match the public 3F2N/3F2N+ source.
    *nx = static_cast<float>(camera.fx) * (left - right);
    *ny = static_cast<float>(camera.fy) * (up - down);
    return std::isfinite(*nx) && std::isfinite(*ny);
  }

  std::array<float, 9> inverse{};
  std::size_t index = 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      if (!inverse_depth(static_cast<std::size_t>(static_cast<int>(x) + dx),
                         static_cast<std::size_t>(static_cast<int>(y) + dy),
                         &inverse[index++])) {
        return false;
      }
    }
  }

  // Subtract opposing samples first so an exactly flat patch has zero gradient.
  const float horizontal = (inverse[0] - inverse[2]) +
      2.0F * (inverse[3] - inverse[5]) + (inverse[6] - inverse[8]);
  const float vertical = (inverse[0] - inverse[6]) +
      2.0F * (inverse[1] - inverse[7]) + (inverse[2] - inverse[8]);
  *nx = static_cast<float>(camera.fx) * horizontal;
  *ny = static_cast<float>(camera.fy) * vertical;
  return std::isfinite(*nx) && std::isfinite(*ny);
}

bool ComputeBaseNormal(ImageView<const float> depth, std::size_t x, std::size_t y,
                       const CameraIntrinsics& camera, const EstimatorOptions& options,
                       Normal3f* normal) {
  const float center_depth = depth(y, x);
  if (!IsValidDepth(center_depth, options.minimum_valid_depth)) {
    return false;
  }

  float nx = 0.0F;
  float ny = 0.0F;
  if (!ComputeGradient(depth, x, y, camera, options, &nx, &ny)) {
    return false;
  }

  const Normal3f center = PointAt(x, y, center_depth, camera);
  std::array<float, 8> nz_candidates{};
  std::size_t candidate_count = 0;

  for (const auto& offset : kEightNeighbors) {
    const auto neighbor_x =
        static_cast<std::size_t>(static_cast<int>(x) + offset.first);
    const auto neighbor_y =
        static_cast<std::size_t>(static_cast<int>(y) + offset.second);
    const float neighbor_depth = depth(neighbor_y, neighbor_x);
    if (!IsValidDepth(neighbor_depth, options.minimum_valid_depth)) {
      continue;
    }

    const float dz = center_depth - neighbor_depth;
    if (std::abs(dz) <= options.depth_difference_epsilon) {
      continue;
    }

    const Normal3f neighbor =
        PointAt(neighbor_x, neighbor_y, neighbor_depth, camera);
    const float dx = center.x - neighbor.x;
    const float dy = center.y - neighbor.y;
    const float nz = -(nx * dx + ny * dy) / dz;
    if (std::isfinite(nz)) {
      nz_candidates[candidate_count++] = nz;
    }
  }

  float nz = 0.0F;
  if (candidate_count == 0) {
    const double tangential_energy =
        static_cast<double>(nx) * nx + static_cast<double>(ny) * ny;
    const double squared_epsilon =
        static_cast<double>(options.normal_magnitude_epsilon) *
        options.normal_magnitude_epsilon;
    if (!std::isfinite(tangential_energy) ||
        tangential_energy > squared_epsilon) {
      return false;
    }
    nz = -1.0F;
  } else {
    nz = Aggregate(&nz_candidates, candidate_count, options.aggregation);
  }

  bool valid = false;
  *normal = NormalizeAndOrient({nx, ny, nz}, options.orientation, camera, x, y,
                               options.normal_magnitude_epsilon, &valid);
  return valid;
}

template <typename Writer>
void ComputeBaseNormals(ImageView<const float> depth, const CameraIntrinsics& camera,
                        const EstimatorOptions& options, const Writer& write) {
  const int height = static_cast<int>(depth.height());
  const auto width = depth.width();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(options.threads) if(options.threads > 1)
#endif
  for (int y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      Normal3f normal{};
      const bool valid = y > 0 && y + 1 < height && x > 0 && x + 1 < width &&
                         ComputeBaseNormal(depth, x, y, camera, options, &normal);
      write(y, x, normal, valid);
    }
  }
}

float DirectionalCurvature(float previous, float center, float next) {
  const float second_derivative =
      std::abs(2.0F * center - previous - next);
  const float central_slope = 0.5F * (previous - next);
  const float backward_slope = previous - center;
  const float forward_slope = center - next;

  const float denominator_base = std::min(
      {1.0F + central_slope * central_slope,
       1.0F + backward_slope * backward_slope,
       1.0F + forward_slope * forward_slope});
  const float denominator = denominator_base * std::sqrt(denominator_base);
  if (!std::isfinite(denominator) || denominator <= 0.0F) {
    return std::numeric_limits<float>::infinity();
  }
  return second_derivative / denominator;
}

void CopyDiagnosticValue(ImageView<float> output,
                         std::size_t y,
                         std::size_t x,
                         float value) {
  if (!output.empty()) {
    output(y, x) = value;
  }
}

void CopyDiagnosticValue(ImageView<std::int8_t> output,
                         std::size_t y,
                         std::size_t x,
                         std::int8_t value) {
  if (!output.empty()) {
    output(y, x) = value;
  }
}

struct CandidateOffsetSpan {
  const std::pair<int, int>* data;
  std::size_t size;
};

CandidateOffsetSpan CandidateOffsets(CandidateNeighborhood neighborhood) {
  if (neighborhood == CandidateNeighborhood::kCross5) {
    return {kCrossCandidates.data(), kCrossCandidates.size()};
  }
  return {kFullCandidates.data(), kFullCandidates.size()};
}

void ValidateRefinementViews(const RefinementContext& context,
                             const RefinementOutput& output) {
  ValidateImageDimensions(context.depth);
  const std::size_t width = context.depth.width();
  const std::size_t height = context.depth.height();

  ValidateViewDimensions("base normal", width, height, true,
                         context.base_normals.empty(),
                         context.base_normals.width(),
                         context.base_normals.height());
  ValidateViewDimensions("base valid mask", width, height, true,
                         context.base_valid_mask.empty(),
                         context.base_valid_mask.width(),
                         context.base_valid_mask.height());
  ValidateViewDimensions("normal", width, height, true, output.normals.empty(),
                         output.normals.width(), output.normals.height());
  ValidateViewDimensions("valid mask", width, height, true,
                         output.valid_mask.empty(), output.valid_mask.width(),
                         output.valid_mask.height());
  ValidateViewDimensions("curvature", width, height, false,
                         output.curvature.empty(), output.curvature.width(),
                         output.curvature.height());
  ValidateViewDimensions("selected dx", width, height, false,
                         output.selected_dx.empty(), output.selected_dx.width(),
                         output.selected_dx.height());
  ValidateViewDimensions("selected dy", width, height, false,
                         output.selected_dy.empty(), output.selected_dy.width(),
                         output.selected_dy.height());
}

void ResetRefinementOutput(const RefinementOutput& output,
                           std::size_t width,
                           std::size_t height) {
  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      output.normals(y, x) = {};
      output.valid_mask(y, x) = 0;
      CopyDiagnosticValue(output.curvature, y, x,
                          std::numeric_limits<float>::quiet_NaN());
      CopyDiagnosticValue(output.selected_dx, y, x, 0);
      CopyDiagnosticValue(output.selected_dy, y, x, 0);
    }
  }
}

/**
 * Copy, for every base-valid pixel, the base normal of the candidate with
 * the smallest score. Candidate sets list the center offset first, so ties
 * keep the center. Pixels whose candidates all lack a finite score keep
 * their own base normal.
 */
void SelectByScoreMap(const RefinementContext& context,
                      const RefinementOutput& output,
                      ImageView<const float> score,
                      CandidateNeighborhood neighborhood,
                      float tie_epsilon, [[maybe_unused]] int threads) {
  const std::size_t width = context.depth.width();
  const std::size_t height = context.depth.height();
  const CandidateOffsetSpan offsets = CandidateOffsets(neighborhood);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
  for (int y = 0; y < static_cast<int>(height); ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      if (context.base_valid_mask(y, x) == 0) {
        continue;
      }

      float best_score = std::numeric_limits<float>::infinity();
      int best_dx = 0;
      int best_dy = 0;
      bool found = false;

      for (std::size_t index = 0; index < offsets.size; ++index) {
        const auto& offset = offsets.data[index];
        const int candidate_x = static_cast<int>(x) + offset.first;
        const int candidate_y = static_cast<int>(y) + offset.second;
        if (candidate_x < 0 || candidate_y < 0 ||
            candidate_x >= static_cast<int>(width) ||
            candidate_y >= static_cast<int>(height)) {
          continue;
        }

        const auto cx = static_cast<std::size_t>(candidate_x);
        const auto cy = static_cast<std::size_t>(candidate_y);
        if (context.base_valid_mask(cy, cx) == 0) {
          continue;
        }

        const float candidate_score = score(cy, cx);
        if (!std::isfinite(candidate_score)) {
          continue;
        }

        if (!found || candidate_score + tie_epsilon < best_score) {
          best_score = candidate_score;
          best_dx = offset.first;
          best_dy = offset.second;
          found = true;
        }
      }

      if (!found) {
        output.normals(y, x) = context.base_normals(y, x);
        output.valid_mask(y, x) = 1;
        continue;
      }

      const auto selected_x =
          static_cast<std::size_t>(static_cast<int>(x) + best_dx);
      const auto selected_y =
          static_cast<std::size_t>(static_cast<int>(y) + best_dy);
      output.normals(y, x) = context.base_normals(selected_y, selected_x);
      output.valid_mask(y, x) = 1;
      CopyDiagnosticValue(output.selected_dx, y, x,
                          static_cast<std::int8_t>(best_dx));
      CopyDiagnosticValue(output.selected_dy, y, x,
                          static_cast<std::int8_t>(best_dy));
    }
  }
}

float NormalDistance(const Normal3f& left, const Normal3f& right) {
  const float dx = left.x - right.x;
  const float dy = left.y - right.y;
  const float dz = left.z - right.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

void ValidateCorrelationOptions(const CorrelationOptions& options) {
  switch (options.metric) {
    case CorrelationMetric::kKendall:
    case CorrelationMetric::kPearson:
    case CorrelationMetric::kKendallOrPearson:
      break;
    default:
      throw std::invalid_argument("Unsupported correlation metric");
  }
  switch (options.candidate_neighborhood) {
    case CandidateNeighborhood::kCross5:
    case CandidateNeighborhood::kFull9:
      break;
    default:
      throw std::invalid_argument("Unsupported correlation neighborhood");
  }
  if (!std::isfinite(options.tie_epsilon) || options.tie_epsilon < 0.0F) {
    throw std::invalid_argument(
        "correlation tie_epsilon must be finite and non-negative");
  }
}

void ValidateCurvatureSelectionOptions(const ThreeF2NPlusOptions& options) {
  switch (options.candidate_neighborhood) {
    case CandidateNeighborhood::kCross5:
    case CandidateNeighborhood::kFull9:
      break;
    default:
      throw std::invalid_argument("Unsupported 3F2N+ candidate neighborhood");
  }
  if (!std::isfinite(options.curvature_tie_epsilon) ||
      options.curvature_tie_epsilon < 0.0F) {
    throw std::invalid_argument(
        "curvature_tie_epsilon must be finite and non-negative");
  }
}

void ValidateDdmOptions(const DdmOptions& options) {
  if (!std::isfinite(options.sigma) || options.sigma < 0.0F) {
    throw std::invalid_argument("DDM sigma must be finite and non-negative");
  }
  if (!std::isfinite(options.lambda) || options.lambda < 0.0F) {
    throw std::invalid_argument("DDM lambda must be finite and non-negative");
  }
  if (options.iterations < 1) {
    throw std::invalid_argument("DDM iterations must be at least 1");
  }
}

}  // namespace

void CameraIntrinsics::validate() const {
  if (!IsFinitePositive(fx) || !IsFinitePositive(fy)) {
    throw std::invalid_argument(
        "Camera focal lengths fx and fy must be finite and positive");
  }
  if (!std::isfinite(cx) || !std::isfinite(cy)) {
    throw std::invalid_argument(
        "Camera principal point cx and cy must be finite");
  }
}

void EstimatorOptions::validate() const {
  switch (mode) {
    case EstimationMode::kThreeF2N:
    case EstimationMode::kThreeF2NPlus:
    case EstimationMode::kThreeF2NPlusCorrelation:
    case EstimationMode::kThreeF2NPlusDdm:
      break;
    default:
      throw std::invalid_argument("Unsupported estimation mode");
  }
  switch (gradient) {
    case GradientOperator::kFiniteDifference:
    case GradientOperator::kSobel3x3:
      break;
    default:
      throw std::invalid_argument("Unsupported gradient operator");
  }
  switch (aggregation) {
    case AggregationMethod::kMean:
    case AggregationMethod::kMedian:
      break;
    default:
      throw std::invalid_argument("Unsupported aggregation method");
  }
  switch (orientation) {
    case NormalOrientation::kUnchanged:
    case NormalOrientation::kTowardCamera:
    case NormalOrientation::kAwayFromCamera:
    case NormalOrientation::kTowardViewingRay:
      break;
    default:
      throw std::invalid_argument("Unsupported normal orientation");
  }
  ValidateCurvatureSelectionOptions(plus);
  ValidateCorrelationOptions(correlation);
  ValidateDdmOptions(ddm);

  if (!std::isfinite(minimum_valid_depth) || minimum_valid_depth < 0.0F) {
    throw std::invalid_argument(
        "minimum_valid_depth must be finite and non-negative");
  }
  if (!std::isfinite(depth_difference_epsilon) ||
      depth_difference_epsilon < 0.0F) {
    throw std::invalid_argument(
        "depth_difference_epsilon must be finite and non-negative");
  }
  if (!std::isfinite(normal_magnitude_epsilon) ||
      normal_magnitude_epsilon <= 0.0F) {
    throw std::invalid_argument(
        "normal_magnitude_epsilon must be finite and positive");
  }
}

MeanCurvatureRefiner::MeanCurvatureRefiner(ThreeF2NPlusOptions options)
    : options_(options) {
  ValidateCurvatureSelectionOptions(options_);
}

void MeanCurvatureRefiner::refine(const RefinementContext& context,
                                  const RefinementOutput& output) const {
  ValidateRefinementViews(context, output);
  const std::size_t width = context.depth.width();
  const std::size_t height = context.depth.height();
  const std::size_t pixel_count = CheckedPixelCount(width, height);
  // At QVGA, parallel curvature scoring costs as much as the short serial pass.
  constexpr std::size_t qvga_pixels = 320 * 240;
  const int score_threads = pixel_count <= qvga_pixels ? 1 : context.options.threads;

  ResetRefinementOutput(output, width, height);

  std::vector<float> curvature(pixel_count,
                               std::numeric_limits<float>::infinity());
  const auto curvature_view = ImageView<float>(curvature.data(), width, height);
  ComputeMeanDepthCurvature(context.depth, context.options.minimum_valid_depth,
                            curvature_view, score_threads);

  if (!output.curvature.empty()) {
    for (std::size_t y = 0; y < height; ++y) {
      for (std::size_t x = 0; x < width; ++x) {
        const float value = curvature_view(y, x);
        if (std::isfinite(value)) {
          output.curvature(y, x) = value;
        }
      }
    }
  }

  SelectByScoreMap(context, output, curvature_view,
                   options_.candidate_neighborhood,
                   options_.curvature_tie_epsilon, score_threads);
}

void ComputeMeanDepthCurvature(ImageView<const float> depth,
                               float minimum_valid_depth,
                               ImageView<float> curvature,
                               [[maybe_unused]] int threads) {
  ValidateImageDimensions(depth);
  const std::size_t width = depth.width();
  const std::size_t height = depth.height();
  ValidateViewDimensions("curvature", width, height, true, curvature.empty(),
                         curvature.width(), curvature.height());

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
  for (int y = 0; y < static_cast<int>(height); ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      curvature(y, x) = std::numeric_limits<float>::infinity();
      if (y == 0 || y + 1 == static_cast<int>(height) || x == 0 || x + 1 == width) {
        continue;
      }
      const float center = depth(y, x);
      const float left = depth(y, x - 1);
      const float right = depth(y, x + 1);
      const float up = depth(y - 1, x);
      const float down = depth(y + 1, x);
      if (!IsValidDepth(center, minimum_valid_depth) ||
          !IsValidDepth(left, minimum_valid_depth) ||
          !IsValidDepth(right, minimum_valid_depth) ||
          !IsValidDepth(up, minimum_valid_depth) ||
          !IsValidDepth(down, minimum_valid_depth)) {
        continue;
      }

      const float horizontal = DirectionalCurvature(left, center, right);
      const float vertical = DirectionalCurvature(up, center, down);
      const float mean_curvature = 0.5F * (horizontal + vertical);
      if (std::isfinite(mean_curvature)) {
        curvature(y, x) = mean_curvature;
      }
    }
  }
}

void ComputeDiscontinuityExtent(ImageView<const float> depth,
                                float minimum_valid_depth,
                                CorrelationMetric metric,
                                ImageView<float> extent,
                                [[maybe_unused]] int threads) {
  ValidateImageDimensions(depth);
  const std::size_t width = depth.width();
  const std::size_t height = depth.height();
  ValidateViewDimensions("extent", width, height, true, extent.empty(),
                         extent.width(), extent.height());

  const bool use_kendall = metric == CorrelationMetric::kKendall ||
                           metric == CorrelationMetric::kKendallOrPearson;
  const bool use_pearson = metric == CorrelationMetric::kPearson ||
                           metric == CorrelationMetric::kKendallOrPearson;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
  for (int y = 0; y < static_cast<int>(height); ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      const float center = depth(y, x);
      if (!IsValidDepth(center, minimum_valid_depth)) {
        extent(y, x) = 1.0F;
        continue;
      }

      std::array<float, 8> neighbors{};
      std::size_t neighbor_count = 0;
      for (const auto& offset : kEightNeighbors) {
        const int neighbor_x = static_cast<int>(x) + offset.first;
        const int neighbor_y = static_cast<int>(y) + offset.second;
        if (neighbor_x < 0 || neighbor_y < 0 ||
            neighbor_x >= static_cast<int>(width) ||
            neighbor_y >= static_cast<int>(height)) {
          continue;
        }
        const float value = depth(static_cast<std::size_t>(neighbor_y),
                                  static_cast<std::size_t>(neighbor_x));
        if (!IsValidDepth(value, minimum_valid_depth)) {
          continue;
        }
        neighbors[neighbor_count++] = value;
      }

      if (neighbor_count == 0) {
        extent(y, x) = 1.0F;
        continue;
      }

      float value = 0.0F;

      if (use_kendall) {
        // Eq. (18): tau = |mu_c - mu_d| / (mu_c + mu_d). Ties carry no
        // evidence, so an all-tied (fronto-parallel) window yields 0.
        // tau is 0 on balanced continuous surfaces and grows toward 1 at
        // one-sided depth extrema, i.e. occlusion boundaries; candidates
        // therefore minimize this extent (selecting the argmax as the
        // paper's prose suggests degrades accuracy below base 3F2N).
        std::size_t farther = 0;
        std::size_t nearer = 0;
        for (std::size_t index = 0; index < neighbor_count; ++index) {
          if (center < neighbors[index]) {
            ++farther;
          } else if (center > neighbors[index]) {
            ++nearer;
          }
        }
        const std::size_t comparable = farther + nearer;
        if (comparable != 0) {
          const auto difference =
              static_cast<double>(farther > nearer ? farther - nearer
                                                   : nearer - farther);
          value = static_cast<float>(difference /
                                     static_cast<double>(comparable));
        }
      }

      if (use_pearson) {
        // Eq. (19) with the eight shared depths paired between psi and
        // psi+ reduces to eps = 1 / sqrt(1 + n/(n+1) * (z_c - m)^2 / s);
        // the extent is 1 - eps.
        float pearson_extent = 0.0F;
        if (neighbor_count < 2) {
          pearson_extent = 1.0F;
        } else {
          double sum = 0.0;
          for (std::size_t index = 0; index < neighbor_count; ++index) {
            sum += neighbors[index];
          }
          const double mean = sum / static_cast<double>(neighbor_count);
          double spread = 0.0;
          for (std::size_t index = 0; index < neighbor_count; ++index) {
            const double deviation = neighbors[index] - mean;
            spread += deviation * deviation;
          }
          const double center_deviation = center - mean;
          if (spread > 0.0) {
            const double count = static_cast<double>(neighbor_count);
            const double epsilon =
                1.0 / std::sqrt(1.0 + count / (count + 1.0) *
                                          center_deviation *
                                          center_deviation / spread);
            pearson_extent = static_cast<float>(1.0 - epsilon);
          } else {
            pearson_extent = center_deviation == 0.0 ? 0.0F : 1.0F;
          }
        }
        value = std::max(value, pearson_extent);
      }

      extent(y, x) = value;
    }
  }
}

CorrelationRefiner::CorrelationRefiner(CorrelationOptions options)
    : options_(options) {
  ValidateCorrelationOptions(options_);
}

void CorrelationRefiner::refine(const RefinementContext& context,
                                const RefinementOutput& output) const {
  ValidateRefinementViews(context, output);
  const std::size_t width = context.depth.width();
  const std::size_t height = context.depth.height();
  const std::size_t pixel_count = CheckedPixelCount(width, height);

  ResetRefinementOutput(output, width, height);

  std::vector<float> extent(pixel_count, 1.0F);
  const auto extent_view = ImageView<float>(extent.data(), width, height);
  ComputeDiscontinuityExtent(context.depth,
                             context.options.minimum_valid_depth,
                             options_.metric, extent_view, context.options.threads);

  if (!output.curvature.empty()) {
    for (std::size_t y = 0; y < height; ++y) {
      for (std::size_t x = 0; x < width; ++x) {
        output.curvature(y, x) = extent_view(y, x);
      }
    }
  }

  SelectByScoreMap(context, output, extent_view,
                   options_.candidate_neighborhood, options_.tie_epsilon, context.options.threads);
}

DdmRefiner::DdmRefiner(ThreeF2NPlusOptions curvature_selection,
                       CorrelationOptions correlation,
                       DdmOptions options)
    : curvature_selection_(curvature_selection),
      correlation_(correlation),
      options_(options) {
  ValidateCurvatureSelectionOptions(curvature_selection_);
  ValidateCorrelationOptions(correlation_);
  ValidateDdmOptions(options_);
}

void DdmRefiner::refine(const RefinementContext& context,
                        const RefinementOutput& output) const {
  ValidateRefinementViews(context, output);
  const std::size_t width = context.depth.width();
  const std::size_t height = context.depth.height();
  const std::size_t pixel_count = CheckedPixelCount(width, height);

  ResetRefinementOutput(output, width, height);

  std::vector<float> curvature(pixel_count,
                               std::numeric_limits<float>::infinity());
  const auto curvature_view = ImageView<float>(curvature.data(), width, height);
  ComputeMeanDepthCurvature(context.depth, context.options.minimum_valid_depth,
                            curvature_view, context.options.threads);

  std::vector<float> extent(pixel_count, 1.0F);
  const auto extent_view = ImageView<float>(extent.data(), width, height);
  ComputeDiscontinuityExtent(context.depth,
                             context.options.minimum_valid_depth,
                             correlation_.metric, extent_view, context.options.threads);

  // Sect. III-A anchor field: the mean-curvature selection of Eq. (17),
  // written into the output views and then refined in place.
  SelectByScoreMap(context, output, curvature_view,
                   curvature_selection_.candidate_neighborhood,
                   curvature_selection_.curvature_tie_epsilon, context.options.threads);

  std::vector<Normal3f> anchor(pixel_count);
  std::vector<Normal3f> current(pixel_count);
  std::vector<Normal3f> next(pixel_count);
  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      anchor[y * width + x] = output.normals(y, x);
      current[y * width + x] = output.normals(y, x);
    }
  }

  const CandidateOffsetSpan offsets =
      CandidateOffsets(correlation_.candidate_neighborhood);

  for (int sweep = 0; sweep < options_.iterations; ++sweep) {
    const bool last_sweep = sweep + 1 == options_.iterations;
    // Each row reads current and writes next. Finish the sweep before swapping.
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(context.options.threads) if(context.options.threads > 1)
#endif
    for (int y = 0; y < static_cast<int>(height); ++y) {
      for (std::size_t x = 0; x < width; ++x) {
        const std::size_t index = y * width + x;
        if (context.base_valid_mask(y, x) == 0) {
          next[index] = current[index];
          continue;
        }

        const Normal3f anchor_normal = anchor[index];
        float center_curvature = curvature_view(y, x);
        if (!std::isfinite(center_curvature)) {
          center_curvature = 0.0F;
        }

        // Edge-term neighbors of Eq. (22): valid 8-neighbors weighted by
        // their continuity 1 - d_p.
        std::array<const Normal3f*, 8> edge_normals{};
        std::array<float, 8> edge_weights{};
        std::size_t edge_count = 0;
        for (const auto& offset : kEightNeighbors) {
          const int neighbor_x = static_cast<int>(x) + offset.first;
          const int neighbor_y = static_cast<int>(y) + offset.second;
          if (neighbor_x < 0 || neighbor_y < 0 ||
              neighbor_x >= static_cast<int>(width) ||
              neighbor_y >= static_cast<int>(height)) {
            continue;
          }
          const auto nx = static_cast<std::size_t>(neighbor_x);
          const auto ny = static_cast<std::size_t>(neighbor_y);
          if (context.base_valid_mask(ny, nx) == 0) {
            continue;
          }
          const float weight = 1.0F - extent_view(ny, nx);
          if (weight <= 0.0F) {
            continue;
          }
          edge_normals[edge_count] = &current[ny * width + nx];
          edge_weights[edge_count] = weight;
          ++edge_count;
        }

        double best_energy = std::numeric_limits<double>::infinity();
        const Normal3f* best_normal = &anchor_normal;
        int best_dx = 0;
        int best_dy = 0;
        bool found = false;

        for (std::size_t candidate = 0; candidate < offsets.size;
             ++candidate) {
          const auto& offset = offsets.data[candidate];
          const int candidate_x = static_cast<int>(x) + offset.first;
          const int candidate_y = static_cast<int>(y) + offset.second;
          if (candidate_x < 0 || candidate_y < 0 ||
              candidate_x >= static_cast<int>(width) ||
              candidate_y >= static_cast<int>(height)) {
            continue;
          }
          const auto cx = static_cast<std::size_t>(candidate_x);
          const auto cy = static_cast<std::size_t>(candidate_y);
          if (context.base_valid_mask(cy, cx) == 0) {
            continue;
          }

          const Normal3f* candidate_normal = &current[cy * width + cx];
          // Eq. (20)-(22): node term sigma*f(q) plus curvature- and
          // continuity-weighted edge term.
          // A common positive scale of both weights must preserve the minimizer.
          double energy = static_cast<double>(options_.sigma) *
                          NormalDistance(anchor_normal, *candidate_normal);
          if (options_.lambda != 0.0F && center_curvature != 0.0F) {
            float edge_cost = 0.0F;
            for (std::size_t edge = 0; edge < edge_count; ++edge) {
              edge_cost += edge_weights[edge] *
                           NormalDistance(*edge_normals[edge],
                                          *candidate_normal);
            }
            energy += static_cast<double>(options_.lambda) * center_curvature * edge_cost;
          }

          if (!found || energy < best_energy) {
            best_energy = energy;
            best_normal = candidate_normal;
            best_dx = offset.first;
            best_dy = offset.second;
            found = true;
          }
        }

        next[index] = *best_normal;
        if (last_sweep) {
          CopyDiagnosticValue(output.curvature, y, x, center_curvature);
          CopyDiagnosticValue(output.selected_dx, y, x,
                              static_cast<std::int8_t>(best_dx));
          CopyDiagnosticValue(output.selected_dy, y, x,
                              static_cast<std::int8_t>(best_dy));
        }
      }
    }
    current.swap(next);
  }

  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      if (context.base_valid_mask(y, x) == 0) {
        continue;
      }
      output.normals(y, x) = current[y * width + x];
    }
  }
}

ImageView<const Normal3f> EstimationResult::normal_view() const {
  if (normals.empty()) {
    return {};
  }
  return ImageView<const Normal3f>(normals.data(), width, height);
}

ImageView<const std::uint8_t> EstimationResult::valid_mask_view() const {
  if (valid_mask.empty()) {
    return {};
  }
  return ImageView<const std::uint8_t>(valid_mask.data(), width, height);
}

ImageView<const float> EstimationResult::curvature_view() const {
  if (curvature.empty()) {
    return {};
  }
  return ImageView<const float>(curvature.data(), width, height);
}

SurfaceNormalEstimator::SurfaceNormalEstimator(CameraIntrinsics camera,
                                               EstimatorOptions options)
    : camera_(camera), options_(options) {
  camera_.validate();
  options_.validate();
  if (options_.mode == EstimationMode::kThreeF2NPlus) {
    refiner_ = std::make_shared<MeanCurvatureRefiner>(options_.plus);
  } else if (options_.mode == EstimationMode::kThreeF2NPlusCorrelation) {
    refiner_ = std::make_shared<CorrelationRefiner>(options_.correlation);
  } else if (options_.mode == EstimationMode::kThreeF2NPlusDdm) {
    refiner_ = std::make_shared<DdmRefiner>(options_.plus,
                                            options_.correlation,
                                            options_.ddm);
  }
}

SurfaceNormalEstimator::SurfaceNormalEstimator(
    CameraIntrinsics camera,
    EstimatorOptions options,
    std::shared_ptr<const INormalRefiner> refiner)
    : camera_(camera), options_(options), refiner_(std::move(refiner)) {
  camera_.validate();
  options_.validate();
}

void SurfaceNormalEstimator::estimate_base_into(ImageView<const float> depth,
                                                const BaseNormalWriter& write) const {
  ValidateImageDimensions(depth);
  ComputeBaseNormals(depth, camera_, options_, write);
}

EstimationResult SurfaceNormalEstimator::estimate(
    ImageView<const float> depth) const {
  ValidateImageDimensions(depth);

  const std::size_t width = depth.width();
  const std::size_t height = depth.height();
  const std::size_t pixel_count = CheckedPixelCount(width, height);

  std::vector<Normal3f> base_normals(pixel_count);
  std::vector<std::uint8_t> base_valid_mask(pixel_count, 0);
  ComputeBaseNormals(depth, camera_, options_,
                     [&](std::size_t y, std::size_t x, Normal3f normal, bool valid) {
                       const auto index = y * width + x;
                       base_normals[index] = normal;
                       base_valid_mask[index] = static_cast<std::uint8_t>(valid);
                     });

  EstimationResult result;
  result.width = width;
  result.height = height;
  if (refiner_ == nullptr) {
    result.normals = std::move(base_normals);
    result.valid_mask = std::move(base_valid_mask);
    return result;
  }

  result.normals.resize(pixel_count);
  result.valid_mask.resize(pixel_count, 0);
  if (options_.collect_diagnostics) {
    result.curvature.resize(pixel_count,
                            std::numeric_limits<float>::quiet_NaN());
    result.selected_dx.resize(pixel_count, 0);
    result.selected_dy.resize(pixel_count, 0);
  }

  RefinementOutput output{
      ImageView<Normal3f>(result.normals.data(), width, height),
      ImageView<std::uint8_t>(result.valid_mask.data(), width, height),
      options_.collect_diagnostics
          ? ImageView<float>(result.curvature.data(), width, height)
          : ImageView<float>(),
      options_.collect_diagnostics
          ? ImageView<std::int8_t>(result.selected_dx.data(), width, height)
          : ImageView<std::int8_t>(),
      options_.collect_diagnostics
          ? ImageView<std::int8_t>(result.selected_dy.data(), width, height)
          : ImageView<std::int8_t>(),
  };

  const RefinementContext context{
      depth,
      ImageView<const Normal3f>(base_normals.data(), width, height),
      ImageView<const std::uint8_t>(base_valid_mask.data(), width, height),
      camera_,
      options_,
  };
  refiner_->refine(context, output);
  return result;
}

}  // namespace core
}  // namespace tftn
