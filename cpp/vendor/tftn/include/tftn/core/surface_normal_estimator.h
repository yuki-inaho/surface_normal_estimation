#ifndef TFTN_CORE_SURFACE_NORMAL_ESTIMATOR_H_
#define TFTN_CORE_SURFACE_NORMAL_ESTIMATOR_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "tftn/core/image_view.h"

namespace tftn {
namespace core {

struct Normal3f {
  float x = 0.0F;
  float y = 0.0F;
  float z = 0.0F;
};

struct CameraIntrinsics {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;

  void validate() const;
};

enum class EstimationMode {
  kThreeF2N,
  /** Mean-depth-curvature candidate selection (public MATLAB reference). */
  kThreeF2NPlus,
  /** Correlation-coefficient candidate selection, paper Eq. (18)/(19). */
  kThreeF2NPlusCorrelation,
  /** Full discontinuity discrimination module (DDM), paper Eq. (20)-(22). */
  kThreeF2NPlusDdm,
};

enum class GradientOperator {
  kFiniteDifference,
  kSobel3x3,
};

enum class AggregationMethod {
  kMean,
  kMedian,
};

enum class CandidateNeighborhood {
  /** Center plus left, right, up, and down. Matches the public MATLAB code. */
  kCross5,
  /** Center plus all eight neighboring pixels. */
  kFull9,
};

enum class NormalOrientation {
  /** Keep the algebraic sign produced by the estimator. */
  kUnchanged,
  /** Orient valid normals toward the camera (z <= 0). */
  kTowardCamera,
  /** Orient valid normals away from the camera (z >= 0). */
  kAwayFromCamera,
  /** Orient against the viewing ray through each source pixel before refinement. */
  kTowardViewingRay,
};

struct ThreeF2NPlusOptions {
  CandidateNeighborhood candidate_neighborhood =
      CandidateNeighborhood::kCross5;

  /**
   * Keep the center candidate when curvature values are equal within this
   * tolerance. Zero matches the public MATLAB selection; a positive value can
   * reduce spatial jitter on nearly planar regions.
   */
  float curvature_tie_epsilon = 0.0F;
};

/**
 * @brief Correlation coefficient used for discontinuity discrimination.
 *
 * Both coefficients are folded into a per-pixel discontinuity extent in
 * [0, 1] (0 = the pixel is consistent with its 3x3 neighborhood, 1 = the
 * pixel is a one-sided depth extremum / outlier). Kendall follows Eq. (18)
 * of the 3F2N+ paper: tau = |mu_c - mu_d| / (mu_c + mu_d), where mu_c and
 * mu_d count neighbors farther and nearer than the center (ties excluded).
 * Pearson follows Eq. (19); with the shared eight depths paired between
 * psi and psi+ the coefficient reduces to the closed form
 * eps = 1 / sqrt(1 + n/(n+1) * (z_c - mean)^2 / spread), and the extent is
 * 1 - eps.
 */
enum class CorrelationMetric {
  /** Kendall's tau, Eq. (18). Used by the final 3F2N+ (paper Sect. IV-D). */
  kKendall,
  /** Pearson's epsilon, Eq. (19). */
  kPearson,
  /** Per-pixel maximum of both extents, the "tau OR eps" of Eq. (22). */
  kKendallOrPearson,
};

struct CorrelationOptions {
  CorrelationMetric metric = CorrelationMetric::kKendall;

  /** Candidate set P+ of Eq. (18); the paper uses all nine members. */
  CandidateNeighborhood candidate_neighborhood = CandidateNeighborhood::kFull9;

  /** Keep the earlier (center-first) candidate within this tolerance. */
  float tie_epsilon = 0.0F;
};

/**
 * @brief Weights of the CRF energy in Eq. (20).
 *
 * The published paper does not state the values of sigma and lambda_i nor
 * the inference procedure; the DDM refiner minimizes the energy with
 * per-pixel ICM sweeps over the candidate normals of P+ and exposes the
 * weights here so they can be calibrated.
 */
struct DdmOptions {
  /** Node weight sigma of Eq. (20)/(21). */
  float sigma = 1.0F;

  /** Edge weight lambda of Eq. (20)/(22). */
  float lambda = 1.0F;

  /** Number of ICM sweeps minimizing the CRF energy. */
  int iterations = 1;
};

struct EstimatorOptions {
  EstimationMode mode = EstimationMode::kThreeF2NPlus;
  GradientOperator gradient = GradientOperator::kFiniteDifference;
  AggregationMethod aggregation = AggregationMethod::kMedian;
  NormalOrientation orientation = NormalOrientation::kTowardCamera;

  /** A depth value must be finite and greater than this threshold. */
  float minimum_valid_depth = 1.0e-6F;

  /** Neighbor depth differences below this value do not define an nz sample. */
  float depth_difference_epsilon = 0.0F;

  /** Normal magnitudes below this value are treated as degenerate. */
  float normal_magnitude_epsilon = 1.0e-12F;

  /** Collect curvature and selected-neighbor diagnostic maps in the result. */
  bool collect_diagnostics = false;

  /** Worker count for independent base, score-map and refinement rows. */
  int threads = 1;

  ThreeF2NPlusOptions plus;
  CorrelationOptions correlation;
  DdmOptions ddm;

  void validate() const;
};

struct RefinementContext {
  ImageView<const float> depth;
  ImageView<const Normal3f> base_normals;
  ImageView<const std::uint8_t> base_valid_mask;
  CameraIntrinsics camera;
  EstimatorOptions options;
};

struct RefinementOutput {
  ImageView<Normal3f> normals;
  ImageView<std::uint8_t> valid_mask;
  ImageView<float> curvature;
  ImageView<std::int8_t> selected_dx;
  ImageView<std::int8_t> selected_dy;
};

/**
 * @brief Extension point for discontinuity-aware normal refinement.
 *
 * The estimator depends on this abstraction rather than on a concrete DDM.
 * Additional correlation/CRF refiners can therefore be introduced without
 * modifying the 3F2N base estimator.
 */
class INormalRefiner {
 public:
  virtual ~INormalRefiner() = default;
  virtual void refine(const RefinementContext& context,
                      const RefinementOutput& output) const = 0;
};

/**
 * @brief Mean-curvature discontinuity discriminator used by 3F2N+.
 *
 * The implementation follows the reproducible mean-curvature selection path
 * in the authors' public MATLAB demo: horizontal and vertical second-depth
 * derivatives are normalized by local first-derivative terms, then the base
 * normal is copied from the minimum-curvature candidate.
 */
class MeanCurvatureRefiner final : public INormalRefiner {
 public:
  explicit MeanCurvatureRefiner(ThreeF2NPlusOptions options = {});

  void refine(const RefinementContext& context,
              const RefinementOutput& output) const override;

 private:
  ThreeF2NPlusOptions options_;
};

/**
 * @brief Correlation-coefficient discontinuity discriminator.
 *
 * Implements the selection of Eq. (18)/(19): for every pixel the base
 * normal is copied from the member of P+ whose 3x3 neighborhood shows the
 * least discontinuity extent, i.e. the candidate most consistent with its
 * own local surface. This is the "3F2N+ w/ Kendall" / "3F2N+ w/ Pearson"
 * configuration evaluated in Table II of the paper.
 */
class CorrelationRefiner final : public INormalRefiner {
 public:
  explicit CorrelationRefiner(CorrelationOptions options = {});

  void refine(const RefinementContext& context,
              const RefinementOutput& output) const override;

 private:
  CorrelationOptions options_;
};

/**
 * @brief CRF-based discontinuity discrimination module, paper Sect. III-C.
 *
 * Integrates both discrimination strategies as described in Sect. IV-D:
 * the mean-depth-curvature selection of Sect. III-A (Eq. 17) provides the
 * anchor field n_q, then ICM sweeps minimize the CRF energy of Eq. (20),
 * re-labeling every pixel with the candidate normal c from P+ minimizing
 *   sigma * ||n_q - c|| + lambda * k_q * sum_i (1 - d_p_i) * ||n_p_i - c||,
 * where k_q is the mean depth curvature (Sect. III-A) and d_p the
 * correlation-based discontinuity extent (Sect. III-B), so smoothing acts
 * only near discontinuities and never across them (Eq. 21/22). The paper
 * does not publish sigma, lambda, or the inference procedure; they are
 * exposed through DdmOptions. Defaults follow Sect. IV-D: FD filter,
 * median aggregation, mean curvature, Kendall's coefficient.
 */
class DdmRefiner final : public INormalRefiner {
 public:
  explicit DdmRefiner(ThreeF2NPlusOptions curvature_selection = {},
                      CorrelationOptions correlation = {},
                      DdmOptions options = {});

  void refine(const RefinementContext& context,
              const RefinementOutput& output) const override;

 private:
  ThreeF2NPlusOptions curvature_selection_;
  CorrelationOptions correlation_;
  DdmOptions options_;
};

/**
 * @brief Fill the mean depth-curvature map used by 3F2N+ (Sect. III-A).
 *
 * Horizontal and vertical second depth differences are normalized by the
 * minimum first-derivative term, exactly as in the authors' public MATLAB
 * reference. Pixels without a valid 4-neighborhood depth support are set
 * to +infinity.
 */
void ComputeMeanDepthCurvature(ImageView<const float> depth,
                               float minimum_valid_depth,
                               ImageView<float> curvature,
                               int threads = 1);

/**
 * @brief Fill the correlation-based discontinuity extent map (Sect. III-B).
 *
 * Values are in [0, 1]; see CorrelationMetric for the exact definition.
 * Invalid-depth pixels and pixels without valid neighbors are set to 1
 * (maximum discontinuity evidence) so they are never preferred.
 */
void ComputeDiscontinuityExtent(ImageView<const float> depth,
                                float minimum_valid_depth,
                                CorrelationMetric metric,
                                ImageView<float> extent,
                                int threads = 1);

struct EstimationResult {
  std::size_t width = 0;
  std::size_t height = 0;
  std::vector<Normal3f> normals;
  std::vector<std::uint8_t> valid_mask;
  std::vector<float> curvature;
  std::vector<std::int8_t> selected_dx;
  std::vector<std::int8_t> selected_dy;

  [[nodiscard]] ImageView<const Normal3f> normal_view() const;
  [[nodiscard]] ImageView<const std::uint8_t> valid_mask_view() const;
  [[nodiscard]] ImageView<const float> curvature_view() const;
};

class SurfaceNormalEstimator final {
 public:
  explicit SurfaceNormalEstimator(CameraIntrinsics camera,
                                  EstimatorOptions options = {});

  /**
   * @brief Construct an estimator with an application-supplied refiner.
   *
   * A null refiner is valid and yields base 3F2N behavior regardless of mode.
   */
  SurfaceNormalEstimator(CameraIntrinsics camera,
                         EstimatorOptions options,
                         std::shared_ptr<const INormalRefiner> refiner);

  [[nodiscard]] EstimationResult estimate(
      ImageView<const float> depth) const;

  /** Write every base pixel directly to the caller's storage.
   * The writer receives (row, column, normal, valid), by independent rows.
   */
  using BaseNormalWriter = std::function<void(std::size_t, std::size_t, Normal3f, bool)>;
  void estimate_base_into(ImageView<const float> depth, const BaseNormalWriter& write) const;

  [[nodiscard]] const CameraIntrinsics& camera() const noexcept {
    return camera_;
  }

  [[nodiscard]] const EstimatorOptions& options() const noexcept {
    return options_;
  }

 private:
  CameraIntrinsics camera_;
  EstimatorOptions options_;
  std::shared_ptr<const INormalRefiner> refiner_;
};

}  // namespace core
}  // namespace tftn

#endif  // TFTN_CORE_SURFACE_NORMAL_ESTIMATOR_H_
