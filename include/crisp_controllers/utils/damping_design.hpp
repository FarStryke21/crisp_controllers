#pragma once

/**
 * @file damping_design.hpp
 * @brief The damping matrix of the Cartesian impedance law from the stiffness and the operational-space inertia, by one of
 * two designs, and the bound on that inertia. Free functions on fixed-size Eigen types, testable without ros2_control.
 *
 * All matrices are along and about the axes the stiffness is read in (the task frame, or the law's own), where the
 * stiffness is K = diag(k). Lambda is the operational-space inertia (J M^-1 J^T)^-1 in those axes.
 *
 * Per axis. d_i = 2 zeta_i sqrt(k_i m_i), m_i = Lambda_ii. This treats the six axes as six separate masses. Lambda is
 * strongly coupled on an arm (the FR3 at home: x with ry -0.85, y with rx +0.74), so the modes of the linearised loop
 * Lambda xdd + D xd + K x = 0 are not the axes, and there the lowest of them has a damping ratio of 0.71 at zeta = 1.
 *
 * Modal. The design that gives every mode of that loop the damping ratio zeta (method, Section "Damping"):
 *     D = 2 zeta Lambda^1/2 (Lambda^-1/2 K Lambda^-1/2)^1/2 Lambda^1/2,
 * computed by double diagonalisation (Albu-Schaffer et al. 2003). With the Cholesky factor Lambda = L L^T and the
 * eigen-decomposition L^-1 K L^-T = V diag(w^2) V^T, the matrix G = L V gives Lambda = G G^T and K = G diag(w^2) G^T.
 * With
 *     D = 2 zeta G diag(w) G^T
 * the loop in the modal coordinates x = G^-T y is y'' + 2 zeta diag(w) y' + diag(w^2) y = 0: one mass-spring-damper
 * per mode, at the frequency w_i and the damping ratio zeta.
 * The result does not depend on the factor chosen, so it is the formula above. It is symmetric by construction, positive
 * definite where K is, and a mode of zero stiffness gets no damping, as an axis of zero stiffness does per axis. Where
 * Lambda is diagonal it is the per-axis rule. The factorisation design D = zeta (Lambda^1/2 K^1/2 + K^1/2 Lambda^1/2)
 * is not used: it gives the ratio zeta only where Lambda and K commute. The Cholesky factor and a symmetric
 * eigen-decomposition are backward stable; no inverse square root of Lambda is formed.
 *
 * Both designs return a factor C with D = C C^T for the sampled-damping guard: dt lambda_max(Lambda^-1 D) =
 * dt lambda_max(C^T Lambda^-1 C), a symmetric eigenvalue problem.
 *
 * The bound on Lambda. Near a singular posture Lambda grows along the lost direction (the damped inverse the controller
 * takes keeps it finite), and along a direction no joint can move it is zero. Each axis's mass m_i = Lambda_ii is held
 * within [lo_i, hi_i], the controller's mass and inertia limits, and the whole matrix with it:
 *     Lambda_b = S Lambda S + diag(f),   S = diag(sqrt(min(m_i, hi_i) / m_i)),   f_i = max(lo_i - m_i, 0).
 * An axis above its ceiling is scaled down, which keeps its couplings as correlations, Lambda_ij / sqrt(Lambda_ii
 * Lambda_jj); an axis below its floor gets the missing mass on its own. Neither can make the matrix indefinite (S <= I,
 * f >= 0), and neither amplifies rounding. Within the limits Lambda_b = Lambda. The diagonal of Lambda_b is
 * clamp(m_i, lo_i, hi_i), the effective mass of the per-axis rule, so the two designs see the same clamped masses.
 */

#include <algorithm>
#include <cmath>
#include <optional>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>

namespace crisp_controllers {
namespace damping_design {

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

/** @brief The operational-space inertia within its limits, and whether a limit acted. */
struct BoundedInertia {
  Matrix6d inertia = Matrix6d::Identity();
  Vector6d mass = Vector6d::Ones();  ///< its diagonal, the clamped masses (kg) and inertias (kg m^2)
  bool bounded = false;
};

/** @brief S Lambda S + diag(f), each diagonal entry within [lo_i, hi_i] (see the file comment); none if not finite. */
inline std::optional<BoundedInertia> bounded_inertia(const Matrix6d & lambda, const Vector6d & lo, const Vector6d & hi) {
  if (!lambda.allFinite()) {
    return std::nullopt;
  }
  BoundedInertia out;
  out.inertia = 0.5 * (lambda + lambda.transpose());
  Vector6d s;
  for (int i = 0; i < 6; ++i) {
    const double m = out.inertia(i, i);
    out.mass[i] = std::clamp(m, lo[i], hi[i]);
    out.bounded = out.bounded || out.mass[i] != m;
    s[i] = m > hi[i] ? std::sqrt(hi[i] / m) : 1.0;
  }
  if (out.bounded) {
    out.inertia = s.asDiagonal() * out.inertia * s.asDiagonal();
    out.inertia.diagonal() = out.mass;
  }
  return out;
}

/** @brief A damping matrix D and a factor C with D = C C^T. */
struct Damping {
  Matrix6d matrix = Matrix6d::Zero();
  Matrix6d factor = Matrix6d::Zero();
};

/** @brief d_i = 2 zeta_i sqrt(k_i m_i); a negative stiffness counts as 0. */
inline Damping per_axis(const Vector6d & k, const Vector6d & mass, const Vector6d & zeta) {
  Vector6d d;
  for (int i = 0; i < 6; ++i) {
    d[i] = 2.0 * zeta[i] * std::sqrt(std::max(k[i], 0.0) * mass[i]);
  }
  Damping out;
  out.matrix = d.asDiagonal();
  out.factor = d.cwiseSqrt().asDiagonal();
  return out;
}

/**
 * @brief D = 2 zeta Lambda^1/2 (Lambda^-1/2 K Lambda^-1/2)^1/2 Lambda^1/2 by double diagonalisation, K = diag(k); a
 * negative stiffness counts as 0. None if Lambda is not positive definite.
 * @param w_out if given, the modal frequencies w_i (rad/s), ascending
 */
inline std::optional<Damping> modal(
  const Matrix6d & lambda, const Vector6d & k, double zeta, Vector6d * w_out = nullptr) {
  const Eigen::LLT<Matrix6d> llt(lambda);
  if (llt.info() != Eigen::Success) {
    return std::nullopt;
  }
  const Matrix6d L = llt.matrixL();
  // B = L^-1 K^1/2, so that L^-1 K L^-T = B B^T is symmetric to the last bit.
  const Matrix6d sqrt_k = k.cwiseMax(0.0).cwiseSqrt().asDiagonal();
  const Matrix6d B = llt.matrixL().solve(sqrt_k);
  const Eigen::SelfAdjointEigenSolver<Matrix6d> es(B * B.transpose());
  if (es.info() != Eigen::Success) {
    return std::nullopt;
  }
  const Vector6d w = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
  const Matrix6d G = L * es.eigenvectors();
  Damping out;
  out.matrix = 2.0 * zeta * G * w.asDiagonal() * G.transpose();
  out.factor = std::sqrt(2.0 * zeta) * G * w.cwiseSqrt().asDiagonal();
  if (w_out != nullptr) {
    *w_out = w;
  }
  return out;
}

/** @brief dt lambda_max(Lambda^-1 D) = dt lambda_max(C^T Lambda^-1 C), the sampled damper's step. */
inline double sampled_step(const Matrix6d & lambda_inv, const Matrix6d & factor, double dt) {
  const Matrix6d A = factor.transpose() * lambda_inv * factor;
  const Eigen::SelfAdjointEigenSolver<Matrix6d> es(A, Eigen::EigenvaluesOnly);
  return dt * es.eigenvalues().maxCoeff();
}

}  // namespace damping_design
}  // namespace crisp_controllers
