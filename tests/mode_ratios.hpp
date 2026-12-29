#pragma once
// The damping ratios of the twelve poles of the linearised loop Lambda xdd + D xd + K x = 0, from the eigenvalues of its
// companion matrix [[0, I], [-Lambda^-1 K, -Lambda^-1 D]]: -Re(p) / |p| for each pole p.
#include <complex>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>

namespace modes {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector12d = Eigen::Matrix<double, 12, 1>;

inline Vector12d ratios(const Matrix6d & lambda, const Matrix6d & K, const Matrix6d & D) {
  Eigen::Matrix<double, 12, 12> A = Eigen::Matrix<double, 12, 12>::Zero();
  A.topRightCorner<6, 6>().setIdentity();
  const Eigen::LLT<Matrix6d> llt(lambda);
  A.bottomLeftCorner<6, 6>() = -llt.solve(K);
  A.bottomRightCorner<6, 6>() = -llt.solve(D);
  const Eigen::EigenSolver<Eigen::Matrix<double, 12, 12>> es(A, false);
  Vector12d out;
  for (int i = 0; i < 12; ++i) {
    const std::complex<double> p = es.eigenvalues()[i];
    out[i] = -p.real() / std::abs(p);
  }
  return out;
}

}  // namespace modes
