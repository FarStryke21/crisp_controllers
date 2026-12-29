// Tests of include/crisp_controllers/utils/damping_design.hpp and of the parts of the law that take its full damping matrix
// (target_twist.hpp, energy_tank.hpp).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include "crisp_controllers/utils/damping_design.hpp"
#include "crisp_controllers/utils/energy_tank.hpp"
#include "crisp_controllers/utils/target_twist.hpp"
#include "mode_ratios.hpp"

namespace dd = crisp_controllers::damping_design;
namespace et = crisp_controllers::energy_tank;
namespace tf = crisp_controllers::task_frame;
namespace tt = crisp_controllers::target_twist;
using dd::Matrix6d;
using dd::Vector6d;

namespace {

Vector6d v6(double a, double b, double c, double d, double e, double f) {
  Vector6d v;
  v << a, b, c, d, e, f;
  return v;
}

// The FR3's operational-space inertia at home in the tool frame (URDF and armature 0.1): its diagonal, and its couplings
// as correlations rounded to two places (pinocchio on fr3_crisp_bringup's URDF, 2026-12-28).
Matrix6d fr3_home() {
  const Vector6d m = v6(12.588, 5.111, 6.59, 0.234, 0.684, 0.096);
  Matrix6d c;
  c << 1.0, 0.02, -0.17, 0.03, -0.85, -0.01,
       0.02, 1.0, -0.02, 0.74, -0.02, -0.3,
       -0.17, -0.02, 1.0, -0.05, 0.43, 0.0,
       0.03, 0.74, -0.05, 1.0, -0.04, -0.26,
       -0.85, -0.02, 0.43, -0.04, 1.0, 0.01,
       -0.01, -0.3, 0.0, -0.26, 0.01, 1.0;
  const Vector6d s = m.cwiseSqrt();
  const Matrix6d lambda = s.asDiagonal() * c * s.asDiagonal();
  return 0.5 * (lambda + lambda.transpose());   // symmetric to the last bit
}

const Vector6d kStiffness = v6(600.0, 600.0, 600.0, 30.0, 30.0, 30.0);

Matrix6d any_inertia(std::mt19937 & gen) {
  std::normal_distribution<double> n(0.0, 1.0);
  Matrix6d A;
  for (int i = 0; i < 36; ++i) {
    A(i) = n(gen);
  }
  const Vector6d scale = v6(3.0, 2.5, 2.0, 0.6, 0.7, 0.3);
  return scale.asDiagonal() * (A * A.transpose() + 0.2 * Matrix6d::Identity()) * scale.asDiagonal();
}

Vector6d any_stiffness(std::mt19937 & gen) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  return v6(50.0 + 850.0 * u(gen), 50.0 + 850.0 * u(gen), 50.0 + 850.0 * u(gen), 1.0 + 59.0 * u(gen),
            1.0 + 59.0 * u(gen), 1.0 + 59.0 * u(gen));
}

// The method's formula, for any symmetric K, through symmetric square roots.
Matrix6d formula(const Matrix6d & lambda, const Matrix6d & K, double zeta) {
  const Eigen::SelfAdjointEigenSolver<Matrix6d> l(lambda);
  const Matrix6d root = l.operatorSqrt(), inverse_root = l.operatorInverseSqrt();
  const Eigen::SelfAdjointEigenSolver<Matrix6d> inner(inverse_root * K * inverse_root);
  return 2.0 * zeta * root * inner.operatorSqrt() * root;
}

Matrix6d rotation6(const Eigen::Matrix3d & R) {
  Matrix6d out = Matrix6d::Zero();
  out.topLeftCorner<3, 3>() = R;
  out.bottomRightCorner<3, 3>() = R;
  return out;
}

const Vector6d kLo = v6(0.1, 0.1, 0.1, 0.001, 0.001, 0.001), kHi = v6(50.0, 50.0, 50.0, 5.0, 5.0, 5.0);

}  // namespace

// The FR3 at home: the per-axis rule leaves its lowest mode at 0.71 of the ratio asked for, the modal one gives every mode
// the ratio.
TEST(DampingDesign, ModalGivesEveryModeTheRatio) {
  const Matrix6d lambda = fr3_home();
  for (const double zeta : {0.7, 1.0}) {
    const auto modal = dd::modal(lambda, kStiffness, zeta);
    ASSERT_TRUE(modal.has_value());
    const auto ratio = modes::ratios(lambda, kStiffness.asDiagonal(), modal->matrix);
    EXPECT_NEAR(ratio.minCoeff(), zeta, 1e-6);
    EXPECT_NEAR(ratio.maxCoeff(), zeta, 1e-6);

    const dd::Damping per_axis = dd::per_axis(kStiffness, lambda.diagonal(), Vector6d::Constant(zeta));
    EXPECT_LT(modes::ratios(lambda, kStiffness.asDiagonal(), per_axis.matrix).minCoeff(), 0.75 * zeta);
  }
  std::mt19937 gen(3);
  for (int n = 0; n < 200; ++n) {
    const Matrix6d lambda_n = any_inertia(gen);
    const Vector6d k = any_stiffness(gen);
    const auto modal = dd::modal(lambda_n, k, 0.8);
    ASSERT_TRUE(modal.has_value());
    const auto ratio = modes::ratios(lambda_n, k.asDiagonal(), modal->matrix);
    EXPECT_NEAR(ratio.minCoeff(), 0.8, 1e-6) << "draw " << n;
    EXPECT_NEAR(ratio.maxCoeff(), 0.8, 1e-6) << "draw " << n;
  }
}

// The frequencies returned are those of the modes: sqrt of the eigenvalues of Lambda^-1 K.
TEST(DampingDesign, ModalFrequenciesAreThoseOfTheUndampedModes) {
  const Matrix6d lambda = fr3_home();
  Vector6d w;
  ASSERT_TRUE(dd::modal(lambda, kStiffness, 1.0, &w).has_value());
  const Eigen::GeneralizedSelfAdjointEigenSolver<Matrix6d> es(Matrix6d(kStiffness.asDiagonal()), lambda);
  EXPECT_LT((w - es.eigenvalues().cwiseSqrt()).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_NEAR(w[0], 4.88, 0.01);   // rad/s, the slow coupled mode of x and ry
}

TEST(DampingDesign, ModalIsTheMethodsFormula) {
  std::mt19937 gen(5);
  for (int n = 0; n < 200; ++n) {
    const Matrix6d lambda = n == 0 ? fr3_home() : any_inertia(gen);
    const Vector6d k = n == 0 ? kStiffness : any_stiffness(gen);
    const Matrix6d D = dd::modal(lambda, k, 1.13)->matrix;
    const Matrix6d want = formula(lambda, k.asDiagonal(), 1.13);
    EXPECT_LT((D - want).cwiseAbs().maxCoeff(), 1e-9 * want.cwiseAbs().maxCoeff()) << "draw " << n;
  }
}

TEST(DampingDesign, ModalIsSymmetricPositiveDefiniteAndFactored) {
  std::mt19937 gen(7);
  for (int n = 0; n < 500; ++n) {
    const Matrix6d lambda = any_inertia(gen);
    const auto modal = dd::modal(lambda, any_stiffness(gen), 1.0);
    ASSERT_TRUE(modal.has_value());
    const Matrix6d & D = modal->matrix;
    const double scale = D.cwiseAbs().maxCoeff();
    EXPECT_LT((D - D.transpose()).cwiseAbs().maxCoeff(), 1e-12 * scale);
    EXPECT_GT(Eigen::SelfAdjointEigenSolver<Matrix6d>(D).eigenvalues().minCoeff(), 0.0);
    EXPECT_LT((modal->factor * modal->factor.transpose() - D).cwiseAbs().maxCoeff(), 1e-12 * scale);
  }
}

// Where Lambda is diagonal the modes are the axes, and the modal rule is the per-axis one.
TEST(DampingDesign, ModalIsThePerAxisRuleWhereTheInertiaIsDiagonal) {
  const Vector6d m = fr3_home().diagonal();
  const Matrix6d D = dd::modal(m.asDiagonal(), kStiffness, 1.0)->matrix;
  const Matrix6d want = dd::per_axis(kStiffness, m, Vector6d::Ones()).matrix;
  EXPECT_LT((D - want).cwiseAbs().maxCoeff(), 1e-12 * want.cwiseAbs().maxCoeff());
}

// The design taken along the task axes is the law frame's turned into them: the task-frame path loses nothing.
TEST(DampingDesign, ModalTurnsWithTheTaskAxes) {
  std::mt19937 gen(9);
  std::normal_distribution<double> n(0.0, 1.0);
  for (int i = 0; i < 100; ++i) {
    const Eigen::Matrix3d R = Eigen::Quaterniond(n(gen), n(gen), n(gen), n(gen)).normalized().toRotationMatrix();
    const Matrix6d Rbar = rotation6(R);
    const Matrix6d lambda_law = any_inertia(gen);
    const Vector6d k = any_stiffness(gen);
    const Matrix6d task = dd::modal(tf::matrix_to_task(R, lambda_law), k, 1.0)->matrix;
    const Matrix6d law = formula(lambda_law, tf::matrix_from_task_diagonal(R, k), 1.0);
    EXPECT_LT((task - Rbar.transpose() * law * Rbar).cwiseAbs().maxCoeff(), 1e-9 * law.cwiseAbs().maxCoeff());
  }
}

// A mode of zero stiffness gets no damping, as an axis of zero stiffness does per axis.
TEST(DampingDesign, AModeWithoutStiffnessIsNotDamped) {
  Vector6d k = kStiffness;
  k[2] = 0.0;
  Vector6d w;
  const Matrix6d D = dd::modal(fr3_home(), k, 1.0, &w)->matrix;
  EXPECT_LT(w[0], 1e-4);   // rad/s: zero to the eigen-solver's rounding
  const Vector6d d = Eigen::SelfAdjointEigenSolver<Matrix6d>(D).eigenvalues();
  EXPECT_LT(std::abs(d[0]), 1e-5 * d[5]);
  EXPECT_GT(d[1], 1e-3 * d[5]);
  EXPECT_FALSE(dd::modal(-fr3_home(), kStiffness, 1.0).has_value());
}

// Within the limits the inertia is untouched; beyond the ceiling an axis is scaled down with its couplings as
// correlations; below the floor it gets the missing mass alone. The result stays positive definite.
TEST(DampingDesign, TheBoundActsOnlyAtTheLimitsAndKeepsTheCouplings) {
  const Matrix6d home = fr3_home();
  const auto inside = dd::bounded_inertia(home, kLo, kHi);
  ASSERT_TRUE(inside.has_value());
  EXPECT_FALSE(inside->bounded);
  EXPECT_TRUE(inside->inertia == home);
  EXPECT_TRUE(inside->mass == home.diagonal());

  // Near a singular posture: a direction mixing x and ry, 1e4 heavier.
  const Vector6d u = v6(0.8, 0.0, 0.0, 0.0, 0.6, 0.0);
  const Matrix6d heavy = home + 1e4 * u * u.transpose();
  const auto near = dd::bounded_inertia(heavy, kLo, kHi);
  ASSERT_TRUE(near.has_value());
  EXPECT_TRUE(near->bounded);
  EXPECT_EQ(near->mass[0], 50.0);
  EXPECT_EQ(near->mass[4], 5.0);
  EXPECT_TRUE(near->inertia.diagonal() == near->mass);
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      const double before = heavy(i, j) / std::sqrt(heavy(i, i) * heavy(j, j));
      const double after = near->inertia(i, j) / std::sqrt(near->inertia(i, i) * near->inertia(j, j));
      EXPECT_NEAR(after, before, 1e-12) << i << " " << j;
    }
  }
  EXPECT_EQ(Eigen::LLT<Matrix6d>(near->inertia).info(), Eigen::Success);

  // A direction no joint can move: its row is zero, and it gets the floor alone.
  Matrix6d lost = home;
  lost.row(3).setZero();
  lost.col(3).setZero();
  const auto floor = dd::bounded_inertia(lost, kLo, kHi);
  ASSERT_TRUE(floor.has_value());
  EXPECT_TRUE(floor->bounded);
  EXPECT_EQ(floor->inertia(3, 3), 0.001);
  EXPECT_EQ(floor->inertia.row(3).cwiseAbs().sum(), 0.001);
  EXPECT_TRUE(dd::modal(floor->inertia, kStiffness, 1.0).has_value());

  Matrix6d bad = home;
  bad(1, 2) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(dd::bounded_inertia(bad, kLo, kHi).has_value());
}

// The guard's step for either design is dt lambda_max(Lambda^-1 D).
TEST(DampingDesign, TheSampledStepIsThatOfLambdaInverseD) {
  const Matrix6d lambda = fr3_home(), lambda_inv = lambda.inverse();
  const double dt = 1.0 / 400.0;
  for (const bool modal : {true, false}) {
    const dd::Damping d = modal ? *dd::modal(lambda, kStiffness, 1.0)
                                : dd::per_axis(kStiffness, lambda.diagonal(), Vector6d::Ones());
    const Eigen::EigenSolver<Matrix6d> es(Matrix6d(lambda_inv * d.matrix), false);
    const double want = dt * es.eigenvalues().real().maxCoeff();
    EXPECT_NEAR(dd::sampled_step(lambda_inv, d.factor, dt), want, 1e-12);
  }
}

// The force bound of the target twist holds with a full damping matrix: no axis pushes harder than the plain law can at
// that velocity, and without a target twist it is the plain law to the last bit.
TEST(DampingDesign, TheTargetTwistsBoundHoldsWithAFullDamping) {
  std::mt19937 gen(11);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> n(0.0, 1.0);
  int reached = 0;
  for (int draw = 0; draw < 5000; ++draw) {
    const Eigen::Matrix3d R = Eigen::Quaterniond(n(gen), n(gen), n(gen), n(gen)).normalized().toRotationMatrix();
    const Vector6d k = any_stiffness(gen);
    const Matrix6d D = dd::modal(any_inertia(gen), k, 1.0)->matrix;
    Vector6d e, v, vd, clip;
    for (int i = 0; i < 6; ++i) {
      e[i] = 0.1 * u(gen);
      v[i] = draw % 2 ? 0.0 : 0.3 * u(gen);
      vd[i] = 0.5 * u(gen);
      clip[i] = 0.0175 + 0.0125 * u(gen);
    }
    const Vector6d clip0 = Vector6d::Constant(0.03);
    const Vector6d w = tf::to_task(R, tt::impedance_wrench(R, e, clip, clip0, k, D, v, vd));
    const Vector6d b = D * tf::to_task(R, v);
    for (int i = 0; i < 6; ++i) {
      const double box = k[i] * clip[i];
      EXPECT_LE(w[i], box - b[i] + std::max(b[i], 0.0) + 1e-9);
      EXPECT_GE(w[i], -box - b[i] + std::min(b[i], 0.0) - 1e-9);
      const double f = w[i] + b[i];   // the drive after the clamp
      reached += std::abs(f - box - std::max(b[i], 0.0)) < 1e-9 || std::abs(f + box - std::min(b[i], 0.0)) < 1e-9;
    }
    const Vector6d with = tt::impedance_wrench(R, e, clip, clip0, k, D, v, Vector6d::Zero());
    const Vector6d plain = tf::impedance_wrench(R, e, true, clip, k, D, v);
    EXPECT_TRUE(with == plain) << "draw " << draw;
  }
  EXPECT_GT(reached, 1000);
}

// The tank is filled by what the full damper dissipates: xd^T D xd at rest, (u - v)^T D (u - v) behind a moving target.
TEST(DampingDesign, TheTanksHeatWithAFullDampingIsItsQuadraticForm) {
  std::mt19937 gen(13);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> n(0.0, 1.0);
  const double dt = 1.0 / 400.0;
  for (int draw = 0; draw < 500; ++draw) {
    const Eigen::Matrix3d R = Eigen::Quaterniond(n(gen), n(gen), n(gen), n(gen)).normalized().toRotationMatrix();
    const Eigen::Matrix3d R_base_law = Eigen::Quaterniond(n(gen), n(gen), n(gen), n(gen)).normalized().toRotationMatrix();
    const Vector6d k = any_stiffness(gen);
    const Matrix6d D = dd::modal(any_inertia(gen), k, 1.0)->matrix;
    Vector6d v, target;
    for (int i = 0; i < 6; ++i) {
      v[i] = 0.1 * u(gen);
      target[i] = draw % 2 ? 0.0 : 0.05 * u(gen);
    }
    // Clips far beyond any force here: the bound does not cut, so the far end is the target's velocity.
    const Vector6d clip = Vector6d::Constant(100.0);
    Vector6d e_task;
    const Vector6d w = tt::impedance_wrench(R, Vector6d::Zero(), clip, clip, k, D, v, target, &e_task);
    const Vector6d u_task = tf::to_task(R, target);
    const et::Damper damper = et::damper(R, R_base_law, w, e_task, k, D, v, u_task, Vector6d::Zero());
    ASSERT_LT((damper.far_end - tf::from_task(R_base_law, tf::from_task(R, u_task))).cwiseAbs().maxCoeff(), 1e-12);
    const Vector6d slip = u_task - tf::to_task(R, v);
    const double power = slip.dot(D * slip);

    et::DampingWork work;
    const Vector6d v_base = tf::from_task(R_base_law, v);
    work.step(v_base, damper, dt);
    EXPECT_NEAR(work.step(v_base, damper, dt), dt * power, 1e-9 * dt * power + 1e-15) << "draw " << draw;
  }
}
