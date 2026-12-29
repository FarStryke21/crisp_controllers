// Tests of include/crisp_controllers/utils/task_frame.hpp: hand-checkable cases, properties, and the numpy
// reference's cases (tests/task_frame_reference.py -> tests/task_frame_reference_cases.hpp).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include <Eigen/Eigenvalues>

#include "crisp_controllers/utils/task_frame.hpp"
#include "task_frame_reference_cases.hpp"

namespace tf = crisp_controllers::task_frame;
using tf::Matrix6d;
using tf::Reference;
using tf::Vector6d;

namespace {

constexpr double kPi = 3.14159265358979323846;

Eigen::Quaterniond about(const Eigen::Vector3d & axis, double angle) {
  return Eigen::Quaterniond(Eigen::AngleAxisd(angle, axis.normalized()));
}

Vector6d v6(double a, double b, double c, double d, double e, double f) {
  Vector6d v;
  v << a, b, c, d, e, f;
  return v;
}

// The plain law of cartesian_controller.cpp: k o clip(e) - d o v on the law's own axes.
Vector6d plain_wrench(const Vector6d & e, bool limit, const Vector6d & clip, const Vector6d & k,
                      const Vector6d & d, const Vector6d & v) {
  Vector6d ec = limit ? Vector6d(e.cwiseMax(-clip).cwiseMin(clip)) : e;
  return k.cwiseProduct(ec) - d.cwiseProduct(v);
}

Eigen::Quaterniond quat_xyzw(const double * q) { return Eigen::Quaterniond(q[3], q[0], q[1], q[2]); }

}  // namespace

// ------------------------------------------------------------------ identity
TEST(TaskFrame, IdentityIsThePlainLawBitForBit) {
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  for (int n = 0; n < 200; ++n) {
    Vector6d e, v, k, d, clip;
    for (int i = 0; i < 6; ++i) {
      e[i] = 0.1 * u(gen);
      v[i] = u(gen);
      k[i] = 500.0 + 400.0 * u(gen);
      d[i] = 50.0 + 40.0 * u(gen);
      clip[i] = 0.05 + 0.04 * u(gen);
    }
    const bool limit = n % 3 != 0;
    const Vector6d w = tf::impedance_wrench(I, e, limit, clip, k, Matrix6d(d.asDiagonal()), v);
    const Vector6d w0 = plain_wrench(e, limit, clip, k, d, v);
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(w[i], w0[i]) << "case " << n << " axis " << i;
    }
  }
  EXPECT_TRUE(tf::is_identity(I));
  // No command and "tool" + identity give exactly the identity, so the controller runs the plain law.
  tf::TaskFrameState s;
  s.step(0.0025, about(Eigen::Vector3d(0.3, -1.0, 0.2), 0.7));
  EXPECT_TRUE(tf::is_identity(tf::task_axes_in_law_frame(s.q, s.ref, true, Eigen::Matrix3d::Identity())));
  s.command(Reference::kTool, Eigen::Quaterniond(-1.0, 0.0, 0.0, 0.0));  // identity with the other sign
  s.step(0.0025, Eigen::Quaterniond::Identity());
  EXPECT_TRUE(tf::is_identity(tf::task_axes_in_law_frame(s.q, s.ref, true, Eigen::Matrix3d::Identity())));
}

// ------------------------------------------------------------------ 90 degrees swaps axes
TEST(TaskFrame, NinetyDegreesAboutToolZSwapsXAndY) {
  const Eigen::Matrix3d R = tf::task_axes_in_law_frame(
    about(Eigen::Vector3d::UnitZ(), kPi / 2), Reference::kTool, true, Eigen::Matrix3d::Identity());
  const Vector6d k = v6(600, 150, 150, 30, 8, 8);
  const Matrix6d K = tf::matrix_from_task_diagonal(R, k);
  // task x = tool y, task y = -tool x: the tool sees (150, 600, 150) and (8, 30, 8)
  const Vector6d expect = v6(150, 600, 150, 8, 30, 8);
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(K(i, i), expect[i], 1e-9);
  }
  EXPECT_NEAR((K - Matrix6d(expect.asDiagonal())).cwiseAbs().maxCoeff(), 0.0, 1e-9);
  // 1 cm along the tool's y: 6 N back along the tool's y
  const Vector6d w = tf::impedance_wrench(R, v6(0, 0.01, 0, 0, 0, 0), true, Vector6d::Constant(0.1), k,
                                          Matrix6d::Zero(), Vector6d::Zero());
  EXPECT_NEAR(w[0], 0.0, 1e-12);
  EXPECT_NEAR(w[1], 6.0, 1e-12);
}

// ------------------------------------------------------------------ the worked example
TEST(TaskFrame, WorkedExampleThirtyDegreeTiltBaseFrame) {
  const double c = std::cos(kPi / 6), s = std::sin(kPi / 6);
  const Eigen::Matrix3d R_bt = about(Eigen::Vector3d::UnitY(), kPi / 6).toRotationMatrix();
  const Eigen::Matrix3d R = tf::task_axes_in_law_frame(
    Eigen::Quaterniond::Identity(), Reference::kBase, true, R_bt);
  // task x (base x) in tool coordinates: (cos 30, 0, sin 30)
  EXPECT_NEAR(R(0, 0), c, 1e-12);
  EXPECT_NEAR(R(1, 0), 0.0, 1e-12);
  EXPECT_NEAR(R(2, 0), s, 1e-12);
  const Vector6d k = v6(600, 150, 150, 30, 30, 30);
  // 1 mm along base x, written in the tool
  const Eigen::Vector3d e_tool = R_bt.transpose() * Eigen::Vector3d(0.001, 0, 0);
  Vector6d e;
  e << e_tool, 0, 0, 0;
  Vector6d e_task;
  const Vector6d w = tf::impedance_wrench(R, e, true, v6(0.03, 0.03, 0.03, 0.1, 0.1, 0.1), k, Matrix6d::Zero(),
                                          Vector6d::Zero(), &e_task);
  EXPECT_NEAR(e_task[0], 0.001, 1e-15);
  EXPECT_NEAR(w[0], 0.6 * c, 1e-12);   // 0.520 N on tool x
  EXPECT_NEAR(w[2], 0.6 * s, 1e-12);   // 0.300 N on tool z
  const Eigen::Vector3d f_base = R_bt * w.head<3>();
  EXPECT_NEAR(f_base[0], 0.6, 1e-12);
  EXPECT_NEAR(f_base[1], 0.0, 1e-12);
  EXPECT_NEAR(f_base[2], 0.0, 1e-12);
  // the stiff direction in the base is base x (horizontal): the base-frame stiffness R_bt K_tool R_bt^T
  const Matrix6d K = tf::matrix_from_task_diagonal(R, k);
  const Eigen::Matrix3d K_base = R_bt * K.topLeftCorner<3, 3>() * R_bt.transpose();
  EXPECT_NEAR(K_base(0, 0), 600.0, 1e-9);
  EXPECT_NEAR(K_base(2, 2), 150.0, 1e-9);
  EXPECT_NEAR(K_base(0, 2), 0.0, 1e-9);
  // without the task frame the stiff direction is tool x = (cos 30, 0, -sin 30) in the base
  EXPECT_NEAR(R_bt(0, 0), c, 1e-12);
  EXPECT_NEAR(R_bt(2, 0), -s, 1e-12);
}

// ------------------------------------------------------------------ the clip along an oblique task axis
TEST(TaskFrame, ClipSaturatesAlongTaskAxisObliqueToTheTool) {
  // task frame 45 deg about tool z: task x = (1, 1, 0)/sqrt2 in the tool; clip 10 mm on task x, 30 mm elsewhere
  const Eigen::Matrix3d R = tf::task_axes_in_law_frame(
    about(Eigen::Vector3d::UnitZ(), kPi / 4), Reference::kTool, true, Eigen::Matrix3d::Identity());
  const Vector6d k = v6(600, 600, 600, 30, 30, 30);
  const Vector6d clip = v6(0.010, 0.030, 0.030, 0.1, 0.1, 0.1);
  const double r = std::sqrt(0.5);
  // 30 mm along task x
  const Vector6d e = v6(0.03 * r, 0.03 * r, 0, 0, 0, 0);
  Vector6d e_task;
  const Vector6d w = tf::impedance_wrench(R, e, true, clip, k, Matrix6d::Zero(), Vector6d::Zero(), &e_task);
  EXPECT_NEAR(e_task[0], 0.010, 1e-15);
  EXPECT_NEAR(w.head<3>().norm(), 6.0, 1e-12);          // 600 N/m x 10 mm, along task x
  EXPECT_NEAR(w[0], 6.0 * r, 1e-12);
  EXPECT_NEAR(w[1], 6.0 * r, 1e-12);
  // the plain law clipping on the tool's axes would give 600 x 21.2 mm = 12.7 N per axis: not the request
  const Vector6d w_tool = plain_wrench(e, true, clip, k, Vector6d::Zero(), Vector6d::Zero());
  EXPECT_GT(std::abs(w_tool[1] - w[1]), 1.0);
  // 30 mm along task y: under its own 30 mm clip, 18 N, untouched by the 10 mm clip of task x
  const Vector6d e_y = v6(-0.03 * r, 0.03 * r, 0, 0, 0, 0);
  const Vector6d w_y = tf::impedance_wrench(R, e_y, true, clip, k, Matrix6d::Zero(), Vector6d::Zero());
  EXPECT_NEAR(w_y.head<3>().norm(), 18.0, 1e-9);
  // a combined error: each task axis saturates on its own
  const Vector6d e_xy = e + e_y * (2.0 / 3.0);
  const Vector6d w_xy = tf::impedance_wrench(R, e_xy, true, clip, k, Matrix6d::Zero(), Vector6d::Zero(), &e_task);
  EXPECT_NEAR(e_task[0], 0.010, 1e-15);
  EXPECT_NEAR(e_task[1], 0.020, 1e-15);
  EXPECT_NEAR(w_xy.head<3>().norm(), std::hypot(6.0, 12.0), 1e-9);
}

// ------------------------------------------------------------------ a base frame stays put while the tool turns
TEST(TaskFrame, BaseReferencedFrameIsInvariantWhileTheToolTurns) {
  const Eigen::Quaterniond q_bt_task = about(Eigen::Vector3d(1, 2, 3), 0.6);
  const Vector6d k = v6(600, 150, 300, 30, 8, 15);
  const Matrix6d K_expected_base = tf::matrix_from_task_diagonal(q_bt_task.toRotationMatrix(), k);
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int n = 0; n < 50; ++n) {
    const Eigen::Quaterniond q_tool = about(Eigen::Vector3d(u(gen), u(gen), u(gen)), 3.0 * u(gen));
    const Eigen::Matrix3d R_bt = q_tool.toRotationMatrix();
    for (bool law_in_tool : {true, false}) {
      const Eigen::Matrix3d R = tf::task_axes_in_law_frame(q_bt_task, Reference::kBase, law_in_tool, R_bt);
      Matrix6d K = tf::matrix_from_task_diagonal(R, k);
      if (law_in_tool) {  // the tool-frame stiffness seen in the base: Rb K Rb^T
        Matrix6d Rb = Matrix6d::Zero();
        Rb.topLeftCorner<3, 3>() = R_bt;
        Rb.bottomRightCorner<3, 3>() = R_bt;
        K = Rb * K * Rb.transpose();
      }
      EXPECT_LT((K - K_expected_base).cwiseAbs().maxCoeff(), 1e-9) << "tool orientation " << n;
    }
    // a tool-referenced frame turns with the hand instead: its base-frame stiffness changes
    const Eigen::Matrix3d R_t = tf::task_axes_in_law_frame(q_bt_task, Reference::kTool, false, R_bt);
    if (q_tool.angularDistance(Eigen::Quaterniond::Identity()) > 0.1) {
      EXPECT_GT((tf::matrix_from_task_diagonal(R_t, k) - K_expected_base).cwiseAbs().maxCoeff(), 1.0);
    }
  }
}

// ------------------------------------------------------------------ the effective K is symmetric positive definite
TEST(TaskFrame, EffectiveStiffnessIsSymmetricPositiveDefiniteWithTheRequestedAxes) {
  std::mt19937 gen(11);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int n = 0; n < 100; ++n) {
    const Eigen::Matrix3d R = about(Eigen::Vector3d(u(gen), u(gen), u(gen)), 3.0 * u(gen)).toRotationMatrix();
    const Vector6d k = v6(375 + 225 * u(gen), 375 + 225 * u(gen), 375 + 225 * u(gen), 19 + 11 * u(gen),
                          19 + 11 * u(gen), 19 + 11 * u(gen));
    const Matrix6d K = tf::matrix_from_task_diagonal(R, k);
    EXPECT_LT((K - K.transpose()).cwiseAbs().maxCoeff(), 1e-10);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(K.topLeftCorner<3, 3>());
    Eigen::Vector3d ev = es.eigenvalues();
    Eigen::Vector3d kk = k.head<3>();
    std::sort(kk.data(), kk.data() + 3);
    EXPECT_LT((ev - kk).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_GT(ev.minCoeff(), 0.0);
    // each task axis is an eigenvector with its own value
    for (int i = 0; i < 3; ++i) {
      EXPECT_LT((K.topLeftCorner<3, 3>() * R.col(i) - k[i] * R.col(i)).norm(), 1e-9);
      EXPECT_LT((K.bottomRightCorner<3, 3>() * R.col(i) - k[3 + i] * R.col(i)).norm(), 1e-9);
    }
    const Eigen::Matrix3d coupling = K.topRightCorner<3, 3>();  // no translation-rotation coupling
    EXPECT_LT(coupling.cwiseAbs().maxCoeff(), 1e-12);
  }
}

// ------------------------------------------------------------------ the damping term is passive
TEST(TaskFrame, DampingTermIsPassive) {
  std::mt19937 gen(5);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int n = 0; n < 200; ++n) {
    const Eigen::Matrix3d R = about(Eigen::Vector3d(u(gen), u(gen), u(gen)), 3.0 * u(gen)).toRotationMatrix();
    Vector6d d, v;
    for (int i = 0; i < 6; ++i) {
      d[i] = 60.0 * (1.0 + u(gen));  // >= 0
      v[i] = u(gen);
    }
    const Vector6d w = tf::impedance_wrench(R, Vector6d::Zero(), true, Vector6d::Constant(0.03), Vector6d::Zero(),
                                            Matrix6d(d.asDiagonal()), v);
    EXPECT_LE(v.dot(w), 1e-12) << "damping must not inject power";
    // and it equals -Rbar diag(d) Rbar^T v
    EXPECT_LT((w + tf::matrix_from_task_diagonal(R, d) * v).cwiseAbs().maxCoeff(), 1e-10);
  }
}

// ------------------------------------------------------------------ the damping's effective mass along the task axes
TEST(TaskFrame, EffectiveMassAlongTheTaskAxes) {
  Matrix6d Lam = Matrix6d::Zero();
  Lam.diagonal() = v6(4.0, 10.0, 2.0, 0.2, 0.5, 0.1);
  const Eigen::Matrix3d R90 = about(Eigen::Vector3d::UnitZ(), kPi / 2).toRotationMatrix();
  const Vector6d m90 = tf::matrix_to_task(R90, Lam).diagonal();
  EXPECT_NEAR(m90[0], 10.0, 1e-12);
  EXPECT_NEAR(m90[1], 4.0, 1e-12);
  EXPECT_NEAR(m90[3], 0.5, 1e-12);
  EXPECT_NEAR(m90[4], 0.2, 1e-12);
  const Eigen::Matrix3d R45 = about(Eigen::Vector3d::UnitZ(), kPi / 4).toRotationMatrix();
  const Vector6d m45 = tf::matrix_to_task(R45, Lam).diagonal();
  EXPECT_NEAR(m45[0], 7.0, 1e-12);
  EXPECT_NEAR(m45[1], 7.0, 1e-12);
  EXPECT_NEAR(m45[2], 2.0, 1e-12);
}

// ------------------------------------------------------------------ slew, references, validation
TEST(TaskFrame, SlewIsBoundedArrivesExactlyAndTakesTheShortArc) {
  const Eigen::Quaterniond target = about(Eigen::Vector3d::UnitZ(), kPi / 2);
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  const double step = 1.0 / 400.0;  // 1 rad/s at 400 Hz
  int n = 0;
  double prev = q.angularDistance(target);
  while (!(q.coeffs() == target.coeffs()) && n < 10000) {
    const Eigen::Quaterniond next = tf::slew_toward(q, target, step);
    EXPECT_LE(q.angularDistance(next), step + 1e-12);
    const double left = next.angularDistance(target);
    EXPECT_LT(left, prev + 1e-12);
    prev = left;
    q = next;
    ++n;
  }
  EXPECT_EQ(n, static_cast<int>(std::ceil((kPi / 2) / step)));  // 629 cycles, 1.57 s
  // the target with the other sign: the same short arc
  Eigen::Quaterniond neg(-target.w(), -target.x(), -target.y(), -target.z());
  const Eigen::Quaterniond a = tf::slew_toward(Eigen::Quaterniond::Identity(), neg, 0.1);
  EXPECT_NEAR(Eigen::Quaterniond::Identity().angularDistance(a), 0.1, 1e-12);
  EXPECT_NEAR(a.angularDistance(target), kPi / 2 - 0.1, 1e-12);
  // zero rate: no motion
  EXPECT_EQ(tf::slew_toward(Eigen::Quaterniond::Identity(), target, 0.0).coeffs(),
            Eigen::Quaterniond::Identity().coeffs());
}

TEST(TaskFrame, ChangingTheReferenceIsContinuous) {
  const Eigen::Quaterniond q_bt = about(Eigen::Vector3d(0.2, 1.0, -0.4), 0.9);
  const Eigen::Matrix3d R_bt = q_bt.toRotationMatrix();
  tf::TaskFrameState s;
  s.command(Reference::kTool, about(Eigen::Vector3d::UnitX(), 0.5));
  for (int i = 0; i < 400; ++i) {
    s.step(0.0025, q_bt);
  }
  const Eigen::Matrix3d before = tf::task_axes_in_law_frame(s.q, s.ref, true, R_bt);
  // a base command: the frame in use is re-expressed in the base first (same frame), then turns at the rate
  s.command(Reference::kBase, Eigen::Quaterniond::Identity());
  s.step(0.0, q_bt);
  EXPECT_EQ(s.ref, Reference::kBase);
  const Eigen::Matrix3d after = tf::task_axes_in_law_frame(s.q, s.ref, true, R_bt);
  EXPECT_LT((after - before).cwiseAbs().maxCoeff(), 1e-12);
  s.step(0.0025, q_bt);
  const Eigen::Matrix3d next = tf::task_axes_in_law_frame(s.q, s.ref, true, R_bt);
  EXPECT_NEAR(Eigen::Quaterniond(after).angularDistance(Eigen::Quaterniond(next)), 0.0025, 1e-9);
}

TEST(TaskFrame, InvalidInputIsRefused) {
  Eigen::Quaterniond q = about(Eigen::Vector3d::UnitY(), 0.3);
  const Eigen::Quaterniond kept = q;
  EXPECT_FALSE(tf::normalise_quaternion(std::nan(""), 0, 0, 1, q));
  EXPECT_FALSE(tf::normalise_quaternion(0, std::numeric_limits<double>::infinity(), 0, 1, q));
  EXPECT_FALSE(tf::normalise_quaternion(0, 0, 0, 0, q));
  EXPECT_FALSE(tf::normalise_quaternion(1e-9, 0, 0, 1e-9, q));
  EXPECT_EQ(q.coeffs(), kept.coeffs());
  ASSERT_TRUE(tf::normalise_quaternion(0, 0, 0, 2.0, q));
  EXPECT_EQ(q.coeffs(), Eigen::Quaterniond::Identity().coeffs());
  ASSERT_TRUE(tf::normalise_quaternion(0, 0, 3.0, 4.0, q));
  EXPECT_NEAR(q.norm(), 1.0, 1e-15);
  Reference r = Reference::kTool;
  EXPECT_TRUE(tf::parse_reference("base", r));
  EXPECT_EQ(r, Reference::kBase);
  EXPECT_TRUE(tf::parse_reference("tool", r));
  EXPECT_EQ(r, Reference::kTool);
  EXPECT_FALSE(tf::parse_reference("world", r));
  EXPECT_FALSE(tf::parse_reference("", r));
  EXPECT_FALSE(tf::parse_reference("fr3_link0", r));
  EXPECT_EQ(r, Reference::kTool);
}

// ------------------------------------------------------------------ force step under a frame step
TEST(TaskFrame, ForceStepUnderAFrameTurnIsBoundedBySpanTimesSine) {
  std::mt19937 gen(13);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const Vector6d k = v6(600, 150, 150, 30, 8, 8);
  for (int n = 0; n < 200; ++n) {
    const Eigen::Matrix3d R0 = about(Eigen::Vector3d(u(gen), u(gen), u(gen)), 3.0 * u(gen)).toRotationMatrix();
    const double theta = 0.8 * std::abs(u(gen));
    const Eigen::Matrix3d Rd = about(Eigen::Vector3d(u(gen), u(gen), u(gen)), theta).toRotationMatrix();
    const Eigen::Matrix3d R1 = Rd * R0;
    const Vector6d e = v6(0.02 * u(gen), 0.02 * u(gen), 0.02 * u(gen), 0, 0, 0);
    const Vector6d w0 = tf::impedance_wrench(R0, e, false, Vector6d::Zero(), k, Matrix6d::Zero(), Vector6d::Zero());
    const Vector6d w1 = tf::impedance_wrench(R1, e, false, Vector6d::Zero(), k, Matrix6d::Zero(), Vector6d::Zero());
    EXPECT_LE((w1 - w0).head<3>().norm(), (600.0 - 150.0) * std::sin(theta) * e.head<3>().norm() + 1e-12);
  }
  // the bound is reached: 4 N held on a 150 N/m axis, the frame turned 45 deg toward the 600 N/m axis in its plane
  const Vector6d e = v6(0, 4.0 / 150.0, 0, 0, 0, 0);
  const Eigen::Matrix3d R1 = about(Eigen::Vector3d::UnitZ(), kPi / 4).toRotationMatrix();
  const Vector6d w0 = tf::impedance_wrench(Eigen::Matrix3d::Identity(), e, false, Vector6d::Zero(), k,
                                           Matrix6d::Zero(), Vector6d::Zero());
  const Vector6d w1 = tf::impedance_wrench(R1, e, false, Vector6d::Zero(), k, Matrix6d::Zero(), Vector6d::Zero());
  EXPECT_NEAR(w0[1], 4.0, 1e-12);
  EXPECT_NEAR((w1 - w0).head<3>().norm(), 450.0 * std::sin(kPi / 4) * (4.0 / 150.0), 1e-9);  // 8.49 N
}

// ------------------------------------------------------------------ the numpy reference's cases
TEST(TaskFrame, MatchesTheNumpyReference) {
  int n = 0;
  for (const auto & c : task_frame_reference::kLawCases) {
    const Eigen::Matrix3d R_bt = quat_xyzw(c.q_base_tool).normalized().toRotationMatrix();
    const Eigen::Matrix3d R = tf::task_axes_in_law_frame(
      quat_xyzw(c.q_xyzw), c.ref_base ? Reference::kBase : Reference::kTool, c.law_in_tool, R_bt);
    const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> R_ref(c.R);
    EXPECT_LT((R - Eigen::Matrix3d(R_ref)).cwiseAbs().maxCoeff(), 1e-12) << "case " << n;
    Vector6d e_task;
    const Vector6d w = tf::impedance_wrench(
      R, Eigen::Map<const Vector6d>(c.error), c.limit_error, Eigen::Map<const Vector6d>(c.clip),
      Eigen::Map<const Vector6d>(c.k), Matrix6d(Eigen::Map<const Vector6d>(c.d).asDiagonal()),
      Eigen::Map<const Vector6d>(c.twist), &e_task);
    EXPECT_LT((w - Eigen::Map<const Vector6d>(c.wrench)).cwiseAbs().maxCoeff(), 1e-9) << "case " << n;
    EXPECT_LT((e_task - Eigen::Map<const Vector6d>(c.error_task)).cwiseAbs().maxCoeff(), 1e-14) << "case " << n;
    const Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> Lam(c.lambda);
    const Vector6d m = tf::matrix_to_task(R, Matrix6d(Lam)).diagonal();
    EXPECT_LT((m - Eigen::Map<const Vector6d>(c.mass_task)).cwiseAbs().maxCoeff(), 1e-11) << "case " << n;
    ++n;
  }
  EXPECT_EQ(n, 40);
  int s = 0;
  for (const auto & c : task_frame_reference::kSlewCases) {
    const Eigen::Quaterniond out = tf::slew_toward(
      quat_xyzw(c.q_state).normalized(), quat_xyzw(c.q_target).normalized(), c.max_angle);
    const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> R_ref(c.R);
    EXPECT_LT((out.toRotationMatrix() - Eigen::Matrix3d(R_ref)).cwiseAbs().maxCoeff(), 1e-9) << "slew case " << s;
    ++s;
  }
  EXPECT_EQ(s, 20);
}

int main(int argc, char ** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
