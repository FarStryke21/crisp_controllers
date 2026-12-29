// Tests of include/crisp_controllers/utils/compliance_centre.hpp, the centre of compliance (eq. rcc), and of the energy
// tank's pricing at a centre.
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include "crisp_controllers/utils/compliance_centre.hpp"
#include "crisp_controllers/utils/energy_tank.hpp"

namespace cc = crisp_controllers::compliance_centre;
namespace et = crisp_controllers::energy_tank;
using cc::Matrix6d;
using cc::Vector6d;

namespace {

// The connector of the method's example: the tip 6 cm along the tool's z, soft across and in tilt, firm along.
const Eigen::Vector3d kTip(0.0, 0.0, 0.06);

Matrix6d at_centre_blocks() {
  Vector6d k;
  k << 50.0, 50.0, 500.0, 0.5, 0.5, 0.5;
  return k.asDiagonal();
}

}  // namespace

// K_tool = A^T K_c A is the block form of eq. rcc, and symmetric positive definite.
TEST(ComplianceCentre, TheToolStiffnessIsTheCongruenceOfEquationRcc) {
  std::mt19937 gen(3);
  std::normal_distribution<double> n(0.0, 0.1);
  const Eigen::Vector3d r(n(gen), n(gen), n(gen));
  Matrix6d Kc = Matrix6d::Zero();
  const Eigen::Matrix3d Q = Eigen::Quaterniond(n(gen), n(gen), n(gen), 1.0).normalized().toRotationMatrix();
  Kc.topLeftCorner<3, 3>() = Q * Eigen::Vector3d(50.0, 80.0, 500.0).asDiagonal() * Q.transpose();
  Kc.bottomRightCorner<3, 3>() = Q * Eigen::Vector3d(0.02, 0.5, 5.0).asDiagonal() * Q.transpose();
  const Matrix6d K = cc::stiffness_at_tool(r, Kc);
  const Eigen::Matrix3d Kt = Kc.topLeftCorner<3, 3>(), Kr = Kc.bottomRightCorner<3, 3>(), S = cc::skew(r);
  EXPECT_TRUE((K.topLeftCorner<3, 3>().isApprox(Kt, 1e-12)));
  EXPECT_TRUE((K.topRightCorner<3, 3>().isApprox(-Kt * S, 1e-12)));
  EXPECT_TRUE((K.bottomLeftCorner<3, 3>().isApprox(S * Kt, 1e-12)));
  EXPECT_TRUE((K.bottomRightCorner<3, 3>().isApprox(Kr - S * Kt * S, 1e-12)));
  EXPECT_TRUE(K.isApprox(K.transpose(), 1e-12));
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Matrix6d>(K).eigenvalues().minCoeff(), 0.0);
}

// A lateral force at the tip shifts the tool sideways without a tilt; a moment about the tip tilts it about the tip, which
// stays where it is.
TEST(ComplianceCentre, ALateralForceAtTheTipShiftsAndAMomentAboutItTilts) {
  const Matrix6d K = cc::stiffness_at_tool(kTip, at_centre_blocks());
  Vector6d at_tip = Vector6d::Zero();
  at_tip[0] = 1.0;                                                    // 1 N along x at the tip
  const Vector6d shift = K.lu().solve(cc::wrench_at_tool(kTip, at_tip));
  EXPECT_NEAR(shift[0], 1.0 / 50.0, 1e-12);                           // 20 mm along x
  EXPECT_NEAR(shift.tail<3>().norm(), 0.0, 1e-12);                    // no tilt
  EXPECT_NEAR(shift.segment<2>(1).norm(), 0.0, 1e-12);

  Vector6d moment = Vector6d::Zero();
  moment[4] = 0.01;                                                   // 0.01 N m about y at the tip
  const Vector6d tilt = K.lu().solve(cc::wrench_at_tool(kTip, moment));
  EXPECT_NEAR(tilt[4], 0.01 / 0.5, 1e-12);                            // 0.02 rad about y
  EXPECT_NEAR(cc::at_centre(kTip, tilt).head<3>().norm(), 0.0, 1e-12);  // the tip does not move
  EXPECT_GT(tilt.head<3>().norm(), 1e-4);                             // the tool point swings about the tip

  // At the tool point instead the same force both shifts and tilts the plug.
  const Vector6d at_tool = at_centre_blocks().lu().solve(cc::wrench_at_tool(kTip, at_tip));
  EXPECT_GT(std::abs(at_tool[4]), 0.1);
}

// The method's worked example, to the numbers in the header.
TEST(ComplianceCentre, TheWorkedExample) {
  const Matrix6d K = cc::stiffness_at_tool(kTip, at_centre_blocks());
  EXPECT_NEAR(std::abs(K(0, 4)), 3.0, 1e-12);
  EXPECT_NEAR(K(4, 4), 0.68, 1e-12);
  EXPECT_NEAR(K(0, 0), 50.0, 1e-12);
}

// The centre's maps: A v, A^-1 and A^T agree with the matrix A, and the Jacobian of the centre gives the centre's twist.
TEST(ComplianceCentre, TheMapsAreTheMatrixA) {
  std::mt19937 gen(5);
  std::normal_distribution<double> n(0.0, 1.0);
  const Eigen::Vector3d r(0.01 * n(gen), 0.02 * n(gen), 0.05);
  Vector6d v;
  for (int i = 0; i < 6; ++i) {
    v[i] = n(gen);
  }
  const Matrix6d A = cc::displacement_map(r);
  EXPECT_TRUE(cc::at_centre(r, v).isApprox(A * v, 1e-14));
  EXPECT_TRUE(cc::velocity_at_tool(r, A * v).isApprox(v, 1e-14));
  EXPECT_TRUE(cc::wrench_at_tool(r, v).isApprox(A.transpose() * v, 1e-14));
  Eigen::Matrix<double, 6, 7> J;
  J.setRandom();
  Eigen::Matrix<double, 7, 1> dq;
  dq.setRandom();
  EXPECT_TRUE((cc::jacobian_at_centre(r, J) * dq).isApprox(cc::at_centre(r, Vector6d(J * dq)), 1e-12));
}

// The tank reads the spring at its centre: W is e^T K_tool e / 2 on the full six-component error, and a centre of zero
// is the tank without one.
TEST(ComplianceCentre, TheTankPricesTheCoupledStiffnessOnTheFullError) {
  et::Gains g;
  g.k = at_centre_blocks().diagonal();
  g.clip = Vector6d::Constant(10.0);
  g.centre = kTip;
  Vector6d e;
  e << 0.004, -0.002, 0.003, 0.02, -0.03, 0.01;
  const double w = 0.5 * e.dot(cc::stiffness_at_tool(kTip, at_centre_blocks()) * e);
  EXPECT_NEAR(et::stretch_energy(g, e), w, 1e-15);
  EXPECT_NEAR(et::spring_energy(g, e), w, 1e-15);
  et::Gains plain = g;
  plain.centre.setZero();
  EXPECT_EQ(et::stretch_energy(plain, e), 0.5 * g.k.dot(e.cwiseAbs2()));
}

// A move of the centre that adds spring energy is paid for; held, the centre moves only the part the budget pays for.
TEST(ComplianceCentre, AMoveOfTheCentreIsChargedAndHeldLikeATurn) {
  et::Gains in_force;
  in_force.k = at_centre_blocks().diagonal();
  in_force.clip = Vector6d::Constant(10.0);
  et::Gains requested = in_force;
  requested.centre = kTip;
  Vector6d e = Vector6d::Zero();
  e[4] = 0.2;                                                         // a standing tilt: moving the centre stretches the spring
  const double price = et::stretch_energy(requested, e) - et::stretch_energy(in_force, e);
  ASSERT_GT(price, 0.0);
  const auto whole = et::admit(in_force, requested, e, 2.0 * price, et::Pricing::kFullStretch);
  EXPECT_FALSE(whole.held());
  EXPECT_NEAR(whole.paid, price, 1e-12);
  EXPECT_TRUE(whole.gains.centre == kTip);
  const auto part = et::admit(in_force, requested, e, 0.25 * price, et::Pricing::kFullStretch);
  EXPECT_TRUE(part.held());
  EXPECT_LE(part.paid, 0.25 * price + 1e-12);
  EXPECT_GT(part.gains.centre.z(), 0.0);
  EXPECT_LT(part.gains.centre.z(), kTip.z());
  EXPECT_NEAR(part.gains.centre.head<2>().norm(), 0.0, 1e-15);
}
