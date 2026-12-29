// Tests of include/crisp_controllers/utils/energy_tank.hpp: the energy tank that pays for changes of the gains.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include <Eigen/Eigenvalues>

#include "crisp_controllers/utils/energy_tank.hpp"
#include "crisp_controllers/utils/target_twist.hpp"

namespace et = crisp_controllers::energy_tank;
namespace tf = crisp_controllers::task_frame;
namespace tt = crisp_controllers::target_twist;
using et::Vector6d;

namespace {

constexpr double kDt = 1.0 / 400.0;

Eigen::Quaterniond any_rotation(std::mt19937 & gen) {
  std::normal_distribution<double> n(0.0, 1.0);
  return Eigen::Quaterniond(n(gen), n(gen), n(gen), n(gen)).normalized();
}

et::Gains gains(double k_trans, double clip_trans, double k_rot = 30.0, double clip_rot = 0.1) {
  et::Gains g;
  g.k << Eigen::Vector3d::Constant(k_trans), Eigen::Vector3d::Constant(k_rot);
  g.clip << Eigen::Vector3d::Constant(clip_trans), Eigen::Vector3d::Constant(clip_rot);
  return g;
}

et::Gains any_gains(std::mt19937 & gen) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  et::Gains g;
  g.q = any_rotation(gen);
  for (int i = 0; i < 6; ++i) {
    g.k[i] = i < 3 ? 50.0 + 850.0 * u(gen) : 1.0 + 59.0 * u(gen);
    g.clip[i] = i < 3 ? 0.005 + 0.095 * u(gen) : 0.02 + 0.4 * u(gen);
  }
  return g;
}

Vector6d any_error(std::mt19937 & gen, double trans = 0.1, double rot = 0.3) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Vector6d e;
  for (int i = 0; i < 6; ++i) {
    e[i] = (i < 3 ? trans : rot) * u(gen);
  }
  return e;
}

Vector6d x_error(double metres) {
  Vector6d e = Vector6d::Zero();
  e[0] = metres;
  return e;
}

tf::Matrix6d matrix(const et::Gains & g) {
  return tf::matrix_from_task_diagonal(g.q.toRotationMatrix(), g.k);
}

et::EnergyTank tank_at(double level, double ceiling = 0.2) {
  et::EnergyTank t;
  t.reset(level, ceiling);
  return t;
}

void expect_same(const et::Gains & a, const et::Gains & b) {
  EXPECT_TRUE(a.q.coeffs() == b.q.coeffs());
  EXPECT_TRUE(a.k == b.k);
  EXPECT_TRUE(a.clip == b.clip);
}

}  // namespace

// The energy is the work of the clipped spring's force, and e^T K e / 2 on the base-frame matrix within the clip.
TEST(EnergyTank, SpringEnergyIsTheWorkOfTheForceApplied) {
  std::mt19937 gen(1);
  for (int n = 0; n < 200; ++n) {
    et::Gains g = any_gains(gen);
    const Vector6d e = any_error(gen);
    const Eigen::Matrix3d R = g.q.toRotationMatrix();
    double work = 0.0;
    const int steps = 2000;
    for (int i = 0; i < steps; ++i) {
      const Vector6d at = (i + 0.5) / steps * e;
      const Vector6d force = tf::impedance_wrench(R, at, true, g.clip, g.k, tf::Matrix6d::Zero(), Vector6d::Zero());
      work += force.dot(e) / steps;
    }
    EXPECT_NEAR(et::spring_energy(g, e), work, 1e-5 * (1.0 + work));
    g.clip.setConstant(10.0);
    EXPECT_NEAR(et::spring_energy(g, e), 0.5 * e.dot(matrix(g) * e), 1e-12);
  }
}

TEST(EnergyTank, FirstRequestSetsTheGainsWithoutPayment) {
  et::EnergyTank t = tank_at(0.1);
  const et::Gains g = gains(600.0, 0.03);
  const et::Admission a = t.request(g, x_error(0.069));
  expect_same(a.gains, g);
  EXPECT_EQ(t.level(), 0.1);
  EXPECT_FALSE(a.held());
}

TEST(EnergyTank, StiffeningAtZeroErrorPassesAtOnceWithAnEmptyTank) {
  et::EnergyTank t = tank_at(0.0);
  t.request(gains(100.0, 0.01, 2.0, 0.02), Vector6d::Zero());
  const et::Gains stiff = gains(900.0, 0.1, 60.0, 0.5);
  const et::Admission a = t.request(stiff, Vector6d::Zero());
  expect_same(a.gains, stiff);
  EXPECT_EQ(a.paid, 0.0);
  EXPECT_FALSE(a.held());
}

// At a large error with nothing in store the stiffness stays; as heat comes in it rises with it, and it arrives exactly.
TEST(EnergyTank, StiffeningAtALargeErrorHoldsAndCompletesAsTheTankFills) {
  et::EnergyTank t = tank_at(0.0);
  const Vector6d e = x_error(0.03);
  const et::Gains soft = gains(150.0, 0.03), stiff = gains(600.0, 0.03);
  t.request(soft, e);
  et::Admission a = t.request(stiff, e);
  EXPECT_TRUE(a.held());
  EXPECT_NEAR(a.gains.k[0], 150.0, 1e-6);
  EXPECT_EQ(a.paid, 0.0);

  const double needed = et::spring_energy(stiff, e) - et::spring_energy(soft, e);  // 0.2025 J
  double heat = 0.0, last = a.gains.k[0];
  int cycles = 0;
  while (a.held() && cycles < 1000) {
    t.fill(0.001);
    heat += 0.001;
    a = t.request(stiff, e);
    EXPECT_GE(a.gains.k[0], last - 1e-9);
    last = a.gains.k[0];
    EXPECT_NEAR(t.added(), std::min(heat, needed), 1e-9);
    ++cycles;
  }
  expect_same(a.gains, stiff);
  EXPECT_NEAR(heat, needed, 0.0011);
  EXPECT_NEAR(t.added(), needed, 1e-9);
}

// The same rise with the store full: it is paid at once.
TEST(EnergyTank, StiffeningAtALargeErrorIsPaidByAFullTank) {
  const Vector6d e = x_error(0.03);
  const et::Gains soft = gains(150.0, 0.03), stiff = gains(600.0, 0.03);
  const double needed = et::spring_energy(stiff, e) - et::spring_energy(soft, e);  // 0.2025 J
  et::EnergyTank t = tank_at(0.25, 0.25);
  t.request(soft, e);
  const et::Admission a = t.request(stiff, e);
  expect_same(a.gains, stiff);
  EXPECT_FALSE(a.held());
  EXPECT_NEAR(a.paid, needed, 1e-12);
  EXPECT_NEAR(t.level(), 0.25 - needed, 1e-12);
}

TEST(EnergyTank, SofteningAlwaysPassesAndGivesNothingBack) {
  std::mt19937 gen(2);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int n = 0; n < 2000; ++n) {
    et::EnergyTank t = tank_at(0.0);
    const et::Gains old = any_gains(gen);
    et::Gains soft = old;
    for (int i = 0; i < 6; ++i) {
      soft.k[i] *= u(gen);
      soft.clip[i] *= u(gen);
    }
    const Vector6d e = any_error(gen);
    t.request(old, e);
    const et::Admission a = t.request(soft, e);
    expect_same(a.gains, soft);
    EXPECT_EQ(t.level(), 0.0);
  }
}

// An axis that softens is not kept stiff by another that has to wait.
TEST(EnergyTank, AnAxisSoftensWhileAnotherIsHeld) {
  et::EnergyTank t = tank_at(0.0);
  Vector6d e = x_error(0.05);
  e[1] = 0.001;
  t.request(gains(300.0, 0.03), e);
  et::Gains asked = gains(300.0, 0.03);
  asked.k[0] = 900.0;
  asked.k[1] = 60.0;
  const et::Admission a = t.request(asked, e);
  EXPECT_TRUE(a.held());
  EXPECT_NEAR(a.gains.k[1], 60.0, 1e-9);
  EXPECT_LT(a.gains.k[0], 301.0);
}

// A turn of 90 degrees at constant eigenvalues: the 600 N/m axis comes onto the error.
TEST(EnergyTank, AFrameTurnAtConstantEigenvaluesIsCharged) {
  const Vector6d e = x_error(0.02);
  et::Gains across = gains(0.0, 0.03);
  across.k.head<3>() << 100.0, 600.0, 100.0;
  et::Gains along = across;
  along.q = Eigen::Quaterniond(Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitZ()));

  et::EnergyTank rich = tank_at(0.2);
  rich.request(across, e);
  const et::Admission paid = rich.request(along, e);
  EXPECT_NEAR(paid.paid, 0.5 * 500.0 * 0.02 * 0.02, 1e-12);  // 0.1 J
  EXPECT_NEAR(rich.level(), 0.1, 1e-12);
  // Back again: energy leaves the spring, the tank gets none of it.
  EXPECT_FALSE(rich.request(across, e).held());
  EXPECT_NEAR(rich.level(), 0.1, 1e-12);

  et::EnergyTank poor = tank_at(0.03);  // 0.03 J to spend: sin^2(angle) = 0.3
  poor.request(across, e);
  const et::Admission part = poor.request(along, e);
  EXPECT_TRUE(part.held());
  EXPECT_NEAR(part.paid, 0.03, 1e-9);
  EXPECT_NEAR(part.gains.q.angularDistance(across.q), std::asin(std::sqrt(0.3)), 1e-6);
  EXPECT_NEAR(poor.level(), 0.0, 1e-9);
}

// The arbiter's return to nominal at the worst moment recorded: 600 N/m and 30 mm asked for at 69 mm of error.
TEST(EnergyTank, AReturnToNominalAtALargeErrorIsHeldToTheBudget) {
  const Vector6d e = x_error(0.069);
  const et::Gains contact = gains(150.0, 0.01), nominal = gains(600.0, 0.03);
  const double asked = et::spring_energy(nominal, e) - et::spring_energy(contact, e);
  EXPECT_NEAR(asked, 0.876, 0.001);

  et::EnergyTank t = tank_at(0.2);
  t.request(contact, e);
  double added = 0.0;
  for (int n = 0; n < 400; ++n) {  // one second, nothing dissipated
    const et::Admission a = t.request(nominal, e);
    EXPECT_TRUE(a.held());
    added += a.paid;
  }
  EXPECT_NEAR(added, 0.2, 1e-9);
  EXPECT_NEAR(t.level(), 0.0, 1e-9);
}

// Whatever passes lies between the gains in force and those asked for, and is affordable; the matrix stays positive definite.
TEST(EnergyTank, WhatPassesLiesBetweenOldAndNew) {
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> u(0.0, 0.05);
  int held = 0;
  for (int n = 0; n < 20000; ++n) {
    const et::Gains old = any_gains(gen), asked = any_gains(gen);
    const Vector6d e = any_error(gen);
    const double budget = n % 3 == 0 ? 0.0 : u(gen);
    const et::Admission a = et::admit(old, asked, e, budget);
    const double dv = et::spring_energy(a.gains, e) - et::spring_energy(old, e);
    ASSERT_LE(dv, budget + 1e-12);
    ASSERT_NEAR(a.paid, std::max(dv, 0.0), 1e-12);
    for (int i = 0; i < 6; ++i) {
      const double f = a.gains.k[i] * a.gains.clip[i], f0 = old.k[i] * old.clip[i], f1 = asked.k[i] * asked.clip[i];
      ASSERT_GE(a.gains.k[i], std::min(old.k[i], asked.k[i]) - 1e-9);
      ASSERT_LE(a.gains.k[i], std::max(old.k[i], asked.k[i]) + 1e-9);
      ASSERT_GE(a.gains.clip[i], std::min(old.clip[i], asked.clip[i]) - 1e-12);
      ASSERT_LE(a.gains.clip[i], std::max(old.clip[i], asked.clip[i]) + 1e-12);
      ASSERT_GE(f, std::min(f0, f1) - 1e-9);
      ASSERT_LE(f, std::max(f0, f1) + 1e-9);
    }
    // The axes lie on the shortest arc between the two frames.
    ASSERT_NEAR(
      a.gains.q.angularDistance(old.q) + a.gains.q.angularDistance(asked.q), old.q.angularDistance(asked.q), 1e-6);
    const tf::Matrix6d K = matrix(a.gains);
    ASSERT_LT((K - K.transpose()).cwiseAbs().maxCoeff(), 1e-9);
    const double smallest = Eigen::SelfAdjointEigenSolver<tf::Matrix6d>(K).eigenvalues().minCoeff();
    ASSERT_GE(smallest, std::min(old.k.minCoeff(), asked.k.minCoeff()) - 1e-9);
    held += a.held();
  }
  EXPECT_GT(held, 5000);
}

// Of what remains, the largest part passes: a little more of it would cost more than the budget.
TEST(EnergyTank, TheLargestAffordableRisePasses) {
  std::mt19937 gen(4);
  std::uniform_real_distribution<double> u(1.1, 3.0);
  for (int n = 0; n < 2000; ++n) {
    const et::Gains old = any_gains(gen);
    et::Gains asked = old;
    for (int i = 0; i < 6; ++i) {
      asked.k[i] *= u(gen);
    }
    const Vector6d e = any_error(gen);
    const double whole = et::spring_energy(asked, e) - et::spring_energy(old, e);
    const et::Admission a = et::admit(old, asked, e, 0.3 * whole);
    ASSERT_TRUE(a.held());
    ASSERT_NEAR(a.paid, 0.3 * whole, 1e-6 * whole);
  }
}

TEST(EnergyTank, NothingPassesOnAValueThatIsNotFinite) {
  et::EnergyTank t = tank_at(0.2);
  const et::Gains g = gains(300.0, 0.03);
  t.request(g, Vector6d::Zero());
  et::Gains bad = g;
  bad.k[2] = std::numeric_limits<double>::quiet_NaN();
  const et::Admission a = t.request(bad, x_error(0.01));
  expect_same(a.gains, g);
  EXPECT_TRUE(a.held());
  expect_same(t.request(gains(600.0, 0.03), x_error(std::numeric_limits<double>::infinity())).gains, g);
  EXPECT_EQ(t.level(), 0.2);
  t.fill(std::numeric_limits<double>::quiet_NaN());
  EXPECT_EQ(t.level(), 0.2);
}

// The full-stretch pricing: a rise of 600 N/m along x under a 10 cm lead, beyond the 3 cm clip, costs dk (0.1)^2 / 2 = 3 J,
// not the 1.53 J the clipped spring gains; with a 0.1 J budget the rise passes the share that 0.1 J pays at that price.
TEST(EnergyTank, AFullStretchPricesARiseAtTheWholeLead) {
  et::Gains soft = gains(300.0, 0.03), stiff = soft;
  stiff.k[0] = 900.0;
  const Vector6d e = x_error(0.1);
  const double full = 0.5 * 600.0 * 0.1 * 0.1;
  const double clipped = 600.0 * 0.03 * (0.1 - 0.015);
  EXPECT_NEAR(et::spring_energy(stiff, e) - et::spring_energy(soft, e), clipped, 1e-12);

  const et::Admission old_price = et::admit(soft, stiff, e, 10.0);
  EXPECT_NEAR(old_price.paid, clipped, 1e-12);
  const et::Admission whole = et::admit(soft, stiff, e, 10.0, et::Pricing::kFullStretch);
  expect_same(whole.gains, stiff);
  EXPECT_NEAR(whole.paid, full, 1e-12);

  const et::Admission part = et::admit(soft, stiff, e, 0.1, et::Pricing::kFullStretch);
  EXPECT_TRUE(part.held());
  EXPECT_NEAR(part.paid, 0.1, 1e-6);
  EXPECT_NEAR(part.gains.k[0], 300.0 + 0.1 / (0.5 * 0.1 * 0.1), 1e-5);

  et::EnergyTank t;
  t.reset(10.0, 10.0, et::Pricing::kFullStretch);
  t.request(soft, e);
  t.request(stiff, e);
  EXPECT_NEAR(t.added(), full, 1e-12);
  EXPECT_NEAR(t.level(), 10.0 - full, 1e-12);
}

// Within the clip both prices are the clipped spring's; a clip that rises at a fixed stiffness, which e^T K e / 2 does not
// see, still costs what it adds; a fall costs nothing.
TEST(EnergyTank, AFullStretchStillChargesAClipRise) {
  const et::Gains soft = gains(300.0, 0.03), stiff = gains(900.0, 0.03), wide = gains(300.0, 0.06);
  const Vector6d inside = x_error(0.02), beyond = x_error(0.1);
  EXPECT_NEAR(
    et::admit(soft, stiff, inside, 10.0, et::Pricing::kFullStretch).paid, et::admit(soft, stiff, inside, 10.0).paid, 1e-12);
  const double clip_rise = et::spring_energy(wide, beyond) - et::spring_energy(soft, beyond);
  EXPECT_GT(clip_rise, 0.0);
  EXPECT_NEAR(et::admit(soft, wide, beyond, 10.0, et::Pricing::kFullStretch).paid, clip_rise, 1e-12);
  EXPECT_EQ(et::admit(stiff, soft, beyond, 0.0, et::Pricing::kFullStretch).paid, 0.0);
  EXPECT_FALSE(et::admit(stiff, soft, beyond, 0.0, et::Pricing::kFullStretch).held());
}

// Random requests at random errors: the full-stretch price is never below the energy added, and never above the budget.
TEST(EnergyTank, AFullStretchPriceCoversTheEnergyAdded) {
  std::mt19937 gen(9);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int n = 0; n < 2000; ++n) {
    const et::Gains old = any_gains(gen), asked = any_gains(gen);
    const Vector6d e = any_error(gen);
    const double budget = 0.2 * u(gen);
    const et::Admission a = et::admit(old, asked, e, budget, et::Pricing::kFullStretch);
    const double dv = et::spring_energy(a.gains, e) - et::spring_energy(old, e);
    const double dw = et::stretch_energy(a.gains, e) - et::stretch_energy(old, e);
    ASSERT_LE(a.paid, budget + 1e-12);
    ASSERT_GE(a.paid + 1e-12, dv);
    ASSERT_NEAR(a.paid, std::max({dv, dw, 0.0}), 1e-12);
  }
}

namespace {

// A 6-axis mass (diagonal in the base) under the law with its target twist and inertia term, wrench held over each cycle.
// It keeps its own account of the damping element's heat: the work of the held force between the moving far end and the arm.
struct Arm {
  Vector6d mass, x = Vector6d::Zero(), v = Vector6d::Zero();
  double heat = 0.0;

  et::Damper cycle(const et::Gains & g, const Vector6d & clip0, const Vector6d & target, const Vector6d & target_twist,
                   const Vector6d & target_acceleration, const Vector6d & outside, double ratio) {
    const Eigen::Matrix3d R = g.q.toRotationMatrix();
    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    const Vector6d m = tf::matrix_to_task(R, tf::Matrix6d(mass.asDiagonal())).diagonal();
    const tf::Matrix6d d = (2.0 * ratio * g.k.cwiseProduct(m).cwiseSqrt()).asDiagonal();
    Vector6d e_task;
    const Vector6d w = tt::impedance_wrench(
      R, target - x, g.clip, clip0, g.k, d, m, v, target_twist, target_acceleration, &e_task);
    const Vector6d share = tt::clip_share(g.clip, clip0);
    const et::Damper damper = et::damper(
      R, I, w, e_task, g.k, d, v, m.cwiseProduct(share).cwiseProduct(tf::to_task(R, target_acceleration)));
    const Vector6d a = (w + outside).cwiseQuotient(mass);
    heat += damper.force.dot(damper.far_end * kDt - (v * kDt + 0.5 * a * kDt * kDt));
    x += v * kDt + 0.5 * a * kDt * kDt;
    v += a * kDt;
    return damper;
  }
};

}  // namespace

// Without a target twist the damper is the plain one; an arm that moves with its target dissipates nothing in it.
TEST(EnergyTank, TheDamperIsTheLawsOwn) {
  std::mt19937 gen(5);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  int bounded = 0;
  for (int n = 0; n < 5000; ++n) {
    const et::Gains g = any_gains(gen);
    const Eigen::Matrix3d R = g.q.toRotationMatrix(), R_base_law = any_rotation(gen).toRotationMatrix();
    const Vector6d e = any_error(gen), v = any_error(gen, 0.3, 0.5), u_law = any_error(gen, 0.5, 0.5);
    const tf::Matrix6d d = 120.0 * tf::Matrix6d::Identity();
    const Vector6d clip0 = Vector6d::Constant(0.03);
    Vector6d e_task;
    const Vector6d w = tt::impedance_wrench(R, e, g.clip, clip0, g.k, d, v, u_law, &e_task);
    const Vector6d u_task = tt::clip_share(g.clip, clip0).cwiseProduct(tf::to_task(R, u_law));
    const et::Damper D = et::damper(R, R_base_law, w, e_task, g.k, d, v, Vector6d::Zero());
    // Spring and damper make up the whole wrench.
    const Vector6d spring = tf::from_task(R_base_law, tf::from_task(R, g.k.cwiseProduct(e_task)));
    ASSERT_LT((spring + D.force - tf::from_task(R_base_law, w)).cwiseAbs().maxCoeff(), 1e-9);
    // d |u - v|^2, never negative, with the far end between rest and the target's share.
    const Vector6d v_base = tf::from_task(R_base_law, v);
    const double power = D.force.dot(D.far_end - v_base);
    ASSERT_NEAR(power, 120.0 * (D.far_end - v_base).squaredNorm(), 1e-9);
    const Vector6d far = tf::to_task(R, tf::to_task(R_base_law, D.far_end));
    for (int i = 0; i < 6; ++i) {
      ASSERT_GE(far[i] * (u_task[i] > 0.0 ? 1.0 : -1.0), -1e-12);
      ASSERT_LE(std::abs(far[i]), std::abs(u_task[i]) + 1e-12);
      bounded += std::abs(far[i]) < 0.999 * std::abs(u_task[i]);
    }

    const Vector6d plain = tf::impedance_wrench(R, e, true, g.clip, g.k, d, v, &e_task);
    const et::Damper P = et::damper(R, I, plain, e_task, g.k, d, v, Vector6d::Zero());
    ASSERT_LT((P.force + d * v).cwiseAbs().maxCoeff(), 1e-9);
    ASSERT_LT(P.far_end.cwiseAbs().maxCoeff(), 1e-12);

    const Vector6d along = tt::impedance_wrench(
      R, Vector6d::Zero(), Vector6d::Constant(0.03), clip0, g.k, d, v, v, &e_task);
    const et::Damper M = et::damper(R, I, along, e_task, g.k, d, v, Vector6d::Zero());
    ASSERT_LT(M.force.cwiseAbs().maxCoeff(), 1e-9);
  }
  EXPECT_GT(bounded, 1000);
}

// With a full damping matrix the heat is g^T D^-1 g dt of the force g the law applies besides the spring: (u - v)^T D (u - v)
// dt where the bound does not cut, g^T D^-1 g dt where it does, and continuous throughout. With the error beyond the clip
// along x and the arm moving so that (D v)_x < 0, the bound cuts x as soon as (D u)_x = 120 u_x + 80 u_y > 0. A per-axis
// share (the force left over (D u)_x) then flips from 1 to 0 where the coupled terms cancel, at u_x = -0.1 for u_y = 0.15,
// and its heat jumps by 5 mJ in one step of the sweep below; g^T D^-1 g changes in proportion to the step.
TEST(EnergyTank, TheHeatOfAFullDamperIsContinuousInTheForce) {
  tf::Matrix6d D = 120.0 * tf::Matrix6d::Identity();
  D(0, 1) = D(1, 0) = 80.0;
  D(0, 4) = D(4, 0) = -30.0;
  D(1, 3) = D(3, 1) = 20.0;
  ASSERT_GT(Eigen::SelfAdjointEigenSolver<tf::Matrix6d>(D).eigenvalues().minCoeff(), 0.0);
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  const Vector6d k = Vector6d::Constant(600.0), clip = Vector6d::Constant(0.03);
  Vector6d v = Vector6d::Zero(), e = Vector6d::Zero();
  v[1] = -0.05;

  struct Result {
    double heat;
    Vector6d g;
  };
  const auto cycle = [&](const Vector6d & u) {
    Vector6d e_task;
    const Vector6d w = tt::impedance_wrench(I, e, clip, clip, k, D, v, u, &e_task);
    const et::Damper d = et::damper(I, I, w, e_task, k, D, v, Vector6d::Zero());
    const Vector6d g = w - k.cwiseProduct(e_task);
    EXPECT_LT((d.force - g).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((D * (d.far_end - v) - g).cwiseAbs().maxCoeff(), 1e-9);
    et::DampingWork work;
    work.step(v, d, kDt);
    return Result{work.step(v, d, kDt), g};
  };

  e[0] = 0.02;   // within the clip
  Vector6d u = Vector6d::Zero();
  u[2] = 0.03;
  u[5] = -0.1;
  const Result free = cycle(u);
  EXPECT_LT((free.g - D * (u - v)).cwiseAbs().maxCoeff(), 1e-12);   // no cut
  EXPECT_NEAR(free.heat, kDt * (u - v).dot(D * (u - v)), 1e-12);

  e[0] = 0.05;   // beyond the clip: the spring holds k c = 18 N along x, and the bound cuts any further push
  u[0] = 0.5;
  const Result cut = cycle(u);
  EXPECT_GT((cut.g - D * (u - v)).cwiseAbs().maxCoeff(), 1.0);
  EXPECT_NEAR(cut.heat, kDt * cut.g.dot(D.llt().solve(cut.g)), 1e-12);

  const int steps = 2000;
  double last = 0.0, largest_step = 0.0, smallest = 1e9, largest = 0.0;
  for (int i = 0; i <= steps; ++i) {
    Vector6d sweep = Vector6d::Zero();
    sweep[1] = 0.15;
    sweep[0] = -0.1 + 0.02 * (i - steps / 2) / (steps / 2.0);
    const double h = cycle(sweep).heat;
    ASSERT_GE(h, 0.0);
    if (i > 0) {
      largest_step = std::max(largest_step, std::abs(h - last));
    }
    smallest = std::min(smallest, h);
    largest = std::max(largest, h);
    last = h;
  }
  EXPECT_GT(largest - smallest, 0.0);
  EXPECT_LT(largest_step, 10.0 * (largest - smallest) / steps);
}

// The heat credited against the exact work of the held damping force, over random targets, pushes and gains: every
// credit is positive or zero, and the sum never passes the damper's own at any time. It misses little of it.
TEST(EnergyTank, TheHeatCreditedNeverExceedsTheDampers) {
  std::mt19937 gen(6);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (const double gain_a : {0.0, 1.0}) {
    for (int run = 0; run < 40; ++run) {
      Arm arm;
      arm.mass << 5.0 + 5.0 * std::abs(u(gen)), 8.0, 11.0, 0.5, 0.6, 0.1;
      et::DampingWork work;
      et::Gains g = any_gains(gen);
      const Vector6d clip0 = Vector6d::Constant(0.03);
      const Vector6d amplitude = any_error(gen, 0.15, 0.3), push = any_error(gen, 15.0, 1.0);
      const double omega = 3.0 + 2.0 * u(gen);
      double credited = 0.0, before = 0.0;
      for (int n = 0; n < 1600; ++n) {
        if (n % 200 == 0) {
          g = any_gains(gen);
        }
        const double t = n * kDt;
        const Vector6d outside = n % 700 < 200 ? push : Vector6d(Vector6d::Zero());
        before = arm.heat;
        const Vector6d v = arm.v;
        const et::Damper damper = arm.cycle(
          g, clip0, amplitude * std::sin(omega * t), 0.7 * amplitude * omega * std::cos(omega * t),
          -gain_a * amplitude * omega * omega * std::sin(omega * t), outside, 1.0);
        const double credit = work.step(v, damper, kDt);
        ASSERT_GE(credit, 0.0);
        credited += credit;
        ASSERT_LE(credited, before + 1e-9);
      }
      EXPECT_GT(credited, 0.99 * before);
    }
  }
}

// Random requests, targets and pushes on the simulated arm: the level stays in [0, ceiling], what gain changes add never exceeds
// the initial level plus the heat credited, and neither does it exceed the level plus the damper's true heat.
TEST(EnergyTank, GainChangesNeverAddMoreThanTheDampingTookOut) {
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  int held = 0, cycles = 0;
  for (int run = 0; run < 60; ++run) {
    Arm arm;
    arm.mass << 5.0, 8.0, 11.0, 0.5, 0.6, 0.1;
    const double initial = 0.2 * u(gen);
    et::EnergyTank t = tank_at(initial);
    et::DampingWork work;
    et::Gains asked = any_gains(gen), in_force = asked;
    t.request(asked, Vector6d::Zero());
    Vector6d outside = Vector6d::Zero(), target = Vector6d::Zero();
    double added = 0.0;
    for (int n = 0; n < 2000; ++n) {
      if (n % 20 == 0 && u(gen) < 0.5) {
        asked = any_gains(gen);
      }
      if (n % 400 == 0) {
        target = any_error(gen, 0.08, 0.2);
        outside = any_error(gen, 20.0, 2.0);
      }
      const Vector6d e = target - arm.x;
      const et::Admission a = t.request(asked, e);
      added += std::max(et::spring_energy(a.gains, e) - et::spring_energy(in_force, e), 0.0);
      in_force = a.gains;
      held += a.held();
      ++cycles;
      ASSERT_GE(t.level(), 0.0);
      ASSERT_LE(t.level(), 0.2);
      ASSERT_LE(added, initial + t.credited() + 1e-9);
      ASSERT_LE(added, initial + arm.heat + 1e-9);
      ASSERT_NEAR(added, t.added(), 1e-9);
      const Vector6d v = arm.v;
      const et::Damper damper =
        arm.cycle(in_force, Vector6d::Constant(0.03), target, Vector6d::Zero(), Vector6d::Zero(), outside, 1.0);
      t.fill(work.step(v, damper, kDt));
    }
  }
  EXPECT_GT(held, cycles / 20);
}

// Random requests at random errors from a store full at a random ceiling, filled at random: no cycle adds more spring
// energy than the store held before it, so none adds more than the ceiling, and the store pays exactly what was added.
TEST(EnergyTank, NoCycleAddsMoreThanTheStoreHolds) {
  std::mt19937 gen(8);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int run = 0; run < 200; ++run) {
    const double ceiling = 0.2 * u(gen);
    et::EnergyTank t = tank_at(ceiling, ceiling);
    et::Gains in_force = any_gains(gen);
    t.request(in_force, Vector6d::Zero());
    for (int n = 0; n < 100; ++n) {
      const et::Gains asked = any_gains(gen);
      const Vector6d e = any_error(gen);
      const double before = t.level();
      const et::Admission a = t.request(asked, e);
      const double dv = et::spring_energy(a.gains, e) - et::spring_energy(in_force, e);
      ASSERT_LE(dv, before + 1e-12);
      ASSERT_LE(dv, ceiling + 1e-12);
      ASSERT_GE(t.level(), 0.0);
      ASSERT_NEAR(t.level(), before - std::max(dv, 0.0), 1e-12);
      in_force = a.gains;
      t.fill(0.01 * u(gen));
    }
  }
}
