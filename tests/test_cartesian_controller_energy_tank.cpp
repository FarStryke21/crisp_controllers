// The energy tank inside the CartesianController (energy_tank.*), on the arm of controller_bench.hpp.
#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "controller_bench.hpp"

namespace et = crisp_controllers::energy_tank;
using bench::Bench;
using bench::Vector7d;
using et::Vector6d;
using Matrix6d = crisp_controllers::task_frame::Matrix6d;

namespace {

std::vector<rclcpp::Parameter> with(bool tank, const std::vector<rclcpp::Parameter> & more = {}) {
  std::vector<rclcpp::Parameter> p = {
    {"energy_tank.enabled", tank}, {"use_task_frame", true}, {"use_target_twist", true}};
  for (const auto & m : more) {
    p.erase(std::remove_if(p.begin(), p.end(), [&m](const auto & x) { return x.get_name() == m.get_name(); }), p.end());
    p.push_back(m);
  }
  return p;
}

// The target 69 mm from an arm that is stopped by something, 150 N/m and 10 mm in force.
Eigen::Vector3d blocked(Bench & b) {
  b.update();
  const Eigen::Vector3d start = b.position();
  b.set_stiffness({150, 150, 150, 8, 8, 8});
  b.set_clip({0.01, 0.01, 0.01, 0.05, 0.05, 0.05});
  b.update();
  b.set_pose(start + 0.069 * (b.orientation() * Eigen::Vector3d::UnitX()), b.orientation());
  for (int n = 0; n < 200; ++n) {
    b.update();
  }
  return start;
}

const std::vector<double> kNominal = {600, 600, 600, 30, 30, 30};
const std::vector<double> kNominalClip = {0.03, 0.03, 0.03, 0.1, 0.1, 0.1};

}  // namespace

TEST(CartesianControllerEnergyTank, IsOffByDefault) {
  Bench b({});
  ASSERT_TRUE(b.configured);
  EXPECT_FALSE(b.controller->params_.energy_tank.enabled);
  EXPECT_EQ(b.controller->energy_tank_publisher_, nullptr);
}

// Where nothing is held back the torques are those of the controller without a tank, to the last bit.
TEST(CartesianControllerEnergyTank, TorquesAreIdenticalWhileNothingIsHeld) {
  for (const bool local : {true, false}) {
    for (const bool twist : {true, false}) {
      const std::vector<rclcpp::Parameter> p = {
        {"use_local_jacobian", local}, {"use_target_twist", twist}, {"use_task_frame", true},
        {"energy_tank.ceiling_j", 100.0}};
      auto on = p;
      on.emplace_back("energy_tank.enabled", true);
      Bench without(p), with_tank(on);
      const auto a = bench::scripted_run(without, 0.05), c = bench::scripted_run(with_tank, 0.05);
      ASSERT_EQ(a.size(), c.size());
      for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(a[i] == c[i]) << "cycle " << i;
      }
      EXPECT_GT(with_tank.controller->energy_tank_.added(), 0.1);
      EXPECT_FALSE(with_tank.controller->admission_.held());
    }
  }
}

// With the default ceiling the same run is held in places; it never adds more than the full start and the damping gave.
TEST(CartesianControllerEnergyTank, AScriptedRunStaysWithinItsBudget) {
  for (const bool frame : {true, false}) {
    Bench b(with(true, {{"use_task_frame", frame}}));
    ASSERT_TRUE(b.configured);
    const auto & tank = b.controller->energy_tank_;
    const Vector7d q0 = b.q;
    int held = 0;
    b.update();
    for (int n = 0; n < 4000; ++n) {
      b.q[1] = q0[1] + 0.002 * std::sin(0.02 * n);
      if (n % 100 == 0) {
        const double s = n % 200 == 0 ? 1.0 : 0.0;
        b.set_pose(b.position() + Eigen::Vector3d(0.05, -0.04, 0.03), b.orientation());
        b.set_stiffness({100 + 700 * s, 800 - 600 * s, 200, 10, 10, 10});
        b.set_clip({0.02 + 0.04 * s, 0.03, 0.03, 0.1, 0.1, 0.1});
        b.set_frame(n % 400 < 200 ? "base" : "tool", Eigen::Quaterniond(Eigen::AngleAxisd(s, Eigen::Vector3d::UnitZ())));
      }
      b.update();
      held += b.controller->admission_.held();
      ASSERT_GE(tank.level(), 0.0);
      ASSERT_LE(tank.level(), 0.2);
      ASSERT_LE(tank.added(), 0.2 + tank.credited() + 1e-9);
      // The law runs on what the tank let through.
      ASSERT_TRUE(Vector6d(b.controller->stiffness.diagonal()) == b.controller->admission_.gains.k);
      ASSERT_TRUE(Vector6d(b.controller->max_delta_) == b.controller->admission_.gains.clip);
      const Eigen::Matrix3d axes = b.orientation().toRotationMatrix() * b.controller->task_frame_R_;
      ASSERT_LT((axes - b.controller->admission_.gains.q.toRotationMatrix()).cwiseAbs().maxCoeff(), 1e-9);
    }
    EXPECT_GT(held, 100);
  }
}

// The arbiter's return to nominal against a stopped arm: the force grows by what the tank pays for, and once the arm and
// the target have come together the rest passes.
TEST(CartesianControllerEnergyTank, AReturnToNominalInContactIsHeld) {
  Bench b(with(true, {{"energy_tank.ceiling_j", 0.08}})), plain(with(false));
  ASSERT_TRUE(b.configured);
  const Eigen::Vector3d start = blocked(b);
  blocked(plain);
  const double before = b.controller->task_error_[0] * b.controller->stiffness(0, 0);
  EXPECT_NEAR(before, 1.5, 0.01);

  double added = b.controller->energy_tank_.added();
  for (Bench * x : {&b, &plain}) {
    x->set_stiffness(kNominal);
    x->set_clip(kNominalClip);
    for (int n = 0; n < 800; ++n) {
      x->update();
    }
  }
  added = b.controller->energy_tank_.added() - added;
  const double force = b.controller->task_error_[0] * b.controller->stiffness(0, 0);
  EXPECT_NEAR(plain.controller->task_error_[0] * plain.controller->stiffness(0, 0), 18.0, 0.01);
  EXPECT_TRUE(b.controller->admission_.held());
  EXPECT_NEAR(added, 0.08, 1e-6);  // the store, full at the start
  EXPECT_GT(force, before);
  EXPECT_LT(force, 5.0);

  // An arm that moves on its way back to the target feeds the tank.
  b.set_pose(start, b.orientation());
  b.dq.setConstant(0.01);
  for (int n = 0; n < 200; ++n) {
    b.update();
  }
  EXPECT_FALSE(b.controller->admission_.held());
  EXPECT_EQ(b.controller->stiffness(0, 0), 600.0);
  EXPECT_EQ(b.controller->max_delta_[0], 0.03);
}

TEST(CartesianControllerEnergyTank, SofteningInContactPassesOnTheSameCycle) {
  Bench b(with(true, {{"energy_tank.ceiling_j", 0.0}}));
  blocked(b);
  b.set_stiffness({50, 50, 50, 2, 2, 2});
  b.set_clip({0.005, 0.005, 0.005, 0.02, 0.02, 0.02});
  b.update();
  EXPECT_FALSE(b.controller->admission_.held());
  EXPECT_EQ(b.controller->stiffness(0, 0), 50.0);
  EXPECT_EQ(b.controller->max_delta_[0], 0.005);
}

// A parameter that changes the stiffness while running passes the same gate, and a clip cannot be switched off from under it.
TEST(CartesianControllerEnergyTank, ParametersPassTheGateToo) {
  Bench b(with(true, {{"energy_tank.ceiling_j", 0.0}, {"task.k_pos_x", 100.0}}));
  b.update();
  b.set_pose(b.position() + 0.05 * (b.orientation() * Eigen::Vector3d::UnitX()), b.orientation());
  for (int n = 0; n < 50; ++n) {
    b.update();
  }
  b.controller->get_node()->set_parameters({{"task.k_pos_x", 900.0}, {"limit_error", false}});
  for (int n = 0; n < 50; ++n) {
    b.update();
  }
  EXPECT_FALSE(b.controller->params_.limit_error);
  EXPECT_TRUE(b.controller->admission_.held());
  EXPECT_NEAR(b.controller->stiffness(0, 0), 100.0, 1e-6);
  EXPECT_NEAR(b.controller->task_error_[0], 0.03, 1e-9);
}

TEST(CartesianControllerEnergyTank, TheStateMessageIsTheGainsInForce) {
  Bench b(with(true, {{"energy_tank.ceiling_j", 0.08}}));
  blocked(b);
  b.set_stiffness(kNominal);
  b.set_clip(kNominalClip);
  for (int n = 0; n < 40; ++n) {
    b.update();
  }
  const auto & data = b.controller->energy_tank_msg_.data;
  ASSERT_EQ(data.size(), 93u);
  const auto & g = b.controller->admission_.gains;
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(data[i], g.k[i], 1e-3);
    EXPECT_NEAR(data[6 + i], g.clip[i], 1e-6);
  }
  EXPECT_NEAR(Eigen::Quaterniond(data[15], data[12], data[13], data[14]).angularDistance(b.orientation()), 0.0, 1e-6);
  EXPECT_NEAR(data[16], 0.0, 1e-6);
  EXPECT_LE(data[19], 0.08 + data[20] + 1e-9);
  // The damping and the operational-space inertia in force, 6 x 6 each, along the same axes (the arm stands still).
  const Eigen::Map<const Matrix6d> D(data.data() + 21), Lambda(data.data() + 57);
  EXPECT_TRUE(D == Matrix6d(b.controller->damping));
  EXPECT_TRUE(Lambda == b.controller->Lambda_);
  EXPECT_GT(Lambda.diagonal().minCoeff(), 0.0);
}

// The store starts full by default; with start_full false it starts empty and a stiffening against a standing error waits.
TEST(CartesianControllerEnergyTank, TheStoreStartsFullOrEmpty) {
  Bench full(with(true)), empty(with(true, {{"energy_tank.start_full", false}}));
  ASSERT_TRUE(full.configured && empty.configured);
  EXPECT_EQ(full.controller->energy_tank_.level(), full.controller->params_.energy_tank.ceiling_j);
  EXPECT_EQ(empty.controller->energy_tank_.level(), 0.0);
  blocked(empty);
  empty.set_stiffness(kNominal);
  empty.update();
  EXPECT_TRUE(empty.controller->admission_.held());
}

// The full-stretch pricing (energy_tank.price_full_stretch, D299): a stiffness rise of 450 N/m along x under a 10 cm lead
// is charged dk (0.1)^2 / 2 = 2.25 J, not the 450 x 0.03 x (0.1 - 0.015) = 1.1475 J the 3 cm clipped spring gains.
TEST(CartesianControllerEnergyTank, ARiseUnderALeadIsPricedAtTheWholeStretch) {
  for (const bool full : {true, false}) {
    Bench b(with(true, {{"energy_tank.price_full_stretch", full}, {"energy_tank.ceiling_j", 100.0}}));
    ASSERT_TRUE(b.configured);
    const auto & tank = b.controller->energy_tank_;
    EXPECT_EQ(tank.pricing(), full ? et::Pricing::kFullStretch : et::Pricing::kClippedSpring);
    b.update();
    b.set_stiffness({150, 150, 150, 8, 8, 8});
    b.update();
    b.set_pose(b.position() + 0.1 * (b.orientation() * Eigen::Vector3d::UnitX()), b.orientation());
    for (int n = 0; n < 40; ++n) {  // the target filter's least smoothing (0.1 per cycle) leaves 0.1^40 of the step
      b.update();
    }
    const double before = tank.added(), level = tank.level();
    b.set_stiffness({600, 150, 150, 8, 8, 8});
    b.update();
    const double price = full ? 0.5 * 450.0 * 0.1 * 0.1 : 450.0 * 0.03 * (0.1 - 0.015);
    EXPECT_FALSE(b.controller->admission_.held());
    EXPECT_EQ(b.controller->stiffness(0, 0), 600.0);
    EXPECT_NEAR(tank.added() - before, price, 1e-9);
    EXPECT_NEAR(level - tank.level(), price, 1e-9);
  }
}

TEST(CartesianControllerEnergyTank, RefusesSettingsItCannotKeep) {
  EXPECT_FALSE(Bench(with(true, {{"limit_error", false}, {"use_target_twist", false}})).configured);
  EXPECT_FALSE(Bench(with(true, {{"use_operational_space", true}})).configured);
}

int main(int argc, char ** argv) {
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
