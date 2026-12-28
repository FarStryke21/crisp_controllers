// task.damping_ratio inside the CartesianController, on the arm of controller_bench.hpp.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "controller_bench.hpp"

using bench::Bench;

TEST(CartesianControllerDamping, ConfiguredRatioIsInForceFromTheFirstCycle) {
  const std::vector<rclcpp::Parameter> p = {{"task.damping_ratio", 1.13}};
  Bench b(p);
  ASSERT_TRUE(b.configured);
  b.update();
  const auto & c = *b.controller;
  ASSERT_EQ(c.damping_guard_scale_, 1.0);
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(c.damping(i, i), 2.0 * 1.13 * std::sqrt(c.stiffness(i, i) * c.effective_mass_[i]), 1e-9) << "axis " << i;
  }
}

TEST(CartesianControllerDamping, TheDampingFollowsTheStiffnessInUse) {
  const std::vector<rclcpp::Parameter> p = {{"task.damping_ratio", 1.13}};
  Bench b(p);
  ASSERT_TRUE(b.configured);
  b.set_stiffness({50, 900, 300, 1, 60, 8});
  b.update();
  const auto & c = *b.controller;
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(c.damping(i, i), 2.0 * 1.13 * std::sqrt(c.stiffness(i, i) * c.effective_mass_[i]), 1e-9) << "axis " << i;
  }
}

int main(int argc, char ** argv) {
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
