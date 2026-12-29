// task.damping_ratio and task.damping_design inside the CartesianController, on the arm of controller_bench.hpp.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

#include <rcutils/logging.h>

#include "controller_bench.hpp"
#include "mode_ratios.hpp"

using bench::Bench;
using Matrix6d = crisp_controllers::damping_design::Matrix6d;

namespace {

const std::vector<rclcpp::Parameter> kModal = {{"task.damping_ratio", 1.0}, {"task.damping_design", "modal"}};

std::vector<std::string> & logged() {
  static std::vector<std::string> lines;
  return lines;
}

void capture(
  const rcutils_log_location_t *, int, const char *, rcutils_time_point_value_t, const char * format, va_list * args) {
  char line[2048];
  va_list copy;
  va_copy(copy, *args);
  std::vsnprintf(line, sizeof(line), format, copy);
  va_end(copy);
  logged().emplace_back(line);
}

bool said(const std::string & text) {
  for (const auto & line : logged()) {
    if (line.find(text) != std::string::npos) {
      return true;
    }
  }
  return false;
}

modes::Vector12d mode_ratios(const crisp_controllers::CartesianController & c) {
  return modes::ratios(c.Lambda_, Matrix6d(c.stiffness), Matrix6d(c.damping));
}

}  // namespace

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

// Per axis is the default: a diagonal damping on the diagonal of the inertia, and the ratio topic read. On the bench's arm,
// whose inertia couples x with ry and y with rx, its lowest mode is well below the ratio asked for.
TEST(CartesianControllerDamping, PerAxisIsTheDefault) {
  Bench b({{"task.damping_ratio", 1.0}});
  ASSERT_TRUE(b.configured);
  b.update();
  const auto & c = *b.controller;
  EXPECT_EQ(c.params_.task.damping_design, "per_axis");
  EXPECT_FALSE(c.modal_damping_);
  EXPECT_NE(c.damping_ratio_sub_, nullptr);
  const Matrix6d D = c.damping;
  EXPECT_EQ((D - Matrix6d(D.diagonal().asDiagonal())).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_TRUE(c.effective_mass_ == c.Lambda_.diagonal());
  EXPECT_LT(mode_ratios(c).minCoeff(), 0.8);
}

// The modal design: every mode of the linearised loop at the configured ratio, a symmetric damping matrix, the same one
// the design gives on the inertia in force.
TEST(CartesianControllerDamping, TheModalDesignGivesEveryModeTheRatio) {
  Bench b(kModal);
  ASSERT_TRUE(b.configured);
  b.set_stiffness({50, 900, 300, 1, 60, 8});
  b.update();
  const auto & c = *b.controller;
  EXPECT_TRUE(c.modal_damping_);
  EXPECT_EQ(c.damping_ratio_sub_, nullptr);
  ASSERT_EQ(c.damping_guard_scale_, 1.0);
  EXPECT_FALSE(c.inertia_bounded_);
  const Matrix6d D = c.damping;
  const auto want = crisp_controllers::damping_design::modal(c.Lambda_, c.stiffness.diagonal(), 1.0);
  ASSERT_TRUE(want.has_value());
  EXPECT_TRUE(D == want->matrix);
  EXPECT_LT((D - D.transpose()).cwiseAbs().maxCoeff(), 1e-12 * D.cwiseAbs().maxCoeff());
  const auto ratio = mode_ratios(c);
  EXPECT_NEAR(ratio.minCoeff(), 1.0, 1e-6);
  EXPECT_NEAR(ratio.maxCoeff(), 1.0, 1e-6);
}

TEST(CartesianControllerDamping, TheModalDesignNeedsAPositiveRatio) {
  EXPECT_FALSE(Bench({{"task.damping_design", "modal"}}).configured);
  EXPECT_FALSE(Bench({{"task.damping_design", "modal"}, {"task.damping_ratio", 0.0}}).configured);
}

// The task-frame law with the velocity error and the energy tank: the damping is designed along the task axes, where the
// stiffness is diagonal, so the modes along them are at the ratio too; the torques stay finite and the damper fills the tank.
TEST(CartesianControllerDamping, TheModalDesignAlongATurnedTaskFrame) {
  auto p = kModal;
  p.insert(p.end(), {{"use_task_frame", true}, {"use_target_twist", true}, {"energy_tank.enabled", true}});
  Bench b(p);
  ASSERT_TRUE(b.configured);
  b.update();
  b.set_stiffness({900, 100, 300, 30, 5, 30});
  b.set_frame("base", Eigen::Quaterniond(Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized())));
  const bench::Vector7d q0 = b.q;
  for (int n = 0; n < 400; ++n) {
    const double t = n / static_cast<double>(bench::kRate);
    b.q[1] = q0[1] + 0.05 * std::sin(3.0 * t);
    b.dq[1] = 0.15 * std::cos(3.0 * t);
    if (n % 8 == 0) {
      b.set_pose(b.position() + Eigen::Vector3d(0.01, -0.01, 0.005), b.orientation());
      b.set_twist(Eigen::Vector3d(0.05, 0.0, 0.02), Eigen::Vector3d::Zero());
    }
    ASSERT_TRUE(b.update().allFinite()) << "cycle " << n;
  }
  const auto & c = *b.controller;
  ASSERT_TRUE(c.task_frame_rotated_);
  const auto ratio = mode_ratios(c);
  EXPECT_NEAR(ratio.minCoeff(), 1.0, 1e-6);
  EXPECT_NEAR(ratio.maxCoeff(), 1.0, 1e-6);
  EXPECT_GT(c.energy_tank_.credited(), 0.0);
}

// At q = 0 the bench's arm has joints 1, 3 and 5 on one line and nothing turns it about x: the inertia there is zero, the
// floor min_inertia acts, the controller says so, and the modal design still gives every mode the ratio.
TEST(CartesianControllerDamping, TheInertiaBoundActsNearASingularPostureAndSaysSo) {
  Bench b(kModal);
  ASSERT_TRUE(b.configured);
  b.update();
  b.q.setZero();
  logged().clear();
  const auto previous = rcutils_logging_get_output_handler();
  rcutils_logging_set_output_handler(capture);
  b.update();
  rcutils_logging_set_output_handler(previous);
  const auto & c = *b.controller;
  EXPECT_TRUE(c.inertia_bounded_);
  EXPECT_EQ(c.effective_mass_[3], c.params_.variable_damping_ratio.min_inertia);
  EXPECT_TRUE(said("Operational-space inertia at its limits"));
  EXPECT_TRUE(Matrix6d(c.damping).allFinite());
  const auto ratio = mode_ratios(c);
  EXPECT_NEAR(ratio.minCoeff(), 1.0, 1e-6);
  EXPECT_NEAR(ratio.maxCoeff(), 1.0, 1e-6);
}

int main(int argc, char ** argv) {
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
