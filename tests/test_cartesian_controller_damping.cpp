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

// When the sampled-damping guard scales the damping it says so, with its scale, in the same throttled way as the inertia bound.
// First in this file: a throttled message said by an earlier test within its period would not be said again.
TEST(CartesianControllerDamping, TheGuardSaysWhenItScalesTheDamping) {
  Bench b({{"task.damping_ratio", 1.0}, {"variable_damping_ratio.max_damping_step", 0.01}});
  ASSERT_TRUE(b.configured);
  logged().clear();
  const auto previous = rcutils_logging_get_output_handler();
  rcutils_logging_set_output_handler(capture);
  b.update();
  rcutils_logging_set_output_handler(previous);
  const auto & c = *b.controller;
  ASSERT_LT(c.damping_guard_scale_, 1.0);
  EXPECT_TRUE(said("Sampled-damping guard"));
  char scale[32];
  std::snprintf(scale, sizeof(scale), "damping scaled by %.3f", c.damping_guard_scale_);
  EXPECT_TRUE(said(scale));
}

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

// A slide under the modal design: the hand moves in the plane of the tool's x and y at 0.1 m/s along x, with its target, and
// the law pushes along the tool's z (the surface normal) through the off-diagonal terms of D alone,
//     f_n = sum_t D_nt (phi xd_d - xd)_t = (phi - 1) 0.1 D_zx,
// phi the twist_feedforward: none at phi = 1, the full velocity error; 30 % of the velocity term at phi = 0.7. Under the
// per-axis design D is diagonal and there is none. The stiffness is a slide's: firm along the stroke and into the surface,
// soft across. The numbers are printed for the bench's arm (not the FR3).
TEST(CartesianControllerDamping, ASlideUnderModalDampingPushesAlongTheNormalByTheCouplings) {
  for (const char * design : {"modal", "per_axis"}) {
    for (const double phi : {1.0, 0.7}) {
      Bench b({{"task.damping_ratio", 1.0}, {"task.damping_design", design}, {"use_target_twist", true},
               {"twist_feedforward", phi}});
      ASSERT_TRUE(b.configured);
      b.set_stiffness({900, 100, 900, 30, 30, 30});
      b.update();
      const auto & c = *b.controller;
      Eigen::Matrix<double, 6, 1> vd = Eigen::Matrix<double, 6, 1>::Zero();
      vd[0] = 0.1;
      const Eigen::MatrixXd J = c.J;
      const Eigen::MatrixXd JJt = J * J.transpose();
      b.dq = J.transpose() * JJt.ldlt().solve(vd);
      const Eigen::Matrix3d R = b.orientation().toRotationMatrix();
      b.set_pose(b.position(), b.orientation());
      b.set_twist(R * vd.head<3>(), Eigen::Vector3d::Zero());
      for (int n = 0; n < 40; ++n) {  // the target filter's least smoothing (0.1 per cycle) leaves 0.1^40 of the twist
        b.set_pose(b.position(), b.orientation());
        b.update();
      }

      const Eigen::Matrix<double, 6, 1> v = c.J * b.dq;
      ASSERT_LT((v - vd).cwiseAbs().maxCoeff(), 1e-9);
      ASSERT_FALSE(c.task_frame_rotated_);
      const Matrix6d D = c.damping;
      const Eigen::Matrix<double, 6, 1> want = D * (phi * vd - v);
      const double normal = c.task_wrench_[2];
      EXPECT_NEAR(normal, want[2], 1e-9) << design << " phi " << phi;
      EXPECT_NEAR(normal, (phi - 1.0) * 0.1 * D(2, 0), 1e-9) << design << " phi " << phi;
      if (std::string(design) == "per_axis") {
        EXPECT_NEAR(normal, 0.0, 1e-9);
      } else if (phi < 1.0) {
        EXPECT_GT(std::abs(normal), 0.0);
      }
      std::printf(
        "[ slide    ] bench arm, %s, twist_feedforward %.1f: D_zx %.3f N s/m, normal force %.4f N, along the stroke %.3f N\n",
        design, phi, D(2, 0), normal, c.task_wrench_[0]);
    }
  }
}

int main(int argc, char ** argv) {
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
