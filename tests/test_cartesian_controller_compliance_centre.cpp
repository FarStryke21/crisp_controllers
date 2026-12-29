// The centre of compliance inside the CartesianController (compliance_centre.*), on the arm of controller_bench.hpp.
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "controller_bench.hpp"

namespace cc = crisp_controllers::compliance_centre;
using bench::Bench;
using bench::Vector7d;
using cc::Vector6d;

namespace {

const Eigen::Vector3d kTip(0.0, 0.0, 0.06);

void set_centre(Bench & b, const Eigen::Vector3d & r, const std::string & frame_id = "tool") {
  auto m = std::make_shared<geometry_msgs::msg::PointStamped>();
  m->header.frame_id = frame_id;
  m->point.x = r.x();
  m->point.y = r.y();
  m->point.z = r.z();
  b.controller->target_compliance_centre_buffer_.writeFromNonRT(m);
  b.controller->new_target_compliance_centre_ = true;
}

// The target turned by `angle` about the tool's y through the point r of the tool, the arm held still, after the target's
// filter has arrived.
void tilt_about(Bench & b, const Eigen::Vector3d & r, double angle) {
  b.update();
  const Eigen::Matrix3d R = b.orientation().toRotationMatrix();
  const Eigen::Matrix3d turn = Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitY()).toRotationMatrix();
  b.set_pose(b.position() + R * r - R * turn * r, Eigen::Quaterniond(R * turn));
  for (int n = 0; n < 2000; ++n) {
    b.update();
  }
}

}  // namespace

TEST(CartesianControllerComplianceCentre, IsOffByDefault) {
  Bench b({});
  ASSERT_TRUE(b.configured);
  EXPECT_FALSE(b.controller->params_.compliance_centre.enabled);
  EXPECT_EQ(b.controller->compliance_centre_sub_, nullptr);
}

// With the centre on and the centre at zero the torques are those of the controller without it, to the last bit, with and
// without the task frame, the target twist and the energy tank.
TEST(CartesianControllerComplianceCentre, ACentreOfZeroIsTheLawWithoutOne) {
  for (const bool tank : {false, true}) {
    const std::vector<rclcpp::Parameter> p = {
      {"use_task_frame", true}, {"use_target_twist", true}, {"energy_tank.enabled", tank}};
    auto on = p;
    on.emplace_back("compliance_centre.enabled", true);
    Bench off_bench(p), on_bench(on);
    ASSERT_TRUE(off_bench.configured && on_bench.configured);
    set_centre(on_bench, Eigen::Vector3d::Zero());
    const auto a = bench::scripted_run(off_bench, 0.01, 1600);
    const auto b = bench::scripted_run(on_bench, 0.01, 1600);
    for (size_t n = 0; n < a.size(); ++n) {
      ASSERT_TRUE(a[n] == b[n]) << "cycle " << n << " tank " << tank;
    }
  }
}

// A target tilted about the tip asks for a moment about the tip and no force at it; the same target with the centre at
// the tool point asks for a force too.
TEST(CartesianControllerComplianceCentre, ATiltAboutTheTipIsAMomentAboutTheTip) {
  Bench b({{"compliance_centre.enabled", true}});
  ASSERT_TRUE(b.configured);
  set_centre(b, kTip);
  tilt_about(b, kTip, 0.02);
  auto & c = *b.controller;
  ASSERT_TRUE(c.centred_);
  const Vector6d e_c = c.error.head<6>();
  EXPECT_LT(e_c.head<3>().norm(), 2e-5);                     // the tip's error is second order: 0.06 (1 - cos 0.02)
  EXPECT_NEAR(e_c[4], 0.02, 1e-6);
  const Vector6d k = c.stiffness.diagonal();
  const Vector6d w_tip = k.cwiseProduct(e_c);               // the arm still: no damping force
  EXPECT_LT(w_tip.head<3>().norm(), 600.0 * 2e-5);
  const Eigen::VectorXd expected = c.J_tool_.transpose() * cc::wrench_at_tool(c.centre_law_, w_tip);
  EXPECT_TRUE(c.tau_task.isApprox(expected, 1e-9));

  Bench plain({{"compliance_centre.enabled", true}});
  ASSERT_TRUE(plain.configured);
  tilt_about(plain, kTip, 0.02);
  EXPECT_FALSE(plain.controller->centred_);
  EXPECT_GT(plain.controller->error.head<3>().norm(), 1e-3);  // at the tool point the tilt about the tip is also a shift
}

// A refused centre leaves the last valid one; the gains in force carry the centre in force with the tank on.
TEST(CartesianControllerComplianceCentre, RefusedCentresAndTheReport) {
  Bench b({{"compliance_centre.enabled", true}, {"energy_tank.enabled", true}, {"use_task_frame", true}});
  ASSERT_TRUE(b.configured);
  set_centre(b, kTip);
  for (int n = 0; n < 40; ++n) {
    b.update();
  }
  set_centre(b, Eigen::Vector3d(0.0, 0.0, 0.2), "base");
  b.update();
  set_centre(b, Eigen::Vector3d(std::nan(""), 0.0, 0.0));
  b.update();
  EXPECT_TRUE(b.controller->centre_command_ == kTip);
  EXPECT_LT((b.controller->centre_ - kTip).norm(), 1e-12);  // carried through the frame, so equal to rounding
  const auto & data = b.controller->energy_tank_msg_.data;
  ASSERT_EQ(data.size(), 96u);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(data[93 + i], kTip[i], 1e-12);
  }
}

int main(int argc, char ** argv) {
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
