// Tests of include/crisp_controllers/utils/target_twist.hpp: the velocity-error term of the impedance law.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include <Eigen/Geometry>

#include "crisp_controllers/utils/target_twist.hpp"

namespace tt = crisp_controllers::target_twist;
namespace tf = crisp_controllers::task_frame;
using tt::Vector6d;

namespace {

struct Draw {
  Eigen::Matrix3d R;
  Vector6d e, clip, clip0, k, d, v, vd;
};

Draw draw(std::mt19937 & gen) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Draw s;
  s.R = Eigen::Quaterniond(u(gen), u(gen), u(gen), u(gen)).normalized().toRotationMatrix();
  for (int i = 0; i < 6; ++i) {
    s.e[i] = 0.1 * u(gen);
    s.clip[i] = 0.0175 + 0.0125 * u(gen);  // 5 mm (a lowered clip) to 30 mm
    s.clip0[i] = 0.02 + 0.01 * u(gen);
    s.k[i] = 375.0 + 225.0 * u(gen);
    s.d[i] = 200.0 + 180.0 * u(gen);
    s.v[i] = 0.3 * u(gen);
    s.vd[i] = 0.5 * u(gen);
  }
  return s;
}

// One axis: a mass under the law, a target ramp. Semi-implicit Euler at the controller's 400 Hz.
struct Axis {
  double m, k, d, clip, gain;
  double x = 0.0, v = 0.0;
  double wrench(double xd, double vd) const {
    const Vector6d w = tt::impedance_wrench(
      Eigen::Matrix3d::Identity(), Vector6d::Constant(xd - x), Vector6d::Constant(clip), Vector6d::Constant(0.03), Vector6d::Constant(k),
      Vector6d::Constant(d), Vector6d::Constant(v), Vector6d::Constant(gain * vd));
    return w[0];
  }
  void step(double xd, double vd) {
    const double dt = 1.0 / 400.0;
    v += dt * wrench(xd, vd) / m;
    x += dt * v;
  }
};

Axis axis(double ratio, double gain) {
  const double m = 14.1, k = 600.0;  // 600 N/m at ratio 1: 184 N s/m, the driven run's
  return Axis{m, k, 2.0 * ratio * std::sqrt(k * m), 0.03, gain};
}

double steady_error(double ratio, double gain, double speed) {
  Axis a = axis(ratio, gain);
  double xd = 0.0, error = 0.0;
  for (int n = 0; n < 400 * 8; ++n) {
    xd += speed / 400.0;
    error = xd - a.x;  // the error the law acts on
    a.step(xd, speed);
  }
  return error;
}

}  // namespace

TEST(TargetTwist, NoTargetTwistIsThePlainLawBitForBit) {
  std::mt19937 gen(7);
  for (int n = 0; n < 500; ++n) {
    const Draw s = draw(gen);
    const Eigen::Matrix3d R = n % 2 ? s.R : Eigen::Matrix3d(Eigen::Matrix3d::Identity());
    const Vector6d with = tt::impedance_wrench(R, s.e, s.clip, s.clip0, s.k, s.d, s.v, Vector6d::Zero());
    const Vector6d without = tf::impedance_wrench(R, s.e, true, s.clip, s.k, s.d, s.v);
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(with[i], without[i]) << "draw " << n << " axis " << i;
    }
  }
}

TEST(TargetTwist, ForceNeverAboveThePlainLawsMaximum) {
  std::mt19937 gen(11);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int n = 0; n < 20000; ++n) {
    Draw s = draw(gen);
    if (n % 2) {
      s.v.setZero();  // blocked
    }
    const Vector6d w =
      tf::to_task(s.R, tt::impedance_wrench(s.R, s.e, s.clip, s.clip0, s.k, s.d, s.v, s.vd));
    const Vector6d v = tf::to_task(s.R, s.v);
    for (int i = 0; i < 6; ++i) {
      const double box = s.k[i] * s.clip[i];
      EXPECT_LE(w[i], box + s.d[i] * std::max(-v[i], 0.0) + 1e-9);
      EXPECT_GE(w[i], -box - s.d[i] * std::max(v[i], 0.0) - 1e-9);
    }
    if (n % 2) {
      // Any direction, not only the axes: the reach of the box along it.
      const Eigen::Vector3d dir = Eigen::Vector3d(u(gen), u(gen), u(gen)).normalized();
      const double reach = dir.cwiseAbs().dot(s.k.head<3>().cwiseProduct(s.clip.head<3>()));
      EXPECT_LE(dir.dot(w.head<3>()), reach + 1e-9);
    }
  }
}

TEST(TargetTwist, TermGivesWayAsABlockedArmsErrorNearsTheClip) {
  Axis a = axis(1.0, 0.7);
  const double vd = 0.05, term = a.gain * a.d * vd, box = a.k * a.clip;
  EXPECT_NEAR(a.wrench(0.0, vd), term, 1e-9);
  EXPECT_NEAR(a.wrench(0.02, vd), std::min(a.k * 0.02 + term, box), 1e-9);
  EXPECT_NEAR(a.wrench(0.03, vd), box, 1e-9);
  EXPECT_NEAR(a.wrench(0.05, vd), box, 1e-9);
  a.clip = 0.005;  // the force cap's lowered clip: 3 N
  EXPECT_NEAR(a.wrench(0.05, vd), 3.0, 1e-9);
}

TEST(TargetTwist, MovingTargetFollowedWithoutTheLag) {
  for (const double ratio : {1.0, 2.0}) {
    const double lag = axis(ratio, 0.0).d / axis(ratio, 0.0).k;
    const double v = 0.04;
    EXPECT_NEAR(steady_error(ratio, 0.0, v), lag * v, 1e-5);
    EXPECT_NEAR(steady_error(ratio, 0.7, v), 0.3 * lag * v, 1e-5);
    EXPECT_NEAR(steady_error(ratio, 1.0, v), 0.0, 1e-5);
  }
}

TEST(TargetTwist, FollowsPastTheSpringsSpeedCeiling) {
  const double v = 0.15, ceiling = 600.0 * 0.03 / axis(1.0, 0.0).d;  // 98 mm/s
  ASSERT_LT(ceiling, v);
  EXPECT_GT(steady_error(1.0, 0.0, v), 0.2);  // the plain law falls behind without end
  EXPECT_NEAR(steady_error(1.0, 0.7, v), 0.3 * v * axis(1.0, 0.0).d / 600.0, 1e-5);
  EXPECT_NEAR(steady_error(1.0, 1.0, v), 0.0, 1e-5);
}

TEST(TargetTwist, ALoweredClipSlowsTheArmToThePlainLawsSpeed) {
  const Vector6d full = Vector6d::Constant(0.03);
  EXPECT_EQ(tt::clip_share(full, full), Vector6d::Ones());
  EXPECT_EQ(tt::clip_share(2.0 * full, full), Vector6d::Ones());  // a raised clip adds nothing
  EXPECT_NEAR(tt::clip_share(full / 6.0, full)[0], 1.0 / 36.0, 1e-12);
  EXPECT_EQ(tt::clip_share(full, Vector6d::Zero()), Vector6d::Zero());

  // Free motion behind a target at 50 mm/s with the force cap's 5 mm clip: 3 N / 184 N s/m = 16 mm/s without the term.
  for (const double gain : {0.0, 0.7}) {
    Axis a = axis(1.0, gain);
    a.clip = 0.005;
    double xd = 0.0;
    for (int n = 0; n < 400 * 4; ++n) {
      xd += 0.05 / 400.0;
      a.step(xd, 0.05);
    }
    EXPECT_LE(a.v, 1.07 * 600.0 * 0.005 / a.d);
  }
}

TEST(TargetTwist, BaseTwistInTheLawsFrame) {
  // The tool turned 90 deg about the base z: its x axis is the base's y.
  const Eigen::Matrix3d R = Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  Vector6d base, tool;
  base << 0.0, 0.1, 0.0, 0.2, 0.0, 0.3;
  tool << 0.1, 0.0, 0.0, 0.0, -0.2, 0.3;
  EXPECT_LT((tt::in_law_frame(base, true, R) - tool).norm(), 1e-15);
  EXPECT_EQ(tt::in_law_frame(base, false, R), base);
}
