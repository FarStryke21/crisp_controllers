// Tests of include/crisp_controllers/utils/target_twist.hpp: the velocity-error and inertia terms of the impedance law.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include <Eigen/Geometry>

#include "crisp_controllers/utils/target_twist.hpp"

namespace tt = crisp_controllers::target_twist;
namespace tf = crisp_controllers::task_frame;
using tt::Vector6d;
using tf::Matrix6d;

namespace {

Matrix6d diag(const Vector6d & d) { return d.asDiagonal(); }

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
      diag(Vector6d::Constant(d)), Vector6d::Constant(v), Vector6d::Constant(gain * vd));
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

// The law before the inertia term, written out: what it must be with the term off.
Vector6d without_inertia_term(const Draw & s) {
  const Vector6d e = tf::clip(tf::to_task(s.R, s.e), s.clip);
  const Vector6d v = tf::to_task(s.R, s.v), box = s.k.cwiseProduct(s.clip);
  const Vector6d upper = box + s.d.cwiseProduct(v.cwiseMax(0.0));
  const Vector6d lower = -box + s.d.cwiseProduct(v.cwiseMin(0.0));
  const Vector6d vd = tt::clip_share(s.clip, s.clip0).cwiseProduct(tf::to_task(s.R, s.vd));
  const Vector6d drive = s.k.cwiseProduct(e) + s.d.cwiseProduct(vd);
  return tf::from_task(s.R, drive.cwiseMax(lower).cwiseMin(upper) - s.d.cwiseProduct(v));
}

Vector6d with_inertia_term(const Draw & s, const Vector6d & m, const Vector6d & ad) {
  return tt::impedance_wrench(s.R, s.e, s.clip, s.clip0, s.k, diag(s.d), m, s.v, s.vd, ad);
}

struct Following {
  double lag = 0.0, overrun = 0.0;  // largest distance behind the target while it moves, and past its stop
};

// A mass `true_mass` under the law with the axis's own mass, a target that moves `length` in `time` (minimum jerk) and stops.
Following follow(Axis a, double true_mass, double gain_a, double length, double time) {
  Following out;
  const double dt = 1.0 / 400.0;
  for (int n = 0; n < 400 * 4; ++n) {
    const double u = std::min(n * dt / time, 1.0);
    const double xd = length * u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
    const double vd = length / time * 30.0 * u * u * (1.0 - u) * (1.0 - u);
    const double ad = length / (time * time) * 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u);
    const Vector6d w = tt::impedance_wrench(
      Eigen::Matrix3d::Identity(), Vector6d::Constant(xd - a.x), Vector6d::Constant(a.clip), Vector6d::Constant(0.03),
      Vector6d::Constant(a.k), diag(Vector6d::Constant(a.d)), Vector6d::Constant(a.m), Vector6d::Constant(a.v),
      Vector6d::Constant(a.gain * vd), Vector6d::Constant(gain_a * ad));
    out.lag = std::max(out.lag, xd - a.x);
    out.overrun = std::max(out.overrun, a.x - length);
    a.v += dt * w[0] / true_mass;
    a.x += dt * a.v;
  }
  return out;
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
    const Vector6d with = tt::impedance_wrench(R, s.e, s.clip, s.clip0, s.k, diag(s.d), s.v, Vector6d::Zero());
    const Vector6d without = tf::impedance_wrench(R, s.e, true, s.clip, s.k, diag(s.d), s.v);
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
      tf::to_task(s.R, tt::impedance_wrench(s.R, s.e, s.clip, s.clip0, s.k, diag(s.d), s.v, s.vd));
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

TEST(InertiaTerm, OffIsTheLawWithoutItBitForBit) {
  std::mt19937 gen(13);
  for (int n = 0; n < 2000; ++n) {
    const Draw s = draw(gen);
    const Vector6d want = without_inertia_term(s);
    const Vector6d no_term = tt::impedance_wrench(s.R, s.e, s.clip, s.clip0, s.k, diag(s.d), s.v, s.vd);
    const Vector6d no_acceleration = with_inertia_term(s, Vector6d::Constant(10.0), Vector6d::Zero());
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(no_term[i], want[i]) << "draw " << n << " axis " << i;
      EXPECT_EQ(no_acceleration[i], want[i]) << "draw " << n << " axis " << i;
    }
  }
}

TEST(InertiaTerm, SmoothTargetFollowedWithoutLagAndWithoutOverrun) {
  // 60 mm in 0.6 s, at two stiffnesses. The largest acceleration, 0.96 m/s^2, needs 13.6 N of the bound's 18 N
  // at 600 N/m.
  for (const double k : {600.0, 900.0}) {
    Axis a = axis(1.0, 1.0);
    a.k = k;
    a.d = 2.0 * std::sqrt(k * a.m);
    const Following velocity_only = follow(a, a.m, 0.0, 0.06, 0.6), full = follow(a, a.m, 1.0, 0.06, 0.6);
    EXPECT_GT(velocity_only.overrun, 0.002);
    EXPECT_LT(full.overrun, 0.0002);
    EXPECT_LT(full.lag, 0.0002);
  }
}

TEST(InertiaTerm, BetterThanNoneWithTheMassWrongBy40Percent) {
  const Axis a = axis(1.0, 1.0);
  for (const double ratio : {0.6, 1.4}) {
    const Following none = follow(a, ratio * a.m, 0.0, 0.06, 0.6), full = follow(a, ratio * a.m, 1.0, 0.06, 0.6);
    EXPECT_LT(full.overrun, 0.6 * none.overrun) << ratio;
    EXPECT_LT(full.lag, 0.8 * none.lag) << ratio;
  }
}

TEST(InertiaTerm, ForceBoundHoldsWithIt) {
  std::mt19937 gen(17);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int reached = 0;
  for (int n = 0; n < 20000; ++n) {
    Draw s = draw(gen);
    if (n % 2) {
      s.v.setZero();  // blocked
    }
    Vector6d m, ad;
    for (int i = 0; i < 6; ++i) {
      m[i] = 10.0 + 9.0 * u(gen);
      ad[i] = 5.0 * u(gen);
    }
    const Vector6d w = tf::to_task(s.R, with_inertia_term(s, m, ad)), v = tf::to_task(s.R, s.v);
    for (int i = 0; i < 6; ++i) {
      const double box = s.k[i] * s.clip[i];
      EXPECT_LE(w[i], box + s.d[i] * std::max(-v[i], 0.0) + 1e-9);
      EXPECT_GE(w[i], -box - s.d[i] * std::max(v[i], 0.0) - 1e-9);
      reached += std::abs(std::abs(w[i]) - box) < 1e-9;
    }
  }
  EXPECT_GT(reached, 1000);
}

TEST(InertiaTerm, ScaledByMassAndClipShareAlongTheTaskAxes) {
  std::mt19937 gen(19);
  for (int n = 0; n < 200; ++n) {
    Draw s = draw(gen);
    s.e.setZero();
    s.v.setZero();
    s.vd.setZero();
    Vector6d m, ad_task;
    m << 12.0, 5.0, 7.0, 0.4, 0.6, 0.1;
    ad_task << 0.05, -0.05, 0.04, 0.5, -0.5, 0.5;
    const Vector6d w = tf::to_task(s.R, with_inertia_term(s, m, tf::from_task(s.R, ad_task)));
    const Vector6d want = tt::clip_share(s.clip, s.clip0).cwiseProduct(m.cwiseProduct(ad_task));
    EXPECT_LT((w - want).norm(), 1e-12);  // and none across the axis of motion
  }
}
