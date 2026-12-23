#pragma once

/**
 * @file target_twist.hpp
 * @brief The velocity-error and inertia terms of the Cartesian impedance law, F = K e + D (xd_d - xd) + M xdd_d, bounded
 * so that the spring, the target's velocity and its acceleration together never push harder than the clipped spring alone
 * can. Free functions on fixed-size Eigen types, testable without ros2_control.
 *
 * Per axis i of the frame the stiffness, damping and clip are read in (the law's own frame, or the task frame T):
 *     c = clip_i,  s_i = min(1, c / c0_i)^2,  c0_i the controller's configured clip,
 *     f_i = k_i clamp(e_i, -c, c) + d_i s_i vd_i + m_i s_i ad_i,
 *           (vd, ad: the target's twist and acceleration, each times its feed-forward gain; m_i: the effective mass)
 *     w_i = clamp(f_i, -k_i c - d_i max(-v_i, 0), k_i c + d_i max(v_i, 0)) - d_i v_i
 * As the error nears the clip in the target's direction, the spring takes the whole of k_i c and the velocity term gives
 * way one for one. With vd = 0 and ad = 0 the clamp is never reached and w is the plain law, bit for bit.
 *
 * The inertia term is the force that gives the mass m_i the target's acceleration. Without it the spring has to give it,
 * so an arm that follows the whole of the target's velocity (gain 1) lags as the target speeds up and overruns as it
 * stops; with it, and the true mass, the error stays zero in free space. m_i is the diagonal of the operational-space
 * inertia, the mass the damping ratio is taken on. The couplings between the axes are left out: they would push across the
 * direction of motion, and there the motion may be constrained.
 * The term assumes that the arm can follow. Where a contact stops it, the term is a force on the contact, within the bound.
 *
 * Bound. Take the push toward + (the other side by symmetry).
 *   v_i >= 0 (at rest against a contact, or moving toward +): w_i <= k_i c + d_i v_i - d_i v_i = k_i c.
 *   v_i <  0 (pushed back):                                   w_i <= k_i c + d_i |v_i|, the plain law's own maximum there.
 * The plain law reaches k_i c at v_i = 0, so its largest force on every axis is not exceeded. The forces an arm at rest
 * can make fill the same box of half sides k_i c as without the term, so no oblique direction gains either. A clip lowered
 * while running lowers k_i c, and the bound with it, on the same cycle.
 *
 * The bound holds for every vd and ad, so for every s_i: s is not needed for it. s is there for the arrival: a clip below the
 * configured one means a contact is being capped or expected, and a slower arm meets it softer. It is a square so that
 * the term is all but gone at a deep cap (5 mm of 30 mm: 0.03) and little changed by a small one (27 mm: 0.81).
 *
 * The allowance d_i v_i is what lets the arm keep up: a clamp at k_i c alone would leave the speed ceiling k_i c / d_i
 * (600 N/m, 0.03 m, 184 N s/m: 98 mm/s) in place. It is gone on the cycle a contact stops the arm.
 */

#include <algorithm>

#include <Eigen/Core>

#include "crisp_controllers/utils/task_frame.hpp"

namespace crisp_controllers {
namespace target_twist {

using task_frame::Vector6d;

/** @brief A twist given in the base frame, in the law's frame (the tool's with law_in_tool, else the base's). */
inline Vector6d in_law_frame(const Vector6d & twist_base, bool law_in_tool, const Eigen::Matrix3d & R_base_tool) {
  return law_in_tool ? task_frame::to_task(R_base_tool, twist_base) : twist_base;
}

/** @brief s = min(1, clip in force / configured clip)^2 per axis; 0 where the configured clip is 0. */
inline Vector6d clip_share(const Vector6d & max_delta, const Vector6d & configured_delta) {
  Vector6d s;
  for (int i = 0; i < 6; ++i) {
    const double r = configured_delta[i] > 0.0 ? std::min(max_delta[i] / configured_delta[i], 1.0) : 0.0;
    s[i] = r * r;
  }
  return s;
}

/**
 * @brief The impedance wrench with the velocity error and the inertia term, in the law frame.
 * @param R the axes the values are read along, in the law frame (identity: the law's own)
 * @param error_law the pose error in the law frame
 * @param max_delta the six clips in force (m, rad)
 * @param configured_delta the six clips of the controller's parameters (a zero one: no velocity or inertia
 * term on that axis)
 * @param k the six stiffness values
 * @param d the six damping values
 * @param m the six effective masses (kg, kg m^2) along and about the axes of R
 * @param twist_law the end effector's twist J dq in the law frame
 * @param target_twist_law the target's twist in the law frame, times the feed-forward gain
 * @param target_acceleration_law the target's acceleration in the law frame, times its feed-forward gain
 * @param error_task_out if given, the clipped error along the axes of R
 */
inline Vector6d impedance_wrench(
  const Eigen::Matrix3d & R, const Vector6d & error_law, const Vector6d & max_delta, const Vector6d & configured_delta,
  const Vector6d & k, const Vector6d & d, const Vector6d & m, const Vector6d & twist_law,
  const Vector6d & target_twist_law, const Vector6d & target_acceleration_law, Vector6d * error_task_out = nullptr) {
  const Vector6d e = task_frame::clip(task_frame::to_task(R, error_law), max_delta);
  if (error_task_out != nullptr) {
    *error_task_out = e;
  }
  const Vector6d v = task_frame::to_task(R, twist_law);
  const Vector6d spring_max = k.cwiseProduct(max_delta);
  const Vector6d upper = spring_max + d.cwiseProduct(v.cwiseMax(0.0));
  const Vector6d lower = -spring_max + d.cwiseProduct(v.cwiseMin(0.0));
  const Vector6d s = clip_share(max_delta, configured_delta);
  const Vector6d vd = s.cwiseProduct(task_frame::to_task(R, target_twist_law));
  const Vector6d ad = s.cwiseProduct(task_frame::to_task(R, target_acceleration_law));
  const Vector6d drive = k.cwiseProduct(e) + d.cwiseProduct(vd) + m.cwiseProduct(ad);
  const Vector6d w = drive.cwiseMax(lower).cwiseMin(upper) - d.cwiseProduct(v);
  return task_frame::from_task(R, w);
}

/** @brief The same without the inertia term. */
inline Vector6d impedance_wrench(
  const Eigen::Matrix3d & R, const Vector6d & error_law, const Vector6d & max_delta, const Vector6d & configured_delta,
  const Vector6d & k, const Vector6d & d, const Vector6d & twist_law, const Vector6d & target_twist_law,
  Vector6d * error_task_out = nullptr) {
  return impedance_wrench(
    R, error_law, max_delta, configured_delta, k, d, Vector6d::Zero(), twist_law, target_twist_law, Vector6d::Zero(),
    error_task_out);
}

}  // namespace target_twist
}  // namespace crisp_controllers
