#pragma once

/**
 * @file compliance_centre.hpp
 * @brief The centre of compliance of the Cartesian impedance law (Lead, Yield method, section "Centre of compliance: the
 * connector", eq. rcc): the stiffness, damping and clip given at a point c fixed in the tool, offset r from the tool point,
 * instead of at the tool point. Free functions on fixed-size Eigen types, testable without ros2_control.
 *
 * A small displacement (dp, dtheta) of the tool point moves the centre by dp + dtheta x r, and a wrench (f, m) at the
 * centre is felt at the tool point with the moment r x f added:
 *     e_c = A e,   w_tool = A^T w_c,   A = [[I, -[r]x], [0, I]],
 * so a stiffness K_c at the centre is, at the tool point, the congruence
 *     K_tool = A^T K_c A = [[K_t, -K_t [r]x], [[r]x K_t, K_r - [r]x K_t [r]x]],
 * symmetric and positive definite whenever K_c is. A lateral force at the centre then shifts it without a tilt, and a
 * moment about it tilts it about itself: the remote centre of compliance, in software.
 *
 * The law at the centre is the plain law on the centre point. Its Jacobian is A J (the twist of the centre is A J dq), its
 * error A e, and its torque J^T A^T w_c = (A J)^T w_c; its operational-space inertia (A J M^-1 J^T A^T)^-1 = A^-T Lambda
 * A^-1 follows from that Jacobian, and with it every design of the damping (the modal design is the same matrix whichever
 * point it is computed at, A^T D_c A = D_tool; the per-axis design is per axis along the task axes at the centre), the
 * clip (along the task axes at the centre), the target twist's bound and the energy tank's spring and heat. With r = 0, A
 * is the identity and the controller skips the change: the law is the one without a centre, bit for bit.
 *
 * Worked example. r = 6 cm along the tool's z, K_t = diag(50, 50, 500) N/m, K_r = 0.5 N m/rad about every axis. At the
 * tool point the stiffness against a lateral shift along x is 50 N/m, coupled to the tilt about y by -K_t [r]x: 50 x 0.06 =
 * 3 N/rad, and the tilt about y sees 0.5 + 50 x 0.06^2 = 0.68 N m/rad. A 1 N force along x at the tip is (1 N, 0.06 N m)
 * at the tool point, and K_tool^-1 of it is a 20 mm shift along x and no tilt.
 */

#include <Eigen/Core>

#include "crisp_controllers/utils/task_frame.hpp"

namespace crisp_controllers {
namespace compliance_centre {

using task_frame::Matrix6d;
using task_frame::Vector6d;

/** @brief [r]x, the cross product with r as a matrix: [r]x v = r x v. */
inline Eigen::Matrix3d skew(const Eigen::Vector3d & r) {
  Eigen::Matrix3d s;
  s << 0.0, -r.z(), r.y(),
       r.z(), 0.0, -r.x(),
       -r.y(), r.x(), 0.0;
  return s;
}

/** @brief A, the map of a tool-point displacement or twist to the centre's. */
inline Matrix6d displacement_map(const Eigen::Vector3d & r) {
  Matrix6d A = Matrix6d::Identity();
  A.topRightCorner<3, 3>() = -skew(r);
  return A;
}

/** @brief A v = (v - r x w, w): a displacement or twist (v, w) of the tool point, at the centre. */
inline Vector6d at_centre(const Eigen::Vector3d & r, const Vector6d & v) {
  Vector6d out = v;
  out.head<3>() -= r.cross(v.tail<3>());
  return out;
}

/** @brief A^-1 u = (u + r x w, w): a twist of the centre, at the tool point. */
inline Vector6d velocity_at_tool(const Eigen::Vector3d & r, const Vector6d & u) {
  Vector6d out = u;
  out.head<3>() += r.cross(u.tail<3>());
  return out;
}

/** @brief A^T w = (f, m + r x f): a wrench at the centre, at the tool point. */
inline Vector6d wrench_at_tool(const Eigen::Vector3d & r, const Vector6d & w) {
  Vector6d out = w;
  out.tail<3>() += r.cross(w.head<3>());
  return out;
}

/** @brief A J: the Jacobian of the centre from the tool point's, both in the same frame as r. */
template <typename Jacobian>
Jacobian jacobian_at_centre(const Eigen::Vector3d & r, const Jacobian & J) {
  Jacobian out = J;
  out.topRows(3) -= skew(r) * J.bottomRows(3);
  return out;
}

/** @brief K_tool = A^T K_c A, eq. rcc. */
inline Matrix6d stiffness_at_tool(const Eigen::Vector3d & r, const Matrix6d & K_centre) {
  const Matrix6d A = displacement_map(r);
  return A.transpose() * K_centre * A;
}

/** @brief The centre in the law's frame from the centre in the tool (the tool's with law_in_tool, else the base's). */
inline Eigen::Vector3d in_law_frame(
  const Eigen::Vector3d & r_tool, bool law_in_tool, const Eigen::Matrix3d & R_base_tool) {
  return law_in_tool ? r_tool : Eigen::Vector3d(R_base_tool * r_tool);
}

}  // namespace compliance_centre
}  // namespace crisp_controllers
