#pragma once

/**
 * @file task_frame.hpp
 * @brief A task frame for the Cartesian impedance law: the six stiffness values, damping values and error clips
 * read along and about the axes of an arbitrary frame instead of the law's own (the tool's under use_local_jacobian,
 * the base's otherwise). Free functions on fixed-size Eigen types (no heap allocation), testable without ros2_control.
 *
 * Conventions.
 *   * A frame command is (reference F, unit quaternion q), F = "tool" (the end effector frame) or "base" (the frame the
 *     controller's target pose and its model are expressed in). q rotates F into the task frame T: R_FT = R(q) has the
 *     task axes x_T, y_T, z_T as its columns, written in F's coordinates (a vector with task coordinates v_T has F
 *     coordinates R_FT v_T). Hamilton product, q_AC = q_AB * q_BC.
 *   * The law works in frame L (L = tool with use_local_jacobian, L = base otherwise); R_BE is the end effector's
 *     orientation in the base (pinocchio's oMf rotation). R = R_LT, the task axes in L's coordinates:
 *        F tool, L tool: R = R(q)              F base, L tool: R = R_BE^T R(q)  (recomputed every cycle)
 *        F base, L base: R = R(q)              F tool, L base: R = R_BE R(q)    (recomputed every cycle)
 *     A base-referenced frame therefore stays fixed in the base while the hand turns, a tool-referenced one turns with it.
 *   * With Rbar = blkdiag(R, R) (one rotation for the translational and the rotational triplets) and e_L, v_L the law's
 *     6-vector pose error and twist (J dq) in L:
 *        e_T = Rbar^T e_L,  e_T <- clamp(e_T, -clip, clip) per task axis,  v_T = Rbar^T v_L,
 *        w_T = k o e_T - D_T v_T  (o: per-axis product),  w_L = Rbar w_T,  tau = J_L^T w_L  (as before).
 *     The stiffness seen in L is Rbar diag(k) Rbar^T, symmetric, with eigenvalues k and eigenvectors the task axes.
 *     D_T is the damping matrix along and about the task axes, diagonal for the per-axis design (utils/damping_design.hpp),
 *     from the inertia along the task axes, Rbar^T Lambda_L Rbar.
 *     R = I gives exactly the law without a task frame.
 *
 * Worked example. Tool tilted 30 deg about the base y axis (R_BE = Ry(30 deg)), task frame = the base (frame_id "base",
 * q = identity), k = (600, 150, 150) N/m, law in the tool. R = Ry(30 deg)^T: the task x axis (base x) has tool
 * coordinates (cos 30, 0, sin 30) = (0.866, 0, 0.5). A 1 mm displacement of the target along base x is e_L =
 * (0.866, 0, 0.5) mm, e_T = (1, 0, 0) mm, w_T = (0.6, 0, 0) N, w_L = (0.520, 0, 0.300) N in the tool, which is (0.6, 0,
 * 0) N in the base. The stiff direction is the base's x axis (horizontal) whatever the tilt. Without the task frame (or
 * with "tool" and identity) the stiff direction is the tool's x axis, which in the base is (cos 30, 0, -sin 30): 30 deg
 * below the horizontal.
 *
 * Frame rate limit. Under a standing error e a frame turned by theta changes the spring force by at most
 * (k_max - k_min) sin(theta) |e| (k_max, k_min: the largest and smallest of the three values of the triplet); a frame
 * that turns at omega changes it at most at (k_max - k_min) omega |e| per second.
 */

#include <algorithm>
#include <cmath>
#include <string>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace crisp_controllers {
namespace task_frame {

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

/** @brief The frame a task frame command is given relative to. */
enum class Reference : int { kTool = 0, kBase = 1 };

/** @brief A quaternion with a smaller norm is refused (zero or garbage), not normalised. */
constexpr double kMinQuaternionNorm = 1e-6;

/** @brief "tool" or "base" (exactly); false for anything else. */
inline bool parse_reference(const std::string & frame_id, Reference & out) {
  if (frame_id == "tool") {
    out = Reference::kTool;
    return true;
  }
  if (frame_id == "base") {
    out = Reference::kBase;
    return true;
  }
  return false;
}

/** @brief Four finite numbers with norm >= kMinQuaternionNorm, normalised into out; false (out untouched) otherwise. */
inline bool normalise_quaternion(double x, double y, double z, double w, Eigen::Quaterniond & out) {
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(w)) {
    return false;
  }
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  if (!(n >= kMinQuaternionNorm)) {
    return false;
  }
  out = Eigen::Quaterniond(w / n, x / n, y / n, z / n);
  return true;
}

/**
 * @brief Turn `state` toward `target` by at most `max_angle` rad along the shortest arc. Returns `target` itself when it
 * is within reach (so a frame that has arrived is exactly the command), `state` when max_angle <= 0.
 */
inline Eigen::Quaterniond slew_toward(
  const Eigen::Quaterniond & state, const Eigen::Quaterniond & target, double max_angle) {
  const double angle = state.angularDistance(target);
  if (!(angle > max_angle)) {
    return target;
  }
  if (!(max_angle > 0.0)) {
    return state;
  }
  Eigen::Quaterniond out = state.slerp(max_angle / angle, target);
  out.normalize();
  return out;
}

/** @brief The same frame relative to another reference: q_BT = q_BE q_ET, q_ET = q_BE^-1 q_BT (q_BE: tool in base). */
inline Eigen::Quaterniond change_reference(
  const Eigen::Quaterniond & q_ref_task, Reference from, Reference to, const Eigen::Quaterniond & q_base_tool) {
  if (from == to) {
    return q_ref_task;
  }
  Eigen::Quaterniond out =
    (to == Reference::kBase) ? q_base_tool * q_ref_task : q_base_tool.conjugate() * q_ref_task;
  out.normalize();
  return out;
}

/** @brief R = R_LT: the task axes (columns) in the law frame's coordinates (see the conventions above). */
inline Eigen::Matrix3d task_axes_in_law_frame(
  const Eigen::Quaterniond & q_ref_task, Reference ref, bool law_in_tool,
  const Eigen::Matrix3d & R_base_tool) {
  const Eigen::Matrix3d R_ref_task = q_ref_task.toRotationMatrix();
  if (law_in_tool) {
    return ref == Reference::kTool ? R_ref_task : Eigen::Matrix3d(R_base_tool.transpose() * R_ref_task);
  }
  return ref == Reference::kBase ? R_ref_task : Eigen::Matrix3d(R_base_tool * R_ref_task);
}

/** @brief True when R is exactly the identity: the task-frame law would be the plain law, which then runs instead. */
inline bool is_identity(const Eigen::Matrix3d & R) {
  return R == Eigen::Matrix3d::Identity();
}

/** @brief v_T = Rbar^T v_L (law frame to task frame, translational and rotational parts alike). */
inline Vector6d to_task(const Eigen::Matrix3d & R, const Vector6d & v_law) {
  Vector6d out;
  out.head<3>() = R.transpose() * v_law.head<3>();
  out.tail<3>() = R.transpose() * v_law.tail<3>();
  return out;
}

/** @brief v_L = Rbar v_T (task frame back to the law frame). */
inline Vector6d from_task(const Eigen::Matrix3d & R, const Vector6d & v_task) {
  Vector6d out;
  out.head<3>() = R * v_task.head<3>();
  out.tail<3>() = R * v_task.tail<3>();
  return out;
}

/** @brief A_T = Rbar^T A_L Rbar (an operational-space inertia or its inverse, along the task axes). */
inline Matrix6d matrix_to_task(const Eigen::Matrix3d & R, const Matrix6d & A_law) {
  Matrix6d Rbar = Matrix6d::Zero();
  Rbar.topLeftCorner<3, 3>() = R;
  Rbar.bottomRightCorner<3, 3>() = R;
  return Rbar.transpose() * A_law * Rbar;
}

/** @brief Rbar diag(values) Rbar^T: the stiffness the task-frame law presents in the law frame. */
inline Matrix6d matrix_from_task_diagonal(const Eigen::Matrix3d & R, const Vector6d & values) {
  Matrix6d Rbar = Matrix6d::Zero();
  Rbar.topLeftCorner<3, 3>() = R;
  Rbar.bottomRightCorner<3, 3>() = R;
  return Rbar * values.asDiagonal() * Rbar.transpose();
}

/** @brief Per-axis clamp to [-max_delta, max_delta], as the plain law does on its own axes. */
inline Vector6d clip(const Vector6d & e, const Vector6d & max_delta) {
  return e.cwiseMax(-max_delta).cwiseMin(max_delta);
}

/**
 * @brief The impedance wrench in the law frame: w_L = Rbar (k o clip(Rbar^T e_L) - D (Rbar^T v_L)).
 * @param R the task axes in the law frame (R_LT)
 * @param error_law the pose error in the law frame (unclipped)
 * @param limit_error clip along the task axes (the controller's limit_error)
 * @param max_delta the six clips along and about the task axes (m, rad)
 * @param k the six stiffness values along and about the task axes
 * @param D the damping matrix along and about the task axes
 * @param twist_law the end effector's twist J dq in the law frame
 * @param error_task_out if given, the clipped error along the task axes
 */
inline Vector6d impedance_wrench(
  const Eigen::Matrix3d & R, const Vector6d & error_law, bool limit_error, const Vector6d & max_delta,
  const Vector6d & k, const Matrix6d & D, const Vector6d & twist_law, Vector6d * error_task_out = nullptr) {
  Vector6d e_task = to_task(R, error_law);
  if (limit_error) {
    e_task = clip(e_task, max_delta);
  }
  if (error_task_out != nullptr) {
    *error_task_out = e_task;
  }
  const Vector6d v_task = to_task(R, twist_law);
  const Vector6d w_task = k.cwiseProduct(e_task) - D * v_task;
  return from_task(R, w_task);
}

/**
 * @brief The commanded task frame and the frame in use, which follows the command at a bounded rate.
 *
 * `cmd_*` is the last valid command; `ref`, `q` the frame in use. Each cycle `step` first re-expresses the frame in
 * use in the command's reference if they differ (continuous at that instant: same frame, other reference), then
 * turns it toward the command by at most max_angle. Starts at identity relative to the tool: the plain law.
 */
struct TaskFrameState {
  Reference cmd_ref = Reference::kTool;
  Eigen::Quaterniond cmd_q = Eigen::Quaterniond::Identity();
  Reference ref = Reference::kTool;
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();

  void reset() {
    cmd_ref = ref = Reference::kTool;
    cmd_q = q = Eigen::Quaterniond::Identity();
  }

  void command(Reference r, const Eigen::Quaterniond & q_cmd) {
    cmd_ref = r;
    cmd_q = q_cmd;
  }

  void step(double max_angle, const Eigen::Quaterniond & q_base_tool) {
    if (ref != cmd_ref) {
      q = change_reference(q, ref, cmd_ref, q_base_tool);
      ref = cmd_ref;
    }
    q = slew_toward(q, cmd_q, max_angle);
  }
};

}  // namespace task_frame
}  // namespace crisp_controllers
