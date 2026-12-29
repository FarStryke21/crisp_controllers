#pragma once

/**
 * @file energy_tank.hpp
 * @brief An energy tank for the Cartesian impedance law: a change of the applied stiffness, of the frame it is read in or
 * of the error clip that adds energy to the virtual spring is paid from a store that only the damping fills. Free
 * functions and one small class on fixed-size Eigen types (no heap allocation), testable without ros2_control.
 *
 * Spring energy. The spring's six forces along and about the axes of the frame in use, seen from the base (rotation R),
 * are k_i clamp(e_i, -c_i, c_i), with e = Rbar^T e_B the pose error along those axes. The energy of that force is
 *     V(R, k, c; e_B) = sum_i k_i a_i (|e_i| - a_i / 2),   a_i = min(|e_i|, c_i),
 * k_i e_i^2 / 2 within the clip and linear beyond it. Without a clip it is e^T K e / 2 with K = Rbar diag(k) Rbar^T.
 * A change of gains at the error e_B adds dV = V(new; e_B) - V(old; e_B): for K alone, e^T (K_new - K_old) e / 2.
 * Translation and rotation share one budget. A frame that turns with the hand turns the matrix in the base, and is
 * charged for it like a commanded turn.
 *
 * The gate (admit). With the budget B, the store's level at this cycle:
 *   1. dV of the whole change <= B: all of it passes. If dV > 0 it is paid, if dV <= 0 nothing is given back.
 *   2. Otherwise (a hold), with V_0 the energy of the gains in force:
 *      a. every stiffness and every force limit f_i = k_i c_i that falls, falls as asked (V falls with each of them,
 *         so a fall costs nothing; how fast the stiffness falls is the business of whoever asks for it);
 *      b. the frame turns along the geodesic by the largest fraction that keeps V <= V_0 + B;
 *      c. the stiffnesses and force limits that rise go the largest common fraction s of their way with V <= V_0 + B.
 *         V rises with each of them, so s is unique.
 *      Both fractions are found by kBisections halvings, and the end kept is the one within the budget. Along a turn V may
 *      cross the budget more than once; then what is found is one of the crossings, not always the last. What is left is
 *      asked for again on the next cycle. No more than B is paid, so no cycle adds more than the store holds, and the
 *      store never holds more than its ceiling.
 * Force limits, not clips, are interpolated: with k and c both linear, a change from 100 N/m at 60 mm to 500 N/m at 12 mm
 * (6 N at both ends) would pass through 10.8 N. The clip c = f / k lies between its two ends, whatever part has passed.
 * The matrix keeps the eigenvalues k_i, each between its old and its requested value, on orthogonal axes, so it stays
 * symmetric and positive definite where both ends are.
 *
 * Filling (DampingWork). The law's force besides the spring, f_d = D (u - v) + m a, is a damper between the arm (velocity v)
 * and a point that moves at u, the share of the target's velocity that the law passes on (0 without a target twist), plus
 * the inertia term; D is the damping matrix, symmetric and positive semi-definite, diagonal for the per-axis design. Where
 * the law's force bound cuts the target's terms, it cuts them by one factor per axis; u is the velocity left, the target's
 * velocity times those factors. For a full D the force the bound leaves on an axis is then not exactly D (u - v): the
 * difference is counted with the inertia term, as a force of the operator's. The damper turns (u - v)^T D (u - v) into
 * heat. This is the power counted, for this reason. Let the operator's power be what the target does at the far ends of
 * the two elements, f_s v_target + f_d u (and the inertia term's m a v). Then
 *     power into the arm + dV/dt = operator's power + (energy added by gain changes) - (u - v)^T D (u - v),
 * so if gain changes are paid from that heat, the arm and its spring never receive more than the operator put in, plus the
 * tank's initial level. The controller starts the store full at its ceiling (energy_tank.start_full): one release of the
 * ceiling at once is accepted, at any time, and never more; or empty, so that every change is paid by heat first. v^T D v would be wrong: an arm that moves with its target loses nothing in the damper, yet
 * v^T D v is large. (v_target - v)^T D (v_target - v) would be wrong where the law passes on only a share of the target's velocity.
 * The force is held over a cycle while v changes, so the heat of a cycle is f_d . (u - (v_n + v_n+1) / 2) dt: it is counted
 * one cycle later, when v_n+1 is known. A cycle in which the held force works the other way counts as a debt, which later
 * heat pays off before the tank sees any. So the total credited never falls and never exceeds the damper's.
 */

#include <algorithm>
#include <cmath>
#include <optional>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "crisp_controllers/utils/task_frame.hpp"

namespace crisp_controllers {
namespace energy_tank {

using task_frame::Vector6d;

/** @brief Halvings per fraction: to 1e-9 of the change. At most two fractions are sought in a cycle. */
constexpr int kBisections = 30;

/** @brief The gains of the law: axes in the base, stiffness and clip along and about them. */
struct Gains {
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();  ///< rotates the base into the axes the values are read along
  Vector6d k = Vector6d::Zero();                          ///< N/m, N m/rad
  Vector6d clip = Vector6d::Zero();                       ///< m, rad
};

/** @brief V(R, k, c; e_B) in J, for the unclipped pose error in the base. */
inline double spring_energy(const Gains & g, const Vector6d & error_base) {
  const Vector6d e = task_frame::to_task(g.q.toRotationMatrix(), error_base).cwiseAbs();
  const Vector6d a = e.cwiseMin(g.clip);
  return (g.k.array() * a.array() * (e.array() - 0.5 * a.array())).sum();
}

/** @brief What the gate let through. */
struct Admission {
  Gains gains;           ///< the gains to apply
  double paid = 0.0;     ///< J, the energy they add, never negative
  double pending = 0.0;  ///< the share of the turn or of the rise, the larger, that did not pass (0: all passed)
  bool held() const { return pending > 0.0; }
};

/** @brief The largest s in [0, 1] with within(s), to 2^-kBisections, for a condition that holds at 0 and fails once. */
template <typename Condition>
double largest_fraction(const Condition & within) {
  if (within(1.0)) {
    return 1.0;
  }
  double lo = 0.0, hi = 1.0;
  for (int i = 0; i < kBisections; ++i) {
    const double mid = 0.5 * (lo + hi);
    (within(mid) ? lo : hi) = mid;
  }
  return lo;
}

/**
 * @brief The part of a requested change of gains that `budget` J can pay for (see the file comment).
 * @param in_force the gains applied on the last cycle
 * @param requested the gains asked for on this one
 * @param error_base the unclipped pose error in the base on this cycle
 * @param budget J, not negative
 * An energy that is not finite (an error or a request that is not) lets nothing pass.
 */
inline Admission admit(const Gains & in_force, const Gains & requested, const Vector6d & error_base, double budget) {
  Admission out;
  const double v0 = spring_energy(in_force, error_base);
  const double added = spring_energy(requested, error_base) - v0;
  if (!std::isfinite(added)) {
    out.gains = in_force;
    out.pending = 1.0;
    return out;
  }
  if (added <= budget) {
    out.gains = requested;
    out.paid = std::max(added, 0.0);
    return out;
  }

  const auto within = [&](const Gains & g) { return spring_energy(g, error_base) - v0 <= budget; };
  const Vector6d f0 = in_force.k.cwiseProduct(in_force.clip), f1 = requested.k.cwiseProduct(requested.clip);
  const Vector6d k_low = in_force.k.cwiseMin(requested.k), f_low = f0.cwiseMin(f1);
  const auto risen = [&](const Eigen::Quaterniond & q, double s) {
    Gains g;
    g.q = q;
    if (s >= 1.0) {
      g.k = requested.k;
      g.clip = requested.clip;
      return g;
    }
    g.k = k_low + s * (requested.k - k_low);
    const Vector6d f = f_low + s * (f1 - f_low);
    for (int i = 0; i < 6; ++i) {
      const double lo = std::min(in_force.clip[i], requested.clip[i]), hi = std::max(in_force.clip[i], requested.clip[i]);
      // At zero stiffness the clip has no effect; it is then the requested one.
      g.clip[i] = g.k[i] > 0.0 ? std::clamp(f[i] / g.k[i], lo, hi) : requested.clip[i];
    }
    return g;
  };
  const auto turned = [&](double s) {
    return s >= 1.0 ? requested.q : Eigen::Quaterniond(in_force.q.slerp(s, requested.q).normalized());
  };

  const double turn = largest_fraction([&](double s) { return within(risen(turned(s), 0.0)); });
  const Eigen::Quaterniond q = turned(turn);
  const double rise = largest_fraction([&](double s) { return within(risen(q, s)); });
  out.gains = risen(q, rise);
  out.paid = std::max(spring_energy(out.gains, error_base) - v0, 0.0);
  out.pending = 1.0 - std::min(turn, rise);
  return out;
}

/** @brief The damping element of the law on one cycle: its force on the arm and the velocity of its far end, base frame. */
struct Damper {
  Vector6d force = Vector6d::Zero();
  Vector6d far_end = Vector6d::Zero();
};

/**
 * @brief The damping element of a wrench that the law has computed.
 * @param R the axes the values are read along, in the law's frame
 * @param R_base_law the law's frame in the base
 * @param wrench_law the law's wrench, spring included
 * @param error_task the clipped error along the axes of R
 * @param k the stiffness values
 * @param D the damping matrix along and about the axes of R
 * @param twist_law the end effector's twist
 * @param u_task the target's velocity as the law uses it before its force bound, along the axes of R
 * @param inertia_task the inertia term's force before the bound, along the axes of R
 */
inline Damper damper(
  const Eigen::Matrix3d & R, const Eigen::Matrix3d & R_base_law, const Vector6d & wrench_law, const Vector6d & error_task,
  const Vector6d & k, const task_frame::Matrix6d & D, const Vector6d & twist_law, const Vector6d & u_task,
  const Vector6d & inertia_task) {
  const Vector6d v = task_frame::to_task(R, twist_law);
  const Vector6d drive = task_frame::to_task(R, wrench_law) - k.cwiseProduct(error_task) + D * v;
  const Vector6d unbounded = D * u_task + inertia_task;
  Vector6d u;
  for (int i = 0; i < 6; ++i) {
    const double share = unbounded[i] != 0.0 ? std::clamp(drive[i] / unbounded[i], 0.0, 1.0) : 1.0;
    u[i] = share * u_task[i];
  }
  const Vector6d force = D * (u - v);
  Damper out;
  out.force = task_frame::from_task(R_base_law, task_frame::from_task(R, force));
  out.far_end = task_frame::from_task(R_base_law, task_frame::from_task(R, u));
  return out;
}

/** @brief The heat of the sampled damping element, cycle by cycle (see the file comment). */
class DampingWork {
public:
  void reset() {
    last_.reset();
    debt_ = 0.0;
  }

  /**
   * @brief The heat to credit for the cycle that ends now, in J, never negative; then `damper` is the next cycle's.
   * @param twist_base the end effector's twist now
   * @param dt the length of a cycle in s
   */
  double step(const Vector6d & twist_base, const Damper & damper, double dt) {
    double credit = 0.0;
    if (last_) {
      const Vector6d mean = 0.5 * (last_->twist + twist_base);
      const double heat = dt * last_->damper.force.dot(last_->damper.far_end - mean);
      if (std::isfinite(heat)) {
        credit = std::max(heat - debt_, 0.0);
        debt_ = std::max(debt_ - heat, 0.0);
      }
    }
    last_ = Cycle{damper, twist_base};
    return credit;
  }

private:
  struct Cycle {
    Damper damper;
    Vector6d twist;
  };
  std::optional<Cycle> last_;
  double debt_ = 0.0;
};

/** @brief The store: level in [0, ceiling], and the gains in force. */
class EnergyTank {
public:
  /** @brief Empty of history, at `initial`. The first request is taken as the gains in force, without payment. */
  void reset(double initial, double ceiling) {
    ceiling_ = std::max(ceiling, 0.0);
    level_ = std::clamp(initial, 0.0, ceiling_);
    in_force_.reset();
    added_ = credited_ = 0.0;
  }

  /** @brief Credits heat, a number that is not negative; what is above the ceiling is lost. */
  void fill(double heat) {
    if (heat > 0.0) {
      credited_ += heat;
      level_ = std::min(level_ + heat, ceiling_);
    }
  }

  /** @brief The gains to apply on this cycle, paid for. */
  Admission request(const Gains & requested, const Vector6d & error_base) {
    Admission out;
    if (in_force_) {
      out = admit(*in_force_, requested, error_base, level_);
    } else {
      out.gains = requested;
    }
    in_force_ = out.gains;
    level_ = std::max(level_ - out.paid, 0.0);
    added_ += out.paid;
    return out;
  }

  double level() const { return level_; }
  /** @brief J, what gain changes have added since reset. */
  double added() const { return added_; }
  /** @brief J, the heat credited since reset, what the ceiling turned away included. */
  double credited() const { return credited_; }

private:
  double level_ = 0.0, ceiling_ = 0.0;
  double added_ = 0.0, credited_ = 0.0;
  std::optional<Gains> in_force_;
};

}  // namespace energy_tank
}  // namespace crisp_controllers
