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
 * Centre of compliance (utils/compliance_centre.hpp). Where the gains are given at a centre c, offset r from the tool point
 * (in the base), the error is taken there, e_c = A(r) e_B, and V and W below are read on e_c: for K alone W is
 * e_B^T A^T K A e_B / 2 = e_B^T K_tool e_B / 2, the spring's energy at the full six-component stretch of the tool point
 * under the coupled stiffness. A move of the centre is a change of gains like a turn: it is charged what it adds, and on a
 * hold it moves along with the turn, by the same fraction.
 *
 * Price. A change is charged its price P. Under the clipped-spring pricing (the default) P = dV, the energy it adds. Under
 * the full-stretch pricing a rise is priced at the whole stretch between the target and the hand, not the clipped one:
 *     P = max(dV, dW),   W(R, k; e_B) = e^T K e / 2 = sum_i k_i e_i^2 / 2,
 * so a stiffness rise dk at an error e costs dk e^2 / 2 (beyond the clip more than the dk c (|e| - c / 2) it adds, since
 * the difference is dk (|e| - c)^2 / 2), and a rise of the clip, which W does not see, still costs what it adds. P >= dV
 * either way, so what follows holds for dV too. When the target runs far ahead, rises are refused more.
 *
 * The gate (admit). With the budget B, the store's level at this cycle:
 *   1. P of the whole change <= B: all of it passes. If P > 0 it is paid, if P <= 0 nothing is given back.
 *   2. Otherwise (a hold), P measured from the gains in force:
 *      a. every stiffness and every force limit f_i = k_i c_i that falls, falls as asked (V and W fall or stay with
 *         each of them, so a fall costs nothing; how fast the stiffness falls is the business of whoever asks for it);
 *      b. the frame turns along the geodesic, and the centre along the straight line, by the largest fraction that
 *         keeps P <= B;
 *      c. the stiffnesses and force limits that rise go the largest common fraction s of their way with P <= B.
 *         V and W rise with each of them, so P does and s is unique.
 *      Both fractions are found by kBisections halvings, and the end kept is the one within the budget. Along a turn P may
 *      cross the budget more than once; then what is found is one of the crossings, not always the last. What is left is
 *      asked for again on the next cycle. No more than B is paid, so no cycle adds more than the store holds, and the
 *      store never holds more than its ceiling.
 * Force limits, not clips, are interpolated: with k and c both linear, a change from 100 N/m at 60 mm to 500 N/m at 12 mm
 * (6 N at both ends) would pass through 10.8 N. The clip c = f / k lies between its two ends, whatever part has passed.
 * The matrix keeps the eigenvalues k_i, each between its old and its requested value, on orthogonal axes, so it stays
 * symmetric and positive definite where both ends are.
 *
 * Filling (DampingWork). The law's force besides the spring is g + f_a: f_a the inertia term as the law computed it, and g
 * the force the law actually applies besides the two, after its force bound. g is a damper between the arm (velocity v)
 * and a point that moves at u = v + D^-1 g; D is the damping matrix, symmetric and positive semi-definite, diagonal for the
 * per-axis design. Where the bound does not cut, g = D (u_d - v) with u_d the share of the target's velocity that the law
 * passes on (0 without a target twist), so u = u_d. The damper turns
 *     g^T (u - v) = g^T D^-1 g = (u - v)^T D (u - v)
 * into heat, a function of the force applied alone, continuous in it, and the same for a diagonal or a full D. An axis i
 * with D_ii = 0 has a zero row and column (D is positive semi-definite) and holds no damper: what force the law applies
 * there is not credited. This is the power counted, for this reason. Let the operator's power be what the target does at
 * the far ends of the elements, f_s v_target + g u (and the inertia term's f_a v). Then
 *     power into the arm + dV/dt = operator's power + (energy added by gain changes) - (u - v)^T D (u - v),
 * so if gain changes are paid from that heat, the arm and its spring never receive more than the operator put in, plus the
 * tank's initial level. The controller starts the store full at its ceiling (energy_tank.start_full): one release of the
 * ceiling at once is accepted, at any time, and never more; or empty, so that every change is paid by heat first. v^T D v
 * would be wrong: an arm that moves with its target loses nothing in the damper, yet v^T D v is large.
 * (v_target - v)^T D (v_target - v) would be wrong where the law passes on only a share of the target's velocity.
 * The force is held over a cycle while v changes, so the heat of a cycle is g . (u - (v_n + v_n+1) / 2) dt: it is counted
 * one cycle later, when v_n+1 is known. A cycle in which the held force works the other way counts as a debt, which later
 * heat pays off before the tank sees any. So the total credited never falls and never exceeds the damper's.
 */

#include <algorithm>
#include <cmath>
#include <optional>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "crisp_controllers/utils/compliance_centre.hpp"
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
  Eigen::Vector3d centre = Eigen::Vector3d::Zero();       ///< m, the centre of compliance from the tool point, in the base
};

/** @brief The error along and about the gains' axes at their centre: Rbar^T A(centre) e_B. */
inline Vector6d error_at(const Gains & g, const Vector6d & error_base) {
  return task_frame::to_task(g.q.toRotationMatrix(), compliance_centre::at_centre(g.centre, error_base));
}

/** @brief V(R, k, c; e_B) in J, for the unclipped pose error in the base. */
inline double spring_energy(const Gains & g, const Vector6d & error_base) {
  const Vector6d e = error_at(g, error_base).cwiseAbs();
  const Vector6d a = e.cwiseMin(g.clip);
  return (g.k.array() * a.array() * (e.array() - 0.5 * a.array())).sum();
}

/** @brief W(R, k; e_B) = e^T K e / 2 in J, the spring's energy at the whole stretch, for the unclipped error in the base. */
inline double stretch_energy(const Gains & g, const Vector6d & error_base) {
  return 0.5 * g.k.dot(error_at(g, error_base).cwiseAbs2());
}

/** @brief How a change of gains is priced (see the file comment). */
enum class Pricing {
  kClippedSpring,  ///< P = dV
  kFullStretch,    ///< P = max(dV, dW)
};

/** @brief What the gate let through. */
struct Admission {
  Gains gains;           ///< the gains to apply
  double paid = 0.0;     ///< J, their price, never negative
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
 * A price that is not finite (an error or a request that is not) lets nothing pass.
 */
inline Admission admit(
  const Gains & in_force, const Gains & requested, const Vector6d & error_base, double budget,
  Pricing pricing = Pricing::kClippedSpring) {
  Admission out;
  const double v0 = spring_energy(in_force, error_base), w0 = stretch_energy(in_force, error_base);
  const auto price = [&](const Gains & g) {
    const double added = spring_energy(g, error_base) - v0;
    return pricing == Pricing::kFullStretch ? std::max(added, stretch_energy(g, error_base) - w0) : added;
  };
  const double whole = price(requested);
  if (!std::isfinite(whole)) {
    out.gains = in_force;
    out.pending = 1.0;
    return out;
  }
  if (whole <= budget) {
    out.gains = requested;
    out.paid = std::max(whole, 0.0);
    return out;
  }

  const auto within = [&](const Gains & g) { return price(g) <= budget; };
  const Vector6d f0 = in_force.k.cwiseProduct(in_force.clip), f1 = requested.k.cwiseProduct(requested.clip);
  const Vector6d k_low = in_force.k.cwiseMin(requested.k), f_low = f0.cwiseMin(f1);
  const auto risen = [&](const Gains & placed, double s) {
    Gains g;
    g.q = placed.q;
    g.centre = placed.centre;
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
    Gains g;
    g.q = s >= 1.0 ? requested.q : Eigen::Quaterniond(in_force.q.slerp(s, requested.q).normalized());
    g.centre = s >= 1.0 ? requested.centre : Eigen::Vector3d(in_force.centre + s * (requested.centre - in_force.centre));
    return g;
  };

  const double turn = largest_fraction([&](double s) { return within(risen(turned(s), 0.0)); });
  const Gains placed = turned(turn);
  const double rise = largest_fraction([&](double s) { return within(risen(placed, s)); });
  out.gains = risen(placed, rise);
  out.paid = std::max(price(out.gains), 0.0);
  out.pending = 1.0 - std::min(turn, rise);
  return out;
}

/** @brief The damping element of the law on one cycle: its force on the arm and the velocity of its far end, base frame. */
struct Damper {
  Vector6d force = Vector6d::Zero();
  Vector6d far_end = Vector6d::Zero();
};

/**
 * @brief The damping element of a wrench that the law has computed: g, the force besides the spring and the inertia term,
 * and the far end u = v + D^-1 g (see the file comment). Axes with D_ii = 0 hold no damper; where the rest of D is not
 * positive definite nothing is a damper.
 * @param R the axes the values are read along, in the law's frame
 * @param R_base_law the law's frame in the base
 * @param wrench_law the law's wrench, spring included
 * @param error_task the clipped error along the axes of R
 * @param k the stiffness values
 * @param D the damping matrix along and about the axes of R
 * @param twist_law the end effector's twist
 * @param inertia_task the inertia term's force before the bound, along the axes of R
 */
inline Damper damper(
  const Eigen::Matrix3d & R, const Eigen::Matrix3d & R_base_law, const Vector6d & wrench_law, const Vector6d & error_task,
  const Vector6d & k, const task_frame::Matrix6d & D, const Vector6d & twist_law, const Vector6d & inertia_task) {
  using Block = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6>;
  using Part = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 6, 1>;
  const Vector6d v = task_frame::to_task(R, twist_law);
  const Vector6d g = task_frame::to_task(R, wrench_law) - k.cwiseProduct(error_task) - inertia_task;
  int axes[6];
  int n = 0;
  for (int i = 0; i < 6; ++i) {
    if (D(i, i) > 0.0) {
      axes[n++] = i;
    }
  }
  Block D_n(n, n);
  Part g_n(n);
  for (int a = 0; a < n; ++a) {
    g_n[a] = g[axes[a]];
    for (int b = 0; b < n; ++b) {
      D_n(a, b) = D(axes[a], axes[b]);
    }
  }
  Vector6d force = Vector6d::Zero(), u = v;
  const Eigen::LLT<Block> llt(D_n);
  if (n > 0 && llt.info() == Eigen::Success) {
    const Part slip = llt.solve(g_n);
    for (int a = 0; a < n; ++a) {
      force[axes[a]] = g_n[a];
      u[axes[a]] += slip[a];
    }
  }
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
  void reset(double initial, double ceiling, Pricing pricing = Pricing::kClippedSpring) {
    pricing_ = pricing;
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
      out = admit(*in_force_, requested, error_base, level_, pricing_);
    } else {
      out.gains = requested;
    }
    in_force_ = out.gains;
    level_ = std::max(level_ - out.paid, 0.0);
    added_ += out.paid;
    return out;
  }

  double level() const { return level_; }
  Pricing pricing() const { return pricing_; }
  /** @brief J, what gain changes have been charged since reset. */
  double added() const { return added_; }
  /** @brief J, the heat credited since reset, what the ceiling turned away included. */
  double credited() const { return credited_; }

private:
  double level_ = 0.0, ceiling_ = 0.0;
  double added_ = 0.0, credited_ = 0.0;
  Pricing pricing_ = Pricing::kClippedSpring;
  std::optional<Gains> in_force_;
};

}  // namespace energy_tank
}  // namespace crisp_controllers
