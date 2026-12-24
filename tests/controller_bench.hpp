#pragma once
// A CartesianController on an arm of its own: seven revolute joints described by a URDF written here, interfaces in memory, and
// commands put straight into the controller's buffers, so that a run is the same every time. Needs -fno-access-control.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <hardware_interface/hardware_info.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <rclcpp/rclcpp.hpp>

#include <crisp_controllers/cartesian_controller.hpp>

namespace bench {

constexpr int kJoints = 7;
constexpr unsigned int kRate = 400;

inline std::string joint(int i) { return "joint" + std::to_string(i + 1); }

/** @brief A seven-joint arm: axes z y z -y z y z, links of 0.05 to 0.4 m and 1 to 4 kg, frame "tool" on the last link. */
inline std::string urdf() {
  const char * axis[kJoints] = {"0 0 1", "0 1 0", "0 0 1", "0 -1 0", "0 0 1", "0 1 0", "0 0 1"};
  const char * offset[kJoints] = {"0 0 0.33", "0 0 0.02", "0 0 0.3", "0.08 0 0.05", "-0.08 0 0.38", "0 0 0.02", "0.09 0 0.1"};
  const char * mass[kJoints] = {"4", "3.5", "3", "3", "2.5", "1.5", "1"};
  std::string s = "<robot name=\"bench\"><link name=\"base\"/>";
  std::string parent = "base";
  for (int i = 0; i < kJoints; ++i) {
    const std::string link = "link" + std::to_string(i + 1);
    s += "<link name=\"" + link + "\"><inertial><origin xyz=\"0.01 0.02 0.08\"/><mass value=\"" + mass[i] +
      "\"/><inertia ixx=\"0.03\" iyy=\"0.03\" izz=\"0.01\" ixy=\"0\" ixz=\"0\" iyz=\"0\"/></inertial></link>";
    s += "<joint name=\"" + joint(i) + "\" type=\"revolute\"><parent link=\"" + parent + "\"/><child link=\"" + link +
      "\"/><origin xyz=\"" + offset[i] + "\"/><axis xyz=\"" + axis[i] +
      "\"/><limit lower=\"-2.9\" upper=\"2.9\" effort=\"100\" velocity=\"3\"/></joint>";
    parent = link;
  }
  s += "<link name=\"tool\"/><joint name=\"tool_joint\" type=\"fixed\"><parent link=\"" + parent +
    "\"/><child link=\"tool\"/><origin xyz=\"0 0 0.2\"/></joint></robot>";
  return s;
}

using Vector7d = Eigen::Matrix<double, kJoints, 1>;

class Bench {
public:
  explicit Bench(const std::vector<rclcpp::Parameter> & extra, const std::string & name = "controller") {
    std::vector<std::string> joints;
    std::vector<rclcpp::Parameter> p;
    for (int i = 0; i < kJoints; ++i) {
      joints.push_back(joint(i));
      p.emplace_back("variable_damping_ratio.joint_armature." + joint(i) + ".value", 0.1);
    }
    p.emplace_back("joints", joints);
    p.emplace_back("end_effector_frame", "tool");
    p.emplace_back("base_frame", "base");
    p.emplace_back("use_friction", false);
    p.emplace_back("use_local_jacobian", true);
    p.emplace_back("filter.q", 0.0);
    p.emplace_back("filter.dq", 0.0);
    p.emplace_back("filter.output_torque", 0.0);
    p.emplace_back("limit_torques", false);
    p.emplace_back("nullspace.projector_type", "kinematic");
    p.emplace_back("variable_error_clip.max_translational", 0.1);
    for (const char * axis : {"x", "y", "z"}) {
      p.emplace_back(std::string("task.k_pos_") + axis, 600.0);
      p.emplace_back(std::string("task.k_rot_") + axis, 30.0);
      p.emplace_back(std::string("task.error_clip.") + axis, 0.03);
      p.emplace_back(std::string("task.error_clip.r") + axis, 0.1);
    }
    for (const auto & e : extra) {
      p.erase(std::remove_if(p.begin(), p.end(), [&e](const auto & x) { return x.get_name() == e.get_name(); }), p.end());
      p.push_back(e);
    }

    controller = std::make_shared<crisp_controllers::CartesianController>();
    auto options = controller->define_custom_node_options();
    options.parameter_overrides(p);
    if (controller->init(name, "", kRate, "", options) != controller_interface::return_type::OK) {
      throw std::runtime_error("init failed");
    }

    // on_configure asks the node robot_state_publisher for the robot's description.
    auto description = std::make_shared<rclcpp::Node>(
      "robot_state_publisher", rclcpp::NodeOptions().parameter_overrides({{"robot_description", urdf()}})
      .automatically_declare_parameters_from_overrides(true));
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(description);
    executor.add_node(controller->get_node()->get_node_base_interface());
    std::thread spin([&executor] { executor.spin(); });
    configured = controller->configure().label() == "inactive";
    executor.cancel();
    spin.join();
    if (!configured) {
      return;
    }

    q << 0.1, -0.4, 0.2, -1.8, 0.1, 1.5, 0.3;
    dq.setZero();
    std::vector<hardware_interface::LoanedCommandInterface> commands;
    std::vector<hardware_interface::LoanedStateInterface> states;
    for (const char * kind : {"position", "velocity"}) {
      for (int i = 0; i < kJoints; ++i) {
        states_.push_back(std::make_shared<hardware_interface::StateInterface>(description_of(i, kind)));
        states.emplace_back(hardware_interface::StateInterface::ConstSharedPtr(states_.back()), nullptr);
      }
    }
    for (int i = 0; i < kJoints; ++i) {
      commands_.push_back(std::make_shared<hardware_interface::CommandInterface>(description_of(i, "effort")));
      commands.emplace_back(commands_.back(), nullptr);
    }
    write_states();
    controller->assign_interfaces(std::move(commands), std::move(states));
    controller->get_node()->activate();
  }

  void set_pose(const Eigen::Vector3d & x, const Eigen::Quaterniond & r) {
    auto m = std::make_shared<geometry_msgs::msg::PoseStamped>();
    m->pose.position.x = x.x();
    m->pose.position.y = x.y();
    m->pose.position.z = x.z();
    m->pose.orientation.x = r.x();
    m->pose.orientation.y = r.y();
    m->pose.orientation.z = r.z();
    m->pose.orientation.w = r.w();
    controller->target_pose_buffer_.writeFromNonRT(m);
    controller->new_target_pose_ = true;
  }

  void set_stiffness(const std::vector<double> & v) {
    controller->target_stiffness_buffer_.writeFromNonRT(array(v));
    controller->new_target_stiffness_ = true;
  }

  void set_ratio(const std::vector<double> & v) {
    controller->target_damping_ratio_buffer_.writeFromNonRT(array(v));
    controller->new_target_damping_ratio_ = true;
  }

  void set_clip(const std::vector<double> & v) {
    controller->target_error_clip_buffer_.writeFromNonRT(array(v));
    controller->new_target_error_clip_ = true;
  }

  void set_frame(const std::string & reference, const Eigen::Quaterniond & r) {
    auto m = std::make_shared<geometry_msgs::msg::QuaternionStamped>();
    m->header.frame_id = reference;
    m->quaternion.x = r.x();
    m->quaternion.y = r.y();
    m->quaternion.z = r.z();
    m->quaternion.w = r.w();
    controller->target_task_frame_buffer_.writeFromNonRT(m);
    controller->new_target_task_frame_ = true;
  }

  void set_twist(const Eigen::Vector3d & v, const Eigen::Vector3d & w) {
    auto m = std::make_shared<geometry_msgs::msg::TwistStamped>();
    m->twist.linear.x = v.x();
    m->twist.linear.y = v.y();
    m->twist.linear.z = v.z();
    m->twist.angular.x = w.x();
    m->twist.angular.y = w.y();
    m->twist.angular.z = w.z();
    controller->target_twist_buffer_.writeFromNonRT(m);
    controller->new_target_twist_ = true;
  }

  /** @brief One control cycle at the joint state q, dq; the commanded torques. */
  Vector7d update() {
    write_states();
    now_ += rclcpp::Duration(std::chrono::nanoseconds(1000000000 / kRate));
    if (controller->update(now_, rclcpp::Duration(std::chrono::nanoseconds(1000000000 / kRate))) !=
        controller_interface::return_type::OK) {
      throw std::runtime_error("update failed");
    }
    Vector7d tau;
    for (int i = 0; i < kJoints; ++i) {
      tau[i] = commands_[i]->get_optional().value();
    }
    return tau;
  }

  Eigen::Vector3d position() const { return controller->end_effector_pose.translation(); }
  Eigen::Quaterniond orientation() const { return Eigen::Quaterniond(controller->end_effector_pose.rotation()); }

  std::shared_ptr<crisp_controllers::CartesianController> controller;
  bool configured = false;
  Vector7d q, dq;

private:
  static std::shared_ptr<std_msgs::msg::Float64MultiArray> array(const std::vector<double> & v) {
    auto m = std::make_shared<std_msgs::msg::Float64MultiArray>();
    m->data = v;
    return m;
  }

  static hardware_interface::InterfaceDescription description_of(int i, const std::string & kind) {
    hardware_interface::InterfaceInfo info;
    info.name = kind;
    info.data_type = "double";
    info.initial_value = "0.0";
    return hardware_interface::InterfaceDescription(joint(i), info);
  }

  void write_states() {
    for (int i = 0; i < kJoints; ++i) {
      (void)states_[i]->set_value(q[i]);
      (void)states_[kJoints + i]->set_value(dq[i]);
    }
  }

  std::vector<std::shared_ptr<hardware_interface::StateInterface>> states_;
  std::vector<std::shared_ptr<hardware_interface::CommandInterface>> commands_;
  rclcpp::Time now_{1, 0, RCL_ROS_TIME};
};

/**
 * @brief A run through every command the controller takes, on a joint motion given in advance: 50 Hz commands, a base frame, a
 * tool frame, changing stiffness, ratio and clip. `error_scale` sets how far the target stays from the arm.
 */
inline std::vector<Vector7d> scripted_run(Bench & b, double error_scale, int cycles = 2400) {
  std::vector<Vector7d> out;
  const Vector7d q0 = b.q;
  b.update();
  for (int n = 0; n < cycles; ++n) {
    const double t = n / static_cast<double>(kRate);
    for (int i = 0; i < kJoints; ++i) {
      const double w = 1.0 + 0.3 * i, a = 0.05;
      b.q[i] = q0[i] + a * std::sin(w * t);
      b.dq[i] = a * w * std::cos(w * t);
    }
    if (n % 8 == 0) {
      const Eigen::Vector3d offset(std::sin(2.0 * t), std::cos(1.3 * t), std::sin(0.7 * t));
      b.set_pose(
        b.position() + error_scale * offset,
        b.orientation() * Eigen::Quaterniond(Eigen::AngleAxisd(error_scale * std::sin(t), Eigen::Vector3d::UnitY())));
      b.set_twist(0.1 * offset, 0.2 * offset);
      if (n > 400) {
        const double s = 0.5 + 0.5 * std::sin(1.7 * t);
        b.set_stiffness({100 + 800 * s, 850 - 700 * s, 300, 5 + 40 * s, 30, 8});
        b.set_clip({0.01 + 0.05 * s, 0.03, 0.04 - 0.03 * s, 0.1, 0.2 * s, 0.1});
      }
      if (n > 800) {
        b.set_ratio({1.0, 1.5, 0.8, 1.0, 1.0, 1.2});
      }
      if (n > 1200) {
        const Eigen::Quaterniond r(Eigen::AngleAxisd(0.8 * std::sin(t), Eigen::Vector3d(1, 2, 3).normalized()));
        b.set_frame(n < 1800 ? "base" : "tool", r);
      }
    }
    out.push_back(b.update());
  }
  return out;
}

}  // namespace bench
