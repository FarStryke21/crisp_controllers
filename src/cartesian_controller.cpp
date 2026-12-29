
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include <Eigen/src/Core/Matrix.h>  // NOLINT(build/include_order)
#include <fmt/format.h>
#include <controller_interface/controller_interface_base.hpp>
#include <rclcpp/logging.hpp>

#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/compute-all-terms.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody/fwd.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial/explog.hpp>
#include <pinocchio/spatial/fwd.hpp>

#include "pinocchio/algorithm/model.hpp"

#include <std_msgs/msg/float64_multi_array.hpp>

#include <crisp_controllers/cartesian_controller.hpp>
#include <crisp_controllers/pch.hpp>
#include <crisp_controllers/utils/friction_model.hpp>
#include <crisp_controllers/utils/joint_limits.hpp>
#include <crisp_controllers/utils/pseudo_inverse.hpp>
#include "crisp_controllers/utils/fiters.hpp"
#include "crisp_controllers/utils/torque_rate_saturation.hpp"

#include "crisp_controllers/utils/fiters.hpp"
#include "crisp_controllers/utils/ros2_version.hpp"
#include "crisp_controllers/utils/torque_rate_saturation.hpp"

#if HAS_ROS2_CONTROL_INTROSPECTION
#include <hardware_interface/introspection.hpp>
#endif

namespace crisp_controllers {

controller_interface::InterfaceConfiguration
CartesianController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & joint_name : params_.joints) {
    config.names.push_back(joint_name + "/effort");
  }
  return config;
}

controller_interface::InterfaceConfiguration
CartesianController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  for (const auto & joint_name : params_.joints) {
    config.names.push_back(joint_name + "/position");
  }
  for (const auto & joint_name : params_.joints) {
    config.names.push_back(joint_name + "/velocity");
  }
  return config;
}

controller_interface::return_type
CartesianController::update(const rclcpp::Time & time, const rclcpp::Duration & /*period*/) {
  
  // Update current state information with EMA filtered values
  updateCurrentState();

  // Check if new targets available
  if (new_target_pose_) {
    parse_target_pose_();
    new_target_pose_ = false;
  }
  if (new_target_joint_) {
    parse_target_joint_();
    new_target_joint_ = false;
  }
  if (new_target_wrench_) {
    parse_target_wrench_();
    new_target_wrench_ = false;
  }
  if (new_target_stiffness_) {
    parse_target_stiffness_();
    new_target_stiffness_ = false;
    setStiffnessAndDamping();
  }
  if (new_target_damping_ratio_) {
    parse_target_damping_ratio_();
    new_target_damping_ratio_ = false;
  }
  if (new_target_error_clip_) {
    parse_target_error_clip_();
    new_target_error_clip_ = false;
  }
  if (params_.compliance_centre.enabled && new_target_compliance_centre_.exchange(false)) {
    parse_target_compliance_centre_();
  }
  if (params_.use_target_twist) {
    update_desired_twist_(time);
    if (params_.acceleration_feedforward > 0.0) {
      update_desired_acceleration_(time);
    }
  }

  pinocchio::forwardKinematics(model_, data_, q_pin, dq);
  pinocchio::updateFramePlacements(model_, data_);

  desired_position_ =
    exponential_moving_average(desired_position_, target_position_, params_.filter.target_pose);
  desired_orientation_ =
    target_orientation_.slerp(params_.filter.target_pose, desired_orientation_);

  /*target_pose_ = pinocchio::SE3(target_orientation_.toRotationMatrix(),
   * target_position_);*/
  end_effector_pose = data_.oMf[end_effector_frame_id];

  if (!end_effector_pose.translation().allFinite() ||
      !end_effector_pose.rotation().allFinite()) {
    RCLCPP_ERROR_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "end_effector_pose contains NaN/Inf. "
      "Holding previous torque command this cycle.");
    if (!params_.stop_commands) {
      for (size_t i = 0; i < params_.joints.size(); ++i) {
#if ROS2_VERSION_ABOVE_HUMBLE
        (void)command_interfaces_[i].set_value(tau_previous[i]);
#else
        command_interfaces_[i].set_value(tau_previous[i]);
#endif
      }
    }
    return controller_interface::return_type::OK;
  }

  // Task frame (use_task_frame; utils/task_frame.hpp for the conventions and a worked example). The frame in use
  // follows the last valid command at no more than task_frame.max_rate, or at once with task_frame.rate_limited false;
  // a base-referenced frame is re-expressed in the law's frame from the current end effector orientation every cycle,
  // so it stays put in the base while the hand turns. While R_LT is exactly the identity (no command yet, or "tool" and identity) the plain law below runs.
  task_frame_rotated_ = false;
  if (params_.use_task_frame || params_.energy_tank.enabled) {
    if (params_.use_task_frame) {
      if (new_target_task_frame_.exchange(false)) {
        parse_target_task_frame_();
      }
    } else {
      // The energy tank without a task frame: the command is the law's own frame, which a held turn leaves for a while.
      task_frame_state_.command(
        params_.use_local_jacobian ? task_frame::Reference::kTool : task_frame::Reference::kBase,
        Eigen::Quaterniond::Identity());
    }
    const unsigned int tf_rate = get_update_rate();
    const double tf_dt = tf_rate > 0 ? 1.0 / static_cast<double>(tf_rate) : 0.0;
    const Eigen::Matrix3d R_base_tool = end_effector_pose.rotation();
    const double max_angle = params_.task_frame.rate_limited ? params_.task_frame.max_rate * tf_dt
                                                             : std::numeric_limits<double>::infinity();
    task_frame_state_.step(max_angle, Eigen::Quaterniond(R_base_tool));
    set_task_axes_();
  }

  // We consider translation and rotation separately to avoid unatural screw
  // motions
  if (params_.use_local_jacobian) {
    error.head(3) = end_effector_pose.rotation().transpose() *
      (desired_position_ - end_effector_pose.translation());
    error.tail(3) =
      pinocchio::log3(end_effector_pose.rotation().transpose() * desired_orientation_);
  } else {
    error.head(3) = desired_position_ - end_effector_pose.translation();
    error.tail(3) =
      pinocchio::log3(desired_orientation_ * end_effector_pose.rotation().transpose());
  }

  if (params_.limit_error || params_.energy_tank.enabled) {
    if (use_topic_error_clip_) {
      // Per-axis clip from the topic (already clamped to [0, max]) replaces the parameters while received.
      max_delta_ = topic_error_clip_;
    } else {
      max_delta_ << params_.task.error_clip.x, params_.task.error_clip.y, params_.task.error_clip.z,
        params_.task.error_clip.rx, params_.task.error_clip.ry, params_.task.error_clip.rz;
    }
    if (params_.energy_tank.enabled) {
      apply_energy_tank_();
    }
  }
  centre_error_();
  if ((params_.limit_error || params_.energy_tank.enabled) && !task_frame_rotated_) {
    error = error.cwiseMax(-max_delta_).cwiseMin(max_delta_);
  }
  // Task-frame law: the error is clipped along the task axes below (task_frame::impedance_wrench).

  J.setZero();
  auto reference_frame = params_.use_local_jacobian
    ? pinocchio::ReferenceFrame::LOCAL
    : pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED;
  pinocchio::computeFrameJacobian(model_, data_, q_pin, end_effector_frame_id, reference_frame, J);
  if (centred_) {
    // The law at the centre is the plain law on the centre point (utils/compliance_centre.hpp).
    J_tool_ = J;
    J = compliance_centre::jacobian_at_centre(centre_law_, J_tool_);
  }

  J_pinv = pseudo_inverse(J, params_.nullspace.regularization);
  if (params_.nullspace.projector_type == "dynamic" || params_.use_operational_space) {
    pinocchio::computeMinverse(model_, data_, q_pin);
    data_.Minv.triangularView<Eigen::StrictlyLower>() =
      data_.Minv.transpose().triangularView<Eigen::StrictlyLower>();
    Mx_inv = J * data_.Minv * J.transpose();
    Mx = pseudo_inverse(Mx_inv, params_.operational_space_regularization);
  }

  const bool limit_error = params_.limit_error || params_.energy_tank.enabled;
  const bool velocity_error = params_.use_target_twist && limit_error;
  const bool inertia_term = velocity_error && params_.acceleration_feedforward > 0.0;
  if (use_damping_ratio_ || inertia_term || params_.energy_tank.enabled) {
    update_effective_mass_();
  }
  if (use_damping_ratio_) {
    // Damping from the ratio on the current stiffness and operational-space inertia (J is in the controller's frame).
    update_damping_from_ratio_();
  }

  if (params_.nullspace.projector_type == "dynamic") {
    auto J_bar = data_.Minv * J.transpose() * Mx;
    nullspace_projection = Id_nv - J.transpose() * J_bar.transpose();
  } else if (params_.nullspace.projector_type == "kinematic") {
    nullspace_projection = Id_nv - J_pinv * J;
  } else if (params_.nullspace.projector_type == "none") {
    nullspace_projection = Eigen::MatrixXd::Identity(model_.nv, model_.nv);
  } else {
    RCLCPP_ERROR_STREAM_ONCE(
      get_node()->get_logger(),
      "Unknown nullspace projector type: " << params_.nullspace.projector_type);
    return controller_interface::return_type::ERROR;
  }

  if (task_frame_rotated_ || velocity_error) {
    // The six stiffness, damping and clip values along and about the task axes (the law's own while the task frame is
    // off or the identity); the wrench back in the law's frame.
    const task_frame::Vector6d twist = J * dq;
    const task_frame::Matrix6d D = damping;
    if (velocity_error) {
      const task_frame::Vector6d feedforward = params_.twist_feedforward * law_twist_(desired_twist_);
      const auto & clip = params_.task.error_clip;
      task_frame::Vector6d configured_clip;
      configured_clip << clip.x, clip.y, clip.z, clip.rx, clip.ry, clip.rz;
      if (inertia_term) {
        const task_frame::Vector6d acceleration = params_.acceleration_feedforward * law_twist_(desired_acceleration_);
        task_wrench_ = target_twist::impedance_wrench(
          task_frame_R_, error, max_delta_, configured_clip, stiffness.diagonal(), D, effective_mass_, twist,
          feedforward, acceleration, &task_error_);
      } else {
        task_wrench_ = target_twist::impedance_wrench(
          task_frame_R_, error, max_delta_, configured_clip, stiffness.diagonal(), D, twist, feedforward,
          &task_error_);
      }
    } else {
      task_wrench_ = task_frame::impedance_wrench(
        task_frame_R_, error, limit_error, max_delta_, stiffness.diagonal(), D, twist, &task_error_);
    }
    if (params_.use_operational_space) {
      tau_task << J.transpose() * Mx * task_wrench_;
    } else {
      tau_task << J.transpose() * task_wrench_;
    }
  } else if (params_.use_operational_space) {
    tau_task << J.transpose() * Mx * (stiffness * error - damping * (J * dq));
  } else {
    tau_task << J.transpose() * (stiffness * error - damping * (J * dq));
  }

  if (params_.energy_tank.enabled) {
    fill_energy_tank_();
    publish_energy_tank_(time);
  }

  if (model_.nq != model_.nv) {
    // TODO(placeholder): Then we have some continouts joints, not being handled for now
    tau_joint_limits = Eigen::VectorXd::Zero(model_.nv);
  } else {
    tau_joint_limits = get_joint_limit_torque(
      q,
      model_.lowerPositionLimit,
      model_.upperPositionLimit,
      params_.joint_limit_repulsion.safe_range,
      params_.joint_limit_repulsion.max_torque);
  }

  tau_secondary << nullspace_stiffness * (q_ref - q) + nullspace_damping * (dq_ref - dq);

  tau_nullspace << nullspace_projection * tau_secondary;
  tau_nullspace =
    tau_nullspace.cwiseMin(params_.nullspace.max_tau).cwiseMax(-params_.nullspace.max_tau);

  tau_friction =
    params_.use_friction ? get_friction(dq, fp1, fp2, fp3) : Eigen::VectorXd::Zero(model_.nv);

  if (params_.use_coriolis_compensation) {
    pinocchio::computeAllTerms(model_, data_, q_pin, dq);
    tau_coriolis = pinocchio::computeCoriolisMatrix(model_, data_, q_pin, dq) * dq;
  } else {
    tau_coriolis = Eigen::VectorXd::Zero(model_.nv);
  }

  tau_gravity = params_.use_gravity_compensation
    ? pinocchio::computeGeneralizedGravity(model_, data_, q_pin)
    : Eigen::VectorXd::Zero(model_.nv);

  tau_wrench << (centred_ ? J_tool_ : J).transpose() * target_wrench_;

  tau_d << tau_task + tau_nullspace + tau_friction + tau_coriolis + tau_gravity + tau_joint_limits +
      tau_wrench;

  if (params_.limit_torques) {
    tau_d = saturateTorqueRate(tau_d, tau_previous, params_.max_delta_tau);
  }
  tau_d = exponential_moving_average(tau_d, tau_previous, params_.filter.output_torque);

  if (!params_.stop_commands) {
    for (size_t i = 0; i < params_.joints.size(); ++i) {
#if ROS2_VERSION_ABOVE_HUMBLE
      (void)command_interfaces_[i].set_value(tau_d[i]);
#else
      command_interfaces_[i].set_value(tau_d[i]);
#endif
    }
  }

  tau_previous = tau_d;

  params_listener_->refresh_dynamic_parameters();
  if (params_listener_->is_old(params_)) {
    params_ = params_listener_->get_params();
    setStiffnessAndDamping();
  }

  log_debug_info(time);

  return controller_interface::return_type::OK;
}

CallbackReturn CartesianController::on_init() {
  params_listener_ = std::make_shared<cartesian_controller::ParamListener>(get_node());
  params_listener_->refresh_dynamic_parameters();
  params_ = params_listener_->get_params();

  return CallbackReturn::SUCCESS;
}

CallbackReturn
CartesianController::on_configure(const rclcpp_lifecycle::State & /*previous_state*/) {
  auto parameters_client =
    std::make_shared<rclcpp::AsyncParametersClient>(get_node(), "robot_state_publisher");
  parameters_client->wait_for_service();

  auto future = parameters_client->get_parameters({"robot_description"});
  auto result = future.get();

  std::string robot_description_;
  if (!result.empty()) {
    robot_description_ = result[0].value_to_string();
  } else {
    RCLCPP_ERROR(get_node()->get_logger(), "Failed to get robot_description parameter.");
    return CallbackReturn::ERROR;
  }

  pinocchio::Model raw_model_;
  pinocchio::urdf::buildModelFromXML(robot_description_, raw_model_);

  RCLCPP_INFO(get_node()->get_logger(), "Checking available joints in model:");
  for (int joint_id = 0; joint_id < raw_model_.njoints; joint_id++) {
    RCLCPP_INFO_STREAM(
      get_node()->get_logger(),
      "Joint " << joint_id << " with name " << raw_model_.names[joint_id] << " is of type "
               << raw_model_.joints[joint_id].shortname());
  }

  // First we check that the passed joints exist in the kineatic tree
  for (auto & joint : params_.joints) {
    if (!raw_model_.existJointName(joint)) {
      RCLCPP_ERROR_STREAM(
        get_node()->get_logger(),
        "Failed to configure because " << joint
                                       << " is not part of the kinematic tree but it "
                                          "has been passed in the parameters.");
      return CallbackReturn::ERROR;
    }
  }
  RCLCPP_INFO(
    get_node()->get_logger(),
    "All joints passed in the parameters exist in the kinematic tree "
    "of the URDF.");
  RCLCPP_INFO_STREAM(
    get_node()->get_logger(), "Removing the rest of the joints that are not used: ");
  // Now we fix all joints that are not referenced in the tree
  std::vector<pinocchio::JointIndex> list_of_joints_to_lock_by_id;
  for (auto & joint : raw_model_.names) {
    if (
      std::find(params_.joints.begin(), params_.joints.end(), joint) == params_.joints.end() &&
      joint != "universe") {
      RCLCPP_INFO_STREAM(
        get_node()->get_logger(), "Joint " << joint << " is not used, removing it from the model.");
      list_of_joints_to_lock_by_id.push_back(raw_model_.getJointId(joint));
    }
  }

  Eigen::VectorXd q_locked = Eigen::VectorXd::Zero(raw_model_.nq);
  model_ = pinocchio::buildReducedModel(raw_model_, list_of_joints_to_lock_by_id, q_locked);
  data_ = pinocchio::Data(model_);

  for (int joint_id = 0; joint_id < model_.njoints; joint_id++) {
    if (model_.names[joint_id] == "universe") {
      continue;
    }
    if (!allowed_joint_types.count(model_.joints[joint_id].shortname())) {
      RCLCPP_ERROR_STREAM(
        get_node()->get_logger(),
        "Joint type " << model_.joints[joint_id].shortname() << " is unsupported ("
                      << model_.names[joint_id]
                      << "), only revolute/continous like joints can be used.");
      return CallbackReturn::ERROR;
    }
  }
  
  // Preallocate the matrices and vectors that will be used in the control loop
  if (!model_.existFrame(params_.end_effector_frame)) {
    RCLCPP_ERROR_STREAM(
      get_node()->get_logger(),
      "end_effector_frame '" << params_.end_effector_frame
        << "' is not present in the robot model. Refusing to configure: "
           "activating with an invalid frame results in undefined behavior "
           "(out-of-bounds access into pinocchio::Data, manifesting as a "
           "segfault or NaN/Inf in computed torques).");
    return CallbackReturn::ERROR;
  }
  end_effector_frame_id = model_.getFrameId(params_.end_effector_frame);
  q = Eigen::VectorXd::Zero(model_.nv);
  q_pin = Eigen::VectorXd::Zero(model_.nq);
  dq = Eigen::VectorXd::Zero(model_.nv);
  q_ref = Eigen::VectorXd::Zero(model_.nv);
  q_target = Eigen::VectorXd::Zero(model_.nv);
  dq_ref = Eigen::VectorXd::Zero(model_.nv);
  tau_previous = Eigen::VectorXd::Zero(model_.nv);
  J = Eigen::MatrixXd::Zero(6, model_.nv);
  J_pinv = Eigen::MatrixXd::Zero(model_.nv, 6);
  Id_nv = Eigen::MatrixXd::Identity(model_.nv, model_.nv);

  // Map the friction parameters to Eigen vectors
  fp1 = Eigen::Map<Eigen::VectorXd>(params_.friction.fp1.data(), model_.nv);
  fp2 = Eigen::Map<Eigen::VectorXd>(params_.friction.fp2.data(), model_.nv);
  fp3 = Eigen::Map<Eigen::VectorXd>(params_.friction.fp3.data(), model_.nv);

  nullspace_stiffness = Eigen::MatrixXd::Zero(model_.nv, model_.nv);
  nullspace_damping = Eigen::MatrixXd::Zero(model_.nv, model_.nv);

  // Effective mass (damping-ratio rule, inertia term): joint armature (reflected rotor inertia) that the URDF does not carry.
  joint_armature_ = Eigen::VectorXd::Zero(model_.nv);
  for (size_t i = 0; i < params_.joints.size(); ++i) {
    const auto & joint = params_.joints.at(i);
    const auto joint_id = model_.getJointId(joint);
    const auto idx_v = model_.joints[joint_id].idx_v();
    joint_armature_[idx_v] = params_.variable_damping_ratio.joint_armature.joints_map.at(joint).value;
  }
  M_arm_ = Eigen::MatrixXd::Zero(model_.nv, model_.nv);
  M_arm_llt_ = Eigen::LLT<Eigen::MatrixXd>(model_.nv);
  Minv_Jt_ = Eigen::MatrixXd::Zero(model_.nv, 6);
  Lambda_inv_.setIdentity();
  Lambda_.setIdentity();
  inertia_bounded_ = false;
  effective_mass_.setOnes();
  damping_ratio_.setConstant(params_.task.damping_ratio);
  topic_error_clip_.setZero();
  damping_guard_scale_ = 1.0;

  setStiffnessAndDamping();

  new_target_pose_ = false;
  new_target_joint_ = false;
  new_target_wrench_ = false;
  new_target_stiffness_ = false;
  use_topic_stiffness_ = false;
  new_target_damping_ratio_ = false;
  use_damping_ratio_ = params_.task.damping_ratio > 0.0;
  new_target_error_clip_ = false;
  use_topic_error_clip_ = false;
  new_target_task_frame_ = false;
  task_frame_received_ = false;
  task_frame_state_.reset();
  task_frame_R_.setIdentity();
  task_frame_rotated_ = false;
  new_target_compliance_centre_ = false;
  centre_command_.setZero();
  centre_.setZero();
  centre_law_.setZero();
  centred_ = false;
  task_error_.setZero();
  task_wrench_.setZero();

  multiple_publishers_detected_ = false;
  max_allowed_publishers_ = 1;

  const auto target_pose_topic =
    params_.topics.target_pose.empty() ? "target_pose" : params_.topics.target_pose;
  const auto target_joint_topic =
    params_.topics.target_joint.empty() ? "target_joint" : params_.topics.target_joint;
  const auto target_wrench_topic =
    params_.topics.target_wrench.empty() ? "target_wrench" : params_.topics.target_wrench;

  auto target_pose_callback =
    [this, target_pose_topic](const std::shared_ptr<geometry_msgs::msg::PoseStamped> msg) -> void {
    if (!check_topic_publisher_count(target_pose_topic)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(),
        *get_node()->get_clock(),
        1000,
        "Ignoring message on '%s' due to multiple publishers detected!",
        target_pose_topic.c_str());
      return;
    }
    target_pose_buffer_.writeFromNonRT(msg);
    new_target_pose_ = true;
  };

  auto target_joint_callback =
    [this, target_joint_topic](const std::shared_ptr<sensor_msgs::msg::JointState> msg) -> void {
    if (!check_topic_publisher_count(target_joint_topic)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(),
        *get_node()->get_clock(),
        1000,
        "Ignoring message on '%s' due to multiple publishers detected!",
        target_joint_topic.c_str());
      return;
    }
    target_joint_buffer_.writeFromNonRT(msg);
    new_target_joint_ = true;
  };

  auto target_wrench_callback =
    [this, target_wrench_topic](
      const std::shared_ptr<geometry_msgs::msg::WrenchStamped> msg) -> void {
    if (!check_topic_publisher_count(target_wrench_topic)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(),
        *get_node()->get_clock(),
        1000,
        "Ignoring message on '%s' due to multiple publishers detected!",
        target_wrench_topic.c_str());
      return;
    }
    target_wrench_buffer_.writeFromNonRT(msg);
    new_target_wrench_ = true;
  };

  pose_sub_ = get_node()->create_subscription<geometry_msgs::msg::PoseStamped>(
    target_pose_topic, rclcpp::QoS(1), target_pose_callback);

  joint_sub_ = get_node()->create_subscription<sensor_msgs::msg::JointState>(
    target_joint_topic, rclcpp::QoS(1), target_joint_callback);

  wrench_sub_ = get_node()->create_subscription<geometry_msgs::msg::WrenchStamped>(
    target_wrench_topic, rclcpp::QoS(1), target_wrench_callback);

  auto target_stiffness_callback =
    [this](const std::shared_ptr<std_msgs::msg::Float64MultiArray> msg) -> void {
    if (!check_topic_publisher_count(params_.variable_stiffness.topic)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(),
        *get_node()->get_clock(),
        1000,
        "Ignoring target_stiffness message due to multiple publishers detected!");
      return;
    }
    target_stiffness_buffer_.writeFromNonRT(msg);
    new_target_stiffness_ = true;
  };

  stiffness_sub_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
    params_.variable_stiffness.topic, rclcpp::QoS(1), target_stiffness_callback);

  RCLCPP_INFO(get_node()->get_logger(), "Variable stiffness topic: %s",
    params_.variable_stiffness.topic.c_str());

  modal_damping_ = params_.task.damping_design == "modal";
  const auto damping_ratio_topic = params_.variable_damping_ratio.topic.empty()
    ? std::string("target_damping_ratio") : params_.variable_damping_ratio.topic;
  if (modal_damping_) {
    // A ratio belongs to a mode, not to an axis: the one ratio of task.damping_ratio, and no per-axis ratio topic.
    if (params_.task.damping_ratio <= 0.0) {
      RCLCPP_ERROR(get_node()->get_logger(),
        "task.damping_design modal needs task.damping_ratio > 0: the damping ratio of every mode.");
      return CallbackReturn::ERROR;
    }
    damping_ratio_sub_.reset();
    RCLCPP_INFO(get_node()->get_logger(),
      "Damping design modal: D = 2 zeta Lambda^1/2 (Lambda^-1/2 K Lambda^-1/2)^1/2 Lambda^1/2, zeta %.2f on every mode; "
      "no damping ratio topic", params_.task.damping_ratio);
  } else {
    auto target_damping_ratio_callback =
      [this, damping_ratio_topic](const std::shared_ptr<std_msgs::msg::Float64MultiArray> msg) -> void {
      if (!check_topic_publisher_count(damping_ratio_topic)) {
        RCLCPP_WARN_THROTTLE(
          get_node()->get_logger(),
          *get_node()->get_clock(),
          1000,
          "Ignoring message on '%s' due to multiple publishers detected!",
          damping_ratio_topic.c_str());
        return;
      }
      target_damping_ratio_buffer_.writeFromNonRT(msg);
      new_target_damping_ratio_ = true;
    };
    damping_ratio_sub_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
      damping_ratio_topic, rclcpp::QoS(1), target_damping_ratio_callback);
    RCLCPP_INFO(get_node()->get_logger(), "Damping design per axis; damping ratio topic: %s", damping_ratio_topic.c_str());
  }

  const auto error_clip_topic = params_.variable_error_clip.topic.empty()
    ? std::string("target_error_clip") : params_.variable_error_clip.topic;
  auto target_error_clip_callback =
    [this, error_clip_topic](const std::shared_ptr<std_msgs::msg::Float64MultiArray> msg) -> void {
    if (!check_topic_publisher_count(error_clip_topic)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(),
        *get_node()->get_clock(),
        1000,
        "Ignoring message on '%s' due to multiple publishers detected!",
        error_clip_topic.c_str());
      return;
    }
    target_error_clip_buffer_.writeFromNonRT(msg);
    new_target_error_clip_ = true;
  };
  error_clip_sub_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
    error_clip_topic, rclcpp::QoS(1), target_error_clip_callback);

  RCLCPP_INFO(get_node()->get_logger(), "Error clip topic: %s", error_clip_topic.c_str());

  if (params_.use_task_frame) {
    const auto task_frame_topic = params_.task_frame.topic.empty()
      ? std::string("target_task_frame") : params_.task_frame.topic;
    auto target_task_frame_callback =
      [this, task_frame_topic](const std::shared_ptr<geometry_msgs::msg::QuaternionStamped> msg) -> void {
      if (!check_topic_publisher_count(task_frame_topic)) {
        RCLCPP_WARN_THROTTLE(
          get_node()->get_logger(),
          *get_node()->get_clock(),
          1000,
          "Ignoring message on '%s' due to multiple publishers detected!",
          task_frame_topic.c_str());
        return;
      }
      target_task_frame_buffer_.writeFromNonRT(msg);
      new_target_task_frame_ = true;
    };
    task_frame_sub_ = get_node()->create_subscription<geometry_msgs::msg::QuaternionStamped>(
      task_frame_topic, rclcpp::QoS(1), target_task_frame_callback);
    const std::string pace = params_.task_frame.rate_limited
      ? fmt::format("frame rate limit {:.3f} rad/s", params_.task_frame.max_rate) : std::string("no frame rate limit");
    RCLCPP_INFO(get_node()->get_logger(),
      "Task frame ON: topic %s (frame_id base or tool), %s; identity in the tool until the first valid message (the "
      "plain law)", task_frame_topic.c_str(), pace.c_str());
  } else {
    task_frame_sub_.reset();
    RCLCPP_INFO(get_node()->get_logger(), "Task frame OFF (use_task_frame false): the plain law");
  }

  if (params_.compliance_centre.enabled) {
    const auto centre_topic = params_.compliance_centre.topic;
    auto centre_callback = [this, centre_topic](const std::shared_ptr<geometry_msgs::msg::PointStamped> msg) -> void {
      if (!check_topic_publisher_count(centre_topic)) {
        RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
          "Ignoring message on '%s' due to multiple publishers detected!", centre_topic.c_str());
        return;
      }
      target_compliance_centre_buffer_.writeFromNonRT(msg);
      new_target_compliance_centre_ = true;
    };
    compliance_centre_sub_ = get_node()->create_subscription<geometry_msgs::msg::PointStamped>(
      centre_topic, rclcpp::QoS(1), centre_callback);
    RCLCPP_INFO(get_node()->get_logger(),
      "Centre of compliance ON: topic %s (frame_id tool, m); the tool point until the first valid message",
      centre_topic.c_str());
  } else {
    compliance_centre_sub_.reset();
  }

  new_target_twist_ = false;
  target_twist_.setZero();
  target_twist_time_.reset();
  desired_twist_.setZero();
  if (params_.use_target_twist) {
    if (!params_.limit_error) {
      RCLCPP_ERROR(get_node()->get_logger(),
        "use_target_twist needs limit_error: the force bound of the target twist is the clipped spring's.");
      return CallbackReturn::ERROR;
    }
    const auto target_twist_topic =
      params_.topics.target_twist.empty() ? std::string("target_twist") : params_.topics.target_twist;
    auto target_twist_callback =
      [this, target_twist_topic](const std::shared_ptr<geometry_msgs::msg::TwistStamped> msg) -> void {
      if (!check_topic_publisher_count(target_twist_topic)) {
        RCLCPP_WARN_THROTTLE(
          get_node()->get_logger(),
          *get_node()->get_clock(),
          1000,
          "Ignoring message on '%s' due to multiple publishers detected!",
          target_twist_topic.c_str());
        return;
      }
      target_twist_buffer_.writeFromNonRT(msg);
      new_target_twist_ = true;
    };
    twist_sub_ = get_node()->create_subscription<geometry_msgs::msg::TwistStamped>(
      target_twist_topic, rclcpp::QoS(1), target_twist_callback);
    RCLCPP_INFO(get_node()->get_logger(),
      "Target twist ON: topic %s (base frame), feed-forward %.2f, zero after %.3f s without a message",
      target_twist_topic.c_str(), params_.twist_feedforward, params_.target_twist_timeout);
  } else {
    twist_sub_.reset();
    RCLCPP_INFO(get_node()->get_logger(), "Target twist OFF (use_target_twist false): the damping acts on the arm's velocity");
  }

  new_target_acceleration_ = false;
  target_acceleration_.setZero();
  target_acceleration_time_.reset();
  desired_acceleration_.setZero();
  if (params_.acceleration_feedforward > 0.0) {
    if (!params_.use_target_twist) {
      RCLCPP_ERROR(get_node()->get_logger(),
        "acceleration_feedforward needs use_target_twist: the inertia term completes the velocity error and shares its bound.");
      return CallbackReturn::ERROR;
    }
    const auto target_acceleration_topic = params_.topics.target_acceleration.empty()
      ? std::string("target_acceleration") : params_.topics.target_acceleration;
    auto target_acceleration_callback =
      [this, target_acceleration_topic](const std::shared_ptr<geometry_msgs::msg::AccelStamped> msg) -> void {
      if (!check_topic_publisher_count(target_acceleration_topic)) {
        RCLCPP_WARN_THROTTLE(
          get_node()->get_logger(),
          *get_node()->get_clock(),
          1000,
          "Ignoring message on '%s' due to multiple publishers detected!",
          target_acceleration_topic.c_str());
        return;
      }
      target_acceleration_buffer_.writeFromNonRT(msg);
      new_target_acceleration_ = true;
    };
    acceleration_sub_ = get_node()->create_subscription<geometry_msgs::msg::AccelStamped>(
      target_acceleration_topic, rclcpp::QoS(1), target_acceleration_callback);
    RCLCPP_INFO(get_node()->get_logger(),
      "Inertia term ON: topic %s (base frame), feed-forward %.2f, zero after %.3f s without a message",
      target_acceleration_topic.c_str(), params_.acceleration_feedforward, params_.target_twist_timeout);
  } else {
    acceleration_sub_.reset();
  }

  energy_tank_publisher_.reset();
  if (params_.energy_tank.enabled) {
    const auto & tank = params_.energy_tank;
    if (!params_.limit_error || params_.use_operational_space) {
      RCLCPP_ERROR(get_node()->get_logger(),
        "energy_tank needs limit_error and is not available with use_operational_space: it counts the clipped spring's energy.");
      return CallbackReturn::ERROR;
    }
    const auto tank_topic = tank.topic.empty() ? std::string("gains_in_force") : tank.topic;
    energy_tank_publisher_ =
      std::make_shared<realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>>(
        get_node()->create_publisher<std_msgs::msg::Float64MultiArray>(tank_topic, rclcpp::QoS(1)));
    energy_tank_msg_.data.assign(
      21 + 2 * task_frame::Matrix6d::SizeAtCompileTime + (params_.compliance_centre.enabled ? 3 : 0), 0.0);
    RCLCPP_INFO(get_node()->get_logger(),
      "Energy tank ON: ceiling %.4f J, %s at each activation; gains in force on %s at %.0f Hz",
      tank.ceiling_j, tank.start_full ? "full" : "empty", tank_topic.c_str(), tank.publish_rate);
  } else {
    RCLCPP_INFO(get_node()->get_logger(), "Energy tank OFF (energy_tank.enabled false): gain changes apply at once");
  }

  // Initialize all control vectors with appropriate dimensions
  tau_task = Eigen::VectorXd::Zero(model_.nv);
  tau_joint_limits = Eigen::VectorXd::Zero(model_.nv);
  tau_secondary = Eigen::VectorXd::Zero(model_.nv);
  tau_nullspace = Eigen::VectorXd::Zero(model_.nv);
  tau_friction = Eigen::VectorXd::Zero(model_.nv);
  tau_coriolis = Eigen::VectorXd::Zero(model_.nv);
  tau_gravity = Eigen::VectorXd::Zero(model_.nv);
  tau_wrench = Eigen::VectorXd::Zero(model_.nv);
  tau_d = Eigen::VectorXd::Zero(model_.nv);

  // Initialize target state vectors
  target_position_ = Eigen::Vector3d::Zero();
  target_orientation_ = Eigen::Quaterniond::Identity();
  target_wrench_ = Eigen::VectorXd::Zero(6);
  desired_position_ = Eigen::Vector3d::Zero();
  desired_orientation_ = Eigen::Quaterniond::Identity();

  // Initialize error vector
  error = Eigen::VectorXd::Zero(6);
  max_delta_ = Eigen::VectorXd::Zero(6);

  // Initialize nullspace projection matrix
  nullspace_projection = Eigen::MatrixXd::Identity(model_.nv, model_.nv);

#if HAS_ROS2_CONTROL_INTROSPECTION
  if (params_.enable_introspection) {
    RCLCPP_INFO(get_node()->get_logger(), "Enabling ROS2 Control Introspection for debugging.");
    this->enable_introspection(true);
    for (int i = 0; i < tau_task.size(); ++i) {
      REGISTER_ROS2_CONTROL_INTROSPECTION("tau_task_" + std::to_string(i), &tau_task[i]);
      REGISTER_ROS2_CONTROL_INTROSPECTION("tau_desired_" + std::to_string(i), &tau_d[i]);
    }
    for (int i = 0; i < error.size(); ++i) {
      REGISTER_ROS2_CONTROL_INTROSPECTION("error_" + std::to_string(i), &error[i]);
    }
    REGISTER_ROS2_CONTROL_INTROSPECTION("target_position_x", &target_position_[0]);
    REGISTER_ROS2_CONTROL_INTROSPECTION("target_position_y", &target_position_[1]);
    REGISTER_ROS2_CONTROL_INTROSPECTION("target_position_z", &target_position_[2]);
    for (int i = 0; i < target_orientation_.coeffs().size(); ++i) {
      REGISTER_ROS2_CONTROL_INTROSPECTION(
        "target_orientation_" + std::to_string(i), &target_orientation_.coeffs()[i]);
    }
    for (int i = 0; i < q_target.size(); ++i) {
      REGISTER_ROS2_CONTROL_INTROSPECTION("q_target_" + std::to_string(i), &q_target[i]);
      REGISTER_ROS2_CONTROL_INTROSPECTION("q_ref_" + std::to_string(i), &q_ref[i]);
    }
  } else {
    RCLCPP_INFO(get_node()->get_logger(), "ROS2 Control Introspection is disabled.");
  }
#endif

  RCLCPP_INFO(get_node()->get_logger(), "State interfaces and control vectors initialized.");

  return CallbackReturn::SUCCESS;
}

void CartesianController::setStiffnessAndDamping() {
  if (use_topic_stiffness_) {
    stiffness = topic_stiffness_;
  } else {
    stiffness.setZero();
    stiffness.diagonal() << params_.task.k_pos_x, params_.task.k_pos_y, params_.task.k_pos_z,
      params_.task.k_rot_x, params_.task.k_rot_y, params_.task.k_rot_z;
  }

  // Clamp stiffness to [0, max_stiffness]
  const double max_k_trans = params_.variable_max_stiffness.translational;
  const double max_k_rot = params_.variable_max_stiffness.rotational;
  for (int i = 0; i < 3; ++i) {
    if (stiffness(i, i) < 0.0 || stiffness(i, i) > max_k_trans) {
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 100,
        "Translational stiffness[%d]=%.1f out of [0, %.1f], clamping.", i, stiffness(i, i), max_k_trans);
      stiffness(i, i) = std::clamp(stiffness(i, i), 0.0, max_k_trans);
    }
  }
  for (int i = 3; i < 6; ++i) {
    if (stiffness(i, i) < 0.0 || stiffness(i, i) > max_k_rot) {
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 100,
        "Rotational stiffness[%d]=%.1f out of [0, %.1f], clamping.", i, stiffness(i, i), max_k_rot);
      stiffness(i, i) = std::clamp(stiffness(i, i), 0.0, max_k_rot);
    }
  }

  requested_stiffness_ = stiffness.diagonal();

  damping.setZero();
  // For each axis, use explicit damping if > 0, otherwise compute from stiffness
  damping.diagonal()
    << (params_.task.d_pos_x > 0 ? params_.task.d_pos_x : 2.0 * std::sqrt(params_.task.k_pos_x)),
    (params_.task.d_pos_y > 0 ? params_.task.d_pos_y : 2.0 * std::sqrt(params_.task.k_pos_y)),
    (params_.task.d_pos_z > 0 ? params_.task.d_pos_z : 2.0 * std::sqrt(params_.task.k_pos_z)),
    (params_.task.d_rot_x > 0 ? params_.task.d_rot_x : 2.0 * std::sqrt(params_.task.k_rot_x)),
    (params_.task.d_rot_y > 0 ? params_.task.d_rot_y : 2.0 * std::sqrt(params_.task.k_rot_y)),
    (params_.task.d_rot_z > 0 ? params_.task.d_rot_z : 2.0 * std::sqrt(params_.task.k_rot_z));

  nullspace_stiffness.setZero();
  nullspace_damping.setZero();

  auto weights = Eigen::VectorXd(model_.nv);
  for (size_t i = 0; i < params_.joints.size(); ++i) {
    weights[i] = params_.nullspace.weights.joints_map.at(params_.joints.at(i)).value;
  }
  nullspace_stiffness.diagonal() << params_.nullspace.stiffness * weights;

  // For nullspace, use explicit damping if > 0, otherwise compute from stiffness
  if (params_.nullspace.damping > 0) {
    nullspace_damping.diagonal() = params_.nullspace.damping * weights;
  } else {
    nullspace_damping.diagonal() = 2.0 * nullspace_stiffness.diagonal().cwiseSqrt();
  }
}

void CartesianController::updateCurrentState(bool initialize) {
  auto num_joints = params_.joints.size();
  for (size_t i = 0; i < num_joints; i++) {
    auto joint_name = params_.joints[i];
    auto joint_id = model_.getJointId(joint_name);  // pinocchio joind id might be different
    auto joint = model_.joints[joint_id];

#if ROS2_VERSION_ABOVE_HUMBLE
    double q_meas = state_interfaces_[i].get_optional().value_or(q[i]);
    double dq_meas = state_interfaces_[num_joints + i].get_optional().value_or(dq[i]);
#else
    double q_meas = state_interfaces_[i].get_value();
    double dq_meas = state_interfaces_[num_joints + i].get_value();
#endif
    
    q_ref[i] = initialize 
      ? q_meas
      : exponential_moving_average(q_ref[i], q_target[i], params_.filter.q_ref);

    q[i] = initialize
      ? q_meas
      : exponential_moving_average(q[i], q_meas, params_.filter.q);    
    
    if (continous_joint_types.count(joint.shortname())) { // Then we are handling a continous
                                                          // joint that is SO(2)
      q_pin[joint.idx_q()] = std::cos(q[i]);
      q_pin[joint.idx_q() + 1] = std::sin(q[i]);
    } else {  // simple revolute joint case
      q_pin[joint.idx_q()] = q[i];
    }

    dq[i] = initialize
      ? dq_meas
      : exponential_moving_average(dq[i], dq_meas, params_.filter.dq);

    q_target[i] = initialize ? q_meas : q_target[i];
  }
}

CallbackReturn
CartesianController::on_activate(const rclcpp_lifecycle::State & /*previous_state*/) {
  
  // Update the current state with initial measurements (no EMA filtering)
  // to avoid large initial errors
  updateCurrentState(true);

  pinocchio::forwardKinematics(model_, data_, q_pin, dq);
  pinocchio::updateFramePlacements(model_, data_);

  end_effector_pose = data_.oMf[end_effector_frame_id];

  target_position_ = end_effector_pose.translation();
  target_orientation_ = Eigen::Quaterniond(end_effector_pose.rotation());
  desired_position_ = target_position_;
  desired_orientation_ = target_orientation_;
  new_target_twist_ = false;
  target_twist_.setZero();
  target_twist_time_.reset();
  desired_twist_.setZero();
  new_target_acceleration_ = false;
  target_acceleration_.setZero();
  target_acceleration_time_.reset();
  desired_acceleration_.setZero();
  const auto & tank = params_.energy_tank;
  energy_tank_.reset(
    tank.start_full ? tank.ceiling_j : 0.0, tank.ceiling_j,
    tank.price_full_stretch ? energy_tank::Pricing::kFullStretch : energy_tank::Pricing::kClippedSpring);
  damping_work_.reset();
  energy_tank_publish_time_.reset();
  std::fill(energy_tank_msg_.data.begin(), energy_tank_msg_.data.end(), 0.0);
  if (params_.energy_tank.enabled && !params_.use_task_frame) {
    task_frame_state_.ref = params_.use_local_jacobian ? task_frame::Reference::kTool : task_frame::Reference::kBase;
    task_frame_state_.q = Eigen::Quaterniond::Identity();
  }

  RCLCPP_INFO(get_node()->get_logger(), "Controller activated.");
  return CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn
CartesianController::on_deactivate(const rclcpp_lifecycle::State & /*previous_state*/) {
  return CallbackReturn::SUCCESS;
}

void CartesianController::parse_target_pose_() {
  auto msg = *target_pose_buffer_.readFromRT();
  target_position_ << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
  target_orientation_ = Eigen::Quaterniond(
    msg->pose.orientation.w,
    msg->pose.orientation.x,
    msg->pose.orientation.y,
    msg->pose.orientation.z);
}

void CartesianController::parse_target_joint_() {
  auto msg = *target_joint_buffer_.readFromRT();
  if (msg->position.size()) {
    for (size_t i = 0; i < msg->position.size(); ++i) {
      q_target[i] = msg->position[i];
    }
    /*filterJointValues(msg->name, msg->position, params_.joints, q_ref);*/
  }
  if (msg->velocity.size()) {
    for (size_t i = 0; i < msg->position.size(); ++i) {
      dq_ref[i] = msg->velocity[i];
    }
    /*filterJointValues(msg->name, msg->velocity, params_.joints, dq_ref);*/
  }
}

void CartesianController::parse_target_wrench_() {
  auto msg = *target_wrench_buffer_.readFromRT();
  target_wrench_ << msg->wrench.force.x, msg->wrench.force.y, msg->wrench.force.z,
    msg->wrench.torque.x, msg->wrench.torque.y, msg->wrench.torque.z;
}

void CartesianController::parse_target_stiffness_() {
  auto msg = *target_stiffness_buffer_.readFromRT();
  if (msg->data.size() != 6) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "Variable stiffness message must have exactly 6 elements, got %zu. Ignoring.",
      msg->data.size());
    return;
  }
  const double max_k_trans = params_.variable_max_stiffness.translational;
  const double max_k_rot = params_.variable_max_stiffness.rotational;
  std::array<double, 6> vals = {msg->data[0], msg->data[1], msg->data[2],
                                msg->data[3], msg->data[4], msg->data[5]};
  for (int i = 0; i < 3; ++i) {
    if (vals[i] < 0.0 || vals[i] > max_k_trans) {
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 100,
        "Topic stiffness[%d]=%.1f out of [0, %.1f], clamping.", i, vals[i], max_k_trans);
      vals[i] = std::clamp(vals[i], 0.0, max_k_trans);
    }
  }
  for (int i = 3; i < 6; ++i) {
    if (vals[i] < 0.0 || vals[i] > max_k_rot) {
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 100,
        "Topic stiffness[%d]=%.1f out of [0, %.1f], clamping.", i, vals[i], max_k_rot);
      vals[i] = std::clamp(vals[i], 0.0, max_k_rot);
    }
  }
  topic_stiffness_.setZero();
  topic_stiffness_.diagonal() << vals[0], vals[1], vals[2], vals[3], vals[4], vals[5];
  use_topic_stiffness_ = true;
  RCLCPP_INFO_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 100,
    "Variable stiffness received: [%.1f, %.1f, %.1f, %.1f, %.1f, %.1f]",
    vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]);
}

void CartesianController::parse_target_damping_ratio_() {
  auto msg = *target_damping_ratio_buffer_.readFromRT();
  if (msg->data.size() != 6) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Damping ratio message must have exactly 6 elements, got %zu. Ignoring.", msg->data.size());
    return;
  }
  for (const double v : msg->data) {
    if (!std::isfinite(v)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "Damping ratio message contains NaN/Inf. Ignoring.");
      return;
    }
  }
  const double lo = params_.variable_damping_ratio.min;
  const double hi = std::max(params_.variable_damping_ratio.max, lo);
  for (int i = 0; i < 6; ++i) {
    double v = msg->data[i];
    if (v < lo || v > hi) {
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "Damping ratio[%d]=%.3f out of [%.2f, %.2f], clamping.", i, v, lo, hi);
      v = std::clamp(v, lo, hi);
    }
    damping_ratio_[i] = v;
  }
  if (!use_damping_ratio_) {
    RCLCPP_INFO(get_node()->get_logger(),
      "First damping ratio received: [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]; damping now follows "
      "2 ratio sqrt(k m) on the effective mass.",
      damping_ratio_[0], damping_ratio_[1], damping_ratio_[2],
      damping_ratio_[3], damping_ratio_[4], damping_ratio_[5]);
  }
  use_damping_ratio_ = true;
}

void CartesianController::parse_target_error_clip_() {
  auto msg = *target_error_clip_buffer_.readFromRT();
  if (msg->data.size() != 6) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Error clip message must have exactly 6 elements, got %zu. Ignoring.", msg->data.size());
    return;
  }
  for (const double v : msg->data) {
    if (!std::isfinite(v)) {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "Error clip message contains NaN/Inf. Ignoring.");
      return;
    }
  }
  for (int i = 0; i < 6; ++i) {
    const double hi = i < 3 ? params_.variable_error_clip.max_translational
                            : params_.variable_error_clip.max_rotational;
    double v = msg->data[i];
    if (v < 0.0 || v > hi) {
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "Error clip[%d]=%.4f out of [0, %.3f], clamping.", i, v, hi);
      v = std::clamp(v, 0.0, hi);
    }
    topic_error_clip_[i] = v;
  }
  if (!use_topic_error_clip_) {
    RCLCPP_INFO(get_node()->get_logger(),
      "First error clip received: [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]; it replaces task.error_clip.",
      topic_error_clip_[0], topic_error_clip_[1], topic_error_clip_[2],
      topic_error_clip_[3], topic_error_clip_[4], topic_error_clip_[5]);
  }
  use_topic_error_clip_ = true;
}

void CartesianController::parse_target_task_frame_() {
  auto msg = *target_task_frame_buffer_.readFromRT();
  if (!msg) {
    return;
  }
  task_frame::Reference ref;
  if (!task_frame::parse_reference(msg->header.frame_id, ref)) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Task frame refused: header.frame_id must be \"base\" or \"tool\"; keeping the last valid frame.");
    return;
  }
  Eigen::Quaterniond q;
  if (!task_frame::normalise_quaternion(
        msg->quaternion.x, msg->quaternion.y, msg->quaternion.z, msg->quaternion.w, q)) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Task frame refused: quaternion non-finite or of zero norm; keeping the last valid frame.");
    return;
  }
  if (!task_frame_received_) {
    const std::string pace = params_.task_frame.rate_limited
      ? fmt::format("at {:.3f} rad/s", params_.task_frame.max_rate) : std::string("at once");
    RCLCPP_INFO(get_node()->get_logger(),
      "First task frame received (%s, q xyzw [%.4f %.4f %.4f %.4f]); the frame in use follows it %s.",
      ref == task_frame::Reference::kBase ? "base" : "tool", q.x(), q.y(), q.z(), q.w(), pace.c_str());
  }
  task_frame_received_ = true;
  task_frame_state_.command(ref, q);
}

void CartesianController::parse_target_compliance_centre_() {
  auto msg = *target_compliance_centre_buffer_.readFromRT();
  if (!msg) {
    return;
  }
  const Eigen::Vector3d r(msg->point.x, msg->point.y, msg->point.z);
  if (msg->header.frame_id != "tool" || !r.allFinite()) {
    RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Centre of compliance refused: header.frame_id must be \"tool\" and the point finite; keeping the last valid one.");
    return;
  }
  centre_command_ = r;
}

void CartesianController::centre_error_() {
  centred_ = false;
  if (!params_.compliance_centre.enabled) {
    return;
  }
  if (!params_.energy_tank.enabled) {
    centre_ = centre_command_;
  }
  centre_law_ = compliance_centre::in_law_frame(centre_, params_.use_local_jacobian, end_effector_pose.rotation());
  centred_ = !(centre_.array() == 0.0).all();
  if (centred_) {
    error = compliance_centre::at_centre(centre_law_, error);
  }
}

task_frame::Vector6d CartesianController::law_twist_(const task_frame::Vector6d & twist_base) const {
  const task_frame::Vector6d law =
    target_twist::in_law_frame(twist_base, params_.use_local_jacobian, end_effector_pose.rotation());
  return centred_ ? compliance_centre::at_centre(centre_law_, law) : law;
}

void CartesianController::update_desired_twist_(const rclcpp::Time & time) {
  if (new_target_twist_.exchange(false)) {
    const auto msg = *target_twist_buffer_.readFromRT();
    const auto & t = msg->twist;
    task_frame::Vector6d twist;
    twist << t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z;
    if (twist.allFinite()) {
      target_twist_ = twist;
      target_twist_time_ = time;
    } else {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(), *get_node()->get_clock(), 1000, "Target twist contains NaN/Inf. Ignoring.");
    }
  }
  if (target_twist_time_ && (time - *target_twist_time_).seconds() > params_.target_twist_timeout) {
    target_twist_.setZero();
    target_twist_time_.reset();
  }
  desired_twist_ = exponential_moving_average(desired_twist_, target_twist_, params_.filter.target_pose);
}

void CartesianController::update_desired_acceleration_(const rclcpp::Time & time) {
  if (new_target_acceleration_.exchange(false)) {
    const auto msg = *target_acceleration_buffer_.readFromRT();
    const auto & a = msg->accel;
    task_frame::Vector6d acceleration;
    acceleration << a.linear.x, a.linear.y, a.linear.z, a.angular.x, a.angular.y, a.angular.z;
    if (acceleration.allFinite()) {
      target_acceleration_ = acceleration;
      target_acceleration_time_ = time;
    } else {
      RCLCPP_WARN_THROTTLE(
        get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "Target acceleration contains NaN/Inf. Ignoring.");
    }
  }
  if (target_acceleration_time_ && (time - *target_acceleration_time_).seconds() > params_.target_twist_timeout) {
    target_acceleration_.setZero();
    target_acceleration_time_.reset();
  }
  desired_acceleration_ =
    exponential_moving_average(desired_acceleration_, target_acceleration_, params_.filter.target_pose);
}

void CartesianController::update_effective_mass_() {
  const auto & p = params_.variable_damping_ratio;
  Lambda_inv_.setIdentity();
  inertia_bounded_ = false;

  if (params_.use_operational_space) {
    // tau = J^T Mx (K e - D v): the closed loop already has unit mass on every axis.
    Lambda_.setIdentity();
    effective_mass_.setOnes();
    return;
  }
  // Joint-space inertia from the URDF plus the armature it does not carry, then the operational-space
  // inertia Lambda = (J M^-1 J^T)^-1 in the frame J is expressed in (the tool's with use_local_jacobian).
  pinocchio::crba(model_, data_, q_pin);
  M_arm_ = data_.M;
  M_arm_.triangularView<Eigen::StrictlyLower>() = M_arm_.transpose().triangularView<Eigen::StrictlyLower>();
  M_arm_.diagonal() += joint_armature_;
  M_arm_llt_.compute(M_arm_);
  if (M_arm_llt_.info() != Eigen::Success || !J.allFinite()) {
    RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Mass matrix factorisation failed; keeping the previous effective masses.");
    return;
  }
  Minv_Jt_ = M_arm_llt_.solve(J.transpose());
  Lambda_inv_ = J * Minv_Jt_;
  // Damped inverse: bounded near singular configurations; the mass and inertia limits below bound it again.
  task_frame::Matrix6d Lambda = pseudo_inverse(Lambda_inv_, params_.operational_space_regularization);
  if (task_frame_rotated_) {
    // Task-frame law: the inertia and its inverse along the task axes, Rbar^T Lambda Rbar.
    Lambda = task_frame::matrix_to_task(task_frame_R_, Lambda);
    Lambda_inv_ = task_frame::matrix_to_task(task_frame_R_, Lambda_inv_);
  }
  damping_design::Vector6d lo, hi;
  for (int i = 0; i < 6; ++i) {
    lo[i] = i < 3 ? p.min_mass : p.min_inertia;
    hi[i] = std::max(i < 3 ? p.max_mass : p.max_inertia, lo[i]);
  }
  const auto bounded = damping_design::bounded_inertia(Lambda, lo, hi);
  if (!bounded) {
    RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Operational-space inertia not finite; keeping the previous one.");
    return;
  }
  Lambda_ = bounded->inertia;
  effective_mass_ = bounded->mass;
  inertia_bounded_ = bounded->bounded;
  if (inertia_bounded_) {
    const damping_design::Vector6d m = Lambda.diagonal();
    RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Operational-space inertia at its limits (variable_damping_ratio min/max_mass, min/max_inertia): diagonal "
      "[%.3g %.3g %.3g %.3g %.3g %.3g] -> [%.3g %.3g %.3g %.3g %.3g %.3g], couplings kept",
      m[0], m[1], m[2], m[3], m[4], m[5], effective_mass_[0], effective_mass_[1], effective_mass_[2],
      effective_mass_[3], effective_mass_[4], effective_mass_[5]);
  }
}

void CartesianController::update_damping_from_ratio_() {
  const auto & p = params_.variable_damping_ratio;
  const damping_design::Vector6d k = stiffness.diagonal();

  damping_design::Damping d;
  if (modal_damping_) {
    // The six ratios are task.damping_ratio's one (no ratio topic under the modal design).
    const auto modal = damping_design::modal(Lambda_, k, damping_ratio_[0]);
    if (!modal) {
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "Operational-space inertia not positive definite; keeping the previous damping.");
      return;
    }
    d = *modal;
  } else {
    d = damping_design::per_axis(k, effective_mass_, damping_ratio_);
  }

  // Sampled-damping guard: the damper alone gives a joint-space update dq <- (I - dt M^-1 J^T D J) dq per cycle;
  // dt lambda_max(M^-1 J^T D J) = dt lambda_max(Lambda^-1 D) must stay well below the instability.
  damping_guard_scale_ = 1.0;
  const unsigned int rate = get_update_rate();
  if (p.max_damping_step > 0.0 && rate > 0 && !params_.use_operational_space) {
    const double step = damping_design::sampled_step(Lambda_inv_, d.factor, 1.0 / static_cast<double>(rate));
    if (std::isfinite(step) && step > p.max_damping_step) {
      damping_guard_scale_ = p.max_damping_step / step;
      d.matrix *= damping_guard_scale_;
      RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
        "Sampled-damping guard: dt lambda_max(Lambda^-1 D) %.3g above variable_damping_ratio.max_damping_step %.3g; "
        "damping scaled by %.3f (inertia diagonal [%.3g %.3g %.3g %.3g %.3g %.3g]%s)",
        step, p.max_damping_step, damping_guard_scale_, effective_mass_[0], effective_mass_[1], effective_mass_[2],
        effective_mass_[3], effective_mass_[4], effective_mass_[5], inertia_bounded_ ? ", at its limits" : "");
    }
  }

  damping = d.matrix;

  const damping_design::Vector6d dd = d.matrix.diagonal();
  RCLCPP_INFO_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 2000,
    "Damping ratio rule: design %s, ratio [%.2f %.2f %.2f %.2f %.2f %.2f], k [%.1f %.1f %.1f %.2f %.2f %.2f], "
    "m [%.3f %.3f %.3f %.4f %.4f %.4f], d (diagonal) [%.2f %.2f %.2f %.3f %.3f %.3f], guard %.3f, "
    "clip [%.4f %.4f %.4f %.3f %.3f %.3f]",
    modal_damping_ ? "modal" : "per axis",
    damping_ratio_[0], damping_ratio_[1], damping_ratio_[2],
    damping_ratio_[3], damping_ratio_[4], damping_ratio_[5],
    k[0], k[1], k[2], k[3], k[4], k[5],
    effective_mass_[0], effective_mass_[1], effective_mass_[2],
    effective_mass_[3], effective_mass_[4], effective_mass_[5],
    dd[0], dd[1], dd[2], dd[3], dd[4], dd[5], damping_guard_scale_,
    max_delta_[0], max_delta_[1], max_delta_[2], max_delta_[3], max_delta_[4], max_delta_[5]);
}

void CartesianController::set_task_axes_() {
  task_frame_R_ = task_frame::task_axes_in_law_frame(
    task_frame_state_.q, task_frame_state_.ref, params_.use_local_jacobian, end_effector_pose.rotation());
  task_frame_rotated_ = !task_frame::is_identity(task_frame_R_);
}

void CartesianController::apply_energy_tank_() {
  using task_frame::Reference;
  const Eigen::Quaterniond q_base_tool(end_effector_pose.rotation());
  auto & frame = task_frame_state_;

  energy_tank::Gains requested;
  requested.q = task_frame::change_reference(frame.q, frame.ref, Reference::kBase, q_base_tool);
  requested.k = requested_stiffness_;
  requested.clip = max_delta_;
  requested.centre = end_effector_pose.rotation() * centre_command_;
  task_frame::Vector6d error_base = error;
  if (params_.use_local_jacobian) {
    error_base = task_frame::from_task(end_effector_pose.rotation(), error_base);
  }

  admission_ = energy_tank_.request(requested, error_base);
  stiffness.diagonal() = admission_.gains.k;
  max_delta_ = admission_.gains.clip;
  centre_ = end_effector_pose.rotation().transpose() * admission_.gains.centre;
  if (admission_.held()) {
    // The turn that passed becomes the frame in use, from which the next cycle turns on toward the command.
    frame.q = task_frame::change_reference(admission_.gains.q, Reference::kBase, frame.ref, q_base_tool);
    set_task_axes_();
  }
}

void CartesianController::fill_energy_tank_() {
  const unsigned int rate = get_update_rate();
  if (rate == 0) {
    return;
  }
  const Eigen::Matrix3d R_base_tool = end_effector_pose.rotation();
  const Eigen::Matrix3d R_base_law = params_.use_local_jacobian ? R_base_tool : Eigen::Matrix3d(Eigen::Matrix3d::Identity());
  const task_frame::Vector6d k = stiffness.diagonal();
  const task_frame::Matrix6d D = damping;
  const task_frame::Vector6d twist = J * dq;

  // The inertia term as the law computed it, before its force bound: the rest besides the spring is the damper's.
  task_frame::Vector6d inertia = task_frame::Vector6d::Zero();
  if (params_.use_target_twist && params_.acceleration_feedforward > 0.0) {
    const auto & clip = params_.task.error_clip;
    task_frame::Vector6d configured_clip;
    configured_clip << clip.x, clip.y, clip.z, clip.rx, clip.ry, clip.rz;
    const task_frame::Vector6d share = target_twist::clip_share(max_delta_, configured_clip);
    inertia = params_.acceleration_feedforward * effective_mass_.cwiseProduct(share.cwiseProduct(task_frame::to_task(
      task_frame_R_, law_twist_(desired_acceleration_))));
  }

  energy_tank::Damper damper;
  if (task_frame_rotated_ || params_.use_target_twist) {
    damper = energy_tank::damper(task_frame_R_, R_base_law, task_wrench_, task_error_, k, D, twist, inertia);
  } else {
    damper.force = -task_frame::from_task(R_base_law, D * twist);
  }
  task_frame::Vector6d twist_base = task_frame::from_task(R_base_law, twist);
  if (centred_) {
    // The damper and the twist at the tool point, so that a move of the centre between two cycles changes nothing of the
    // heat: g^T (u - v) is the same at every point.
    const Eigen::Vector3d r_base = R_base_tool * centre_;
    damper.force = compliance_centre::wrench_at_tool(r_base, damper.force);
    damper.far_end = compliance_centre::velocity_at_tool(r_base, damper.far_end);
    twist_base = task_frame::from_task(R_base_law, J_tool_ * dq);
  }
  energy_tank_.fill(damping_work_.step(twist_base, damper, 1.0 / static_cast<double>(rate)));
}

void CartesianController::publish_energy_tank_(const rclcpp::Time & time) {
  auto & data = energy_tank_msg_.data;
  data[17] = std::max(data[17], admission_.pending);
  data[18] = admission_.held() ? 1.0 : data[18];
  if (energy_tank_publish_time_ &&
      (time - *energy_tank_publish_time_).seconds() < 1.0 / params_.energy_tank.publish_rate) {
    return;
  }
  for (int i = 0; i < 6; ++i) {
    data[i] = admission_.gains.k[i];
    data[6 + i] = admission_.gains.clip[i];
  }
  const Eigen::Quaterniond & axes = admission_.gains.q;
  data[12] = axes.x();
  data[13] = axes.y();
  data[14] = axes.z();
  data[15] = axes.w();
  data[16] = energy_tank_.level();
  data[19] = energy_tank_.added();
  data[20] = energy_tank_.credited();
  // The damping and the operational-space inertia along and about the same axes, each 6 x 6 (symmetric).
  constexpr int kMatrix = task_frame::Matrix6d::SizeAtCompileTime;
  Eigen::Map<task_frame::Matrix6d>(data.data() + 21) = damping;
  Eigen::Map<task_frame::Matrix6d>(data.data() + 21 + kMatrix) = Lambda_;
  if (params_.compliance_centre.enabled) {
    // The centre in force in the tool, m: the point the stiffness, damping and inertia above are given at.
    for (int i = 0; i < 3; ++i) {
      data[21 + 2 * kMatrix + i] = centre_[i];
    }
  }
#if REALTIME_TOOLS_NEW_API
  const bool sent = energy_tank_publisher_->try_publish(energy_tank_msg_);
#else
  const bool sent = energy_tank_publisher_->trylock();
  if (sent) {
    energy_tank_publisher_->msg_ = energy_tank_msg_;
    energy_tank_publisher_->unlockAndPublish();
  }
#endif
  if (sent) {
    energy_tank_publish_time_ = time;
    data[17] = data[18] = 0.0;
  }
}

void CartesianController::log_debug_info(const rclcpp::Time & time) {
  if (!params_.log.enabled) {
    return;
  }
  if (params_.log.robot_state) {
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "nq: " << model_.nq << ", nv: " << model_.nv);

    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "end_effector_pos" << end_effector_pose.translation());
    /*RCLCPP_INFO_STREAM_THROTTLE(get_node()->get_logger(),
       * *get_node()->get_clock(),*/
    /*                            1000, "end_effector_rot" <<
       * end_effector_pose.rotation());*/
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "q: " << q.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "q_pin: " << q_pin.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "dq: " << dq.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "J: " << J);
  }

  if (params_.log.control_values) {
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "error: " << error.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "max_delta: " << max_delta_.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "q_ref: " << q_ref.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "dq_ref: " << dq_ref.transpose());
  }

  if (params_.log.controller_parameters) {
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "stiffness: " << stiffness);
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "damping: " << damping);
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "nullspace_stiffness: " << nullspace_stiffness);
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "nullspace_damping: " << nullspace_damping);
  }

  if (params_.log.limits) {
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "joint_limits: " << model_.lowerPositionLimit.transpose() << ", "
                       << model_.upperPositionLimit.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "velocity_limits: " << model_.velocityLimit);
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "effort_limits: " << model_.effortLimit);
  }

  if (params_.log.computed_torques) {
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "tau_task: " << tau_task.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "tau_joint_limits: " << tau_joint_limits.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "tau_nullspace: " << tau_nullspace.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "tau_friction: " << tau_friction.transpose());
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "tau_coriolis: " << tau_coriolis.transpose());
  }

  if (params_.log.dynamic_params) {
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "M: " << data_.M);
    /*RCLCPP_INFO_STREAM_THROTTLE(get_node()->get_logger(),
       * *get_node()->get_clock(),*/
    /*                            1000, "Mx: " << Mx);*/
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "Minv: " << data_.Minv);
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      1000,
      "nullspace projector: " << nullspace_projection);
  }

  if (params_.log.timing) {
    auto t_end = get_node()->get_clock()->now();
    RCLCPP_INFO_STREAM_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      2000,
      "Control loop needed: " << (t_end.nanoseconds() - time.nanoseconds()) * 1e-6 << " ms");
  }
}

bool CartesianController::check_topic_publisher_count(const std::string & topic_name) {
  auto topic_info = get_node()->get_publishers_info_by_topic(topic_name);
  size_t publisher_count = topic_info.size();

  if (publisher_count > max_allowed_publishers_) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(),
      *get_node()->get_clock(),
      2000,
      "Topic '%s' has %zu publishers (expected max: %zu). Multiple command sources detected!",
      topic_name.c_str(),
      publisher_count,
      max_allowed_publishers_);

    if (!multiple_publishers_detected_) {
      RCLCPP_ERROR(
        get_node()->get_logger(),
        "SAFETY WARNING: Multiple publishers detected on topic '%s'! "
        "Ignoring commands from this topic to prevent conflicting control signals.",
        topic_name.c_str());
      multiple_publishers_detected_ = true;
    }
    return false;
  }

  if (multiple_publishers_detected_ && publisher_count <= max_allowed_publishers_) {
    RCLCPP_INFO(
      get_node()->get_logger(),
      "Publisher conflict resolved on topic '%s'. Resuming message processing.",
      topic_name.c_str());
    multiple_publishers_detected_ = false;
  }

  return true;
}

}  // namespace crisp_controllers
#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(
  crisp_controllers::CartesianController, controller_interface::ControllerInterface)
