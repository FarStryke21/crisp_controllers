#pragma once

/**
 * @file cartesian_controller.hpp
 * @brief Cartesian controller implementation for robot manipulation (supports impedance and OSC)
 */

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>

#include <Eigen/Dense>  // NOLINT(build/include_order)
#include <Eigen/Cholesky>  // NOLINT(build/include_order)

#include <controller_interface/controller_interface.hpp>
#include <geometry_msgs/msg/accel_stamped.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/quaternion_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/multibody/fwd.hpp>
#include <rclcpp/rclcpp.hpp>

#include <crisp_controllers/utils/compliance_centre.hpp>
#include <crisp_controllers/utils/damping_design.hpp>
#include <crisp_controllers/utils/energy_tank.hpp>
#include <crisp_controllers/utils/ros2_version.hpp>
#include <crisp_controllers/utils/target_twist.hpp>
#include <crisp_controllers/utils/task_frame.hpp>

#if ROS2_VERSION_ABOVE_HUMBLE
#include <crisp_controllers/cartesian_controller_parameters.hpp>
#else
#include <cartesian_controller_parameters.hpp>
#endif

#include <sensor_msgs/msg/joint_state.hpp>
#include "realtime_tools/realtime_buffer.hpp"
#include "realtime_tools/realtime_publisher.hpp"

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace crisp_controllers {

/**
 * @brief Controller implementing Cartesian control
 *
 * This controller implements Cartesian control for robotic manipulation,
 * supporting both impedance control and operational space control (OSC),
 * allowing for compliant interaction with the environment while maintaining
 * desired position and orientation targets.
 */
class CartesianController : public controller_interface::ControllerInterface {
public:
  /**
   * @brief Get the command interface configuration
   * @return Interface configuration specifying required command interfaces
   */
  [[nodiscard]] controller_interface::InterfaceConfiguration
  command_interface_configuration() const override;

  /**
   * @brief Get the state interface configuration
   * @return Interface configuration specifying required state interfaces
   */
  [[nodiscard]] controller_interface::InterfaceConfiguration
  state_interface_configuration() const override;

  /**
   * @brief Update function called periodically
   * @param time Current time
   * @param period Time since last update
   * @return Success/failure of update
   */
  controller_interface::return_type
  update(const rclcpp::Time & time, const rclcpp::Duration & period) override;

  /**
   * @brief Initialize the controller
   * @return Success/failure of initialization
   */
  CallbackReturn on_init() override;

  /**
   * @brief Configure the controller
   * @param previous_state Previous lifecycle state
   * @return Success/failure of configuration
   */
  CallbackReturn on_configure(const rclcpp_lifecycle::State & previous_state) override;

  /**
   * @brief Activate the controller
   * @param previous_state Previous lifecycle state
   * @return Success/failure of activation
   */
  CallbackReturn on_activate(const rclcpp_lifecycle::State & previous_state) override;

  /**
   * @brief Deactivate the controller
   * @param previous_state Previous lifecycle state
   * @return Success/failure of deactivation
   */
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State & previous_state) override;

  /*CartesianImpedanceController();*/

private:
  /** @brief Subscription for target pose messages */
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
  /** @brief Subscription for target joint state messages */
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  /** @brief Subscription for target wrench messages */
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_sub_;
  /** @brief Subscription for variable stiffness messages */
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr stiffness_sub_;
  /** @brief Subscription for per-axis damping ratio messages */
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr damping_ratio_sub_;
  /** @brief Subscription for per-axis error clip messages */
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr error_clip_sub_;
  /** @brief Subscription for the task frame (created only with use_task_frame) */
  rclcpp::Subscription<geometry_msgs::msg::QuaternionStamped>::SharedPtr task_frame_sub_;
  /** @brief Subscription for the centre of compliance (created only with compliance_centre.enabled) */
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr compliance_centre_sub_;
  /** @brief Subscription for the target twist (created only with use_target_twist) */
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr twist_sub_;
  /** @brief Subscription for the target acceleration (created only with acceleration_feedforward above 0) */
  rclcpp::Subscription<geometry_msgs::msg::AccelStamped>::SharedPtr acceleration_sub_;

  /** @brief Flag to indicate if multiple publishers detected */
  bool multiple_publishers_detected_;

  /** @brief Expected maximum number of publishers per topic */
  size_t max_allowed_publishers_;

  /**
   * @brief Set the stiffness and damping matrices based on parameters
   */
  void setStiffnessAndDamping();

  /**
   * @brief Get the current state of the robot from hardware interfaces and update internal variables
   * @param initialize If set to true, initialize the exponential moving average filter with the current state 
   */
  void updateCurrentState(bool initialize = false);

  /**
   * @brief Reads the target pose in realtime loop from the buffer and parses it to be used in the controller.
   */
  void parse_target_pose_();

  /**
   * @brief Reads the target joint in realtime loop from the buffer and parses it to be used in the controller.
   */
  void parse_target_joint_();

  /**
   * @brief Reads the target wrench in realtime loop from the buffer and parses it to be used in the controller.
   */
  void parse_target_wrench_();

  /**
   * @brief Reads the target stiffness in realtime loop from the buffer and parses it to be used in the controller.
   */
  void parse_target_stiffness_();

  /**
   * @brief Reads the per-axis damping ratios in the realtime loop from the buffer (clamped to [min, max]).
   */
  void parse_target_damping_ratio_();

  /**
   * @brief Reads the per-axis error clip in the realtime loop from the buffer (clamped to [0, max]).
   */
  void parse_target_error_clip_();

  /**
   * @brief Lambda_, the operational-space inertia (J M^-1 J^T)^-1 at the current configuration within its mass and
   * inertia limits (utils/damping_design.hpp), effective_mass_ its diagonal, and Lambda_inv_, all along the axes the
   * damping is read in (J and the task frame must be up to date).
   */
  void update_effective_mass_();

  /**
   * @brief While damping ratios are in use: the damping matrix by task.damping_design from the stiffness in use and
   * update_effective_mass_ of this cycle (per axis: 2 ratio_i sqrt(k_i m_i); modal: 2 ratio Lambda_^1/2 (Lambda_^-1/2 K
   * Lambda_^-1/2)^1/2 Lambda_^1/2), then the sampled-damping guard. Overwrites the whole damping matrix.
   */
  void update_damping_from_ratio_();

  /**
   * @brief Reads the task frame command in the realtime loop from the buffer: frame_id "base" or "tool", a finite
   * quaternion of non-zero norm (normalised); anything else is refused and the last valid command is kept.
   */
  void parse_target_task_frame_();

  /**
   * @brief Reads the centre of compliance in the realtime loop from the buffer: frame_id "tool" and three finite numbers
   * (m); anything else is refused and the last valid centre is kept.
   */
  void parse_target_compliance_centre_();

  /**
   * @brief The centre in force this cycle in the law's frame, and the error taken there (compliance_centre.enabled; see
   * utils/compliance_centre.hpp). Without an energy tank the centre in force is the last command.
   */
  void centre_error_();

  /** @brief A twist in the base, in the law's frame at the centre in force. */
  task_frame::Vector6d law_twist_(const task_frame::Vector6d & twist_base) const;

  /**
   * @brief The target twist for this cycle (use_target_twist): the last message, zero once it is older than
   * target_twist_timeout, through the pose target's filter. A non-finite message is refused.
   */
  void update_desired_twist_(const rclcpp::Time & time);

  /** @brief The target acceleration for this cycle (acceleration_feedforward), by the target twist's rules. */
  void update_desired_acceleration_(const rclcpp::Time & time);

  /** @brief The task axes in the law's frame for the frame in use now (task_frame_R_, task_frame_rotated_). */
  void set_task_axes_();

  /**
   * @brief Passes this cycle's stiffness, frame and clip through the energy tank (energy_tank.enabled) and puts what it lets
   * through in their place: stiffness, max_delta_, task_frame_state_ and the task axes. Needs the unclipped error.
   */
  void apply_energy_tank_();

  /** @brief Fills the energy tank with the heat of the cycle that ends now and takes note of this cycle's damper. */
  void fill_energy_tank_();

  /** @brief Publishes the gains in force and the tank's state at energy_tank.publish_rate. */
  void publish_energy_tank_(const rclcpp::Time & time);

  bool new_target_pose_;
  bool new_target_joint_;
  bool new_target_wrench_;
  bool new_target_stiffness_ = false;
  bool use_topic_stiffness_ = false;
  bool new_target_damping_ratio_ = false;
  bool use_damping_ratio_ = false;
  /** @brief task.damping_design is "modal" (read only, set at configure) */
  bool modal_damping_ = false;
  bool new_target_error_clip_ = false;
  bool use_topic_error_clip_ = false;

  realtime_tools::RealtimeBuffer<std::shared_ptr<geometry_msgs::msg::PoseStamped>>
    target_pose_buffer_;

  realtime_tools::RealtimeBuffer<std::shared_ptr<sensor_msgs::msg::JointState>>
    target_joint_buffer_;

  realtime_tools::RealtimeBuffer<std::shared_ptr<geometry_msgs::msg::WrenchStamped>>
    target_wrench_buffer_;

  realtime_tools::RealtimeBuffer<std::shared_ptr<std_msgs::msg::Float64MultiArray>>
    target_stiffness_buffer_;

  realtime_tools::RealtimeBuffer<std::shared_ptr<std_msgs::msg::Float64MultiArray>>
    target_damping_ratio_buffer_;

  realtime_tools::RealtimeBuffer<std::shared_ptr<std_msgs::msg::Float64MultiArray>>
    target_error_clip_buffer_;

  realtime_tools::RealtimeBuffer<std::shared_ptr<geometry_msgs::msg::QuaternionStamped>>
    target_task_frame_buffer_;
  std::atomic<bool> new_target_task_frame_{false};
  /** @brief A valid task frame command has been received since configure */
  bool task_frame_received_ = false;
  /** @brief The commanded task frame and the rate-limited frame in use (use_task_frame) */
  task_frame::TaskFrameState task_frame_state_;
  /** @brief The task axes in the law's frame this cycle (R_LT; see utils/task_frame.hpp) */
  Eigen::Matrix3d task_frame_R_ = Eigen::Matrix3d::Identity();
  /** @brief This cycle runs the task-frame law (use_task_frame and R_LT not exactly the identity) */
  bool task_frame_rotated_ = false;
  realtime_tools::RealtimeBuffer<std::shared_ptr<geometry_msgs::msg::PointStamped>> target_compliance_centre_buffer_;
  std::atomic<bool> new_target_compliance_centre_{false};
  /** @brief The commanded centre of compliance, m, in the tool (compliance_centre.enabled) */
  Eigen::Vector3d centre_command_ = Eigen::Vector3d::Zero();
  /** @brief The centre in force, m, in the tool: the command, or what the energy tank let through */
  Eigen::Vector3d centre_ = Eigen::Vector3d::Zero();
  /** @brief The centre in force in the law's frame this cycle */
  Eigen::Vector3d centre_law_ = Eigen::Vector3d::Zero();
  /** @brief This cycle runs the law at a centre (compliance_centre.enabled and the centre in force not exactly zero) */
  bool centred_ = false;
  /** @brief The clipped error along the task axes (task-frame law only) */
  task_frame::Vector6d task_error_ = task_frame::Vector6d::Zero();
  realtime_tools::RealtimeBuffer<std::shared_ptr<geometry_msgs::msg::TwistStamped>> target_twist_buffer_;
  std::atomic<bool> new_target_twist_{false};
  /** @brief The last target twist, base frame, zero when stale (use_target_twist) */
  task_frame::Vector6d target_twist_ = task_frame::Vector6d::Zero();
  /** @brief The cycle target_twist_ was read on; empty when there is none or it went stale */
  std::optional<rclcpp::Time> target_twist_time_;
  /** @brief target_twist_ filtered as the pose target is: the derivative of the desired pose */
  task_frame::Vector6d desired_twist_ = task_frame::Vector6d::Zero();
  realtime_tools::RealtimeBuffer<std::shared_ptr<geometry_msgs::msg::AccelStamped>> target_acceleration_buffer_;
  std::atomic<bool> new_target_acceleration_{false};
  /** @brief The last target acceleration, base frame, zero when stale (acceleration_feedforward) */
  task_frame::Vector6d target_acceleration_ = task_frame::Vector6d::Zero();
  /** @brief The cycle target_acceleration_ was read on; empty when there is none or it went stale */
  std::optional<rclcpp::Time> target_acceleration_time_;
  /** @brief target_acceleration_ through the pose target's filter */
  task_frame::Vector6d desired_acceleration_ = task_frame::Vector6d::Zero();
  /** @brief The impedance wrench in the law's frame (task-frame law or target twist) */
  task_frame::Vector6d task_wrench_ = task_frame::Vector6d::Zero();

  /** @brief The energy tank that pays for changes of the gains (energy_tank.enabled; utils/energy_tank.hpp) */
  energy_tank::EnergyTank energy_tank_;
  /** @brief The heat of the law's damping element, which fills the tank */
  energy_tank::DampingWork damping_work_;
  /** @brief What the tank let through on this cycle */
  energy_tank::Admission admission_;
  /** @brief The stiffness asked for by the topic or the parameters, clamped; `stiffness` is the one in force */
  task_frame::Vector6d requested_stiffness_ = task_frame::Vector6d::Zero();
  /** @brief The gains in force and the tank's state, sent from outside the control loop */
  std::shared_ptr<realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>> energy_tank_publisher_;
  std_msgs::msg::Float64MultiArray energy_tank_msg_;
  std::optional<rclcpp::Time> energy_tank_publish_time_;

  /** @brief Target position in Cartesian space */
  Eigen::Vector3d target_position_;
  /** @brief Target orientation as quaternion */
  Eigen::Quaterniond target_orientation_;
  /** @brief Target wrench in task space */
  Eigen::VectorXd target_wrench_;
  /** @brief Desired target position in Cartesian space after applying filtering */
  Eigen::Vector3d desired_position_;
  /** @brief Desired target orientation as quaternion after applying filtering */
  Eigen::Quaterniond desired_orientation_;

  /** @brief Parameter listener for dynamic parameter updates */
  std::shared_ptr<cartesian_controller::ParamListener> params_listener_;
  /** @brief Current parameter values */
  cartesian_controller::Params params_;

  /** @brief Frame ID of the end effector in the robot model */
  int end_effector_frame_id;

  /** @brief Pinocchio robot model */
  pinocchio::Model model_;
  /** @brief Pinocchio data for computations */
  pinocchio::Data data_;

  /** @brief Cartesian stiffness matrix (6x6) */
  Eigen::MatrixXd stiffness = Eigen::MatrixXd::Zero(6, 6);
  /** @brief Cartesian damping matrix (6x6), along and about the axes the stiffness is read in */
  Eigen::MatrixXd damping = Eigen::MatrixXd::Zero(6, 6);
  /** @brief Topic-provided stiffness matrix (6x6 diagonal) */
  Eigen::Matrix<double, 6, 6> topic_stiffness_ = Eigen::Matrix<double, 6, 6>::Zero();
  /** @brief Damping ratios in force [x, y, z, rx, ry, rz] (task.damping_ratio or the topic) */
  Eigen::Matrix<double, 6, 1> damping_ratio_ = Eigen::Matrix<double, 6, 1>::Ones();
  /** @brief Topic-provided error clip [x, y, z, rx, ry, rz] (m, rad) */
  Eigen::Matrix<double, 6, 1> topic_error_clip_ = Eigen::Matrix<double, 6, 1>::Zero();
  /** @brief Diagonal of Lambda_, the clamped effective masses (damping-ratio rule, inertia term) */
  Eigen::Matrix<double, 6, 1> effective_mass_ = Eigen::Matrix<double, 6, 1>::Ones();
  /** @brief Scale the sampled-damping guard applied last cycle (1 = not active) */
  double damping_guard_scale_ = 1.0;
  /** @brief Joint armature added to the URDF mass matrix for the effective mass */
  Eigen::VectorXd joint_armature_;
  /** @brief Mass matrix with armature (effective mass) */
  Eigen::MatrixXd M_arm_;
  /** @brief Cholesky factor of M_arm_ */
  Eigen::LLT<Eigen::MatrixXd> M_arm_llt_;
  /** @brief M_arm^-1 J^T (nv x 6) */
  Eigen::MatrixXd Minv_Jt_;
  /** @brief The inverse of the operational-space inertia along the axes the damping is read in (update_effective_mass_) */
  Eigen::Matrix<double, 6, 6> Lambda_inv_ = Eigen::Matrix<double, 6, 6>::Identity();
  /** @brief The operational-space inertia within its limits along the same axes (update_effective_mass_) */
  Eigen::Matrix<double, 6, 6> Lambda_ = Eigen::Matrix<double, 6, 6>::Identity();
  /** @brief A limit acted on Lambda_ this cycle */
  bool inertia_bounded_ = false;

  /** @brief Nullspace stiffness matrix for posture control */
  Eigen::MatrixXd nullspace_stiffness;
  /** @brief Nullspace damping matrix for posture control */
  Eigen::MatrixXd nullspace_damping;

  /** @brief Current joint positions with dimension nv. */
  Eigen::VectorXd q;
  /** @brief Current joint positions with dimension nq.
   This is size might be different than the actuated dimension of the joint type is different! 
   Check https://github.com/stack-of-tasks/pinocchio/issues/1127
  */
  Eigen::VectorXd q_pin;
  /** @brief Current joint velocities */
  Eigen::VectorXd dq;
  /** @brief Reference joint positions for posture task */
  Eigen::VectorXd q_ref;
  /** @brief Reference joint velocities */
  Eigen::VectorXd dq_ref;
  /** @brief Target joint positions for posture task */
  Eigen::VectorXd q_target;

  /** @brief Previously computed torque */
  Eigen::VectorXd tau_previous;

  /** @brief Current end effector pose */
  pinocchio::SE3 end_effector_pose;
  /** @brief End effector Jacobian matrix */
  pinocchio::Data::Matrix6x J;
  /** @brief The tool point's Jacobian while the law runs at a centre (J is then the centre's) */
  pinocchio::Data::Matrix6x J_tool_;
  /** @brief End effector Jacobian matrix pseudoinverse */
  Eigen::MatrixXd J_pinv;
  /** @brief Joint-space identity matrix */
  Eigen::MatrixXd Id_nv;

  /** @brief Friction parameters 1 of size nv */
  Eigen::VectorXd fp1;
  /** @brief Friction parameters 2 of size nv */
  Eigen::VectorXd fp2;
  /** @brief Friction parameters 3 of size nv */
  Eigen::VectorXd fp3;

  /** @brief Allowed type of joints **/
  const std::unordered_set<std::basic_string<char>> allowed_joint_types = {
    "JointModelRX",
    "JointModelRY",
    "JointModelRZ",
    "JointModelRevoluteUnaligned",
    "JointModelRUBX",
    "JointModelRUBY",
    "JointModelRUBZ",
  };
  /** @brief Continous joint types that should be considered separetly. **/
  const std::unordered_set<std::basic_string<char>> continous_joint_types = {
    "JointModelRUBX", "JointModelRUBY", "JointModelRUBZ"};

  /** @brief Maximum allowed delta values for error clipping */
  Eigen::VectorXd max_delta_ = Eigen::VectorXd::Zero(6);

  /** @brief Nullspace projection matrix */
  Eigen::MatrixXd nullspace_projection;

  /** @brief Task space error vector (6x1) */
  Eigen::VectorXd error = Eigen::VectorXd::Zero(6);

  /** @brief Task space control torque */
  Eigen::VectorXd tau_task;
  /** @brief Joint limit avoidance torque */
  Eigen::VectorXd tau_joint_limits;
  /** @brief Secondary task torque before nullspace projection */
  Eigen::VectorXd tau_secondary;
  /** @brief Nullspace projected secondary task torque */
  Eigen::VectorXd tau_nullspace;
  /** @brief Friction compensation torque */
  Eigen::VectorXd tau_friction;
  /** @brief Coriolis compensation torque */
  Eigen::VectorXd tau_coriolis;
  /** @brief Gravity compensation torque */
  Eigen::VectorXd tau_gravity;
  /** @brief External wrench compensation torque */
  Eigen::VectorXd tau_wrench;
  /** @brief Final desired torque command */
  Eigen::VectorXd tau_d;

  /** @brief Inverse of the manipulator joint mass projected in Cartesian space (6x6) */
  Eigen::Matrix<double, 6, 6> Mx_inv = Eigen::Matrix<double, 6, 6>::Zero();
  /** @brief the manipulator joint mass projected in Cartesian space (6x6) */
  Eigen::Matrix<double, 6, 6> Mx = Eigen::Matrix<double, 6, 6>::Zero();

  /**
   * @brief Log debug information based on parameter settings
   * @param time Current time for throttling logs
   */
  void log_debug_info(const rclcpp::Time & time);

  /**
   * @brief Check publisher count for a specific topic
   * @param topic_name Name of the topic to check
   * @return true if publisher count is safe (<=1), false otherwise
   */
  bool check_topic_publisher_count(const std::string & topic_name);
};

}  // namespace crisp_controllers
