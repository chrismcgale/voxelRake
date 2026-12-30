#include "voxelrake_ros/node.hpp"

#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

#include <algorithm>
#include <cmath>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "engine.hpp"

namespace voxelrake_ros {
namespace {

using voxelrake::Pose;

geometry_msgs::msg::Quaternion quaternion(const Pose& pose) {
    const auto& r = pose.rotation;
    tf2::Quaternion q;
    tf2::Matrix3x3(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]).getRotation(q);
    geometry_msgs::msg::Quaternion out;
    out.x = q.x();
    out.y = q.y();
    out.z = q.z();
    out.w = q.w();
    return out;
}

geometry_msgs::msg::Pose to_message(const Pose& pose) {
    geometry_msgs::msg::Pose out;
    out.position.x = pose.translation[0];
    out.position.y = pose.translation[1];
    out.position.z = pose.translation[2];
    out.orientation = quaternion(pose);
    return out;
}

Pose to_pose(const geometry_msgs::msg::Transform& t) {
    const tf2::Matrix3x3 r(tf2::Quaternion(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w));
    Pose out;
    for (int i = 0; i < 9; ++i) {
        out.rotation[i] = r[i / 3][i % 3];
    }
    out.translation = {t.translation.x, t.translation.y, t.translation.z};
    return out;
}

}  // namespace

Node::Node(const rclcpp::NodeOptions& options) : rclcpp::Node("voxelrake", options) {
    odom_frame_ = declare_parameter("odom_frame", "odom");
    map_frame_ = declare_parameter("map_frame", "map");
    base_frame_ = declare_parameter("base_frame", "");
    publish_tf_ = declare_parameter("publish_tf", true);
    detect_objects_ = declare_parameter("detect_objects", true);
    make_map_ = declare_parameter("make_map", false);
    map_leaf_ = declare_parameter("map_leaf", 0.5);
    map_every_ = declare_parameter("map_every", 10);
    const bool use_gpu = declare_parameter("use_gpu", true);
    const std::int64_t max_points = declare_parameter("max_points", 400'000);
    if (max_points < 1 || max_points > 10'000'000 || map_every_ < 1 || !(map_leaf_ > 0)) {
        throw std::invalid_argument("a parameter is out of its range");
    }
    voxelrake::OdometryConfig config;
    config.min_range = static_cast<float>(declare_parameter("min_range", 2.5));
    config.max_range = static_cast<float>(declare_parameter("max_range", 120.0));
    config.voxel.leaf = static_cast<float>(declare_parameter("scan_leaf", 0.5));
    config.map.leaf = static_cast<float>(declare_parameter("odometry_leaf", 1.0));

    engine_ = use_gpu ? make_gpu_engine(config, static_cast<std::uint32_t>(max_points))
                      : make_cpu_engine(config);
    if (make_map_) {
        mapper_ =
            std::make_unique<voxelrake::Mapper>(voxelrake::MapperConfig{}, engine_->aligner());
        const auto latched = rclcpp::QoS(1).transient_local();
        path_ = create_publisher<nav_msgs::msg::Path>("~/path", latched);
        map_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/map", latched);
    }
    odometry_ = create_publisher<nav_msgs::msg::Odometry>("~/odometry", 10);
    if (detect_objects_) {
        objects_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/objects", 10);
    }
    buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    listener_ = std::make_unique<tf2_ros::TransformListener>(*buffer_);
    broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    rclcpp::SubscriptionOptions subscription;  // parameters qos_overrides./points.subscription.*
    subscription.qos_overriding_options = rclcpp::QosOverridingOptions::with_default_policies();
    clouds_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "points", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::PointCloud2& message) { on_cloud(message); }, subscription);
}

Node::~Node() = default;

bool Node::find_sensor(const std::string& frame) {
    if (base_from_sensor_) {
        return true;
    }
    child_frame_ = base_frame_.empty() ? frame : base_frame_;
    if (child_frame_ == frame) {
        base_from_sensor_ = Pose{};
        return true;
    }
    try {
        base_from_sensor_ =
            to_pose(buffer_->lookupTransform(child_frame_, frame, tf2::TimePointZero).transform);
        return true;
    } catch (const tf2::TransformException& error) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "no scan is used yet: %s",
                             error.what());
        return false;
    }
}

void Node::on_cloud(const sensor_msgs::msg::PointCloud2& message) {
    CloudBytes bytes;
    for (const auto& f : message.fields) {
        bytes.fields.push_back({f.name, f.offset, f.datatype});
    }
    bytes.width = message.width;
    bytes.height = message.height;
    bytes.point_step = message.point_step;
    bytes.row_step = message.row_step;
    bytes.big_endian = message.is_bigendian;
    bytes.data = message.data;
    bytes.stamp = rclcpp::Time(message.header.stamp).seconds();
    const std::string error = read_cloud(bytes, cloud_);
    if (!error.empty()) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.c_str());
        return;
    }
    if (cloud_.times.empty()) {
        RCLCPP_WARN_ONCE(get_logger(),
                         "the cloud has no time for each point: the motion during a scan is not "
                         "corrected");
    }
    if (find_sensor(message.header.frame_id)) {
        track(message.header);
    }
    if (detect_objects_) {
        detect(message.header);
    }
}

void Node::track(const std_msgs::msg::Header& header) {
    const rclcpp::Time stamp(header.stamp);
    // From the first scan: seconds since 1970 have too few digits in a double.
    first_stamp_ = first_stamp_ ? first_stamp_ : stamp;
    voxelrake::OdometryResult result;
    const voxelrake::Status status =
        engine_->track(cloud_.points, cloud_.times, (stamp - *first_stamp_).seconds(), result);
    if (!status.ok()) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "odometry: %s, required %zu",
                              to_string(status.code), status.required);
        return;
    }
    if (!result.tracked) {
        RCLCPP_WARN(get_logger(), "the odometry lost this scan, and its pose is a prediction");
    }
    const Pose odom_from_base =
        *base_from_sensor_ * result.map_from_sensor * inverse(*base_from_sensor_);

    nav_msgs::msg::Odometry out;
    out.header.stamp = header.stamp;
    out.header.frame_id = odom_frame_;
    out.child_frame_id = child_frame_;
    out.pose.pose = to_message(odom_from_base);
    if (last_ && stamp > last_->first) {
        const double seconds = (stamp - last_->first).seconds();
        const Pose motion = inverse(last_->second) * odom_from_base;
        const voxelrake::Vector3 turn = voxelrake::log_rotation(motion.rotation);
        out.twist.twist.linear.x = motion.translation[0] / seconds;
        out.twist.twist.linear.y = motion.translation[1] / seconds;
        out.twist.twist.linear.z = motion.translation[2] / seconds;
        out.twist.twist.angular.x = turn[0] / seconds;
        out.twist.twist.angular.y = turn[1] / seconds;
        out.twist.twist.angular.z = turn[2] / seconds;
    }
    last_ = {stamp, odom_from_base};
    odometry_->publish(out);
    if (publish_tf_) {
        send_transform(odom_frame_, child_frame_, stamp, odom_from_base);
    }
    if (mapper_) {
        update_map(header, result, odom_from_base * *base_from_sensor_);
    }
}

void Node::update_map(const std_msgs::msg::Header& header, const voxelrake::OdometryResult& result,
                      const Pose& odom_from_sensor) {
    const voxelrake::Status status = mapper_->add(engine_->points(), engine_->normals(),
                                                  result.map_from_sensor, result.restarted);
    if (!status.ok()) {
        RCLCPP_ERROR(get_logger(), "mapper: %s, required %zu", to_string(status.code),
                     status.required);
        return;
    }
    const auto now = mapper_->last_scan_pose();
    if (now.part != 0) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "the odometry started again, and no loop connects it to the map yet");
        return;
    }
    // The map frame has the same start as the odometry frame, so it also needs the sensor pose.
    const Pose map_from_sensor = *base_from_sensor_ * now.map_from_sensor;
    if (publish_tf_) {
        send_transform(map_frame_, odom_frame_, header.stamp,
                       map_from_sensor * inverse(odom_from_sensor));
    }
    if (mapper_->keyframes().size() == keyframes_) {
        return;
    }
    keyframes_ = mapper_->keyframes().size();
    nav_msgs::msg::Path path;
    path.header.stamp = header.stamp;
    path.header.frame_id = map_frame_;
    for (std::size_t i = 0; i < keyframes_; ++i) {
        if (mapper_->keyframes()[i].part == 0) {
            geometry_msgs::msg::PoseStamped pose;
            pose.header = path.header;
            pose.pose = to_message(*base_from_sensor_ * mapper_->keyframe_poses()[i] *
                                   inverse(*base_from_sensor_));
            path.poses.push_back(pose);
        }
    }
    path_->publish(path);
    if (published_ == 0 || keyframes_ >= published_ + static_cast<std::size_t>(map_every_)) {
        published_ = keyframes_;
        publish_map(header.stamp);
    }
}

void Node::publish_map(const rclcpp::Time& stamp) {
    const std::vector<voxelrake::Point4> points =
        mapper_->map_points(static_cast<float>(map_leaf_), 0, keyframes_ > 2 ? 2 : 1);
    sensor_msgs::msg::PointCloud2 out;
    out.header.stamp = stamp;
    out.header.frame_id = map_frame_;
    sensor_msgs::PointCloud2Modifier modifier(out);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(points.size());
    sensor_msgs::PointCloud2Iterator<float> x(out, "x"), y(out, "y"), z(out, "z");
    for (const voxelrake::Point4& p : points) {
        const voxelrake::Vector3 q = transform(*base_from_sensor_, {p.x, p.y, p.z});
        *x = static_cast<float>(q[0]);
        *y = static_cast<float>(q[1]);
        *z = static_cast<float>(q[2]);
        ++x;
        ++y;
        ++z;
    }
    map_->publish(out);
}

void Node::detect(const std_msgs::msg::Header& header) {
    std::vector<voxelrake::ObjectBox> boxes;
    const voxelrake::Status status = engine_->detect(cloud_.points, detector_, boxes);
    if (!status.ok()) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "detector: %s, required %zu",
                              to_string(status.code), status.required);
        return;
    }
    visualization_msgs::msg::MarkerArray out;
    visualization_msgs::msg::Marker marker;
    marker.header = header;
    marker.ns = "objects";
    marker.action = visualization_msgs::msg::Marker::DELETEALL;
    out.markers.push_back(marker);
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.type = visualization_msgs::msg::Marker::CUBE;
    marker.color.r = 0.0F;
    marker.color.g = 0.45F;
    marker.color.b = 0.7F;
    marker.color.a = 0.5F;
    for (const voxelrake::ObjectBox& box : boxes) {
        ++marker.id;
        marker.pose = to_message({voxelrake::exp_rotation({0, 0, box.yaw}), {box.x, box.y, box.z}});
        // A flat box is not visible in RViz, and RViz warns about a size of 0.
        marker.scale.x = std::max(box.length, 0.01F);
        marker.scale.y = std::max(box.width, 0.01F);
        marker.scale.z = std::max(box.height, 0.01F);
        out.markers.push_back(marker);
    }
    objects_->publish(out);
}

void Node::send_transform(const std::string& parent, const std::string& child,
                          const rclcpp::Time& stamp, const Pose& pose) {
    geometry_msgs::msg::TransformStamped out;
    out.header.stamp = stamp;
    out.header.frame_id = parent;
    out.child_frame_id = child;
    out.transform.translation.x = pose.translation[0];
    out.transform.translation.y = pose.translation[1];
    out.transform.translation.z = pose.translation[2];
    out.transform.rotation = quaternion(pose);
    broadcaster_->sendTransform(out);
}

}  // namespace voxelrake_ros

RCLCPP_COMPONENTS_REGISTER_NODE(voxelrake_ros::Node)
