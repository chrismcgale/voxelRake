#pragma once
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "voxelrake/detection.hpp"
#include "voxelrake/mapper.hpp"
#include "voxelrake/odometry_config.hpp"
#include "voxelrake_ros/cloud_reader.hpp"

namespace voxelrake_ros {

class Engine;

// Topics and parameters: see README.md.
class Node : public rclcpp::Node {
public:
    explicit Node(const rclcpp::NodeOptions& options);
    ~Node() override;

private:
    void on_cloud(const sensor_msgs::msg::PointCloud2& message);
    bool find_sensor(const std::string& frame);  // fills base_from_sensor_
    void track(const std_msgs::msg::Header& header);
    void detect(const std_msgs::msg::Header& header);
    void update_map(const std_msgs::msg::Header& header, const voxelrake::OdometryResult& result,
                    const voxelrake::Pose& odom_from_sensor);
    void publish_map(const rclcpp::Time& stamp);
    void send_transform(const std::string& parent, const std::string& child,
                        const rclcpp::Time& stamp, const voxelrake::Pose& pose);

    std::string odom_frame_, map_frame_, base_frame_, child_frame_;
    bool publish_tf_, detect_objects_, make_map_;
    double map_leaf_;
    std::int64_t map_every_;
    voxelrake::DetectorConfig detector_;

    std::unique_ptr<Engine> engine_;
    std::unique_ptr<voxelrake::Mapper> mapper_;
    Cloud cloud_;
    std::optional<voxelrake::Pose> base_from_sensor_;
    std::optional<std::pair<rclcpp::Time, voxelrake::Pose>> last_;
    std::optional<rclcpp::Time> first_stamp_;
    std::size_t keyframes_ = 0, published_ = 0;

    std::unique_ptr<tf2_ros::Buffer> buffer_;
    std::unique_ptr<tf2_ros::TransformListener> listener_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> broadcaster_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr objects_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr clouds_;
};

}  // namespace voxelrake_ros
