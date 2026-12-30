// Sends clouds of the synthetic street to the node and reads its topics.
#include <gtest/gtest.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_msgs/msg/tf_message.hpp>

#include <cstring>

#include "street.hpp"
#include "voxelrake_ros/node.hpp"

using namespace std::chrono_literals;
using voxelrake::Pose;

namespace {

sensor_msgs::msg::PointCloud2 to_message(const std::vector<voxelrake::Point4>& points, int scan) {
    sensor_msgs::msg::PointCloud2 out;
    out.header.stamp = rclcpp::Time(100, 0) + rclcpp::Duration(scan * 100ms);
    out.header.frame_id = "lidar";
    out.width = static_cast<std::uint32_t>(points.size());
    out.height = 1;
    out.point_step = sizeof(voxelrake::Point4);
    out.row_step = out.width * out.point_step;
    for (std::uint32_t i = 0; i < 3; ++i) {
        sensor_msgs::msg::PointField field;
        field.name = std::string(1, static_cast<char>('x' + i));
        field.offset = 4 * i;
        field.datatype = sensor_msgs::msg::PointField::FLOAT32;
        field.count = 1;
        out.fields.push_back(field);
    }
    out.data.resize(out.row_step);
    std::memcpy(out.data.data(), points.data(), out.data.size());
    return out;
}

struct Outputs {
    std::vector<nav_msgs::msg::Odometry> odometry;
    std::vector<visualization_msgs::msg::MarkerArray> objects;
    std::vector<sensor_msgs::msg::PointCloud2> maps;
    std::vector<nav_msgs::msg::Path> paths;
    std::map<std::string, geometry_msgs::msg::TransformStamped> transforms;  // by child
};

Outputs run(bool gpu, const Pose& base_from_sensor, bool bad_cloud_first) {
    rclcpp::NodeOptions options;
    options.parameter_overrides(
        {{"use_gpu", gpu}, {"base_frame", "base_link"}, {"make_map", true}, {"map_every", 1}});
    auto node = std::make_shared<voxelrake_ros::Node>(options);
    auto helper = std::make_shared<rclcpp::Node>("helper");
    Outputs out;
    const auto subscribe = [&]<class T>(T, const std::string& topic, std::vector<T>& to, auto qos) {
        return helper->create_subscription<T>(topic, qos,
                                              [&to](const T& message) { to.push_back(message); });
    };
    const auto latched = rclcpp::QoS(1).transient_local();
    const auto a =
        subscribe(nav_msgs::msg::Odometry{}, "/voxelrake/odometry", out.odometry, rclcpp::QoS(100));
    const auto b = subscribe(visualization_msgs::msg::MarkerArray{}, "/voxelrake/objects",
                             out.objects, rclcpp::QoS(100));
    const auto c = subscribe(sensor_msgs::msg::PointCloud2{}, "/voxelrake/map", out.maps, latched);
    const auto d = subscribe(nav_msgs::msg::Path{}, "/voxelrake/path", out.paths, latched);
    const auto e = helper->create_subscription<tf2_msgs::msg::TFMessage>(
        "/tf", 100, [&](const tf2_msgs::msg::TFMessage& message) {
            for (const auto& t : message.transforms) {
                out.transforms[t.child_frame_id] = t;
            }
        });
    tf2_ros::StaticTransformBroadcaster fixed(helper);
    geometry_msgs::msg::TransformStamped mount;
    mount.header.frame_id = "base_link";
    mount.child_frame_id = "lidar";
    mount.transform.translation.x = base_from_sensor.translation[0];
    mount.transform.translation.z = base_from_sensor.translation[2];
    const double yaw = voxelrake::log_rotation(base_from_sensor.rotation)[2];
    mount.transform.rotation.z = std::sin(yaw / 2);
    mount.transform.rotation.w = std::cos(yaw / 2);
    fixed.sendTransform(mount);

    auto publisher =
        helper->create_publisher<sensor_msgs::msg::PointCloud2>("/points", rclcpp::SensorDataQoS());
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    executor.add_node(helper);
    const auto spin_until = [&](auto&& done) {
        const auto end = std::chrono::steady_clock::now() + 20s;
        while (!done() && std::chrono::steady_clock::now() < end) {
            executor.spin_once(20ms);
        }
        return done();
    };
    EXPECT_TRUE(spin_until([&] { return publisher->get_subscription_count() == 1; }));
    for (int k = 0; k < 20; ++k) {
        executor.spin_once(20ms);  // the node gets the static transform
    }
    if (bad_cloud_first) {
        auto bad = to_message(street_scan({}, 100, 0, 1), 0);
        bad.width = 1'000'000;  // more points than bytes
        publisher->publish(bad);
    }
    for (int i = 0; i < 15; ++i) {
        const Pose pose = make_pose({0, 0, 0.01 * i}, {0.6 * i, 0.02 * i, 1.8});
        publisher->publish(to_message(street_scan(pose, 20000, 0.01, 100 + i), i));
        EXPECT_TRUE(spin_until([&] {
            return out.odometry.size() == static_cast<std::size_t>(i + 1) &&
                   out.objects.size() == static_cast<std::size_t>(i + 1);
        })) << "scan "
            << i;
    }
    spin_until(
        [&] { return !out.paths.empty() && !out.maps.empty() && out.transforms.size() >= 2; });
    return out;
}

void check(const Outputs& out, const Pose& base_from_sensor) {
    ASSERT_EQ(out.odometry.size(), 15u);
    for (int i = 0; i < 15; ++i) {
        const auto& message = out.odometry[i];
        EXPECT_EQ(message.header.frame_id, "odom");
        EXPECT_EQ(message.child_frame_id, "base_link");
        const Pose first = make_pose({}, {0, 0, 1.8});
        const Pose pose = make_pose({0, 0, 0.01 * i}, {0.6 * i, 0.02 * i, 1.8});
        const Pose expected = base_from_sensor * inverse(first) * pose * inverse(base_from_sensor);
        const auto& p = message.pose.pose.position;
        EXPECT_NEAR(p.x, expected.translation[0], 0.1) << i;
        EXPECT_NEAR(p.y, expected.translation[1], 0.1) << i;
        EXPECT_NEAR(p.z, expected.translation[2], 0.1) << i;
        EXPECT_NEAR(
            2 * std::atan2(message.pose.pose.orientation.z, message.pose.pose.orientation.w),
            0.01 * i, 0.01)
            << i;
    }
    ASSERT_GE(out.maps.size(), 1u);
    EXPECT_GT(out.maps.back().width, 1000u);
    EXPECT_EQ(out.maps.back().header.frame_id, "map");
    ASSERT_GE(out.paths.size(), 1u);
    ASSERT_EQ(out.transforms.count("base_link"), 1u);
    ASSERT_EQ(out.transforms.count("odom"), 1u);
    EXPECT_EQ(out.transforms.at("odom").header.frame_id, "map");
    // Without a loop, the map and the odometry are equal.
    EXPECT_NEAR(out.transforms.at("odom").transform.translation.x, 0, 1e-6);
    EXPECT_NEAR(out.transforms.at("odom").transform.rotation.w, 1, 1e-9);
}

}  // namespace

TEST(Node, FollowsTheStreetOnTheCpu) {
    const Pose mount = make_pose({0, 0, 0.5}, {1.2, 0, 1.5});
    check(run(false, mount, true), mount);
}

#ifdef VOXELRAKE_ROS_GPU
TEST(Node, GivesTheSameOnTheGpu) {
    const Pose mount = make_pose({0, 0, 0.5}, {1.2, 0, 1.5});
    const Outputs gpu = run(true, mount, false), cpu = run(false, mount, false);
    check(gpu, mount);
    ASSERT_EQ(cpu.odometry.size(), gpu.odometry.size());
    for (std::size_t i = 0; i < cpu.odometry.size(); ++i) {
        EXPECT_EQ(cpu.odometry[i].pose, gpu.odometry[i].pose);
        EXPECT_EQ(cpu.objects[i].markers.size(), gpu.objects[i].markers.size());
    }
}
#else
TEST(Node, SaysThatThereIsNoGpu) {
    rclcpp::NodeOptions options;
    options.parameter_overrides({{"use_gpu", true}});
    EXPECT_THROW(voxelrake_ros::Node{options}, std::runtime_error);
}
#endif

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    rclcpp::init(argc, argv);
    const int result = RUN_ALL_TESTS();
    rclcpp::shutdown();
    return result;
}
