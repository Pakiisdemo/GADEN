// gas_source_seeker.cpp
#include <memory>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>  // 用于生成随机数

#include "rclcpp/rclcpp.hpp"
#include "rclcpp/qos.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/quaternion.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "olfaction_msgs/msg/gas_sensor.hpp"
#include "olfaction_msgs/msg/anemometer.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.h"                // 新增：TF缓冲区
#include "tf2_ros/transform_listener.h"    // 新增：TF监听器

using namespace std::chrono_literals;

enum class SearchState {
    INITIAL = 0,        // 初始状态
    WIND_FOLLOWING = 1, // 顺风探索阶段
    GAS_TRACKING = 2,   // 气体追踪阶段
    SOURCE_FOUND = 3    // 气体源找到
};

class GasSourceSeeker : public rclcpp::Node {
public:
    GasSourceSeeker() : Node("gas_source_seeker") {
        // 参数声明
        this->declare_parameter("gas_threshold", 0.5);     // 气体检测阈值
        this->declare_parameter("no_gas_threshold", 0.2);  // 判定无气体的阈值
        this->declare_parameter("navigation_distance", 2.0); // 生成导航点的距离
        this->declare_parameter("robot_frame", "PioneerP3DX_base_link"); // 机器人坐标系默认值更改
        this->declare_parameter("map_frame", "map");         // 地图坐标系
        this->declare_parameter("wait_time", 2.0);          // 等待时间，单位秒
        this->declare_parameter("goal_reached_threshold", 0.5); // 到达目标判定阈值，单位米
        this->declare_parameter("navigation_timeout", 10.0); // 导航超时时间，单位秒
        
        // 获取参数值
        gas_threshold_ = this->get_parameter("gas_threshold").as_double();
        no_gas_threshold_ = this->get_parameter("no_gas_threshold").as_double();
        navigation_distance_ = this->get_parameter("navigation_distance").as_double();
        robot_frame_ = this->get_parameter("robot_frame").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        wait_time_ = this->get_parameter("wait_time").as_double();
        goal_reached_threshold_ = this->get_parameter("goal_reached_threshold").as_double();
        
        // 初始化随机数生成器
        random_engine_ = std::mt19937(std::random_device{}());
        
        // 状态变量初始化
        search_state_ = SearchState::INITIAL;
        last_wind_direction_ = 0.0;
        last_wind_speed_ = 0.0;
        current_gas_value_ = 0.0;
        has_map_ = false;
        is_navigating_ = false;
        is_waiting_ = false;
        
        // 初始化TF相关组件
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
        
        // 定义传感器QoS配置，确保可靠通信
        auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(10)).
                         reliable().
                         durability_volatile();
        
        // 定义地图专用QoS配置，使用transient_local确保能接收历史消息
        auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).
                      reliable().
                      transient_local();  // 改为transient_local以匹配map_server发布模式
        
        // 创建传感器订阅器
        gas_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::GasSensor>(
            "/fake_pid/Sensor_reading",
            sensor_qos,
            std::bind(&GasSourceSeeker::gas_sensor_callback, this, std::placeholders::_1)
        );
        
        wind_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::Anemometer>(
            "/fake_anemometer/WindSensor_reading",
            sensor_qos,
            std::bind(&GasSourceSeeker::wind_sensor_callback, this, std::placeholders::_1)
        );
        
        // 使用地图专用QoS订阅地图话题
        map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            "/PioneerP3DX/map",
            map_qos,  // 使用地图专用QoS
            std::bind(&GasSourceSeeker::map_callback, this, std::placeholders::_1)
        );
        
        // 创建发布器
        goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/PioneerP3DX/goal_pose",
            10
        );
        
        // 创建定时器，定期执行搜索算法
        timer_ = this->create_wall_timer(
            1s, std::bind(&GasSourceSeeker::search_step, this)
        );
        
        RCLCPP_INFO(this->get_logger(), "气体源搜寻节点已初始化，QoS配置已更新");
    }

private:
    // 新增：TF相关成员
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    std::mt19937 random_engine_;  // 随机数生成器
    
    // 订阅器
    rclcpp::Subscription<olfaction_msgs::msg::GasSensor>::SharedPtr gas_sensor_sub_;
    rclcpp::Subscription<olfaction_msgs::msg::Anemometer>::SharedPtr wind_sensor_sub_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    
    // 发布器
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goal_pub_;
    
    // 定时器
    rclcpp::TimerBase::SharedPtr timer_;
    
    // 参数
    double gas_threshold_;
    double no_gas_threshold_;
    double navigation_distance_;
    std::string robot_frame_;
    std::string map_frame_;
    double wait_time_;
    double goal_reached_threshold_;
    
    // 状态变量
    SearchState search_state_;
    double last_wind_direction_;  // 上一次的风向，单位：弧度
    double last_wind_speed_;      // 上一次的风速，单位：m/s
    double current_gas_value_;    // 当前气体传感器读数
    std::vector<double> gas_readings_history_;  // 气体读数历史记录
    std::vector<std::pair<double, double>> position_history_;  // 位置历史记录
    bool has_map_;                // 是否已接收到地图数据
    nav_msgs::msg::OccupancyGrid::SharedPtr map_data_;  // 地图数据
    std::pair<double, double> source_candidate_position_;  // 可能的气体源位置
    double last_valid_wind_direction_; // 上一次有效的风向
    
    // 导航状态相关变量
    bool is_navigating_;                // 是否正在导航到某个点
    bool is_waiting_;                   // 是否正在等待收集数据
    rclcpp::Time wait_start_time_;      // 等待开始的时间
    rclcpp::Time last_goal_time_;       // 上次发送导航目标的时间
    std::vector<double> wind_direction_buffer_;  // 风向缓冲区
    std::vector<double> wind_speed_buffer_;      // 风速缓冲区
    geometry_msgs::msg::Point last_goal_position_;  // 上一个导航目标位置
    
    int map_width_;
    int map_height_;
    double map_resolution_;
    geometry_msgs::msg::Pose map_origin_;
    
    // 计算平均风向（处理角度的周期性）
    double calculate_average_wind_direction() {
        if (wind_direction_buffer_.empty()) {
            return 0.0;
        }
        
        double sum_sin = 0.0;
        double sum_cos = 0.0;
        
        for (double angle : wind_direction_buffer_) {
            sum_sin += std::sin(angle);
            sum_cos += std::cos(angle);
        }
        
        return std::atan2(sum_sin, sum_cos);
    }
    
    // 计算平均风速
    double calculate_average_wind_speed() {
        if (wind_speed_buffer_.empty()) {
            return 0.0;
        }
        
        double sum = 0.0;
        for (double speed : wind_speed_buffer_) {
            sum += speed;
        }
        
        return sum / wind_speed_buffer_.size();
    }
    
    // 清除缓冲区
    void clear_buffers() {
        wind_direction_buffer_.clear();
        wind_speed_buffer_.clear();
    }
    
    // 检查是否到达目标点
    bool has_reached_goal(double current_x, double current_y) {
        if (!is_navigating_) {
            return false;
        }
        
        double dx = current_x - last_goal_position_.x;
        double dy = current_y - last_goal_position_.y;
        double distance = std::sqrt(dx*dx + dy*dy);
        
        return distance < goal_reached_threshold_;
    }
    
    // 新增：获取机器人位置的函数
    bool get_robot_position(double& x, double& y, double& yaw) {
        try {
            // 等待TF变换可用，最多等待0.5秒
            geometry_msgs::msg::TransformStamped transform;
            transform = tf_buffer_->lookupTransform(
                map_frame_, robot_frame_, tf2::TimePointZero, tf2::durationFromSec(0.5));
            
            x = transform.transform.translation.x;
            y = transform.transform.translation.y;
            
            // 从四元数提取偏航角
            tf2::Quaternion q(
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w);
            tf2::Matrix3x3 m(q);
            double roll, pitch;
            m.getRPY(roll, pitch, yaw);
            
            return true;
        } catch (const tf2::TransformException & ex) {
            RCLCPP_WARN(this->get_logger(), "无法获取机器人位置: %s", ex.what());
            return false;
        }
    }
    
    // 生成-1到1之间的随机偏移
    double random_offset(double max_offset = 0.5) {
        std::uniform_real_distribution<double> dist(-max_offset, max_offset);
        return dist(random_engine_);
    }
    
    void gas_sensor_callback(const olfaction_msgs::msg::GasSensor::SharedPtr msg) {
        // 对原始数据进行转换或校准
        if (msg->raw_units == olfaction_msgs::msg::GasSensor::UNITS_PPM) {
            current_gas_value_ = msg->raw;
        } else {
            // 如果不是PPM，可能需要根据校准参数进行转换
            current_gas_value_ = msg->raw * msg->calib_a + msg->calib_b;
        }
        
        // 记录气体读数
        gas_readings_history_.push_back(current_gas_value_);
        if (gas_readings_history_.size() > 50) {  // 保持历史记录适当长度
            gas_readings_history_.erase(gas_readings_history_.begin());
        }
        
        // 根据当前状态和气体读数处理逻辑
        if (search_state_ == SearchState::WIND_FOLLOWING && current_gas_value_ > gas_threshold_) {
            search_state_ = SearchState::GAS_TRACKING;
            RCLCPP_INFO(this->get_logger(), "检测到气体! 浓度: %.2f. 转入气体追踪模式", current_gas_value_);
        } 
        else if (search_state_ == SearchState::GAS_TRACKING) {
            // 在气体追踪阶段检查是否突然失去气体读数
            if (current_gas_value_ < no_gas_threshold_) {
                // 连续几次读数都低于阈值时，判定为找到源
                int low_readings_count = 0;
                
                // 获取最近5次读数
                size_t start_idx = (gas_readings_history_.size() > 5) ? 
                                    gas_readings_history_.size() - 5 : 0;
                                    
                for(size_t i = start_idx; i < gas_readings_history_.size(); ++i) {
                    if (gas_readings_history_[i] < no_gas_threshold_) {
                        low_readings_count++;
                    }
                }
                
                if (low_readings_count >= 3) {  // 如果最近5次读数中有3次以上低于阈值
                    search_state_ = SearchState::SOURCE_FOUND;
                    // 记录当前位置为可能的气体源位置
                    if (position_history_.size() > 5) {
                        source_candidate_position_ = position_history_[position_history_.size() - 5];
                    }
                    RCLCPP_INFO(this->get_logger(), "可能已找到气体源! 位置: (%.2f, %.2f)", 
                                source_candidate_position_.first, source_candidate_position_.second);
                }
            }
        }
    }
    
    void wind_sensor_callback(const olfaction_msgs::msg::Anemometer::SharedPtr msg) {
        last_wind_speed_ = msg->wind_speed;
        last_wind_direction_ = msg->wind_direction;
        
        // 如果正在等待阶段，收集风向数据
        if (is_waiting_) {
            wind_direction_buffer_.push_back(msg->wind_direction);
            wind_speed_buffer_.push_back(msg->wind_speed);
        }
        
        RCLCPP_DEBUG(this->get_logger(), "风速: %.2f m/s, 风向: %.2f°", 
                     last_wind_speed_, last_wind_direction_ * 180.0 / M_PI);
    }
    
    void map_callback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        map_data_ = msg;
        map_width_ = msg->info.width;
        map_height_ = msg->info.height;
        map_resolution_ = msg->info.resolution;
        map_origin_ = msg->info.origin;
        has_map_ = true;
        RCLCPP_INFO(this->get_logger(), "地图数据已接收");
    }
    
    bool is_position_valid(double x, double y) {
        if (!has_map_) {
            return true;  // 如果没有地图数据，假设位置有效
        }
        
        // 将世界坐标转换为地图坐标
        int map_x = static_cast<int>((x - map_origin_.position.x) / map_resolution_);
        int map_y = static_cast<int>((y - map_origin_.position.y) / map_resolution_);
        
        // 检查坐标是否在地图范围内
        if (map_x < 0 || map_x >= map_width_ || map_y < 0 || map_y >= map_height_) {
            return false;
        }
        
        // 获取该位置的占据状态
        size_t index = map_y * map_width_ + map_x;
        if (index >= map_data_->data.size()) {
            return false;
        }
        
        // 检查是否为自由空间（0表示自由空间，100表示占据，-1表示未知）
        return map_data_->data[index] < 50;
    }
    
    std::pair<double, double> find_valid_goal(double base_x, double base_y, double direction, double distance) {
        const double step = 0.5;  // 步进大小，单位：米
        const int max_tries = 10;  // 最大尝试次数
        
        // 添加小的随机偏移到方向上，避免总是选择同一个点
        direction += random_offset(0.2); // 添加最多±0.2弧度的随机偏移
        
        for (int i = 0; i < max_tries; ++i) {
            double current_distance = distance - i * step;
            if (current_distance <= 0) {
                break;
            }
                
            double x = base_x + current_distance * cos(direction);
            double y = base_y + current_distance * sin(direction);
            
            if (is_position_valid(x, y)) {
                return {x, y};
            }
        }
        
        // 如果找不到有效位置，返回一个无效的点
        return {-1.0, -1.0};
    }
    
    void send_goal(double x, double y, double theta) {
        auto goal_msg = std::make_unique<geometry_msgs::msg::PoseStamped>();
        goal_msg->header.stamp = this->now();
        goal_msg->header.frame_id = map_frame_;
        
        goal_msg->pose.position.x = x;
        goal_msg->pose.position.y = y;
        goal_msg->pose.position.z = 0.0;
        
        // 从欧拉角计算四元数
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, theta);  // Roll, Pitch, Yaw
        goal_msg->pose.orientation = tf2::toMsg(q);
        
        goal_pub_->publish(std::move(goal_msg));
        RCLCPP_INFO(this->get_logger(), "发送导航目标点: x=%.2f, y=%.2f, theta=%.2f°", 
                    x, y, theta * 180.0 / M_PI);
        
        // 更新导航状态
        is_navigating_ = true;
        last_goal_time_ = this->now();
        last_goal_position_.x = x;
        last_goal_position_.y = y;
        
        // 记录位置历史
        position_history_.push_back({x, y});
        if (position_history_.size() > 100) {  // 保持历史记录适当长度
            position_history_.erase(position_history_.begin());
        }
    }
    
    void search_step() {
        // 获取机器人当前位置
        double current_x = 0.0;
        double current_y = 0.0;
        double current_yaw = 0.0;
        
        bool position_valid = get_robot_position(current_x, current_y, current_yaw);
        if (!position_valid) {
            RCLCPP_WARN(this->get_logger(), "无法获取机器人位置，使用随机位置");
            // 如果找不到TF，使用随机位置避免卡住
            current_x = 0.5 + random_offset(1.0);
            current_y = 0.5 + random_offset(1.0);
            current_yaw = random_offset(M_PI);
        }
        
        // 检查是否到达目标点
        if (is_navigating_ && has_reached_goal(current_x, current_y)) {
            RCLCPP_INFO(this->get_logger(), "已到达目标点，开始等待收集数据");
            is_navigating_ = false;
            is_waiting_ = true;
            wait_start_time_ = this->now();
            clear_buffers(); // 清除旧的缓冲数据
            return; // 等待阶段，不生成新导航点
        }
        
        // 检查是否仍在等待收集数据
        if (is_waiting_) {
            rclcpp::Duration wait_duration = this->now() - wait_start_time_;
            
            if (wait_duration.seconds() < wait_time_) {
                // 等待时间未到，继续收集数据
                RCLCPP_DEBUG(this->get_logger(), "正在等待收集数据: %.1f/%.1f 秒", 
                             wait_duration.seconds(), wait_time_);
                return;
            } else {
                // 等待时间结束，处理收集的数据
                double avg_wind_direction = calculate_average_wind_direction();
                double avg_wind_speed = calculate_average_wind_speed();
                
                // 使用平均风向和风速
                last_wind_direction_ = avg_wind_direction;
                last_wind_speed_ = avg_wind_speed;
                
                if (avg_wind_speed > 0.1) {
                    last_valid_wind_direction_ = avg_wind_direction;
                }
                
                RCLCPP_INFO(this->get_logger(), "平均风速: %.2f m/s, 平均风向: %.2f°", 
                            avg_wind_speed, avg_wind_direction * 180.0 / M_PI);
                
                is_waiting_ = false; // 结束等待阶段
            }
        }
        
        // 检查导航超时
        if (is_navigating_) {
            rclcpp::Duration nav_duration = this->now() - last_goal_time_;
            double navigation_timeout = this->get_parameter("navigation_timeout").as_double();
            
            // 如果导航时间超过阈值，认为导航失败
            if (nav_duration.seconds() > navigation_timeout) {
                RCLCPP_WARN(this->get_logger(), "导航超时 (%.1f秒)，重新规划路径", nav_duration.seconds());
                is_navigating_ = false;
            } else {
                // 仍在导航中，不生成新的导航点
                return;
            }
        }
        
        // 下面是原始的搜索逻辑，现在只有在不导航且不等待时才执行
        
        if (search_state_ == SearchState::INITIAL) {
            // 初始状态处理代码保持不变
            if (has_map_) {
                search_state_ = SearchState::WIND_FOLLOWING;
                RCLCPP_INFO(this->get_logger(), "开始顺风搜索阶段");
            } else {
                RCLCPP_WARN(this->get_logger(), "等待地图数据...");
                return;
            }
        }
        
        else if (search_state_ == SearchState::WIND_FOLLOWING) {
            // 根据风向生成导航目标
            double goal_direction = 0.0;
            double goal_orientation = 0.0;
            
            if (last_wind_speed_ > 0.1) {  // 有风
                // 顺风方向生成目标点，姿态与风向相反
                goal_direction = last_wind_direction_;
                goal_orientation = last_wind_direction_ + M_PI;  // 面向风上游方向
                last_valid_wind_direction_ = last_wind_direction_;
            } else {  // 无风或风速很小
                if (last_valid_wind_direction_ != 0.0) {
                    // 使用上一个有效风向
                    goal_direction = last_valid_wind_direction_;
                    goal_orientation = last_valid_wind_direction_ + M_PI;
                } else {
                    // 如果没有上一个有效风向，使用随机方向
                    goal_direction = current_yaw + random_offset(M_PI);
                    goal_orientation = goal_direction + M_PI;
                }
            }
            
            // 计算目标位置，添加小的随机偏移
            double goal_x = current_x + navigation_distance_ * cos(goal_direction);
            double goal_y = current_y + navigation_distance_ * sin(goal_direction);
            
            // 检查目标是否有效，如果无效寻找替代位置
            auto valid_goal = find_valid_goal(current_x, current_y, goal_direction, navigation_distance_);
            if (valid_goal.first >= 0.0) {
                send_goal(valid_goal.first, valid_goal.second, goal_orientation);
            } else {
                RCLCPP_WARN(this->get_logger(), "无法找到有效的导航目标，尝试其他方向");
                // 尝试随机方向
                bool found_valid_goal = false;
                
                // 生成不同的角度偏移，包括随机偏移
                double random_rotation = random_offset(M_PI); // 随机旋转，最大±π
                std::vector<double> angle_offsets = {
                    M_PI/4 + random_offset(0.3),
                    M_PI/2 + random_offset(0.3),
                    -M_PI/4 + random_offset(0.3),
                    -M_PI/2 + random_offset(0.3),
                    M_PI + random_offset(0.3),    // 反方向
                    random_rotation              // 完全随机方向
                };
                
                for (double angle_offset : angle_offsets) {
                    double new_direction = goal_direction + angle_offset;
                    valid_goal = find_valid_goal(current_x, current_y, new_direction, navigation_distance_);
                    if (valid_goal.first >= 0.0) {
                        send_goal(valid_goal.first, valid_goal.second, new_direction);
                        found_valid_goal = true;
                        break;
                    }
                }
                
                // 如果所有尝试都失败，使用一个任意有效点
                if (!found_valid_goal) {
                    // 在地图中寻找任意一个有效点
                    for (int i = 0; i < 50; i++) { // 最多尝试50次
                        double rand_x = random_offset(5.0) + current_x;
                        double rand_y = random_offset(5.0) + current_y;
                        if (is_position_valid(rand_x, rand_y)) {
                            RCLCPP_INFO(this->get_logger(), "使用随机有效目标点");
                            send_goal(rand_x, rand_y, random_offset(M_PI));
                            break;
                        }
                    }
                }
            }
        }
        
        else if (search_state_ == SearchState::GAS_TRACKING) {
            // 向逆风方向前进
            double goal_direction = 0.0;
            double goal_orientation = 0.0;
            
            if (last_wind_speed_ > 0.1) {  // 有风
                // 逆风方向，即风向+180度
                goal_direction = last_wind_direction_ + M_PI;
                goal_orientation = goal_direction;  // 面向气体源方向
            } else {  // 无风或风速很小
                // 使用气体梯度上升方向或上一个有效风向的反向
                if (last_valid_wind_direction_ != 0.0) {
                    goal_direction = last_valid_wind_direction_ + M_PI;
                    goal_orientation = goal_direction;
                } else {
                    // 如果没有足够信息，使用当前朝向加随机偏移
                    goal_direction = current_yaw + random_offset(0.5);
                    goal_orientation = goal_direction;
                }
            }
            
            // 计算目标位置（较短距离，便于精确跟踪）
            double tracking_distance = std::min(1.0, navigation_distance_ / 2);
            double goal_x = current_x + tracking_distance * cos(goal_direction);
            double goal_y = current_y + tracking_distance * sin(goal_direction);
            
            // 检查目标是否有效
            auto valid_goal = find_valid_goal(current_x, current_y, goal_direction, tracking_distance);
            if (valid_goal.first >= 0.0) {
                send_goal(valid_goal.first, valid_goal.second, goal_orientation);
            } else {
                // 尝试在附近寻找有效点
                RCLCPP_WARN(this->get_logger(), "气体追踪过程中无法找到有效导航点，尝试其他方向");
                // 尝试随机方向
                std::vector<double> angle_offsets = {
                    M_PI/6 + random_offset(0.2),
                    -M_PI/6 + random_offset(0.2),
                    M_PI/4 + random_offset(0.2),
                    -M_PI/4 + random_offset(0.2),
                    random_offset(M_PI)        // 完全随机方向
                };
                
                for (double angle_offset : angle_offsets) {
                    double new_direction = goal_direction + angle_offset;
                    valid_goal = find_valid_goal(current_x, current_y, new_direction, tracking_distance);
                    if (valid_goal.first >= 0.0) {
                        send_goal(valid_goal.first, valid_goal.second, new_direction);
                        break;
                    }
                }
            }
        }
        
        else if (search_state_ == SearchState::SOURCE_FOUND) {
            // 已找到气体源，精确定位
            if (source_candidate_position_.first != 0.0 || source_candidate_position_.second != 0.0) {
                RCLCPP_INFO(this->get_logger(), "气体源位置估计为: (%.2f, %.2f)", 
                           source_candidate_position_.first, source_candidate_position_.second);
                // 可以发送导航指令返回到源位置进行精确定位
                double x = source_candidate_position_.first;
                double y = source_candidate_position_.second;
                // 面向任意方向（可以根据需要调整）
                double theta = random_offset(M_PI);
                send_goal(x, y, theta);
                
                // 重置状态，准备下一次搜索或终止
                // search_state_ = SearchState::INITIAL;
            } else {
                RCLCPP_WARN(this->get_logger(), "找到气体源但位置不明确");
                search_state_ = SearchState::WIND_FOLLOWING;  // 回到风探索模式
            }
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<GasSourceSeeker>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
