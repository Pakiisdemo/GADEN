// gas_source_seeker_v2_fixed.cpp
#include <memory>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <deque>
#include <map>
#include <queue>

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
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

using namespace std::chrono_literals;

// 搜索状态枚举
enum class SearchState {
    INITIAL = 0,
    SPIRAL_SEARCH = 1,
    GRADIENT_ASCENT = 2,
    REACQUISITION = 3,
    SOURCE_CONFIRMATION = 4,
    SOURCE_FOUND = 5
};

// 气体检测记录
struct GasDetection {
    double x;
    double y;
    double concentration;
    double wind_direction;
    double wind_speed;
    double timestamp;
};

class GasSourceSeekerV2 : public rclcpp::Node {
public:
    GasSourceSeekerV2() : Node("gas_source_seeker_v2") {
        // 参数声明
        this->declare_parameter("gas_threshold", 0.15);              // 降低阈值
        this->declare_parameter("high_gas_threshold", 1.0);         
        this->declare_parameter("no_gas_threshold", 0.05);          
        this->declare_parameter("spiral_spacing", 0.4);             // 更小的螺旋间距
        this->declare_parameter("max_spiral_radius", 5.0);          
        this->declare_parameter("robot_frame", "PioneerP3DX_base_link");
        this->declare_parameter("map_frame", "map");
        this->declare_parameter("goal_reached_threshold", 0.3);     
        this->declare_parameter("navigation_timeout", 20.0);        // 增加超时时间
        this->declare_parameter("source_confirm_time", 2.5);        
        this->declare_parameter("source_confirm_radius", 0.3);      
        this->declare_parameter("history_window_size", 15);         
        this->declare_parameter("gradient_step_size", 0.25);        // 更小的步长
        this->declare_parameter("reacquisition_radius", 1.2);       
        this->declare_parameter("gas_loss_patience", 6);            // 气体丢失容忍次数
        this->declare_parameter("max_search_attempts", 150);        // 增加最大搜索尝试次数
        this->declare_parameter("initial_exploration_steps", 8);    // 初始探索步数
        
        // 获取参数
        gas_threshold_ = this->get_parameter("gas_threshold").as_double();
        high_gas_threshold_ = this->get_parameter("high_gas_threshold").as_double();
        no_gas_threshold_ = this->get_parameter("no_gas_threshold").as_double();
        spiral_spacing_ = this->get_parameter("spiral_spacing").as_double();
        max_spiral_radius_ = this->get_parameter("max_spiral_radius").as_double();
        robot_frame_ = this->get_parameter("robot_frame").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        goal_reached_threshold_ = this->get_parameter("goal_reached_threshold").as_double();
        navigation_timeout_ = this->get_parameter("navigation_timeout").as_double();
        source_confirm_time_ = this->get_parameter("source_confirm_time").as_double();
        source_confirm_radius_ = this->get_parameter("source_confirm_radius").as_double();
        history_window_size_ = this->get_parameter("history_window_size").as_int();
        gradient_step_size_ = this->get_parameter("gradient_step_size").as_double();
        reacquisition_radius_ = this->get_parameter("reacquisition_radius").as_double();
        gas_loss_patience_ = this->get_parameter("gas_loss_patience").as_int();
        max_search_attempts_ = this->get_parameter("max_search_attempts").as_int();
        initial_exploration_steps_ = this->get_parameter("initial_exploration_steps").as_int();
        
        // 初始化状态变量
        search_state_ = SearchState::INITIAL;
        current_gas_value_ = 0.0;
        last_wind_direction_ = 0.0;
        last_wind_speed_ = 0.0;
        has_map_ = false;
        is_navigating_ = false;
        spiral_angle_ = 0.0;
        spiral_radius_ = spiral_spacing_;
        consecutive_no_gas_count_ = 0;
        search_attempts_ = 0;
        max_gas_found_ = 0.0;
        gas_detection_count_ = 0;
        position_initialized_ = false;
        last_position_x_ = 0.0;
        last_position_y_ = 0.0;
        initial_exploration_count_ = 0;
        
        // 初始化TF
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
        
        // QoS设置
        auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile();
        auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        
        // 订阅器
        gas_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::GasSensor>(
            "/fake_pid/Sensor_reading", sensor_qos,
            std::bind(&GasSourceSeekerV2::gas_sensor_callback, this, std::placeholders::_1));
        
        wind_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::Anemometer>(
            "/fake_anemometer/WindSensor_reading", sensor_qos,
            std::bind(&GasSourceSeekerV2::wind_sensor_callback, this, std::placeholders::_1));
        
        map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            "/PioneerP3DX/map", map_qos,
            std::bind(&GasSourceSeekerV2::map_callback, this, std::placeholders::_1));
        
        // 发布器
        goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/PioneerP3DX/goal_pose", 10);
        
        // 定时器 - 稍微降低频率给TF更多时间
        timer_ = this->create_wall_timer(
            800ms, std::bind(&GasSourceSeekerV2::search_step, this));
        
        RCLCPP_INFO(this->get_logger(), "气体源搜寻节点V2已初始化");
    }

private:
    // 成员变量
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    
    // 订阅器和发布器
    rclcpp::Subscription<olfaction_msgs::msg::GasSensor>::SharedPtr gas_sensor_sub_;
    rclcpp::Subscription<olfaction_msgs::msg::Anemometer>::SharedPtr wind_sensor_sub_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goal_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    
    // 参数
    double gas_threshold_;
    double high_gas_threshold_;
    double no_gas_threshold_;
    double spiral_spacing_;
    double max_spiral_radius_;
    std::string robot_frame_;
    std::string map_frame_;
    double goal_reached_threshold_;
    double navigation_timeout_;
    double source_confirm_time_;
    double source_confirm_radius_;
    int history_window_size_;
    double gradient_step_size_;
    double reacquisition_radius_;
    int gas_loss_patience_;
    int max_search_attempts_;
    int initial_exploration_steps_;
    
    // 状态变量
    SearchState search_state_;
    double current_gas_value_;
    double last_wind_direction_;
    double last_wind_speed_;
    bool has_map_;
    bool is_navigating_;
    nav_msgs::msg::OccupancyGrid::SharedPtr map_data_;
    geometry_msgs::msg::Point last_goal_position_;
    rclcpp::Time last_goal_time_;
    
    // 位置相关
    bool position_initialized_;
    double last_position_x_;
    double last_position_y_;
    
    // 螺旋搜索参数
    double spiral_angle_;
    double spiral_radius_;
    std::pair<double, double> spiral_center_;
    
    // 气体检测历史和统计
    std::deque<GasDetection> gas_history_;
    int consecutive_no_gas_count_;
    int search_attempts_;
    double max_gas_found_;
    int gas_detection_count_;
    std::pair<double, double> best_gas_position_;
    std::pair<double, double> gas_loss_position_;
    rclcpp::Time source_first_detected_time_;
    int initial_exploration_count_;
    
    // 改进的机器人位置获取函数
    bool get_robot_position(double& x, double& y, double& yaw) {
        try {
            // 使用最新可用的时间戳，而不是tf2::TimePointZero
            auto latest_time = tf_buffer_->lookupTransform(
                map_frame_, robot_frame_, tf2::TimePointZero, tf2::durationFromSec(0.0)).header.stamp;
            
            geometry_msgs::msg::TransformStamped transform;
            transform = tf_buffer_->lookupTransform(
                map_frame_, robot_frame_, latest_time, tf2::durationFromSec(1.0));
            
            x = transform.transform.translation.x;
            y = transform.transform.translation.y;
            
            tf2::Quaternion q(
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w);
            tf2::Matrix3x3 m(q);
            double roll, pitch;
            m.getRPY(roll, pitch, yaw);
            
            // 更新位置记录
            if (!position_initialized_) {
                position_initialized_ = true;
                RCLCPP_INFO(this->get_logger(), "机器人位置初始化完成: (%.2f, %.2f)", x, y);
            }
            last_position_x_ = x;
            last_position_y_ = y;
            
            return true;
        } catch (const tf2::TransformException & ex) {
            // 使用缓存的位置信息
            if (position_initialized_) {
                x = last_position_x_;
                y = last_position_y_;
                yaw = 0.0;
                return true;
            }
            
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000, 
                                 "无法获取机器人位置: %s", ex.what());
            return false;
        }
    }
    
    // 检查位置是否有效
    bool is_position_valid(double x, double y) {
        if (!has_map_) return true;
        
        // 检查边界
        if (x < -15.0 || x > 15.0 || y < -15.0 || y > 15.0) {
            return false;
        }
        
        int map_x = static_cast<int>((x - map_data_->info.origin.position.x) / map_data_->info.resolution);
        int map_y = static_cast<int>((y - map_data_->info.origin.position.y) / map_data_->info.resolution);
        
        if (map_x < 0 || map_x >= static_cast<int>(map_data_->info.width) || 
            map_y < 0 || map_y >= static_cast<int>(map_data_->info.height)) {
            return false;
        }
        
        size_t index = map_y * map_data_->info.width + map_x;
        if (index >= map_data_->data.size()) {
            return false;
        }
        
        return map_data_->data[index] < 50;  // 50以下认为是可通行区域
    }
    
    // 发送导航目标
    bool send_goal(double x, double y, double theta) {
        if (!is_position_valid(x, y)) {
            RCLCPP_WARN(this->get_logger(), "目标位置无效: (%.2f, %.2f)", x, y);
            return false;
        }
        
        auto goal_msg = std::make_unique<geometry_msgs::msg::PoseStamped>();
        goal_msg->header.stamp = this->now();
        goal_msg->header.frame_id = map_frame_;
        
        goal_msg->pose.position.x = x;
        goal_msg->pose.position.y = y;
        goal_msg->pose.position.z = 0.0;
        
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, theta);
        goal_msg->pose.orientation = tf2::toMsg(q);
        
        goal_pub_->publish(std::move(goal_msg));
        
        is_navigating_ = true;
        last_goal_time_ = this->now();
        last_goal_position_.x = x;
        last_goal_position_.y = y;
        
        RCLCPP_INFO(this->get_logger(), "[%s] 发送导航目标: (%.2f, %.2f)", 
                    get_state_name().c_str(), x, y);
        return true;
    }
    
    // 检查是否到达目标
    bool has_reached_goal(double current_x, double current_y) {
        if (!is_navigating_) return false;
        
        double dx = current_x - last_goal_position_.x;
        double dy = current_y - last_goal_position_.y;
        double distance = std::sqrt(dx*dx + dy*dy);
        
        return distance < goal_reached_threshold_;
    }
    
    // 气体传感器回调
    void gas_sensor_callback(const olfaction_msgs::msg::GasSensor::SharedPtr msg) {
        double gas_value = msg->raw_units == olfaction_msgs::msg::GasSensor::UNITS_PPM ? 
                          msg->raw : msg->raw * msg->calib_a + msg->calib_b;
        
        current_gas_value_ = gas_value;
        
        // 记录检测历史
        double x, y, yaw;
        if (get_robot_position(x, y, yaw)) {
            GasDetection detection;
            detection.x = x;
            detection.y = y;
            detection.concentration = gas_value;
            detection.wind_direction = last_wind_direction_;
            detection.wind_speed = last_wind_speed_;
            detection.timestamp = this->now().seconds();
            
            gas_history_.push_back(detection);
            if (gas_history_.size() > static_cast<size_t>(history_window_size_)) {
                gas_history_.pop_front();
            }
            
            // 更新最高浓度记录
            if (gas_value > max_gas_found_) {
                max_gas_found_ = gas_value;
                best_gas_position_ = std::make_pair(x, y);
                RCLCPP_INFO(this->get_logger(), "发现更高浓度: %.2f at (%.2f, %.2f)", 
                           gas_value, x, y);
            }
        }
        
        // 改进的状态转换逻辑
        if (gas_value > gas_threshold_) {
            gas_detection_count_++;
            consecutive_no_gas_count_ = 0;  // 重置计数
            
            // 处理所有可能的状态转换
            if (search_state_ == SearchState::INITIAL) {
                // 如果一开始就检测到气体，直接进入梯度上升模式
                search_state_ = SearchState::GRADIENT_ASCENT;
                RCLCPP_INFO(this->get_logger(), "启动时检测到气体！浓度: %.2f，进入梯度上升模式", gas_value);
            } else if (search_state_ == SearchState::SPIRAL_SEARCH) {
                search_state_ = SearchState::GRADIENT_ASCENT;
                RCLCPP_INFO(this->get_logger(), "螺旋搜索中检测到气体！浓度: %.2f，切换到梯度上升", gas_value);
            } else if (search_state_ == SearchState::REACQUISITION) {
                search_state_ = SearchState::GRADIENT_ASCENT;
                RCLCPP_INFO(this->get_logger(), "重新获取气体信号，浓度: %.2f", gas_value);
            }
        } else {
            // 气体浓度低于阈值
            if (search_state_ == SearchState::GRADIENT_ASCENT || 
                search_state_ == SearchState::SOURCE_CONFIRMATION) {
                consecutive_no_gas_count_++;
                
                if (consecutive_no_gas_count_ >= gas_loss_patience_) {
                    // 记录丢失位置
                    if (get_robot_position(x, y, yaw)) {
                        gas_loss_position_ = std::make_pair(x, y);
                    }
                    
                    search_state_ = SearchState::REACQUISITION;
                    consecutive_no_gas_count_ = 0;
                    RCLCPP_WARN(this->get_logger(), "气体信号丢失，进入重获模式");
                }
            }
        }
    }
    
    // 风传感器回调
    void wind_sensor_callback(const olfaction_msgs::msg::Anemometer::SharedPtr msg) {
        last_wind_speed_ = msg->wind_speed;
        last_wind_direction_ = msg->wind_direction + M_PI;  // 转换为来风方向
    }
    
    // 地图回调
    void map_callback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        map_data_ = msg;
        has_map_ = true;
        RCLCPP_INFO_ONCE(this->get_logger(), "地图数据接收完成");
    }
    
    // 改进的梯度计算
    std::pair<double, double> calculate_gradient(double current_x, double current_y) {
        if (gas_history_.size() < 2) {
            // 如果历史数据不足，进行初始探索
            return generate_exploration_direction(current_x, current_y);
        }
        
        // 使用最近几个高浓度点计算梯度
        std::vector<GasDetection> recent_detections;
        double recent_time_threshold = this->now().seconds() - 10.0;  // 最近10秒的数据
        
        for (const auto& detection : gas_history_) {
            if (detection.timestamp > recent_time_threshold && detection.concentration > gas_threshold_) {
                recent_detections.push_back(detection);
            }
        }
        
        if (recent_detections.empty()) {
            // 没有最近的高浓度检测，朝向历史最佳位置
            if (max_gas_found_ > 0.0) {
                double dx = best_gas_position_.first - current_x;
                double dy = best_gas_position_.second - current_y;
                double dist = std::sqrt(dx*dx + dy*dy);
                
                if (dist > 0.1) {
                    return std::make_pair(dx/dist, dy/dist);
                }
            }
            
            // 否则随机探索
            return generate_exploration_direction(current_x, current_y);
        }
        
        // 找到浓度最高的点
        auto max_it = std::max_element(recent_detections.begin(), 
                                      recent_detections.end(),
                                      [](const GasDetection& a, const GasDetection& b) {
                                          return a.concentration < b.concentration;
                                      });
        
        double dx = max_it->x - current_x;
        double dy = max_it->y - current_y;
        double dist = std::sqrt(dx*dx + dy*dy);
        
        if (dist > 0.1) {
            return std::make_pair(dx/dist, dy/dist);
        }
        
        return generate_exploration_direction(current_x, current_y);
    }
    
    // 生成探索方向
    std::pair<double, double> generate_exploration_direction(double current_x, double current_y) {
        // 基于当前位置和探索计数生成方向
        double angle = initial_exploration_count_ * M_PI / 4.0;  // 每次45度
        initial_exploration_count_++;
        
        return std::make_pair(std::cos(angle), std::sin(angle));
    }
    
    // 生成螺旋搜索路径点
    std::pair<double, double> generate_spiral_point() {
        // 如果螺旋中心还没设置，使用当前位置
        if (spiral_center_.first == 0.0 && spiral_center_.second == 0.0) {
            double x, y, yaw;
            if (get_robot_position(x, y, yaw)) {
                spiral_center_ = std::make_pair(x, y);
            }
        }
        
        double x = spiral_center_.first + spiral_radius_ * std::cos(spiral_angle_);
        double y = spiral_center_.second + spiral_radius_ * std::sin(spiral_angle_);
        
        // 检查点是否有效，如果无效就调整
        int attempts = 0;
        while (!is_position_valid(x, y) && attempts < 8) {
            spiral_angle_ += M_PI/4;  // 调整角度
            x = spiral_center_.first + spiral_radius_ * std::cos(spiral_angle_);
            y = spiral_center_.second + spiral_radius_ * std::sin(spiral_angle_);
            attempts++;
        }
        
        // 更新螺旋参数
        spiral_angle_ += M_PI/3;  // 角度步长
        if (spiral_angle_ >= 4*M_PI) {  // 两圈后增加半径
            spiral_radius_ += spiral_spacing_;
            spiral_angle_ = 0.0;
        }
        
        // 限制最大半径
        if (spiral_radius_ > max_spiral_radius_) {
            spiral_radius_ = spiral_spacing_;
            spiral_angle_ = 0.0;
            // 更新螺旋中心
            double cx, cy, cyaw;
            if (get_robot_position(cx, cy, cyaw)) {
                spiral_center_ = std::make_pair(cx, cy);
            }
            RCLCPP_INFO(this->get_logger(), "螺旋搜索重新开始，新中心: (%.2f, %.2f)", 
                       spiral_center_.first, spiral_center_.second);
        }
        
        return std::make_pair(x, y);
    }
    
    // 生成重获搜索点
    std::pair<double, double> generate_reacquisition_point() {
        double center_x, center_y;
        
        if (max_gas_found_ > 0.0) {
            // 在最佳位置附近搜索
            center_x = best_gas_position_.first;
            center_y = best_gas_position_.second;
        } else {
            // 在丢失位置搜索
            center_x = gas_loss_position_.first;
            center_y = gas_loss_position_.second;
        }
        
        // 改进的重获搜索模式
        double angle = (search_attempts_ % 8) * M_PI/4;  // 8个方向
        double radius = reacquisition_radius_ * (0.5 + 0.2 * ((search_attempts_ / 8) % 3));
        
        double x = center_x + radius * std::cos(angle);
        double y = center_y + radius * std::sin(angle);
        
        return std::make_pair(x, y);
    }
    
    // 主搜索逻辑
    void search_step() {
        // 等待地图和位置初始化
        if (!has_map_) {
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "等待地图数据...");
            return;
        }
        
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "等待机器人位置数据...");
            return;
        }
        
        // 初始化螺旋搜索中心
        if (search_state_ == SearchState::INITIAL) {
            spiral_center_ = std::make_pair(current_x, current_y);
            search_state_ = SearchState::SPIRAL_SEARCH;
            RCLCPP_INFO(this->get_logger(), "开始螺旋搜索，中心: (%.2f, %.2f)", current_x, current_y);
        }
        
        // 检查搜索次数限制
        if (search_attempts_ > max_search_attempts_) {
            RCLCPP_WARN_ONCE(this->get_logger(), "达到最大搜索次数，停止搜索");
            return;
        }
        
        // 检查导航状态
        if (is_navigating_) {
            if (has_reached_goal(current_x, current_y)) {
                RCLCPP_INFO(this->get_logger(), "到达目标点");
                is_navigating_ = false;
            } else {
                // 检查导航超时
                rclcpp::Duration nav_duration = this->now() - last_goal_time_;
                if (nav_duration.seconds() > navigation_timeout_) {
                    RCLCPP_WARN(this->get_logger(), "导航超时，重新规划");
                    is_navigating_ = false;
                } else {
                    return;  // 继续导航
                }
            }
        }
        
        search_attempts_++;
        
        // 根据状态执行相应策略
        switch (search_state_) {
            case SearchState::SPIRAL_SEARCH: {
                auto [x, y] = generate_spiral_point();
                if (!send_goal(x, y, std::atan2(y - current_y, x - current_x))) {
                    // 发送失败，尝试调整
                    spiral_angle_ += M_PI/2;
                }
                break;
            }
            
            case SearchState::GRADIENT_ASCENT: {
                // 检查是否应该确认源
                if (current_gas_value_ > high_gas_threshold_) {
                    search_state_ = SearchState::SOURCE_CONFIRMATION;
                    source_first_detected_time_ = this->now();
                    RCLCPP_INFO(this->get_logger(), "高浓度气体，开始确认阶段");
                    break;
                }
                
                auto [grad_x, grad_y] = calculate_gradient(current_x, current_y);
                
                if (std::abs(grad_x) < 0.05 && std::abs(grad_y) < 0.05) {
                    // 梯度太小，回到螺旋搜索
                    search_state_ = SearchState::SPIRAL_SEARCH;
                    RCLCPP_INFO(this->get_logger(), "梯度不明显，回到螺旋搜索");
                } else {
                    double next_x = current_x + gradient_step_size_ * grad_x;
                    double next_y = current_y + gradient_step_size_ * grad_y;
                    send_goal(next_x, next_y, std::atan2(grad_y, grad_x));
                }
                break;
            }
            
            case SearchState::REACQUISITION: {
                auto [x, y] = generate_reacquisition_point();
                if (!send_goal(x, y, std::atan2(y - current_y, x - current_x))) {
                    // 如果重获失败太多次，回到螺旋搜索
                    if (search_attempts_ % 15 == 0) {
                        search_state_ = SearchState::SPIRAL_SEARCH;
                        RCLCPP_INFO(this->get_logger(), "重获尝试过多，回到螺旋搜索");
                    }
                }
                break;
            }
            
            case SearchState::SOURCE_CONFIRMATION: {
                rclcpp::Duration confirm_duration = this->now() - source_first_detected_time_;
                
                if (confirm_duration.seconds() > source_confirm_time_) {
                    // 计算确认期间的平均浓度
                    double avg_concentration = 0.0;
                    int count = 0;
                    
                    for (const auto& detection : gas_history_) {
                        if (detection.timestamp > source_first_detected_time_.seconds()) {
                            avg_concentration += detection.concentration;
                            count++;
                        }
                    }
                    
                    if (count > 0) {
                        avg_concentration /= count;
                    }
                    
                    if (avg_concentration > high_gas_threshold_ * 0.7) {
                        search_state_ = SearchState::SOURCE_FOUND;
                        RCLCPP_INFO(this->get_logger(), 
                                   "找到气体源！位置: (%.2f, %.2f), 平均浓度: %.2f",
                                   current_x, current_y, avg_concentration);
                    } else {
                        search_state_ = SearchState::GRADIENT_ASCENT;
                        RCLCPP_INFO(this->get_logger(), "浓度不够稳定，继续搜索");
                    }
                } else {
                    // 在当前位置附近小范围移动确认
                    double angle = confirm_duration.seconds() * 2.0;
                    double x = current_x + source_confirm_radius_ * 0.5 * std::cos(angle);
                    double y = current_y + source_confirm_radius_ * 0.5 * std::sin(angle);
                    send_goal(x, y, angle + M_PI/2);
                }
                break;
            }
            
            case SearchState::SOURCE_FOUND: {
                RCLCPP_INFO_ONCE(this->get_logger(), 
                                "任务完成！找到气体源，最高浓度: %.2f", max_gas_found_);
                // 停在当前位置
                break;
            }
            
            default:
                break;
        }
    }
    
    // 获取状态名称
    std::string get_state_name() const {
        switch (search_state_) {
            case SearchState::INITIAL: return "初始";
            case SearchState::SPIRAL_SEARCH: return "螺旋搜索";
            case SearchState::GRADIENT_ASCENT: return "梯度上升";
            case SearchState::REACQUISITION: return "重获信号";
            case SearchState::SOURCE_CONFIRMATION: return "源确认";
            case SearchState::SOURCE_FOUND: return "找到源";
            default: return "未知";
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<GasSourceSeekerV2>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
