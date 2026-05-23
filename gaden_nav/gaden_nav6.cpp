// gas_source_seeker.cpp
#include <memory>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <deque>  // 用于高效数据处理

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

enum class SearchState {
    INITIAL = 0,              // 初始状态
    INIT_WIND_MEASUREMENT = 1,// 初始风向收集阶段
    DOWNWIND_EXPLORATION = 2, // 顺风探索阶段
    UPWIND_NAVIGATION = 3,    // 逆风导航阶段
    GAS_TRACKING = 4,         // 气体追踪阶段
    SOURCE_FOUND = 5          // 气体源找到
};

class GasSourceSeeker : public rclcpp::Node {
public:
    GasSourceSeeker() : Node("gas_source_seeker") {
        // 参数声明
        this->declare_parameter("gas_threshold", 0.5);           // 气体检测阈值
        this->declare_parameter("no_gas_threshold", 0.2);        // 判定无气体的阈值
        this->declare_parameter("navigation_distance", 2.0);     // 生成导航点的距离
        this->declare_parameter("tracking_distance", 1.0);       // 气体追踪阶段的导航距离
        this->declare_parameter("robot_frame", "PioneerP3DX_base_link"); // 机器人坐标系
        this->declare_parameter("map_frame", "map");             // 地图坐标系
        this->declare_parameter("init_wind_measure_time", 0.5);  // 初始风向测量时间，单位秒 - 降低为0.5秒
        this->declare_parameter("wait_time", 0.2);               // 每个导航点的等待时间，单位秒 - 降低为0.2秒
        this->declare_parameter("goal_reached_threshold", 0.5);  // 到达目标判定阈值，单位米
        this->declare_parameter("navigation_timeout", 5.0);      // 导航超时时间，单位秒 - 降低为5秒
        this->declare_parameter("wind_speed_threshold", 0.1);    // 有效风速阈值，单位m/s
        this->declare_parameter("max_source_search_iterations", 5); // 最大气体源搜索迭代次数
        this->declare_parameter("gradient_window_size", 10);     // 梯度计算窗口大小
        this->declare_parameter("min_wind_samples", 3);          // 最小风向样本数量 - 新增参数
        this->declare_parameter("map_safety_margin", 0.9);       // 地图边界安全距离，单位米 - 新增参数
        
        // 获取参数值
        gas_threshold_ = this->get_parameter("gas_threshold").as_double();
        no_gas_threshold_ = this->get_parameter("no_gas_threshold").as_double();
        navigation_distance_ = this->get_parameter("navigation_distance").as_double();
        tracking_distance_ = this->get_parameter("tracking_distance").as_double();
        robot_frame_ = this->get_parameter("robot_frame").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        init_wind_measure_time_ = this->get_parameter("init_wind_measure_time").as_double();
        wait_time_ = this->get_parameter("wait_time").as_double();
        goal_reached_threshold_ = this->get_parameter("goal_reached_threshold").as_double();
        wind_speed_threshold_ = this->get_parameter("wind_speed_threshold").as_double();
        max_source_search_iterations_ = this->get_parameter("max_source_search_iterations").as_int();
        gradient_window_size_ = this->get_parameter("gradient_window_size").as_int();
        min_wind_samples_ = this->get_parameter("min_wind_samples").as_int();   // 新增参数
        map_safety_margin_ = this->get_parameter("map_safety_margin").as_double(); // 新增参数
        
        // 记录所有参数到日志
        RCLCPP_INFO(this->get_logger(), "参数配置：gas_threshold=%.2f, no_gas_threshold=%.2f, navigation_distance=%.2f",
                   gas_threshold_, no_gas_threshold_, navigation_distance_);
        RCLCPP_INFO(this->get_logger(), "参数配置：init_wind_measure_time=%.2f, wait_time=%.2f, goal_reached_threshold=%.2f",
                   init_wind_measure_time_, wait_time_, goal_reached_threshold_);
        RCLCPP_INFO(this->get_logger(), "参数配置：map_safety_margin=%.2f, min_wind_samples=%d",
                   map_safety_margin_, min_wind_samples_);
        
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
        first_goal_sent_ = false;
        initial_wind_measured_ = false;
        source_search_iterations_ = 0;
        max_gas_concentration_ = 0.0;
        max_gas_concentration_position_ = std::make_pair(0.0, 0.0);
        gas_gradient_direction_ = 0.0;
        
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
                      transient_local();
        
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
            map_qos,
            std::bind(&GasSourceSeeker::map_callback, this, std::placeholders::_1)
        );
        
        // 创建发布器
        goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/PioneerP3DX/goal_pose",
            10
        );
        
        // 创建定时器，定期执行搜索算法
        timer_ = this->create_wall_timer(
            100ms, std::bind(&GasSourceSeeker::search_step, this)  // 更频繁地更新，100ms
        );
        
        RCLCPP_INFO(this->get_logger(), "气体源搜寻节点已初始化");
    }

private:
    // TF相关成员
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
    double tracking_distance_;
    std::string robot_frame_;
    std::string map_frame_;
    double init_wind_measure_time_;
    double wait_time_;
    double goal_reached_threshold_;
    double wind_speed_threshold_;
    int max_source_search_iterations_;
    int gradient_window_size_;
    int min_wind_samples_;   // 新增参数：最小风向样本数
    double map_safety_margin_; // 新增参数：地图边界安全距离
    
    // 状态变量
    SearchState search_state_;
    double last_wind_direction_;  // 上一次的风向，单位：弧度
    double last_wind_speed_;      // 上一次的风速，单位：m/s
    double current_gas_value_;    // 当前气体传感器读数
    bool has_map_;                // 是否已接收到地图数据
    bool is_navigating_;          // 是否正在导航到某个点
    bool is_waiting_;             // 是否正在等待收集数据
    bool first_goal_sent_;        // 是否已发送第一个目标点
    bool initial_wind_measured_;  // 是否已完成初始风向测量
    int source_search_iterations_; // 气体源搜索迭代次数
    
    // 新增：存储位置和传感器读数的高效数据结构
    std::deque<std::pair<double, double>> position_history_;  // 位置历史(x,y)
    std::deque<double> gas_readings_history_;                 // 气体读数历史
    std::deque<std::pair<std::pair<double, double>, double>> gas_position_readings_; // 气体读数及其位置
    
    // 气体梯度相关
    double max_gas_concentration_;
    std::pair<double, double> max_gas_concentration_position_;
    double gas_gradient_direction_;
    
    // 风向测量相关
    std::vector<double> wind_direction_buffer_;
    std::vector<double> wind_speed_buffer_;
    rclcpp::Time wind_measure_start_time_;
    double initial_wind_direction_;
    
    nav_msgs::msg::OccupancyGrid::SharedPtr map_data_;  // 地图数据
    geometry_msgs::msg::Point last_goal_position_;      // 上一个导航目标位置
    
    int map_width_;
    int map_height_;
    double map_resolution_;
    geometry_msgs::msg::Pose map_origin_;
    
    // 等待/导航状态变量
    rclcpp::Time wait_start_time_;
    rclcpp::Time last_goal_time_;
    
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
    
    // 清除风向缓冲区
    void clear_wind_buffers() {
        wind_direction_buffer_.clear();
        wind_speed_buffer_.clear();
        RCLCPP_DEBUG(this->get_logger(), "已清除风向风速缓冲区");
    }
    
    // 计算气体梯度方向
    void calculate_gas_gradient() {
        if (gas_position_readings_.size() < gradient_window_size_) {
            return;  // 数据不足，无法计算梯度
        }
        
        // 最新的若干个数据点
        size_t window_start = gas_position_readings_.size() >= gradient_window_size_ ? 
                             gas_position_readings_.size() - gradient_window_size_ : 0;
        
        // 简单梯度方法：对比最近的高浓度点与当前位置
        double max_concentration = -1.0;
        size_t max_idx = window_start;
        
        for (size_t i = window_start; i < gas_position_readings_.size(); ++i) {
            if (gas_position_readings_[i].second > max_concentration) {
                max_concentration = gas_position_readings_[i].second;
                max_idx = i;
            }
        }
        
        // 如果找到了比全局最大值更高的浓度，更新全局最大值
        if (max_concentration > max_gas_concentration_) {
            max_gas_concentration_ = max_concentration;
            max_gas_concentration_position_ = gas_position_readings_[max_idx].first;
            RCLCPP_INFO(this->get_logger(), "更新最高气体浓度: %.2f，位置: (%.2f, %.2f)", 
                        max_gas_concentration_, max_gas_concentration_position_.first, 
                        max_gas_concentration_position_.second);
        }
        
        // 获取当前位置
        double curr_x, curr_y, curr_yaw;
        if (!get_robot_position(curr_x, curr_y, curr_yaw)) {
            return; // 无法获取当前位置
        }
        
        // 计算从当前位置到最高浓度点的方向
        double dx = max_gas_concentration_position_.first - curr_x;
        double dy = max_gas_concentration_position_.second - curr_y;
        gas_gradient_direction_ = std::atan2(dy, dx);
        
        RCLCPP_DEBUG(this->get_logger(), "气体梯度方向: %.2f度", gas_gradient_direction_ * 180.0 / M_PI);
    }
    
    // 检查是否到达目标点
    bool has_reached_goal(double current_x, double current_y) {
        if (!is_navigating_) {
            return false;
        }
        
        double dx = current_x - last_goal_position_.x;
        double dy = current_y - last_goal_position_.y;
        double distance = std::sqrt(dx*dx + dy*dy);
        
        RCLCPP_DEBUG(this->get_logger(), "当前距离目标点: %.2f米 (阈值: %.2f米)", distance, goal_reached_threshold_);
        
        return distance < goal_reached_threshold_;
    }
    
    // 获取机器人位置
    bool get_robot_position(double& x, double& y, double& yaw) {
        try {
            // 等待TF变换可用，最多等待0.1秒 - 缩短等待时间
            geometry_msgs::msg::TransformStamped transform;
            transform = tf_buffer_->lookupTransform(
                map_frame_, robot_frame_, tf2::TimePointZero, tf2::durationFromSec(0.1));
            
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
    
    // 生成随机偏移
    double random_offset(double max_offset = 0.5) {
        std::uniform_real_distribution<double> dist(-max_offset, max_offset);
        return dist(random_engine_);
    }
    
    // 检查位置是否在地图有效范围内
    bool is_position_valid(double x, double y) {
        if (!has_map_) {
            return false;  // 如果没有地图数据，默认位置无效，防止规划到未知区域
        }
        
        // 将世界坐标转换为地图坐标
        int map_x = static_cast<int>((x - map_origin_.position.x) / map_resolution_);
        int map_y = static_cast<int>((y - map_origin_.position.y) / map_resolution_);
        
        // 检查坐标是否在地图范围内，添加安全边距
        int safety_cells = static_cast<int>(map_safety_margin_ / map_resolution_);
        
        if (map_x < safety_cells || map_x >= (map_width_ - safety_cells) || 
            map_y < safety_cells || map_y >= (map_height_ - safety_cells)) {
            RCLCPP_DEBUG(this->get_logger(), "位置 (%.2f, %.2f) 太靠近地图边界", x, y);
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
    
    // 找到顺风方向的最远有效点（地图边界）
    std::pair<double, double> find_map_boundary_point(double start_x, double start_y, double direction) {
        const double step = 0.5;  // 每步检查的距离
        const double max_search_distance = 5.0;  // 最大搜索距离缩短为5米，防止找到太远的点
        
        double max_valid_x = start_x;
        double max_valid_y = start_y;
        double current_distance = 0.0;
        
        // 沿着指定方向搜索直到遇到障碍物或地图边界
        while (current_distance < max_search_distance) {
            current_distance += step;
            
            double x = start_x + current_distance * cos(direction);
            double y = start_y + current_distance * sin(direction);
            
            if (!is_position_valid(x, y)) {
                break;  // 遇到障碍物或地图边界
            }
            
            // 更新最远有效点
            max_valid_x = x;
            max_valid_y = y;
        }
        
        // 如果找不到有效点，返回起点
        if (max_valid_x == start_x && max_valid_y == start_y) {
            RCLCPP_WARN(this->get_logger(), "无法找到沿方向 %.2f° 的有效点", direction * 180.0 / M_PI);
            return {start_x, start_y};
        }
        
        return {max_valid_x, max_valid_y};
    }
    
    // 找到有效的目标点
    std::pair<double, double> find_valid_goal(double base_x, double base_y, double direction, double distance) {
        const double step = 0.5;  // 步进大小，单位：米
        const int max_tries = 10;  // 最大尝试次数
        
        // 添加小的随机偏移到方向上，但幅度减小
        direction += random_offset(0.1);  // 减小随机偏移量
        
        // 首先确保当前位置有效
        if (!is_position_valid(base_x, base_y)) {
            RCLCPP_WARN(this->get_logger(), "当前位置 (%.2f, %.2f) 无效", base_x, base_y);
            // 返回一个无效点，强制重新规划
            return {-1.0, -1.0};
        }
        
        // 逐步缩小距离尝试找到有效点
        for (int i = 0; i < max_tries; ++i) {
            double current_distance = distance - i * step;
            if (current_distance <= 0.5) {  // 设置最小距离为0.5米
                break;
            }
                
            double x = base_x + current_distance * cos(direction);
            double y = base_y + current_distance * sin(direction);
            
            if (is_position_valid(x, y)) {
                return {x, y};
            }
        }
        
        // 以更小的角度偏移尝试更多方向
        std::vector<double> angle_offsets = {
            M_PI/12, -M_PI/12, M_PI/8, -M_PI/8, M_PI/6, -M_PI/6, 
            M_PI/4, -M_PI/4, M_PI/3, -M_PI/3
        };
        
        for (double offset : angle_offsets) {
            double new_direction = direction + offset;
            
            for (int i = 0; i < max_tries; ++i) {
                double current_distance = distance - i * step;
                if (current_distance <= 0.5) {
                    break;
                }
                    
                double x = base_x + current_distance * cos(new_direction);
                double y = base_y + current_distance * sin(new_direction);
                
                if (is_position_valid(x, y)) {
                    return {x, y};
                }
            }
        }
        
        // 如果找不到有效点，返回当前位置附近的一个点
        RCLCPP_WARN(this->get_logger(), "无法找到有效的目标点，尝试原地旋转");
        // 返回一个明确的无效点标记
        return {-1.0, -1.0};
    }
    
    // 发送导航目标点
    void send_goal(double x, double y, double theta) {
        // 再次检查目标点是否有效
        if (!is_position_valid(x, y)) {
            RCLCPP_ERROR(this->get_logger(), "尝试发送无效的目标点 (%.2f, %.2f)，已中止", x, y);
            return;
        }
        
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
        first_goal_sent_ = true;
        last_goal_time_ = this->now();
        last_goal_position_.x = x;
        last_goal_position_.y = y;
        
        // 记录位置历史
        position_history_.push_back({x, y});
        if (position_history_.size() > 100) {
            position_history_.pop_front();
        }
    }

    void gas_sensor_callback(const olfaction_msgs::msg::GasSensor::SharedPtr msg) {
        // 对原始数据进行转换或校准
        double gas_value = 0.0;
        if (msg->raw_units == olfaction_msgs::msg::GasSensor::UNITS_PPM) {
            gas_value = msg->raw;
        } else {
            gas_value = msg->raw * msg->calib_a + msg->calib_b;
        }
        
        current_gas_value_ = gas_value;
        
        // 获取当前位置
        double curr_x, curr_y, curr_yaw;
        if (get_robot_position(curr_x, curr_y, curr_yaw)) {
            // 记录气体读数及其位置
            gas_readings_history_.push_back(gas_value);
            if (gas_readings_history_.size() > 100) {
                gas_readings_history_.pop_front();
            }
            
            gas_position_readings_.push_back({{curr_x, curr_y}, gas_value});
            if (gas_position_readings_.size() > 100) {
                gas_position_readings_.pop_front();
            }
            
            // 更新气体梯度
            calculate_gas_gradient();
        }
        
        // 根据当前状态和气体读数更新搜索状态
        if ((search_state_ == SearchState::DOWNWIND_EXPLORATION || 
             search_state_ == SearchState::UPWIND_NAVIGATION) && 
            current_gas_value_ > gas_threshold_) {
            
            // 检测到气体，转入气体追踪模式
            search_state_ = SearchState::GAS_TRACKING;
            RCLCPP_INFO(this->get_logger(), "检测到气体! 浓度: %.2f. 转入气体追踪模式", current_gas_value_);
        } 
        
        // 如果是在气体追踪模式下，如果气体浓度下降，可能接近气体源
        if (search_state_ == SearchState::GAS_TRACKING) {
            // 检查浓度趋势
            if (gas_readings_history_.size() >= 5) {
                size_t n = gas_readings_history_.size();
                double avg_recent = (gas_readings_history_[n-1] + gas_readings_history_[n-2] + gas_readings_history_[n-3]) / 3.0;
                double avg_previous = (gas_readings_history_[n-4] + gas_readings_history_[n-5]) / 2.0;
                
                // 如果最近的浓度比之前的低很多，可能通过了气体源
                if (avg_previous > gas_threshold_ && avg_recent < no_gas_threshold_ && 
                    avg_previous > (avg_recent * 2.0)) {
                    source_search_iterations_++;
                    
                    if (source_search_iterations_ >= max_source_search_iterations_) {
                        search_state_ = SearchState::SOURCE_FOUND;
                        RCLCPP_INFO(this->get_logger(), "可能已找到气体源! 位置: (%.2f, %.2f), 最高浓度: %.2f", 
                                  max_gas_concentration_position_.first, 
                                  max_gas_concentration_position_.second,
                                  max_gas_concentration_);
                    } else {
                        RCLCPP_INFO(this->get_logger(), "检测到气体浓度下降，执行第%d次搜索迭代", source_search_iterations_);
                    }
                }
            }
        }
    }
    
    void wind_sensor_callback(const olfaction_msgs::msg::Anemometer::SharedPtr msg) {
        last_wind_speed_ = msg->wind_speed;
        last_wind_direction_ = msg->wind_direction;
        
        // 如果在初始风向测量阶段，收集风向数据
        if (search_state_ == SearchState::INIT_WIND_MEASUREMENT) {
            wind_direction_buffer_.push_back(msg->wind_direction);
            wind_speed_buffer_.push_back(msg->wind_speed);
            
            RCLCPP_DEBUG(this->get_logger(), "初始风向测量: 风向%.2f°, 风速%.2f m/s, 缓冲区大小: %zu", 
                        msg->wind_direction * 180.0 / M_PI, msg->wind_speed, wind_direction_buffer_.size());
            
            // 修改：检查是否已经收集足够的数据 - 减少所需样本数量
            if (wind_direction_buffer_.size() >= static_cast<size_t>(min_wind_samples_)) {
                initial_wind_direction_ = calculate_average_wind_direction();
                double avg_wind_speed = calculate_average_wind_speed();
                
                RCLCPP_INFO(this->get_logger(), "初始风向测量完成: 平均风向%.2f°, 平均风速%.2f m/s", 
                           initial_wind_direction_ * 180.0 / M_PI, avg_wind_speed);
                
                // 标记初始风向测量完成
                initial_wind_measured_ = true;
                
                // 如果风速足够，进入顺风探索阶段
                if (avg_wind_speed > wind_speed_threshold_) {
                    search_state_ = SearchState::DOWNWIND_EXPLORATION;
                    RCLCPP_INFO(this->get_logger(), "风速足够，进入顺风探索阶段");
                } else {
                    // 风速太小，直接进入逆风导航阶段
                    search_state_ = SearchState::UPWIND_NAVIGATION;
                    RCLCPP_INFO(this->get_logger(), "风速太小（%.2f m/s），直接进入逆风导航阶段", avg_wind_speed);
                }
            }
        }
        
        // 如果是在等待阶段，收集风向数据
        if (is_waiting_ && search_state_ != SearchState::INIT_WIND_MEASUREMENT) {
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
        RCLCPP_INFO(this->get_logger(), "地图数据已接收: %dx%d, 分辨率: %.2f", 
                    map_width_, map_height_, map_resolution_);
    }
    
    void search_step() {
        // 输出当前状态信息
        RCLCPP_DEBUG(this->get_logger(), "当前状态: is_navigating_=%d, is_waiting_=%d, search_state_=%d", 
                    is_navigating_, is_waiting_, static_cast<int>(search_state_));
        
        // 获取机器人当前位置
        double current_x = 0.0;
        double current_y = 0.0;
        double current_yaw = 0.0;
        
        bool position_valid = get_robot_position(current_x, current_y, current_yaw);
        if (!position_valid) {
            RCLCPP_WARN(this->get_logger(), "无法获取机器人位置，跳过本次搜索步骤");
            return;
        }
        
        RCLCPP_DEBUG(this->get_logger(), "当前位置: (%.2f, %.2f), 方向: %.2f°", 
                     current_x, current_y, current_yaw * 180.0 / M_PI);
        
        // 如果在初始状态且有地图数据，开始初始风向测量
        if (search_state_ == SearchState::INITIAL && has_map_) {
            RCLCPP_INFO(this->get_logger(), "开始初始风向测量");
            search_state_ = SearchState::INIT_WIND_MEASUREMENT;
            wind_measure_start_time_ = this->now();
            clear_wind_buffers();
            return;
        }
        
        // 检查是否到达目标点
        if (is_navigating_ && has_reached_goal(current_x, current_y)) {
            RCLCPP_INFO(this->get_logger(), "已到达目标点，立即规划下一个导航点");
            is_navigating_ = false;
            // 修改: 不再等待，直接继续规划
            
            // 立即处理风向数据
            if (!wind_direction_buffer_.empty()) {
                double avg_wind_direction = calculate_average_wind_direction();
                double avg_wind_speed = calculate_average_wind_speed();
                
                RCLCPP_INFO(this->get_logger(), "收集了 %zu 个风向数据样本，平均风向: %.2f°, 平均风速: %.2f m/s", 
                           wind_direction_buffer_.size(), avg_wind_direction * 180.0 / M_PI, avg_wind_speed);
                
                // 使用平均风向和风速
                last_wind_direction_ = avg_wind_direction;
                last_wind_speed_ = avg_wind_speed;
            }
            
            // 更新搜索状态
            update_search_state();
            clear_wind_buffers();
        }
        
        // 检查导航超时
        if (is_navigating_) {
            rclcpp::Duration nav_duration = this->now() - last_goal_time_;
            double navigation_timeout = this->get_parameter("navigation_timeout").as_double();
            
            if (nav_duration.seconds() > navigation_timeout) {
                RCLCPP_WARN(this->get_logger(), "导航超时 (%.1f秒)，重新规划路径", nav_duration.seconds());
                is_navigating_ = false;
            } else {
                // 仍在导航中，不生成新的导航点
                return;
            }
        }
        
        // 如果没有地图数据，等待
        if (!has_map_) {
            RCLCPP_WARN(this->get_logger(), "等待地图数据...");
            return;
        }
        
        // 强制执行搜索逻辑：检查是否已收集足够的初始风向数据，但仍卡在测量阶段
        if (search_state_ == SearchState::INIT_WIND_MEASUREMENT) {
            // 如果已经有足够的风向样本，或者时间已经过长，强制进入下一阶段
            rclcpp::Duration elapsed = this->now() - wind_measure_start_time_;
            
            if ((wind_direction_buffer_.size() >= static_cast<size_t>(min_wind_samples_)) || 
                (elapsed.seconds() >= init_wind_measure_time_)) {
                
                if (!wind_direction_buffer_.empty()) {
                    initial_wind_direction_ = calculate_average_wind_direction();
                    double avg_wind_speed = calculate_average_wind_speed();
                    
                    RCLCPP_INFO(this->get_logger(), "强制完成初始风向测量: 平均风向%.2f°, 平均风速%.2f m/s，样本数: %zu", 
                               initial_wind_direction_ * 180.0 / M_PI, avg_wind_speed, wind_direction_buffer_.size());
                } else {
                    // 如果没有收集到任何样本，使用默认风向
                    initial_wind_direction_ = 0.0;
                    RCLCPP_WARN(this->get_logger(), "未收集到风向样本，使用默认风向0°");
                }
                
                initial_wind_measured_ = true;
                search_state_ = SearchState::UPWIND_NAVIGATION;  // 直接进入逆风导航阶段
                RCLCPP_INFO(this->get_logger(), "强制进入逆风导航阶段");
            } else {
                // 继续等待
                RCLCPP_INFO(this->get_logger(), "初始风向测量中: %.1f/%.1f 秒, 已收集 %zu 个样本", 
                           elapsed.seconds(), init_wind_measure_time_, wind_direction_buffer_.size());
                return;
            }
        }
        
        // 执行搜索逻辑，生成下一个导航点
        RCLCPP_INFO(this->get_logger(), "生成新的导航点，当前搜索状态: %d", static_cast<int>(search_state_));
        
        if (search_state_ == SearchState::DOWNWIND_EXPLORATION) {
            // 顺风方向探索
            double wind_direction = initial_wind_direction_;
            
            RCLCPP_INFO(this->get_logger(), "顺风探索阶段，使用风向: %.2f°", wind_direction * 180.0 / M_PI);
            
            // 找到沿着风向方向的地图边界点
            auto boundary_point = find_map_boundary_point(current_x, current_y, wind_direction);
            
            // 额外检查边界点是否有效
            if (boundary_point.first != current_x || boundary_point.second != current_y) {
                // 再次验证位置有效性
                if (is_position_valid(boundary_point.first, boundary_point.second)) {
                    // 面向风的反方向
                    double orientation = wind_direction + M_PI;
                    send_goal(boundary_point.first, boundary_point.second, orientation);
                    RCLCPP_INFO(this->get_logger(), "发送顺风探索目标点: (%.2f, %.2f)", 
                               boundary_point.first, boundary_point.second);
                } else {
                    RCLCPP_WARN(this->get_logger(), "找到的边界点无效，切换到逆风导航");
                    search_state_ = SearchState::UPWIND_NAVIGATION;
                }
            } else {
                RCLCPP_WARN(this->get_logger(), "无法找到有效的顺风边界点，切换到逆风导航");
                search_state_ = SearchState::UPWIND_NAVIGATION;
            }
        }
        
        else if (search_state_ == SearchState::UPWIND_NAVIGATION) {
            // 逆风方向导航
            double upwind_direction = initial_wind_direction_ + M_PI;  // 逆风方向
            
            RCLCPP_INFO(this->get_logger(), "逆风导航阶段，使用逆风向: %.2f°", upwind_direction * 180.0 / M_PI);
            
            auto valid_goal = find_valid_goal(current_x, current_y, upwind_direction, navigation_distance_);
            
            if (valid_goal.first >= 0.0) {
                // 保持面向逆风方向
                send_goal(valid_goal.first, valid_goal.second, upwind_direction);
            } else {
                RCLCPP_WARN(this->get_logger(), "无法找到有效的逆风导航点，尝试其他方向");
                
                // 尝试不同角度
                std::vector<double> angle_offsets = {
                    M_PI/6, -M_PI/6, M_PI/4, -M_PI/4, M_PI/3, -M_PI/3
                };
                
                bool found_valid_goal = false;
                
                for (double offset : angle_offsets) {
                    double new_direction = upwind_direction + offset;
                    valid_goal = find_valid_goal(current_x, current_y, new_direction, navigation_distance_);
                    
                    if (valid_goal.first >= 0.0) {
                        send_goal(valid_goal.first, valid_goal.second, new_direction);
                        found_valid_goal = true;
                        break;
                    }
                }
                
                if (!found_valid_goal) {
                    // 生成随机方向
                    double random_direction = current_yaw + M_PI/2 + random_offset(M_PI);
                    valid_goal = find_valid_goal(current_x, current_y, random_direction, navigation_distance_);
                    
                    if (valid_goal.first >= 0.0) {
                        send_goal(valid_goal.first, valid_goal.second, random_direction);
                    } else {
                        RCLCPP_ERROR(this->get_logger(), "无法找到任何有效导航点，停止导航");
                    }
                }
            }
        }
        
        else if (search_state_ == SearchState::GAS_TRACKING) {
            // 气体追踪阶段
            double tracking_direction;
            
            // 首先尝试使用气体梯度方向
            if (gas_position_readings_.size() >= gradient_window_size_) {
                // 使用计算的梯度方向
                tracking_direction = gas_gradient_direction_;
                RCLCPP_INFO(this->get_logger(), "气体追踪：使用梯度方向 %.2f°", tracking_direction * 180.0 / M_PI);
            } 
            // 如果没有足够的气体数据，尝试使用风向
            else if (last_wind_speed_ > wind_speed_threshold_) {
                // 逆风方向
                tracking_direction = last_wind_direction_ + M_PI;
                RCLCPP_INFO(this->get_logger(), "气体追踪：使用逆风方向 %.2f°", tracking_direction * 180.0 / M_PI);
            }
            // 如果都没有，使用随机方向
            else {
                tracking_direction = current_yaw + random_offset(0.5);
                RCLCPP_INFO(this->get_logger(), "气体追踪：使用随机方向 %.2f°", tracking_direction * 180.0 / M_PI);
            }
            
            // 使用较短的导航距离，便于精确跟踪
            auto valid_goal = find_valid_goal(current_x, current_y, tracking_direction, tracking_distance_);
            
            if (valid_goal.first >= 0.0) {
                send_goal(valid_goal.first, valid_goal.second, tracking_direction);
            } else {
                RCLCPP_WARN(this->get_logger(), "气体追踪：无法找到有效导航点，尝试其他方向");
                
                std::vector<double> angle_offsets = {
                    M_PI/6, -M_PI/6, M_PI/4, -M_PI/4, M_PI/3, -M_PI/3, M_PI/2, -M_PI/2
                };
                
                bool found_valid_goal = false;
                
                for (double offset : angle_offsets) {
                    double new_direction = tracking_direction + offset;
                    valid_goal = find_valid_goal(current_x, current_y, new_direction, tracking_distance_);
                    
                    if (valid_goal.first >= 0.0) {
                        send_goal(valid_goal.first, valid_goal.second, new_direction);
                        found_valid_goal = true;
                        break;
                    }
                }
                
                if (!found_valid_goal) {
                    // 如果仍找不到有效点，尝试随机方向
                    double random_direction = current_yaw + random_offset(M_PI);
                    valid_goal = find_valid_goal(current_x, current_y, random_direction, tracking_distance_);
                    
                    if (valid_goal.first >= 0.0) {
                        send_goal(valid_goal.first, valid_goal.second, random_direction);
                    }
                }
            }
        }
        
        else if (search_state_ == SearchState::SOURCE_FOUND) {
            // 已找到气体源，导航到最高浓度位置
            if (max_gas_concentration_position_.first != 0.0 || max_gas_concentration_position_.second != 0.0) {
                // 检查目标点是否有效
                if (is_position_valid(max_gas_concentration_position_.first, max_gas_concentration_position_.second)) {
                    RCLCPP_INFO(this->get_logger(), "导航到最高气体浓度位置: (%.2f, %.2f)，浓度: %.2f", 
                               max_gas_concentration_position_.first, max_gas_concentration_position_.second,
                               max_gas_concentration_);
                    
                    // 计算从当前位置到最高浓度点的方向
                    double dx = max_gas_concentration_position_.first - current_x;
                    double dy = max_gas_concentration_position_.second - current_y;
                    double direction = std::atan2(dy, dx);
                    
                    send_goal(max_gas_concentration_position_.first, max_gas_concentration_position_.second, direction);
                } else {
                    RCLCPP_WARN(this->get_logger(), "最高浓度位置 (%.2f, %.2f) 无效，寻找替代点", 
                               max_gas_concentration_position_.first, max_gas_concentration_position_.second);
                    
                    // 寻找最高浓度点附近的有效点
                    double dx = max_gas_concentration_position_.first - current_x;
                    double dy = max_gas_concentration_position_.second - current_y;
                    double direction = std::atan2(dy, dx);
                    
                    auto valid_goal = find_valid_goal(current_x, current_y, direction, 
                                                    std::min(1.0, std::sqrt(dx*dx + dy*dy) * 0.8));
                    
                    if (valid_goal.first >= 0.0) {
                        send_goal(valid_goal.first, valid_goal.second, direction);
                    }
                }
                
                // 标记任务完成，停止进一步的搜索
                RCLCPP_INFO(this->get_logger(), "气体源搜寻任务完成，机器人将停在气体源附近");
            } else {
                RCLCPP_WARN(this->get_logger(), "找到气体源但位置不明确，继续搜索");
                search_state_ = SearchState::GAS_TRACKING;  // 返回气体追踪模式
                source_search_iterations_ = 0;  // 重置迭代计数
            }
        }
    }
    
    // 更新搜索状态的函数
    void update_search_state() {
        // 顺风探索完成后，切换到逆风导航
        if (search_state_ == SearchState::DOWNWIND_EXPLORATION) {
            search_state_ = SearchState::UPWIND_NAVIGATION;
            RCLCPP_INFO(this->get_logger(), "顺风探索完成，切换到逆风导航阶段");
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
