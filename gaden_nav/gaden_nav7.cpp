// gas_source_seeker_v2.cpp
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
    INITIAL = 0,                // 初始状态
    SPIRAL_SEARCH = 1,          // 螺旋搜索阶段
    GRADIENT_ASCENT = 2,        // 梯度上升阶段
    PARTICLE_FILTER = 3,        // 粒子滤波定位阶段
    CROSS_WIND_ZIGZAG = 4,      // 横切风向Z字形搜索
    REACQUISITION = 5,          // 重新获取气体信号
    SOURCE_CONFIRMATION = 6,     // 气体源确认阶段
    SOURCE_FOUND = 7            // 找到气体源
};

// 粒子结构体
struct Particle {
    double x;
    double y;
    double weight;
    double last_update_time;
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
        this->declare_parameter("gas_threshold", 0.3);              // 降低阈值，更敏感
        this->declare_parameter("high_gas_threshold", 1.0);         // 高浓度阈值
        this->declare_parameter("no_gas_threshold", 0.1);          
        this->declare_parameter("spiral_spacing", 0.8);             // 螺旋间距
        this->declare_parameter("max_spiral_radius", 8.0);          // 最大螺旋半径
        this->declare_parameter("robot_frame", "PioneerP3DX_base_link");
        this->declare_parameter("map_frame", "map");
        this->declare_parameter("goal_reached_threshold", 0.3);     
        this->declare_parameter("navigation_timeout", 10.0);        
        this->declare_parameter("particle_count", 200);             // 粒子数量
        this->declare_parameter("source_confirm_time", 2.0);        // 确认时间
        this->declare_parameter("source_confirm_radius", 0.5);      // 确认半径
        this->declare_parameter("zigzag_amplitude", 1.5);           // Z字形振幅
        this->declare_parameter("zigzag_period", 3.0);              // Z字形周期
        this->declare_parameter("history_window_size", 50);         // 历史窗口大小
        this->declare_parameter("gradient_step_size", 0.5);         // 梯度步长
        this->declare_parameter("reacquisition_radius", 2.0);       // 重获半径
        
        // 获取参数
        gas_threshold_ = this->get_parameter("gas_threshold").as_double();
        high_gas_threshold_ = this->get_parameter("high_gas_threshold").as_double();
        no_gas_threshold_ = this->get_parameter("no_gas_threshold").as_double();
        spiral_spacing_ = this->get_parameter("spiral_spacing").as_double();
        max_spiral_radius_ = this->get_parameter("max_spiral_radius").as_double();
        robot_frame_ = this->get_parameter("robot_frame").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        goal_reached_threshold_ = this->get_parameter("goal_reached_threshold").as_double();
        particle_count_ = this->get_parameter("particle_count").as_int();
        source_confirm_time_ = this->get_parameter("source_confirm_time").as_double();
        source_confirm_radius_ = this->get_parameter("source_confirm_radius").as_double();
        zigzag_amplitude_ = this->get_parameter("zigzag_amplitude").as_double();
        zigzag_period_ = this->get_parameter("zigzag_period").as_double();
        history_window_size_ = this->get_parameter("history_window_size").as_int();
        gradient_step_size_ = this->get_parameter("gradient_step_size").as_double();
        reacquisition_radius_ = this->get_parameter("reacquisition_radius").as_double();
        
        // 初始化
        search_state_ = SearchState::INITIAL;
        current_gas_value_ = 0.0;
        last_wind_direction_ = 0.0;
        last_wind_speed_ = 0.0;
        has_map_ = false;
        is_navigating_ = false;
        spiral_angle_ = 0.0;
        spiral_radius_ = spiral_spacing_;
        zigzag_phase_ = 0.0;
        consecutive_no_gas_count_ = 0;
        gas_loss_position_ = std::make_pair(0.0, 0.0);
        
        // 初始化随机数生成器
        random_engine_ = std::mt19937(std::random_device{}());
        
        // 初始化TF
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
        
        // 初始化粒子
        initialize_particles();
        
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
        
        // 定时器
        timer_ = this->create_wall_timer(
            200ms, std::bind(&GasSourceSeekerV2::search_step, this));
        
        RCLCPP_INFO(this->get_logger(), "气体源搜寻节点V2已初始化");
    }

private:
    // 成员变量
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    std::mt19937 random_engine_;
    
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
    int particle_count_;
    double source_confirm_time_;
    double source_confirm_radius_;
    double zigzag_amplitude_;
    double zigzag_period_;
    int history_window_size_;
    double gradient_step_size_;
    double reacquisition_radius_;
    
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
    
    // 螺旋搜索参数
    double spiral_angle_;
    double spiral_radius_;
    std::pair<double, double> spiral_center_;
    
    // Z字形搜索参数
    double zigzag_phase_;
    double zigzag_base_direction_;
    
    // 气体检测历史
    std::deque<GasDetection> gas_history_;
    std::vector<Particle> particles_;
    
    // 气体源估计位置
    std::pair<double, double> estimated_source_position_;
    double source_confidence_;
    rclcpp::Time source_first_detected_time_;
    
    // 气体丢失处理
    int consecutive_no_gas_count_;
    std::pair<double, double> gas_loss_position_;
    
    // 初始化粒子
    void initialize_particles() {
        particles_.clear();
        particles_.resize(particle_count_);
        
        // 在地图范围内随机初始化粒子
        std::uniform_real_distribution<double> dist_x(-5.0, 5.0);
        std::uniform_real_distribution<double> dist_y(-5.0, 5.0);
        
        for (auto& particle : particles_) {
            particle.x = dist_x(random_engine_);
            particle.y = dist_y(random_engine_);
            particle.weight = 1.0 / particle_count_;
            particle.last_update_time = 0.0;
        }
    }
    
    // 获取机器人位置
    bool get_robot_position(double& x, double& y, double& yaw) {
        try {
            geometry_msgs::msg::TransformStamped transform;
            transform = tf_buffer_->lookupTransform(
                map_frame_, robot_frame_, tf2::TimePointZero, tf2::durationFromSec(0.1));
            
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
            
            return true;
        } catch (const tf2::TransformException & ex) {
            RCLCPP_WARN(this->get_logger(), "无法获取机器人位置: %s", ex.what());
            return false;
        }
    }
    
    // 检查位置是否有效
    bool is_position_valid(double x, double y) {
        if (!has_map_) return true;  // 没有地图时假设都有效
        
        int map_x = static_cast<int>((x - map_data_->info.origin.position.x) / map_data_->info.resolution);
        int map_y = static_cast<int>((y - map_data_->info.origin.position.y) / map_data_->info.resolution);
        
        if (map_x < 0 || map_x >= static_cast<int>(map_data_->info.width) || 
            map_y < 0 || map_y >= static_cast<int>(map_data_->info.height)) {
            return false;
        }
        
        size_t index = map_y * map_data_->info.width + map_x;
        return map_data_->data[index] < 50;
    }
    
    // 发送导航目标
    void send_goal(double x, double y, double theta) {
        if (!is_position_valid(x, y)) {
            RCLCPP_WARN(this->get_logger(), "目标位置无效: (%.2f, %.2f)", x, y);
            return;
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
            
            // 更新粒子滤波器
            if (gas_value > gas_threshold_) {
                update_particle_filter(x, y, gas_value);
            }
        }
        
        // 状态转换逻辑
        if (search_state_ == SearchState::SPIRAL_SEARCH && gas_value > gas_threshold_) {
            search_state_ = SearchState::GRADIENT_ASCENT;
            RCLCPP_INFO(this->get_logger(), "检测到气体！浓度: %.2f，切换到梯度上升", gas_value);
        }
        
        // 检测气体丢失
        if ((search_state_ == SearchState::GRADIENT_ASCENT || 
             search_state_ == SearchState::PARTICLE_FILTER ||
             search_state_ == SearchState::CROSS_WIND_ZIGZAG) && 
            gas_value < no_gas_threshold_) {
            consecutive_no_gas_count_++;
            if (consecutive_no_gas_count_ > 5) {
                search_state_ = SearchState::REACQUISITION;
                gas_loss_position_ = std::make_pair(x, y);
                RCLCPP_WARN(this->get_logger(), "气体信号丢失，进入重获模式");
            }
        } else {
            consecutive_no_gas_count_ = 0;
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
        
        if (search_state_ == SearchState::INITIAL) {
            // 获取当前位置作为螺旋搜索中心
            double x, y, yaw;
            if (get_robot_position(x, y, yaw)) {
                spiral_center_ = std::make_pair(x, y);
                search_state_ = SearchState::SPIRAL_SEARCH;
                RCLCPP_INFO(this->get_logger(), "开始螺旋搜索");
            }
        }
    }
    
    // 更新粒子滤波器
    void update_particle_filter(double robot_x, double robot_y, double gas_concentration) {
        if (gas_concentration <= gas_threshold_) return;
        
        double current_time = this->now().seconds();
        
        // 更新粒子权重
        for (auto& particle : particles_) {
            // 计算粒子到机器人的距离
            double dx = particle.x - robot_x;
            double dy = particle.y - robot_y;
            double distance = std::sqrt(dx*dx + dy*dy);
            
            // 考虑风向的影响
            double angle_to_particle = std::atan2(dy, dx);
            double wind_alignment = std::cos(angle_to_particle - last_wind_direction_);
            
            // 基于高斯烟羽模型的简化版本
            double expected_concentration = std::exp(-distance / 2.0) * 
                                          std::max(0.0, wind_alignment) * 
                                          (1.0 + 0.1 * last_wind_speed_);
            
            // 计算似然度
            double concentration_diff = std::abs(gas_concentration - expected_concentration);
            double likelihood = std::exp(-concentration_diff * concentration_diff / 0.5);
            
            // 更新权重
            particle.weight *= likelihood;
            particle.last_update_time = current_time;
        }
        
        // 归一化权重
        double total_weight = 0.0;
        for (const auto& particle : particles_) {
            total_weight += particle.weight;
        }
        
        if (total_weight > 0) {
            for (auto& particle : particles_) {
                particle.weight /= total_weight;
            }
        }
        
        // 重采样
        if (should_resample()) {
            resample_particles();
        }
        
        // 更新估计的气体源位置
        update_source_estimate();
    }
    
    // 判断是否需要重采样
    bool should_resample() {
        double effective_particles = 0.0;
        for (const auto& particle : particles_) {
            effective_particles += particle.weight * particle.weight;
        }
        effective_particles = 1.0 / effective_particles;
        
        return effective_particles < particle_count_ * 0.5;
    }
    
    // 粒子重采样
    void resample_particles() {
        std::vector<Particle> new_particles;
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        
        // 累积权重
        std::vector<double> cumulative_weights;
        double sum = 0.0;
        for (const auto& particle : particles_) {
            sum += particle.weight;
            cumulative_weights.push_back(sum);
        }
        
        // 系统重采样
        double step = 1.0 / particle_count_;
        double start = dist(random_engine_) * step;
        
        for (int i = 0; i < particle_count_; ++i) {
            double target = start + i * step;
            auto it = std::lower_bound(cumulative_weights.begin(), cumulative_weights.end(), target);
            int index = std::distance(cumulative_weights.begin(), it);
            
            Particle new_particle = particles_[index];
            
            // 添加少量噪声
            std::normal_distribution<double> noise(0.0, 0.1);
            new_particle.x += noise(random_engine_);
            new_particle.y += noise(random_engine_);
            new_particle.weight = 1.0 / particle_count_;
            
            new_particles.push_back(new_particle);
        }
        
        particles_ = new_particles;
    }
    
    // 更新气体源位置估计
    void update_source_estimate() {
        double weighted_x = 0.0;
        double weighted_y = 0.0;
        double total_weight = 0.0;
        
        // 计算加权平均位置
        for (const auto& particle : particles_) {
            weighted_x += particle.x * particle.weight;
            weighted_y += particle.y * particle.weight;
            total_weight += particle.weight;
        }
        
        if (total_weight > 0) {
            estimated_source_position_.first = weighted_x;
            estimated_source_position_.second = weighted_y;
            
            // 计算置信度（基于粒子的聚集程度）
            double variance = 0.0;
            for (const auto& particle : particles_) {
                double dx = particle.x - estimated_source_position_.first;
                double dy = particle.y - estimated_source_position_.second;
                variance += (dx*dx + dy*dy) * particle.weight;
            }
            
            source_confidence_ = 1.0 / (1.0 + std::sqrt(variance));
        }
    }
    
    // 计算梯度方向
    std::pair<double, double> calculate_gradient() {
        if (gas_history_.size() < 5) {
            return std::make_pair(0.0, 0.0);
        }
        
        // 使用最近的检测点计算梯度
        double grad_x = 0.0;
        double grad_y = 0.0;
        size_t n = gas_history_.size();
        
        // 简单的有限差分方法
        for (size_t i = n - 5; i < n - 1; ++i) {
            double dx = gas_history_[i+1].x - gas_history_[i].x;
            double dy = gas_history_[i+1].y - gas_history_[i].y;
            double dc = gas_history_[i+1].concentration - gas_history_[i].concentration;
            
            double dist = std::sqrt(dx*dx + dy*dy);
            if (dist > 0.01) {
                grad_x += dc * dx / (dist * dist);
                grad_y += dc * dy / (dist * dist);
            }
        }
        
        // 归一化
        double grad_mag = std::sqrt(grad_x*grad_x + grad_y*grad_y);
        if (grad_mag > 0.01) {
            grad_x /= grad_mag;
            grad_y /= grad_mag;
        }
        
        return std::make_pair(grad_x, grad_y);
    }
    
    // 生成螺旋搜索路径点
    std::pair<double, double> generate_spiral_point() {
        double x = spiral_center_.first + spiral_radius_ * std::cos(spiral_angle_);
        double y = spiral_center_.second + spiral_radius_ * std::sin(spiral_angle_);
        
        // 更新螺旋参数
        spiral_angle_ += 2.0 * M_PI * spiral_spacing_ / spiral_radius_;
        spiral_radius_ += spiral_spacing_ * spiral_spacing_ / spiral_radius_;
        
        // 限制最大半径
        if (spiral_radius_ > max_spiral_radius_) {
            spiral_radius_ = spiral_spacing_;
            spiral_angle_ = 0.0;
        }
        
        return std::make_pair(x, y);
    }
    
    // 生成Z字形路径点
    std::pair<double, double> generate_zigzag_point(double base_x, double base_y) {
        double perpendicular_angle = zigzag_base_direction_ + M_PI/2;
        
        double offset = zigzag_amplitude_ * std::sin(zigzag_phase_);
        double x = base_x + offset * std::cos(perpendicular_angle);
        double y = base_y + offset * std::sin(perpendicular_angle);
        
        // 更新相位
        zigzag_phase_ += 2.0 * M_PI / zigzag_period_;
        
        return std::make_pair(x, y);
    }
    
    // 主搜索逻辑
    void search_step() {
        if (!has_map_ || is_navigating_) return;
        
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) return;
        
        // 检查导航超时
        if (is_navigating_) {
            rclcpp::Duration nav_duration = this->now() - last_goal_time_;
            if (nav_duration.seconds() > this->get_parameter("navigation_timeout").as_double()) {
                RCLCPP_WARN(this->get_logger(), "导航超时，重新规划");
                is_navigating_ = false;
            }
            
            if (has_reached_goal(current_x, current_y)) {
                RCLCPP_INFO(this->get_logger(), "到达目标点");
                is_navigating_ = false;
            } else {
                return;  // 还在导航中
            }
        }
        
        // 根据状态执行相应策略
        switch (search_state_) {
            case SearchState::SPIRAL_SEARCH: {
                auto [x, y] = generate_spiral_point();
                send_goal(x, y, std::atan2(y - current_y, x - current_x));
                break;
            }
            
            case SearchState::GRADIENT_ASCENT: {
                auto [grad_x, grad_y] = calculate_gradient();
                
                // 如果梯度太小，切换到粒子滤波
                if (std::abs(grad_x) < 0.1 && std::abs(grad_y) < 0.1) {
                    search_state_ = SearchState::PARTICLE_FILTER;
                    RCLCPP_INFO(this->get_logger(), "梯度不明显，切换到粒子滤波");
                } else {
                    double next_x = current_x + gradient_step_size_ * grad_x;
                    double next_y = current_y + gradient_step_size_ * grad_y;
                    send_goal(next_x, next_y, std::atan2(grad_y, grad_x));
                }
                break;
            }
            
            case SearchState::PARTICLE_FILTER: {
                // 如果置信度高，导航到估计位置
                if (source_confidence_ > 0.7) {
                    double dx = estimated_source_position_.first - current_x;
                    double dy = estimated_source_position_.second - current_y;
                    double dist = std::sqrt(dx*dx + dy*dy);
                    
                    if (dist < source_confirm_radius_) {
                        // 开始确认阶段
                        search_state_ = SearchState::SOURCE_CONFIRMATION;
                        source_first_detected_time_ = this->now();
                        RCLCPP_INFO(this->get_logger(), "接近估计源位置，开始确认");
                    } else {
                        send_goal(estimated_source_position_.first, 
                                 estimated_source_position_.second,
                                 std::atan2(dy, dx));
                    }
                } else {
                    // 置信度不够，使用横切风向搜索
                    search_state_ = SearchState::CROSS_WIND_ZIGZAG;
                    zigzag_base_direction_ = last_wind_direction_;
                    RCLCPP_INFO(this->get_logger(), "置信度不足，切换到横切风向搜索");
                }
                break;
            }
            
            case SearchState::CROSS_WIND_ZIGZAG: {
                // 沿着逆风方向前进，同时左右摆动
                double base_x = current_x + gradient_step_size_ * std::cos(last_wind_direction_);
                double base_y = current_y + gradient_step_size_ * std::sin(last_wind_direction_);
                
                auto [x, y] = generate_zigzag_point(base_x, base_y);
                send_goal(x, y, last_wind_direction_);
                
                // 如果粒子聚集度提高，切换回粒子滤波
                if (source_confidence_ > 0.6) {
                    search_state_ = SearchState::PARTICLE_FILTER;
                    RCLCPP_INFO(this->get_logger(), "粒子聚集，切换回粒子滤波");
                }
                break;
            }
            
            case SearchState::REACQUISITION: {
                // 在丢失位置周围螺旋搜索
                double angle = this->now().seconds() * 2.0;  // 时间相关的角度
                double r = reacquisition_radius_ * (1.0 + 0.1 * std::sin(angle * 5.0));
                
                double x = gas_loss_position_.first + r * std::cos(angle);
                double y = gas_loss_position_.second + r * std::sin(angle);
                
                send_goal(x, y, std::atan2(y - current_y, x - current_x));
                
                // 如果重新检测到气体
                if (current_gas_value_ > gas_threshold_) {
                    search_state_ = SearchState::GRADIENT_ASCENT;
                    RCLCPP_INFO(this->get_logger(), "重新获取气体信号");
                }
                break;
            }
            
            case SearchState::SOURCE_CONFIRMATION: {
                // 在估计源位置周围做小范围搜索确认
                rclcpp::Duration confirm_duration = this->now() - source_first_detected_time_;
                
                if (confirm_duration.seconds() > source_confirm_time_) {
                    // 计算这段时间内的平均浓度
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
                    
                    // 如果平均浓度足够高，确认找到源
                    if (avg_concentration > high_gas_threshold_) {
                        search_state_ = SearchState::SOURCE_FOUND;
                        RCLCPP_INFO(this->get_logger(), 
                                   "找到气体源！位置: (%.2f, %.2f), 平均浓度: %.2f",
                                   estimated_source_position_.first,
                                   estimated_source_position_.second,
                                   avg_concentration);
                    } else {
                        // 继续搜索
                        search_state_ = SearchState::PARTICLE_FILTER;
                        RCLCPP_INFO(this->get_logger(), "浓度不够高，继续搜索");
                    }
                } else {
                    // 在源周围做圆形运动
                    double angle = confirm_duration.seconds() * 2.0;
                    double x = estimated_source_position_.first + 
                              source_confirm_radius_ * 0.5 * std::cos(angle);
                    double y = estimated_source_position_.second + 
                              source_confirm_radius_ * 0.5 * std::sin(angle);
                    
                    send_goal(x, y, angle + M_PI/2);
                }
                break;
            }
            
            case SearchState::SOURCE_FOUND: {
                // 停在源位置
                if (!is_navigating_) {
                    send_goal(estimated_source_position_.first,
                             estimated_source_position_.second,
                             current_yaw);
                    RCLCPP_INFO_ONCE(this->get_logger(), 
                                    "任务完成，停在气体源位置: (%.2f, %.2f)",
                                    estimated_source_position_.first,
                                    estimated_source_position_.second);
                }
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
            case SearchState::PARTICLE_FILTER: return "粒子滤波";
            case SearchState::CROSS_WIND_ZIGZAG: return "横切风向";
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
