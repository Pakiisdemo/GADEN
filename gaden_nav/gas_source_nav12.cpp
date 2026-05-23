// gas_source_seeker_gaden.cpp - 专为GADEN仿真环境设计
#include <memory>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <deque>
#include <map>
#include <queue>
#include <set>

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
    SPIRAL_SEARCH = 1,          // 螺旋搜索
    UPWIND_TRACKING = 2,        // 逆风追踪
    CROSSWIND_CAST = 3,         // 横风搜索
    MULTI_POINT_ANALYSIS = 4,   // 多点分析
    VORTEX_ESCAPE = 5,          // 涡流逃逸
    SOURCE_TRIANGULATION = 6,   // 源三角定位
    SOURCE_FOUND = 7
};

// 气体检测记录
struct GasDetection {
    double x, y;
    double concentration;
    double wind_direction;
    double wind_speed;
    double timestamp;
    
    double distance_to(double tx, double ty) const {
        return std::sqrt((x - tx) * (x - tx) + (y - ty) * (y - ty));
    }
};

// 位置记录（用于检测转圈）
struct PositionRecord {
    double x, y;
    double timestamp;
};

// 候选源位置
struct SourceCandidate {
    double x, y;
    double confidence;
    double max_concentration;
    double avg_concentration;
    int detection_count;
    double last_update_time;
};

class GasSourceSeekerGaden : public rclcpp::Node {
public:
    GasSourceSeekerGaden() : Node("gas_source_seeker_v2") {
        // 参数声明 - 专为GADEN优化
        this->declare_parameter("gas_threshold", 0.08);              // 检测阈值
        this->declare_parameter("significant_gas_threshold", 2.0);   // 显著气体阈值
        this->declare_parameter("high_gas_threshold", 5.0);          // 高浓度阈值
        this->declare_parameter("source_confidence_threshold", 0.8); // 源置信度阈值
        this->declare_parameter("spiral_spacing", 0.5);              
        this->declare_parameter("max_spiral_radius", 6.0);           
        this->declare_parameter("robot_frame", "PioneerP3DX_base_link");
        this->declare_parameter("map_frame", "map");
        this->declare_parameter("goal_reached_threshold", 0.3);      
        this->declare_parameter("navigation_timeout", 30.0);         
        this->declare_parameter("upwind_step_size", 0.4);            // 逆风步长
        this->declare_parameter("crosswind_step_size", 0.6);         // 横风步长
        this->declare_parameter("vortex_detection_radius", 1.0);     // 涡流检测半径
        this->declare_parameter("stuck_time_threshold", 45.0);       // 困住时间阈值
        this->declare_parameter("min_wind_speed", 0.1);              // 最小有效风速
        this->declare_parameter("source_search_radius", 1.5);        // 源搜索半径
        this->declare_parameter("triangulation_min_points", 6);      // 三角定位最小点数
        
        // 获取参数
        gas_threshold_ = this->get_parameter("gas_threshold").as_double();
        significant_gas_threshold_ = this->get_parameter("significant_gas_threshold").as_double();
        high_gas_threshold_ = this->get_parameter("high_gas_threshold").as_double();
        source_confidence_threshold_ = this->get_parameter("source_confidence_threshold").as_double();
        spiral_spacing_ = this->get_parameter("spiral_spacing").as_double();
        max_spiral_radius_ = this->get_parameter("max_spiral_radius").as_double();
        robot_frame_ = this->get_parameter("robot_frame").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        goal_reached_threshold_ = this->get_parameter("goal_reached_threshold").as_double();
        navigation_timeout_ = this->get_parameter("navigation_timeout").as_double();
        upwind_step_size_ = this->get_parameter("upwind_step_size").as_double();
        crosswind_step_size_ = this->get_parameter("crosswind_step_size").as_double();
        vortex_detection_radius_ = this->get_parameter("vortex_detection_radius").as_double();
        stuck_time_threshold_ = this->get_parameter("stuck_time_threshold").as_double();
        min_wind_speed_ = this->get_parameter("min_wind_speed").as_double();
        source_search_radius_ = this->get_parameter("source_search_radius").as_double();
        triangulation_min_points_ = this->get_parameter("triangulation_min_points").as_int();
        
        // 初始化状态变量
        search_state_ = SearchState::INITIAL;
        current_gas_value_ = 0.0;
        current_wind_direction_ = 0.0;
        current_wind_speed_ = 0.0;
        has_map_ = false;
        is_navigating_ = false;
        navigation_start_time_ = this->now();
        
        // 螺旋搜索参数
        spiral_angle_ = 0.0;
        spiral_radius_ = spiral_spacing_;
        
        // 状态计数器
        search_attempts_ = 0;
        upwind_steps_ = 0;
        crosswind_steps_ = 0;
        stuck_start_time_ = this->now();
        last_significant_gas_time_ = this->now();
        
        // 最佳检测记录
        max_gas_found_ = 0.0;
        
        // 初始化TF
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
        
        // QoS设置
        auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile();
        auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        
        // 订阅器
        gas_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::GasSensor>(
            "/fake_pid/Sensor_reading", sensor_qos,
            std::bind(&GasSourceSeekerGaden::gas_sensor_callback, this, std::placeholders::_1));
        
        wind_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::Anemometer>(
            "/fake_anemometer/WindSensor_reading", sensor_qos,
            std::bind(&GasSourceSeekerGaden::wind_sensor_callback, this, std::placeholders::_1));
        
        map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            "/PioneerP3DX/map", map_qos,
            std::bind(&GasSourceSeekerGaden::map_callback, this, std::placeholders::_1));
        
        // 发布器
        goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/PioneerP3DX/goal_pose", 10);
        
        // 定时器 - 降低频率确保导航完成
        timer_ = this->create_wall_timer(
            1000ms, std::bind(&GasSourceSeekerGaden::search_step, this));
        
        RCLCPP_INFO(this->get_logger(), "GADEN气体源搜寻节点已初始化");
        RCLCPP_INFO(this->get_logger(), "气体阈值: %.3f, 高浓度阈值: %.2f", 
                   gas_threshold_, high_gas_threshold_);
    }

private:
    // TF和通信
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    rclcpp::Subscription<olfaction_msgs::msg::GasSensor>::SharedPtr gas_sensor_sub_;
    rclcpp::Subscription<olfaction_msgs::msg::Anemometer>::SharedPtr wind_sensor_sub_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goal_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    
    // 参数
    double gas_threshold_, significant_gas_threshold_, high_gas_threshold_;
    double source_confidence_threshold_;
    double spiral_spacing_, max_spiral_radius_;
    std::string robot_frame_, map_frame_;
    double goal_reached_threshold_, navigation_timeout_;
    double upwind_step_size_, crosswind_step_size_;
    double vortex_detection_radius_, stuck_time_threshold_;
    double min_wind_speed_, source_search_radius_;
    int triangulation_min_points_;
    
    // 状态变量
    SearchState search_state_;
    double current_gas_value_, current_wind_direction_, current_wind_speed_;
    bool has_map_, is_navigating_;
    nav_msgs::msg::OccupancyGrid::SharedPtr map_data_;
    geometry_msgs::msg::Point last_goal_position_;
    rclcpp::Time navigation_start_time_;
    
    // 搜索参数
    double spiral_angle_, spiral_radius_;
    std::pair<double, double> spiral_center_;
    int search_attempts_, upwind_steps_, crosswind_steps_;
    rclcpp::Time stuck_start_time_, last_significant_gas_time_;
    double max_gas_found_;
    std::pair<double, double> best_gas_position_;
    
    // 数据存储
    std::deque<GasDetection> gas_history_;
    std::deque<PositionRecord> position_history_;
    std::vector<SourceCandidate> source_candidates_;
    
    // 获取机器人位置
    bool get_robot_position(double& x, double& y, double& yaw) {
        try {
            auto transform = tf_buffer_->lookupTransform(
                map_frame_, robot_frame_, tf2::TimePointZero, tf2::durationFromSec(1.0));
            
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
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000, 
                                 "无法获取机器人位置: %s", ex.what());
            return false;
        }
    }
    
    // 检查位置是否有效
    bool is_position_valid(double x, double y) {
        if (!has_map_) return true;
        
        // 边界检查
        if (x < -12.0 || x > 12.0 || y < -12.0 || y > 12.0) {
            return false;
        }
        
        // 地图检查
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
        
        return map_data_->data[index] < 50;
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
        navigation_start_time_ = this->now();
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
    
    // 检测是否在转圈（涡流检测）
    bool is_in_vortex(double current_x, double current_y) {
        if (position_history_.size() < 8) return false;
        
        // 检查最近的位置是否在小范围内重复
        std::vector<PositionRecord> recent_positions;
        double recent_time_threshold = this->now().seconds() - 20.0;
        
        for (const auto& pos : position_history_) {
            if (pos.timestamp > recent_time_threshold) {
                recent_positions.push_back(pos);
            }
        }
        
        if (recent_positions.size() < 6) return false;
        
        // 计算最近位置的方差
        double sum_x = 0, sum_y = 0;
        for (const auto& pos : recent_positions) {
            sum_x += pos.x;
            sum_y += pos.y;
        }
        double avg_x = sum_x / recent_positions.size();
        double avg_y = sum_y / recent_positions.size();
        
        double variance = 0.0;
        for (const auto& pos : recent_positions) {
            variance += (pos.x - avg_x) * (pos.x - avg_x) + (pos.y - avg_y) * (pos.y - avg_y);
        }
        variance /= recent_positions.size();
        
        // 如果方差很小且距离当前位置很近，认为在转圈
        return variance < vortex_detection_radius_ * vortex_detection_radius_ && 
               std::sqrt((current_x - avg_x) * (current_x - avg_x) + (current_y - avg_y) * (current_y - avg_y)) < vortex_detection_radius_;
    }
    
    // 更新源候选位置
    void update_source_candidates(double x, double y, double concentration) {
        bool found_existing = false;
        
        // 更新现有候选或创建新候选
        for (auto& candidate : source_candidates_) {
            double dist = std::sqrt((candidate.x - x) * (candidate.x - x) + (candidate.y - y) * (candidate.y - y));
            if (dist < source_search_radius_) {
                // 更新现有候选
                candidate.max_concentration = std::max(candidate.max_concentration, concentration);
                candidate.avg_concentration = (candidate.avg_concentration * candidate.detection_count + concentration) / (candidate.detection_count + 1);
                candidate.detection_count++;
                candidate.last_update_time = this->now().seconds();
                
                // 更新位置为加权平均
                double weight = concentration;
                candidate.x = (candidate.x * candidate.detection_count + x * weight) / (candidate.detection_count + weight);
                candidate.y = (candidate.y * candidate.detection_count + y * weight) / (candidate.detection_count + weight);
                
                // 更新置信度
                candidate.confidence = std::min(1.0, candidate.detection_count * candidate.avg_concentration / 100.0);
                
                found_existing = true;
                break;
            }
        }
        
        if (!found_existing && concentration > significant_gas_threshold_) {
            // 创建新候选
            SourceCandidate new_candidate;
            new_candidate.x = x;
            new_candidate.y = y;
            new_candidate.max_concentration = concentration;
            new_candidate.avg_concentration = concentration;
            new_candidate.detection_count = 1;
            new_candidate.confidence = 0.1;
            new_candidate.last_update_time = this->now().seconds();
            source_candidates_.push_back(new_candidate);
        }
        
        // 移除过时的候选
        source_candidates_.erase(std::remove_if(source_candidates_.begin(), source_candidates_.end(),
            [this](const SourceCandidate& c) { return this->now().seconds() - c.last_update_time > 60.0; }),
            source_candidates_.end());
    }
    
    // 获取最佳源候选
    SourceCandidate get_best_source_candidate() {
        if (source_candidates_.empty()) {
            SourceCandidate empty;
            empty.confidence = 0.0;
            return empty;
        }
        
        // 按置信度排序
        auto best = std::max_element(source_candidates_.begin(), source_candidates_.end(),
            [](const SourceCandidate& a, const SourceCandidate& b) {
                return a.confidence < b.confidence;
            });
        
        return *best;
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
            detection.wind_direction = current_wind_direction_;
            detection.wind_speed = current_wind_speed_;
            detection.timestamp = this->now().seconds();
            
            gas_history_.push_back(detection);
            if (gas_history_.size() > 50) {  // 保持较大的历史记录
                gas_history_.pop_front();
            }
            
            // 记录位置历史
            PositionRecord pos_record;
            pos_record.x = x;
            pos_record.y = y;
            pos_record.timestamp = this->now().seconds();
            position_history_.push_back(pos_record);
            if (position_history_.size() > 30) {
                position_history_.pop_front();
            }
            
            // 更新最高浓度记录
            if (gas_value > max_gas_found_) {
                max_gas_found_ = gas_value;
                best_gas_position_ = std::make_pair(x, y);
                RCLCPP_INFO(this->get_logger(), "发现更高浓度: %.3f at (%.2f, %.2f)", 
                           gas_value, x, y);
            }
            
            // 更新源候选
            if (gas_value > gas_threshold_) {
                update_source_candidates(x, y, gas_value);
                last_significant_gas_time_ = this->now();
            }
            
            // 状态转换逻辑
            handle_state_transitions(gas_value, x, y);
        }
    }
    
    // 处理状态转换
    void handle_state_transitions(double gas_value, double current_x, double current_y) {
        // 检测涡流情况
        if (is_in_vortex(current_x, current_y)) {
            if (search_state_ != SearchState::VORTEX_ESCAPE) {
                search_state_ = SearchState::VORTEX_ESCAPE;
                RCLCPP_WARN(this->get_logger(), "检测到涡流，启动逃逸模式");
            }
            return;
        }
        
        // 检查是否找到高置信度源
        auto best_candidate = get_best_source_candidate();
        if (best_candidate.confidence > source_confidence_threshold_) {
            if (search_state_ != SearchState::SOURCE_TRIANGULATION) {
                search_state_ = SearchState::SOURCE_TRIANGULATION;
                RCLCPP_INFO(this->get_logger(), "发现高置信度源候选，开始三角定位验证");
            }
            return;
        }
        
        // 基本状态转换
        if (gas_value > significant_gas_threshold_) {
            if (current_wind_speed_ > min_wind_speed_) {
                if (search_state_ == SearchState::SPIRAL_SEARCH || search_state_ == SearchState::INITIAL) {
                    search_state_ = SearchState::UPWIND_TRACKING;
                    upwind_steps_ = 0;
                    RCLCPP_INFO(this->get_logger(), "检测到显著气体，开始逆风追踪");
                }
            } else {
                // 风速太小，使用多点分析
                if (search_state_ == SearchState::SPIRAL_SEARCH || search_state_ == SearchState::INITIAL) {
                    search_state_ = SearchState::MULTI_POINT_ANALYSIS;
                    RCLCPP_INFO(this->get_logger(), "风速较小，转入多点分析模式");
                }
            }
        }
        
        // 长时间没有检测到气体，回到螺旋搜索
        if (this->now().seconds() - last_significant_gas_time_.seconds() > 30.0) {
            if (search_state_ != SearchState::SPIRAL_SEARCH) {
                search_state_ = SearchState::SPIRAL_SEARCH;
                RCLCPP_INFO(this->get_logger(), "长时间无气体检测，回到螺旋搜索");
            }
        }
    }
    
    // 风传感器回调
    void wind_sensor_callback(const olfaction_msgs::msg::Anemometer::SharedPtr msg) {
        current_wind_speed_ = msg->wind_speed;
        current_wind_direction_ = msg->wind_direction;
    }
    
    // 地图回调
    void map_callback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        map_data_ = msg;
        has_map_ = true;
        RCLCPP_INFO_ONCE(this->get_logger(), "地图数据接收完成");
    }
    
    // 生成螺旋搜索点
    std::pair<double, double> generate_spiral_point() {
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            return std::make_pair(0.0, 0.0);
        }
        
        if (spiral_center_.first == 0.0 && spiral_center_.second == 0.0) {
            spiral_center_ = std::make_pair(current_x, current_y);
        }
        
        double x = spiral_center_.first + spiral_radius_ * std::cos(spiral_angle_);
        double y = spiral_center_.second + spiral_radius_ * std::sin(spiral_angle_);
        
        // 检查有效性
        int attempts = 0;
        while (!is_position_valid(x, y) && attempts < 8) {
            spiral_angle_ += M_PI/4;
            x = spiral_center_.first + spiral_radius_ * std::cos(spiral_angle_);
            y = spiral_center_.second + spiral_radius_ * std::sin(spiral_angle_);
            attempts++;
        }
        
        // 更新螺旋参数
        spiral_angle_ += M_PI/3;
        if (spiral_angle_ >= 6*M_PI) {  // 三圈后增加半径
            spiral_radius_ += spiral_spacing_;
            spiral_angle_ = 0.0;
        }
        
        if (spiral_radius_ > max_spiral_radius_) {
            spiral_radius_ = spiral_spacing_;
            spiral_center_ = std::make_pair(current_x, current_y);
        }
        
        return std::make_pair(x, y);
    }
    
    // 生成逆风追踪点
    std::pair<double, double> generate_upwind_point() {
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            return std::make_pair(0.0, 0.0);
        }
        
        // 逆风方向
        double upwind_direction = current_wind_direction_ + M_PI;
        
        double x = current_x + upwind_step_size_ * std::cos(upwind_direction);
        double y = current_y + upwind_step_size_ * std::sin(upwind_direction);
        
        return std::make_pair(x, y);
    }
    
    // 生成横风搜索点
    std::pair<double, double> generate_crosswind_point() {
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            return std::make_pair(0.0, 0.0);
        }
        
        // 横风方向（垂直于风向）
        double crosswind_direction = current_wind_direction_ + M_PI/2;
        if (crosswind_steps_ % 2 == 1) {
            crosswind_direction += M_PI;  // 交替方向
        }
        
        double x = current_x + crosswind_step_size_ * std::cos(crosswind_direction);
        double y = current_y + crosswind_step_size_ * std::sin(crosswind_direction);
        
        return std::make_pair(x, y);
    }
    
    // 生成多点分析搜索点
    std::pair<double, double> generate_multipoint_analysis_point() {
        if (!source_candidates_.empty()) {
            auto best_candidate = get_best_source_candidate();
            
            // 围绕最佳候选点进行精确搜索
            double angle = search_attempts_ * M_PI / 4;
            double radius = 0.3 + (search_attempts_ % 3) * 0.2;
            
            double x = best_candidate.x + radius * std::cos(angle);
            double y = best_candidate.y + radius * std::sin(angle);
            
            return std::make_pair(x, y);
        }
        
        // 如果没有候选点，进行网格搜索
        return generate_spiral_point();
    }
    
    // 生成涡流逃逸点
    std::pair<double, double> generate_vortex_escape_point() {
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            return std::make_pair(0.0, 0.0);
        }
        
        // 大步长跳出涡流区域
        double escape_angle = search_attempts_ * M_PI / 3;
        double escape_distance = 2.0;  // 大步长
        
        double x = current_x + escape_distance * std::cos(escape_angle);
        double y = current_y + escape_distance * std::sin(escape_angle);
        
        return std::make_pair(x, y);
    }
    
    // 生成三角定位验证点
    std::pair<double, double> generate_triangulation_point() {
        auto best_candidate = get_best_source_candidate();
        
        // 围绕候选源进行细致验证
        double angle = search_attempts_ * M_PI / 6;
        double radius = 0.15 + (search_attempts_ % 4) * 0.1;  // 很小的半径
        
        double x = best_candidate.x + radius * std::cos(angle);
        double y = best_candidate.y + radius * std::sin(angle);
        
        return std::make_pair(x, y);
    }
    
    // 主搜索步骤
    void search_step() {
        if (!has_map_) {
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "等待地图数据...");
            return;
        }
        
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "等待机器人位置数据...");
            return;
        }
        
        // 初始化
        if (search_state_ == SearchState::INITIAL) {
            spiral_center_ = std::make_pair(current_x, current_y);
            search_state_ = SearchState::SPIRAL_SEARCH;
            RCLCPP_INFO(this->get_logger(), "开始螺旋搜索，中心: (%.2f, %.2f)", current_x, current_y);
        }
        
        // 检查导航状态 - 关键：必须等到达目标才继续
        if (is_navigating_) {
            if (has_reached_goal(current_x, current_y)) {
                RCLCPP_INFO(this->get_logger(), "到达目标点");
                is_navigating_ = false;
            } else {
                // 检查导航超时
                rclcpp::Duration nav_duration = this->now() - navigation_start_time_;
                if (nav_duration.seconds() > navigation_timeout_) {
                    RCLCPP_WARN(this->get_logger(), "导航超时，重新规划");
                    is_navigating_ = false;
                } else {
                    // 仍在导航中，等待
                    return;
                }
            }
        }
        
        search_attempts_++;
        
        // 状态机执行
        std::pair<double, double> next_point;
        bool goal_sent = false;
        
        switch (search_state_) {
            case SearchState::SPIRAL_SEARCH: {
                next_point = generate_spiral_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                break;
            }
            
            case SearchState::UPWIND_TRACKING: {
                next_point = generate_upwind_point();
                goal_sent = send_goal(next_point.first, next_point.second, current_wind_direction_ + M_PI);
                upwind_steps_++;
                
                // 逆风追踪一定步数后转为横风搜索
                if (upwind_steps_ > 8) {
                    search_state_ = SearchState::CROSSWIND_CAST;
                    crosswind_steps_ = 0;
                    RCLCPP_INFO(this->get_logger(), "逆风追踪完成，转入横风搜索");
                }
                break;
            }
            
            case SearchState::CROSSWIND_CAST: {
                next_point = generate_crosswind_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    current_wind_direction_ + M_PI/2);
                crosswind_steps_++;
                
                // 横风搜索后回到逆风或螺旋搜索
                if (crosswind_steps_ > 6) {
                    if (current_gas_value_ > gas_threshold_) {
                        search_state_ = SearchState::UPWIND_TRACKING;
                        upwind_steps_ = 0;
                    } else {
                        search_state_ = SearchState::SPIRAL_SEARCH;
                    }
                }
                break;
            }
            
            case SearchState::MULTI_POINT_ANALYSIS: {
                next_point = generate_multipoint_analysis_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                
                // 多点分析一定时间后回到螺旋搜索
                if (search_attempts_ % 15 == 0) {
                    search_state_ = SearchState::SPIRAL_SEARCH;
                }
                break;
            }
            
            case SearchState::VORTEX_ESCAPE: {
                next_point = generate_vortex_escape_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                
                // 逃逸几步后回到正常搜索
                if (search_attempts_ % 3 == 0) {
                    search_state_ = SearchState::SPIRAL_SEARCH;
                    RCLCPP_INFO(this->get_logger(), "涡流逃逸完成，回到螺旋搜索");
                }
                break;
            }
            
            case SearchState::SOURCE_TRIANGULATION: {
                next_point = generate_triangulation_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                
                // 检查是否确认找到源
                auto best_candidate = get_best_source_candidate();
                if (best_candidate.confidence > 0.9 && best_candidate.detection_count > triangulation_min_points_) {
                    search_state_ = SearchState::SOURCE_FOUND;
                    RCLCPP_INFO(this->get_logger(), 
                               "源定位确认！位置: (%.2f, %.2f), 置信度: %.2f, 最高浓度: %.3f",
                               best_candidate.x, best_candidate.y, best_candidate.confidence, 
                               best_candidate.max_concentration);
                }
                break;
            }
            
            case SearchState::SOURCE_FOUND: {
                auto best_candidate = get_best_source_candidate();
                RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 10000,
                                    "任务完成！找到气体源位置: (%.2f, %.2f), 最高浓度: %.3f", 
                                    best_candidate.x, best_candidate.y, best_candidate.max_concentration);
                return;
            }
            
            default:
                break;
        }
        
        if (!goal_sent) {
            RCLCPP_WARN(this->get_logger(), "目标发送失败，尝试调整策略");
            search_state_ = SearchState::SPIRAL_SEARCH;
        }
    }
    
    // 获取状态名称
    std::string get_state_name() const {
        switch (search_state_) {
            case SearchState::INITIAL: return "初始";
            case SearchState::SPIRAL_SEARCH: return "螺旋搜索";
            case SearchState::UPWIND_TRACKING: return "逆风追踪";
            case SearchState::CROSSWIND_CAST: return "横风搜索";
            case SearchState::MULTI_POINT_ANALYSIS: return "多点分析";
            case SearchState::VORTEX_ESCAPE: return "涡流逃逸";
            case SearchState::SOURCE_TRIANGULATION: return "源三角定位";
            case SearchState::SOURCE_FOUND: return "找到源";
            default: return "未知";
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<GasSourceSeekerGaden>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
