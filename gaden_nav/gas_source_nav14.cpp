// improved_gas_source_seeker_gaden_v3.cpp - 解决边界困住问题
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
    HIGH_CONCENTRATION_TRACK = 2, // 高浓度追踪
    POLAR_SEARCH = 3,           // 极坐标搜索
    SOURCE_CONFIRMATION = 4,    // 源确认
    STUCK_ESCAPE = 5,           // 困住逃逸
    PLUME_REACQUISITION = 6,    // 羽流重获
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

// 位置记录
struct PositionRecord {
    double x, y;
    double timestamp;
    
    double distance_to(double tx, double ty) const {
        return std::sqrt((x - tx) * (x - tx) + (y - ty) * (y - ty));
    }
};

// 高浓度热点
struct ConcentrationHotspot {
    double x, y;
    double max_concentration;
    double avg_concentration;
    int detection_count;
    double last_detection_time;
    double confidence_score;
    bool visited;
    bool is_boundary_hotspot;  // 是否是边界热点
    
    void update(double new_x, double new_y, double concentration, double timestamp) {
        // 加权位置更新
        double weight = concentration;
        x = (x * detection_count + new_x * weight) / (detection_count + weight);
        y = (y * detection_count + new_y * weight) / (detection_count + weight);
        
        max_concentration = std::max(max_concentration, concentration);
        avg_concentration = (avg_concentration * detection_count + concentration) / (detection_count + 1);
        detection_count++;
        last_detection_time = timestamp;
        
        // 计算置信度
        confidence_score = max_concentration * 0.5 + 
                          std::min(15.0, static_cast<double>(detection_count)) * 0.3 + 
                          std::max(0.0, 1.0 - (timestamp - last_detection_time) / 60.0) * 0.2;
    }
};

class ImprovedGasSourceSeekerV3 : public rclcpp::Node {
public:
    ImprovedGasSourceSeekerV3() : Node("improved_gas_source_seeker_v3") {
        // 参数声明 - 针对边界问题优化
        this->declare_parameter("gas_threshold", 0.12);              // 降低检测阈值
        this->declare_parameter("high_gas_threshold", 1.5);          // 降低高浓度阈值
        this->declare_parameter("source_threshold_factor", 0.7);     // 相对源阈值因子
        this->declare_parameter("spiral_spacing", 0.8);              
        this->declare_parameter("max_spiral_radius", 7.0);           
        this->declare_parameter("robot_frame", "PioneerP3DX_base_link");
        this->declare_parameter("map_frame", "map");
        this->declare_parameter("goal_reached_threshold", 0.25);     // 减小到达阈值
        this->declare_parameter("navigation_timeout", 20.0);         
        this->declare_parameter("hotspot_merge_distance", 0.8);      
        this->declare_parameter("polar_search_radius", 0.6);         // 极坐标搜索半径
        this->declare_parameter("source_confirmation_time", 4.0);    // 减少确认时间
        this->declare_parameter("min_confirmation_readings", 6);     // 减少确认读数
        this->declare_parameter("stuck_detection_radius", 0.4);      // 困住检测半径
        this->declare_parameter("stuck_time_threshold", 15.0);       // 困住时间阈值
        this->declare_parameter("boundary_margin", 1.0);             // 边界余量
        this->declare_parameter("max_search_time", 240.0);           // 最大搜索时间
        
        // 获取参数
        gas_threshold_ = this->get_parameter("gas_threshold").as_double();
        high_gas_threshold_ = this->get_parameter("high_gas_threshold").as_double();
        source_threshold_factor_ = this->get_parameter("source_threshold_factor").as_double();
        spiral_spacing_ = this->get_parameter("spiral_spacing").as_double();
        max_spiral_radius_ = this->get_parameter("max_spiral_radius").as_double();
        robot_frame_ = this->get_parameter("robot_frame").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        goal_reached_threshold_ = this->get_parameter("goal_reached_threshold").as_double();
        navigation_timeout_ = this->get_parameter("navigation_timeout").as_double();
        hotspot_merge_distance_ = this->get_parameter("hotspot_merge_distance").as_double();
        polar_search_radius_ = this->get_parameter("polar_search_radius").as_double();
        source_confirmation_time_ = this->get_parameter("source_confirmation_time").as_double();
        min_confirmation_readings_ = this->get_parameter("min_confirmation_readings").as_int();
        stuck_detection_radius_ = this->get_parameter("stuck_detection_radius").as_double();
        stuck_time_threshold_ = this->get_parameter("stuck_time_threshold").as_double();
        boundary_margin_ = this->get_parameter("boundary_margin").as_double();
        max_search_time_ = this->get_parameter("max_search_time").as_double();
        
        // 初始化状态变量
        search_state_ = SearchState::INITIAL;
        current_gas_value_ = 0.0;
        current_wind_direction_ = 0.0;
        current_wind_speed_ = 0.0;
        has_map_ = false;
        is_navigating_ = false;
        navigation_start_time_ = this->now();
        search_start_time_ = this->now();
        
        // 螺旋搜索参数
        spiral_angle_ = 0.0;
        spiral_radius_ = spiral_spacing_;
        
        // 困住检测
        stuck_start_time_ = this->now();
        is_stuck_ = false;
        
        // 统计信息
        max_gas_found_ = 0.0;
        total_search_steps_ = 0;
        confirmation_readings_ = 0;
        confirmation_start_time_ = this->now();
        last_high_gas_time_ = this->now();
        current_hotspot_index_ = -1;
        polar_search_step_ = 0;
        dynamic_source_threshold_ = 2.0;  // 动态源阈值
        
        // 初始化TF
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
        
        // QoS设置
        auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile();
        auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        
        // 订阅器
        gas_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::GasSensor>(
            "/fake_pid/Sensor_reading", sensor_qos,
            std::bind(&ImprovedGasSourceSeekerV3::gas_sensor_callback, this, std::placeholders::_1));
        
        wind_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::Anemometer>(
            "/fake_anemometer/WindSensor_reading", sensor_qos,
            std::bind(&ImprovedGasSourceSeekerV3::wind_sensor_callback, this, std::placeholders::_1));
        
        map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            "/PioneerP3DX/map", map_qos,
            std::bind(&ImprovedGasSourceSeekerV3::map_callback, this, std::placeholders::_1));
        
        // 发布器
        goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/PioneerP3DX/goal_pose", 10);
        
        // 定时器
        timer_ = this->create_wall_timer(
            1000ms, std::bind(&ImprovedGasSourceSeekerV3::search_step, this));
        
        RCLCPP_INFO(this->get_logger(), "🚀 改进的GADEN气体源搜寻节点V3已初始化");
        RCLCPP_INFO(this->get_logger(), "参数设置 - 气体阈值: %.3f, 高浓度阈值: %.2f, 源阈值因子: %.2f", 
                   gas_threshold_, high_gas_threshold_, source_threshold_factor_);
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
    double gas_threshold_, high_gas_threshold_, source_threshold_factor_;
    double spiral_spacing_, max_spiral_radius_;
    std::string robot_frame_, map_frame_;
    double goal_reached_threshold_, navigation_timeout_;
    double hotspot_merge_distance_, polar_search_radius_;
    double source_confirmation_time_, max_search_time_;
    double stuck_detection_radius_, stuck_time_threshold_, boundary_margin_;
    int min_confirmation_readings_;
    
    // 状态变量
    SearchState search_state_;
    double current_gas_value_, current_wind_direction_, current_wind_speed_;
    bool has_map_, is_navigating_;
    nav_msgs::msg::OccupancyGrid::SharedPtr map_data_;
    geometry_msgs::msg::Point last_goal_position_;
    rclcpp::Time navigation_start_time_, search_start_time_;
    
    // 搜索参数
    double spiral_angle_, spiral_radius_;
    std::pair<double, double> spiral_center_;
    double max_gas_found_, dynamic_source_threshold_;
    std::pair<double, double> best_gas_position_;
    int total_search_steps_;
    
    // 困住检测
    rclcpp::Time stuck_start_time_;
    bool is_stuck_;
    
    // 高浓度热点管理
    std::vector<ConcentrationHotspot> hotspots_;
    int current_hotspot_index_;
    int polar_search_step_;
    
    // 源确认
    int confirmation_readings_;
    rclcpp::Time confirmation_start_time_, last_high_gas_time_;
    std::deque<double> recent_concentrations_;
    
    // 数据存储
    std::deque<GasDetection> gas_history_;
    std::deque<PositionRecord> position_history_;
    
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
    
    // 检查是否接近边界
    bool is_near_boundary(double x, double y) {
        return (x < -10.0 + boundary_margin_ || x > 10.0 - boundary_margin_ || 
                y < -10.0 + boundary_margin_ || y > 10.0 - boundary_margin_);
    }
    
    // 改进的位置有效性检查
    bool is_position_valid(double x, double y) {
        if (!has_map_) return true;
        
        // 更严格的边界检查
        if (x < -9.5 || x > 9.5 || y < -9.5 || y > 9.5) {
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
    
    // 生成远离边界的安全点
    std::pair<double, double> generate_safe_point(double center_x, double center_y, double radius) {
        for (int attempts = 0; attempts < 20; attempts++) {
            double angle = (attempts * M_PI / 10.0) + (total_search_steps_ * 0.1);
            double r = radius * (0.5 + 0.5 * static_cast<double>(attempts) / 20.0);
            
            double x = center_x + r * std::cos(angle);
            double y = center_y + r * std::sin(angle);
            
            // 确保不接近边界
            if (is_position_valid(x, y) && !is_near_boundary(x, y)) {
                return std::make_pair(x, y);
            }
        }
        
        // 如果找不到安全点，返回房间中心
        return std::make_pair(0.0, 0.0);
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
        
        RCLCPP_INFO(this->get_logger(), "[%s] 📍 导航目标: (%.2f, %.2f), 气体: %.3f", 
                    get_state_name().c_str(), x, y, current_gas_value_);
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
    
    // 检测是否困住
    bool detect_stuck(double current_x, double current_y) {
        // 记录当前位置
        PositionRecord current_pos;
        current_pos.x = current_x;
        current_pos.y = current_y;
        current_pos.timestamp = this->now().seconds();
        
        position_history_.push_back(current_pos);
        if (position_history_.size() > 20) {
            position_history_.pop_front();
        }
        
        // 检查最近的位置记录
        if (position_history_.size() < 10) {
            return false;
        }
        
        // 计算最近位置的方差
        double sum_x = 0, sum_y = 0;
        for (const auto& pos : position_history_) {
            sum_x += pos.x;
            sum_y += pos.y;
        }
        double avg_x = sum_x / position_history_.size();
        double avg_y = sum_y / position_history_.size();
        
        double max_distance = 0.0;
        for (const auto& pos : position_history_) {
            double dist = pos.distance_to(avg_x, avg_y);
            max_distance = std::max(max_distance, dist);
        }
        
        // 如果最大距离小于阈值，认为困住
        bool currently_stuck = max_distance < stuck_detection_radius_;
        
        if (currently_stuck && !is_stuck_) {
            stuck_start_time_ = this->now();
            is_stuck_ = true;
            RCLCPP_WARN(this->get_logger(), "🔄 检测到机器人可能困住，开始监控");
        } else if (!currently_stuck) {
            is_stuck_ = false;
        }
        
        // 检查困住时间
        if (is_stuck_) {
            double stuck_duration = this->now().seconds() - stuck_start_time_.seconds();
            if (stuck_duration > stuck_time_threshold_) {
                RCLCPP_WARN(this->get_logger(), "⚠️ 机器人困住超时 %.1fs，需要逃逸", stuck_duration);
                return true;
            }
        }
        
        return false;
    }
    
    // 更新或创建热点
    void update_hotspots(double x, double y, double concentration, double timestamp) {
        if (concentration < high_gas_threshold_) return;
        
        // 检查是否是边界热点
        bool is_boundary = is_near_boundary(x, y);
        
        // 查找附近的热点
        int nearest_hotspot = -1;
        double min_distance = hotspot_merge_distance_;
        
        for (int i = 0; i < static_cast<int>(hotspots_.size()); i++) {
            double dist = std::sqrt((hotspots_[i].x - x) * (hotspots_[i].x - x) + 
                                   (hotspots_[i].y - y) * (hotspots_[i].y - y));
            if (dist < min_distance) {
                min_distance = dist;
                nearest_hotspot = i;
            }
        }
        
        if (nearest_hotspot >= 0) {
            // 更新现有热点
            hotspots_[nearest_hotspot].update(x, y, concentration, timestamp);
            hotspots_[nearest_hotspot].is_boundary_hotspot = is_boundary;
        } else {
            // 创建新热点（边界热点置信度降低）
            ConcentrationHotspot new_hotspot;
            new_hotspot.x = x;
            new_hotspot.y = y;
            new_hotspot.max_concentration = concentration;
            new_hotspot.avg_concentration = concentration;
            new_hotspot.detection_count = 1;
            new_hotspot.last_detection_time = timestamp;
            new_hotspot.confidence_score = concentration * 0.5;
            new_hotspot.visited = false;
            new_hotspot.is_boundary_hotspot = is_boundary;
            
            hotspots_.push_back(new_hotspot);
            RCLCPP_INFO(this->get_logger(), "🎯 新热点 %zu: (%.2f, %.2f), 浓度: %.3f %s", 
                       hotspots_.size()-1, x, y, concentration, 
                       is_boundary ? "[边界]" : "[内部]");
        }
        
        // 移除过时的热点
        hotspots_.erase(std::remove_if(hotspots_.begin(), hotspots_.end(),
            [timestamp](const ConcentrationHotspot& h) { 
                return timestamp - h.last_detection_time > 60.0; 
            }), hotspots_.end());
    }
    
    // 获取最佳未访问热点（优先选择非边界热点）
    int get_best_unvisited_hotspot() {
        int best_index = -1;
        double best_score = 0.0;
        
        // 首先寻找非边界热点
        for (int i = 0; i < static_cast<int>(hotspots_.size()); i++) {
            if (!hotspots_[i].visited && !hotspots_[i].is_boundary_hotspot && 
                hotspots_[i].confidence_score > best_score) {
                best_score = hotspots_[i].confidence_score;
                best_index = i;
            }
        }
        
        // 如果没有非边界热点，再考虑边界热点
        if (best_index == -1) {
            for (int i = 0; i < static_cast<int>(hotspots_.size()); i++) {
                if (!hotspots_[i].visited && hotspots_[i].confidence_score > best_score) {
                    best_score = hotspots_[i].confidence_score;
                    best_index = i;
                }
            }
        }
        
        return best_index;
    }
    
    // 气体传感器回调
    void gas_sensor_callback(const olfaction_msgs::msg::GasSensor::SharedPtr msg) {
        double gas_value = msg->raw_units == olfaction_msgs::msg::GasSensor::UNITS_PPM ? 
                          msg->raw : msg->raw * msg->calib_a + msg->calib_b;
        
        current_gas_value_ = gas_value;
        double timestamp = this->now().seconds();
        
        // 记录检测历史
        double x, y, yaw;
        if (get_robot_position(x, y, yaw)) {
            GasDetection detection;
            detection.x = x;
            detection.y = y;
            detection.concentration = gas_value;
            detection.wind_direction = current_wind_direction_;
            detection.wind_speed = current_wind_speed_;
            detection.timestamp = timestamp;
            
            gas_history_.push_back(detection);
            if (gas_history_.size() > 100) {
                gas_history_.pop_front();
            }
            
            // 更新最高浓度记录和动态阈值
            if (gas_value > max_gas_found_) {
                max_gas_found_ = gas_value;
                best_gas_position_ = std::make_pair(x, y);
                // 动态调整源阈值
                dynamic_source_threshold_ = max_gas_found_ * source_threshold_factor_;
                RCLCPP_INFO(this->get_logger(), "🏆 新记录! 浓度: %.3f at (%.2f, %.2f), 动态源阈值: %.3f", 
                           gas_value, x, y, dynamic_source_threshold_);
            }
            
            // 更新热点
            update_hotspots(x, y, gas_value, timestamp);
            
            // 高浓度检测
            if (gas_value > high_gas_threshold_) {
                last_high_gas_time_ = this->now();
            }
            
            // 源确认期间记录数据
            if (search_state_ == SearchState::SOURCE_CONFIRMATION) {
                recent_concentrations_.push_back(gas_value);
                if (recent_concentrations_.size() > 15) {
                    recent_concentrations_.pop_front();
                }
                
                if (gas_value > dynamic_source_threshold_) {
                    confirmation_readings_++;
                }
            }
            
            // 状态转换逻辑
            handle_state_transitions(gas_value, x, y, timestamp);
        }
    }
    
    // 处理状态转换
    void handle_state_transitions(double gas_value, double current_x, double current_y, double timestamp) {
        // 检查搜索时间限制
        if (timestamp - search_start_time_.seconds() > max_search_time_) {
            RCLCPP_WARN(this->get_logger(), "⏰ 达到最大搜索时间，停止搜索");
            return;
        }
        
        // 困住检测 - 优先级最高
        if (detect_stuck(current_x, current_y)) {
            if (search_state_ != SearchState::STUCK_ESCAPE) {
                search_state_ = SearchState::STUCK_ESCAPE;
                RCLCPP_WARN(this->get_logger(), "🚨 机器人困住，启动逃逸模式");
                return;
            }
        }
        
        // 源确认状态的处理
        if (search_state_ == SearchState::SOURCE_CONFIRMATION) {
            double confirm_duration = this->now().seconds() - confirmation_start_time_.seconds();
            if (confirm_duration > source_confirmation_time_) {
                // 检查确认结果
                if (confirmation_readings_ >= min_confirmation_readings_ && 
                    !recent_concentrations_.empty()) {
                    
                    double avg_concentration = 0.0;
                    for (double c : recent_concentrations_) {
                        avg_concentration += c;
                    }
                    avg_concentration /= recent_concentrations_.size();
                    
                    if (avg_concentration > dynamic_source_threshold_) {
                        search_state_ = SearchState::SOURCE_FOUND;
                        RCLCPP_INFO(this->get_logger(), 
                                   "🎉 找到气体源！位置: (%.2f, %.2f), 平均浓度: %.3f, 确认读数: %d",
                                   current_x, current_y, avg_concentration, confirmation_readings_);
                        return;
                    }
                }
                
                // 确认失败，标记当前热点为已访问
                if (current_hotspot_index_ >= 0 && 
                    current_hotspot_index_ < static_cast<int>(hotspots_.size())) {
                    hotspots_[current_hotspot_index_].visited = true;
                    RCLCPP_INFO(this->get_logger(), "❌ 热点 %d 确认失败，标记为已访问", current_hotspot_index_);
                }
                
                // 寻找下一个热点
                current_hotspot_index_ = get_best_unvisited_hotspot();
                if (current_hotspot_index_ >= 0) {
                    search_state_ = SearchState::HIGH_CONCENTRATION_TRACK;
                    RCLCPP_INFO(this->get_logger(), "➡️ 转向下一个热点 %d", current_hotspot_index_);
                } else {
                    search_state_ = SearchState::PLUME_REACQUISITION;
                    RCLCPP_INFO(this->get_logger(), "🔍 没有未访问热点，进入羽流重获模式");
                }
            }
            return;
        }
        
        // 检测到接近源级浓度，直接进入确认
        if (gas_value > dynamic_source_threshold_) {
            if (search_state_ != SearchState::SOURCE_CONFIRMATION) {
                search_state_ = SearchState::SOURCE_CONFIRMATION;
                confirmation_start_time_ = this->now();
                confirmation_readings_ = 1;
                recent_concentrations_.clear();
                recent_concentrations_.push_back(gas_value);
                RCLCPP_INFO(this->get_logger(), "🎯 检测到源级浓度 %.3f，开始源确认", gas_value);
            }
            return;
        }
        
        // 检测到高浓度，寻找最佳热点
        if (gas_value > high_gas_threshold_) {
            if (search_state_ == SearchState::SPIRAL_SEARCH || 
                search_state_ == SearchState::PLUME_REACQUISITION ||
                search_state_ == SearchState::STUCK_ESCAPE) {
                
                current_hotspot_index_ = get_best_unvisited_hotspot();
                if (current_hotspot_index_ >= 0) {
                    search_state_ = SearchState::HIGH_CONCENTRATION_TRACK;
                    RCLCPP_INFO(this->get_logger(), "🎯 检测到高浓度 %.3f，追踪热点 %d", 
                               gas_value, current_hotspot_index_);
                }
            }
            return;
        }
        
        // 长时间没有检测到高浓度，回到搜索
        double time_since_high_gas = this->now().seconds() - last_high_gas_time_.seconds();
        if (time_since_high_gas > 25.0) {
            if (search_state_ != SearchState::SPIRAL_SEARCH && 
                search_state_ != SearchState::PLUME_REACQUISITION &&
                search_state_ != SearchState::STUCK_ESCAPE) {
                search_state_ = SearchState::PLUME_REACQUISITION;
                RCLCPP_INFO(this->get_logger(), "⏱️ 长时间无高浓度检测(%.1fs)，进入羽流重获", time_since_high_gas);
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
        RCLCPP_INFO_ONCE(this->get_logger(), "🗺️ 地图数据接收完成");
    }
    
    // 生成螺旋搜索点
    std::pair<double, double> generate_spiral_point() {
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            return std::make_pair(0.0, 0.0);
        }
        
        if (spiral_center_.first == 0.0 && spiral_center_.second == 0.0) {
            spiral_center_ = std::make_pair(0.0, 0.0);  // 从房间中心开始
        }
        
        return generate_safe_point(spiral_center_.first, spiral_center_.second, spiral_radius_);
    }
    
    // 生成热点追踪点
    std::pair<double, double> generate_hotspot_track_point() {
        if (current_hotspot_index_ < 0 || current_hotspot_index_ >= static_cast<int>(hotspots_.size())) {
            return generate_spiral_point();
        }
        
        const auto& hotspot = hotspots_[current_hotspot_index_];
        
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            return std::make_pair(hotspot.x, hotspot.y);
        }
        
        // 检查是否已经接近热点
        double dist_to_hotspot = std::sqrt((current_x - hotspot.x) * (current_x - hotspot.x) + 
                                          (current_y - hotspot.y) * (current_y - hotspot.y));
        
        if (dist_to_hotspot < polar_search_radius_) {
            // 进入极坐标搜索模式
            search_state_ = SearchState::POLAR_SEARCH;
            polar_search_step_ = 0;
            RCLCPP_INFO(this->get_logger(), "🎯 到达热点附近，开始极坐标搜索");
        }
        
        return std::make_pair(hotspot.x, hotspot.y);
    }
    
    // 生成极坐标搜索点
    std::pair<double, double> generate_polar_search_point() {
        if (current_hotspot_index_ < 0 || current_hotspot_index_ >= static_cast<int>(hotspots_.size())) {
            return generate_spiral_point();
        }
        
        const auto& hotspot = hotspots_[current_hotspot_index_];
        
        // 极坐标搜索：在热点周围以不同半径和角度搜索
        double angle = polar_search_step_ * M_PI / 4;  // 每次45度
        double radius_factor = (polar_search_step_ % 4) * 0.25 + 0.2;  // 0.2, 0.45, 0.7, 0.95
        double radius = polar_search_radius_ * radius_factor;
        
        double x = hotspot.x + radius * std::cos(angle);
        double y = hotspot.y + radius * std::sin(angle);
        
        polar_search_step_++;
        
        // 极坐标搜索完成
        if (polar_search_step_ >= 16) {  // 4个半径 x 4个角度
            if (current_gas_value_ > high_gas_threshold_) {
                search_state_ = SearchState::SOURCE_CONFIRMATION;
                confirmation_start_time_ = this->now();
                confirmation_readings_ = 0;
                recent_concentrations_.clear();
                RCLCPP_INFO(this->get_logger(), "✅ 极坐标搜索完成，当前浓度 %.3f，开始源确认", current_gas_value_);
            } else {
                // 标记为已访问
                hotspots_[current_hotspot_index_].visited = true;
                current_hotspot_index_ = get_best_unvisited_hotspot();
                if (current_hotspot_index_ >= 0) {
                    search_state_ = SearchState::HIGH_CONCENTRATION_TRACK;
                } else {
                    search_state_ = SearchState::PLUME_REACQUISITION;
                }
            }
        }
        
        // 确保生成的点有效
        if (is_position_valid(x, y) && !is_near_boundary(x, y)) {
            return std::make_pair(x, y);
        } else {
            // 如果点无效，生成安全点
            return generate_safe_point(hotspot.x, hotspot.y, polar_search_radius_ * 0.5);
        }
    }
    
    // 生成困住逃逸点
    std::pair<double, double> generate_stuck_escape_point() {
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            return std::make_pair(0.0, 0.0);
        }
        
        // 大幅度移动到房间中心或安全区域
        std::vector<std::pair<double, double>> escape_targets = {
            {0.0, 0.0},      // 房间中心
            {-3.0, -3.0},    // 其他安全区域
            {3.0, -3.0},
            {-3.0, 3.0},
            {3.0, 3.0}
        };
        
        // 选择距离当前位置最远的有效目标
        double max_distance = 0.0;
        std::pair<double, double> best_target = {0.0, 0.0};
        
        for (const auto& target : escape_targets) {
            double dist = std::sqrt((target.first - current_x) * (target.first - current_x) + 
                                   (target.second - current_y) * (target.second - current_y));
            if (dist > max_distance && is_position_valid(target.first, target.second)) {
                max_distance = dist;
                best_target = target;
            }
        }
        
        return best_target;
    }
    
    // 生成羽流重获点
    std::pair<double, double> generate_plume_reacquisition_point() {
        // 如果有历史最高浓度位置，在其周围搜索
        if (max_gas_found_ > 0.0) {
            return generate_safe_point(best_gas_position_.first, best_gas_position_.second, 
                                     1.5 + (total_search_steps_ % 3) * 0.5);
        }
        
        // 否则继续螺旋搜索
        return generate_spiral_point();
    }
    
    // 主搜索步骤
    void search_step() {
        if (!has_map_) {
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "⏳ 等待地图数据...");
            return;
        }
        
        double current_x, current_y, current_yaw;
        if (!get_robot_position(current_x, current_y, current_yaw)) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "⏳ 等待机器人位置数据...");
            return;
        }
        
        // 初始化
        if (search_state_ == SearchState::INITIAL) {
            spiral_center_ = std::make_pair(0.0, 0.0);  // 从房间中心开始
            search_state_ = SearchState::SPIRAL_SEARCH;
            RCLCPP_INFO(this->get_logger(), "🚀 开始螺旋搜索，中心: (%.2f, %.2f)", 
                       spiral_center_.first, spiral_center_.second);
        }
        
        // 检查导航状态
        if (is_navigating_) {
            if (has_reached_goal(current_x, current_y)) {
                RCLCPP_INFO(this->get_logger(), "✅ 到达目标点");
                is_navigating_ = false;
            } else {
                // 检查导航超时
                rclcpp::Duration nav_duration = this->now() - navigation_start_time_;
                if (nav_duration.seconds() > navigation_timeout_) {
                    RCLCPP_WARN(this->get_logger(), "⏰ 导航超时，重新规划");
                    is_navigating_ = false;
                } else {
                    // 仍在导航中，等待
                    return;
                }
            }
        }
        
        total_search_steps_++;
        
        // 更新螺旋搜索参数
        if (search_state_ == SearchState::SPIRAL_SEARCH) {
            spiral_angle_ += M_PI/3;  // 60度步长
            if (spiral_angle_ >= 4*M_PI) {  // 两圈后增加半径
                spiral_radius_ += spiral_spacing_;
                spiral_angle_ = 0.0;
            }
            
            if (spiral_radius_ > max_spiral_radius_) {
                spiral_radius_ = spiral_spacing_;
                RCLCPP_INFO(this->get_logger(), "🔄 螺旋搜索重新开始");
            }
        }
        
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
            
            case SearchState::HIGH_CONCENTRATION_TRACK: {
                next_point = generate_hotspot_track_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                break;
            }
            
            case SearchState::POLAR_SEARCH: {
                next_point = generate_polar_search_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                break;
            }
            
            case SearchState::SOURCE_CONFIRMATION: {
                // 在当前位置附近小范围移动进行确认
                double confirm_duration = this->now().seconds() - confirmation_start_time_.seconds();
                double angle = confirm_duration * 1.0;  // 缓慢旋转
                double radius = 0.15;  // 很小的半径
                
                double x = current_x + radius * std::cos(angle);
                double y = current_y + radius * std::sin(angle);
                
                if (is_position_valid(x, y)) {
                    goal_sent = send_goal(x, y, angle + M_PI/2);
                } else {
                    // 如果无法移动，就在原地等待
                    goal_sent = true;
                }
                break;
            }
            
            case SearchState::STUCK_ESCAPE: {
                next_point = generate_stuck_escape_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                
                // 逃逸后回到螺旋搜索
                if (total_search_steps_ % 3 == 0) {
                    search_state_ = SearchState::SPIRAL_SEARCH;
                    is_stuck_ = false;
                    RCLCPP_INFO(this->get_logger(), "✅ 困住逃逸完成，回到螺旋搜索");
                }
                break;
            }
            
            case SearchState::PLUME_REACQUISITION: {
                next_point = generate_plume_reacquisition_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                
                // 一定时间后回到螺旋搜索
                if (total_search_steps_ % 25 == 0) {
                    search_state_ = SearchState::SPIRAL_SEARCH;
                    RCLCPP_INFO(this->get_logger(), "🔄 羽流重获超时，回到螺旋搜索");
                }
                break;
            }
            
            case SearchState::SOURCE_FOUND: {
                RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 10000,
                                    "🎉 任务完成！找到气体源，最高浓度: %.3f", max_gas_found_);
                return;
            }
            
            default:
                break;
        }
        
        if (!goal_sent) {
            RCLCPP_WARN(this->get_logger(), "❌ 目标发送失败，回到螺旋搜索");
            search_state_ = SearchState::SPIRAL_SEARCH;
        }
        
        // 定期输出状态信息
        if (total_search_steps_ % 8 == 0) {
            RCLCPP_INFO(this->get_logger(), 
                       "📊 [%s] 步数:%d 气体:%.3f 最高:%.3f 热点:%zu 阈值:%.3f", 
                       get_state_name().c_str(), total_search_steps_, current_gas_value_, 
                       max_gas_found_, hotspots_.size(), dynamic_source_threshold_);
        }
    }
    
    // 获取状态名称
    std::string get_state_name() const {
        switch (search_state_) {
            case SearchState::INITIAL: return "初始";
            case SearchState::SPIRAL_SEARCH: return "螺旋搜索";
            case SearchState::HIGH_CONCENTRATION_TRACK: return "高浓度追踪";
            case SearchState::POLAR_SEARCH: return "极坐标搜索";
            case SearchState::SOURCE_CONFIRMATION: return "源确认";
            case SearchState::STUCK_ESCAPE: return "困住逃逸";
            case SearchState::PLUME_REACQUISITION: return "羽流重获";
            case SearchState::SOURCE_FOUND: return "找到源";
            default: return "未知";
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ImprovedGasSourceSeekerV3>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
