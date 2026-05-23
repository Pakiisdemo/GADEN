// improved_gas_source_seeker_gaden.cpp - 专为GADEN仿真环境优化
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
    INTENSIVE_SEARCH = 3,       // 密集搜索
    SOURCE_CONFIRMATION = 4,    // 源确认
    PLUME_REACQUISITION = 5,    // 羽流重获
    SOURCE_FOUND = 6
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

// 高浓度热点
struct ConcentrationHotspot {
    double x, y;
    double max_concentration;
    double avg_concentration;
    int detection_count;
    double last_detection_time;
    double confidence_score;
    bool visited;
    
    void update(double new_x, double new_y, double concentration, double timestamp) {
        // 加权位置更新
        double weight = concentration;
        x = (x * detection_count + new_x * weight) / (detection_count + weight);
        y = (y * detection_count + new_y * weight) / (detection_count + weight);
        
        max_concentration = std::max(max_concentration, concentration);
        avg_concentration = (avg_concentration * detection_count + concentration) / (detection_count + 1);
        detection_count++;
        last_detection_time = timestamp;
        
        // 计算置信度：浓度 + 检测次数 + 时间新鲜度
        confidence_score = max_concentration * 0.4 + 
                          std::min(10.0, static_cast<double>(detection_count)) * 0.3 + 
                          std::max(0.0, 1.0 - (timestamp - last_detection_time) / 60.0) * 0.3;
    }
};

class ImprovedGasSourceSeeker : public rclcpp::Node {
public:
    ImprovedGasSourceSeeker() : Node("improved_gas_source_seeker") {
        // 参数声明 - 专为GADEN优化
        this->declare_parameter("gas_threshold", 0.15);              // 检测阈值
        this->declare_parameter("high_gas_threshold", 2.0);          // 高浓度阈值
        this->declare_parameter("source_threshold", 4.0);           // 源阈值
        this->declare_parameter("spiral_spacing", 0.6);              
        this->declare_parameter("max_spiral_radius", 8.0);           
        this->declare_parameter("robot_frame", "PioneerP3DX_base_link");
        this->declare_parameter("map_frame", "map");
        this->declare_parameter("goal_reached_threshold", 0.3);      
        this->declare_parameter("navigation_timeout", 25.0);         
        this->declare_parameter("hotspot_merge_distance", 1.0);      // 热点合并距离
        this->declare_parameter("intensive_search_radius", 0.8);     // 密集搜索半径
        this->declare_parameter("source_confirmation_time", 5.0);    // 源确认时间
        this->declare_parameter("min_confirmation_readings", 8);     // 最小确认读数
        this->declare_parameter("plume_loss_timeout", 20.0);        // 羽流丢失超时
        this->declare_parameter("max_search_time", 300.0);          // 最大搜索时间
        
        // 获取参数
        gas_threshold_ = this->get_parameter("gas_threshold").as_double();
        high_gas_threshold_ = this->get_parameter("high_gas_threshold").as_double();
        source_threshold_ = this->get_parameter("source_threshold").as_double();
        spiral_spacing_ = this->get_parameter("spiral_spacing").as_double();
        max_spiral_radius_ = this->get_parameter("max_spiral_radius").as_double();
        robot_frame_ = this->get_parameter("robot_frame").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        goal_reached_threshold_ = this->get_parameter("goal_reached_threshold").as_double();
        navigation_timeout_ = this->get_parameter("navigation_timeout").as_double();
        hotspot_merge_distance_ = this->get_parameter("hotspot_merge_distance").as_double();
        intensive_search_radius_ = this->get_parameter("intensive_search_radius").as_double();
        source_confirmation_time_ = this->get_parameter("source_confirmation_time").as_double();
        min_confirmation_readings_ = this->get_parameter("min_confirmation_readings").as_int();
        plume_loss_timeout_ = this->get_parameter("plume_loss_timeout").as_double();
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
        
        // 统计信息
        max_gas_found_ = 0.0;
        total_search_steps_ = 0;
        confirmation_readings_ = 0;
        confirmation_start_time_ = this->now();
        last_high_gas_time_ = this->now();
        current_hotspot_index_ = -1;
        intensive_search_step_ = 0;
        
        // 初始化TF
        tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
        
        // QoS设置
        auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile();
        auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local();
        
        // 订阅器
        gas_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::GasSensor>(
            "/fake_pid/Sensor_reading", sensor_qos,
            std::bind(&ImprovedGasSourceSeeker::gas_sensor_callback, this, std::placeholders::_1));
        
        wind_sensor_sub_ = this->create_subscription<olfaction_msgs::msg::Anemometer>(
            "/fake_anemometer/WindSensor_reading", sensor_qos,
            std::bind(&ImprovedGasSourceSeeker::wind_sensor_callback, this, std::placeholders::_1));
        
        map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            "/PioneerP3DX/map", map_qos,
            std::bind(&ImprovedGasSourceSeeker::map_callback, this, std::placeholders::_1));
        
        // 发布器
        goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/PioneerP3DX/goal_pose", 10);
        
        // 定时器 - 确保导航完成后再发下一个目标
        timer_ = this->create_wall_timer(
            1000ms, std::bind(&ImprovedGasSourceSeeker::search_step, this));
        
        RCLCPP_INFO(this->get_logger(), "改进的GADEN气体源搜寻节点已初始化");
        RCLCPP_INFO(this->get_logger(), "气体阈值: %.3f, 高浓度阈值: %.2f, 源阈值: %.2f", 
                   gas_threshold_, high_gas_threshold_, source_threshold_);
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
    double gas_threshold_, high_gas_threshold_, source_threshold_;
    double spiral_spacing_, max_spiral_radius_;
    std::string robot_frame_, map_frame_;
    double goal_reached_threshold_, navigation_timeout_;
    double hotspot_merge_distance_, intensive_search_radius_;
    double source_confirmation_time_, plume_loss_timeout_, max_search_time_;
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
    double max_gas_found_;
    std::pair<double, double> best_gas_position_;
    int total_search_steps_;
    
    // 高浓度热点管理
    std::vector<ConcentrationHotspot> hotspots_;
    int current_hotspot_index_;
    int intensive_search_step_;
    
    // 源确认
    int confirmation_readings_;
    rclcpp::Time confirmation_start_time_, last_high_gas_time_;
    std::deque<double> recent_concentrations_;
    
    // 数据存储
    std::deque<GasDetection> gas_history_;
    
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
        
        // 边界检查 - 更保守的边界
        if (x < -10.0 || x > 10.0 || y < -10.0 || y > 10.0) {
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
        
        RCLCPP_INFO(this->get_logger(), "[%s] 发送导航目标: (%.2f, %.2f), 当前气体: %.3f", 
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
    
    // 更新或创建热点
    void update_hotspots(double x, double y, double concentration, double timestamp) {
        if (concentration < high_gas_threshold_) return;
        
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
            RCLCPP_INFO(this->get_logger(), "更新热点 %d: (%.2f, %.2f), 浓度: %.3f, 置信度: %.2f", 
                       nearest_hotspot, hotspots_[nearest_hotspot].x, hotspots_[nearest_hotspot].y,
                       concentration, hotspots_[nearest_hotspot].confidence_score);
        } else {
            // 创建新热点
            ConcentrationHotspot new_hotspot;
            new_hotspot.x = x;
            new_hotspot.y = y;
            new_hotspot.max_concentration = concentration;
            new_hotspot.avg_concentration = concentration;
            new_hotspot.detection_count = 1;
            new_hotspot.last_detection_time = timestamp;
            new_hotspot.confidence_score = concentration * 0.4 + 0.3; // 初始置信度
            new_hotspot.visited = false;
            
            hotspots_.push_back(new_hotspot);
            RCLCPP_INFO(this->get_logger(), "创建新热点 %zu: (%.2f, %.2f), 浓度: %.3f", 
                       hotspots_.size()-1, x, y, concentration);
        }
        
        // 移除过时的热点
        hotspots_.erase(std::remove_if(hotspots_.begin(), hotspots_.end(),
            [timestamp](const ConcentrationHotspot& h) { 
                return timestamp - h.last_detection_time > 60.0; 
            }), hotspots_.end());
    }
    
    // 获取最佳未访问热点
    int get_best_unvisited_hotspot() {
        int best_index = -1;
        double best_score = 0.0;
        
        for (int i = 0; i < static_cast<int>(hotspots_.size()); i++) {
            if (!hotspots_[i].visited && hotspots_[i].confidence_score > best_score) {
                best_score = hotspots_[i].confidence_score;
                best_index = i;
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
            if (gas_history_.size() > 100) {  // 保持更大的历史记录
                gas_history_.pop_front();
            }
            
            // 更新最高浓度记录
            if (gas_value > max_gas_found_) {
                max_gas_found_ = gas_value;
                best_gas_position_ = std::make_pair(x, y);
                RCLCPP_INFO(this->get_logger(), "🎯 发现历史最高浓度: %.3f at (%.2f, %.2f)", 
                           gas_value, x, y);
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
                if (recent_concentrations_.size() > 20) {
                    recent_concentrations_.pop_front();
                }
                
                if (gas_value > source_threshold_) {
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
            RCLCPP_WARN(this->get_logger(), "达到最大搜索时间，停止搜索");
            return;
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
                    
                    if (avg_concentration > source_threshold_) {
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
                    RCLCPP_INFO(this->get_logger(), "热点 %d 确认失败，标记为已访问", current_hotspot_index_);
                }
                
                // 寻找下一个热点
                current_hotspot_index_ = get_best_unvisited_hotspot();
                if (current_hotspot_index_ >= 0) {
                    search_state_ = SearchState::HIGH_CONCENTRATION_TRACK;
                    RCLCPP_INFO(this->get_logger(), "转向下一个热点 %d", current_hotspot_index_);
                } else {
                    search_state_ = SearchState::PLUME_REACQUISITION;
                    RCLCPP_INFO(this->get_logger(), "没有未访问热点，进入羽流重获模式");
                }
            }
            return;
        }
        
        // 检测到极高浓度，直接进入确认
        if (gas_value > source_threshold_) {
            if (search_state_ != SearchState::SOURCE_CONFIRMATION) {
                search_state_ = SearchState::SOURCE_CONFIRMATION;
                confirmation_start_time_ = this->now();
                confirmation_readings_ = 1;
                recent_concentrations_.clear();
                recent_concentrations_.push_back(gas_value);
                RCLCPP_INFO(this->get_logger(), "检测到源级浓度 %.3f，开始源确认", gas_value);
            }
            return;
        }
        
        // 检测到高浓度，寻找最佳热点
        if (gas_value > high_gas_threshold_) {
            if (search_state_ == SearchState::SPIRAL_SEARCH || 
                search_state_ == SearchState::PLUME_REACQUISITION) {
                
                current_hotspot_index_ = get_best_unvisited_hotspot();
                if (current_hotspot_index_ >= 0) {
                    search_state_ = SearchState::HIGH_CONCENTRATION_TRACK;
                    RCLCPP_INFO(this->get_logger(), "检测到高浓度 %.3f，追踪热点 %d", 
                               gas_value, current_hotspot_index_);
                }
            }
            return;
        }
        
        // 长时间没有检测到高浓度，回到螺旋搜索
        double time_since_high_gas = this->now().seconds() - last_high_gas_time_.seconds();
        if (time_since_high_gas > plume_loss_timeout_) {
            if (search_state_ != SearchState::SPIRAL_SEARCH && 
                search_state_ != SearchState::PLUME_REACQUISITION) {
                search_state_ = SearchState::PLUME_REACQUISITION;
                RCLCPP_INFO(this->get_logger(), "长时间无高浓度检测(%.1fs)，进入羽流重获", time_since_high_gas);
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
        spiral_angle_ += M_PI/4;  // 更大的角度步长
        if (spiral_angle_ >= 4*M_PI) {  // 两圈后增加半径
            spiral_radius_ += spiral_spacing_;
            spiral_angle_ = 0.0;
        }
        
        if (spiral_radius_ > max_spiral_radius_) {
            spiral_radius_ = spiral_spacing_;
            spiral_center_ = std::make_pair(current_x, current_y);
            RCLCPP_INFO(this->get_logger(), "螺旋搜索重新开始，新中心: (%.2f, %.2f)", current_x, current_y);
        }
        
        return std::make_pair(x, y);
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
        
        if (dist_to_hotspot < intensive_search_radius_) {
            // 进入密集搜索模式
            search_state_ = SearchState::INTENSIVE_SEARCH;
            intensive_search_step_ = 0;
            RCLCPP_INFO(this->get_logger(), "到达热点附近，开始密集搜索");
        }
        
        return std::make_pair(hotspot.x, hotspot.y);
    }
    
    // 生成密集搜索点
    std::pair<double, double> generate_intensive_search_point() {
        if (current_hotspot_index_ < 0 || current_hotspot_index_ >= static_cast<int>(hotspots_.size())) {
            return generate_spiral_point();
        }
        
        const auto& hotspot = hotspots_[current_hotspot_index_];
        
        // 在热点周围进行网格搜索
        double radius = intensive_search_radius_;
        int grid_size = 5;
        double step = 2 * radius / (grid_size - 1);
        
        int row = intensive_search_step_ / grid_size;
        int col = intensive_search_step_ % grid_size;
        
        double x = hotspot.x - radius + col * step;
        double y = hotspot.y - radius + row * step;
        
        intensive_search_step_++;
        
        // 密集搜索完成，检查是否进入确认
        if (intensive_search_step_ >= grid_size * grid_size) {
            if (current_gas_value_ > high_gas_threshold_) {
                search_state_ = SearchState::SOURCE_CONFIRMATION;
                confirmation_start_time_ = this->now();
                confirmation_readings_ = 0;
                recent_concentrations_.clear();
                RCLCPP_INFO(this->get_logger(), "密集搜索完成，当前浓度 %.3f，开始源确认", current_gas_value_);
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
        
        return std::make_pair(x, y);
    }
    
    // 生成羽流重获点
    std::pair<double, double> generate_plume_reacquisition_point() {
        // 如果有历史最高浓度位置，在其周围搜索
        if (max_gas_found_ > 0.0) {
            double angle = total_search_steps_ * M_PI / 6;
            double radius = 1.0 + (total_search_steps_ % 5) * 0.5;
            
            double x = best_gas_position_.first + radius * std::cos(angle);
            double y = best_gas_position_.second + radius * std::sin(angle);
            
            return std::make_pair(x, y);
        }
        
        // 否则继续螺旋搜索
        return generate_spiral_point();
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
            RCLCPP_INFO(this->get_logger(), "🚀 开始螺旋搜索，中心: (%.2f, %.2f)", current_x, current_y);
        }
        
        // 检查导航状态 - 关键：必须等到达目标才继续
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
            
            case SearchState::INTENSIVE_SEARCH: {
                next_point = generate_intensive_search_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                break;
            }
            
            case SearchState::SOURCE_CONFIRMATION: {
                // 在当前位置附近小范围移动进行确认
                double confirm_duration = this->now().seconds() - confirmation_start_time_.seconds();
                double angle = confirm_duration * 1.5;  // 缓慢旋转
                double radius = 0.2;  // 很小的半径
                
                double x = current_x + radius * std::cos(angle);
                double y = current_y + radius * std::sin(angle);
                
                goal_sent = send_goal(x, y, angle + M_PI/2);
                break;
            }
            
            case SearchState::PLUME_REACQUISITION: {
                next_point = generate_plume_reacquisition_point();
                goal_sent = send_goal(next_point.first, next_point.second, 
                                    std::atan2(next_point.second - current_y, next_point.first - current_x));
                
                // 一定时间后回到螺旋搜索
                if (total_search_steps_ % 30 == 0) {
                    search_state_ = SearchState::SPIRAL_SEARCH;
                    RCLCPP_INFO(this->get_logger(), "羽流重获超时，回到螺旋搜索");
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
        if (total_search_steps_ % 10 == 0) {
            RCLCPP_INFO(this->get_logger(), 
                       "📊 状态: %s, 步数: %d, 当前浓度: %.3f, 最高浓度: %.3f, 热点数: %zu", 
                       get_state_name().c_str(), total_search_steps_, current_gas_value_, 
                       max_gas_found_, hotspots_.size());
        }
    }
    
    // 获取状态名称
    std::string get_state_name() const {
        switch (search_state_) {
            case SearchState::INITIAL: return "初始";
            case SearchState::SPIRAL_SEARCH: return "螺旋搜索";
            case SearchState::HIGH_CONCENTRATION_TRACK: return "高浓度追踪";
            case SearchState::INTENSIVE_SEARCH: return "密集搜索";
            case SearchState::SOURCE_CONFIRMATION: return "源确认";
            case SearchState::PLUME_REACQUISITION: return "羽流重获";
            case SearchState::SOURCE_FOUND: return "找到源";
            default: return "未知";
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ImprovedGasSourceSeeker>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
