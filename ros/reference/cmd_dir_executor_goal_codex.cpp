#include "ros/ros.h"
#include "sensor_msgs/LaserScan.h"
#include "std_msgs/Bool.h"
#include "std_msgs/String.h"
#include "std_msgs/Header.h"
#include "nav_msgs/Odometry.h"
#include "first_passage_gate.h"
#include "std_msgs/Float32.h"
#include <std_msgs/Int8MultiArray.h>
#include "geometry_msgs/Twist.h"
#include "scenario_navigation/Scenario.h"
#include "scenario_navigation/PassageType.h"
#include "scenario_navigation_msgs/cmd_dir_intersection.h"
#include <std_srvs/SetBool.h>
#include <std_srvs/Trigger.h>
#include <unistd.h>
#include <cmath>
#include <vector>

#include <iostream>
#include <sstream>

class cmdVelController {
     public:
        cmdVelController();
        void codexState(const ros::TimerEvent&);
        bool registered_initial_node_ = false;
        int SCENARIO_MAX = 10;
        void getRosParam(void);
       
        // <intersection>
        // bool compareScenarioAndPassageType(const std_msgs::String::ConstPtr& intersection_name);
        // void loadNextScenario(void);//
        // void updateLastNode(const std_msgs::String::ConstPtr& intersection_n);
        // bool compareLastNodeAndCurrentNode(const std_msgs::String::ConstPtr& intersection_name);
        // void passageTypeCallback(const std_msgs::String::ConstPtr& intersection_name);
        bool compareScenarioAndPassageType(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& intersection_name);
        void loadNextScenario(void);//
        void updateLastNode(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& intersection_n);
        bool compareLastNodeAndCurrentNode(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& intersection_name);
        void passageTypeCallback(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& intersection_name);
        void freshPassage(const std_msgs::Header::ConstPtr& msg);
        void odometry(const nav_msgs::Odometry::ConstPtr& msg);
        void acceptTargetNode(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& passage_type);
        
        void turnFinish (bool change);
        void stopCallback(const std_msgs::Bool::ConstPtr& stop); //
        bool scenarioCallback(scenario_navigation::Scenario::Request& scenario,
                              scenario_navigation::Scenario::Response& res);
        bool nextscenarioCallback(std_srvs::SetBool::Request& next_req ,
                                  std_srvs::SetBool::Response& next_resp);
        bool resetScenarioCallback(std_srvs::Trigger::Request& req,
                                   std_srvs::Trigger::Response& res);
     private:
        ros::NodeHandle node_;
        ros::Publisher codex_state_pub_;
        ros::Timer codex_state_timer_;
       

        // <intersection>
        ros::Publisher stop_pub_;
        ros::Publisher cmd_data_pub;
        ros::Subscriber intersection_sub_;
        ros::Subscriber passage_type_sub_;
        ros::Subscriber stop_sub_;
        ros::Subscriber odom_sub_;
        FirstPassageGate first_passage_;
        ros::Time replan_loaded_at_;
        unsigned int required_generation_ = 0;
        double odom_x_ = 0.0;
        double odom_y_ = 0.0;
        bool odom_ready_ = false;
        ros::ServiceServer scenario_server_,next_scenario_srv_,reset_scenario_srv_;


        std::list<std::string> target_type_;
        std::list<std::int16_t> target_order_;
        std::list<std::string> target_direction_;
        std::list<std::string> target_action_;

        std::list<std::string>::iterator target_type_itr_begin_;
        // std_msgs::Int8MultiArray cmd_data;
        scenario_navigation_msgs::cmd_dir_intersection cmd_data;
        std::list<std::int16_t>::iterator target_order_itr_begin_;
        std::list<std::string>::iterator target_direction_itr_begin_;
        std::list<std::string>::iterator target_action_itr_begin_;

        std::string action;
        int scenario_num_ = 0;
        int scenario_progress_cnt_ = 0;
        int scenario_order_cnt_ = 0;
        int reach_target_type_cnt_ = 0;
        int reach_different_type_cnt_ = 0;
        int reach_target_type_cnt_margin_ = 6;
        int reach_different_type_cnt_margin_ = 6;
        float rotate_rad_ = 0.0;
        bool turn_flg_ = false;
        bool change_node_flg_ = false;
        bool satisfy_conditions_flg_ = false;
        bool stop_flg_ = true;
        bool request_update_last_node_flg = true;
        bool post_turn_passage_gate_ = false;
        bool consecutive_detection_ = true;
        int post_turn_straight_count_ = 0;
        int post_turn_straight_margin_ = 5;
        std::string corner_candidate_;
        int corner_confirmation_count_ = 0;
        int corner_confirmation_margin_ = 10;
        std_msgs::String last_node_;
        // std::string node_name;
        int str_list[3] = {1,0,0};
        int left_list[3] = {0,1,0};
        int right_list[3] = {0,0,1};
        int stop_list[3] = {0,0,0};
};

cmdVelController::cmdVelController(){
    stop_pub_ = node_.advertise<std_msgs::Bool>("stop", 1, false);
    //passage_type_sub_ = node_.subscribe<std_msgs::String> ("passage_type", 1, &cmdVelController::passageTypeCallback, this); //intersection name
    passage_type_sub_ = node_.subscribe("fresh_passage_type", 1, &cmdVelController::freshPassage, this);
    odom_sub_ = node_.subscribe("odom", 1, &cmdVelController::odometry, this);
    stop_sub_ = node_.subscribe<std_msgs::Bool> ("stop", 1, &cmdVelController::stopCallback, this);
    scenario_server_ = node_.advertiseService("scenario", &cmdVelController::scenarioCallback, this);
    next_scenario_srv_ = node_.advertiseService("next_scenario", &cmdVelController::nextscenarioCallback, this);
    reset_scenario_srv_ = node_.advertiseService("reset_scenario", &cmdVelController::resetScenarioCallback, this);
    // cmd_data_pub = node_.advertise<std_msgs::Int8MultiArray >("cmd_dir", 1);
    cmd_data_pub = node_.advertise<scenario_navigation_msgs::cmd_dir_intersection>("cmd_dir_intersection",1);
    // cmd_data.data.resize(3);

    // updateLastNode();
    codex_state_pub_ = node_.advertise<std_msgs::String>("/codex/scenario_executor_state",1,true);
    codex_state_timer_ = node_.createTimer(ros::Duration(0.1), &cmdVelController::codexState, this);
    getRosParam();
}

void cmdVelController::getRosParam(void){
    ros::NodeHandle private_node("~");
    private_node.param("scenario_max", SCENARIO_MAX, 10);
    private_node.param("registered_initial_node", registered_initial_node_, false);
    if(registered_initial_node_){last_node_.data="initial_registered_edge";request_update_last_node_flg=false;}
    private_node.param("consecutive_detection", consecutive_detection_, true);
    private_node.param("post_turn_straight_count",
                       post_turn_straight_margin_, 5);
    private_node.param("corner_confirmation_count",
                       corner_confirmation_margin_, 10);
    if(post_turn_straight_margin_ < 1){
        ROS_WARN("post_turn_straight_count must be at least 1; using 1");
        post_turn_straight_margin_ = 1;
    }
    if(corner_confirmation_margin_ < 1){
        ROS_WARN("corner_confirmation_count must be at least 1; using 1");
        corner_confirmation_margin_ = 1;
    }
}
//<intersection>

bool cmdVelController::compareScenarioAndPassageType(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& passage_type){//シナリオと現在のノードの比較
    std::string target_type = *std::next(target_type_itr_begin_, scenario_progress_cnt_); //参照渡し
    std::string target_direction = *std::next(target_direction_itr_begin_, scenario_progress_cnt_); //参照渡し 今回は考慮しない

    //check "straight_road","3_way","cross_road","corridor"
    // if(target_type == passage_type->intersection_name){

    //         return true;
    //     }
    //直線の道
    if(target_type == "straight_road"){
        if(target_type == passage_type->intersection_name)
        return true;
    }
    //三叉路　右，中央，左
    if(target_type =="3_way"){
        if( passage_type->intersection_name == "3_way_right" || 
            passage_type->intersection_name == "3_way_center" ||
            passage_type->intersection_name == "3_way_left" ||
            passage_type->intersection_name == "corner_right" ||
            passage_type->intersection_name == "corner_left"){

            return true;
            }
    }
    // if(target_type =="corner"){
    //     if( passage_type->intersection_name == "corner_left" ||
    //         passage_type->intersection_name == "corner_right"|| 
    //         passage_type->intersection_name == "3_way_right" || 
    //         passage_type->intersection_name == "3_way_center"||
    //         passage_type->intersection_name == "3_way_left")
    //         return true;
    // }
    if(target_type == "end"){
        if( passage_type->intersection_name == "3_way_center"||
            passage_type->intersection_name == "corner_left"||
            passage_type->intersection_name == "corner_right"||
            passage_type->intersection_name == "dead_end"){
            
            return true;
            }
    }
    if(target_type == "corner"){
        if(target_direction == "left"){
            if( passage_type->intersection_name == "3_way_center"||
                passage_type->intersection_name == "3_way_left"||
                passage_type->intersection_name == "corner_left"
            )
                
                return true;
            
        }
        else if(target_direction == "right"){
            if( passage_type->intersection_name == "3_way_center"||
                passage_type->intersection_name == "3_way_right"||
                passage_type->intersection_name == "corner_right"
            )
                
                return true;
            
        }
        else{
            // A scenario such as "2つ目の角まで直進" intentionally has no
            // left/right qualifier.  Count every visible corner or branch.
            if( passage_type->intersection_name == "3_way_center"||
                passage_type->intersection_name == "3_way_left"||
                passage_type->intersection_name == "3_way_right"||
                passage_type->intersection_name == "corner_left"||
                passage_type->intersection_name == "corner_right"
            )
                return true;
        }

    }
    if(target_type == "corridor"){
        if(target_direction == "left"){
            if( passage_type->intersection_name == "3_way_center"||
                passage_type->intersection_name == "3_way_left"||
                passage_type->intersection_name == "corner_left"
            )
                
                return true;
            
        }
        else if(target_direction == "right"){
            if( passage_type->intersection_name == "3_way_center"||
                passage_type->intersection_name == "3_way_right"||
                passage_type->intersection_name == "corner_right"
            )
                
                return true;
            
        }
    }
    return false;
}

void cmdVelController::loadNextScenario(void){
    // std::string action = *std::next(target_action_itr_begin_, scenario_progress_cnt_);
    action = *std::next(target_action_itr_begin_, scenario_progress_cnt_);

// stop robot
    stop_flg_ = true;
    if(action == "stop"){
        ROS_INFO("Robot gets a goal");
        std_msgs::Bool stop_flg_for_pub;
        stop_flg_for_pub.data = stop_flg_;
        stop_pub_.publish(stop_flg_for_pub);
        std::copy(std::begin(stop_list),std::end(stop_list),std::begin(cmd_data.cmd_dir));
    }
    else{
        ROS_INFO("Execute next action(%s)", action.c_str());//string <=> char
        stop_flg_ = false;
        change_node_flg_ = false;
        
        if(action.find("turn") != std::string::npos){//turn find
            turn_flg_ = true;//曲がる動作を開始

            //if(action.find("left")){
            if(action == "turn_left"){
                std::copy(std::begin(left_list),std::end(left_list),std::begin(cmd_data.cmd_dir));
            
            }
            //else if(action.find("right")){
            else if(action == "turn_right"){
                std::copy(std::begin(right_list),std::end(right_list),std::begin(cmd_data.cmd_dir));
                
            }
        }
        else{
            std::copy(std::begin(str_list),std::end(str_list),std::begin(cmd_data.cmd_dir));
        }
    }
}

// <intersection>
// void cmdVelController::updateLastNode(const std_msgs::String::ConstPtr& intersection_n){
void cmdVelController::updateLastNode(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& intersection_n){
    ROS_INFO("update last node");
    last_node_.data = intersection_n->intersection_name;
    // node_name = last_node_.data;
    ROS_INFO("last node is (%s)",intersection_n->intersection_name.c_str());
 
    
}

// bool cmdVelController::compareLastNodeAndCurrentNode(const std_msgs::String::ConstPtr& intersection_name){//前回と今回のノードの比較
bool cmdVelController::compareLastNodeAndCurrentNode(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& intersection_name){//前回と今回のノードの比較
    if(last_node_.data == intersection_name->intersection_name){
            return true;
        }
    else{
        return false;
    }
 }

// void cmdVelController::passageTypeCallback(const std_msgs::String::ConstPtr& passage_type){//メイン処理部
void cmdVelController::acceptTargetNode(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& passage_type){
    ROS_INFO("find target node !! ");
    scenario_order_cnt_++;
    change_node_flg_ = false;
    updateLastNode(passage_type);
    corner_candidate_.clear();
    corner_confirmation_count_ = 0;
    int order = *std::next(target_order_itr_begin_, scenario_progress_cnt_);
    if(order <= scenario_order_cnt_){
        ROS_INFO("Robot reaches target_node!!");
        scenario_order_cnt_ = 0;
        scenario_progress_cnt_++;
        loadNextScenario();
    }
}

void cmdVelController::odometry(const nav_msgs::Odometry::ConstPtr& msg){
    odom_x_ = msg->pose.pose.position.x;
    odom_y_ = msg->pose.pose.position.y;
    odom_ready_ = true;
}

void cmdVelController::freshPassage(const std_msgs::Header::ConstPtr& msg){
    if(required_generation_ && (msg->seq < required_generation_ ||
                                msg->stamp <= replan_loaded_at_ || stop_flg_)){
        return;
    }
    scenario_navigation_msgs::cmd_dir_intersection::Ptr passage(new scenario_navigation_msgs::cmd_dir_intersection);
    passage->intersection_name = msg->frame_id;
    passageTypeCallback(passage);
}

void cmdVelController::passageTypeCallback(const scenario_navigation_msgs::cmd_dir_intersection::ConstPtr& passage_type){//メイン処理部
//std::copy(std::begin(left_list),std::end(left_list),std::begin(cmd_data.data));
    if(!turn_flg_ && !stop_flg_ && first_passage_.pending()){
        const auto& label = passage_type->intersection_name;
        const auto decision = first_passage_.decide(label, compareScenarioAndPassageType(passage_type), odom_x_, odom_y_, odom_ready_);
        if(decision == FirstPassageGate::Decision::Invalid){
            return;
        }
        request_update_last_node_flg = false;
        ROS_INFO("Post-U-turn first passage: %s, %s", label.c_str(),
                 decision == FirstPassageGate::Decision::Accept ? "accepted" :
                 decision == FirstPassageGate::Decision::Straight ? "straight baseline" :
                 "does not match current instruction");
        if(decision == FirstPassageGate::Decision::Accept){
            acceptTargetNode(passage_type);
        } else {
            updateLastNode(passage_type);
            change_node_flg_ = decision != FirstPassageGate::Decision::Straight;
        }
        cmd_data_pub.publish(cmd_data);
        return;
    }

    if(!turn_flg_ && first_passage_.suppress(passage_type->intersection_name, odom_x_, odom_y_, odom_ready_)){
        cmd_data_pub.publish(cmd_data);
        return;
    }
    if(! stop_flg_){
        if(request_update_last_node_flg){
            updateLastNode(passage_type);
            request_update_last_node_flg = false;
        }
    }

    // During a commanded turn, passage classifications are not allowed to
    // affect corner counting or dead-end handling. A class transition is used
    // only to decide when the turn command can finish.
    if(turn_flg_){
        if(!compareLastNodeAndCurrentNode(passage_type)){
            turnFinish(true);
        }
        cmd_data_pub.publish(cmd_data);
        return;
    }

    // After the turn command changes back to straight, establish a clean
    // straight-road baseline before using classifications for corner counts.
    if(post_turn_passage_gate_){
        if(passage_type->intersection_name == "straight_road"){
            post_turn_straight_count_++;
            ROS_INFO("Post-turn straight-road confirmation: %d/%d",
                     post_turn_straight_count_, post_turn_straight_margin_);
        }
        else{
            if(post_turn_straight_count_ > 0){
                ROS_INFO("Post-turn straight-road confirmation reset by %s",
                         passage_type->intersection_name.c_str());
            }
            post_turn_straight_count_ = 0;
        }

        if(post_turn_straight_count_ >= post_turn_straight_margin_){
            post_turn_passage_gate_ = false;
            post_turn_straight_count_ = 0;
            corner_candidate_.clear();
            corner_confirmation_count_ = 0;
            updateLastNode(passage_type);
            request_update_last_node_flg = false;
            change_node_flg_ = false;
            ROS_INFO("Post-turn passage classification gate released");
        }
        cmd_data_pub.publish(cmd_data);
        return;
    }

    if(change_node_flg_){//道タイプが変更されている場合
        satisfy_conditions_flg_ = compareScenarioAndPassageType(passage_type);
        if(satisfy_conditions_flg_){
            const std::string target_type =
                *std::next(target_type_itr_begin_, scenario_progress_cnt_);
            if(target_type == "corner" && consecutive_detection_){
                if(corner_candidate_ == passage_type->intersection_name){
                    corner_confirmation_count_++;
                }
                else{
                    corner_candidate_ = passage_type->intersection_name;
                    corner_confirmation_count_ = 1;
                }
                ROS_INFO("Corner confirmation (%s): %d/%d",
                         corner_candidate_.c_str(),
                         corner_confirmation_count_,
                         corner_confirmation_margin_);
                if(corner_confirmation_count_ < corner_confirmation_margin_){
                    cmd_data_pub.publish(cmd_data);
                    return;
                }
            }
            acceptTargetNode(passage_type);
        }
        else{
            corner_candidate_.clear();
            corner_confirmation_count_ = 0;
            ROS_INFO("Not the goal of the scenario !!");
        }
    }
    else{
        if(!compareLastNodeAndCurrentNode(passage_type)){
            updateLastNode(passage_type);
            change_node_flg_ = true;
            const std::string target_type =
                *std::next(target_type_itr_begin_, scenario_progress_cnt_);
            if(target_type == "corner" &&
               compareScenarioAndPassageType(passage_type)){
                if(consecutive_detection_){
                    corner_candidate_ = passage_type->intersection_name;
                    corner_confirmation_count_ = 1;
                    ROS_INFO("Corner confirmation (%s): 1/%d",
                             corner_candidate_.c_str(),
                             corner_confirmation_margin_);
                }
                else{
                    // Accept the first matching observation, without waiting
                    // for another callback carrying the same classification.
                    acceptTargetNode(passage_type);
                }
            }
            else{
                corner_candidate_.clear();
                corner_confirmation_count_ = 0;
            }
            ROS_INFO("Node changed!!");
        }
        else{
            ROS_INFO("Same node as last time !! ");
        }
    }

    if (passage_type->intersection_name == "dead_end") {
        ROS_INFO("Dead end detected. Stopping robot.");
        std_msgs::Bool stop_flg_for_pub;
        stop_flg_for_pub.data = stop_flg_;
        stop_pub_.publish(stop_flg_for_pub);
        std::copy(std::begin(stop_list),std::end(stop_list),std::begin(cmd_data.cmd_dir));
    }
    cmd_data_pub.publish(cmd_data);//
}

void cmdVelController::turnFinish(bool change){
    ROS_INFO("finish turn");
    turn_flg_ = false;
    scenario_progress_cnt_++;
    loadNextScenario();
    post_turn_passage_gate_ = consecutive_detection_ && (action == "go_straight");
    post_turn_straight_count_ = 0;
    corner_candidate_.clear();
    corner_confirmation_count_ = 0;
    request_update_last_node_flg = post_turn_passage_gate_ ? false : change;
    change_node_flg_ =false;
    if(post_turn_passage_gate_){
        ROS_INFO("Ignoring post-turn passage classifications until "
                 "%d consecutive straight_road results",
                 post_turn_straight_margin_);
    }
}

void cmdVelController::stopCallback(const std_msgs::Bool::ConstPtr& stop_flg){
    stop_flg_ = stop_flg->data;
}

bool cmdVelController::scenarioCallback(scenario_navigation::Scenario::Request& scenario, //一括読み込み
                                        scenario_navigation::Scenario::Response& res){
    scenario_num_++;
    target_type_.push_back(scenario.type);
    target_order_.push_back(scenario.order);
    target_direction_.push_back(scenario.direction);
    target_action_.push_back(scenario.action);
    std::string last_action = *std::next(target_action_.begin(), scenario_num_ - 1);//先頭を取得  scenario_num方向へすすめる

// check whether scenario is loaded
    if(last_action == "stop"){
        ROS_INFO("Completed loading scenario");
        //先頭のイテレータ取得
        target_type_itr_begin_ = target_type_.begin();
        target_order_itr_begin_ = target_order_.begin();
        target_direction_itr_begin_ = target_direction_.begin();
        target_action_itr_begin_ = target_action_.begin();

        stop_flg_ = false;
        if(required_generation_) replan_loaded_at_ = ros::Time::now();
        std_msgs::Bool stop_flg_for_pub;
        stop_flg_for_pub.data = stop_flg_;
        stop_pub_.publish(stop_flg_for_pub);
        loadNextScenario();
    }
    else{
        stop_flg_ = true;
        std_msgs::Bool stop_flg_for_pub;
        stop_flg_for_pub.data = stop_flg_;
        stop_pub_.publish(stop_flg_for_pub);
    }


//  debug
    std::cout << "####################################" << std::endl;
    std::cout << "type is " << scenario.type << std::endl;
    std::cout << "order is "  << std::hex << scenario.order << std::endl;
    std::cout << "direction is " << scenario.direction << std::endl;
    std::cout << "action is " << scenario.action << std::endl;
    std::cout << "####################################" << std::endl;

    return true;
}
bool cmdVelController::nextscenarioCallback(std_srvs::SetBool::Request& next_req,
                              std_srvs::SetBool::Response& next_res){
    if(next_req.data){
        ROS_INFO("Next scenario");
        scenario_order_cnt_ = 0;
        corner_candidate_.clear();
        corner_confirmation_count_ = 0;
        scenario_progress_cnt_++;
        loadNextScenario();
        next_res.success = true;
        next_res.message = "advanced to next scenario";
    }
    else{
        ROS_INFO("Please send true data");
        next_res.success = false;
        next_res.message = "request data must be true";
    }
    return true;
}

bool cmdVelController::resetScenarioCallback(std_srvs::Trigger::Request&,
                                             std_srvs::Trigger::Response& res){
    stop_flg_ = true;
    turn_flg_ = false;
    change_node_flg_ = false;
    satisfy_conditions_flg_ = false;
    request_update_last_node_flg = true;
    post_turn_passage_gate_ = false;
    post_turn_straight_count_ = 0;
    corner_candidate_.clear();
    corner_confirmation_count_ = 0;
    scenario_num_ = 0;
    scenario_progress_cnt_ = 0;
    scenario_order_cnt_ = 0;
    last_node_.data.clear();
    ++required_generation_;
    first_passage_.reset();
    target_type_.clear();
    target_order_.clear();
    target_direction_.clear();
    target_action_.clear();
    std::copy(std::begin(stop_list), std::end(stop_list), std::begin(cmd_data.cmd_dir));
    std_msgs::Bool stop_msg;
    stop_msg.data = true;
    stop_pub_.publish(stop_msg);
    cmd_data_pub.publish(cmd_data);
    res.success = true;
    res.message = "scenario reset";
    ROS_INFO("Scenario was reset for replanning");
    return true;
}
    
int main(int argc, char** argv){
    ros::init(argc, argv, "scenario_executor");
    cmdVelController cmd_vel_controller;
    while(ros::ok()){
        ros::spin();
    }

    return 0;
}

void cmdVelController::codexState(const ros::TimerEvent&){
    std::ostringstream out;
    out << "{\"scenario_num\":" << scenario_num_
        << ",\"scenario_progress_count\":" << scenario_progress_cnt_
        << ",\"scenario_order_count\":" << scenario_order_cnt_
        << ",\"reach_target_count\":" << reach_target_type_cnt_
        << ",\"reach_different_count\":" << reach_different_type_cnt_
        << ",\"corner_confirmation_count\":" << corner_confirmation_count_
        << ",\"stopped\":" << (stop_flg_ ? "true":"false")
        << ",\"turning\":" << (turn_flg_ ? "true":"false")
        << ",\"goal_action_active\":" << ((action=="stop" && scenario_num_>0) ? "true":"false") << "}";
    std_msgs::String msg;msg.data=out.str();codex_state_pub_.publish(msg);
}
