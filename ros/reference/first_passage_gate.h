#pragma once
#include <cmath>
#include <string>

class FirstPassageGate {
public:
    enum class Decision { Invalid, Straight, Accept, Mismatch };

    void reset() {
        pending_ = true;
        locked_ = false;
        straight_count_ = 0;
        origin_valid_ = false;
    }

    bool pending() const { return pending_; }

    Decision decide(const std::string& label, bool matches, double x, double y, bool has_odom) {
        if (label == "straight_road") {
            pending_ = false;
            return Decision::Straight;
        }
        if (label != "3_way_left" && label != "3_way_right" && label != "3_way_center" &&
            label != "corner_left" && label != "corner_right" && label != "dead_end" &&
            label != "cross_road") {
            return Decision::Invalid;
        }
        pending_ = false;
        if (!matches) {
            return Decision::Mismatch;
        }
        x_ = x;
        y_ = y;
        origin_valid_ = has_odom;
        locked_ = true;
        return Decision::Accept;
    }

    bool suppress(const std::string& label, double x, double y, bool has_odom) {
        if (!locked_) {
            return false;
        }
        if (!origin_valid_ && has_odom) {
            x_ = x;
            y_ = y;
            origin_valid_ = true;
        }
        straight_count_ = label == "straight_road" ? straight_count_ + 1 : 0;
        // A changed junction label alone cannot create another count. Wait for
        // translational departure corroborated by the passage classifier.
        if (origin_valid_ && has_odom && std::hypot(x-x_, y-y_) >= 0.7 && straight_count_ >= 3) {
            locked_ = false;
            return false;
        }
        return true;
    }

private:
    bool pending_ = false;
    bool locked_ = false;
    bool origin_valid_ = false;
    int straight_count_ = 0;
    double x_ = 0.0;
    double y_ = 0.0;
};
