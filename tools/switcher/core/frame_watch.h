#pragma once

#include <string>
#include <vector>

// Gaps between the game's Presents, for the log: stutters in a match show up even with the window closed, next
// to the time the switcher itself spent in that frame, which tells its own hitches from the game's.
class FrameWatch {
public:
    static constexpr double kMissedMs = 25;  // one vsync missed at the game's 60 fps
    static constexpr double kSlowMs = 40;    // two or more missed: a visible hitch
    static constexpr double kPeriodMs = 60000;
    // Per minute, so loading screens and alt-tab early on do not use up the lines before the first match.
    static constexpr int kMaxSlowLines = 20;

    // Times on one monotonic clock, in ms. Returns lines for the log, usually none.
    std::vector<std::string> present_started(double now_ms);
    void present_finished(double now_ms);

private:
    bool started_ = false;
    double last_start_ = 0, own_ = 0;
    int slow_lines_ = 0;
    double period_start_ = 0;
    int frames_ = 0, missed_ = 0, slow_ = 0;
    double worst_ = 0, own_worst_ = 0;
};
