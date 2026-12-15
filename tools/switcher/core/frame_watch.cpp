#include "frame_watch.h"

#include <algorithm>
#include <cstdio>

std::vector<std::string> FrameWatch::present_started(double now_ms) {
    std::vector<std::string> lines;
    if (!started_) {
        started_ = true;
        period_start_ = now_ms;
    } else {
        // The switcher's time in the previous Present falls inside this gap.
        double gap = now_ms - last_start_;
        ++frames_;
        if (gap > kMissedMs) ++missed_;
        if (gap > kSlowMs) {
            ++slow_;
            char line[96];
            if (slow_lines_ < kMaxSlowLines) {
                std::snprintf(line, sizeof line, "slow frame %.0f ms, switcher %.1f ms", gap, own_);
                lines.push_back(line);
            } else if (slow_lines_ == kMaxSlowLines) {
                std::snprintf(line, sizeof line, "slow frames: logged %d this minute, the rest only in the minute totals", kMaxSlowLines);
                lines.push_back(line);
            }
            if (slow_lines_ <= kMaxSlowLines) ++slow_lines_;
        }
        worst_ = std::max(worst_, gap);
        own_worst_ = std::max(own_worst_, own_);
    }
    last_start_ = now_ms;
    own_ = 0;
    if (now_ms - period_start_ >= kPeriodMs) {
        if (missed_ > 0 || own_worst_ >= 1) {
            char line[160];
            std::snprintf(line, sizeof line,
                          "minute totals: %d frames, %d over %.0f ms, %d over %.0f ms, worst %.0f ms, switcher worst %.1f ms",
                          frames_, missed_, kMissedMs, slow_, kSlowMs, worst_, own_worst_);
            lines.push_back(line);
        }
        period_start_ = now_ms;
        frames_ = missed_ = slow_ = slow_lines_ = 0;
        worst_ = own_worst_ = 0;
    }
    return lines;
}

void FrameWatch::present_finished(double now_ms) {
    if (started_) own_ = now_ms - last_start_;
}
