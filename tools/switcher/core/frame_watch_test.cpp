#include "frame_watch.h"

#include <string>
#include <vector>

#include "doctest/doctest.h"

namespace {

// Presents one after another: each takes own_ms inside the switcher, the next one starts frame_ms after it.
struct Game {
    FrameWatch watch;
    double now = 0;
    bool front = true;
    std::vector<std::string> lines;

    void frame(double frame_ms, double own_ms = 0.1) {
        for (std::string& l : watch.present_started(now, front)) lines.push_back(l);
        watch.present_finished(now + own_ms);
        now += frame_ms;
    }
    void frames(int n, double frame_ms, double own_ms = 0.1) {
        for (int i = 0; i < n; ++i) frame(frame_ms, own_ms);
    }
};

}  // namespace

TEST_CASE("frame_watch: steady frames log nothing, minute after minute") {
    Game g;
    g.frames(8000, 16);
    CHECK(g.lines.empty());
}

TEST_CASE("frame_watch: a slow frame is logged with the switcher's time inside it") {
    Game g;
    g.frames(3, 16);
    g.frame(96, 80);
    CHECK(g.lines.empty());
    g.frame(16);
    REQUIRE(g.lines.size() == 1);
    CHECK(g.lines[0] == "slow frame 96 ms, switcher 80.0 ms");
}

TEST_CASE("frame_watch: a frame that only missed vsync gets no line of its own") {
    Game g;
    g.frames(2, 16);
    g.frame(36);
    g.frame(16);
    CHECK(g.lines.empty());
}

TEST_CASE("frame_watch: slow frame lines stop after the limit until the minute ends") {
    Game g;
    g.frames(FrameWatch::kMaxSlowLines + 50, 60);
    REQUIRE(g.lines.size() == FrameWatch::kMaxSlowLines + 1);
    CHECK(g.lines[FrameWatch::kMaxSlowLines - 1] == "slow frame 60 ms, switcher 0.1 ms");
    CHECK(g.lines.back() == "slow frames: logged " + std::to_string(FrameWatch::kMaxSlowLines) +
                                " this minute, the rest only in the minute totals");

    SUBCASE("the next minute logs slow frames again") {
        g.frames(3488, 16);  // the next Present starts just past one minute
        g.frame(60);
        g.frame(16);
        REQUIRE(g.lines.size() == FrameWatch::kMaxSlowLines + 3);
        CHECK(g.lines[FrameWatch::kMaxSlowLines + 1].rfind("minute totals: ", 0) == 0);
        CHECK(g.lines.back() == "slow frame 60 ms, switcher 0.1 ms");
    }
}

TEST_CASE("frame_watch: the minute totals count missed and slow frames") {
    Game g;
    g.frames(5, 36);
    g.frame(60);
    g.frames(3735, 16);  // the clock reaches one minute exactly here
    g.frame(16);
    REQUIRE(g.lines.size() == 2);
    CHECK(g.lines[0] == "slow frame 60 ms, switcher 0.1 ms");
    CHECK(g.lines[1] == "minute totals: 3741 frames, 6 over 25 ms, 1 over 40 ms, worst 60 ms, switcher worst 0.1 ms");

    SUBCASE("a steady minute after that logs nothing") {
        g.frames(3800, 16);
        CHECK(g.lines.size() == 2);
    }
}

TEST_CASE("frame_watch: slow work of the switcher alone shows in the totals") {
    Game g;
    g.frames(100, 16);
    g.frame(16, 3);
    g.frames(3649, 16);
    g.frame(16);
    REQUIRE(g.lines.size() == 1);
    CHECK(g.lines[0] == "minute totals: 3750 frames, 0 over 25 ms, 0 over 40 ms, worst 16 ms, switcher worst 3.0 ms");
}

TEST_CASE("frame_watch: frames in the background are not counted, one line when the game is back in front") {
    Game g;
    g.frames(3, 16);
    g.front = false;
    g.frames(300, 500);  // throttled by the Mac for two and a half minutes
    CHECK(g.lines.empty());
    g.front = true;
    g.frames(3, 16);
    REQUIRE(g.lines.size() == 1);
    CHECK(g.lines[0] == "game was in the background 2.5 min, its frames not counted");
}

TEST_CASE("frame_watch: the gaps on the way into and out of the background are not counted") {
    Game g;
    g.frames(2, 16);
    g.frame(3000);
    g.front = false;
    g.frame(16);
    g.frame(4000);
    g.front = true;
    g.frames(2, 16);
    REQUIRE(g.lines.size() == 1);
    CHECK(g.lines[0] == "game was in the background 4.0 s, its frames not counted");

    SUBCASE("a slow frame in front after that is logged again") {
        g.frame(96, 80);
        g.frame(16);
        REQUIRE(g.lines.size() == 2);
        CHECK(g.lines[1] == "slow frame 96 ms, switcher 80.0 ms");
    }
}

TEST_CASE("frame_watch: a game started behind another window reports that time too") {
    Game g;
    g.front = false;
    g.frames(10, 100);
    g.front = true;
    g.frames(2, 16);
    REQUIRE(g.lines.size() == 1);
    CHECK(g.lines[0] == "game was in the background 1.0 s, its frames not counted");
}
