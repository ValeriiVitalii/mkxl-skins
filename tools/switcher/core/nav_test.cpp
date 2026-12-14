#define IMGUI_DEFINE_MATH_OPERATORS
#include "nav.h"

#include <algorithm>
#include <vector>

#include "doctest/doctest.h"
#include "imgui.h"
#include "imgui_internal.h"

namespace {

// The switcher window's layout without pictures: costumes on the left; in the middle the palettes, the tabs of the
// sets when there are several, the set's line with two small buttons on its right and the cards of the items three in
// a row (scrolled when there are more than nine); on the right the apply button at the bottom. Fed the way the overlay
// feeds the gamepad. Sizes are those of win/panels.cpp at scale 1.
struct HeadlessUi {
    ImGuiContext* ctx;
    bool reopen = false, gamepad = false, ready = true;
    int costumes = 3, selected = 0;
    int tabs = 1, items = 6, palettes = 3;
    int applied = 0;
    std::vector<ImGuiID> costume_ids, palette_ids, tab_ids, mini_ids, card_ids;
    ImGuiID apply_id = 0;
    const std::vector<ImGuiID>* focus_list = nullptr;
    size_t focus_index = 0;
    bool focused_visible = false;

    HeadlessUi() {
        ctx = ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(1800, 1169);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
        io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
        unsigned char* pixels;
        int w, h;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
    }
    ~HeadlessUi() { ImGui::DestroyContext(ctx); }

    void button(std::vector<ImGuiID>& ids, const char* name, ImVec2 pos, ImVec2 size, bool leftmost, bool rightmost,
                bool target = false) {
        ImGui::PushID(static_cast<int>(ids.size()));
        if (focus_list == &ids && focus_index == ids.size()) ImGui::SetKeyboardFocusHere();
        ImGui::SetCursorScreenPos(pos);
        ImGui::InvisibleButton(name, size, ImGuiButtonFlags_EnableNav);
        ids.push_back(ImGui::GetItemID());
        nav::after_button(leftmost, rightmost, target);
        if (ImGui::GetItemID() == ctx->NavId)
            focused_visible = ImGui::GetCurrentWindow()->ClipRect.Contains(ImGui::GetCurrentContext()->LastItemData.Rect);
        ImGui::PopID();
    }

    // Rows of cells; returns the height they take.
    float grid(std::vector<ImGuiID>& ids, const char* name, ImVec2 origin, int n, int across, ImVec2 cell, float gap,
               bool target = false) {
        for (int i = 0; i < n; ++i)
            button(ids, name, origin + ImVec2(i % across * (cell.x + gap), i / across * (cell.y + gap)), cell,
                   i % across == 0, i % across == across - 1 || i + 1 == n, target && i == 0);
        return (n + across - 1) / across * (cell.y + gap) - gap;
    }

    void draw_middle() {
        ImVec2 o = ImGui::GetCursorScreenPos();
        const float w = 398, gap = 9, room = 640 - 50 - 39 - 2 * 13;
        for (auto* ids : {&palette_ids, &tab_ids, &mini_ids, &card_ids}) ids->clear();
        float y = 22;
        int across = palettes == 4 ? 4 : 3;
        y += grid(palette_ids, "palette", o + ImVec2(0, y), palettes, across, ImVec2(ImFloor((w - gap * (across - 1)) / across), 200), gap, true) + 13;
        if (tabs > 1) {
            y += 22;
            across = std::min(3, tabs);
            y += grid(tab_ids, "tab", o + ImVec2(0, y), tabs, across, ImVec2(ImFloor((w - 8 * (across - 1)) / across), 47), 8) + 13;
        }
        button(mini_ids, "mini", o + ImVec2(220, y), ImVec2(85, 24), true, false);
        button(mini_ids, "mini", o + ImVec2(313, y), ImVec2(85, 24), false, true);
        y += 32;

        bool scroll = items > 9;
        int rows = std::clamp((items + 2) / 3, 2, 3);
        ImVec2 at = o + ImVec2(0, y), card(126, std::clamp(ImFloor((room - y - gap * (rows - 1)) / rows), 100.0f, 130.0f));
        if (scroll) {
            ImGui::SetCursorScreenPos(at);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
            ImGui::BeginChild("items", ImVec2(w, rows * (card.y + gap) - gap), ImGuiChildFlags_NavFlattened);
            ImGui::PopStyleVar();
            at = ImGui::GetCursorScreenPos();
            card.x = 122;
        }
        grid(card_ids, "card", at, items, 3, card, gap);
        if (scroll) ImGui::EndChild();
    }

    void frame(ImGuiKey down = ImGuiKey_None) {
        ImGuiIO& io = ImGui::GetIO();
        for (ImGuiKey k : {ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadDpadDown,
                           ImGuiKey_GamepadFaceDown})
            io.AddKeyEvent(k, k == down);
        if (down != ImGuiKey_None) gamepad = true;
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(980, 640));
        ImGui::SetNextWindowPos(ImVec2(200, 100), ImGuiCond_FirstUseEver);
        if (reopen || (gamepad && !nav::columns_focused())) {
            ImGui::SetNextWindowFocus();
            nav::focus_target();
        }
        const float body = 640 - 50 - 39;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 4));
        ImGui::Begin("Переключатель скинов", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar);
        ImVec2 wp = ImGui::GetWindowPos() + ImVec2(0, 50);

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(9, 13));
        ImGui::SetCursorScreenPos(wp);
        ImGui::BeginChild("costumes", ImVec2(186, body), ImGuiChildFlags_AlwaysUseWindowPadding);
        nav::in_column();
        ImGui::TextUnformatted("ГЕРОЙ И КОСТЮМ");
        ImGui::TextUnformatted("Тремор");
        costume_ids.clear();
        for (int i = 0; i < costumes; ++i) {
            ImGui::PushID(i);
            ImGui::InvisibleButton("costume", ImVec2(ImGui::GetContentRegionAvail().x, 64), ImGuiButtonFlags_EnableNav);
            costume_ids.push_back(ImGui::GetItemID());
            if (nav::focused()) selected = i;
            if (i == selected) nav::after_selected_costume();
            ImGui::PopID();
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16, 13));
        ImGui::SetCursorScreenPos(wp + ImVec2(187, 0));
        ImGui::BeginChild("wardrobe", ImVec2(430, body), ImGuiChildFlags_AlwaysUseWindowPadding);
        nav::in_column();
        draw_middle();
        ImGui::EndChild();
        ImGui::PopStyleVar();

        ImGui::SetCursorScreenPos(wp + ImVec2(618, 0));
        ImGui::BeginChild("fighter", ImVec2(362, body), 0, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::SetCursorScreenPos(wp + ImVec2(618 + 196, body - 54));
        ImGui::BeginDisabled(!ready);
        if (ImGui::InvisibleButton("apply", ImVec2(150, 40), ImGuiButtonFlags_EnableNav)) ++applied;
        apply_id = ImGui::GetItemID();
        nav::after_apply(ready);
        ImGui::EndDisabled();
        ImGui::EndChild();

        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::Render();
        focus_list = nullptr;
        reopen = false;
    }

    void focus(const std::vector<ImGuiID>& list, size_t i) {
        focus_list = &list;
        focus_index = i;
        for (int k = 0; k < 4; ++k) frame();
    }

    void press(ImGuiKey key) {
        frame(key);
        for (int i = 0; i < 4; ++i) frame();
    }

    void click(float x, float y) {
        ImGuiIO& io = ImGui::GetIO();
        gamepad = false;
        io.AddMousePosEvent(x, y);
        frame();
        io.AddMouseButtonEvent(0, true);
        frame();
        io.AddMouseButtonEvent(0, false);
        frame();
    }

    ImGuiID nav_id() const { return ctx->NavId; }
    bool on(const std::vector<ImGuiID>& ids) const { return std::find(ids.begin(), ids.end(), ctx->NavId) != ids.end(); }
};

constexpr ImGuiKey kLeft = ImGuiKey_GamepadDpadLeft, kRight = ImGuiKey_GamepadDpadRight, kUp = ImGuiKey_GamepadDpadUp,
                   kDown = ImGuiKey_GamepadDpadDown, kPress = ImGuiKey_GamepadFaceDown;

}  // namespace

TEST_CASE("nav: left goes along the cards and from the first of a row to the selected costume") {
    for (int row : {0, 1}) {
        HeadlessUi ui;
        ui.selected = 1;
        ui.frame();
        ui.focus(ui.card_ids, row * 3 + 1);
        REQUIRE(ui.nav_id() == ui.card_ids[row * 3 + 1]);
        ui.press(kLeft);
        CHECK(ui.nav_id() == ui.card_ids[row * 3]);
        ui.press(kLeft);
        CHECK(ui.nav_id() == ui.costume_ids[1]);
    }
}

TEST_CASE("nav: left from the palettes, the tabs and the small buttons also ends at the selected costume") {
    HeadlessUi ui;
    ui.tabs = 2;
    ui.frame();
    ui.focus(ui.palette_ids, 1);
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.palette_ids[0]);
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.costume_ids[0]);
    ui.press(kRight);
    REQUIRE(ui.nav_id() == ui.palette_ids[0]);
    ui.press(kDown);
    REQUIRE(ui.nav_id() == ui.tab_ids[0]);
    ui.press(kRight);
    CHECK(ui.nav_id() == ui.tab_ids[1]);
    ui.press(kLeft);
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.costume_ids[0]);
    ui.focus(ui.mini_ids, 0);
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.costume_ids[0]);
}

TEST_CASE("nav: right from the selected costume goes to the first palette") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 3);
    ui.press(kLeft);
    REQUIRE(ui.nav_id() == ui.costume_ids[0]);
    ui.press(kRight);
    CHECK(ui.nav_id() == ui.palette_ids[0]);
}

TEST_CASE("nav: up and down pass the palettes, the small buttons and the cards and stop at the ends") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.palette_ids, 0);
    ui.press(kUp);
    CHECK(ui.nav_id() == ui.palette_ids[0]);
    ui.press(kDown);
    CHECK(ui.on(ui.mini_ids));
    ui.press(kDown);
    CHECK(std::find(ui.card_ids.begin(), ui.card_ids.begin() + 3, ui.nav_id()) != ui.card_ids.begin() + 3);
    ui.press(kDown);
    CHECK(std::find(ui.card_ids.begin() + 3, ui.card_ids.end(), ui.nav_id()) != ui.card_ids.end());
    ImGuiID last = ui.nav_id();
    ui.press(kDown);
    CHECK(ui.nav_id() == last);
    ui.press(kUp);
    ui.press(kUp);
    CHECK(ui.on(ui.mini_ids));
    ui.press(kUp);
    CHECK(ui.on(ui.palette_ids));
    CHECK(ui.selected == 0);
}

TEST_CASE("nav: with several sets their tabs stand between the palettes and the small buttons") {
    HeadlessUi ui;
    ui.tabs = 3;
    ui.frame();
    ui.focus(ui.card_ids, 1);
    ui.press(kUp);
    CHECK(ui.on(ui.mini_ids));
    ui.press(kUp);
    CHECK(ui.on(ui.tab_ids));
    ui.press(kUp);
    CHECK(ui.on(ui.palette_ids));
}

TEST_CASE("nav: the small buttons above the cards are reached from any card under them") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 2);
    ui.press(kUp);
    CHECK(ui.nav_id() == ui.mini_ids[0]);
    ui.press(kRight);
    CHECK(ui.nav_id() == ui.mini_ids[1]);
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.mini_ids[0]);
    ui.press(kDown);
    CHECK(ui.on(ui.card_ids));
}

TEST_CASE("nav: right from the last place of any row goes to the apply button and left goes back there") {
    HeadlessUi ui;
    ui.items = 5;
    ui.tabs = 2;
    ui.frame();
    struct {
        const std::vector<ImGuiID>& ids;
        size_t i;
    } lasts[] = {{ui.card_ids, 2}, {ui.card_ids, 4}, {ui.palette_ids, 2}, {ui.tab_ids, 1}, {ui.mini_ids, 1}};
    for (const auto& last : lasts) {
        ui.focus(last.ids, last.i);
        REQUIRE(ui.nav_id() == last.ids[last.i]);
        ui.press(kRight);
        CHECK(ui.nav_id() == ui.apply_id);
        CHECK(nav::columns_focused());
        ui.press(kLeft);
        CHECK(ui.nav_id() == last.ids[last.i]);
    }
}

TEST_CASE("nav: four palettes stand in one row, five in rows of three, and each row ends at the apply button") {
    for (int n : {4, 5}) {
        HeadlessUi ui;
        ui.palettes = n;
        ui.frame();
        ui.focus(ui.palette_ids, 0);
        ui.press(kDown);
        CHECK(ui.on(n == 4 ? ui.mini_ids : ui.palette_ids));
        for (size_t last : n == 4 ? std::vector<size_t>{3} : std::vector<size_t>{2, 4}) {
            ui.focus(ui.palette_ids, last);
            ui.press(kRight);
            CHECK(ui.nav_id() == ui.apply_id);
            ui.press(kLeft);
            CHECK(ui.nav_id() == ui.palette_ids[last]);
        }
    }
}

TEST_CASE("nav: the gamepad's press on the apply button applies") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 5);
    ui.press(kRight);
    REQUIRE(ui.nav_id() == ui.apply_id);
    ui.press(kPress);
    CHECK(ui.applied == 1);
    ui.press(kDown);
    ui.press(kUp);
    CHECK(ui.nav_id() == ui.apply_id);
}

TEST_CASE("nav: right does nothing while the apply button cannot be pressed") {
    HeadlessUi ui;
    ui.ready = false;
    ui.frame();
    ui.focus(ui.card_ids, 2);
    ui.press(kRight);
    CHECK(ui.nav_id() == ui.card_ids[2]);
    ui.press(kDown);
    CHECK(ui.nav_id() == ui.card_ids[5]);
}

TEST_CASE("nav: once applied, left from the button still goes back") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.palette_ids, 2);
    ui.press(kRight);
    REQUIRE(ui.nav_id() == ui.apply_id);
    ui.ready = false;
    ui.frame();
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.palette_ids[2]);
}

TEST_CASE("nav: left from the apply button lands on the first palette when the place it came from is gone") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 5);
    ui.press(kRight);
    REQUIRE(ui.nav_id() == ui.apply_id);
    ui.items = 3;
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.palette_ids[0]);
}

TEST_CASE("nav: the costume under the focus becomes the selected one") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 3);
    ui.press(kLeft);
    REQUIRE(ui.nav_id() == ui.costume_ids[0]);
    ui.press(kDown);
    CHECK(ui.nav_id() == ui.costume_ids[1]);
    CHECK(ui.selected == 1);
    ui.press(kDown);
    ui.press(kDown);
    CHECK(ui.nav_id() == ui.costume_ids[2]);
    CHECK(ui.selected == 2);
    ui.press(kRight);
    CHECK(ui.nav_id() == ui.palette_ids[0]);
    CHECK(ui.selected == 2);
}

TEST_CASE("nav: opening the window lands on the first palette after the costume list had the focus") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 0);
    ui.press(kLeft);
    REQUIRE(ui.nav_id() == ui.costume_ids[0]);
    ui.reopen = true;
    for (int i = 0; i < 4; ++i) ui.frame();
    CHECK(ui.nav_id() == ui.palette_ids[0]);
}

TEST_CASE("nav: after a click on the fighter the gamepad comes back to the first palette") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 4);
    ui.click(1000, 400);
    REQUIRE(!nav::columns_focused());
    ui.press(kDown);
    CHECK(ui.nav_id() == ui.palette_ids[0]);
    ui.press(kDown);
    CHECK(ui.on(ui.mini_ids));
}

TEST_CASE("nav: a click on a card leaves the gamepad on that card") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(ui.card_ids, 0);
    // The second card of the second row: the column starts at 200 + 187 + 16, 100 + 50 + 13; the cards 267 below.
    ui.click(403 + 135 + 60, 163 + 267 + 133 + 60);
    REQUIRE(ui.nav_id() == ui.card_ids[4]);
    ui.press(kUp);
    CHECK(ui.nav_id() == ui.card_ids[1]);
}

TEST_CASE("nav: more than nine cards scroll under the focus, the last row is the end") {
    HeadlessUi ui;
    ui.items = 14;
    ui.frame();
    ui.focus(ui.card_ids, 1);
    for (int row = 1; row < 5; ++row) {
        ui.press(kDown);
        CHECK(ui.nav_id() == ui.card_ids[row * 3 + 1]);
        CHECK(ui.focused_visible);
        CHECK(nav::columns_focused());
    }
    ui.press(kDown);
    CHECK(ui.nav_id() == ui.card_ids[13]);
    ui.press(kRight);
    CHECK(ui.nav_id() == ui.apply_id);
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.card_ids[13]);
    CHECK(ui.focused_visible);
}

TEST_CASE("nav: from a scrolled grid the costume list is one step away and the way back scrolls to the first palette") {
    HeadlessUi ui;
    ui.items = 14;
    ui.frame();
    ui.focus(ui.card_ids, 0);
    for (int i = 0; i < 4; ++i) ui.press(kDown);
    REQUIRE(ui.nav_id() == ui.card_ids[12]);
    ui.press(kLeft);
    CHECK(ui.nav_id() == ui.costume_ids[0]);
    ui.press(kRight);
    CHECK(ui.nav_id() == ui.palette_ids[0]);
    CHECK(ui.focused_visible);
}
