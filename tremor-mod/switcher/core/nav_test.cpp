#include "nav.h"

#include <vector>

#include "doctest/doctest.h"
#include "imgui.h"
#include "imgui_internal.h"

namespace {

// The switcher window's layout without pictures: costumes on the left, the selected costume's skins as a list of
// rows in the middle (under the sets of things, when the costume has any), the preview panel (nothing for the
// gamepad there) on the right, fed the way the overlay feeds the gamepad. Sizes are those of win/ui.cpp at scale 1.
struct HeadlessUi {
    ImGuiContext* ctx;
    bool reopen = false, gamepad = false;
    int costumes = 3, selected = 0;
    int sets = 0, selected_set = 0;
    int rows = 4, focus_row = -1, current_row = 2;
    std::vector<ImGuiID> costume_ids, set_ids, row_ids;
    bool focused_row_visible = false;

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

    void frame(ImGuiKey down = ImGuiKey_None) {
        ImGuiIO& io = ImGui::GetIO();
        for (ImGuiKey k : {ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadDpadDown})
            io.AddKeyEvent(k, k == down);
        if (down != ImGuiKey_None) gamepad = true;
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(980, 640));
        ImGui::SetNextWindowPos(ImVec2(200, 100), ImGuiCond_FirstUseEver);
        if (reopen || (gamepad && !nav::lists_focused())) {
            ImGui::SetNextWindowFocus();
            nav::focus_current();
        }
        const float body = 640 - 50 - 39;
        const ImGuiChildFlags list = ImGuiChildFlags_AlwaysUseWindowPadding;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 4));
        ImGui::Begin("Переключатель скинов", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar);
        ImGui::Dummy(ImVec2(0, 50 - 4));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(9, 13));

        ImGui::BeginChild("costumes", ImVec2(196, body), list);
        nav::in_list();
        ImGui::TextUnformatted("ГЕРОЙ И КОСТЮМ");
        ImGui::TextUnformatted("Тремор");
        costume_ids.clear();
        for (int i = 0; i < costumes; ++i) {
            ImGui::PushID(i);
            ImGui::InvisibleButton("costume", ImVec2(ImGui::GetContentRegionAvail().x, 47), ImGuiButtonFlags_EnableNav);
            costume_ids.push_back(ImGui::GetItemID());
            if (nav::focused()) selected = i;
            if (i == selected) nav::after_selected_costume();
            ImGui::PopID();
        }
        ImGui::EndChild();

        ImGui::SameLine(0, 0);
        ImGui::BeginChild("skins", ImVec2(262, body), list);
        nav::in_list();
        set_ids.clear();
        if (sets > 0) ImGui::TextUnformatted("НАБОР ВЕЩЕЙ");
        for (int i = 0; i < sets; ++i) {
            ImGui::PushID(100 + i);
            ImGui::InvisibleButton("set", ImVec2(ImGui::GetContentRegionAvail().x, 47), ImGuiButtonFlags_EnableNav);
            set_ids.push_back(ImGui::GetItemID());
            if (nav::focused()) selected_set = i;
            nav::after_skin_row(false);
            ImGui::PopID();
        }
        ImGui::TextUnformatted(sets > 0 ? "РАСЦВЕТКА" : "СКИН");
        row_ids.clear();
        for (int i = 0; i < rows; ++i) {
            ImGui::PushID(i);
            if (i == focus_row) ImGui::SetKeyboardFocusHere();
            ImGui::InvisibleButton("row", ImVec2(ImGui::GetContentRegionAvail().x, 64), ImGuiButtonFlags_EnableNav);
            row_ids.push_back(ImGui::GetItemID());
            if (ImGui::GetItemID() == ctx->NavId) focused_row_visible = ImGui::IsItemVisible() && ImGui::GetItemRectMax().y <= ImGui::GetWindowPos().y + ImGui::GetWindowHeight();
            nav::after_skin_row(i == current_row);
            ImGui::PopID();
        }
        ImGui::EndChild();

        ImGui::SameLine(0, 0);
        ImGui::BeginChild("view", ImVec2(0, body), ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::InvisibleButton("apply", ImVec2(160, 36));
        ImGui::EndChild();

        ImGui::PopStyleVar();
        ImGui::Dummy(ImVec2(0, 39 - 4));
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::Render();
        focus_row = -1;
        reopen = false;
    }

    void focus(int row) {
        focus_row = row;
        for (int i = 0; i < 4; ++i) frame();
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
};

}  // namespace

TEST_CASE("nav: left from any skin row goes to the selected costume") {
    for (int row : {0, 3}) {
        HeadlessUi ui;
        ui.selected = 1;
        ui.frame();
        ui.focus(row);
        REQUIRE(ui.nav_id() == ui.row_ids[row]);
        ui.press(ImGuiKey_GamepadDpadLeft);
        CHECK(ui.nav_id() == ui.costume_ids[1]);
    }
}

TEST_CASE("nav: right from the selected costume goes to the current skin") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadLeft);
    REQUIRE(ui.nav_id() == ui.costume_ids[0]);
    ui.press(ImGuiKey_GamepadDpadRight);
    CHECK(ui.nav_id() == ui.row_ids[2]);
}

TEST_CASE("nav: up and down move along the skin rows and stop at the ends") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(1);
    ui.press(ImGuiKey_GamepadDpadUp);
    CHECK(ui.nav_id() == ui.row_ids[0]);
    ui.press(ImGuiKey_GamepadDpadUp);
    CHECK(ui.nav_id() == ui.row_ids[0]);
    for (int i = 0; i < 5; ++i) ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.row_ids[3]);
    CHECK(ui.selected == 0);
}

TEST_CASE("nav: right from a skin row keeps the focus on it") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(1);
    ui.press(ImGuiKey_GamepadDpadRight);
    CHECK(ui.nav_id() == ui.row_ids[1]);
}

TEST_CASE("nav: the costume under the focus becomes the selected one") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(3);
    ui.press(ImGuiKey_GamepadDpadLeft);
    REQUIRE(ui.nav_id() == ui.costume_ids[0]);
    ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.costume_ids[1]);
    CHECK(ui.selected == 1);
    ui.press(ImGuiKey_GamepadDpadDown);
    ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.costume_ids[2]);
    CHECK(ui.selected == 2);
    ui.press(ImGuiKey_GamepadDpadUp);
    ui.press(ImGuiKey_GamepadDpadUp);
    ui.press(ImGuiKey_GamepadDpadUp);
    CHECK(ui.nav_id() == ui.costume_ids[0]);
    CHECK(ui.selected == 0);
}

TEST_CASE("nav: right from a costume reached by moving down goes to the current skin") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadLeft);
    ui.press(ImGuiKey_GamepadDpadDown);
    REQUIRE(ui.nav_id() == ui.costume_ids[1]);
    ui.press(ImGuiKey_GamepadDpadRight);
    CHECK(ui.nav_id() == ui.row_ids[2]);
    CHECK(ui.selected == 1);
}

TEST_CASE("nav: opening the window lands on the current skin after the costume list had the focus") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadLeft);
    REQUIRE(ui.nav_id() == ui.costume_ids[0]);
    ui.reopen = true;
    for (int i = 0; i < 4; ++i) ui.frame();
    CHECK(ui.nav_id() == ui.row_ids[2]);
}

TEST_CASE("nav: a row reached by a jump is scrolled into view and keeps the focus on the next move") {
    HeadlessUi ui;
    ui.rows = 14;
    ui.current_row = 12;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadLeft);
    REQUIRE(ui.nav_id() == ui.costume_ids[0]);
    ui.press(ImGuiKey_GamepadDpadRight);
    REQUIRE(ui.nav_id() == ui.row_ids[12]);
    ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.row_ids[13]);
    ui.press(ImGuiKey_GamepadDpadLeft);
    CHECK(ui.nav_id() == ui.costume_ids[0]);
}

TEST_CASE("nav: after a click on the preview panel the gamepad comes back to the current skin") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(0);
    ui.click(900, 400);
    REQUIRE(!nav::lists_focused());
    ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.row_ids[2]);
    ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.row_ids[3]);
}

TEST_CASE("nav: a click on a skin row leaves the gamepad on that row") {
    HeadlessUi ui;
    ui.frame();
    ui.focus(0);
    ui.click(200 + 196 + 100, 100 + 50 + 13 + 20 + 68 * 3 + 30);
    REQUIRE(ui.nav_id() == ui.row_ids[3]);
    ui.press(ImGuiKey_GamepadDpadUp);
    CHECK(ui.nav_id() == ui.row_ids[2]);
}

TEST_CASE("nav: moving down a long list scrolls it and keeps the focused row in view") {
    HeadlessUi ui;
    ui.rows = 30;
    ui.frame();
    ui.focus(0);
    for (int i = 0; i < 12; ++i) ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.row_ids[12]);
    CHECK(ui.focused_row_visible);
}

TEST_CASE("nav: up from the first skin row goes to the last set, which becomes the selected one") {
    HeadlessUi ui;
    ui.sets = 2;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadUp);
    CHECK(ui.nav_id() == ui.set_ids[1]);
    CHECK(ui.selected_set == 1);
    ui.press(ImGuiKey_GamepadDpadUp);
    CHECK(ui.nav_id() == ui.set_ids[0]);
    CHECK(ui.selected_set == 0);
    ui.press(ImGuiKey_GamepadDpadUp);
    CHECK(ui.nav_id() == ui.set_ids[0]);
}

TEST_CASE("nav: down from the last set goes to the first skin row and keeps the set") {
    HeadlessUi ui;
    ui.sets = 2;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadUp);
    REQUIRE(ui.nav_id() == ui.set_ids[1]);
    ui.press(ImGuiKey_GamepadDpadDown);
    CHECK(ui.nav_id() == ui.row_ids[0]);
    CHECK(ui.selected_set == 1);
}

TEST_CASE("nav: left from a set goes to the selected costume, right comes back to the current skin past the sets") {
    HeadlessUi ui;
    ui.sets = 2;
    ui.selected = 1;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadUp);
    ui.press(ImGuiKey_GamepadDpadUp);
    REQUIRE(ui.nav_id() == ui.set_ids[0]);
    ui.press(ImGuiKey_GamepadDpadLeft);
    CHECK(ui.nav_id() == ui.costume_ids[1]);
    ui.press(ImGuiKey_GamepadDpadRight);
    CHECK(ui.nav_id() == ui.row_ids[2]);
}

TEST_CASE("nav: opening the window lands on the current skin, not on the sets above it") {
    HeadlessUi ui;
    ui.sets = 2;
    ui.frame();
    ui.focus(0);
    ui.press(ImGuiKey_GamepadDpadUp);
    REQUIRE(ui.nav_id() == ui.set_ids[1]);
    ui.reopen = true;
    for (int i = 0; i < 4; ++i) ui.frame();
    CHECK(ui.nav_id() == ui.row_ids[2]);
}
