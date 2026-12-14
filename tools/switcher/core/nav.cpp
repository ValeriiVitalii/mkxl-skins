#include "nav.h"

#include "imgui.h"
#include "imgui_internal.h"

namespace nav {

namespace {

bool g_to_costume = false, g_to_target = false, g_to_apply = false, g_back = false;
ImGuiID g_columns[2] = {0, 0};
ImGuiID g_apply = 0, g_came_from = 0;

// SetKeyboardFocusHere() does not carry the focus over between the panels; setting the focus id of the item just
// drawn does. The item is also scrolled into view: on the next gamepad move ImGui drops a focus that lies outside the
// visible part of the panel.
void focus_last_item() {
    ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
    ImGui::SetNavCursorVisible(true);
    ImGui::ScrollToItem();
}

bool pressed(ImGuiKey key) { return ImGui::IsItemFocused() && ImGui::IsKeyPressed(key, false); }

}  // namespace

void after_button(bool leftmost, bool rightmost, bool target) {
    if ((g_to_target && target) || (g_back && ImGui::GetItemID() == g_came_from)) {
        g_to_target = g_back = false;
        focus_last_item();
        return;
    }
    if (leftmost && pressed(ImGuiKey_GamepadDpadLeft)) g_to_costume = true;
    if (rightmost && pressed(ImGuiKey_GamepadDpadRight)) {
        g_to_apply = true;
        g_came_from = ImGui::GetItemID();
    }
}

void focus_target() { g_to_target = true; }

void after_selected_costume() {
    if (g_to_costume) {
        g_to_costume = false;
        focus_last_item();
        return;
    }
    if (pressed(ImGuiKey_GamepadDpadRight)) g_to_target = true;
}

void after_apply(bool ready) {
    g_apply = ImGui::GetItemID();
    // Still set a frame after the press: the middle column no longer has the place the focus came from.
    if (g_back) {
        g_back = false;
        g_to_target = true;
    }
    if (g_to_apply) {
        g_to_apply = false;
        if (ready) focus_last_item();
        return;
    }
    if (pressed(ImGuiKey_GamepadDpadLeft)) g_back = true;
}

bool focused() { return ImGui::IsItemFocused() && GImGui->NavCursorVisible; }

void in_column() {
    ImGuiID id = ImGui::GetCurrentWindow()->ID;
    if (g_columns[0] == id || g_columns[1] == id) return;
    g_columns[1] = g_columns[0];
    g_columns[0] = id;
}

bool columns_focused() {
    if (g_apply && GImGui->NavId == g_apply) return true;
    for (const ImGuiWindow* w = GImGui->NavWindow; w; w = w->ParentWindow)
        if (w->ID == g_columns[0] || w->ID == g_columns[1]) return true;
    return false;
}

}  // namespace nav
