#include "nav.h"

#include "imgui.h"
#include "imgui_internal.h"

namespace nav {

namespace {

bool g_to_costume = false, g_to_skins = false;
ImGuiID g_lists[2] = {0, 0};

// SetKeyboardFocusHere() does not carry the focus over between the two panels; setting the focus id of the item
// just drawn does. The item is also scrolled into view: on the next gamepad move ImGui drops a focus that lies
// outside the visible part of the panel.
void focus_last_item() {
    ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
    ImGui::SetNavCursorVisible(true);
    ImGui::ScrollToItem();
}

bool pressed(ImGuiKey key) { return ImGui::IsItemFocused() && ImGui::IsKeyPressed(key, false); }

}  // namespace

void after_skin_row(bool current) {
    if (g_to_skins && current) {
        g_to_skins = false;
        focus_last_item();
        return;
    }
    if (pressed(ImGuiKey_GamepadDpadLeft)) g_to_costume = true;
}

void focus_current() { g_to_skins = true; }

void after_selected_costume() {
    if (g_to_costume) {
        g_to_costume = false;
        focus_last_item();
        return;
    }
    if (pressed(ImGuiKey_GamepadDpadRight)) g_to_skins = true;
}

bool focused() { return ImGui::IsItemFocused() && GImGui->NavCursorVisible; }

void in_list() {
    ImGuiID id = ImGui::GetCurrentWindow()->ID;
    if (g_lists[0] == id || g_lists[1] == id) return;
    g_lists[1] = g_lists[0];
    g_lists[0] = id;
}

bool lists_focused() {
    const ImGuiWindow* w = GImGui->NavWindow;
    return w && (w->ID == g_lists[0] || w->ID == g_lists[1]);
}

}  // namespace nav
