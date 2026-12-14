#pragma once

// Gamepad focus rules of the switcher window where ImGui's own navigation does not do what the layout suggests.
// ImGui moves sideways only to items roughly level with the focused one and never out of a column, while the costume
// list on the left is short, the middle column next to it is tall and the apply button stands alone at the bottom
// right: left from the first place of any row in the middle column always goes to the selected costume, right from
// the selected costume to the middle column's first palette, right from the last place of a row to the apply button
// and left from there back to that place.
namespace nav {

// Right after each button of the middle column. leftmost, rightmost: nothing in its row is to that side of it.
// target: where moving right from the costume list and opening the window land.
void after_button(bool leftmost, bool rightmost, bool target = false);

// The focus goes to the target when it is drawn. SetKeyboardFocusHere() does not get there when the focus was last
// on the costume list.
void focus_target();

// Right after the selected costume's item.
void after_selected_costume();

// Right after the apply button, which is drawn after the middle column. ready: it can be pressed; while it cannot,
// moving right from the middle column does nothing.
void after_apply(bool ready);

// The item just drawn holds the gamepad or keyboard focus, as opposed to having been clicked.
bool focused();

// First thing inside each of the two columns. They are separate navigation scopes: flattened into one, ImGui's own
// up and down at the end of one column would jump into the other.
void in_column();

// One of the columns or the apply button has the focus, maybe in a scrolled part of a column. After a click elsewhere
// in the window the gamepad has nothing to move, so the caller brings the focus back with focus_target().
bool columns_focused();

}  // namespace nav
