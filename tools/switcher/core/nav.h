#pragma once

// Gamepad focus rules of the switcher window where ImGui's own navigation does not do what the layout suggests.
// ImGui moves sideways only to items roughly level with the focused one, while the costume list on the left is
// short and the skin list next to it can be long and scrolled: left from any skin row always goes to the selected
// costume, right from the selected costume always goes to the current skin's row.
namespace nav {

// Right after each item of the middle list: a skin row, or a set of things above the rows (with current false).
// current: the current skin's row (the first row if there is none), where moving right from the costume list and
// opening the window land.
void after_skin_row(bool current);

// The focus goes to the current skin's row when it is drawn. SetKeyboardFocusHere() does not get there when the
// focus was last on the costume list.
void focus_current();

// Right after the selected costume's item.
void after_selected_costume();

// The item just drawn holds the gamepad or keyboard focus, as opposed to having been clicked.
bool focused();

// First thing inside each of the two lists. They are separate navigation scopes: flattened into one, ImGui's own
// up and down at the end of one list would jump into the other.
void in_list();

// One of the lists has the focus. After a click elsewhere in the window the gamepad has nothing to move, so the
// caller brings the focus back with focus_current().
bool lists_focused();

}  // namespace nav
