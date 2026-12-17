#pragma once

#include <string>
#include <vector>

// The line of controls in the window's footer: what each button does right now, at the place the focus is on.
namespace hints {

enum class Under { None, Costume, Palette, Tab, Item, Button, Apply };

// A key cap, one of the gamepad's face buttons by its place (they are named differently on Xbox and PlayStation
// pads), or a plain word.
struct Hint {
    enum Kind { Key, PadDown, PadRight, PadLeft, Word } kind;
    std::string text;
};
bool operator==(const Hint& a, const Hint& b);

struct Input {
    enum Device { Mouse, Keyboard, Xbox, Sony } device = Mouse;
    Under under = Under::None;
    bool ready = false;  // the choice differs from what is in the game and can be applied
    bool sets = false;   // the costume has more than one set, so the shoulder buttons have something to switch
    std::string hotkey;  // the key that opens and closes the window
};
std::vector<Hint> footer(const Input& in);

}  // namespace hints
