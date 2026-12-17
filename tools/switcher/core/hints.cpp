#include "hints.h"

namespace hints {

bool operator==(const Hint& a, const Hint& b) { return a.kind == b.kind && a.text == b.text; }

namespace {

// Empty where the press does nothing new: a costume is chosen as soon as the focus comes to it.
const char* press(Under under) {
    switch (under) {
        case Under::Palette:
        case Under::Tab: return "выбрать";
        case Under::Item: return "надеть или снять";
        case Under::Button: return "нажать";
        default: return "";
    }
}

}  // namespace

std::vector<Hint> footer(const Input& in) {
    using H = Hint;
    if (in.device == Input::Mouse)
        return {{H::Key, "Клик"}, {H::Word, "надеть или снять"}, {H::Key, in.hotkey}, {H::Key, "Esc"}, {H::Word, "закрыть"}};
    bool keys = in.device == Input::Keyboard, sony = in.device == Input::Sony;
    // On the apply button the press itself applies; its own key would say the same thing twice.
    bool on_apply = in.under == Under::Apply && in.ready;
    std::string word = on_apply ? "применить" : press(in.under);
    std::vector<Hint> out;
    if (keys) out.insert(out.end(), {{H::Key, "WASD"}, {H::Word, "выбор"}});
    if (!word.empty()) out.insert(out.end(), {keys ? H{H::Key, "Enter"} : H{H::PadDown, ""}, {H::Word, word}});
    if (in.ready && !on_apply) out.insert(out.end(), {keys ? H{H::Key, "Пробел"} : H{H::PadLeft, ""}, {H::Word, "применить"}});
    if (in.sets && !keys) out.insert(out.end(), {{H::Key, sony ? "L1" : "LB"}, {H::Key, sony ? "R1" : "RB"}, {H::Word, "набор"}});
    out.insert(out.end(), {keys ? H{H::Key, "Esc"} : H{H::PadRight, ""}, {H::Word, "закрыть"}});
    return out;
}

}  // namespace hints
