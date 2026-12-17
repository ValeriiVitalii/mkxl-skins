#include "hints.h"

#include "doctest/doctest.h"

namespace {

using hints::Hint;
using hints::Input;
using hints::Under;

Input pad(Under under, bool ready = true) {
    Input in;
    in.device = Input::Sony;
    in.under = under;
    in.ready = ready;
    return in;
}

bool has(const std::vector<Hint>& hs, const Hint& h) {
    for (const Hint& x : hs)
        if (x == h) return true;
    return false;
}

bool has_kind(const std::vector<Hint>& hs, Hint::Kind kind) {
    for (const Hint& x : hs)
        if (x.kind == kind) return true;
    return false;
}

}  // namespace

TEST_CASE("hints: the bottom button is named after what the focus is on") {
    CHECK(hints::footer(pad(Under::Item)) == std::vector<Hint>{{Hint::PadDown, ""}, {Hint::Word, "надеть или снять"},
                                                               {Hint::PadLeft, ""}, {Hint::Word, "применить"},
                                                               {Hint::PadRight, ""}, {Hint::Word, "закрыть"}});
    CHECK(has(hints::footer(pad(Under::Palette)), {Hint::Word, "выбрать"}));
    CHECK(has(hints::footer(pad(Under::Tab)), {Hint::Word, "выбрать"}));
    CHECK(has(hints::footer(pad(Under::Button)), {Hint::Word, "нажать"}));
    CHECK_FALSE(has(hints::footer(pad(Under::Palette)), {Hint::Word, "надеть или снять"}));
}

TEST_CASE("hints: a costume is chosen by the focus alone, so the bottom button is not offered there") {
    CHECK_FALSE(has_kind(hints::footer(pad(Under::Costume)), Hint::PadDown));
    CHECK_FALSE(has_kind(hints::footer(pad(Under::None)), Hint::PadDown));
    CHECK(has_kind(hints::footer(pad(Under::Costume)), Hint::PadLeft));
}

TEST_CASE("hints: on the apply button the bottom button applies and the other one is not repeated") {
    CHECK(hints::footer(pad(Under::Apply)) == std::vector<Hint>{{Hint::PadDown, ""}, {Hint::Word, "применить"},
                                                                {Hint::PadRight, ""}, {Hint::Word, "закрыть"}});
}

TEST_CASE("hints: with nothing to apply no button is said to apply") {
    for (Under u : {Under::Item, Under::Palette, Under::Costume, Under::Apply}) {
        std::vector<Hint> hs = hints::footer(pad(u, false));
        CHECK_FALSE(has(hs, {Hint::Word, "применить"}));
        CHECK_FALSE(has_kind(hs, Hint::PadLeft));
        CHECK(has(hs, {Hint::Word, "закрыть"}));
    }
    Input keys = pad(Under::Item, false);
    keys.device = Input::Keyboard;
    CHECK_FALSE(has(hints::footer(keys), {Hint::Key, "Пробел"}));
}

TEST_CASE("hints: the shoulder buttons are shown with several sets, under the pad's own names") {
    Input in = pad(Under::Item);
    CHECK_FALSE(has(hints::footer(in), {Hint::Word, "набор"}));
    in.sets = true;
    CHECK(has(hints::footer(in), {Hint::Key, "L1"}));
    CHECK(has(hints::footer(in), {Hint::Key, "R1"}));
    in.device = Input::Xbox;
    CHECK(has(hints::footer(in), {Hint::Key, "LB"}));
    CHECK(has(hints::footer(in), {Hint::Key, "RB"}));
    CHECK(has(hints::footer(in), {Hint::Word, "набор"}));
}

TEST_CASE("hints: the keyboard and the mouse get their own keys") {
    Input in = pad(Under::Palette);
    in.device = Input::Keyboard;
    CHECK(hints::footer(in) == std::vector<Hint>{{Hint::Key, "WASD"}, {Hint::Word, "выбор"},
                                                 {Hint::Key, "Enter"}, {Hint::Word, "выбрать"},
                                                 {Hint::Key, "Пробел"}, {Hint::Word, "применить"},
                                                 {Hint::Key, "Esc"}, {Hint::Word, "закрыть"}});
    in.device = Input::Mouse;
    in.hotkey = "F7";
    CHECK(hints::footer(in) == std::vector<Hint>{{Hint::Key, "Клик"}, {Hint::Word, "надеть или снять"},
                                                 {Hint::Key, "F7"}, {Hint::Key, "Esc"}, {Hint::Word, "закрыть"}});
}
