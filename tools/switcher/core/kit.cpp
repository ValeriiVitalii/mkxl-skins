#include "kit.h"

#include <algorithm>
#include <stdexcept>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

// Where in the description something is wrong, in words for switcher.log.
struct KitError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string name(const json& j, const char* key) {
    const std::string& s = j.at(key).get_ref<const std::string&>();
    if (s.empty()) throw KitError(std::string("пустое поле ") + key);
    return s;
}

std::string file_name(const json& j, const char* key) {
    std::string s = name(j, key);
    if (!plain_name(s)) throw KitError("недопустимое имя файла " + s);
    return s;
}

std::string sha(const json& j, const char* key) {
    if (!is_sha256(j.at(key))) throw KitError(std::string("неверная сумма в поле ") + key);
    return j.at(key);
}

// The library turns -1 or 1e300 into some other number without a word.
uint64_t number(const json& v) {
    if (!v.is_number_unsigned()) throw KitError("нужно целое число, а записано " + v.dump());
    return v;
}

uint32_t color(const json& v) {
    const std::string& s = v.get_ref<const std::string&>();
    if (s.size() != 7 || s[0] != '#' || s.find_first_not_of("0123456789abcdefABCDEF", 1) != std::string::npos)
        throw KitError("неверный цвет " + s);
    return static_cast<uint32_t>(std::stoul(s.substr(1), nullptr, 16));
}

template <typename T>
const T& by_id(const std::vector<T>& list, const std::string& id, const char* what) {
    for (const T& x : list)
        if (x.id == id) return x;
    throw KitError(std::string(what) + " «" + id + "» не описан");
}

Layer layer(const fs::path& dir, const json& j, const Kit& kit) {
    Layer l;
    l.file = dir / file_name(j, "file");
    l.x = j.at("at").at(0);
    l.y = j.at("at").at(1);
    if (l.x < 0 || l.y < 0 || l.x >= kit.canvas_w || l.y >= kit.canvas_h) throw KitError("картинка вне холста");
    return l;
}

void read_art(const fs::path& dir, const json& art, Kit& kit) {
    const char* const sides[] = {"front", "back"};
    kit.canvas_w = art.at("canvas").at(0);
    kit.canvas_h = art.at("canvas").at(1);
    for (const auto& [palette, doll] : art.at("dolls").items())
        for (int side : {kFront, kBack}) kit.dolls[palette][side] = layer(dir, doll.at(sides[side]), kit);
    for (const auto& [palette, sets] : art.at("items").items())
        for (const auto& [set, items] : sets.items())
            for (const auto& [item, pictures] : items.items()) {
                ItemArt& a = kit.art[palette][set][item];
                a.icon = dir / file_name(pictures.at("icon"), "file");
                for (int side : {kFront, kBack})
                    if (pictures.contains(sides[side])) a.sides[side] = layer(dir, pictures[sides[side]], kit);
            }
}

struct Result {
    std::string sha256;
    uint64_t offset, length;
};

struct File {
    uint64_t size;
    std::string original;
    std::vector<Result> results;
};

void read_all(const fs::path& dir, const json& j, Kit& kit, std::vector<Skin>& skins) {
    kit.id = name(j, "id");
    kit.hero_id = name(j, "hero_id");
    kit.hero_title = name(j, "hero_title");
    kit.costume = name(j, "costume");
    kit.costume_title = name(j, "costume_title");
    for (const json& p : j.at("palettes")) {
        KitPalette palette{name(p, "id"), name(p, "title"), {}};
        for (size_t i = 0; i < palette.colors.size(); ++i) palette.colors[i] = color(p.at("colors").at(i));
        kit.palettes.push_back(palette);
    }
    by_id(kit.palettes, kDefaultPalette, "расцветка");
    for (const json& s : j.at("sets")) {
        KitSet set{name(s, "id"), name(s, "title"), {}};
        for (const json& i : s.at("items"))
            set.items.push_back({name(i, "id"), name(i, "title"), i.at("note"), i.at("needs")});
        for (const KitItem& i : set.items)
            for (const std::string& need : i.needs) by_id(set.items, need, "предмет");
        if (set.items.empty()) throw KitError("в наборе «" + set.id + "» нет предметов");
        kit.sets.push_back(set);
    }
    if (kit.sets.empty()) throw KitError("нет ни одного набора");

    std::string data = file_name(j, "data");
    std::error_code ec;
    uint64_t data_size = fs::file_size(dir / data, ec), pool = number(j.at("pool"));
    if (ec) throw KitError("нет файла " + data);
    std::map<std::string, File> files;
    for (const auto& [file, f] : j.at("files").items()) {
        if (!package_name(file)) throw KitError("недопустимое имя пакета " + file);
        File& out = files[file];
        out.size = number(f.at("size"));
        out.original = sha(f, "original_sha256");
        for (const json& r : f.at("results")) {
            Result res{sha(r, "sha256"), number(r.at("patch").at(0)), number(r.at("patch").at(1))};
            if (res.length == 0 || res.offset > data_size || res.length > data_size - res.offset)
                throw KitError(data + " короче, чем нужно: папка скопирована не целиком");
            out.results.push_back(res);
        }
    }

    for (const json& b : j.at("builds")) {
        Skin s;
        s.hero_id = kit.hero_id;
        s.hero_title = kit.hero_title;
        s.costume = kit.costume;
        s.costume_title = kit.costume_title;
        s.kit = kit.id;
        s.dir = dir;
        const KitPalette& palette = by_id(kit.palettes, name(b, "palette"), "расцветка");
        s.palette = palette.id;
        s.palette_title = palette.title;
        s.id = kit.id + ":" + palette.id;
        s.title = palette.title;
        s.items = b.at("items").get<std::vector<std::string>>();
        if (!s.items.empty()) {
            const KitSet& set = by_id(kit.sets, name(b, "set"), "набор");
            s.set = set.id;
            s.set_title = set.title;
            s.title = set.title + ", " + palette.title;
            s.id += ":" + set.id + ":";
            for (const std::string& i : s.items) {
                by_id(set.items, i, "предмет");
                s.id += (&i == &s.items.front() ? "" : "+") + i;
            }
        }
        for (const auto& [file, n] : b.at("files").items()) {
            const File& f = files.at(file);
            const Result& r = f.results.at(number(n));
            s.packages.push_back({file, f.size, f.original, r.sha256, data, r.offset, r.length, pool});
        }
        if (s.packages.empty()) throw KitError("сочетание без файлов");
        skins.push_back(std::move(s));
    }
    if (skins.empty()) throw KitError("нет ни одного сочетания");
    if (j.contains("art")) read_art(dir, j["art"], kit);
}

}  // namespace

const ItemArt* Kit::art_of(const std::string& palette, const std::string& set, const std::string& item) const {
    auto p = art.find(palette);
    if (p == art.end()) return nullptr;
    auto s = p->second.find(set);
    if (s == p->second.end()) return nullptr;
    auto i = s->second.find(item);
    return i == s->second.end() ? nullptr : &i->second;
}

std::string read_kit(const fs::path& dir, const json& j, Kit& kit, std::vector<Skin>& skins) {
    try {
        read_all(dir, j, kit, skins);
    } catch (const KitError& e) {
        return e.what();
    } catch (const std::exception& e) {  // a missing field or one of a wrong type
        return std::string("неполное описание комплекта: ") + e.what();
    }
    return "";
}
