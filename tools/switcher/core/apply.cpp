#include "apply.h"

#include <map>
#include <set>

#include "patch.h"
#include "sha256.h"
#include "state.h"

namespace fs = std::filesystem;

namespace {

// The skin is seen only on its costume, the game's own look on any.
std::string done(const Skin* skin) {
    if (!skin || skin->costume.empty()) return "Готово. Новый вид — со следующего боя.";
    return "Готово. Со следующего боя — на костюме «" + skin->costume_title + "».";
}

struct Item {
    std::string file;
    std::string current;        // hash in Asset/, "" when the file cannot be read
    fs::path original;          // where the original lies: the saved copy or Asset/ itself
    std::string original_hash;
    const PackageEntry* entry;  // the chosen skin's package, nullptr when the original goes back
    std::string desired;
};

std::string hash_or_empty(HashCache& cache, const fs::path& file) {
    try {
        return cache.sha256(file);
    } catch (const std::exception&) {
        return "";
    }
}

}  // namespace

std::vector<uint8_t> make_result(const Skin& skin, const PackageEntry& entry, const std::vector<uint8_t>& original) {
    std::vector<uint8_t> patch(entry.patch_length);
    if (entry.patch_length == 0) {
        std::string error;
        if (!read_file(skin.dir / entry.patch, &patch, &error)) throw PatchError(error);
        return apply_patch(original, patch);
    }
    RangeReader file(skin.dir / entry.patch);
    if (!file.read(entry.patch_offset, patch.size(), patch.data())) throw PatchError("cannot read " + entry.patch);
    return apply_patch(original, patch, [&](uint64_t offset, size_t length, uint8_t* out) {
        return offset <= entry.pool_length && length <= entry.pool_length - offset && file.read(offset, length, out);
    });
}

ApplyResult apply_choice(const std::vector<Skin>& skins, const std::string& hero_id, const std::string& skin_id,
                         const Paths& paths, HashCache& cache, const std::function<void(const std::string&)>& log,
                         const ReplaceFn& replace) {
    auto fail = [&](const std::string& message) {
        log("apply failed: " + message);
        return ApplyResult{false, message};
    };
    const Skin* target = nullptr;
    std::string hero_title = hero_id;
    std::map<std::string, std::set<std::string>> known_originals;
    for (const Skin& s : skins) {
        if (s.hero_id != hero_id) continue;
        hero_title = s.hero_title;
        if (s.id == skin_id) target = &s;
        for (const PackageEntry& p : s.packages) known_originals[p.file].insert(p.original_sha256);
    }
    if (!skin_id.empty() && !target) return fail("Скин «" + skin_id + "» не найден. Ничего не изменено.");
    log("apply " + hero_id + " -> " + (skin_id.empty() ? std::string("default") : skin_id));

    std::vector<Item> items;
    for (const auto& [file, originals] : known_originals) {
        Item it{file, hash_or_empty(cache, paths.asset / file), {}, {}, nullptr, {}};
        if (target)
            for (const PackageEntry& p : target->packages)
                if (p.file == file) it.entry = &p;
        items.push_back(it);
    }

    // Another hero's skin may need the same package; overwriting it would silently break that skin.
    for (const Item& it : items) {
        bool changes = it.entry ? it.current != it.entry->result_sha256 : !known_originals[it.file].count(it.current);
        if (!changes) continue;
        std::set<std::string> checked;
        for (const Skin& other : skins) {
            if (other.hero_id == hero_id || !checked.insert(other.hero_id).second) continue;
            if (!hero_packages(skins, other.hero_id).count(it.file)) continue;
            HeroState st = detect_state(skins, other.hero_id, paths.asset, cache);
            if (st.kind != HeroStateKind::Skin) continue;
            for (const Skin& active : skins)
                if (active.id == st.skin_id)
                    for (const PackageEntry& p : active.packages)
                        if (p.file == it.file)
                            return fail(it.file + " уже занят скином «" + active.title + "» героя «" + active.hero_title +
                                        "». Сначала снимите с него все предметы и выберите «Стандартную».");
        }
    }

    for (Item& it : items) {
        fs::path copy = paths.originals / it.file;
        std::error_code ec;
        if (fs::is_regular_file(copy, ec)) {
            it.original = copy;
            it.original_hash = hash_or_empty(cache, copy);
        } else if (known_originals[it.file].count(it.current)) {
            it.original = paths.asset / it.file;
            it.original_hash = it.current;
        } else {
            return fail("Файлы героя «" + hero_title +
                        "» не совпадают с оригиналом игры, а сохранённой копии нет. Проверьте целостность файлов в "
                        "Steam и попробуйте снова.");
        }
        if (it.entry && it.entry->original_sha256 != it.original_hash)
            return fail("Скин «" + target->title + "» сделан для другой версии игры: " + it.file +
                        " не совпадает. Ничего не изменено.");
        it.desired = it.entry ? it.entry->result_sha256 : it.original_hash;
    }

    std::vector<Item*> todo;
    for (Item& it : items)
        if (it.current != it.desired) todo.push_back(&it);
    if (todo.empty()) {
        log("nothing to change");
        return {true, done(target)};
    }

    // Copies are made only of files that are about to change, and never overwritten: the copy is what
    // the game's own look and every rollback restore from.
    for (Item* it : todo) {
        if (it->original != paths.asset / it->file) continue;
        fs::path copy = paths.originals / it->file;
        fs::path tmp = copy;
        tmp += ".tmp";
        std::error_code ec;
        fs::create_directories(paths.originals, ec);
        std::vector<uint8_t> data;
        std::string error;
        if (!read_file(it->original, &data, &error) || !write_file(tmp, data, &error))
            return fail("Не удалось записать файлы: " + error + ". Ничего не изменено.");
        if (sha256_hex(data.data(), data.size()) != it->original_hash) {
            fs::remove(tmp, ec);
            return fail("Файлы героя «" + hero_title + "» изменились во время работы. Ничего не изменено.");
        }
        if (!replace_file(tmp, copy, &error)) {
            fs::remove(tmp, ec);
            return fail("Не удалось записать файлы: " + error + ". Ничего не изменено.");
        }
        log("saved original " + it->file);
        it->original = copy;
    }

    std::vector<fs::path> temps;
    auto drop_temps = [&]() {
        std::error_code ec;
        for (const fs::path& t : temps) fs::remove(t, ec);
        temps.clear();
    };
    for (Item* it : todo) {
        std::vector<uint8_t> data;
        std::string error;
        if (!read_file(it->original, &data, &error)) {
            drop_temps();
            return fail("Не удалось записать файлы: " + error + ". Ничего не изменено.");
        }
        try {
            if (it->entry) data = make_result(*target, *it->entry, data);
        } catch (const PatchError& e) {
            log(std::string("patch error: ") + e.what());
            data.clear();
        }
        if (sha256_hex(data.data(), data.size()) != it->desired) {
            drop_temps();
            if (it->entry)
                return fail("Папка скина «" + target->dir.filename().u8string() + "» повреждена: не собрать " + it->file +
                            ". Скопируйте её заново. Ничего не изменено.");
            return fail("Сохранённая копия " + it->file + " повреждена. Проверьте целостность файлов в Steam и "
                        "удалите папку Skins/_originals. Ничего не изменено.");
        }
        fs::path tmp = paths.asset / (it->file + ".skin.tmp");
        if (!write_file(tmp, data, &error)) {
            drop_temps();
            return fail("Не удалось записать файлы: " + error + ". Ничего не изменено.");
        }
        temps.push_back(tmp);
    }

    for (size_t i = 0; i < todo.size(); ++i) {
        std::string error;
        if (replace(temps[i], paths.asset / todo[i]->file, &error)) {
            log("replaced " + todo[i]->file);
            continue;
        }
        log("replace " + todo[i]->file + " failed: " + error + "; rolling back");
        std::error_code ec;
        for (size_t j = i; j < todo.size(); ++j) fs::remove(temps[j], ec);
        for (const Item& it : items) {
            if (hash_or_empty(cache, paths.asset / it.file) == it.original_hash) continue;
            fs::path tmp = paths.asset / (it.file + ".skin.tmp");
            std::vector<uint8_t> data;
            std::string why;
            bool back = read_file(it.original, &data, &why) && write_file(tmp, data, &why) &&
                        replace(tmp, paths.asset / it.file, &why);
            if (!back) fs::remove(tmp, ec);
            log((back ? "restored " : "could not restore ") + it.file + (back ? "" : ": " + why));
        }
        return fail("Не удалось заменить " + todo[i]->file + ": " + error +
                    ". Файлы героя возвращены к оригиналу. Попробуйте из главного меню.");
    }
    log("done");
    return {true, done(target)};
}
