#pragma once

#include <windows.h>

// The entry of exe's import table for dll!func, or nullptr when exe does not import it by name. Pointing the entry
// elsewhere catches exactly the calls exe makes, not those of other modules.
void** find_import(HMODULE exe, const char* dll, const char* func);

bool write_import(void** slot, void* fn);
