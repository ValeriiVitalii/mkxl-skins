CXX_HOST ?= clang++
CC_HOST ?= clang
CXX_WIN ?= x86_64-w64-mingw32-g++
CC_WIN ?= x86_64-w64-mingw32-gcc
TP := third_party
BUILD := build
DIST := ../dist

CORE_SRC := $(filter-out %_test.cpp,$(wildcard core/*.cpp))
CORE_TESTS := $(filter-out core/real_packs_test.cpp,$(wildcard core/*_test.cpp))
SHA_SRC := $(TP)/sha256/sha256.c
IMGUI_CORE := $(addprefix $(TP)/imgui/,imgui.cpp imgui_draw.cpp imgui_tables.cpp imgui_widgets.cpp)
IMGUI_SRC := $(IMGUI_CORE) $(addprefix $(TP)/imgui/,backends/imgui_impl_win32.cpp backends/imgui_impl_dx11.cpp)
MINHOOK_SRC := $(wildcard $(TP)/minhook/src/*.c) $(TP)/minhook/src/hde/hde64.c
WIN_SRC := $(wildcard win/*.cpp)

INCLUDES := -Icore -Itests -I$(TP) -I$(TP)/sha256 -I$(TP)/imgui -I$(TP)/imgui/backends -I$(TP)/minhook/include
HOST_CXXFLAGS := -std=c++17 -O1 -g -Wall -Wextra -MMD -MP $(INCLUDES)
WIN_CXXFLAGS := -std=c++17 -O2 -Wall -MMD -MP $(INCLUDES) -DUNICODE -D_UNICODE -DWIN32_LEAN_AND_MEAN -DNOMINMAX -DNDEBUG -DIMGUI_IMPL_WIN32_DISABLE_GAMEPAD -DDIRECTINPUT_VERSION=0x0800
WIN_LDFLAGS := -shared -static -static-libgcc -static-libstdc++ -s -Wl,--subsystem,windows -Wl,--exclude-all-symbols
WIN_LIBS := -ld3d11 -ldxgi -ld3dcompiler_47 -ldwmapi -lgdi32 -luser32 -ldxguid -ldinput8

HOST_TEST_OBJ := $(patsubst %,$(BUILD)/host/%.o,$(CORE_SRC) $(CORE_TESTS) tests/main.cpp $(SHA_SRC) $(IMGUI_CORE))
HOST_REAL_OBJ := $(patsubst %,$(BUILD)/host/%.o,$(CORE_SRC) core/real_packs_test.cpp tests/main.cpp $(SHA_SRC) $(IMGUI_CORE))
WIN_OBJ := $(patsubst %,$(BUILD)/win/%.o,$(WIN_SRC) $(CORE_SRC) $(IMGUI_SRC) $(MINHOOK_SRC) $(SHA_SRC))

.PHONY: all test test-real clean
all: $(BUILD)/MKXSkins.asi

test: $(BUILD)/host/core_tests
	$(BUILD)/host/core_tests

test-real: $(BUILD)/host/real_packs_tests
	$(BUILD)/host/real_packs_tests

$(BUILD)/host/core_tests: $(HOST_TEST_OBJ)
	$(CXX_HOST) $^ -o $@

$(BUILD)/host/real_packs_tests: $(HOST_REAL_OBJ)
	$(CXX_HOST) $^ -o $@

$(BUILD)/MKXSkins.asi: $(WIN_OBJ)
	$(CXX_WIN) $(WIN_LDFLAGS) $^ -o $@ $(WIN_LIBS)

$(BUILD)/host/%.cpp.o: %.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX_HOST) $(HOST_CXXFLAGS) -c $< -o $@

$(BUILD)/host/%.c.o: %.c Makefile
	@mkdir -p $(dir $@)
	$(CC_HOST) -O2 -c $< -o $@

$(BUILD)/win/%.cpp.o: %.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX_WIN) $(WIN_CXXFLAGS) -c $< -o $@

$(BUILD)/win/%.c.o: %.c Makefile
	@mkdir -p $(dir $@)
	$(CC_WIN) -O2 -I$(TP)/minhook/include -c $< -o $@

clean:
	rm -rf $(BUILD)

-include $(shell find $(BUILD) -name '*.d' 2>/dev/null)
