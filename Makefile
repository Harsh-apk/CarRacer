APP_NAME := ApexRush
APP_BUNDLE := $(APP_NAME).app
BUILD_DIR := build

CXX := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -mmacosx-version-min=13.0
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc

FRAMEWORKS := -framework Metal -framework MetalKit -framework Cocoa \
              -framework QuartzCore -framework AVFoundation -framework AudioToolbox \
              -framework CoreGraphics -framework Foundation

CPP_SRCS := src/track.cpp src/car_mesh.cpp src/game.cpp
MM_SRCS  := src/audio.mm src/renderer.mm src/hud_view.mm src/main.mm

CPP_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
MM_OBJS  := $(patsubst src/%.mm,$(BUILD_DIR)/%.o,$(MM_SRCS))
OBJS     := $(CPP_OBJS) $(MM_OBJS)

HEADERS  := src/math.hpp src/types.hpp src/track.hpp src/car_mesh.hpp \
            src/game.hpp src/audio.hpp src/renderer.hpp src/hud_view.hpp

.PHONY: all run clean

all: $(APP_BUNDLE)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.mm $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/$(APP_NAME): $(OBJS)
	$(CXX) $(OBJCXXFLAGS) $(OBJS) $(FRAMEWORKS) -o $@

$(APP_BUNDLE): $(BUILD_DIR)/$(APP_NAME) Info.plist shaders/shaders.metal
	@rm -rf $(APP_BUNDLE)
	@mkdir -p $(APP_BUNDLE)/Contents/MacOS
	@mkdir -p $(APP_BUNDLE)/Contents/Resources
	@cp $(BUILD_DIR)/$(APP_NAME) $(APP_BUNDLE)/Contents/MacOS/$(APP_NAME)
	@cp Info.plist $(APP_BUNDLE)/Contents/Info.plist
	@cp shaders/shaders.metal $(APP_BUNDLE)/Contents/Resources/shaders.metal
	@printf "APPL????" > $(APP_BUNDLE)/Contents/PkgInfo
	@echo "Built $(APP_BUNDLE)"

run: $(APP_BUNDLE)
	@open $(APP_BUNDLE)

clean:
	rm -rf $(BUILD_DIR) $(APP_BUNDLE)
