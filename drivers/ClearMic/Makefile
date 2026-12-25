ARCHS ?= arm64
BUILD_DIR := build
BUNDLE := $(BUILD_DIR)/ClearMic.driver
CONTENTS := $(BUNDLE)/Contents
MACOS_DIR := $(CONTENTS)/MacOS
BIN := $(MACOS_DIR)/ClearMic

CFLAGS := -bundle -O2 -fvisibility=hidden -Wall -Wextra -Werror -mmacosx-version-min=11.0
LDFLAGS := -framework CoreAudio -framework CoreFoundation

.PHONY: all clean

all: $(BIN) $(CONTENTS)/Info.plist
	codesign --force --deep --sign - --timestamp=none "$(BUNDLE)"

$(CONTENTS)/Info.plist: Info.plist
	@mkdir -p "$(CONTENTS)"
	cp Info.plist "$(CONTENTS)/Info.plist"

$(BIN): ClearMicDriver.c
	@mkdir -p "$(MACOS_DIR)" "$(BUILD_DIR)/obj"
	@if [ "$(words $(ARCHS))" -eq 1 ]; then \
		clang $(CFLAGS) -arch $(ARCHS) ClearMicDriver.c -o "$(BIN)" $(LDFLAGS); \
	else \
		slices=""; \
		for arch in $(ARCHS); do \
			slice="$(BUILD_DIR)/obj/ClearMic.$$arch"; \
			clang $(CFLAGS) -arch $$arch ClearMicDriver.c -o "$$slice" $(LDFLAGS); \
			slices="$$slices $$slice"; \
		done; \
		lipo -create $$slices -output "$(BIN)"; \
	fi

clean:
	rm -rf "$(BUILD_DIR)"
