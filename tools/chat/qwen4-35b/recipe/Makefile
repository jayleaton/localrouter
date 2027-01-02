ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
TF ?= $(ROOT)/.tensorfold-rc13

.PHONY: core clean

core:
	./build.sh

clean:
	rm -rf $(ROOT)/zig-out
