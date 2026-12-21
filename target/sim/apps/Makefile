# Copyright 2024 KU Leuven
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Yunhao Deng <yunhao.deng@kuleuven.be>
# Fanchen Kong <fanchen.kong@kuleuven.be>

SW_DIR := ../../sw
CFG ?= $(abspath ../../rtl/cfg/hemaia_moe.hjson)
APP := moe_demo
APP_DIR := $(SW_DIR)/host/apps/host_only/single_chip/$(APP)/build
IMAGE_DIR := ../bin/app_chip_0_0

.PHONY: apps clean-apps
apps:
	$(MAKE) -C $(SW_DIR) single-sw CFG="$(CFG)"
	python3 bin2preload.py $(APP_DIR)/$(APP).bin $(IMAGE_DIR)

clean-apps:
	rm -rf $(IMAGE_DIR)
