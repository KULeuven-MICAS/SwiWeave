# Copyright 2026 KU Leuven.
# SPDX-License-Identifier: Apache-2.0
#
# One RV32 worker image, executed in place by core 0 of each SNAX cluster.
# Only the wrapper object is RV64. It embeds the RV32 bytes in host rodata.
WORKER := build/snitch
WORKER_SOURCES := device/boot.S device/worker.c device/swiglu.c
WORKER_HEADERS := $(wildcard device/*.h $(PLATFORM)/*.h)
WORKER_FLAGS := -march=rv32ima_zicsr -mabi=ilp32 -mcmodel=medany -mno-relax \
                -msmall-data-limit=0 -std=gnu99 -O2 -ffreestanding -fno-pic \
                -fno-builtin -nostdlib -Wextra -Werror -I$(PLATFORM)

OBJS += $(WORKER)_image.o
$(ELF): $(WORKER)_image.o src/device.h

$(WORKER).elf: $(WORKER_SOURCES) $(WORKER_HEADERS) device/worker.ld device.mk
	mkdir -p $(@D)
	$(CROSS)gcc $(WORKER_FLAGS) $(WORKER_SOURCES) -Tdevice/worker.ld \
	    -Wl,--build-id=none -o $@

$(WORKER).bin: $(WORKER).elf
	$(CROSS)objcopy -O binary $< $@

$(WORKER)_image.o: device/image.S $(WORKER).bin
	$(CROSS)gcc -march=rv64gcv -mabi=lp64d -c $< -o $@

.PHONY: clean-device
clean-device:
	rm -f $(WORKER).elf $(WORKER).bin $(WORKER)_image.o
