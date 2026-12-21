# Copyright 2024 KU Leuven
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# Yunhao Deng <yunhao.deng@kuleuven.be>
# Fanchen Kong <fanchen.kong@kuleuven.be>

.PHONY: all clean
all:
	$(MAKE) -C bootrom_sim bootrom

clean:
	$(MAKE) -C bootrom_sim clean
	rm -f shared/bootrom.ld
