// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>

typedef struct {
  uint32_t dev_arg_list_ptr;
  uint32_t dev_kernel_list_ptr;
  uint32_t gid_to_dev_tid_list_ptr;
} bingo_hw_offload_unit_t;
