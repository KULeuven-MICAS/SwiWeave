// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>

// The bingo host-side runtime API
// Mainly three parts:
// 1) Memory allocation (L2 and L3)
// 2) Mailbox communication
// 3) Task management

#pragma once

#include <stdint.h>
#include <stdbool.h>
// Memory allocators
#include "allocators.h"
// HW mailbox
// Chip id
#include "chip_id.h"
// Bingo utils
#include "bingo_utils.h"
// Generic I/O
#include "io.h"
// printf
#include "uart.h"
// Occamy
#include "occamy.h"
// Heterogeneous runtime
#include "heterogeneous_runtime.h"
// kernel args
#include "device_kernel_args.h"
#include "host_kernel_args.h"
// DMA
#include "sys_dma.h"

// Return codes for hw-bingo tasks
#define BINGO_RET_SUCC 0
#define BINGO_RET_EXIT 1
#define BINGO_RET_FAIL 2

//////////////////////////////////////
// BINGO HW Manager Task Descriptor //
//////////////////////////////////////

typedef struct hw_manager_task {
    uint8_t  task_type;            // 2-bit: 0=Normal, 1=Dummy, 2=Gating
    uint16_t task_id;              // Task ID
    uint8_t  assigned_chiplet_id;  // Target chiplet for execution
    uint8_t  assigned_cluster_id;  // Target cluster for execution
    uint8_t  assigned_core_id;     // Target core for execution
    bool     dep_check_enabled;    // Whether dependency checking is enabled
    uint8_t  dep_check_code;       // Dependency check code
    uint8_t  dep_check_tag;        // Per-edge identity tag this check expects (EnableTaggedDeps)
    bool     dep_set_enabled;      // Whether dependency setting is enabled
    bool     dep_set_all_chiplet;  // Whether to set dependency on all chiplets
    uint8_t  dep_set_code;         // Dependency set code
    uint8_t  dep_set_tag;          // Per-edge identity tag this set carries (EnableTaggedDeps)
    uint8_t  dep_set_chiplet_id;   // Chiplet ID to set dependency
    uint8_t  dep_set_cluster_id;   // Cluster ID to set dependency
    // DARTS Tier 1: Conditional Execution
    bool     cond_exec_en;         // Conditional execution enabled
    uint8_t  cond_exec_group_id;   // CERF group (0-15)
    bool     cond_exec_invert;     // Skip when group ACTIVE (if true)
} bingo_hw_manager_task_desc_t;

static inline uint64_t encode_bingo_hw_manager_task_desc(bingo_hw_manager_task_desc_t desc) {
    uint64_t encoded = 0;

    // DARTS Tier 1: Conditional Execution fields (bits 0-5)
    encoded |= ENCODE_BITFIELD(desc.cond_exec_invert, COND_EXEC_INVERT_WIDTH, COND_EXEC_INVERT_SHIFT);
    encoded |= ENCODE_BITFIELD(desc.cond_exec_group_id, COND_EXEC_GROUP_ID_WIDTH, COND_EXEC_GROUP_ID_SHIFT);
    encoded |= ENCODE_BITFIELD(desc.cond_exec_en, COND_EXEC_EN_WIDTH, COND_EXEC_EN_SHIFT);

    // Task type (2 bits): 0=Normal, 1=Dummy, 2=Gating
    encoded |= ENCODE_BITFIELD(desc.task_type, TASK_TYPE_WIDTH, TASK_TYPE_SHIFT);

    // Task ID (12 bits)
    encoded |= ENCODE_BITFIELD(desc.task_id, TASK_ID_WIDTH, TASK_ID_SHIFT);

    // Assigned chiplet ID (8 bits)
    encoded |= ENCODE_BITFIELD(desc.assigned_chiplet_id, ASSIGNED_CHIPLET_ID_WIDTH, ASSIGNED_CHIPLET_ID_SHIFT);

    // Assigned cluster ID (N_CLUSTERS_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.assigned_cluster_id, ASSIGNED_CLUSTER_ID_WIDTH, ASSIGNED_CLUSTER_ID_SHIFT);

    // Assigned core ID (N_CORES_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.assigned_core_id, ASSIGNED_CORE_ID_WIDTH, ASSIGNED_CORE_ID_SHIFT);

    // Dep check enabled (1 bit)
    encoded |= ENCODE_BITFIELD(desc.dep_check_enabled, DEP_CHECK_ENABLED_WIDTH, DEP_CHECK_ENABLED_SHIFT);

    // Dep check code (N_CORES_PER_CLUSTER bits)
    encoded |= ENCODE_BITFIELD(desc.dep_check_code, DEP_CHECK_CODE_WIDTH, DEP_CHECK_CODE_SHIFT);

    // Dep check tag (DEP_TAG_WIDTH bits) -- MSB of dep_check_info
    encoded |= ENCODE_BITFIELD(desc.dep_check_tag, DEP_CHECK_TAG_WIDTH, DEP_CHECK_TAG_SHIFT);

    // Dep set enabled (1 bit)
    encoded |= ENCODE_BITFIELD(desc.dep_set_enabled, DEP_SET_ENABLED_WIDTH, DEP_SET_ENABLED_SHIFT);

    // Dep set all chiplet (1 bit)
    encoded |= ENCODE_BITFIELD(desc.dep_set_all_chiplet, DEP_SET_ALL_CHIPLET_WIDTH, DEP_SET_ALL_CHIPLET_SHIFT);

    // Dep set chiplet ID (N_CHIPLETS_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.dep_set_chiplet_id, DEP_SET_CHIPLET_ID_WIDTH, DEP_SET_CHIPLET_ID_SHIFT);

    // Dep set cluster ID (N_CLUSTERS_WIDTH bits)
    encoded |= ENCODE_BITFIELD(desc.dep_set_cluster_id, DEP_SET_CLUSTER_ID_WIDTH, DEP_SET_CLUSTER_ID_SHIFT);

    // Dep set code (N_CORES_PER_CLUSTER bits)
    encoded |= ENCODE_BITFIELD(desc.dep_set_code, DEP_SET_CODE_WIDTH, DEP_SET_CODE_SHIFT);

    // Dep set tag (DEP_TAG_WIDTH bits) -- MSB of dep_set_info
    encoded |= ENCODE_BITFIELD(desc.dep_set_tag, DEP_SET_TAG_WIDTH, DEP_SET_TAG_SHIFT);

    return encoded;
}

static inline bingo_hw_manager_task_desc_t decode_bingo_hw_manager_task_desc(uint64_t encoded) {
    bingo_hw_manager_task_desc_t desc = {0};
    // DARTS Tier 1: Conditional Execution fields
    desc.cond_exec_invert   = BINGO_EXTRACT_BITS(encoded, COND_EXEC_INVERT_SHIFT + COND_EXEC_INVERT_WIDTH - 1, COND_EXEC_INVERT_SHIFT);
    desc.cond_exec_group_id = BINGO_EXTRACT_BITS(encoded, COND_EXEC_GROUP_ID_SHIFT + COND_EXEC_GROUP_ID_WIDTH - 1, COND_EXEC_GROUP_ID_SHIFT);
    desc.cond_exec_en       = BINGO_EXTRACT_BITS(encoded, COND_EXEC_EN_SHIFT + COND_EXEC_EN_WIDTH - 1, COND_EXEC_EN_SHIFT);
    desc.task_type          = BINGO_EXTRACT_BITS(encoded, TASK_TYPE_SHIFT + TASK_TYPE_WIDTH - 1, TASK_TYPE_SHIFT);
    desc.task_id            = BINGO_EXTRACT_BITS(encoded, TASK_ID_SHIFT + TASK_ID_WIDTH - 1, TASK_ID_SHIFT);
    desc.assigned_chiplet_id = BINGO_EXTRACT_BITS(encoded, ASSIGNED_CHIPLET_ID_SHIFT + ASSIGNED_CHIPLET_ID_WIDTH - 1, ASSIGNED_CHIPLET_ID_SHIFT);
    desc.assigned_cluster_id = BINGO_EXTRACT_BITS(encoded, ASSIGNED_CLUSTER_ID_SHIFT + ASSIGNED_CLUSTER_ID_WIDTH - 1, ASSIGNED_CLUSTER_ID_SHIFT);
    desc.assigned_core_id    = BINGO_EXTRACT_BITS(encoded, ASSIGNED_CORE_ID_SHIFT + ASSIGNED_CORE_ID_WIDTH - 1, ASSIGNED_CORE_ID_SHIFT);
    desc.dep_check_enabled   = BINGO_EXTRACT_BITS(encoded, DEP_CHECK_ENABLED_SHIFT + DEP_CHECK_ENABLED_WIDTH - 1, DEP_CHECK_ENABLED_SHIFT);
    desc.dep_check_code      = BINGO_EXTRACT_BITS(encoded, DEP_CHECK_CODE_SHIFT + DEP_CHECK_CODE_WIDTH - 1, DEP_CHECK_CODE_SHIFT);
    desc.dep_check_tag       = BINGO_EXTRACT_BITS(encoded, DEP_CHECK_TAG_SHIFT + DEP_CHECK_TAG_WIDTH - 1, DEP_CHECK_TAG_SHIFT);
    desc.dep_set_enabled     = BINGO_EXTRACT_BITS(encoded, DEP_SET_ENABLED_SHIFT + DEP_SET_ENABLED_WIDTH - 1, DEP_SET_ENABLED_SHIFT);
    desc.dep_set_all_chiplet = BINGO_EXTRACT_BITS(encoded, DEP_SET_ALL_CHIPLET_SHIFT + DEP_SET_ALL_CHIPLET_WIDTH - 1, DEP_SET_ALL_CHIPLET_SHIFT);
    desc.dep_set_chiplet_id  = BINGO_EXTRACT_BITS(encoded, DEP_SET_CHIPLET_ID_SHIFT + DEP_SET_CHIPLET_ID_WIDTH - 1, DEP_SET_CHIPLET_ID_SHIFT);
    desc.dep_set_cluster_id  = BINGO_EXTRACT_BITS(encoded, DEP_SET_CLUSTER_ID_SHIFT + DEP_SET_CLUSTER_ID_WIDTH - 1, DEP_SET_CLUSTER_ID_SHIFT);
    desc.dep_set_code        = BINGO_EXTRACT_BITS(encoded, DEP_SET_CODE_SHIFT + DEP_SET_CODE_WIDTH - 1, DEP_SET_CODE_SHIFT);
    desc.dep_set_tag         = BINGO_EXTRACT_BITS(encoded, DEP_SET_TAG_SHIFT + DEP_SET_TAG_WIDTH - 1, DEP_SET_TAG_SHIFT);
    return desc;
}

// Builder helpers for conditional tasks
static inline bingo_hw_manager_task_desc_t bingo_hw_build_gating_task(
    uint16_t task_id, uint8_t chiplet_id, uint8_t cluster_id, uint8_t core_id) {
    bingo_hw_manager_task_desc_t desc = {0};
    desc.task_type = 2;  // gating
    desc.task_id = task_id;
    desc.assigned_chiplet_id = chiplet_id;
    desc.assigned_cluster_id = cluster_id;
    desc.assigned_core_id = core_id;
    return desc;
}

static inline bingo_hw_manager_task_desc_t bingo_hw_build_conditional_task(
    uint16_t task_id, uint8_t chiplet_id, uint8_t cluster_id, uint8_t core_id,
    uint8_t cerf_group_id, bool invert) {
    bingo_hw_manager_task_desc_t desc = {0};
    desc.task_type = 0;  // normal
    desc.task_id = task_id;
    desc.assigned_chiplet_id = chiplet_id;
    desc.assigned_cluster_id = cluster_id;
    desc.assigned_core_id = core_id;
    desc.cond_exec_en = true;
    desc.cond_exec_group_id = cerf_group_id;
    desc.cond_exec_invert = invert;
    return desc;
}

////////////////////
///// API      /////
////////////////////

// Fatal exit: terminate the simulation with a non-zero exit code, never returns.
// Implemented in start.S; used to fail fast (rather than spin) on unrecoverable
// runtime errors such as a heap out-of-memory.
__attribute__((noreturn)) void host_abort(uint64_t exit_code);

// Allocator init (L2 and L3)
int bingo_hemaia_system_mmap_init();

// Getters for heap managers
uint64_t bingo_get_l2_comm_buffer(uint8_t chip_id);
uint64_t bingo_get_l2_heap_manager(uint8_t chip_id);
uint64_t bingo_get_l3_heap_manager(uint8_t chip_id);
uint64_t bingo_get_l1_heap_manager(uint8_t chip_id, uint32_t cluster_id);

// Allocator API
uint64_t bingo_l1_alloc(uint8_t chip_id, uint32_t cluster_id, uint64_t size);
uint64_t bingo_l2_alloc(uint8_t chip_id, uint64_t size);
uint64_t bingo_l3_alloc(uint8_t chip_id, uint64_t size);
void bingo_l1_free(uint8_t chip_id, uint32_t cluster_id, uint64_t ptr);
void bingo_l2_free(uint8_t chip_id, uint64_t ptr);
void bingo_l3_free(uint8_t chip_id, uint64_t ptr);

/////////////////////////
// BINGO HW Scheduler //
/////////////////////////
void bingo_hw_scheduler_init(uint64_t dev_arg_base_addr, uint64_t dev_kernel_base_addr, uint32_t num_dev_tasks, uint64_t global_task_id_to_dev_task_id_base_addr, uint32_t num_total_tasks, uint64_t bingo_hw_scheduler_task_desc_list_base, uint32_t bingo_hw_scheduler_num_task_desc);

uint32_t bingo_hw_scheduler(uint64_t *host_arg_list, uint64_t *host_kernel_list, int32_t *global_task_id_to_host_task_id);
