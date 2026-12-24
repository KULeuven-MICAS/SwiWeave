// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>

// This is the host-side runtime for offloading to the clusters
#include "libbingo/bingo_api.h"
#include <stddef.h>  // size_t
#include <stdlib.h>  // NULL
#include <stdio.h>
#include "heterogeneous_runtime.h"

// Non-zero exit code reported when a heap allocation cannot be satisfied. A
// failed alloc is unrecoverable (every caller uses the result as a pointer
// without checking), so we fail fast via host_abort() instead of returning 0
// and letting the caller spin/scribble on a NULL address.
#define BINGO_EXIT_OOM 1UL
///////////////////////////
// Memory Allocator API  //
///////////////////////////

int bingo_hemaia_system_mmap_init(){
    // comm_buffer assignment: Begin from SPM_NARROW_BASE_ADDR and initialize to zero
    uint64_t comm_buffer = chiplet_addr_transform(SPM_NARROW_BASE_ADDR);
    // L2 heap init
    // Start addr is the spm narrow
    // Size is half of the narrow spm
    // The rest is leave to stack
    uint64_t l2_heap_start = ALIGN_UP(comm_buffer + sizeof(comm_buffer_t), BINGO_HEAP_ALIGNMENT);
    uint64_t l2_heap_size = ALIGN_UP(NARROW_SPM_SIZE / 2, BINGO_HEAP_ALIGNMENT);
    uint64_t l2_heap_manager = bingoHeapInit(l2_heap_start, l2_heap_size);
    if(l2_heap_manager==0UL) {
        printf("Error when initializing L2 heap. \r\n");
        return -1;
    }
    // L3 heap init
    // Start addr is the l3 heap start symbol aligned to 1KB
    // Size is from l3 heap start to wide spm end aligned down 1KB
    uint64_t l3_heap_start = ALIGN_UP(chiplet_addr_transform((uint64_t)(&__l3_heap_start)), SPM_WIDE_ALIGNMENT);
    uint64_t l3_heap_size = ALIGN_DOWN(chiplet_addr_transform((uint64_t)(&__wide_spm_end)-SPM_WIDE_ALIGNMENT), SPM_WIDE_ALIGNMENT) - l3_heap_start;
    uint64_t l3_heap_manager = bingoHeapInit(l3_heap_start, l3_heap_size);
    if(l3_heap_manager==0UL) {
        printf("Error when initializing L3 heap.\r\n");
        return -1;
    }
    return 0;
}

uint64_t bingo_get_l1_heap_manager(uint8_t chip_id, uint32_t cluster_id){
    // Notice the l1 heap is init by the cluster at the start of the TCDM of each cluster
    // The L1 heap is initialized by the device at the start of each cluster's TCDM.
    // Both 32-bit (Snitch) and 64-bit (CVA6) cores share the same BingoHeapInstance.
    return chiplet_addr_transform_full(chip_id, (uint64_t)cluster_tcdm_start_addr(cluster_id));
}

uint64_t bingo_get_l2_comm_buffer(uint8_t chip_id){
    return chiplet_addr_transform_full(chip_id, (uintptr_t)SPM_NARROW_BASE_ADDR);
}

uint64_t bingo_get_l3_heap_manager(uint8_t chip_id){
    return chiplet_addr_transform_full(chip_id, ALIGN_UP(chiplet_addr_transform((uint64_t)(&__l3_heap_start)), SPM_WIDE_ALIGNMENT));
}

uint64_t bingo_get_l2_heap_manager(uint8_t chip_id){
    return chiplet_addr_transform_full(chip_id, ALIGN_UP((uintptr_t)SPM_NARROW_BASE_ADDR + sizeof(comm_buffer_t), BINGO_HEAP_ALIGNMENT));
}

uint64_t bingo_l1_alloc(uint8_t chip_id, uint32_t cluster_id, uint64_t size){
    uint64_t results = bingoHeapMalloc(bingo_get_l1_heap_manager(chip_id, cluster_id), size);
    if (results==0UL) {
        printf_safe("Chip(%x, %x): [Host] L1 malloc failed for size %d on cluster %d\r\n", get_current_chip_loc_x(), get_current_chip_loc_y(), size, cluster_id);
        BingoHeapDiagnostics *diag = (BingoHeapDiagnostics *)(uintptr_t)bingoHeapGetDiagnostics(bingo_get_l1_heap_manager(chip_id, cluster_id));
        printf_safe("  L1 heap diag: capacity=%lu, allocated=%lu, peak_allocated=%lu, peak_request_size=%lu, oom_count=%lu\r\n",
               diag->capacity, diag->allocated, diag->peak_allocated, diag->peak_request_size, diag->oom_count);
        host_abort(BINGO_EXIT_OOM);
    }
    return results;
}

uint64_t bingo_l2_alloc(uint8_t chip_id, uint64_t size){
    uint64_t results = bingoHeapMalloc(bingo_get_l2_heap_manager(chip_id), size);
    if (results==0UL) {
        printf_safe("Chip(%x, %x): [Host] L2 malloc failed for size %d\r\n", get_current_chip_loc_x(), get_current_chip_loc_y(), size);
        BingoHeapDiagnostics *diag = (BingoHeapDiagnostics *)(uintptr_t)bingoHeapGetDiagnostics(bingo_get_l2_heap_manager(chip_id));
        printf_safe("  L2 heap diag: capacity=%lu, allocated=%lu, peak_allocated=%lu, peak_request_size=%lu, oom_count=%lu\r\n",
               diag->capacity, diag->allocated, diag->peak_allocated, diag->peak_request_size, diag->oom_count);
        host_abort(BINGO_EXIT_OOM);
    }
    return results;
}

uint64_t bingo_l3_alloc(uint8_t chip_id, uint64_t size){
    uint64_t results = bingoHeapMalloc(bingo_get_l3_heap_manager(chip_id), size);
    if (results==0UL) {
        printf_safe("Chip(%x, %x): [Host] L3 malloc failed for size %d\r\n", get_current_chip_loc_x(), get_current_chip_loc_y(), size);
        BingoHeapDiagnostics *diag = (BingoHeapDiagnostics *)(uintptr_t)bingoHeapGetDiagnostics(bingo_get_l3_heap_manager(chip_id));
        printf_safe("  L3 heap diag: capacity=%lu, allocated=%lu, peak_allocated=%lu, peak_request_size=%lu, oom_count=%lu\r\n",
               diag->capacity, diag->allocated, diag->peak_allocated, diag->peak_request_size, diag->oom_count);
        host_abort(BINGO_EXIT_OOM);
    }
    return results;
}

void bingo_l1_free(uint8_t chip_id, uint32_t cluster_id, uint64_t ptr){
    bingoHeapFree(bingo_get_l1_heap_manager(chip_id, cluster_id), ptr);
}

void bingo_l2_free(uint8_t chip_id, uint64_t ptr){
    bingoHeapFree(bingo_get_l2_heap_manager(chip_id), ptr);
}

void bingo_l3_free(uint8_t chip_id, uint64_t ptr){
    bingoHeapFree(bingo_get_l3_heap_manager(chip_id), ptr);
}

uint32_t bingo_hw_scheduler_get_global_task_id(){
    return readw((uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_host_ready_done_queue_addr()));
}
void bingo_hw_scheduler_write_done_queue(uint32_t global_task_id){
    writew(global_task_id, (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_host_ready_done_queue_addr()));
}

int32_t bingo_hw_scheduler_get_host_task_id(int32_t* global_task_id_to_host_task_id, uint32_t global_task_id){
    return global_task_id_to_host_task_id[global_task_id];
}

int64_t* bingo_hw_scheduler_get_host_arg(int64_t* host_arg_list_base, uint32_t host_task_id){
    return &host_arg_list_base[host_task_id];
}

int64_t* bingo_hw_scheduler_get_host_kernel(int64_t* host_kernel_list_base, uint32_t host_task_id){
    return &host_kernel_list_base[host_task_id];
}

void bingo_hw_scheduler_init_pm(){
    // Init the power manager
    // We need to prepare the following registers:
    // 1. quad_ctrl_idle_power_level_addr: set to the desired power level for idle state
    // For simulation we can set to roughly 1/4 of the normal speed (6)
    writew(25,                           (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_idle_power_level_addr()));
    // 2. quad_ctrl_norm_power_level_addr: set to the desired power level for normal state
    // For simulation the default value is 6
    // This is due to the 4Ghz PLL divided by 16 gives
    // For chip testing, we should choose another value derived from the 4Ghz PLL
    writew(6,                             (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_norm_power_level_addr()));
    // 3. quad_ctrl_pm_base_hi_addr: set to the high 32 bits of the power manager base address
    uint64_t CLK_CONTROLLER_ADDR = chiplet_addr_transform(HEMAIA_CLK_RST_CONTROLLER_BASE_ADDR);
    writew((uint32_t)(CLK_CONTROLLER_ADDR>>32),       (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_pm_base_hi_addr()));
    // 4. quad_ctrl_pm_base_lo_addr: set to the low 32 bits of the power manager base address
    writew((uint32_t)(CLK_CONTROLLER_ADDR),           (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_pm_base_lo_addr()));
    // 5. quad_ctrl_core_power_domain_addr: set to the core power domain
    // First iterate the cores and then clusters
    // cluster 0 core0, cluster 0 core1 cluster 0 core2, cluster 1 core 1
    // From the hardware design, we have the following power domain mapping:
    // Domain 0: Host core
    // Domain 1: Cluster 0
    // Domain 2: Cluster 1
    // ...
    // At most we have 32 domains (0-31)
    // However, we put the host core to the core 2 of cluster 0
    // and we not want to change the host core domain
    // So we need to special case the host core here
    uint32_t core_power_domain;
    uint32_t idx;
    for (uint32_t cluster = 0; cluster < N_CLUSTERS_PER_CHIPLET; cluster++){
        for (uint32_t core = 0; core < N_CORES_PER_CLUSTER + 1; core++){ // +1 for the host core
            idx = cluster * (N_CORES_PER_CLUSTER + 1) + core;
            if (cluster == 0 && core == 2){
                // Host core, do not change its power domain
                // In Bingo HW scheduler, it will read this value and compare it with the 32
                // to decide whether this is a valid domain or not
                // We set to 99 to indicate it is invalid
                core_power_domain = 99;
            } else {
                core_power_domain = cluster + 1; // Cluster i
            }
            writew(core_power_domain, (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_core_power_domain_addr(idx)));
        }
    }
    // 6. quad_ctrl_enable_idle_pm_addr: set to 1 to enable idle power management
    writew(1,                             (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_enable_idle_pm_addr()));
    asm volatile("fence" ::: "memory");
}

// The task will be initized directly on a .h file generated from the mini compiler
// So the whole scheduling process will be handled by the hardware scheduler
// The host-side work is just in the begining to write the task_list_ptr and #num_tasks to the quad ctrl reg
// Then the HW scheduler will read the task list from the memory and schedule the tasks
// The Host core will also hooked with th ARA core for the simd
// So its work is just to read the ready queue and write to the done queue when the simd is done
void bingo_hw_scheduler_init(uint64_t dev_arg_base_addr, uint64_t dev_kernel_base_addr, uint32_t num_dev_tasks, uint64_t global_task_id_to_dev_task_id_base_addr, uint32_t num_total_tasks, uint64_t bingo_hw_scheduler_task_desc_list_base, uint32_t bingo_hw_scheduler_num_task_desc){
    // We need to set the soc_ctrl_kernel_tab_scratch_addr(3) to 2 to indicate we are using the HW scheduler
    // See target/sw/device/runtime/src/bingo.h for details
    writew(2, (uintptr_t)chiplet_addr_transform((uint64_t)soc_ctrl_kernel_tab_scratch_addr(3)));
    // For the dev_arg_base_addr, dev_kernel_base_addr, global_task_id_to_dev_task_id_base_addr
    // We use those list when we get a globak task id and need to get the arg/kernel ptr for the device
    // The host core will write those list to the clusters' TCDM to let the device access them directly
    // instead of going to the main memory
    // Essentially we are doing the SW Cache here for the device to reduce the main memory access

    // Assign the space in the clusters TCDM for those lists
    for (uint32_t i = 0; i < N_CLUSTERS_PER_CHIPLET; i++)
    {
        // Allocate space in the cluster's L1 for those lists
        uint64_t ptr_dev_arg_base = bingo_l1_alloc(get_current_chip_id(), i, num_dev_tasks * sizeof(uint32_t));
        uint64_t ptr_dev_kernel_base = bingo_l1_alloc(get_current_chip_id(), i, num_dev_tasks * sizeof(uint32_t));
        uint64_t ptr_global_id_to_dev_id_base = bingo_l1_alloc(get_current_chip_id(), i, num_total_tasks * sizeof(int32_t));
        // Copy the data using soc dma
        // Copy dev arg list
        sys_dma_blk_memcpy(get_current_chip_id(),
                            ptr_dev_arg_base,
                            (uint64_t)chiplet_addr_transform_full(get_current_chip_id(), dev_arg_base_addr),
                            num_dev_tasks * sizeof(uint32_t));
        // Copy dev kernel list
        sys_dma_blk_memcpy(get_current_chip_id(),
                            ptr_dev_kernel_base,
                            (uint64_t)chiplet_addr_transform_full(get_current_chip_id(), dev_kernel_base_addr),
                            num_dev_tasks * sizeof(uint32_t));
        // Copy global task id to dev task id list
        sys_dma_blk_memcpy(get_current_chip_id(),
                            ptr_global_id_to_dev_id_base,
                            (uint64_t)chiplet_addr_transform_full(get_current_chip_id(), global_task_id_to_dev_task_id_base_addr),
                            num_total_tasks * sizeof(int32_t));
        writew(ptr_dev_arg_base,                 (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_arg_ptr_addr(i)));
        writew(ptr_dev_kernel_base,              (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_kernel_ptr_addr(i)));
        writew(ptr_global_id_to_dev_id_base, (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_global_id_to_dev_id_addr(i)));
    }
    // Init the power manager
    bingo_hw_scheduler_init_pm();
    // Init the task desc list base and num tasks
    writew(bingo_hw_scheduler_task_desc_list_base>>32,       (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_task_desc_base_hi_addr()));
    writew((uint32_t)bingo_hw_scheduler_task_desc_list_base, (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_task_desc_base_lo_addr()));
    writew(bingo_hw_scheduler_num_task_desc,                     (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_num_task_addr()));
    // Start the HW scheduler to load the task list
    writew(1,                             (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_start_bingo_hw_manager_addr()));
    // Tell the device that the host init is done
    writew(1,                             (uintptr_t)chiplet_addr_transform((uint64_t)quad_ctrl_host_init_done_addr()));
    asm volatile("fence" ::: "memory");
}

uint32_t bingo_hw_scheduler(uint64_t* host_arg_list, uint64_t* host_kernel_list, int32_t* global_task_id_to_host_task_id){
    uint32_t current_global_task_id;
    int32_t current_host_task_id;
    uint64_t current_arg_ptr;
    uint64_t current_kernel_ptr;
    uint64_t kernel_return_value;
    uint32_t err=0;
    while (1) {
        // 1. First read the ready queue
        current_global_task_id = bingo_hw_scheduler_get_global_task_id();
        // 2. Then we get the host task id from the global task id
        current_host_task_id = bingo_hw_scheduler_get_host_task_id(global_task_id_to_host_task_id, current_global_task_id);
        if (current_host_task_id == -1){
            err=1;
            break;
        }
        // Then get the task arg and fn ptr from the task list
        current_arg_ptr = *bingo_hw_scheduler_get_host_arg(host_arg_list, current_host_task_id);
        current_kernel_ptr = *bingo_hw_scheduler_get_host_kernel(host_kernel_list, current_host_task_id);
        // 3. Then run the host kernel
        kernel_return_value = ((uint64_t (*)(uint64_t))current_kernel_ptr)(current_arg_ptr);

        // 4. Finally write back to the done queue
        if (kernel_return_value == BINGO_RET_SUCC){
            // The normal case, write back to the done queue
            bingo_hw_scheduler_write_done_queue(current_global_task_id);
        } else if (kernel_return_value == BINGO_RET_EXIT){
            // The host exit task should be the last task
            break;
        } else if (kernel_return_value == BINGO_RET_FAIL){
            // Error case
            err = kernel_return_value;
            break;
        } else {
            // Unknown return value
            err = kernel_return_value;
            break;
        }
    }
    return err;
}
