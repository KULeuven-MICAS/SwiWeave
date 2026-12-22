// Copyright 2025 KU Leuven.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Fanchen Kong <fanchen.kong@kuleuven.be>

#define BINGO_RET_SUCC 0
#define BINGO_RET_EXIT 1
#define BINGO_RET_FAIL 2

inline bingo_hw_offload_unit_t *get_bingo_hw_offload_unit() {
    return (bingo_hw_offload_unit_t *)&(cls()->bingo_hw_offload_unit);
}

//================================================================================
// Data
//================================================================================
/**
 * @brief Pointer to the snax kernel table
 *
 */
extern uint32_t __snax_symtab_start;
extern uint32_t __snax_symtab_end;

//================================================================================
// Functions
//================================================================================
// This is the bingo hw offload manager function
// It will be used together with the bingo hw manager at the Quad Ctrl
// By using the hw manager, the granularity of offloading is down to the core level
// So each core will run the following function

// Before running this device function, the host will write two ptrs to the SoC CTRL
// One is the ptr to the arg_list, another is the ptr to the fn_list
// In the beginning of the bingo_hw_offload_manager(), it will read these two ptrs and store them locally
// Later when the device core obtains the task_id, it will check the two lists to get the function ptr and arg ptr

inline uint32_t read_bingo_hw_manager_ready_queue(){
    uint32_t task_id;
    asm volatile("csrr %0, 0x5fe" : "=r"(task_id));
    // Add a dummy dependency to force the CPU to wait for the read to finish
    asm volatile("beq %0, %0, 1f; 1:" :: "r"(task_id));
    return task_id;
}

inline void write_bingo_hw_manager_done_queue(uint32_t task_id){
    asm volatile("csrw 0x5ff, %0" : : "r"(task_id));
}

/**
 * @brief Initialize the bingo HW offload unit
 */
inline void bingo_hw_offload_init() {
    // Initialize the HW offload manager
    if (snrt_is_dm_core()) {
        // Now we can read the ptrs
        get_bingo_hw_offload_unit()->dev_arg_list_ptr = readw(quad_ctrl_arg_ptr_addr(snrt_cluster_idx()));
        get_bingo_hw_offload_unit()->dev_kernel_list_ptr = readw(quad_ctrl_kernel_ptr_addr(snrt_cluster_idx()));
        get_bingo_hw_offload_unit()->gid_to_dev_tid_list_ptr = readw(quad_ctrl_global_id_to_dev_id_addr(snrt_cluster_idx()));

    }
    // Make sure the bingo offload unit is reset by the DM core
    snrt_cluster_hw_barrier();
}

inline int32_t bingo_hw_offload_get_dev_task_id(uint32_t global_task_id){
    // Get the dev task id from the global task id
    return (int32_t)readw((uintptr_t)(get_bingo_hw_offload_unit()->gid_to_dev_tid_list_ptr + global_task_id * sizeof(uint32_t)));
}

inline uint32_t bingo_hw_offload_get_kernel_ptr(uint32_t dev_task_id){
    // Get the kernel ptr from the dev task id
    return readw((uintptr_t)(get_bingo_hw_offload_unit()->dev_kernel_list_ptr + dev_task_id * sizeof(uint32_t)));
}

inline uint32_t bingo_hw_offload_get_arg_ptr(uint32_t dev_task_id){
    // Get the arg ptr from the dev task id
    return readw((uintptr_t)(get_bingo_hw_offload_unit()->dev_arg_list_ptr + dev_task_id * sizeof(uint32_t)));
}

inline int32_t bingo_hw_offload_manager(){
    // Step 1: Get the arg_list and fn_list ptrs from the quad ctrl CFG
    uint32_t cur_arg_ptr;
    uint32_t cur_kernel_ptr;
    uint32_t cur_global_task_id;
    int32_t cur_dev_task_id;
    uint32_t kernel_return_value;
    uint32_t err = 0;
    bingo_hw_offload_init();
    // Published once before the startup barrier, immutable for this graph.
    const bingo_hw_offload_unit_t *unit = get_bingo_hw_offload_unit();
    const uintptr_t map_base = unit->gid_to_dev_tid_list_ptr;
    const uintptr_t arg_base = unit->dev_arg_list_ptr;
    const uintptr_t kernel_base = unit->dev_kernel_list_ptr;
    while(1){
        // Step 2: Reading the Ready Queue to get the task id
        // Using CSR to read the ready queue
        // 1. Blocking read
        cur_global_task_id = read_bingo_hw_manager_ready_queue();

        // 2. Then we get the dev task id from the global task id
        cur_dev_task_id = (int32_t)readw(map_base + sizeof(uint32_t) * cur_global_task_id);
        if (cur_dev_task_id == -1){
            err=1;
            break;
        }
        cur_arg_ptr = readw(arg_base + sizeof(uint32_t) * (uint32_t)cur_dev_task_id);
        cur_kernel_ptr = readw(kernel_base + sizeof(uint32_t) * (uint32_t)cur_dev_task_id);

        // 3. Execute the function
        kernel_return_value = ((uint32_t (*)(uint32_t))cur_kernel_ptr)(cur_arg_ptr);

        // 4. Write the Done queue to notify the bingo hw scheduler
        if (kernel_return_value == BINGO_RET_SUCC){
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            // THen keep reading the next ready task id
        } else if (kernel_return_value == BINGO_RET_EXIT){
            // Exit signal received from the kernel
            // There will be special kernel to return a 1 to exit the hw offload manager
            // Access the clint mutex to printf the error message
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            break;
        } else if (kernel_return_value == BINGO_RET_FAIL){
            // Other error code
            err = kernel_return_value;
            // Access the clint mutex to printf the error message
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            break;
        } else {
            // Unknown error code
            err = kernel_return_value;
            // Access the clint mutex to printf the error message
            write_bingo_hw_manager_done_queue(cur_global_task_id);
            break;
        }
    }
    return err;
}

inline int32_t bingo_offload_manager(){
    // First wait for the host to finish init
    while(readw(quad_ctrl_host_init_done_addr()) == 0){
            // wait for the host to finish init
    }
    uint32_t offload_type = readw(soc_ctrl_kernel_tab_scratch_addr(3));

    if (offload_type == 2){
        // Hardware offload
        return bingo_hw_offload_manager();
    } else {
        // Invalid offload type
        printf_safe("[Cluster %d] Error: Invalid offload type %d\r\n", snrt_cluster_idx(), offload_type);
        return -1;
    }
}
