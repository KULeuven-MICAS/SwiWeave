// Fanchen Kong <fanchen.kong@kuleuven.be>
#pragma once
#include <stdint.h>
#define __HOST_BINGO_KERNEL_ARGS_DEFINE typedef struct __attribute__((packed, aligned(8)))

// NOTE: Every host kernel args struct has `scratchpad_ptr` as its LAST field.
// The kernel reads it to access its own bingo_kernel_scratchpad_t.

__HOST_BINGO_KERNEL_ARGS_DEFINE __host_bingo_kernel_exit_args {
    uint64_t exit_code;
    uint64_t scratchpad_ptr;
} __host_bingo_kernel_exit_args_t;

__HOST_BINGO_KERNEL_ARGS_DEFINE __host_bingo_kernel_entry_args {
    uint64_t start_cc_reg_addr;
    uint64_t scratchpad_ptr;
} __host_bingo_kernel_entry_args_t;


__HOST_BINGO_KERNEL_ARGS_DEFINE __host_bingo_kernel_idma_args {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint64_t size;        // in Bytes
    uint64_t scratchpad_ptr;
} __host_bingo_kernel_idma_args_t;

__HOST_BINGO_KERNEL_ARGS_DEFINE __host_bingo_kernel_moe_router_schedule_args {
    uint64_t total_tokens;
    uint64_t hardware_output_buffer_addr;
    uint64_t global_indices_out_addr;
    uint64_t global_scores_out_addr;
    uint64_t expert_token_counts_out_addr;
    uint64_t expert_token_refs_addr;
    uint64_t max_tokens_per_expert;
    uint64_t expert_number_each_layer;
    uint64_t individual_expert_number_k;
    uint64_t scratchpad_ptr;
} __host_bingo_kernel_moe_router_schedule_args_t;

// MoEPrepare ABI:
//   counts/CAM -> RTL scheduler -> direct L3 stage args.
__HOST_BINGO_KERNEL_ARGS_DEFINE __host_bingo_kernel_moe_prepare_request_args {
    uint64_t expert_token_counts_addr;
    uint64_t cam_state_addr;
    uint64_t n_experts;
    uint64_t runtime_state_addr;
    uint64_t c2_stage_base;
    uint64_t c3_stage_base;
    uint64_t dynamic_arg_slot_bytes;
    uint64_t c2_l1_a;
    uint64_t c2_l1_d;
    uint64_t c2_l1_down_d;
    uint64_t c3_l1_a;
    uint64_t c3_l1_d;
    uint64_t c3_l1_down_d;
    uint64_t max_tokens_per_expert;
    uint64_t scratchpad_ptr;
} __host_bingo_kernel_moe_prepare_request_args_t;

// MoEExecute ABI:
//   sync runtime_state and flush active stage args to L1.
__HOST_BINGO_KERNEL_ARGS_DEFINE __host_bingo_kernel_moe_execute_args {
    // Per-batch hot prefix. Keep the fields touched by the pure-HW Execute
    // node contiguous so one cache line supplies its state and DMA operands.
    uint64_t runtime_state_addr;
    uint64_t c2_active_state_l1_addr; // contiguous runtime block base
    uint64_t c3_active_state_l1_addr; // contiguous runtime block base
    uint64_t c2_stage_base;           // L3 contiguous runtime block base
    uint64_t c3_stage_base;           // L3 contiguous runtime block base
    uint64_t dynamic_arg_slot_bytes;
    uint64_t expert_token_refs_addr;  // L3 scheduler output
    uint64_t c2_token_refs_l1_addr;
    uint64_t c3_token_refs_l1_addr;
    uint64_t token_refs_bytes;
    uint64_t scratchpad_ptr;
} __host_bingo_kernel_moe_execute_args_t;
