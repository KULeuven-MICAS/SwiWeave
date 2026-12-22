"""Shared production DFG builders for one dynamic individual-expert slot."""


OPTIMIZED_STAGE_KERNELS = {
    "gather": "__snax_bingo_kernel_moe_dyn_opt_gather_s1",
    "s1_load": "__snax_bingo_kernel_moe_dyn_opt_load_s1_stage",
    "s1_config": "__snax_bingo_kernel_moe_dyn_opt_config_s1_block0",
    "s1_compute": "__snax_bingo_kernel_moe_dyn_opt_compute_s1_stage",
    "s2_prefetch": "__snax_bingo_kernel_moe_dyn_opt_prefetch_s2",
    "s2_compute": "__snax_bingo_kernel_moe_dyn_opt_compute_s2",
    "s3_load": "__snax_bingo_kernel_moe_dyn_opt_load_s3_stage",
    "s3_config": "__snax_bingo_kernel_moe_dyn_opt_config_s3_block0",
    "s3_compute": "__snax_bingo_kernel_moe_dyn_opt_compute_s3_stage",
    "s4_prefetch": "__snax_bingo_kernel_moe_dyn_opt_prefetch_s4",
    "s4_compute": "__snax_bingo_kernel_moe_dyn_opt_compute_s4",
    "store": "__snax_bingo_kernel_moe_dyn_opt_store_gather",
}


def dynamic_expert_gather_kernel():
    return OPTIMIZED_STAGE_KERNELS["gather"]


def _build_optimized_slot_chain(
    *,
    kernels,
    add_node,
    add_edge,
    add_descriptor_sequence,
    make_block_args,
    input_ready,
    dma_core_id,
    gemm_core_id,
    emit_s2_prefetch_task,
    s2pf_starts_after_s1_dma,
    label,
    execute_s1=True,
):
    """Build the production one-node-per-stage pipelined slot chain."""
    slot_args = make_block_args(0)
    block0_args = make_block_args(0)

    def unique(nodes):
        return tuple(dict.fromkeys(nodes))

    def add_predecessors(nodes, target):
        for predecessor in unique(nodes):
            add_edge(predecessor, target)

    if execute_s1:
        s1_load = add_node(
            dma_core_id,
            kernels["s1_load"],
            block0_args,
            label("S1_LOAD_STAGE"),
        )
        s1_config = add_node(
            gemm_core_id,
            kernels["s1_config"],
            block0_args,
            label("S1_CONFIG_BLOCK0_DURING_LOAD0"),
        )
        s1_compute = add_node(
            gemm_core_id,
            kernels["s1_compute"],
            block0_args,
            label("S1_COMPUTE_STAGE"),
        )
        add_edge(input_ready, s1_load)
        add_edge(input_ready, s1_config)
        add_edge(s1_config, s1_compute)
        # The producer and consumer must be issued in this order, but they
        # cannot have a completion dependency: load1 waits for compute0's
        # ready cookie.
        add_descriptor_sequence(s1_load, s1_compute)
        s1_done = (s1_load, s1_compute)
    else:
        s1_load = input_ready
        s1_config = input_ready
        s1_compute = input_ready
        s1_done = (input_ready,)

    if emit_s2_prefetch_task:
        if not execute_s1:
            raise ValueError("an emitted S2PF task requires an executed S1 stage")
        s2_prefetch = add_node(
            dma_core_id,
            kernels["s2_prefetch"],
            slot_args,
            label("S2_DOWN_PREFETCH"),
        )
        add_edge(s1_load, s2_prefetch)
        if not s2pf_starts_after_s1_dma:
            add_edge(s1_compute, s2_prefetch)
    else:
        # With no S2PF, or when early S2PF is fused into S1 load, S1-load
        # completion is the exact S2PF-completion event for later dependencies.
        s2_prefetch = s1_load

    s2_compute = add_node(
        gemm_core_id,
        kernels["s2_compute"],
        slot_args,
        label("S2_COMPUTE_REMAINDER"),
    )
    add_predecessors(s1_done, s2_compute)

    s3_ready = unique((s2_compute, s2_prefetch))
    s3_load = add_node(
        dma_core_id,
        kernels["s3_load"],
        block0_args,
        label("S3_LOAD_STAGE"),
    )
    s3_config = add_node(
        gemm_core_id,
        kernels["s3_config"],
        block0_args,
        label("S3_CONFIG_BLOCK0_DURING_LOAD0"),
    )
    s3_compute = add_node(
        gemm_core_id,
        kernels["s3_compute"],
        block0_args,
        label("S3_COMPUTE_STAGE"),
    )
    add_predecessors(s3_ready, s3_load)
    add_predecessors(s3_ready, s3_config)
    add_edge(s3_config, s3_compute)
    add_descriptor_sequence(s3_load, s3_compute)

    s4_prepare = add_node(
        dma_core_id,
        kernels["s4_prefetch"],
        slot_args,
        label("S4_PREFETCH_OR_PREPARE_STORE"),
    )
    add_edge(s3_load, s4_prepare)
    add_edge(s3_config, s4_prepare)

    s4_compute = add_node(
        gemm_core_id,
        kernels["s4_compute"],
        slot_args,
        label("S4_COMPUTE_REMAINDER"),
    )
    add_edge(s3_compute, s4_compute)

    store = add_node(
        dma_core_id, kernels["store"], slot_args, label("STORE_GATHER_NEXT")
    )
    add_edge(s4_compute, store)
    add_edge(s4_prepare, store)
    return {
        "store": store,
        "s1_load": s1_load,
        "s1_config": s1_config,
        "s1_compute": s1_compute,
        "s2_prefetch": s2_prefetch,
        "s2_compute": s2_compute,
        "s3_load": s3_load,
        "s3_compute": s3_compute,
        "s4_prepare": s4_prepare,
        "s4_compute": s4_compute,
    }


def build_dynamic_expert_slot_chain(
    *,
    add_node,
    add_edge,
    add_descriptor_sequence,
    make_block_args,
    input_ready,
    s1_block_count,
    s3_block_count,
    dma_core_id,
    gemm_core_id,
    emit_s2_prefetch_task,
    s2pf_starts_after_s1_dma,
    label_prefix="",
):
    """Build the routed-expert slot chain."""
    if s1_block_count <= 0 or s3_block_count <= 0:
        raise ValueError("dynamic MoE slot requires non-zero S1/S3 block counts")

    def label(name):
        return f"{label_prefix}_{name}" if label_prefix else name

    common = {
        "add_node": add_node,
        "add_edge": add_edge,
        "make_block_args": make_block_args,
        "input_ready": input_ready,
        "dma_core_id": dma_core_id,
        "gemm_core_id": gemm_core_id,
        "label": label,
    }
    return _build_optimized_slot_chain(
        **common,
        kernels=OPTIMIZED_STAGE_KERNELS,
        add_descriptor_sequence=add_descriptor_sequence,
        emit_s2_prefetch_task=emit_s2_prefetch_task,
        s2pf_starts_after_s1_dma=s2pf_starts_after_s1_dma,
    )
