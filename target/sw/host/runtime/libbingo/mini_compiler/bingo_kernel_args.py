# Fanchen Kong <fanchen.kong@kuleuven.be>
from abc import ABC, abstractmethod
from typing import Union, Dict, Optional
from bingo_mem_handle import BingoMemAlloc, BingoMemSymbol, BingoMemFixedAddr
from bingo_helpers import _check_xdma_size_aligned

class BingoKernelArgs(ABC):
    """
    Abstract base class for Kernel Arguments.
    Subclasses define the specific arguments for each kernel type and how they map to C structs.
    """

    # Optional: the C dispatcher this args struct pairs with. When set on a
    # subclass, BingoNode infers `kernel_name` from the args if none is given.
    KERNEL_NAME: Optional[str] = None

    # Internal: set by the compiler during C emission, not by users.
    _scratchpad_c_expr: str = None    # C expr for this kernel's scratchpad pointer
    _gating_sp_c_expr: str = None     # C expr for gating kernel's scratchpad (SW guard)
    _cond_node_index: int = None         # This expert's index in the activation array

    def get_c_field_assignments_with_scratchpad(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        """Return field assignments including SW guard + scratchpad fields.

        For device kernels (uint32_t fields): gating_sp_addr, cond_node_index, scratchpad_ptr
        For host kernels (uint64_t fields): scratchpad_ptr only (host kernels don't need SW guard)
        The compiler sets _gating_sp_c_expr/_cond_node_index/_scratchpad_c_expr before calling this.
        """
        assignments = self.get_c_field_assignments(handle_name_map)
        # SW guard fields — only for device kernels (struct name starts with __snax)
        # Host kernel structs don't have gating_sp_addr/cond_node_index fields.
        is_device = self.get_struct_name().startswith("__snax")
        if is_device:
            if self._gating_sp_c_expr is not None:
                assignments["gating_sp_addr"] = self._gating_sp_c_expr
            else:
                assignments["gating_sp_addr"] = "0"
            if self._cond_node_index is not None:
                assignments["cond_node_index"] = str(self._cond_node_index)
            else:
                assignments["cond_node_index"] = "0"
        # Scratchpad pointer (always last field, both host and device)
        if self._scratchpad_c_expr is not None:
            assignments["scratchpad_ptr"] = self._scratchpad_c_expr
        return assignments

    @abstractmethod
    def get_struct_name(self) -> str:
        """Returns the C struct type definition name (e.g. __snax_kernel_dummy_args_t)"""
        pass

    @abstractmethod
    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        """
        Returns a dict of { c_field_name : c_value_string }.
        This allows the generator to emit:
        args_ptr->c_field_name = c_value_string;
        """
        pass

    def _process_addr(self, val: Union[int, BingoMemAlloc, BingoMemSymbol, BingoMemFixedAddr], base_name: str, assignments: Dict[str, str], handle_name_map: Dict[BingoMemAlloc, str], split_64bit: bool = True, as_64bit: bool = False):
        """
        Helper to generate address fields for a handle or integer address.

        Args:
            val: The value to process (int, handle, symbol, or absolute addr).
            base_name: The base name of the C struct field (e.g., "src_addr").
            assignments: The dictionary to populate with C field assignments.
            handle_name_map: Map from handle objects to their C variable names.
            split_64bit: If True, splits 64-bit address into Lo/Hi 32-bit fields.
                         e.g. src_addr_lo, src_addr_hi
            as_64bit: If True (and split_64bit=False), treats the field as a single uint64_t.
                      If False (and split_64bit=False), treats it as uint32_t.

        Examples:
            1. split_64bit=True (Default)
               => base_name_lo = (uint32_t)val
               => base_name_hi = (uint32_t)(val >> 32)

            2. split_64bit=False, as_64bit=False
               => base_name = (uint32_t)val

            3. split_64bit=False, as_64bit=True
               => base_name = (uint64_t)val
        """
        if isinstance(val, BingoMemAlloc):
            if val in handle_name_map:
                c_var = handle_name_map[val]
                offset_op = f" + {val.offset}" if val.offset != 0 else ""
                c_expr = f"{c_var}{offset_op}" if not offset_op else f"({c_var}{offset_op})"
                if not offset_op:
                    c_expr = c_var
                if split_64bit:
                    assignments[f"{base_name}_lo"] = f"(uint32_t){c_expr}"
                    assignments[f"{base_name}_hi"] = f"(uint32_t)({c_expr} >> 32)"
                elif as_64bit:
                    assignments[base_name] = f"(uint64_t){c_expr}"
                else:
                    assignments[base_name] = f"(uint32_t){c_expr}"
            else:
                 # Should not happen if handles are collected correctly before code gen
                if split_64bit:
                    assignments[f"{base_name}_lo"] = f"(uint32_t)0 /* UNREF_HANDLE: {val.name} */"
                    assignments[f"{base_name}_hi"] = f"(uint32_t)0"
                elif as_64bit:
                    assignments[base_name] = f"(uint64_t)0 /* UNREF_HANDLE: {val.name} */"
                else:
                    assignments[base_name] = f"(uint32_t)0 /* UNREF_HANDLE: {val.name} */"
        elif isinstance(val, BingoMemSymbol):
            c_var = val.symbol_name
            offset_op = f" + {val.offset}" if val.offset != 0 else ""

            # 1. Base expression: Cast symbol to uintptr_t and apply offset
            base_expr = f"(uintptr_t){c_var}{offset_op}"

            # 2. Apply transformation (chiplet_addr_transform)
            # Wrap with transformation function, casting input to uint64_t as commonly required
            final_expr = f"chiplet_addr_transform((uint64_t)({base_expr}))"

            # 3. Cast to final destination type/width
            if split_64bit:
                assignments[f"{base_name}_lo"] = f"(uint32_t)({final_expr})"
                assignments[f"{base_name}_hi"] = f"(uint32_t)(({final_expr}) >> 32)"
            elif as_64bit:
                assignments[base_name] = f"(uint64_t)({final_expr})"
            else:
                assignments[base_name] = f"(uint32_t)({final_expr})"
        elif isinstance(val, BingoMemFixedAddr):
            addr = val.address
            if split_64bit:
                assignments[f"{base_name}_lo"] = f"(uint32_t)0x{addr:x}"
                assignments[f"{base_name}_hi"] = f"(uint32_t)(0x{addr:x} >> 32)"
            elif as_64bit:
                assignments[base_name] = f"(uint64_t)0x{addr:x}"
            else:
                assignments[base_name] = f"(uint32_t)0x{addr:x}"
        else:
            if split_64bit:
                assignments[f"{base_name}_lo"] = f"(uint32_t){val}"
                assignments[f"{base_name}_hi"] = f"(uint32_t)({val} >> 32)"
            elif as_64bit:
                assignments[base_name] = f"(uint64_t){val}"
            else:
                assignments[base_name] = f"(uint32_t){val}"

class SnaxBingoKernelIdma1dCopyArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int], size: int):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.size = size

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_idma_1d_copy_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["size"] = str(self.size)
        return assignments

class SnaxBingoKernelMoeRouterGemmS0Args(BingoKernelArgs):
    def __init__(
        self,
        input_A_addr: Union[BingoMemAlloc, int],
        input_B0_addr: Union[BingoMemAlloc, int],
        input_B1_addr: Union[BingoMemAlloc, int],
        output_D0_addr: Union[BingoMemAlloc, int],
        output_D1_addr: Union[BingoMemAlloc, int],
        M: int,
        K: int,
        N: int,
        rescale_mult: int,
        rescale_shift: int,
    ):
        self.input_A_addr = input_A_addr
        self.input_B0_addr = input_B0_addr
        self.input_B1_addr = input_B1_addr
        self.output_D0_addr = output_D0_addr
        self.output_D1_addr = output_D1_addr
        self.M = M
        self.K = K
        self.N = N
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_router_gemm_s0_args_t"

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        for field in (
            "input_A_addr",
            "input_B0_addr",
            "input_B1_addr",
            "output_D0_addr",
            "output_D1_addr",
        ):
            self._process_addr(
                getattr(self, field), field, assignments, handle_name_map,
                split_64bit=False,
            )
        assignments["M"] = str(self.M)
        assignments["K"] = str(self.K)
        assignments["N"] = str(self.N)
        assignments["rescale_mult"] = str(self.rescale_mult)
        assignments["rescale_shift"] = str(self.rescale_shift)
        return assignments

class SnaxBingoKernelDualVcL15MoeFullArgs(BingoKernelArgs):
    """Args for __snax_bingo_kernel_dual_vc_l15_moe_full.

    arg[0] shape_cfg_addr: uint32_t TCDM address of the 91-word L15 config
    arg[1] tcdm_base:      uint32_t TCDM base of the L15 layout region
    arg[2] rescale_mult, arg[3] rescale_shift
    """

    def __init__(
        self,
        shape_cfg_addr: Union[BingoMemAlloc, "BingoMemSymbol", int, str],
        tcdm_base: Union[BingoMemAlloc, int],
        rescale_mult: int,
        rescale_shift: int,
    ):
        self.shape_cfg_addr = shape_cfg_addr
        self.tcdm_base = tcdm_base
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_dual_vc_l15_moe_full_args_t"

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        self._process_addr(
            self.shape_cfg_addr,
            "shape_cfg_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
        )
        self._process_addr(
            self.tcdm_base, "tcdm_base", assignments, handle_name_map, split_64bit=False
        )
        assignments["rescale_mult"] = str(self.rescale_mult)
        assignments["rescale_shift"] = str(self.rescale_shift)
        return assignments

class SnaxBingoKernelMoeStageWeightPair2dArgs(BingoKernelArgs):
    def __init__(
        self, src0_addr, src1_addr, dst0_addr, dst1_addr,
        bytes_per_block: int, block_count: int, binding: int,
        phase_xor: int = 0,
    ):
        self.src0_addr = src0_addr
        self.src1_addr = src1_addr
        self.dst0_addr = dst0_addr
        self.dst1_addr = dst1_addr
        self.bytes_per_block = bytes_per_block
        self.block_count = block_count
        self.binding = binding
        self.phase_xor = phase_xor

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_stage_weight_pair_2d_args_t"

    def get_c_field_assignments(self, handle_name_map):
        assignments = {}
        for field in ("src0_addr", "src1_addr"):
            self._process_addr(
                getattr(self, field), field, assignments, handle_name_map,
                split_64bit=False, as_64bit=True,
            )
        for field in ("dst0_addr", "dst1_addr"):
            self._process_addr(
                getattr(self, field), field, assignments, handle_name_map,
                split_64bit=False,
            )
        assignments["bytes_per_block"] = str(self.bytes_per_block)
        assignments["block_count"] = str(self.block_count)
        assignments["binding"] = str(self.binding)
        assignments["phase_xor"] = str(self.phase_xor)
        return assignments

class SnaxBingoKernelMoeDynamicExpertBlockArgs(BingoKernelArgs):
    def __init__(
        self,
        task_arg_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        static_arg_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        pipeline_ctrl_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        block_idx: int,
    ):
        self.task_arg_addr = task_arg_addr
        self.static_arg_addr = static_arg_addr
        self.pipeline_ctrl_addr = pipeline_ctrl_addr
        self.block_idx = block_idx

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_dynamic_expert_block_args_t"

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        self._process_addr(
            self.task_arg_addr,
            "task_arg_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
        )
        self._process_addr(
            self.static_arg_addr,
            "static_arg_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
        )
        self._process_addr(
            self.pipeline_ctrl_addr,
            "pipeline_ctrl_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
        )
        assignments["block_idx"] = str(self.block_idx)
        return assignments

class SnaxBingoKernelMoeInitOutputGapsArgs(BingoKernelArgs):
    """One-time initialization for L15 row gaps skipped by Mode-1 writers."""

    def __init__(
        self,
        output_base: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        row_payload_bytes: int,
        row_stride_bytes: int,
        rows: int,
    ):
        self.output_base = output_base
        self.row_payload_bytes = row_payload_bytes
        self.row_stride_bytes = row_stride_bytes
        self.rows = rows

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_init_output_gaps_args_t"

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        self._process_addr(
            self.output_base,
            "output_base",
            assignments,
            handle_name_map,
            split_64bit=False,
        )
        assignments["row_payload_bytes"] = str(self.row_payload_bytes)
        assignments["row_stride_bytes"] = str(self.row_stride_bytes)
        assignments["rows"] = str(self.rows)
        return assignments

class SnaxBingoKernelXdma1dCopyArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int], size: int):
        _check_xdma_size_aligned(size, "SnaxBingoKernelXdma1dCopyArgs")
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.size = size

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_1d_copy_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["size"] = str(self.size)
        return assignments

class HostBingoKernelMoERouterScheduleArgs(BingoKernelArgs):
    def __init__(
        self,
        total_tokens: int,
        hardware_output_buffer_addr: Union[BingoMemAlloc, str, int],
        global_indices_out_addr: Union[BingoMemAlloc, str, int],
        global_scores_out_addr: Union[BingoMemAlloc, str, int],
        expert_number_each_layer: int,
        individual_expert_number_k: int,
        mesh_row: int,
        mesh_col: int,
        router_m1: int,
        router_n1: int,
        expert_token_counts_out_addr: Union[BingoMemAlloc, str, int] = 0,
        expert_token_refs_addr: Union[BingoMemAlloc, str, int] = 0,
        max_tokens_per_expert: int = 0,
    ):
        self.total_tokens = total_tokens
        self.hardware_output_buffer_addr = hardware_output_buffer_addr
        self.global_indices_out_addr = global_indices_out_addr
        self.global_scores_out_addr = global_scores_out_addr
        self.expert_token_counts_out_addr = expert_token_counts_out_addr
        self.expert_token_refs_addr = expert_token_refs_addr
        self.max_tokens_per_expert = max_tokens_per_expert
        self.expert_number_each_layer = expert_number_each_layer
        self.individual_expert_number_k = individual_expert_number_k
        self.mesh_row = mesh_row
        self.mesh_col = mesh_col
        self.router_m1 = router_m1
        self.router_n1 = router_n1

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_moe_router_schedule_args_t"

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        assignments["total_tokens"] = str(self.total_tokens)
        self._process_addr(
            self.hardware_output_buffer_addr,
            "hardware_output_buffer_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.global_indices_out_addr,
            "global_indices_out_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.global_scores_out_addr,
            "global_scores_out_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.expert_token_counts_out_addr,
            "expert_token_counts_out_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.expert_token_refs_addr,
            "expert_token_refs_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        assignments["max_tokens_per_expert"] = str(self.max_tokens_per_expert)
        assignments["expert_number_each_layer"] = str(self.expert_number_each_layer)
        assignments["individual_expert_number_k"] = str(self.individual_expert_number_k)
        return assignments

class HostBingoKernelMoEPrepareRequestArgs(BingoKernelArgs):
    def __init__(
        self,
        expert_token_counts_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        cam_state_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        expert_token_refs_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        n_experts: int,
        topk_indices_l3: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        M_total: int,
        top_k: int,
        runtime_state_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c2_stage_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c3_stage_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        dynamic_arg_slot_bytes: int = 0,
        c2_l1_a: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c2_l1_d: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c2_l1_down_d: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c3_l1_a: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c3_l1_d: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c3_l1_down_d: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        max_tokens_per_expert: int = 0,
    ):
        self.expert_token_counts_addr = expert_token_counts_addr
        self.cam_state_addr = cam_state_addr
        self.expert_token_refs_addr = expert_token_refs_addr
        self.n_experts = n_experts
        self.topk_indices_l3 = topk_indices_l3
        self.M_total = M_total
        self.top_k = top_k
        self.runtime_state_addr = runtime_state_addr
        self.c2_stage_base = c2_stage_base
        self.c3_stage_base = c3_stage_base
        self.dynamic_arg_slot_bytes = dynamic_arg_slot_bytes
        self.c2_l1_a = c2_l1_a
        self.c2_l1_d = c2_l1_d
        self.c2_l1_down_d = c2_l1_down_d
        self.c3_l1_a = c3_l1_a
        self.c3_l1_d = c3_l1_d
        self.c3_l1_down_d = c3_l1_down_d
        self.max_tokens_per_expert = max_tokens_per_expert

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_moe_prepare_request_args_t"

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        self._process_addr(
            self.expert_token_counts_addr,
            "expert_token_counts_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.cam_state_addr,
            "cam_state_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        assignments["n_experts"] = str(self.n_experts)
        self._process_addr(
            self.runtime_state_addr,
            "runtime_state_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.c2_stage_base,
            "c2_stage_base",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.c3_stage_base,
            "c3_stage_base",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        assignments["dynamic_arg_slot_bytes"] = str(self.dynamic_arg_slot_bytes)
        for value, field in (
            (self.c2_l1_a, "c2_l1_a"),
            (self.c2_l1_d, "c2_l1_d"),
            (self.c2_l1_down_d, "c2_l1_down_d"),
            (self.c3_l1_a, "c3_l1_a"),
            (self.c3_l1_d, "c3_l1_d"),
            (self.c3_l1_down_d, "c3_l1_down_d"),
        ):
            self._process_addr(
                value, field, assignments, handle_name_map,
                split_64bit=False, as_64bit=True,
            )
        assignments["max_tokens_per_expert"] = str(self.max_tokens_per_expert)
        return assignments

class HostBingoKernelMoEExecuteArgs(BingoKernelArgs):
    def __init__(
        self,
        expert_token_refs_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_token_refs_l1_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_token_refs_l1_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        token_refs_bytes: int,
        cam_state_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        input_A_l3_base: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        indiv_gate_B_l3: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        indiv_up_B_l3: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        indiv_down_B_l3: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_l1_b_gate: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_l1_b_up: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_l1_b_down: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_l1_a: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_l1_d: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_l1_down_d: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_l1_d1_scratch: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_l1_b_gate: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_l1_b_up: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_l1_b_down: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_l1_a: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_l1_d: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_l1_down_d: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_l1_d1_scratch: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        output_l3_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        runtime_state_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c2_active_state_l1_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        c3_active_state_l1_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        A_token_bytes: int,
        indiv_B_expert_stride: int = 0,
        indiv_down_B_expert_stride: int = 0,
        indiv_B_block_stride: int = 0,
        indiv_down_B_block_stride: int = 0,
        s1_block_count: int = 0,
        s3_block_count: int = 0,
        indiv_K1: int = 0,
        indiv_N_per_block: int = 0,
        indiv_down_K1: int = 0,
        indiv_down_N_per_block: int = 0,
        mesh_row: int = 8,
        mesh_col: int = 4,
        tile_size: int = 8,
        output_expert_stride_bytes: int = 0,
        max_tokens_per_expert: int = 0,
        rescale_mult: int = 1,
        rescale_shift: int = 0,
        c2_static_args_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c3_static_args_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c2_dynamic_args_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c3_dynamic_args_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        dynamic_arg_slot_bytes: int = 0,
        dynamic_num_slots: int = 0,
        c2_stage_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
        c3_stage_base: Union[BingoMemAlloc, BingoMemSymbol, int, str] = 0,
    ):
        self.expert_token_refs_addr = expert_token_refs_addr
        self.c2_token_refs_l1_addr = c2_token_refs_l1_addr
        self.c3_token_refs_l1_addr = c3_token_refs_l1_addr
        self.token_refs_bytes = token_refs_bytes
        self.cam_state_addr = cam_state_addr
        self.input_A_l3_base = input_A_l3_base
        self.indiv_gate_B_l3 = indiv_gate_B_l3
        self.indiv_up_B_l3 = indiv_up_B_l3
        self.indiv_down_B_l3 = indiv_down_B_l3
        self.c2_l1_b_gate = c2_l1_b_gate
        self.c2_l1_b_up = c2_l1_b_up
        self.c2_l1_b_down = c2_l1_b_down
        self.c2_l1_a = c2_l1_a
        self.c2_l1_d = c2_l1_d
        self.c2_l1_down_d = c2_l1_down_d
        self.c2_l1_d1_scratch = c2_l1_d1_scratch
        self.c3_l1_b_gate = c3_l1_b_gate
        self.c3_l1_b_up = c3_l1_b_up
        self.c3_l1_b_down = c3_l1_b_down
        self.c3_l1_a = c3_l1_a
        self.c3_l1_d = c3_l1_d
        self.c3_l1_down_d = c3_l1_down_d
        self.c3_l1_d1_scratch = c3_l1_d1_scratch
        self.output_l3_addr = output_l3_addr
        self.runtime_state_addr = runtime_state_addr
        self.c2_active_state_l1_addr = c2_active_state_l1_addr
        self.c3_active_state_l1_addr = c3_active_state_l1_addr
        self.A_token_bytes = A_token_bytes
        self.indiv_B_expert_stride = indiv_B_expert_stride
        self.indiv_down_B_expert_stride = indiv_down_B_expert_stride
        self.indiv_B_block_stride = indiv_B_block_stride
        self.indiv_down_B_block_stride = indiv_down_B_block_stride
        self.s1_block_count = s1_block_count
        self.s3_block_count = s3_block_count
        self.indiv_K1 = indiv_K1
        self.indiv_N_per_block = indiv_N_per_block
        self.indiv_down_K1 = indiv_down_K1
        self.indiv_down_N_per_block = indiv_down_N_per_block
        self.mesh_row = mesh_row
        self.mesh_col = mesh_col
        self.tile_size = tile_size
        self.output_expert_stride_bytes = output_expert_stride_bytes
        self.max_tokens_per_expert = max_tokens_per_expert
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift
        self.c2_static_args_base = c2_static_args_base
        self.c3_static_args_base = c3_static_args_base
        self.c2_dynamic_args_base = c2_dynamic_args_base
        self.c3_dynamic_args_base = c3_dynamic_args_base
        self.dynamic_arg_slot_bytes = dynamic_arg_slot_bytes
        self.dynamic_num_slots = dynamic_num_slots
        self.c2_stage_base = c2_stage_base
        self.c3_stage_base = c3_stage_base

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_moe_execute_args_t"

    def _process_addr64(
        self,
        val: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        base_name: str,
        assignments: Dict[str, str],
        handle_name_map: Dict[BingoMemAlloc, str],
    ):
        self._process_addr(
            val,
            base_name,
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )

    def _addr_expr(
        self,
        value: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        handle_name_map: Dict[BingoMemAlloc, str],
    ) -> str:
        assignments = {}
        self._process_addr64(value, "value", assignments, handle_name_map)
        return assignments["value"]

    def get_post_init_code(
        self,
        args_var: str,
        handle_name_map: Dict[BingoMemAlloc, str],
    ) -> list[str]:
        def addr(value):
            return self._addr_expr(value, handle_name_map)

        def static_record(name: str, cluster: str) -> list[str]:
            row_stride = self.A_token_bytes
            s3_row_bytes = (self.indiv_down_N_per_block // 4) * 512
            down_half_weight_bytes = (
                self.s3_block_count * self.indiv_down_B_block_stride
            )
            down_b_n_stride = [
                self.indiv_down_K1 * (16 << shape) for shape in range(3)
            ]
            down_a_m_stride = [
                (
                    (self.indiv_down_K1 * self.tile_size)
                    // (self.mesh_col << shape)
                )
                * 64
                for shape in range(3)
            ]
            down_d_m_stride = [
                (self.mesh_row >> shape) * row_stride for shape in range(3)
            ]
            return [
                f"const __snax_bingo_moe_dynamic_expert_static_args_t {name} = {{",
                f"    .token_refs_addr = (uint32_t){addr(getattr(self, cluster + '_token_refs_l1_addr'))},",
                f"    .input_A_l3_base = {addr(self.input_A_l3_base)},",
                f"    .indiv_gate_B_l3 = {addr(self.indiv_gate_B_l3)},",
                f"    .indiv_up_B_l3 = {addr(self.indiv_up_B_l3)},",
                f"    .indiv_down_B_l3 = {addr(self.indiv_down_B_l3)},",
                f"    .output_l3_base = {addr(self.output_l3_addr)},",
                f"    .active_state_l1_addr = (uint32_t){addr(getattr(self, cluster + '_active_state_l1_addr'))},",
                f"    .l1_a_addr = (uint32_t){addr(getattr(self, cluster + '_l1_a'))},",
                f"    .l1_b_gate_addr = (uint32_t){addr(getattr(self, cluster + '_l1_b_gate'))},",
                f"    .l1_b_up_addr = (uint32_t){addr(getattr(self, cluster + '_l1_b_up'))},",
                f"    .l1_b_down_addr = (uint32_t){addr(getattr(self, cluster + '_l1_b_down'))},",
                f"    .l1_d_addr = (uint32_t){addr(getattr(self, cluster + '_l1_d'))},",
                f"    .l1_down_d_addr = (uint32_t){addr(getattr(self, cluster + '_l1_down_d'))},",
                f"    .l1_d1_scratch_addr = (uint32_t){addr(getattr(self, cluster + '_l1_d1_scratch'))},",
                f"    .A_token_bytes = {self.A_token_bytes}u,",
                f"    .indiv_B_expert_stride = {self.indiv_B_expert_stride}u,",
                f"    .indiv_down_B_expert_stride = {self.indiv_down_B_expert_stride}u,",
                f"    .indiv_B_block_stride = {self.indiv_B_block_stride}u,",
                f"    .indiv_down_B_block_stride = {self.indiv_down_B_block_stride}u,",
                f"    .s1_block_count = {self.s1_block_count}u,",
                f"    .s3_block_count = {self.s3_block_count}u,",
                f"    .indiv_K1 = {self.indiv_K1}u,",
                f"    .indiv_N_per_block = {self.indiv_N_per_block}u,",
                f"    .indiv_down_K1 = {self.indiv_down_K1}u,",
                f"    .indiv_down_N_per_block = {self.indiv_down_N_per_block}u,",
                f"    .rescale_mult = {self.rescale_mult}u,",
                f"    .rescale_shift = {self.rescale_shift}u,",
                f"    .output_expert_stride_bytes = {self.output_expert_stride_bytes}u,",
                f"    .max_tokens_per_expert = {self.max_tokens_per_expert}u,",
                f"    .A_row_stride = {row_stride}u,",
                f"    .s3_row_bytes = {s3_row_bytes}u,",
                f"    .down_half_weight_bytes = {down_half_weight_bytes}u,",
                f"    .down_b_k_section = {self.indiv_down_K1 * self.tile_size * 2}u,",
                "    .down_b_n_stride = {"
                + ", ".join(f"{value}u" for value in down_b_n_stride)
                + "},",
                "    .down_a_m_stride = {"
                + ", ".join(f"{value}u" for value in down_a_m_stride)
                + "},",
                "    .down_d_m_stride = {"
                + ", ".join(f"{value}u" for value in down_d_m_stride)
                + "},",
                "};",
            ]

        c2_name = f"{args_var}_c2_static"
        c3_name = f"{args_var}_c3_static"
        lines = static_record(c2_name, "c2")
        lines += static_record(c3_name, "c3")
        lines += [
            "__host_moe_initialize_device_args(",
            f"    (uintptr_t){addr(self.c2_stage_base)},",
            f"    (uintptr_t){addr(self.c3_stage_base)},",
            f"    {addr(self.c2_static_args_base)},",
            f"    {addr(self.c3_static_args_base)},",
            f"    {addr(self.c2_dynamic_args_base)},",
            f"    {addr(self.c3_dynamic_args_base)},",
            f"    {self.dynamic_arg_slot_bytes}u,",
            f"    {self.dynamic_num_slots}u,",
            f"    &{c2_name}, &{c3_name});",
        ]
        return lines

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        self._process_addr64(
            self.runtime_state_addr, "runtime_state_addr", assignments, handle_name_map
        )
        self._process_addr64(
            self.c2_active_state_l1_addr,
            "c2_active_state_l1_addr",
            assignments,
            handle_name_map,
        )
        self._process_addr64(
            self.c3_active_state_l1_addr,
            "c3_active_state_l1_addr",
            assignments,
            handle_name_map,
        )
        self._process_addr64(
            self.c2_stage_base,
            "c2_stage_base",
            assignments,
            handle_name_map,
        )
        self._process_addr64(
            self.c3_stage_base,
            "c3_stage_base",
            assignments,
            handle_name_map,
        )
        assignments["dynamic_arg_slot_bytes"] = str(self.dynamic_arg_slot_bytes)
        self._process_addr64(
            self.expert_token_refs_addr,
            "expert_token_refs_addr",
            assignments,
            handle_name_map,
        )
        self._process_addr64(
            self.c2_token_refs_l1_addr,
            "c2_token_refs_l1_addr",
            assignments,
            handle_name_map,
        )
        self._process_addr64(
            self.c3_token_refs_l1_addr,
            "c3_token_refs_l1_addr",
            assignments,
            handle_name_map,
        )
        assignments["token_refs_bytes"] = str(self.token_refs_bytes)

        return assignments

class HostBingoKernelIdmaArgs(BingoKernelArgs):
    def __init__(self,
                 src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 size: int):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.size = size

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_idma_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["size"] = str(self.size)
        return assignments
