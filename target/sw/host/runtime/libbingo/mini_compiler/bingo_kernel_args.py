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


# -------------------------------------------------------------
# Specific Kernel Argument Implementations
# -------------------------------------------------------------

# Dummy kernel args
class SnaxBingoKernelDummyArgs(BingoKernelArgs):
    def __init__(self, dummy_input: int):
        self.dummy_input = dummy_input

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_dummy_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        return {"dummy_input": str(self.dummy_input)}

# BINGO IDMA 1D Copy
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

# BINGO IDMA BROADCAST
class SnaxBingoKernelIdmaBroadcastArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int], size: int):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.size = size

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_idma_broadcast_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["size"] = str(self.size)
        return assignments


# BINGO DUAL DMA (iDMA + xDMA concurrent)
# Launches both DMA engines in the same Bingo node so they overlap in hardware.
class SnaxBingoKernelDualDmaArgs(BingoKernelArgs):
    def __init__(
        self,
        idma_src_addr: Union[BingoMemAlloc, int],
        idma_dst_addr: Union[BingoMemAlloc, int],
        idma_size: int,
        xdma_src_addr: Union[BingoMemAlloc, int],
        xdma_dst_addr: Union[BingoMemAlloc, int],
        xdma_size: int,
    ):
        self.idma_src_addr = idma_src_addr
        self.idma_dst_addr = idma_dst_addr
        self.idma_size = idma_size
        self.xdma_src_addr = xdma_src_addr
        self.xdma_dst_addr = xdma_dst_addr
        self.xdma_size = xdma_size

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_dual_dma_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.idma_src_addr, "idma_src_addr", assignments, handle_name_map)
        self._process_addr(self.idma_dst_addr, "idma_dst_addr", assignments, handle_name_map)
        assignments["idma_size"] = str(self.idma_size)
        self._process_addr(self.xdma_src_addr, "xdma_src_addr", assignments, handle_name_map)
        self._process_addr(self.xdma_dst_addr, "xdma_dst_addr", assignments, handle_name_map)
        assignments["xdma_size"] = str(self.xdma_size)
        return assignments


# BINGO GEMM FULL
class SnaxBingoKernelGemmFullArgs(BingoKernelArgs):
    def __init__(self,
                 input_A_addr: Union[BingoMemAlloc, int],
                 input_B_addr: Union[BingoMemAlloc, int],
                 input_C_addr: Union[BingoMemAlloc, int],
                 output_D_addr: Union[BingoMemAlloc, int],
                 M: int,
                 K: int,
                 N: int,
                 array_shape_idx: int,
                 transpose_A: int,
                 transpose_B: int,
                 accumPrevC: int,
                 quantization_enable: int = 0,
                 shift_i: int = 0,
                 multiplier_i: int = 0,
                 input_zp_i: int = 0,
                 output_zp_i: int = 0,
                 int32tofp16_enable: int = 0,
                 int4_a_enable: int = 0,
                 int4_b_enable: int = 0):
        self.input_A_addr = input_A_addr
        self.input_B_addr = input_B_addr
        self.input_C_addr = input_C_addr
        self.output_D_addr = output_D_addr
        self.M = M
        self.K = K
        self.N = N
        self.array_shape_idx = array_shape_idx
        self.transpose_A = transpose_A
        self.transpose_B = transpose_B
        self.accumPrevC = accumPrevC
        self.quantization_enable = quantization_enable
        self.shift_i = shift_i
        self.multiplier_i = multiplier_i
        self.input_zp_i = input_zp_i
        self.output_zp_i = output_zp_i
        self.int32tofp16_enable = int32tofp16_enable
        self.int4_a_enable = int4_a_enable
        self.int4_b_enable = int4_b_enable

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_gemm_full_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.input_A_addr, "input_A_addr", assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.input_B_addr, "input_B_addr", assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.input_C_addr, "input_C_addr", assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.output_D_addr, "output_D_addr", assignments, handle_name_map, split_64bit=False)
        assignments["M"] = str(self.M)
        assignments["K"] = str(self.K)
        assignments["N"] = str(self.N)
        assignments["array_shape_idx"] = str(self.array_shape_idx)
        assignments["transpose_A"] = str(self.transpose_A)
        assignments["transpose_B"] = str(self.transpose_B)
        assignments["accumPrevC"] = str(self.accumPrevC)
        assignments["quantization_enable"] = str(self.quantization_enable)
        assignments["shift_i"] = str(self.shift_i)
        assignments["multiplier_i"] = str(self.multiplier_i)
        assignments["input_zp_i"] = str(self.input_zp_i)
        assignments["output_zp_i"] = str(self.output_zp_i)
        assignments["int32tofp16_enable"] = str(self.int32tofp16_enable)
        assignments["int4_a_enable"] = str(self.int4_a_enable)
        assignments["int4_b_enable"] = str(self.int4_b_enable)
        return assignments

# BINGO GEMM MINIMAL
class SnaxBingoKernelGemmMinimalArgs(BingoKernelArgs):
    def __init__(self,
                 input_A_addr: Union[BingoMemAlloc, int],
                 input_B_addr: Union[BingoMemAlloc, int],
                 input_C_addr: Union[BingoMemAlloc, int],
                 output_D_addr: Union[BingoMemAlloc, int],
                 ):
        self.input_A_addr = input_A_addr
        self.input_B_addr = input_B_addr
        self.input_C_addr = input_C_addr
        self.output_D_addr = output_D_addr

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_gemm_minimal_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.input_A_addr, "input_A_addr", assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.input_B_addr, "input_B_addr", assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.input_C_addr, "input_C_addr", assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.output_D_addr, "output_D_addr", assignments, handle_name_map, split_64bit=False)
        return assignments



# -------------------------------------------------------------
# Device-side dual-VersaCore kernels
# -------------------------------------------------------------
# These classes model the current dual-reader / dual-writer accelerator API.
# They are the preferred device-side path for current SwiGLU and split-output
# GEMM launches.


# BINGO DUAL-VC GEMM FULL (Mode 1: A@B0->D0 for VC0, A@B1->D1 for VC1)
# VC0 handles left N columns (B0→D0), VC1 handles right N columns (B1→D1).
class SnaxBingoKernelDualVcGemmFullArgs(BingoKernelArgs):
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
        array_shape: int,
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
        self.array_shape = array_shape
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_dual_vc_gemm_full_args_t"

    def get_c_field_assignments(
        self, handle_name_map: Dict[BingoMemAlloc, str]
    ) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.input_A_addr,   "input_A_addr",   assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.input_B0_addr,  "input_B0_addr",  assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.input_B1_addr,  "input_B1_addr",  assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.output_D0_addr, "output_D0_addr", assignments, handle_name_map, split_64bit=False)
        self._process_addr(self.output_D1_addr, "output_D1_addr", assignments, handle_name_map, split_64bit=False)
        assignments["M"]            = str(self.M)
        assignments["K"]            = str(self.K)
        assignments["N"]            = str(self.N)
        assignments["array_shape"]  = str(self.array_shape)
        assignments["rescale_mult"] = str(self.rescale_mult)
        assignments["rescale_shift"]= str(self.rescale_shift)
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


class SnaxBingoKernelMoeStageTokens2dArgs(BingoKernelArgs):
    def __init__(self, src_addr, dst_addr, token_count: int, token_bytes: int):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.token_count = token_count
        self.token_bytes = token_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_stage_tokens_2d_args_t"

    def get_c_field_assignments(self, handle_name_map):
        assignments = {}
        self._process_addr(
            self.src_addr, "src_addr", assignments, handle_name_map,
            split_64bit=False, as_64bit=True,
        )
        self._process_addr(
            self.dst_addr, "dst_addr", assignments, handle_name_map,
            split_64bit=False,
        )
        assignments["token_count"] = str(self.token_count)
        assignments["token_bytes"] = str(self.token_bytes)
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


class SnaxBingoKernelMoeStoreTokens2dArgs(BingoKernelArgs):
    def __init__(
        self, src_d0_addr, src_d1_addr, dst_addr,
        token_count: int, token_bytes: int,
    ):
        self.src_d0_addr = src_d0_addr
        self.src_d1_addr = src_d1_addr
        self.dst_addr = dst_addr
        self.token_count = token_count
        self.token_bytes = token_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_store_tokens_2d_args_t"

    def get_c_field_assignments(self, handle_name_map):
        assignments = {}
        for field in ("src_d0_addr", "src_d1_addr"):
            self._process_addr(
                getattr(self, field), field, assignments, handle_name_map,
                split_64bit=False,
            )
        self._process_addr(
            self.dst_addr, "dst_addr", assignments, handle_name_map,
            split_64bit=False, as_64bit=True,
        )
        assignments["token_count"] = str(self.token_count)
        assignments["token_bytes"] = str(self.token_bytes)
        return assignments


class SnaxBingoKernelDualVcBankMoeFullArgs(BingoKernelArgs):
    def __init__(
        self, tcdm_base, token_count: int, hidden_size: int,
        intermediate_size: int, s1_block_count: int, s3_block_count: int,
        chunk_cols: int,
        rescale_mult: int = 1, rescale_shift: int = 0,
    ):
        self.tcdm_base = tcdm_base
        self.token_count = token_count
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.s1_block_count = s1_block_count
        self.s3_block_count = s3_block_count
        self.chunk_cols = chunk_cols
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_dual_vc_bank_moe_full_args_t"

    def get_c_field_assignments(self, handle_name_map):
        assignments = {}
        self._process_addr(
            self.tcdm_base, "tcdm_base", assignments, handle_name_map,
            split_64bit=False,
        )
        for field in (
            "token_count", "hidden_size", "intermediate_size",
            "s1_block_count", "s3_block_count", "chunk_cols",
            "rescale_mult", "rescale_shift",
        ):
            assignments[field] = str(getattr(self, field))
        return assignments


class SnaxBingoKernelMoeSwigluArgs(BingoKernelArgs):
    """Direct S1/S2 SwiGLU args without scheduler or dynamic-slot ABI."""

    def __init__(
        self,
        input_A_addr,
        input_gate_B_addr,
        input_up_B_addr,
        output_D0_addr,
        output_D1_addr,
        M: int,
        K: int,
        N: int,
        b_block_count: int,
        b_block_stride: int,
        array_shape: int,
        rescale_mult: int = 1,
        rescale_shift: int = 0,
    ):
        self.input_A_addr = input_A_addr
        self.input_gate_B_addr = input_gate_B_addr
        self.input_up_B_addr = input_up_B_addr
        self.output_D0_addr = output_D0_addr
        self.output_D1_addr = output_D1_addr
        self.M = M
        self.K = K
        self.N = N
        self.b_block_count = b_block_count
        self.b_block_stride = b_block_stride
        self.array_shape = array_shape
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_swiglu_args_t"

    def get_c_field_assignments(self, handle_name_map):
        assignments = {}
        for field in (
            "input_A_addr",
            "input_gate_B_addr",
            "input_up_B_addr",
            "output_D0_addr",
            "output_D1_addr",
        ):
            self._process_addr(
                getattr(self, field), field, assignments, handle_name_map,
                split_64bit=False,
            )
        for field in (
            "M",
            "K",
            "N",
            "b_block_count",
            "b_block_stride",
            "array_shape",
            "rescale_mult",
            "rescale_shift",
        ):
            assignments[field] = str(getattr(self, field))
        return assignments


class SnaxBingoKernelMoeDownArgs(BingoKernelArgs):
    """Direct S3/S4 down-projection args without dynamic-slot lowering."""

    def __init__(
        self,
        input_A_addr,
        input_B0_addr,
        input_B1_addr,
        output_D0_addr,
        output_D1_addr,
        M: int,
        K: int,
        N: int,
        b_block_count: int,
        b_block_stride: int,
        array_shape: int,
        output_row_stride: int,
        rescale_mult: int = 1,
        rescale_shift: int = 0,
    ):
        self.input_A_addr = input_A_addr
        self.input_B0_addr = input_B0_addr
        self.input_B1_addr = input_B1_addr
        self.output_D0_addr = output_D0_addr
        self.output_D1_addr = output_D1_addr
        self.M = M
        self.K = K
        self.N = N
        self.b_block_count = b_block_count
        self.b_block_stride = b_block_stride
        self.array_shape = array_shape
        self.output_row_stride = output_row_stride
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_down_args_t"

    def get_c_field_assignments(self, handle_name_map):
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
        for field in (
            "M",
            "K",
            "N",
            "b_block_count",
            "b_block_stride",
            "array_shape",
            "output_row_stride",
            "rescale_mult",
            "rescale_shift",
        ):
            assignments[field] = str(getattr(self, field))
        return assignments


class SnaxBingoKernelMoeActiveCfgPreloadTestArgs(BingoKernelArgs):
    """Arguments shared by the exact last-S1 -> S2 -> S3 regression."""

    def __init__(
        self,
        input_s1_A_addr,
        input_s2_A_addr,
        input_gate_B_addr,
        input_up_B_addr,
        s1_output_D0_addr,
        s2_output_D0_addr,
        swiglu_output_D1_addr,
        down_input_A_addr,
        input_down_B0_addr,
        input_down_B1_addr,
        down_output_D0_addr,
        down_output_D1_addr,
        s1_M: int,
        s1_N: int,
        s1_array_shape: int,
        s2_M: int,
        swiglu_K: int,
        s2_N: int,
        s2_b_block_count: int,
        swiglu_b_block_stride: int,
        s2_array_shape: int,
        down_M: int,
        down_K: int,
        down_N: int,
        down_array_shape: int,
        down_output_row_stride: int,
        rescale_mult: int = 1,
        rescale_shift: int = 0,
    ):
        self.input_s1_A_addr = input_s1_A_addr
        self.input_s2_A_addr = input_s2_A_addr
        self.input_gate_B_addr = input_gate_B_addr
        self.input_up_B_addr = input_up_B_addr
        self.s1_output_D0_addr = s1_output_D0_addr
        self.s2_output_D0_addr = s2_output_D0_addr
        self.swiglu_output_D1_addr = swiglu_output_D1_addr
        self.down_input_A_addr = down_input_A_addr
        self.input_down_B0_addr = input_down_B0_addr
        self.input_down_B1_addr = input_down_B1_addr
        self.down_output_D0_addr = down_output_D0_addr
        self.down_output_D1_addr = down_output_D1_addr
        self.s1_M = s1_M
        self.s1_N = s1_N
        self.s1_array_shape = s1_array_shape
        self.s2_M = s2_M
        self.swiglu_K = swiglu_K
        self.s2_N = s2_N
        self.s2_b_block_count = s2_b_block_count
        self.swiglu_b_block_stride = swiglu_b_block_stride
        self.s2_array_shape = s2_array_shape
        self.down_M = down_M
        self.down_K = down_K
        self.down_N = down_N
        self.down_array_shape = down_array_shape
        self.down_output_row_stride = down_output_row_stride
        self.rescale_mult = rescale_mult
        self.rescale_shift = rescale_shift

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_moe_active_cfg_preload_test_args_t"

    def get_c_field_assignments(self, handle_name_map):
        assignments = {}
        for field in (
            "input_s1_A_addr",
            "input_s2_A_addr",
            "input_gate_B_addr",
            "input_up_B_addr",
            "s1_output_D0_addr",
            "s2_output_D0_addr",
            "swiglu_output_D1_addr",
            "down_input_A_addr",
            "input_down_B0_addr",
            "input_down_B1_addr",
            "down_output_D0_addr",
            "down_output_D1_addr",
        ):
            self._process_addr(
                getattr(self, field), field, assignments, handle_name_map,
                split_64bit=False,
            )
        for field in (
            "s1_M",
            "s1_N",
            "s1_array_shape",
            "s2_M",
            "swiglu_K",
            "s2_N",
            "s2_b_block_count",
            "swiglu_b_block_stride",
            "s2_array_shape",
            "down_M",
            "down_K",
            "down_N",
            "down_array_shape",
            "down_output_row_stride",
            "rescale_mult",
            "rescale_shift",
        ):
            assignments[field] = str(getattr(self, field))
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


# BINGO XDMA 1D Copy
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

# BINGO XDMA 6D (fixed-size, exposes full AGU strides/bounds, max 6 dims)
class SnaxBingoKernelXdma6dArgs(BingoKernelArgs):
    """
    Args for __snax_bingo_kernel_xdma_6d.

    Fixed-size struct with 5 temporal dimension slots (1 spatial + 5 temporal = 6 total).
    Unused dimensions should have stride=0 and bound=1.
    """
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 spatial_stride_src: int, spatial_stride_dst: int,
                 temporal_strides_src: list, temporal_bounds_src: list,
                 temporal_strides_dst: list, temporal_bounds_dst: list):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.spatial_stride_src = spatial_stride_src
        self.spatial_stride_dst = spatial_stride_dst
        n = len(temporal_strides_src)
        assert n == len(temporal_bounds_src) == len(temporal_strides_dst) == len(temporal_bounds_dst)
        assert 1 <= n <= 5, f"num_temporal_dims must be 1..5, got {n}"
        # Pad to 5 slots: unused dims get stride=0, bound=1
        self.num_temporal_dims = n
        self.temporal_strides_src = list(temporal_strides_src) + [0] * (5 - n)
        self.temporal_bounds_src  = list(temporal_bounds_src)  + [1] * (5 - n)
        self.temporal_strides_dst = list(temporal_strides_dst) + [0] * (5 - n)
        self.temporal_bounds_dst  = list(temporal_bounds_dst)  + [1] * (5 - n)

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_6d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["spatial_stride_src"] = str(self.spatial_stride_src)
        assignments["spatial_stride_dst"] = str(self.spatial_stride_dst)
        assignments["num_temporal_dims"] = str(self.num_temporal_dims)
        for i in range(5):
            assignments[f"temporal_strides_src[{i}]"] = str(self.temporal_strides_src[i])
        for i in range(5):
            assignments[f"temporal_bounds_src[{i}]"] = str(self.temporal_bounds_src[i])
        for i in range(5):
            assignments[f"temporal_strides_dst[{i}]"] = str(self.temporal_strides_dst[i])
        for i in range(5):
            assignments[f"temporal_bounds_dst[{i}]"] = str(self.temporal_bounds_dst[i])
        return assignments

# BINGO XDMA Transpose 2D (high-level: user provides shape only)
class SnaxBingoKernelXdmaTranspose2dArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 M: int, N: int, elem_bytes: int = 1):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.M = M
        self.N = N
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_transpose_2d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["M"] = str(self.M)
        assignments["N"] = str(self.N)
        assignments["elem_bytes"] = str(self.elem_bytes)
        return assignments

# BINGO XDMA Submatrix 2D (high-level: user provides shape + slice range)
class SnaxBingoKernelXdmaSubmatrix2dArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 src_rows: int, src_cols: int,
                 row_start: int, row_end: int, col_start: int, col_end: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.src_rows = src_rows
        self.src_cols = src_cols
        self.row_start = row_start
        self.row_end = row_end
        self.col_start = col_start
        self.col_end = col_end
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_submatrix_2d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["src_rows"] = str(self.src_rows)
        assignments["src_cols"] = str(self.src_cols)
        assignments["row_start"] = str(self.row_start)
        assignments["row_end"] = str(self.row_end)
        assignments["col_start"] = str(self.col_start)
        assignments["col_end"] = str(self.col_end)
        assignments["elem_bytes"] = str(self.elem_bytes)
        return assignments

# BINGO XDMA Expand 2D (high-level: broadcast [1, N] -> [M, N])
class SnaxBingoKernelXdmaExpand2dArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 M: int, N: int, elem_bytes: int = 1):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.M = M
        self.N = N
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_expand_2d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["M"] = str(self.M)
        assignments["N"] = str(self.N)
        assignments["elem_bytes"] = str(self.elem_bytes)
        return assignments

class SnaxBingoKernelXdmaConcat2dArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 src_rows: int, src_cols: int, dst_rows: int, dst_cols: int,
                 axis: int, offset: int, elem_bytes: int = 1):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.src_rows = src_rows
        self.src_cols = src_cols
        self.dst_rows = dst_rows
        self.dst_cols = dst_cols
        self.axis = axis
        self.offset = offset
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_concat_2d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["src_rows"] = str(self.src_rows)
        assignments["src_cols"] = str(self.src_cols)
        assignments["dst_rows"] = str(self.dst_rows)
        assignments["dst_cols"] = str(self.dst_cols)
        assignments["axis"] = str(self.axis)
        assignments["offset"] = str(self.offset)
        assignments["elem_bytes"] = str(self.elem_bytes)
        return assignments


class SnaxBingoKernelXdmaPad2dArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 src_rows: int, src_cols: int,
                 pad_top: int, pad_bottom: int, pad_left: int, pad_right: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.src_rows = src_rows
        self.src_cols = src_cols
        self.pad_top = pad_top
        self.pad_bottom = pad_bottom
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_pad_2d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["src_rows"] = str(self.src_rows)
        assignments["src_cols"] = str(self.src_cols)
        assignments["pad_top"] = str(self.pad_top)
        assignments["pad_bottom"] = str(self.pad_bottom)
        assignments["pad_left"] = str(self.pad_left)
        assignments["pad_right"] = str(self.pad_right)
        assignments["elem_bytes"] = str(self.elem_bytes)
        return assignments


class SnaxBingoKernelXdmaGather2dArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 src_rows: int, src_cols: int, num_indices: int,
                 index_start: int, index_stride: int, elem_bytes: int = 1):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.src_rows = src_rows
        self.src_cols = src_cols
        self.num_indices = num_indices
        self.index_start = index_start
        self.index_stride = index_stride
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_gather_2d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map)
        assignments["src_rows"] = str(self.src_rows)
        assignments["src_cols"] = str(self.src_cols)
        assignments["num_indices"] = str(self.num_indices)
        assignments["index_start"] = str(self.index_start)
        assignments["index_stride"] = str(self.index_stride)
        assignments["elem_bytes"] = str(self.elem_bytes)
        return assignments


# BINGO XDMA ElementwiseAdd (writer ext: dst = sum of `num_operands` int32
# operand buffers). Each operand holds `num_int32_per_operand` int32 (must be
# a multiple of 16); consecutive operands are `operand_stride` bytes apart.
# Used to fuse the GEMM K-split partial-sum adds into one streaming pass.
class SnaxBingoKernelXdmaElementwiseAddArgs(BingoKernelArgs):
    def __init__(self, src_addr: Union[BingoMemAlloc, int], dst_addr: Union[BingoMemAlloc, int],
                 num_int32_per_operand: int, num_operands: int, operand_stride: int):
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.num_int32_per_operand = num_int32_per_operand
        self.num_operands = num_operands
        self.operand_stride = operand_stride

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_elementwise_add_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_addr, "src_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["num_int32_per_operand"] = str(self.num_int32_per_operand)
        a["num_operands"] = str(self.num_operands)
        a["operand_stride"] = str(self.operand_stride)
        return a


# BINGO XDMA ElementwiseAdd AB (two-operand) (convenience: dst = a + b, int32).
class SnaxBingoKernelXdmaElementwiseAddAbArgs(BingoKernelArgs):
    def __init__(self, src_a_addr: Union[BingoMemAlloc, int], src_b_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int], num_int32: int):
        self.src_a_addr = src_a_addr
        self.src_b_addr = src_b_addr
        self.dst_addr = dst_addr
        self.num_int32 = num_int32

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_elementwise_add_ab_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_a_addr, "src_a_addr", a, handle_name_map)
        self._process_addr(self.src_b_addr, "src_b_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["num_int32"] = str(self.num_int32)
        return a


# ══════════════════════════════════════════════════════════════════════
# VersaCore blocked-layout conversion kernels (tile-shape-parameterized)
#
# Six primitive conversions between row-major and the three VersaCore
# blocked layouts {A, B, D}. All kernels take tile dimensions (M_T, K_T,
# N_T) and array-shape dims (meshRow, tileSize, meshCol) so they work
# for any DSE-chosen tiling. See HeMAiA/util/sim/xdma/layout_convert.py for
# the Python reference.
# ══════════════════════════════════════════════════════════════════════


class SnaxBingoKernelXdmaDToRowMajorArgs(BingoKernelArgs):
    """D-layout → row-major. D[m,n,r,c] -> R[m*meshRow+r, n*meshCol+c]."""
    def __init__(self, src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 M_T: int, N_T: int, meshRow: int, meshCol: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr; self.dst_addr = dst_addr
        self.M_T = M_T; self.N_T = N_T
        self.meshRow = meshRow; self.meshCol = meshCol
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_d_to_row_major_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_addr, "src_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["M_T"] = str(self.M_T); a["N_T"] = str(self.N_T)
        a["meshRow"] = str(self.meshRow); a["meshCol"] = str(self.meshCol)
        a["elem_bytes"] = str(self.elem_bytes)
        return a


class SnaxBingoKernelXdmaRowMajorToAArgs(BingoKernelArgs):
    """row-major → A-layout. R[i,j] -> A[i/meshRow, j/tileSize, i%meshRow, j%tileSize]."""
    def __init__(self, src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 M_T: int, K_T: int, meshRow: int, tileSize: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr; self.dst_addr = dst_addr
        self.M_T = M_T; self.K_T = K_T
        self.meshRow = meshRow; self.tileSize = tileSize
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_row_major_to_a_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_addr, "src_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["M_T"] = str(self.M_T); a["K_T"] = str(self.K_T)
        a["meshRow"] = str(self.meshRow); a["tileSize"] = str(self.tileSize)
        a["elem_bytes"] = str(self.elem_bytes)
        return a


class SnaxBingoKernelXdmaRowMajorToBArgs(BingoKernelArgs):
    """row-major → B-layout. R[i,j] -> B[j/meshCol, i/tileSize, j%meshCol, i%tileSize]."""
    def __init__(self, src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 K_T: int, N_T: int, tileSize: int, meshCol: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr; self.dst_addr = dst_addr
        self.K_T = K_T; self.N_T = N_T
        self.tileSize = tileSize; self.meshCol = meshCol
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_row_major_to_b_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_addr, "src_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["K_T"] = str(self.K_T); a["N_T"] = str(self.N_T)
        a["tileSize"] = str(self.tileSize); a["meshCol"] = str(self.meshCol)
        a["elem_bytes"] = str(self.elem_bytes)
        return a


class SnaxBingoKernelXdmaAToRowMajorArgs(BingoKernelArgs):
    """A-layout → row-major (inverse of row_major_to_a)."""
    def __init__(self, src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 M_T: int, K_T: int, meshRow: int, tileSize: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr; self.dst_addr = dst_addr
        self.M_T = M_T; self.K_T = K_T
        self.meshRow = meshRow; self.tileSize = tileSize
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_a_to_row_major_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_addr, "src_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["M_T"] = str(self.M_T); a["K_T"] = str(self.K_T)
        a["meshRow"] = str(self.meshRow); a["tileSize"] = str(self.tileSize)
        a["elem_bytes"] = str(self.elem_bytes)
        return a


class SnaxBingoKernelXdmaBToRowMajorArgs(BingoKernelArgs):
    """B-layout → row-major (inverse of row_major_to_b)."""
    def __init__(self, src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 K_T: int, N_T: int, tileSize: int, meshCol: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr; self.dst_addr = dst_addr
        self.K_T = K_T; self.N_T = N_T
        self.tileSize = tileSize; self.meshCol = meshCol
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_b_to_row_major_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_addr, "src_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["K_T"] = str(self.K_T); a["N_T"] = str(self.N_T)
        a["tileSize"] = str(self.tileSize); a["meshCol"] = str(self.meshCol)
        a["elem_bytes"] = str(self.elem_bytes)
        return a


class SnaxBingoKernelXdmaRowMajorToDArgs(BingoKernelArgs):
    """row-major → D-layout (inverse of d_to_row_major)."""
    def __init__(self, src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 M_T: int, N_T: int, meshRow: int, meshCol: int,
                 elem_bytes: int = 1):
        self.src_addr = src_addr; self.dst_addr = dst_addr
        self.M_T = M_T; self.N_T = N_T
        self.meshRow = meshRow; self.meshCol = meshCol
        self.elem_bytes = elem_bytes

    def get_struct_name(self) -> str:
        return "__snax_bingo_kernel_xdma_row_major_to_d_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.src_addr, "src_addr", a, handle_name_map)
        self._process_addr(self.dst_addr, "dst_addr", a, handle_name_map)
        a["M_T"] = str(self.M_T); a["N_T"] = str(self.N_T)
        a["meshRow"] = str(self.meshRow); a["meshCol"] = str(self.meshCol)
        a["elem_bytes"] = str(self.elem_bytes)
        return a


# =========================================================================
# The first class below is still part of the current multi_cluster_MoE Phase 2
# path. Many of the following classes are retained because the shared runtime
# still supports older single-cluster or pre-scatter style flows.
_MOE_SW_SCHED_ABI_IF = "#if !defined(MOE_ENABLE_HW_SCHEDULER)"
_MOE_SW_SCHED_ABI_ENDIF = "#endif"


# HOST BINGO MoE Router Schedule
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
        assignments[_MOE_SW_SCHED_ABI_IF] = ""
        assignments["mesh_row"] = str(self.mesh_row)
        assignments["mesh_col"] = str(self.mesh_col)
        assignments["router_m1"] = str(self.router_m1)
        assignments["router_n1"] = str(self.router_n1)
        assignments[_MOE_SW_SCHED_ABI_ENDIF] = ""
        return assignments


# multi_cluster_MoE Phase 3 wrapper. Pure HW builds pass expert token
# counts and CAM state directly to the RTL scheduler and direct-lower compact
# plan words into L3 stage args. request/schedule addresses belong only to the
# pure-SW scheduler ABI.


class HostBingoKernelMoEPrepareRequestArgs(BingoKernelArgs):
    def __init__(
        self,
        expert_token_counts_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        cam_state_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        request_out_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
        schedule_out_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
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
        self.request_out_addr = request_out_addr
        self.schedule_out_addr = schedule_out_addr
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
        assignments[_MOE_SW_SCHED_ABI_IF] = ""
        self._process_addr(
            self.request_out_addr,
            "request_out_addr",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        self._process_addr(
            self.schedule_out_addr,
            "schedule_out_addr",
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
        self._process_addr(
            self.topk_indices_l3,
            "topk_indices_l3",
            assignments,
            handle_name_map,
            split_64bit=False,
            as_64bit=True,
        )
        assignments["M_total"] = str(self.M_total)
        assignments["top_k"] = str(self.top_k)
        assignments[_MOE_SW_SCHED_ABI_ENDIF] = ""
        return assignments


# multi_cluster_MoE Phase 4 wrapper. HW scheduler builds only synchronize the
# runtime state and flush the active L3 stage args to C2/C3 L1. Pure SW builds
# consume request/schedule through the software ABI.
class HostBingoKernelMoEExecuteArgs(BingoKernelArgs):
    def __init__(
        self,
        schedule_addr: Union[BingoMemAlloc, BingoMemSymbol, int, str],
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
        self.schedule_addr = schedule_addr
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

        assignments[_MOE_SW_SCHED_ABI_IF] = ""
        for value, field in (
            (self.schedule_addr, "schedule_addr"),
            (self.cam_state_addr, "cam_state_addr"),
            (self.c2_l1_a, "c2_l1_a"),
            (self.c2_l1_d, "c2_l1_d"),
            (self.c2_l1_down_d, "c2_l1_down_d"),
            (self.c3_l1_a, "c3_l1_a"),
            (self.c3_l1_d, "c3_l1_d"),
            (self.c3_l1_down_d, "c3_l1_down_d"),
        ):
            self._process_addr64(value, field, assignments, handle_name_map)
        assignments["A_token_bytes"] = str(self.A_token_bytes)
        assignments["indiv_D_tile_bytes"] = str(
            self.indiv_N_per_block * self.s1_block_count * self.max_tokens_per_expert * 2
        )
        assignments["indiv_down_D_tile_bytes"] = str(
            self.A_token_bytes * self.max_tokens_per_expert
        )
        assignments["s1_block_count"] = str(self.s1_block_count)
        assignments["s3_block_count"] = str(self.s3_block_count)
        assignments["indiv_N_per_block"] = str(self.indiv_N_per_block)
        assignments["indiv_down_N_per_block"] = str(self.indiv_down_N_per_block)
        assignments["max_tokens_per_expert"] = str(self.max_tokens_per_expert)
        assignments[_MOE_SW_SCHED_ABI_ENDIF] = ""
        return assignments


class HostBingoKernelComputeDelayedSoftmaxArgs(BingoKernelArgs):
    def __init__(
        self,
        global_top_k_scores_ptr_addr: Union[BingoMemAlloc, str, int],
        global_calculated_probability_ptr_addr: Union[BingoMemAlloc, str, int],
        actual_total_tokens: int,
        individual_expert_number_k: int,
        softmax_scale_raw: int,
    ):
        self.global_top_k_scores_ptr_addr = global_top_k_scores_ptr_addr
        self.global_calculated_probability_ptr_addr = global_calculated_probability_ptr_addr
        self.actual_total_tokens = actual_total_tokens
        self.individual_expert_number_k = individual_expert_number_k
        self.softmax_scale_raw = softmax_scale_raw

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_compute_delayed_softmax_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.global_top_k_scores_ptr_addr, "global_top_k_scores_ptr_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.global_calculated_probability_ptr_addr, "global_calculated_probability_ptr_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["actual_total_tokens"] = str(self.actual_total_tokens)
        assignments["individual_expert_number_k"] = str(self.individual_expert_number_k)
        assignments["softmax_scale_raw"] = str(self.softmax_scale_raw)
        return assignments


class HostBingoKernelBuildScatterMetadataArgs(BingoKernelArgs):
    def __init__(
        self,
        global_top_k_indices_addr: Union[BingoMemAlloc, str, int],
        actual_total_tokens: int,
        expert_token_counts_addr: Union[BingoMemAlloc, str, int],
        expert_memory_offsets_addr: Union[BingoMemAlloc, str, int],
        reverse_original_token_flat_idx_addr: Union[BingoMemAlloc, str, int],
        expert_number_each_layer: int,
        individual_expert_number_k: int,
    ):
        self.global_top_k_indices_addr = global_top_k_indices_addr
        self.actual_total_tokens = actual_total_tokens
        self.expert_token_counts_addr = expert_token_counts_addr
        self.expert_memory_offsets_addr = expert_memory_offsets_addr
        self.reverse_original_token_flat_idx_addr = reverse_original_token_flat_idx_addr
        self.expert_number_each_layer = expert_number_each_layer
        self.individual_expert_number_k = individual_expert_number_k

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_build_scatter_metadata_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.global_top_k_indices_addr, "global_top_k_indices_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["actual_total_tokens"] = str(self.actual_total_tokens)
        self._process_addr(self.expert_token_counts_addr, "expert_token_counts_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.expert_memory_offsets_addr, "expert_memory_offsets_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.reverse_original_token_flat_idx_addr, "reverse_original_token_flat_idx_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["expert_number_each_layer"] = str(self.expert_number_each_layer)
        assignments["individual_expert_number_k"] = str(self.individual_expert_number_k)
        return assignments


class HostBingoKernelComputeSwishActivationArgs(BingoKernelArgs):
    def __init__(
        self,
        gate_project_hw_data_addr: Union[BingoMemAlloc, str, int],
        swish_intermediate_buf_addr: Union[BingoMemAlloc, str, int],
        valid_elements: int,
        swish_glu_scale_in_raw: int,
    ):
        self.gate_project_hw_data_addr = gate_project_hw_data_addr
        self.swish_intermediate_buf_addr = swish_intermediate_buf_addr
        self.valid_elements = valid_elements
        self.swish_glu_scale_in_raw = swish_glu_scale_in_raw

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_compute_swish_activation_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.gate_project_hw_data_addr, "gate_project_hw_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.swish_intermediate_buf_addr, "swish_intermediate_buf_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["valid_elements"] = str(self.valid_elements)
        assignments["swish_glu_scale_in_raw"] = str(self.swish_glu_scale_in_raw)
        return assignments


class HostBingoKernelComputeGluMultiplicationArgs(BingoKernelArgs):
    def __init__(
        self,
        swish_intermediate_buf_addr: Union[BingoMemAlloc, str, int],
        up_projection_hw_data_addr: Union[BingoMemAlloc, str, int],
        activated_out_data_addr: Union[BingoMemAlloc, str, int],
        valid_elements: int,
        swish_glu_scale_in_raw: int,
        swish_glu_scale_out_raw: int,
    ):
        self.swish_intermediate_buf_addr = swish_intermediate_buf_addr
        self.up_projection_hw_data_addr = up_projection_hw_data_addr
        self.activated_out_data_addr = activated_out_data_addr
        self.valid_elements = valid_elements
        self.swish_glu_scale_in_raw = swish_glu_scale_in_raw
        self.swish_glu_scale_out_raw = swish_glu_scale_out_raw

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_compute_glu_multiplication_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.swish_intermediate_buf_addr, "swish_intermediate_buf_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.up_projection_hw_data_addr, "up_projection_hw_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.activated_out_data_addr, "activated_out_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["valid_elements"] = str(self.valid_elements)
        assignments["swish_glu_scale_in_raw"] = str(self.swish_glu_scale_in_raw)
        assignments["swish_glu_scale_out_raw"] = str(self.swish_glu_scale_out_raw)
        return assignments


class HostBingoKernelExpertsResultAccumulateArgs(BingoKernelArgs):
    def __init__(
        self,
        shared_expert_hw_output_addr: Union[BingoMemAlloc, str, int],
        individual_experts_hw_output_addr: Union[BingoMemAlloc, str, int],
        reverse_original_token_flat_idx_addr: Union[BingoMemAlloc, str, int],
        global_calculated_probability_addr: Union[BingoMemAlloc, str, int],
        final_layer_output_addr: Union[BingoMemAlloc, str, int],
        actual_total_tokens: int,
        input_dimension: int,
        individual_expert_number_k: int,
        softmax_scale_raw: int,
    ):
        self.shared_expert_hw_output_addr = shared_expert_hw_output_addr
        self.individual_experts_hw_output_addr = individual_experts_hw_output_addr
        self.reverse_original_token_flat_idx_addr = reverse_original_token_flat_idx_addr
        self.global_calculated_probability_addr = global_calculated_probability_addr
        self.final_layer_output_addr = final_layer_output_addr
        self.actual_total_tokens = actual_total_tokens
        self.input_dimension = input_dimension
        self.individual_expert_number_k = individual_expert_number_k
        self.softmax_scale_raw = softmax_scale_raw

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_experts_result_accumulate_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.shared_expert_hw_output_addr, "shared_expert_hw_output_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.individual_experts_hw_output_addr, "individual_experts_hw_output_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.reverse_original_token_flat_idx_addr, "reverse_original_token_flat_idx_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.global_calculated_probability_addr, "global_calculated_probability_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.final_layer_output_addr, "final_layer_output_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["actual_total_tokens"] = str(self.actual_total_tokens)
        assignments["input_dimension"] = str(self.input_dimension)
        assignments["individual_expert_number_k"] = str(self.individual_expert_number_k)
        assignments["softmax_scale_raw"] = str(self.softmax_scale_raw)
        return assignments


class HostBingoKernelScatterAndPadArgs(BingoKernelArgs):
    def __init__(
        self,
        expert_id: int,
        global_input_A_addr: Union[BingoMemAlloc, str, int],
        padded_scatter_pool_addr: Union[BingoMemAlloc, str, int],
        expert_token_counts_addr: Union[BingoMemAlloc, str, int],
        expert_memory_offsets_addr: Union[BingoMemAlloc, str, int],
        reverse_original_token_flat_idx_addr: Union[BingoMemAlloc, str, int],
        input_dimension: int,
        max_padded_tokens: int,
        individual_expert_number_k: int,
    ):
        self.expert_id = expert_id
        self.global_input_A_addr = global_input_A_addr
        self.padded_scatter_pool_addr = padded_scatter_pool_addr
        self.expert_token_counts_addr = expert_token_counts_addr
        self.expert_memory_offsets_addr = expert_memory_offsets_addr
        self.reverse_original_token_flat_idx_addr = reverse_original_token_flat_idx_addr
        self.input_dimension = input_dimension
        self.max_padded_tokens = max_padded_tokens
        self.individual_expert_number_k = individual_expert_number_k

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_scatter_and_pad_input_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {"expert_id": str(self.expert_id)}
        self._process_addr(self.global_input_A_addr, "global_input_A_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.padded_scatter_pool_addr, "padded_scatter_pool_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.expert_token_counts_addr, "expert_token_counts_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.expert_memory_offsets_addr, "expert_memory_offsets_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.reverse_original_token_flat_idx_addr, "reverse_original_token_flat_idx_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["input_dimension"] = str(self.input_dimension)
        assignments["max_padded_tokens"] = str(self.max_padded_tokens)
        assignments["individual_expert_number_k"] = str(self.individual_expert_number_k)
        return assignments


class HostBingoKernelComputeHwSiluGluArgs(BingoKernelArgs):
    def __init__(
        self,
        gate_silu_hw_data_addr: Union[BingoMemAlloc, str, int],
        up_projection_hw_data_addr: Union[BingoMemAlloc, str, int],
        activated_out_data_addr: Union[BingoMemAlloc, str, int],
        valid_elements: int,
        swish_glu_scale_in_raw: int,
        swish_glu_scale_out_raw: int,
    ):
        self.gate_silu_hw_data_addr = gate_silu_hw_data_addr
        self.up_projection_hw_data_addr = up_projection_hw_data_addr
        self.activated_out_data_addr = activated_out_data_addr
        self.valid_elements = valid_elements
        self.swish_glu_scale_in_raw = swish_glu_scale_in_raw
        self.swish_glu_scale_out_raw = swish_glu_scale_out_raw

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_compute_hw_silu_glu_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.gate_silu_hw_data_addr, "gate_silu_hw_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.up_projection_hw_data_addr, "up_projection_hw_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.activated_out_data_addr, "activated_out_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["valid_elements"] = str(self.valid_elements)
        assignments["swish_glu_scale_in_raw"] = str(self.swish_glu_scale_in_raw)
        assignments["swish_glu_scale_out_raw"] = str(self.swish_glu_scale_out_raw)
        return assignments

# HOST BINGO DUMMY
class HostBingoKernelDummyArgs(BingoKernelArgs):
    def __init__(self, dummy_input: int):
        self.dummy_input = dummy_input

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_dummy_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        return {"dummy_input": str(self.dummy_input)}

# HOST BINGO Check Result
# Check-mode constants (mirror #defines in host_kernel_args.h)
BINGO_CHECK_TYPE_BYTE_EXACT = 0
BINGO_CHECK_TYPE_FP32_TOL   = 1
BINGO_CHECK_TYPE_FP16_TOL   = 2


# Bytes per element for each check mode — used for validation and
# conversion between num_elements and data_size (bytes).
_CHECK_TYPE_ELEM_BYTES = {
    BINGO_CHECK_TYPE_BYTE_EXACT: 1,  # data_size IS the byte count
    BINGO_CHECK_TYPE_FP32_TOL:   4,
    BINGO_CHECK_TYPE_FP16_TOL:   2,
}


class HostBingoKernelCheckResultArgs(BingoKernelArgs):
    def __init__(self,
                 golden_data_addr: Union[BingoMemAlloc, int],
                 output_data_addr: Union[BingoMemAlloc, int],
                 data_size: Optional[int] = None,
                 name: str = "",
                 check_type: int = BINGO_CHECK_TYPE_BYTE_EXACT,
                 tolerance: float = 0.0,
                 num_elements: Optional[int] = None):
        """Args for __host_bingo_kernel_check_result.

        The C kernel always reads `data_size` in BYTES, then for fp modes it
        iterates over `data_size / elem_bytes` floating-point elements
        (elem_bytes = 4 for fp32, 2 for fp16, 1 for byte-exact).

        This Python constructor accepts EITHER `data_size` (bytes, the raw
        kernel-level value) OR `num_elements` (logical element count), but
        not both. `num_elements` is the preferred, unambiguous form for
        tolerance modes; `data_size` remains for back-compat with byte-exact
        call-sites.

        check_type:
            0 (BYTE_EXACT) = byte-exact comparison. data_size = byte count
                             OR num_elements = byte count (they're identical).
            1 (FP32_TOL)   = fp32 absolute tolerance: |out[i]-golden[i]| <= tolerance.
                             num_elements = fp32 element count (→ data_size = num_elements*4)
            2 (FP16_TOL)   = fp16 absolute tolerance (elements promoted to fp32 for compare).
                             num_elements = fp16 element count (→ data_size = num_elements*2)
        tolerance: absolute fp32 tolerance (only meaningful when check_type != 0).
                   For fp16 mode this is still fp32 — the C kernel promotes
                   fp16 to fp32 before comparing.
        Validates that exactly one of data_size/num_elements is given and that
        data_size is a whole multiple of the element size.
        """
        check_type = int(check_type)
        if check_type not in _CHECK_TYPE_ELEM_BYTES:
            raise ValueError(f"Unknown check_type={check_type}. Must be one of "
                             f"{list(_CHECK_TYPE_ELEM_BYTES.keys())}.")
        elem_bytes = _CHECK_TYPE_ELEM_BYTES[check_type]

        if (data_size is None) == (num_elements is None):
            raise ValueError(
                "Exactly one of `data_size` (bytes) or `num_elements` must be "
                "given. For tolerance modes, prefer `num_elements` for clarity."
            )
        if num_elements is not None:
            if num_elements <= 0:
                raise ValueError(f"num_elements must be positive, got {num_elements}")
            data_size = int(num_elements) * elem_bytes
        else:
            if data_size <= 0:
                raise ValueError(f"data_size must be positive, got {data_size}")
            if data_size % elem_bytes != 0:
                raise ValueError(
                    f"data_size={data_size} is not a multiple of elem_bytes="
                    f"{elem_bytes} for check_type={check_type}. This would "
                    f"cause the kernel's `data_size / elem_bytes` to silently "
                    f"truncate. Pass num_elements instead or fix data_size."
                )

        self.golden_data_addr = golden_data_addr
        self.output_data_addr = output_data_addr
        self.data_size = int(data_size)
        self.name = name
        self.check_type = check_type
        self.tolerance = float(tolerance)

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_check_result_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        import struct
        assignments = {}
        self._process_addr(self.golden_data_addr, "golden_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_data_addr, "output_data_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["data_size"] = str(self.data_size)
        if self.name:
            assignments["name_addr"] = f'(uint64_t)"{self.name}"'
        # Always emit — L3 alloc is not zeroed, so garbage in these fields could
        # flip check_type to 1/2 with random tolerance_bits.
        assignments["check_type"] = str(self.check_type)
        tol_bits = struct.unpack('<I', struct.pack('<f', self.tolerance))[0]
        assignments["tolerance_bits"] = f"0x{tol_bits:08x}"
        return assignments

# HOST BINGO XDMA 1D Copy
class HostBingoKernelXdma1dCopyArgs(BingoKernelArgs):
    """Args for __host_bingo_kernel_xdma_1d_copy.

    Runtime note: the host implementation currently waits on the remote xDMA
    completion counter only. Use this kernel for transfers that complete as
    remote xDMA tasks; same-local-memory transfers may hang unless the host
    kernel is changed to wait on the local completion counter.
    """

    def __init__(self,
                 src_addr: Union[BingoMemAlloc, int],
                 dst_addr: Union[BingoMemAlloc, int],
                 size: int):
        _check_xdma_size_aligned(size, "HostBingoKernelXdma1dCopyArgs")
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.size = size

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_xdma_1d_copy_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        self._process_addr(self.src_addr, "src_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.dst_addr, "dst_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
        assignments["size"] = str(self.size)
        return assignments

HostBingoKernelXdmaArgs = HostBingoKernelXdma1dCopyArgs

# HOST BINGO IDMA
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


# ══════════════════════════════════════════════════════════════════════
# Multi-precision Ara kernel args (runtime-typed __host_bingo_kernel_<op>
# dispatchers in host_kernel_lib.h). ONE class per (op, precision): the precision
# is baked into the class name — callers pick e.g. HostBingoKernelAraAddI32Args(...)
# and never pass a `precision=` value. Only (op, precision) combos the C dispatchers
# implement get a class (see host_kernel_lib.h); an unsupported combo simply has no
# class, so the mistake surfaces at author time, not in sim.
#
# Naming: HostBingoKernelAra<Op><Suffix>Args, Suffix in {F32,F16,I8,I16,I32} = the
# operand element type (reductions: the INPUT type; int8/int16 reduce produce an
# int32 scalar output). Each class carries KERNEL_NAME + PRECISION, so a node may
# omit kernel_name (BingoNode infers it from the args object).
# Pair example: BingoNode(..., kernel_args=HostBingoKernelAraExpF16Args(in, out, n)).
# ══════════════════════════════════════════════════════════════════════
BINGO_PREC_FP32  = 0
BINGO_PREC_FP16  = 1
BINGO_PREC_INT8  = 2
BINGO_PREC_INT16 = 3
BINGO_PREC_INT32 = 4

_Addr = Union[BingoMemAlloc, BingoMemSymbol, int]


class _HostBingoKernelAraBinaryArgs(BingoKernelArgs):
    """Internal base, shape {input_a, input_b, output, num_elements, precision}.
    Concrete per-precision subclasses set KERNEL_NAME and PRECISION."""
    PRECISION = BINGO_PREC_FP32   # overridden per concrete subclass
    def __init__(self, input_a_addr: _Addr, input_b_addr: _Addr, output_addr: _Addr,
                 num_elements: int):
        self.input_a_addr = input_a_addr
        self.input_b_addr = input_b_addr
        self.output_addr = output_addr
        self.num_elements = num_elements
        self.precision = self.PRECISION

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_ara_binary_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.input_a_addr, "input_a_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.input_b_addr, "input_b_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_addr,  "output_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        a["num_elements"] = str(self.num_elements)
        a["precision"] = str(self.precision)
        return a


# add: F32/F16/I8/I16 via the multi-precision dispatcher; I32 via the distinct
# __host_bingo_kernel_add_i32 kernel (K-split partial-D accumulation).
class HostBingoKernelAraAddF32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_add";     PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraAddF16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_add";     PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraAddI8Args(_HostBingoKernelAraBinaryArgs):  KERNEL_NAME = "__host_bingo_kernel_add";     PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraAddI16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_add";     PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraAddI32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_add_i32"; PRECISION = BINGO_PREC_INT32

class HostBingoKernelAraSubF32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_sub"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraSubF16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_sub"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraSubI8Args(_HostBingoKernelAraBinaryArgs):  KERNEL_NAME = "__host_bingo_kernel_sub"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraSubI16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_sub"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraSubI32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_sub"; PRECISION = BINGO_PREC_INT32

class HostBingoKernelAraMulF32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_mul"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraMulF16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_mul"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraMulI8Args(_HostBingoKernelAraBinaryArgs):  KERNEL_NAME = "__host_bingo_kernel_mul"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraMulI16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_mul"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraMulI32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_mul"; PRECISION = BINGO_PREC_INT32

class HostBingoKernelAraMaxF32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_max"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraMaxF16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_max"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraMaxI8Args(_HostBingoKernelAraBinaryArgs):  KERNEL_NAME = "__host_bingo_kernel_max"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraMaxI16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_max"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraMaxI32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_max"; PRECISION = BINGO_PREC_INT32

class HostBingoKernelAraMinF32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_min"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraMinF16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_min"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraMinI8Args(_HostBingoKernelAraBinaryArgs):  KERNEL_NAME = "__host_bingo_kernel_min"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraMinI16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_min"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraMinI32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_min"; PRECISION = BINGO_PREC_INT32

# div: float only
class HostBingoKernelAraDivF32Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_div"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraDivF16Args(_HostBingoKernelAraBinaryArgs): KERNEL_NAME = "__host_bingo_kernel_div"; PRECISION = BINGO_PREC_FP16


class _HostBingoKernelAraSiluMulArgs(_HostBingoKernelAraBinaryArgs):
    """silu_mul: out = silu(gate) * up (gate->input_a, up->input_b)."""
    KERNEL_NAME = "__host_bingo_kernel_silu_mul"
    def __init__(self, gate_addr: _Addr, up_addr: _Addr, output_addr: _Addr, num_elements: int):
        super().__init__(gate_addr, up_addr, output_addr, num_elements)

# silu_mul: float only
class HostBingoKernelAraSiluMulF32Args(_HostBingoKernelAraSiluMulArgs): PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraSiluMulF16Args(_HostBingoKernelAraSiluMulArgs): PRECISION = BINGO_PREC_FP16


class _HostBingoKernelAraUnaryArgs(BingoKernelArgs):
    """Internal base, shape {input, output, num_elements, precision} (elementwise + reduce).
    Concrete per-precision subclasses set KERNEL_NAME and PRECISION."""
    PRECISION = BINGO_PREC_FP32   # overridden per concrete subclass
    def __init__(self, input_addr: _Addr, output_addr: _Addr, num_elements: int):
        self.input_addr = input_addr
        self.output_addr = output_addr
        self.num_elements = num_elements
        self.precision = self.PRECISION

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_ara_unary_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.input_addr,  "input_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_addr, "output_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        a["num_elements"] = str(self.num_elements)
        a["precision"] = str(self.precision)
        return a


# int-capable unary ops: F32/F16/I8/I16
class HostBingoKernelAraReluF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_relu"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraReluF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_relu"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraReluI8Args(_HostBingoKernelAraUnaryArgs):  KERNEL_NAME = "__host_bingo_kernel_relu"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraReluI16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_relu"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraReluI32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_relu"; PRECISION = BINGO_PREC_INT32

class HostBingoKernelAraNegF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_neg"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraNegF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_neg"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraNegI8Args(_HostBingoKernelAraUnaryArgs):  KERNEL_NAME = "__host_bingo_kernel_neg"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraNegI16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_neg"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraNegI32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_neg"; PRECISION = BINGO_PREC_INT32

class HostBingoKernelAraAbsF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_abs"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraAbsF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_abs"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraAbsI8Args(_HostBingoKernelAraUnaryArgs):  KERNEL_NAME = "__host_bingo_kernel_abs"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraAbsI16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_abs"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraAbsI32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_abs"; PRECISION = BINGO_PREC_INT32

# float-only unary ops: F32/F16
class HostBingoKernelAraExpF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_exp"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraExpF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_exp"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraSigmoidF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_sigmoid"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraSigmoidF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_sigmoid"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraSqrtF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_sqrt"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraSqrtF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_sqrt"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraTanhF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_tanh"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraTanhF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_tanh"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraReciprocalF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reciprocal"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraReciprocalF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reciprocal"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraSiluF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_silu"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraSiluF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_silu"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraGeluF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_gelu"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraGeluF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_gelu"; PRECISION = BINGO_PREC_FP16

# reduce ops share the unary shape (output is a scalar float/int32). Suffix = INPUT
# element type; int8/int16 inputs produce an int32 scalar.
class HostBingoKernelAraReduceSumF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_sum"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraReduceSumF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_sum"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraReduceSumI8Args(_HostBingoKernelAraUnaryArgs):  KERNEL_NAME = "__host_bingo_kernel_reduce_sum"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraReduceSumI16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_sum"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraReduceSumI32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_sum"; PRECISION = BINGO_PREC_INT32
class HostBingoKernelAraReduceMaxF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_max"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraReduceMaxF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_max"; PRECISION = BINGO_PREC_FP16
class HostBingoKernelAraReduceMaxI8Args(_HostBingoKernelAraUnaryArgs):  KERNEL_NAME = "__host_bingo_kernel_reduce_max"; PRECISION = BINGO_PREC_INT8
class HostBingoKernelAraReduceMaxI16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_max"; PRECISION = BINGO_PREC_INT16
class HostBingoKernelAraReduceMaxI32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_max"; PRECISION = BINGO_PREC_INT32
class HostBingoKernelAraReduceMeanF32Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_mean"; PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraReduceMeanF16Args(_HostBingoKernelAraUnaryArgs): KERNEL_NAME = "__host_bingo_kernel_reduce_mean"; PRECISION = BINGO_PREC_FP16


class _HostBingoKernelAraSoftmaxArgs(BingoKernelArgs):
    """softmax: {input, output, num_rows, row_length, precision}."""
    KERNEL_NAME = "__host_bingo_kernel_softmax"
    PRECISION = BINGO_PREC_FP32   # overridden per concrete subclass
    def __init__(self, input_addr: _Addr, output_addr: _Addr,
                 num_rows: int, row_length: int):
        self.input_addr = input_addr
        self.output_addr = output_addr
        self.num_rows = num_rows
        self.row_length = row_length
        self.precision = self.PRECISION

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_ara_softmax_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.input_addr,  "input_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_addr, "output_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        a["num_rows"] = str(self.num_rows)
        a["row_length"] = str(self.row_length)
        a["precision"] = str(self.precision)
        return a

# softmax: float only
class HostBingoKernelAraSoftmaxF32Args(_HostBingoKernelAraSoftmaxArgs): PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraSoftmaxF16Args(_HostBingoKernelAraSoftmaxArgs): PRECISION = BINGO_PREC_FP16


class _HostBingoKernelAraRmsnormArgs(BingoKernelArgs):
    """rmsnorm: {input, weight, output, hidden_dim, num_tokens, precision}."""
    KERNEL_NAME = "__host_bingo_kernel_rmsnorm"
    PRECISION = BINGO_PREC_FP32   # overridden per concrete subclass
    def __init__(self, input_addr: _Addr, weight_addr: _Addr, output_addr: _Addr,
                 hidden_dim: int, num_tokens: int):
        self.input_addr = input_addr
        self.weight_addr = weight_addr
        self.output_addr = output_addr
        self.hidden_dim = hidden_dim
        self.num_tokens = num_tokens
        self.precision = self.PRECISION

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_ara_rmsnorm_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.input_addr,  "input_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.weight_addr, "weight_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_addr, "output_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        a["hidden_dim"] = str(self.hidden_dim)
        a["num_tokens"] = str(self.num_tokens)
        a["precision"] = str(self.precision)
        return a

# rmsnorm: float only
class HostBingoKernelAraRmsnormF32Args(_HostBingoKernelAraRmsnormArgs): PRECISION = BINGO_PREC_FP32
class HostBingoKernelAraRmsnormF16Args(_HostBingoKernelAraRmsnormArgs): PRECISION = BINGO_PREC_FP16


# Conversions with a scale pointer (shared ara_convert shape). quantize WRITES
# the computed scale; dequantize READS it. `precision` is a no-op passthrough;
# the conversion types are fixed and encoded in the class name (f32->i8 / i32->f32).
class HostBingoKernelAraQuantizeF32I8Args(BingoKernelArgs):
    """FP32 -> INT8 per-tensor symmetric quantize. scale_out_addr receives the scale."""
    KERNEL_NAME = "__host_bingo_kernel_quantize_f32i8"
    def __init__(self, input_addr: _Addr, output_addr: _Addr,
                 scale_out_addr: _Addr, num_elements: int):
        self.input_addr = input_addr
        self.output_addr = output_addr
        self.scale_out_addr = scale_out_addr
        self.num_elements = num_elements

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_ara_convert_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.input_addr,     "input_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_addr,    "output_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.scale_out_addr, "scale_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        a["num_elements"] = str(self.num_elements)
        a["precision"] = "0"  # BINGO_PREC_FP32 (no-op for the conversion)
        return a


class HostBingoKernelAraQuantizeF16I8Args(BingoKernelArgs):
    """FP16 -> INT8 per-tensor symmetric quantize. scale_out_addr receives the scale."""
    KERNEL_NAME = "__host_bingo_kernel_quantize_f16i8"
    def __init__(self, input_addr: _Addr, output_addr: _Addr,
                 scale_out_addr: _Addr, num_elements: int):
        self.input_addr = input_addr
        self.output_addr = output_addr
        self.scale_out_addr = scale_out_addr
        self.num_elements = num_elements

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_ara_convert_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.input_addr,     "input_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_addr,    "output_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.scale_out_addr, "scale_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        a["num_elements"] = str(self.num_elements)
        a["precision"] = "0"  # no-op for the conversion (input type is fixed fp16)
        return a


class HostBingoKernelAraDequantizeI32F32Args(BingoKernelArgs):
    """INT32 -> FP32 dequantize. scale_addr is read (combined_scale = scale_a * scale_b)."""
    KERNEL_NAME = "__host_bingo_kernel_dequantize_i32f32"
    def __init__(self, input_addr: _Addr, output_addr: _Addr,
                 scale_addr: _Addr, num_elements: int):
        self.input_addr = input_addr
        self.output_addr = output_addr
        self.scale_addr = scale_addr
        self.num_elements = num_elements

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_ara_convert_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        a = {}
        self._process_addr(self.input_addr,  "input_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.output_addr, "output_addr", a, handle_name_map, split_64bit=False, as_64bit=True)
        self._process_addr(self.scale_addr,  "scale_addr",  a, handle_name_map, split_64bit=False, as_64bit=True)
        a["num_elements"] = str(self.num_elements)
        a["precision"] = "0"  # BINGO_PREC_FP32 (no-op for the conversion)
        return a


# Backward-compatible class names used by older local workloads. They map to
# the unified ARA ABI instead of reintroducing the old per-kernel structs.
HostBingoKernelFp32QuantizeArgs = HostBingoKernelAraQuantizeF32I8Args
HostBingoKernelInt32DequantizeArgs = HostBingoKernelAraDequantizeI32F32Args
HostBingoKernelInt32AddArgs = HostBingoKernelAraAddI32Args
HostBingoKernelFp32SoftmaxArgs = HostBingoKernelAraSoftmaxF32Args


# ================================================================
# DARTS Tier 1: MoE Gating Kernels
# ================================================================

# ================================================================
# DARTS Tier 1: Unified CERF Gating Args
# ================================================================
# Maps to __host_bingo_kernel_cerf_gating_args_t with a mode field.
# The compiler creates the appropriate instance based on cond_dic['mode'].

BINGO_GATING_MODE_TOP_K = 0
BINGO_GATING_MODE_THRESHOLD = 1
BINGO_GATING_MODE_STATIC = 2

class HostBingoKernelCerfGatingArgs(BingoKernelArgs):
    """Unified gating kernel args. Supports top_k, threshold, and static modes.

    For top_k with >32 experts (CERF group sharing), cond_activation_addr
    points to a uint8_t[num_experts] array that the gating kernel writes
    (1=selected, 0=skip). Expert kernels read their slot via SW guard.
    """
    def __init__(self,
                 mode: int = BINGO_GATING_MODE_STATIC,
                 pred_scratchpad_addr=None,   # wired at emit time by compiler
                 cerf_controlled_mask: int = 0,
                 top_k_or_threshold: Union[int, float] = 0,
                 cerf_group_ids_addr=None,
                 cond_activation_addr=None):
        self.mode = mode
        self.pred_scratchpad_addr = pred_scratchpad_addr
        self.cerf_controlled_mask = cerf_controlled_mask
        self.top_k_or_threshold = top_k_or_threshold
        self.cerf_group_ids_addr = cerf_group_ids_addr
        self.cond_activation_addr = cond_activation_addr

    def get_struct_name(self) -> str:
        return "__host_bingo_kernel_cerf_gating_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        assignments["mode"] = str(self.mode)
        if self.pred_scratchpad_addr is not None:
            assignments["pred_scratchpad_addr"] = str(self.pred_scratchpad_addr)
        else:
            assignments["pred_scratchpad_addr"] = "0"
        assignments["cerf_controlled_mask"] = f"0x{self.cerf_controlled_mask:04x}"

        if self.mode == BINGO_GATING_MODE_TOP_K:
            assignments["top_k_or_threshold"] = str(int(self.top_k_or_threshold))
            if self.cerf_group_ids_addr is not None:
                self._process_addr(self.cerf_group_ids_addr, "cerf_group_ids_addr", assignments, handle_name_map, split_64bit=False, as_64bit=True)
            else:
                assignments["cerf_group_ids_addr"] = "0"
        elif self.mode == BINGO_GATING_MODE_THRESHOLD:
            import struct
            thresh_bits = struct.unpack('<I', struct.pack('<f', float(self.top_k_or_threshold)))[0]
            assignments["top_k_or_threshold"] = f"0x{thresh_bits:08x}"
            assignments["cerf_group_ids_addr"] = "0"
        elif self.mode == BINGO_GATING_MODE_STATIC:
            assignments["top_k_or_threshold"] = f"0x{int(self.top_k_or_threshold):04x}"
            assignments["cerf_group_ids_addr"] = "0"
        else:
            assignments["top_k_or_threshold"] = str(self.top_k_or_threshold)
            assignments["cerf_group_ids_addr"] = str(self.cerf_group_ids_addr or 0)

        # Per-expert activation array (SW guard for CERF group sharing)
        if self.cond_activation_addr is not None:
            self._process_addr(self.cond_activation_addr, "cond_activation_addr",
                              assignments, handle_name_map, split_64bit=False, as_64bit=True)
        else:
            assignments["cond_activation_addr"] = "0"

        return assignments


# Backward-compat aliases
HostBingoKernelMoeGatingArgs = HostBingoKernelCerfGatingArgs
HostBingoKernelCerfThresholdArgs = HostBingoKernelCerfGatingArgs
HostBingoKernelCerfStaticArgs = HostBingoKernelCerfGatingArgs


# DEVICE: Dynamic MoE gating (32-bit address space)
class SnaxBingoKernelMoeGatingArgs(BingoKernelArgs):
    """Device-side MoE gating. Reads predecessor scratchpad for logits."""
    def __init__(self,
                 pred_scratchpad_addr=None,
                 top_k: int = 2,
                 cerf_controlled_mask: int = 0,
                 cerf_group_ids_addr: Union[BingoMemAlloc, BingoMemSymbol, int, None] = None):
        self.pred_scratchpad_addr = pred_scratchpad_addr
        self.top_k = top_k
        self.cerf_controlled_mask = cerf_controlled_mask
        self.cerf_group_ids_addr = cerf_group_ids_addr

    def get_struct_name(self) -> str:
        return "__snax_kernel_moe_gating_args_t"

    def get_c_field_assignments(self, handle_name_map: Dict[BingoMemAlloc, str]) -> Dict[str, str]:
        assignments = {}
        if self.pred_scratchpad_addr is not None:
            assignments["pred_scratchpad_addr"] = str(self.pred_scratchpad_addr)
        assignments["top_k"] = str(self.top_k)
        assignments["cerf_controlled_mask"] = f"0x{self.cerf_controlled_mask:04x}"
        if self.cerf_group_ids_addr is not None:
            self._process_addr(self.cerf_group_ids_addr, "cerf_group_ids_addr", assignments, handle_name_map, split_64bit=False)
        return assignments
