# Track the local cluster configuration across the software and RTL builds.
CLUSTER_CFG_MK := $(abspath $(lastword $(MAKEFILE_LIST)))
CLUSTER_CFG_ROOT := $(abspath $(dir $(CLUSTER_CFG_MK))/..)
CLUSTER_CFG_RESOLVER := $(CLUSTER_CFG_ROOT)/util/resolve_cluster_cfg.py
CLUSTER_CFG_STAMP ?= $(abspath $(dir $(firstword $(MAKEFILE_LIST)))/.cluster_cfg.stamp)
CFG ?= $(CLUSTER_CFG_ROOT)/target/rtl/cfg/hemaia_moe.hjson

CLUSTER_CFG_ARGS = --cfg "$(CFG)"
CLUSTER_CFG_STAMP_HWCFG =
ifeq ($(filter clean clean-%,$(MAKECMDGOALS)),)
CLUSTER_CFG_FILES := $(shell python3 "$(CLUSTER_CFG_RESOLVER)" $(CLUSTER_CFG_ARGS))
ifneq ($(.SHELLSTATUS),0)
$(error Failed to resolve cluster configuration from $(CFG))
endif
CLUSTER_CFG_INPUTS = $(CFG) $(CLUSTER_CFG_FILES) $(CLUSTER_CFG_STAMP) $(CLUSTER_CFG_RESOLVER) $(CLUSTER_CFG_MK)
endif

# A content stamp catches switches to older files as well as config edits.
# Preserve the including Makefile's default target.
_CLUSTER_CFG_DEFAULT_GOAL := $(.DEFAULT_GOAL)
.PHONY: cluster-cfg-force
cluster-cfg-force:
$(CLUSTER_CFG_STAMP): cluster-cfg-force
	@python3 "$(CLUSTER_CFG_RESOLVER)" $(CLUSTER_CFG_ARGS) --stamp "$@" $(if $(strip $(CLUSTER_CFG_STAMP_HWCFG)),--hwcfg "$(CLUSTER_CFG_STAMP_HWCFG)")
.DEFAULT_GOAL := $(_CLUSTER_CFG_DEFAULT_GOAL)
