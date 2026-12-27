// Copyright 2023 drey7925
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

use anyhow::{ensure, Result};
use std::{
    fmt::Debug,
    sync::atomic::{AtomicU32, Ordering},
};
use thiserror::Error;

#[derive(Error, Debug)]
#[allow(unused)]
pub enum BlockError {
    #[error("Block type `{0}` already exists")]
    NameAlreadyExists(String),
    #[error("Block ID 0x{0:x} not found")]
    IdNotFound(u32),
    #[error("Block ID 0x{0:x} lowest 12 bits (variant) not zero")]
    VariantBitsNonzero(u32),
    #[error(
        "Block ID 0x{0:x} already present (short name `{1}`), and is not a placeholder block."
    )]
    IdAlreadyExists(u32, String),
    #[error("Too many block types are already registered")]
    TooManyBlocks,
    #[error("Variant {0:x} is out of range (max is 0xfff")]
    VariantOutOfRange(u16),
}
pub const BLOCK_VARIANT_MASK: u32 = 0xfff;

/// The maximum number of blocks that can be defined.
/// The upper 256 definitions are reserved for engine internals.
pub const MAX_BLOCK_DEFS: usize = (1 << 20) - 256;

pub mod special_block_defs {
    use super::BlockId;

    pub const AIR_ID: BlockId = BlockId(0);
    // The variants of u32::MAX are used to denote various special blocks. See MAX_BLOCK_DEFS above
    /// Used to indicate an unloaded chunk in the client. Not seen on the server (i.e., things like `try_get_block` return None instead).
    pub const UNLOADED_CHUNK_BLOCK_ID: BlockId = BlockId(u32::MAX);
    pub const INVALID_BLOCK_ID: BlockId = UNLOADED_CHUNK_BLOCK_ID.with_variant_unchecked(0);
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(transparent)]
pub struct BlockId(pub u32);
impl BlockId {
    // Impl note: most calls into this are cross-crate. When LTO is off, we need to actively
    // request inlining; see https://github.com/rust-lang/hashbrown/pull/119#issuecomment-537539046
    // for rationale. Most of these are tiny functions with pure results

    #[inline(always)]
    pub const fn base_id(&self) -> u32 {
        self.0 & !BLOCK_VARIANT_MASK
    }
    #[inline(always)]
    pub const fn index(&self) -> usize {
        (self.0 & !BLOCK_VARIANT_MASK) as usize >> 12
    }
    #[inline(always)]
    pub const fn variant(&self) -> u16 {
        (self.0 & BLOCK_VARIANT_MASK) as u16
    }
    #[inline(always)]
    pub const fn or_variant(self, bits: u16) -> BlockId {
        BlockId(self.0 | (bits as u32 & BLOCK_VARIANT_MASK))
    }
    #[inline(always)]
    pub const fn clear_variant_bits(self, bits: u16) -> BlockId {
        BlockId(self.0 & !(bits as u32 & BLOCK_VARIANT_MASK))
    }
    #[inline(always)]
    pub const fn xor_variant(self, var: u16) -> BlockId {
        BlockId(self.0 ^ (var as u32 & BLOCK_VARIANT_MASK))
    }

    /// Returns a new BlockId with the same base block and a different variant
    ///
    /// TODO: replace with [with_variant_unchecked] where feasible, for a smaller function
    pub fn with_variant(self, variant: u16) -> Result<BlockId> {
        ensure!(
            variant & (BLOCK_VARIANT_MASK as u16) == variant,
            BlockError::VariantOutOfRange(variant)
        );
        Ok(BlockId(self.base_id() | (variant as u32)))
    }
    /// Like [with_variant], but silently truncates excess bits. Note that while this is marked
    /// unchecked, it is still safe from a Rust memory safety standpoint.
    #[inline(always)]
    pub const fn with_variant_unchecked(self, variant: u16) -> BlockId {
        BlockId(self.base_id() | (variant as u32 & BLOCK_VARIANT_MASK))
    }
    #[inline(always)]
    pub const fn with_variant_of(self, other: BlockId) -> BlockId {
        BlockId(self.base_id() | (other.0 & BLOCK_VARIANT_MASK))
    }
    #[inline(always)]
    pub fn new(base: u32, variant: u16) -> Result<BlockId> {
        ensure!(
            base & BLOCK_VARIANT_MASK == 0,
            BlockError::VariantBitsNonzero(base)
        );
        ensure!(
            variant & (BLOCK_VARIANT_MASK as u16) == variant,
            BlockError::VariantOutOfRange(variant)
        );
        Ok(BlockId(base | (variant as u32)))
    }
    #[inline(always)]
    pub fn equals_ignore_variant(&self, other: BlockId) -> bool {
        self.base_id() == other.base_id()
    }

    pub const AIR: BlockId = BlockId(0);
}

impl From<u32> for BlockId {
    fn from(value: u32) -> Self {
        BlockId(value)
    }
}
impl From<BlockId> for u32 {
    fn from(value: BlockId) -> Self {
        value.0
    }
}
impl Debug for BlockId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&format!(
            "block:0x{:x}.{:03x}",
            self.0 >> 12,
            self.0 & BLOCK_VARIANT_MASK
        ))
    }
}

pub trait AtomicBlockIdExt {
    fn load_block_relaxed(&self) -> BlockId;
    fn store_block_relaxed(&self, id: BlockId);
}

impl AtomicBlockIdExt for AtomicU32 {
    #[inline(always)]
    fn load_block_relaxed(&self) -> BlockId {
        BlockId(self.load(Ordering::Relaxed))
    }
    #[inline(always)]
    fn store_block_relaxed(&self, id: BlockId) {
        self.store(id.0, Ordering::Relaxed)
    }
}
