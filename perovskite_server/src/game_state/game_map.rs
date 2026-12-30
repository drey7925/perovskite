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

use anyhow::Error;
use enumflags2::{BitFlag, BitFlags};
use perovskite_core::block_id::BlockId;
use perovskite_core::constants::{CHUNK_SIZE, CHUNK_SIZE_U8, CHUNK_VOLUME};
use perovskite_core::coordinates::PackedChunkIndex;
#[cfg(feature = "singleplayer-shared-buffers")]
use perovskite_core::util::SharedPaddedChunkBuffer;
use perovskite_core::vertical_occlusion::{ChunkColumn, LightScratchpad, OcclusionField};
use rustc_hash::{FxHashMap, FxHashSet};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::{
    collections::HashSet,
    fmt::Debug,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};
use tokio_util::sync::CancellationToken;
use tracy_client::{plot, span};

use crate::game_state::blocks::FixupReason;
use crate::game_state::game_map::neighbors::{build_neighbors, ChunkNeighbors};
use crate::game_state::game_map::templates::InMemTemplate;
use crate::game_state::handlers::CoalesceResult;
use crate::{
    database::{GameDatabase, KeySpace},
    game_state::inventory::Inventory,
};
use crate::{run_handler, BlockingRegionToken};
use perovskite_core::sync::{
    DefaultSyncBackend, GenericMutex, GenericRwLock, RwCondvar, SyncBackend,
};
use perovskite_core::util::{AtomicInstant, CachelineAligned};

use super::blocks::BlockInteractionResult;
use super::event::log_trace;
use super::{
    blocks::{
        self, BlockTypeManager, ExtendedData, ExtendedDataHolder, InlineContext, TryToBlockId,
    },
    event::{EventInitiator, HandlerContext, InitiatorState},
    items::ItemStack,
    GameState,
};

use perovskite_core::{
    coordinates::{BlockCoordinate, ChunkCoordinate, ChunkOffset},
    protocol::map as mapchunk_proto,
};
use prost::Message;

use log::{error, info, warn};

use crate::server::ServerArgs;
use anyhow::{bail, ensure, Context, Result};
use arc_swap::ArcSwapOption;
use integer_encoding::{VarIntReader, VarIntWriter};
use perovskite_core::protocol::map::ClientExtendedData;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::{
    sync::{broadcast, mpsc},
    task::JoinHandle,
};

trait AsDbKey
where
    Self: Sized,
{
    fn as_bytes(&self) -> Vec<u8>;
    fn from_bytes(bytes: &[u8]) -> Result<Self>;
}

trait StorageIndex {
    fn to_storage_offset(self) -> usize;
}
#[cfg(feature = "singleplayer-shared-buffers")]
impl StorageIndex for ChunkOffset {
    #[inline(always)]
    fn to_storage_offset(self) -> usize {
        use perovskite_core::coordinates::ChunkOffsetForOcclusionExt;
        self.as_padded_index()
    }
}
#[cfg(not(feature = "singleplayer-shared-buffers"))]
impl StorageIndex for ChunkOffset {
    #[inline(always)]
    fn to_storage_offset(self) -> usize {
        self.as_index().0 as usize
    }
}

#[cfg(feature = "singleplayer-shared-buffers")]
impl StorageIndex for PackedChunkIndex {
    #[inline(always)]
    fn to_storage_offset(self) -> usize {
        ChunkOffset::from_packed_index(self).to_storage_offset()
    }
}
#[cfg(not(feature = "singleplayer-shared-buffers"))]
impl StorageIndex for PackedChunkIndex {
    #[inline(always)]
    fn to_storage_offset(self) -> usize {
        self.0 as usize
    }
}

#[cfg(feature = "singleplayer-shared-buffers")]
type ChunkStorageBuffer = perovskite_core::util::SharedPaddedChunkBuffer;
#[cfg(not(feature = "singleplayer-shared-buffers"))]
type ChunkStorageBuffer = Arc<CachelineAligned<[AtomicU32; CHUNK_VOLUME]>>;

#[cfg(feature = "singleplayer-shared-buffers")]
const STORAGE_BUFFER_SIZE: usize = perovskite_core::constants::PADDED_CHUNK_VOLUME;
#[cfg(not(feature = "singleplayer-shared-buffers"))]
const STORAGE_BUFFER_SIZE: usize = perovskite_core::constants::CHUNK_VOLUME;

pub enum CasOutcome<T, U> {
    /// The block compared equal to the expected and was set accordingly.
    Match {
        old_block: BlockId,
        old_ext_data: Option<ExtendedData>,
        extra: T,
    },
    /// The block did not match the desired one, and no change was made to the map.
    Mismatch {
        old_block: BlockId,
        // The extended data that was attempted to be inserted
        new_ext_data: Option<ExtendedData>,
        extra: U,
    },
}
impl<T, U> CasOutcome<T, U> {
    pub fn is_match(&self) -> bool {
        match self {
            CasOutcome::Match { .. } => true,
            CasOutcome::Mismatch { .. } => false,
        }
    }
}
impl<T, U> From<CasOutcome<T, U>> for CasVerdict<T, U> {
    fn from(outcome: CasOutcome<T, U>) -> CasVerdict<T, U> {
        match outcome {
            CasOutcome::Match { extra, .. } => CasVerdict::Match(extra),
            CasOutcome::Mismatch { extra, .. } => CasVerdict::Mismatch(extra),
        }
    }
}
impl<T: Copy, U: Copy> From<&CasOutcome<T, U>> for CasVerdict<T, U> {
    fn from(outcome: &CasOutcome<T, U>) -> CasVerdict<T, U> {
        match outcome {
            CasOutcome::Match { extra, .. } => CasVerdict::Match(*extra),
            CasOutcome::Mismatch { extra, .. } => CasVerdict::Mismatch(*extra),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum CasVerdict<T, U> {
    /// The block compared equal to the expected and was set accordingly.
    Match(T),
    /// The block did not match the desired one, and no change was made to the map.
    Mismatch(U),
}

impl AsDbKey for BlockCoordinate {
    fn as_bytes(&self) -> Vec<u8> {
        let mut result = Vec::new();
        result
            .write_varint(self.x)
            .expect("varint write should not fail");
        result
            .write_varint(self.y)
            .expect("varint write should not fail");
        result
            .write_varint(self.z)
            .expect("varint write should not fail");
        result
    }

    fn from_bytes(bytes: &[u8]) -> Result<BlockCoordinate> {
        let len = bytes.len();
        let mut bytes = std::io::Cursor::new(bytes);
        let x = bytes.read_varint()?;
        let y = bytes.read_varint()?;
        let z = bytes.read_varint()?;
        ensure!(
            bytes.position() == len as u64,
            "Trailing data after provided bytes"
        );
        Ok(BlockCoordinate { x, y, z })
    }
}

impl AsDbKey for ChunkCoordinate {
    fn as_bytes(&self) -> Vec<u8> {
        let mut result = Vec::new();
        result
            .write_varint(self.x)
            .expect("varint write should not fail");
        result
            .write_varint(self.y)
            .expect("varint write should not fail");
        result
            .write_varint(self.z)
            .expect("varint write should not fail");
        result
    }

    fn from_bytes(bytes: &[u8]) -> Result<ChunkCoordinate> {
        let len = bytes.len();
        let mut bytes = std::io::Cursor::new(bytes);
        let x = bytes.read_varint()?;
        let y = bytes.read_varint()?;
        let z = bytes.read_varint()?;
        ensure!(
            bytes.position() == len as u64,
            "Trailing data after provided bytes"
        );
        Ok(ChunkCoordinate { x, y, z })
    }
}

#[derive(PartialEq, Eq)]
pub(crate) enum ChunkUsage {
    /// Chunk is for the client. Extended data is not present (or client-specific ext data will be present
    /// if that is implemented)
    Client,
    /// Chunk is for the server and its database. Extended data is present.
    Server,
    /// Chunk is for an in-memory singleplayer client.
    SingleplayerClient,
}

type OffsetIndex = PackedChunkIndex;
/// Representation of a single chunk in memory. Most game logic should instead use the game map directly,
/// which abstracts over chunk boundaries and presents a unified interface that does not require being aware
/// of how chunks are divided.
///
/// This class is meant for use by map generators and bulk map accesses that would be inefficient when done
/// block-by-block.
pub struct MapChunk {
    coord: ChunkCoordinate,
    block_ids: ChunkStorageBuffer,
    extended_data: Box<FxHashMap<OffsetIndex, ExtendedData>>,
    dirty: bool,
}
impl MapChunk {
    fn new(coord: ChunkCoordinate, storage: ChunkStorageBuffer) -> Self {
        Self {
            coord,
            block_ids: storage,
            extended_data: Default::default(),
            dirty: false,
        }
    }

    pub fn new_empty_for_test_or_preview(coord: ChunkCoordinate) -> MapChunk {
        Self {
            coord,
            block_ids: bytemuck::allocation::zeroed_arc(),
            extended_data: Box::default(),
            dirty: false,
        }
    }

    #[inline]
    pub fn coord(&self) -> ChunkCoordinate {
        self.coord
    }

    fn serialize(
        &self,
        usage: ChunkUsage,
        game_state: &GameState,
    ) -> Result<mapchunk_proto::StoredChunk> {
        let _span = span!("serialize chunk");
        let mut extended_data = Vec::new();
        let mut client_extended_data = Vec::new();
        match usage {
            ChunkUsage::Server => {
                for (index, ext_data) in self.extended_data.iter() {
                    let offset = ChunkOffset::from_packed_index(*index);
                    let block_coord = self.coord.with_offset(offset);
                    if let Some(ext_data_proto) = self.extended_data_to_proto_server(
                        *index,
                        block_coord,
                        ext_data,
                        game_state.block_types(),
                    )? {
                        extended_data.push(ext_data_proto);
                    }
                }
            }
            ChunkUsage::Client | ChunkUsage::SingleplayerClient => {
                for (index, ext_data) in self.extended_data.iter() {
                    let offset = ChunkOffset::from_packed_index(*index);
                    let block_coord = self.coord.with_offset(offset);
                    if let Some(ext_data_proto) = self.extended_data_to_proto_client(
                        *index,
                        block_coord,
                        ext_data,
                        game_state.block_types(),
                    )? {
                        client_extended_data.push(ext_data_proto);
                    }
                }
            }
        }

        let chunk_data = match usage {
            ChunkUsage::SingleplayerClient => None,
            _ => Some(mapchunk_proto::stored_chunk::ChunkData::V1(
                mapchunk_proto::ChunkV1 {
                    block_ids: self.proto_block_ids(),
                    extended_data,
                    client_extended_data,
                },
            )),
        };

        let proto = mapchunk_proto::StoredChunk {
            chunk_data,
            startup_counter: game_state.startup_counter,
        };

        Ok(proto)
    }

    #[cfg(feature = "singleplayer-shared-buffers")]
    fn proto_block_ids(&self) -> Vec<u32> {
        let mut dst = bytemuck::zeroed_vec(CHUNK_VOLUME);
        let dst_slice: &mut [u32; CHUNK_VOLUME] = dst.as_mut_slice().try_into().unwrap();

        perovskite_core::util::unpad_chunk_buffer(dst_slice, &self.block_ids);
        dst
    }

    #[cfg(not(feature = "singleplayer-shared-buffers"))]
    fn proto_block_ids(&self) -> Vec<u32> {
        self.block_ids
            .iter()
            .map(|x| x.load(Ordering::Relaxed))
            .collect()
    }

    fn extended_data_to_proto_client(
        &self,
        block_index: PackedChunkIndex,
        block_coord: BlockCoordinate,
        ext_data: &ExtendedData,
        blocks: &BlockTypeManager,
    ) -> Result<Option<mapchunk_proto::ClientExtendedData>> {
        // We're in MapChunk, so we have at least a read-level mutex, meaning we can use a relaxed load
        let id = self.block_ids[block_index.to_storage_offset()].load(Ordering::Relaxed);

        if !blocks.has_client_side_extended_data(id.into()) {
            return Ok(None);
        }
        let serialized_custom_data =
            serialize_single_client_extended_data(block_coord, ext_data, blocks, id.into())?;
        Ok(serialized_custom_data.map(|x| ClientExtendedData {
            offset_in_chunk: block_index.0 as u32,
            ..x
        }))
    }

    fn extended_data_to_proto_server(
        &self,
        block_index: PackedChunkIndex,
        block_coord: BlockCoordinate,
        ext_data: &ExtendedData,
        block_types: &BlockTypeManager,
    ) -> Result<Option<mapchunk_proto::ExtendedData>> {
        // We're in MapChunk, so we have at least a read-level mutex, meaning we can use a relaxed load
        let id = self.block_ids[block_index.to_storage_offset()].load(Ordering::Relaxed);
        let (block_type, _) = block_types.get_block_by_id(id.into())?;

        serialize_ext_data_for_server(block_index, block_coord, ext_data, block_type)
    }

    fn deserialize(
        coordinate: ChunkCoordinate,
        bytes: &[u8],
        game_state: &GameState,
        storage: ChunkStorageBuffer,
        ext_data_behavior: ExtendedDataBehavior,
    ) -> Result<MapChunk> {
        let _span = span!("parse chunk");
        let proto = mapchunk_proto::StoredChunk::decode(bytes)
            .with_context(|| "MapChunk proto serialization failed")?;
        let run_cold_load_postprocessors = proto.startup_counter != game_state.startup_counter;
        match proto.chunk_data {
            Some(mapchunk_proto::stored_chunk::ChunkData::V1(chunk_data)) => parse_v1(
                chunk_data,
                coordinate,
                game_state,
                storage,
                run_cold_load_postprocessors,
                ext_data_behavior,
            ),
            None => bail!("Missing chunk_data or unrecognized format"),
        }
    }

    #[inline]
    pub fn set_block(
        &mut self,
        coordinate: ChunkOffset,
        block: BlockId,
        extended_data: Option<ExtendedData>,
    ) -> (BlockId, Option<ExtendedData>) {
        self.set_block_by_index(coordinate.as_index(), block, extended_data)
    }

    /// Sets the block at the given coordinate within the chunk.
    /// This function is intended to be used from map generators and bulk timer callbacks
    ///
    /// When iterating fast through blocks on the server, this can be efficient since PackedChunkIndex
    /// directly indexes into the packed chunks held by the server in non-singleplayer mode. However in singleplayer
    /// the cost is probably closer to set_block since the index has to be converted to the singleplayer-oriented
    /// memory-saving layout that can be shared with the client.
    #[inline]
    pub fn set_block_by_index(
        &mut self,
        index: PackedChunkIndex,
        block: BlockId,
        extended_data: Option<ExtendedData>,
    ) -> (BlockId, Option<ExtendedData>) {
        // We have a &mut MapChunk, meaning we can use relaxed loads and stores
        let old_block = BlockId(self.block_ids[index.to_storage_offset()].load(Ordering::Relaxed));
        let extended_data_was_some = extended_data.is_some();
        self.block_ids[index.to_storage_offset()].store(block.into(), Ordering::Relaxed);
        let old_ext_data = if let Some(extended_data) = extended_data {
            self.extended_data.insert(index, extended_data)
        } else {
            self.extended_data.remove(&index)
        };

        if old_block != block || extended_data_was_some || old_ext_data.is_some() {
            self.dirty = true;
        }
        if old_block.equals_ignore_variant(block)
            && old_ext_data.is_some()
            && !extended_data_was_some
        {
            tracing::warn!("MapChunk set_block: Same block was kept, but extended data was wiped out. This is a sign of a possible bug; consider inserting a Some-but-logically-empty extended data instead")
        }
        (old_block, old_ext_data)
    }

    #[inline]
    pub fn set_block_no_ext(&mut self, offset: ChunkOffset, block: BlockId) {
        self.block_ids[offset.to_storage_offset()].store(block.0, Ordering::Relaxed);
        if !self.extended_data.is_empty() {
            self.extended_data.remove(&offset.as_index());
        }
        self.dirty = true;
    }

    #[inline]
    pub fn fill_column_slice(&mut self, x: u8, z: u8, y_start: u8, blocks: &[BlockId]) {
        assert!(
            x < CHUNK_SIZE_U8
                && z < CHUNK_SIZE_U8
                && (y_start as usize) + blocks.len() <= CHUNK_SIZE
        );
        if blocks.is_empty() {
            return;
        }
        let start_storage = ChunkOffset { x, y: y_start, z }.to_storage_offset();
        let start_packed = ChunkOffset { x, y: y_start, z }.as_index();
        if self.extended_data.is_empty() {
            for (dy, &block) in blocks.iter().enumerate() {
                self.block_ids[start_storage + dy].store(block.0, Ordering::Relaxed);
            }
        } else {
            for (dy, &block) in blocks.iter().enumerate() {
                let storage_index = start_storage + dy;
                let packed_index = PackedChunkIndex(start_packed.0 + dy as u16);
                self.block_ids[storage_index].store(block.0, Ordering::Relaxed);
                self.extended_data.remove(&packed_index);
            }
        }
        self.dirty = true;
    }

    /// Swaps blocks at two offsets, with extended data moved along with them
    #[inline]
    pub fn swap_blocks(&mut self, a: ChunkOffset, b: ChunkOffset) {
        if a == b {
            return;
        }
        let a_index = a.as_index();
        let b_index = b.as_index();

        // .swap() would have been nice, but it won't borrowck.
        let a_id = self.block_ids[a.to_storage_offset()].load(Ordering::Relaxed);
        let b_id = self.block_ids[b.to_storage_offset()].load(Ordering::Relaxed);
        self.block_ids[a.to_storage_offset()].store(b_id, Ordering::Relaxed);
        self.block_ids[b.to_storage_offset()].store(a_id, Ordering::Relaxed);

        let a_ext = self.extended_data.remove(&a_index);
        let b_ext = self.extended_data.remove(&b_index);
        if let Some(a_ext) = a_ext {
            self.extended_data.insert(b_index, a_ext);
        }
        if let Some(b_ext) = b_ext {
            self.extended_data.insert(a_index, b_ext);
        }
        self.dirty = true;
    }

    pub fn swap_blocks_across_chunks(
        a_chunk: &mut Self,
        b_chunk: &mut Self,
        a_coord: ChunkOffset,
        b_coord: ChunkOffset,
    ) {
        // std::mem::swap would have been nice, but it won't borrowck.
        let a_id = a_chunk.block_ids[a_coord.to_storage_offset()].load(Ordering::Relaxed);
        let b_id = b_chunk.block_ids[b_coord.to_storage_offset()].load(Ordering::Relaxed);
        a_chunk.block_ids[a_coord.to_storage_offset()].store(b_id, Ordering::Relaxed);
        b_chunk.block_ids[b_coord.to_storage_offset()].store(a_id, Ordering::Relaxed);

        // a_chunk and b_chunk cannot alias each other, so no need for an equality check
        let a_ext = a_chunk.extended_data.remove(&(a_coord.as_index()));
        let b_ext = b_chunk.extended_data.remove(&(b_coord.as_index()));
        if let Some(a_ext) = a_ext {
            b_chunk.extended_data.insert(b_coord.as_index(), a_ext);
        }
        if let Some(b_ext) = b_ext {
            a_chunk.extended_data.insert(a_coord.as_index(), b_ext);
        }
        a_chunk.dirty = true;
        b_chunk.dirty = true;
    }

    #[inline]
    pub fn get_block(&self, coordinate: ChunkOffset) -> BlockId {
        // We have a &MapChunk, meaning we can use relaxed loads
        BlockId(self.block_ids[coordinate.to_storage_offset()].load(Ordering::Relaxed))
    }

    #[inline]
    pub fn get_block_by_index(&self, index: PackedChunkIndex) -> BlockId {
        BlockId(self.block_ids[index.to_storage_offset()].load(Ordering::Relaxed))
    }

    pub fn get_block_with_ext_data<T>(
        &self,
        offset: ChunkOffset,
        extended_data_callback: impl FnOnce(&ExtendedData) -> Option<T>,
    ) -> (BlockId, Option<T>) {
        // We have a &MapChunk (under a read guard), so relaxed loads are fine.
        let id = self.block_ids[offset.to_storage_offset()].load(Ordering::Relaxed);
        let ext_data = self
            .extended_data
            .get(&(offset.as_index()))
            .and_then(|ext_data| extended_data_callback(ext_data));
        (BlockId(id), ext_data)
    }

    /// Fills the chunk with a single block type.
    pub fn fill(&mut self, id: BlockId) {
        for block_id in self.block_ids.iter() {
            block_id.store(id.into(), Ordering::Relaxed);
        }
    }
}

fn serialize_ext_data_for_server(
    block_index: PackedChunkIndex,
    block_coord: BlockCoordinate,
    ext_data: &ExtendedData,
    block_type: &blocks::BlockType,
) -> Result<Option<mapchunk_proto::ExtendedData>> {
    if ext_data.custom_data.is_some()
        || !ext_data.simple_data.is_empty()
        || !ext_data.inventories.is_empty()
    {
        let serialized_custom_data = match ext_data.custom_data.as_ref() {
            Some(x) => match &block_type.serialize_extended_data_handler {
                Some(serializer) => serializer(x).with_context(|| {
                    format!(
                        "Failed to serialize extended data for {} at {:?}",
                        block_type.client_info.short_name, block_coord
                    )
                })?,
                None => {
                    if ext_data.custom_data.is_some() {
                        error!(
                                "Block at {:?}, type {} indicated extended data, but had no serialize handler",
                                block_coord, block_type.client_info.short_name
                            );
                    }
                    None
                }
            },
            None => None,
        };
        let inventories = ext_data
            .inventories
            .iter()
            .map(|(k, v)| (k.clone(), v.to_proto()))
            .collect();

        Ok(Some(mapchunk_proto::ExtendedData {
            // proto/network uses the packed position, regardless of server flags
            offset_in_chunk: block_index.0.try_into().unwrap(),
            serialized_data: serialized_custom_data.unwrap_or_default(),
            simple_storage: ext_data.simple_data.clone(),
            inventories,
        }))
    } else {
        Ok(None)
    }
}

pub(crate) fn serialize_single_client_extended_data(
    block_coord: BlockCoordinate,
    ext_data: &ExtendedData,
    blocks: &BlockTypeManager,
    id: BlockId,
) -> Result<Option<ClientExtendedData>, Error> {
    let (block_type, _) = blocks.get_block_by_id(id)?;

    Ok(match &block_type.make_client_extended_data {
        Some(converter) => converter(id, ext_data)?,
        None => {
            error!("Block at {:?}, type {} indicated client-specific extended data, but had no handler to generate client extended data", block_coord, block_type.client_info.short_name);
            None
        }
    })
}

fn parse_v1(
    mut chunk_data: mapchunk_proto::ChunkV1,
    coordinate: ChunkCoordinate,
    game_state: &GameState,
    storage: ChunkStorageBuffer,
    run_cold_load_postprocessors: bool,
    ext_data_behavior: ExtendedDataBehavior,
) -> std::result::Result<MapChunk, Error> {
    let mut extended_data = FxHashMap::default();

    let src = match <&mut [u32; CHUNK_VOLUME]>::try_from(chunk_data.block_ids.as_mut_slice()) {
        Ok(slice) => slice,
        Err(_) => {
            bail!("Block IDs length != CHUNK_VOLUME");
        }
    };
    let src: &mut [BlockId; CHUNK_VOLUME] = bytemuck::must_cast_mut(src);
    if run_cold_load_postprocessors {
        // The length should be right, so this should be safe and zero or low cost
        for processor in game_state.block_types().cold_load_postprocessors() {
            processor(src);
        }
    }

    if matches!(ext_data_behavior, ExtendedDataBehavior::Include) {
        for ext_data_proto in chunk_data.extended_data.into_iter() {
            let offset_in_chunk = ext_data_proto.offset_in_chunk;
            ensure!(offset_in_chunk < (CHUNK_VOLUME as u32));
            let offset = ChunkOffset::from_packed_index(PackedChunkIndex(offset_in_chunk as u16));
            let block_coord = coordinate.with_offset(offset);
            let block_id = src[offset_in_chunk as usize];
            let (block_def, _) = game_state
                .game_map()
                .block_type_manager()
                .get_block_by_id(block_id.into())?;
            let ext_data = deserialize_server_ext_data(ext_data_proto, block_coord, block_def)?;
            extended_data.insert(offset.as_index(), ext_data);
        }
    }
    #[cfg(feature = "singleplayer-shared-buffers")]
    {
        perovskite_core::util::pad_chunk_buffer(storage.deref().deref(), &src);
    };

    #[cfg(not(feature = "singleplayer-shared-buffers"))]
    {
        for (i, block_id) in src.iter().enumerate() {
            use perovskite_core::block_id::AtomicBlockIdExt;
            storage[i].store_block_relaxed(*block_id);
        }
    };

    Ok(MapChunk {
        coord: coordinate,
        block_ids: storage.clone(),
        extended_data: Box::new(extended_data),
        dirty: false,
    })
}

fn deserialize_server_ext_data(
    ext_data_proto: mapchunk_proto::ExtendedData,
    block_coord: BlockCoordinate,
    block_def: &blocks::BlockType,
) -> Result<ExtendedData, Error> {
    let ext_data = if let Some(ref deserialize) = block_def.deserialize_extended_data_handler {
        ExtendedData {
            custom_data: deserialize(&ext_data_proto.serialized_data)?,
            simple_data: ext_data_proto.simple_storage,
            inventories: ext_data_proto
                .inventories
                .into_iter()
                .map(|(k, v)| Ok((k, Inventory::from_proto(v, None)?)))
                .collect::<Result<hashbrown::HashMap<_, _>>>()?,
        }
    } else {
        if !ext_data_proto.serialized_data.is_empty() {
            error!(
                "Block at {:?}, type {} has extended data, but had no deserialize handler",
                block_coord, block_def.client_info.short_name
            );
        }
        ExtendedData {
            custom_data: None,
            simple_data: ext_data_proto.simple_storage,
            inventories: ext_data_proto
                .inventories
                .into_iter()
                .map(|(k, v)| Ok((k, Inventory::from_proto(v, None)?)))
                .collect::<Result<hashbrown::HashMap<_, _>>>()?,
        }
    };
    Ok(ext_data)
}

#[derive(Clone, Debug)]
pub(crate) struct BlockUpdate {
    pub(crate) location: BlockCoordinate,
    pub(crate) id: BlockId,
    pub(crate) old_id: BlockId,
    pub(crate) new_ext_data: Option<ClientExtendedData>,
}
impl BlockUpdate {
    pub(crate) fn is_client_diff(&self, blocks: &BlockTypeManager) -> bool {
        if !self.id.equals_ignore_variant(self.old_id) {
            return true;
        }
        if blocks.has_client_side_extended_data(self.id) {
            // We don't have a good way to know what the old CED was
            return true;
        }

        // doesn't matter if we use old id or new id
        let update_mask = blocks.client_update_mask(self.id);
        let diff = self.id.variant() ^ self.old_id.variant();
        diff & update_mask != 0
    }
}

#[derive(Clone, Debug)]
pub(crate) enum UpdateBroadcast {
    Block(BlockUpdate),
    Chunk(ChunkCoordinate),
}
impl UpdateBroadcast {
    pub(crate) fn chunk(&self) -> ChunkCoordinate {
        match self {
            UpdateBroadcast::Block(update) => update.location.chunk(),
            UpdateBroadcast::Chunk(c) => *c,
        }
    }
}

struct MapChunkInnerReadGuard<'a, S: SyncBackend> {
    guard: S::ReadGuard<'a, HolderState>,
}
impl<'a, S: SyncBackend> Deref for MapChunkInnerReadGuard<'a, S> {
    type Target = MapChunk;
    fn deref(&self) -> &Self::Target {
        self.guard.unwrap()
    }
}

struct MapChunkInnerWriteGuard<'a, S: SyncBackend> {
    guard: S::WriteGuard<'a, HolderState>,
}
impl<'a, S: SyncBackend> MapChunkInnerWriteGuard<'a, S> {
    fn downgrade(self) -> MapChunkInnerReadGuard<'a, S> {
        MapChunkInnerReadGuard {
            guard: S::RwLock::downgrade_writer(self.guard),
        }
    }

    fn clone_block_ids(&self) -> Box<[u32; STORAGE_BUFFER_SIZE]> {
        self.block_ids
            .iter()
            .map(|x| x.load(Ordering::Relaxed))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap()
    }
}
impl<'a, S: SyncBackend> Deref for MapChunkInnerWriteGuard<'a, S> {
    type Target = MapChunk;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.guard.deref().unwrap()
    }
}
impl<'a, S: SyncBackend> DerefMut for MapChunkInnerWriteGuard<'a, S> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard.unwrap_mut()
    }
}

enum HolderState {
    Empty,
    Err(Error),
    Ok(MapChunk),
}
impl HolderState {
    #[inline(always)]
    fn unwrap_mut(&mut self) -> &mut MapChunk {
        if let HolderState::Ok(x) = self {
            x
        } else {
            panic!("HolderState is not Ok");
        }
    }
    #[inline(always)]
    fn unwrap(&self) -> &MapChunk {
        if let HolderState::Ok(x) = self {
            x
        } else {
            panic!("HolderState is not Ok");
        }
    }
}

struct MapChunkHolder<S: SyncBackend> {
    chunk: S::RwLock<HolderState>,
    condition: RwCondvar<HolderState, S>,
    // TODO - should these go into their own cache line to avoid ping-ponging?
    //
    // At this time, benchmarking shows unclear evidence regarding this.
    // TODO: write a multithreaded benchmark with contention.
    last_accessed: AtomicInstant,
    last_written: AtomicInstant,
    block_bloom_filter: cbloom::Filter,
    // A bit hacky - there are two arcs to the same data - one in the chunk, and one here.
    // The one in MapChunk is used for strong reads/writes under the control of a RwLock.
    // This one here is used for weak reads that don't require any consistency guarantees.
    atomic_storage: ChunkStorageBuffer,
    // This is set only if chunk's state is ready.
    fast_path_read_ready: AtomicBool,
}
impl<S: SyncBackend> MapChunkHolder<S> {
    fn new_empty() -> Self {
        Self {
            chunk: S::RwLock::new(HolderState::Empty),
            condition: RwCondvar::new(),
            last_accessed: AtomicInstant::new(),
            last_written: AtomicInstant::new(),
            // TODO: make bloom filter configurable or adaptive
            // For now, 128 bytes is a reasonable overhead (a chunk contains STORAGE_BUFFER_SIZE u32s which is 16 KiB already + extended data)
            // 5 hashers is a reasonable tradeoff - it's not the best false positive rate, but less hashers means cheaper insertion
            block_bloom_filter: cbloom::Filter::with_size_and_hashers(256, 7),
            atomic_storage: bytemuck::allocation::zeroed_arc(),
            fast_path_read_ready: AtomicBool::new(false),
        }
    }

    /// Get the chunk, blocking until it's loaded
    fn wait_and_get_for_read(
        &self,
        _token: &BlockingRegionToken,
    ) -> Result<MapChunkInnerReadGuard<'_, S>> {
        let mut guard = self.chunk.lock_read();
        let _span = span!("wait_and_get");
        loop {
            match &*guard {
                HolderState::Empty => {
                    log_trace("empty chunk waiting on condvar");
                    self.condition.wait_reader(&mut guard);
                }
                HolderState::Err(e) => return Err(Error::msg(format!("Chunk load failed: {e:?}"))),
                HolderState::Ok(_) => return Ok(MapChunkInnerReadGuard { guard }),
            }
        }
    }
    /// Get the chunk, returning None if it's not loaded yet
    /// However, this WILL wait for the mutex (just not for a database load/mapgen)
    fn try_get_read(
        &self,
        _token: &BlockingRegionToken,
    ) -> Result<Option<MapChunkInnerReadGuard<'_, S>>> {
        let guard = self.chunk.lock_read();
        match &*guard {
            HolderState::Empty => Ok(None),
            HolderState::Err(e) => Err(Error::msg(format!("Chunk load failed: {e:?}"))),
            HolderState::Ok(_) => Ok(Some(MapChunkInnerReadGuard { guard })),
        }
    }

    /// Get the chunk, blocking until it's loaded
    fn wait_and_get_for_write(
        &self,
        _token: &BlockingRegionToken,
    ) -> Result<MapChunkInnerWriteGuard<'_, S>> {
        let mut guard = self.chunk.lock_write();
        let _span = span!("wait_and_get");
        loop {
            match &*guard {
                HolderState::Empty => self.condition.wait_writer(&mut guard),
                HolderState::Err(e) => return Err(Error::msg(format!("Chunk load failed: {e:?}"))),
                HolderState::Ok(_) => return Ok(MapChunkInnerWriteGuard { guard }),
            }
        }
    }

    /// Get the chunk, returning None if it's not loaded yet
    /// However, this WILL wait for the mutex (just not for a database load/mapgen)
    fn try_get_write(
        &self,
        _token: &BlockingRegionToken,
    ) -> Result<Option<MapChunkInnerWriteGuard<'_, S>>> {
        let guard = self.chunk.lock_write();
        match &*guard {
            HolderState::Empty => Ok(None),
            HolderState::Err(e) => Err(Error::msg(format!("Chunk load failed: {e:?}"))),
            HolderState::Ok(_) => Ok(Some(MapChunkInnerWriteGuard { guard })),
        }
    }

    /// Set the chunk, and notify any threads waiting in wait_and_get
    fn fill(
        &self,
        chunk: MapChunk,
        light_columns: &FxHashMap<(i32, i32), ChunkColumn<impl SyncBackend>>,
        block_types: &BlockTypeManager,
    ) {
        assert!(Arc::ptr_eq(&chunk.block_ids, &self.atomic_storage));
        let mut seen_blocks = FxHashSet::default();
        for block_id in chunk
            .block_ids
            .iter()
            .map(|x| BlockId::from(x.load(Ordering::Relaxed)).base_id())
        {
            if seen_blocks.insert(block_id) {
                // this generates expensive `LOCK OR %rax(%r8,%rdx,8) as well as an expensive DIV
                // on x86_64.
                // Only insert unique block ids (still need to test this optimization)
                // TODO fork the bloom filter library and extend it to support constant lengths
                self.block_bloom_filter.insert(block_id as u64);
            }
        }
        let _span = span!("game_map waiting to fill chunk");
        let mut guard = self.chunk.lock_write();
        assert!(matches!(*guard, HolderState::Empty));

        self.fill_lighting_for_load(&chunk, light_columns, block_types);
        *guard = HolderState::Ok(chunk);
        self.fast_path_read_ready.store(true, Ordering::Release);
        self.condition.notify_all();
    }

    fn update_lighting_after_edit_point(
        &self,
        outer_guard: &MapChunkOuterGuard<S, impl SyncBackend>,
        chunk: &MapChunk,
        offset: ChunkOffset,
        block_types: &BlockTypeManager,
    ) {
        let light_column = outer_guard
            .read_guard
            .light_columns
            .get(&(chunk.coord.x, chunk.coord.z))
            .unwrap();
        let mut light_occluded = false;
        let mut weather_occluded = false;
        for y in 0..CHUNK_SIZE_U8 {
            let id = chunk.get_block(ChunkOffset {
                x: offset.x,
                y,
                z: offset.z,
            });
            if !block_types.allows_light_propagation(id) {
                light_occluded = true;
            }
            if !block_types.allows_weather_propagation(id) {
                weather_occluded = true;
            }
            if light_occluded && weather_occluded {
                break;
            }
        }

        let mut cursor = light_column.cursor_into(chunk.coord.y);
        assert!(cursor.current_valid());
        cursor
            .current_light_occlusion_mut()
            .set(offset.x, offset.z, light_occluded);
        cursor
            .current_weather_occlusion_mut()
            .set(offset.x, offset.z, weather_occluded);
        cursor.propagate_occlusion();
    }

    fn update_lighting_after_edit_all(
        &self,
        outer_guard: &MapChunkOuterGuard<S, impl SyncBackend>,
        chunk: &MapChunk,
        block_types: &BlockTypeManager,
    ) {
        let light_column = outer_guard
            .read_guard
            .light_columns
            .get(&(chunk.coord.x, chunk.coord.z))
            .unwrap();

        let mut cursor = light_column.cursor_into(chunk.coord.y);
        assert!(cursor.current_valid());
        for x in 0..CHUNK_SIZE_U8 {
            for z in 0..CHUNK_SIZE_U8 {
                let mut light_occluded = false;
                let mut weather_occluded = false;
                for y in 0..CHUNK_SIZE_U8 {
                    let id = chunk.get_block(ChunkOffset { x, y, z });
                    if !block_types.allows_light_propagation(id) {
                        light_occluded = true;
                    }
                    if !block_types.allows_weather_propagation(id) {
                        weather_occluded = true;
                    }
                    if light_occluded && weather_occluded {
                        break;
                    }
                }
                cursor
                    .current_light_occlusion_mut()
                    .set(x, z, light_occluded);
                cursor
                    .current_weather_occlusion_mut()
                    .set(x, z, weather_occluded);
            }
        }
        cursor.propagate_occlusion();
    }

    fn fill_lighting_for_load<L: SyncBackend>(
        &self,
        chunk: &MapChunk,
        light_columns: &FxHashMap<(i32, i32), ChunkColumn<L>>,
        block_types: &BlockTypeManager,
    ) {
        // Unwrap is ok - the light column should exist by the time the chunk was inserted.
        let light_column = light_columns.get(&(chunk.coord.x, chunk.coord.z)).unwrap();

        let mut light_occlusion = OcclusionField::zero();
        let mut weather_occlusion = OcclusionField::zero();
        for x in 0..CHUNK_SIZE_U8 {
            for z in 0..CHUNK_SIZE_U8 {
                let mut light_occluded = false;
                let mut weather_occluded = false;
                for y in 0..CHUNK_SIZE_U8 {
                    let id = chunk.get_block(ChunkOffset { x, y, z });
                    if !block_types.allows_light_propagation(id) {
                        light_occluded = true;
                    }
                    if !block_types.allows_weather_propagation(id) {
                        weather_occluded = true;
                    }
                    if light_occluded && weather_occluded {
                        break;
                    }
                }
                if light_occluded {
                    light_occlusion.set(x, z, true);
                }
                if weather_occluded {
                    weather_occlusion.set(x, z, true);
                }
            }
        }

        let mut cursor = light_column.cursor_into(chunk.coord.y);
        *cursor.current_light_occlusion_mut() = light_occlusion;
        *cursor.current_weather_occlusion_mut() = weather_occlusion;
        // We need to set this before the loop, since the cursor will advance. Technically, the
        // lighting state isn't valid until the incoming light is updated, but we will do so before
        // releasing any locks.
        cursor.mark_valid();
        cursor.propagate_occlusion();
    }

    /// Set the chunk to an error, and notify any waiting threads so they can propagate the error
    fn set_err(&self, err: Error) {
        let mut guard = self.chunk.lock_write();
        assert!(matches!(*guard, HolderState::Empty));
        *guard = HolderState::Err(err);
        self.condition.notify_all();
    }

    fn bump_access_time(&self) {
        self.last_accessed.update_now_release();
    }
}

struct MapChunkOuterGuard<'a, S: SyncBackend, L: SyncBackend> {
    read_guard: S::ReadGuard<'a, MapShard<S, L>>,
    coord: ChunkCoordinate,
    writeback_permit: Option<mpsc::Permit<'a, WritebackReq>>,
    force_writeback: bool,
}
impl<'a, S: SyncBackend, L: SyncBackend> MapChunkOuterGuard<'a, S, L> {
    // Actually submits a writeback request to the writeback queue.
    // Naming note - _inner because ServerGameMap first does some error checking and
    // monitoring/stats before calling this.
    fn write_back_inner(mut self) {
        self.last_written.update_now_release();
        self.writeback_permit
            .take()
            .expect("writeback_permit should always be present if writing back")
            .send(WritebackReq::Chunk(self.coord));
    }
}
impl<'a, S: SyncBackend, L: SyncBackend> Drop for MapChunkOuterGuard<'a, S, L> {
    fn drop(&mut self) {
        if self.force_writeback {
            // If the permit is still there, we didn't write this chunk back.
            // Do so now.
            // If the permit was already taken, we don't need to do anything.
            if let Some(permit) = self.writeback_permit.take() {
                self.last_written.update_now_release();
                permit.send(WritebackReq::Chunk(self.coord));
            }
        }
    }
}
impl<'a, S: SyncBackend, L: SyncBackend> Deref for MapChunkOuterGuard<'a, S, L> {
    type Target = MapChunkHolder<S>;
    fn deref(&self) -> &Self::Target {
        // This unwrap should always succeed - get_chunk and friends ensure that the chunk is inserted
        // before MapChunkOuterGuard is created
        self.read_guard.chunks.get(&self.coord).as_ref().unwrap()
    }
}

const NUM_CHUNK_SHARDS: usize = 16;

/// Shard ID for a chunk. Not guaranteed stable across process restarts, use only for locality
pub(crate) fn shard_id(coord: ChunkCoordinate) -> usize {
    // With coarse sharding, each player ends up in only a few shards, improving locality
    // For high-performance single-player, it may be worth using a finer hash (which must still
    // ignore the y-coordinate for lighting consistency)
    (coord.fine_hash_no_y() % NUM_CHUNK_SHARDS as u64) as usize
}

struct MapShard<S: SyncBackend, L: SyncBackend> {
    chunks: FxHashMap<ChunkCoordinate, MapChunkHolder<S>>,
    light_columns: FxHashMap<(i32, i32), ChunkColumn<L>>,
}
impl<S: SyncBackend, L: SyncBackend> MapShard<S, L> {
    fn new(_shard: usize) -> MapShard<S, L> {
        MapShard {
            chunks: FxHashMap::default(),
            light_columns: FxHashMap::default(),
        }
    }
}

/// Represents the entire map of the world.
/// This struct provides safe interior mutability - a shared reference
/// is enough to read and write it. Locking is done at an implementation-defined
/// granularity.
///
/// Type parameters:
///     S: The locking backend to use. All gameplay usage currently uses
///         `[crate::sync::DefaultRealBackend]` unconditionally. However, this is exposed
///         for testing purposes, e.g. for loom
///     L: The locking backend to use for lighting data.
pub struct ServerGameMap<S: SyncBackend = DefaultSyncBackend, L: SyncBackend = DefaultSyncBackend> {
    game_state: Weak<GameState>,
    database: Arc<dyn GameDatabase>,
    // sharded 16 ways based on the coarse hash of the chunk
    live_chunks: [CachelineAligned<S::RwLock<MapShard<S, L>>>; NUM_CHUNK_SHARDS],
    block_type_manager: Arc<BlockTypeManager>,
    block_update_sender: broadcast::Sender<UpdateBroadcast>,
    writeback_senders: [mpsc::Sender<WritebackReq>; NUM_CHUNK_SHARDS],
    // prefetchers
    early_shutdown: CancellationToken,
    // Writeback and cleanup
    shutdown: CancellationToken,
    // Advisory fast-path for checking shutdown. Not precisely ordered, not for ensuring memory-safety.
    // Set to true once shutdown is called, and never reset. The actual lifetime of the map is still governed
    // by whether someone has an Arc to the map or not; rather this is an advisory signal that rather than doing
    // map work, a holder of a map Arc should instead drop it.
    fast_shutdown_check: CachelineAligned<AtomicBool>,

    writeback_handles: [S::Mutex<Option<JoinHandle<Result<()>>>>; NUM_CHUNK_SHARDS],
    cleanup_handles: [S::Mutex<Option<JoinHandle<Result<()>>>>; NUM_CHUNK_SHARDS],

    prefetch_dispatch_task: S::Mutex<Option<JoinHandle<Result<()>>>>,
    // Sender used to introduce new slots to the prefetcher. Rather than have
    // a separate tokio::sync::Notify to wake up the prefetcher when task lists are updated,
    // we piggyback this notification by sending None here
    prefetch_slot_sender: mpsc::Sender<Option<PrefetcherSlot>>,

    timer_controller: S::Mutex<Option<timers::TimerController<S, L>>>,
}

#[derive(Clone, Copy)]
enum BackgroundTaskMode {
    Enabled,
    DisabledTestonly,
}

impl<S: SyncBackend, L: SyncBackend> ServerGameMap<S, L> {
    pub(crate) fn new(
        game_state: Weak<GameState>,
        database: Arc<dyn GameDatabase>,
        block_type_manager: Arc<BlockTypeManager>,
        args: &ServerArgs,
    ) -> Result<Arc<ServerGameMap<S, L>>> {
        Self::new_with_background_tasks(
            game_state,
            database,
            block_type_manager,
            args,
            BackgroundTaskMode::Enabled,
        )
    }
    fn new_with_background_tasks(
        game_state: Weak<GameState>,
        database: Arc<dyn GameDatabase>,
        block_type_manager: Arc<BlockTypeManager>,
        args: &ServerArgs,
        background_tasks: BackgroundTaskMode,
    ) -> Result<Arc<ServerGameMap<S, L>>> {
        let (block_update_sender, _) = broadcast::channel(BROADCAST_CHANNEL_SIZE);
        let mut writeback_senders = vec![];
        let mut writeback_receivers = vec![];
        for _ in 0..NUM_CHUNK_SHARDS {
            let (sender, receiver) = mpsc::channel(WRITEBACK_QUEUE_SIZE);
            writeback_senders.push(sender);
            writeback_receivers.push(receiver);
        }

        let (prefetch_slot_sender, prefetch_slot_receiver) = mpsc::channel(4);

        let cancellation = CancellationToken::new();
        let early_cancellation = CancellationToken::new();

        let result = Arc::new(ServerGameMap::<S, L> {
            game_state: game_state.clone(),
            database: database.clone(),
            live_chunks: std::array::from_fn(|shard| {
                CachelineAligned(S::RwLock::new(MapShard::new(shard)))
            }),
            block_type_manager,
            block_update_sender,
            writeback_senders: writeback_senders.try_into().unwrap(),
            shutdown: cancellation.clone(),
            early_shutdown: early_cancellation.clone(),
            fast_shutdown_check: CachelineAligned(AtomicBool::new(false)),
            writeback_handles: std::array::from_fn(|_| S::Mutex::new(None)),
            cleanup_handles: std::array::from_fn(|_| S::Mutex::new(None)),
            prefetch_dispatch_task: S::Mutex::new(None),
            prefetch_slot_sender,
            timer_controller: S::Mutex::new(None),
        });
        for (i, receiver) in writeback_receivers.into_iter().enumerate() {
            let game_state_clone = game_state.clone();
            let writeback = GameMapWriteback {
                map: result.clone(),
                receiver,
                cancellation: cancellation.clone(),
                shard_id: i,
            };
            let writeback_handle =
                crate::spawn_async(&format!("map_writeback_{}", i), async move {
                    match background_tasks {
                        BackgroundTaskMode::Enabled => {
                            Self::real_writeback_task(i, game_state_clone, writeback).await
                        }
                        BackgroundTaskMode::DisabledTestonly => {
                            Self::disabled_background_task(writeback.cancellation.clone()).await;
                            Ok(())
                        }
                    }
                })?;
            *result.writeback_handles[i].lock().deref_mut() = Some(writeback_handle);

            let cache_cleanup = MapCacheCleanup {
                map: result.clone(),
                cancellation: cancellation.clone(),
                shard_id: i,
            };

            let game_state_clone = game_state.clone();
            let cleanup_handle = crate::spawn_async(&format!("map_cleanup_{}", i), async move {
                match background_tasks {
                    BackgroundTaskMode::Enabled => {
                        Self::real_cleanup_task(i, cache_cleanup, game_state_clone).await
                    }
                    BackgroundTaskMode::DisabledTestonly => {
                        Self::disabled_background_task(cache_cleanup.cancellation.clone()).await;
                        Ok(())
                    }
                }
            })?;
            *result.cleanup_handles[i].lock() = Some(cleanup_handle);
        }
        let map_clone = result.clone();
        let cancellation_clone = early_cancellation.clone();
        let num_prefetchers = args.num_map_prefetchers;
        *result.prefetch_dispatch_task.lock() =
            Some(crate::spawn_async("map_prefetch", async move {
                run_prefetch_dispatch(
                    prefetch_slot_receiver,
                    map_clone,
                    num_prefetchers,
                    cancellation_clone,
                )
                .await;
                Ok(())
            })?);

        let timer_controller = timers::TimerController {
            map: result.clone(),
            game_state,
            // This needs to be separate from the cancellation token above, since we need the
            // timer controller to shut down before the rest of the map (since the timer controller
            // relies on the writeback thread to actually write back)
            cancellation: CancellationToken::new(),
            timers: FxHashMap::default(),
        };
        *result.timer_controller.lock() = Some(timer_controller);

        Ok(result)
    }

    async fn real_cleanup_task(
        shard: usize,
        mut cache_cleanup: MapCacheCleanup<S, L>,
        game_state_clone: Weak<GameState>,
    ) -> Result<()> {
        let result = cache_cleanup.run_loop().await;
        match result {
            Ok(()) => {
                if !cache_cleanup.cancellation.is_cancelled() {
                    tracing::error!(
                        "Map cache cleanup for shard {} exited while map wasn't shut down.",
                        shard
                    );
                }
                Ok(())
            }
            Err(e) => {
                tracing::error!(
                    "Map cache cleanup for shard {} exited with an error: {:?}",
                    shard,
                    e
                );
                if let Some(gs) = game_state_clone.upgrade() {
                    gs.crash_shutdown(e);
                } else {
                    tracing::error!("Game state is gone, cannot start crash shutdown. Did it shut down before us?")
                }
                bail!("Crash initiated");
            }
        }
    }

    async fn real_writeback_task(
        shard: usize,
        game_state_clone: Weak<GameState>,
        mut writeback: GameMapWriteback<S, L>,
    ) -> Result<()> {
        let result = writeback.run_loop().await;
        match result {
            Ok(()) => {
                if !writeback.cancellation.is_cancelled() {
                    tracing::error!(
                        "Map writeback for shard {} exited while map wasn't shut down.",
                        shard
                    );
                }
                Ok(())
            }
            Err(e) => {
                tracing::error!(
                    "Map writeback for shard {} exited with an error: {:?}",
                    shard,
                    e
                );
                if let Some(gs) = game_state_clone.upgrade() {
                    gs.crash_shutdown(e);
                } else {
                    tracing::error!("Game state is gone, cannot start crash shutdown. Did it shut down before us?")
                }
                bail!("Crash initiated");
            }
        }
    }

    async fn disabled_background_task(cancellation: CancellationToken) {
        cancellation.cancelled().await;
    }

    pub(crate) fn bump_chunk(&self, coord: ChunkCoordinate) -> bool {
        let _span = span!("bump_access_time");
        if let Some(chunk) = self.live_chunks[shard_id(coord)]
            .lock_read()
            .chunks
            .get(&coord)
        {
            chunk.bump_access_time();
            true
        } else {
            false
        }
    }

    /// Gets a block + variant without its extended data. This will load data from disk if the chunk
    /// is not currently loaded into the map, and the chunk will remain loaded until the cache decides to
    /// unload it.
    pub fn get_block(&self, coord: BlockCoordinate) -> Result<BlockId> {
        crate::block_in_place(|token| {
            let chunk_guard = self.get_chunk(
                coord.chunk(),
                WritebackPermitStrategy::ReadOnlyAccess,
                token,
            )?;
            let chunk = chunk_guard.wait_and_get_for_read(token)?;

            let id = chunk.block_ids[coord.offset().to_storage_offset()].load(Ordering::Relaxed);
            Ok(id.into())
        })
    }

    /// Gets a block from the map + its variant + its extended data.
    ///
    /// Because the extended data is not necessarily Clone or Copy, it is provided by calling the provided
    /// callback; if it matches your desired type (using Any::downcast_ref or similar), you can retrieve/copy
    /// any relevant data out.
    ///
    /// Warning: If your extended data includes interior mutability (mutex, refcell, etc), it is important
    /// to note that this function does NOT set the dirty bit on the chunk, and any changes made via that
    /// interior mutability may be lost. Furthermore, this function will NOT lead to the extended data being
    /// written back to disk. If you want to modify the extended memory, you must use something different like
    /// [Self::mutate_block_atomically].
    ///
    /// See the docstring of [ExtendedDataHolder] for more details.
    pub fn get_block_with_extended_data<F, T>(
        &self,
        coord: BlockCoordinate,
        extended_data_callback: F,
    ) -> Result<(BlockId, Option<T>)>
    where
        F: FnOnce(BlockId, &ExtendedData) -> Result<Option<T>>,
    {
        crate::block_in_place(|token| {
            let chunk_guard = self.get_chunk(
                coord.chunk(),
                WritebackPermitStrategy::ReadOnlyAccess,
                token,
            )?;
            let chunk = chunk_guard.wait_and_get_for_read(token)?;

            let id = chunk.block_ids[coord.offset().to_storage_offset()].load(Ordering::Relaxed);
            let ext_data = match chunk.extended_data.get(&coord.offset().as_index()) {
                Some(x) => extended_data_callback(BlockId(id), x)?,
                None => None,
            };

            Ok((id.into(), ext_data))
        })
    }

    fn get_block_with_extended_data_no_load<F, T>(
        &self,
        coord: BlockCoordinate,
        extended_data_callback: F,
    ) -> Result<Option<(BlockId, Option<T>)>>
    where
        F: FnOnce(BlockId, &ExtendedData) -> Option<T>,
    {
        crate::block_in_place(|token| {
            let chunk_guard = match self.try_get_chunk(coord.chunk(), false) {
                Some(x) => x,
                None => return Ok(None),
            };
            let chunk = match chunk_guard.try_get_read(token)? {
                Some(x) => x,
                None => return Ok(None),
            };

            let id = chunk.block_ids[coord.offset().to_storage_offset()].load(Ordering::Relaxed);
            let ext_data = match chunk.extended_data.get(&coord.offset().as_index()) {
                Some(x) => extended_data_callback(BlockId(id), x),
                None => None,
            };

            Ok(Some((BlockId(id), ext_data)))
        })
    }

    /// Attempts to get a block without its extended data. Will not attempt to load blocks on cache misses
    ///
    /// This avoids taking write locks or doing expensive IO, at the expense of sometimes not being able to
    /// actually get the block
    ///
    /// However, it will still wait to get a read lock for the chunk map itself. The only circumstances
    /// where this should fail is if the chunk is unloaded.
    pub fn try_get_block(&self, coord: BlockCoordinate) -> Option<BlockId> {
        let chunk_guard = self.try_get_chunk(coord.chunk(), false)?;
        // We don't have a mapchunk lock, so we need actual atomic ordering here
        if chunk_guard.fast_path_read_ready.load(Ordering::Acquire) {
            // Relaxed read of chunk storage: we're not offering much of an ordering guarantee to the user.
            // If someone requires synchronization between blocks, they're doing something subtle - initially
            // they can use their own barriers, and we can revisit this in the future if a need arises.
            Some(
                chunk_guard.atomic_storage[coord.offset().to_storage_offset()]
                    .load(Ordering::Relaxed)
                    .into(),
            )
        } else {
            None
        }
    }

    /// Locks a chunk for reading, and invokes the given closure on the data of that chunk.
    /// This is ***much*** faster than doing individual `get_block` or similar, as long as all reads
    /// are from the same chunk.
    ///
    /// The closure should be as fast as possible; **do not** call other game map methods from
    /// inside the closure - it may deadlock.
    pub fn bulk_read_chunk<T>(
        &self,
        chunk: ChunkCoordinate,
        closure: impl FnOnce(&MapChunk) -> Result<T>,
    ) -> Result<T> {
        crate::block_in_place(|token| {
            let outer = self.get_chunk(chunk, WritebackPermitStrategy::ReadOnlyAccess, token)?;
            let guard = outer.wait_and_get_for_read(token)?;
            let result = closure(&guard);
            drop(guard);
            drop(outer);
            result
        })
    }

    /// Locks a chunk for writing, and invokes the given closure on the data of that chunk. This is ***much***
    /// faster than doing individual `set_block` or similar, as long as all writes go to the same chunk.
    ///
    /// Once the closure is done, the changes will be stored to the map, stored to disk, and made visible
    /// to players that can see the chunk.
    ///
    /// The closure should be as fast as possible; **do not** call other game map methods from
    /// inside the closure - it may deadlock.
    pub fn bulk_write_chunk<T>(
        &self,
        coord: ChunkCoordinate,
        closure: impl FnOnce(&mut MapChunk) -> Result<T>,
    ) -> Result<T> {
        crate::block_in_place(|token| {
            let outer = self.get_chunk(coord, WritebackPermitStrategy::MayWrite, token)?;
            let mut guard = outer.wait_and_get_for_write(token)?;
            let result = closure(&mut guard);
            outer.update_lighting_after_edit_all(&outer, &guard, self.block_type_manager());
            drop(guard);
            self.enqueue_writeback(outer)?;
            self.broadcast_bulk_chunk_update(coord);
            result
        })
    }

    /// Locks a chunk for writing, loads its neighbors, and invokes the closure on the data of the chunk.
    /// This is much faster than individual set_block and provides an  (unlocked, potentially-stale) view
    /// of the neighbors.
    pub fn bulk_write_chunk_with_neighbors<T>(
        &self,
        coord: ChunkCoordinate,
        closure: impl FnOnce(&mut MapChunk, &ChunkNeighbors, &LightScratchpad) -> Result<T>,
    ) -> Result<T> {
        crate::block_in_place(|token| {
            let outer = self.get_chunk(coord, WritebackPermitStrategy::MayWrite, token)?;

            let mut neighbors = ChunkNeighbors::default();
            let mut light_scratchpad = LightScratchpad::default();

            build_neighbors(&mut neighbors, coord, self, true, token, |_| true)?;
            neighbors.populate_lighting(self.block_type_manager(), &mut light_scratchpad);

            let result = {
                let mut guard = outer.wait_and_get_for_write(token)?;

                // FIXME(consistency): if more consistency is needeed for the center chunk,
                // copy blocks into neighbor and populate lighting under the lock. This should
                // probably be configurable as it does make the critical section longer
                let result = closure(&mut guard, &neighbors, &light_scratchpad);
                outer.update_lighting_after_edit_all(&outer, &guard, self.block_type_manager());
                drop(guard);
                result
            };

            self.enqueue_writeback(outer)?;
            self.broadcast_bulk_chunk_update(coord);
            result
        })
    }

    pub(crate) async fn alloc_prefetch_handle(&self) -> Result<PrefetcherHandle> {
        let storage = Arc::new(ArcSwapOption::new(None));

        let slot = PrefetcherSlot {
            items: storage.clone(),
            item_idx: 0,
            generation: 0,
        };
        let mut handle = PrefetcherHandle {
            items: storage,
            generation: 0,
        };
        handle.publish_task_list(vec![]);
        self.prefetch_slot_sender.send(Some(slot)).await?;
        Ok(handle)
    }

    pub(crate) async fn push_prefetch_work_items(
        &self,
        handle: &mut PrefetcherHandle,
        tasks: Vec<ChunkCoordinate>,
    ) -> Result<()> {
        handle.publish_task_list(tasks);
        self.prefetch_slot_sender.send(None).await?;
        Ok(())
    }

    /// Sets a block on the map. No handlers are run, and the block is updated unconditionally.
    /// The old block is returned along with its extended data, if any.
    ///
    /// Args:
    ///  * coord: The coordinate to set
    ///  * block: The block to set, as a `BlockId`, a `FastBlockName`, or `&str`.
    pub fn set_block<T: TryToBlockId>(
        &self,
        coord: BlockCoordinate,
        block: T,
        ext_data: Option<ExtendedData>,
    ) -> Result<(BlockId, Option<ExtendedData>)> {
        let new_id = block
            .try_to_block_id(&self.block_type_manager)
            .with_context(|| "Block not found")?;
        self.mutate_block_atomically(coord, |bt, ext| {
            let old_id = *bt;
            *bt = new_id;
            let old_ext = ext.replace_efficiently(ext_data);
            Ok((old_id, old_ext))
        })
    }

    /// Sets a block on the map. No handlers are run, and the block is updated unconditionally.
    /// The old block is returned along with its extended data, if any.
    #[deprecated = "Use `compare_and_set_block`, pass a suitable predicate"]
    pub fn compare_and_set_block_legacy<T: TryToBlockId, U: TryToBlockId>(
        &self,
        coord: BlockCoordinate,
        expected: T,
        block: U,
        extended_data: Option<ExtendedData>,
        check_variant: bool,
    ) -> Result<CasOutcome<(), ()>> {
        let expected = expected
            .try_to_block_id(&self.block_type_manager)
            .context("Could not convert expected block type to a block ID")?;
        if check_variant {
            self.compare_and_set_block(coord, expected, block, extended_data)
        } else {
            self.compare_and_set_block(coord, IgnoringVariant(expected), block, extended_data)
        }
    }

    /// Sets a block on the map. No handlers are run, and the block is updated unconditionally.
    /// Return value:
    ///   * CasOutcome: Whether compare and set succeeded
    ///   * The old block is returned
    ///   * Extended data: if match succeeded then its extended data is returned. **Caution:** If
    ///     match fails, `new_extended_data` is returned back to you to try again; if you need the
    ///     existing block's extended data, inspect it from the predicate and/or use [Self::mutate_block_atomically]
    ///     instead.
    pub fn compare_and_set_block<F: CasPredicate<T, U>, B: TryToBlockId, T, U>(
        &self,
        coord: BlockCoordinate,
        predicate: F,
        new_block: B,
        new_ext_data: Option<ExtendedData>,
    ) -> Result<CasOutcome<T, U>> {
        let new_id = new_block
            .try_to_block_id(&self.block_type_manager)
            .with_context(|| "Block not found")?;
        self.mutate_block_atomically(
            coord,
            |block_type, extended_data: &mut ExtendedDataHolder| {
                let old_block = *block_type;
                match predicate.matches(old_block, extended_data.as_ref())? {
                    CasVerdict::Match(extra) => {
                        *block_type = new_id;
                        let old_ext_data = extended_data.replace_efficiently(new_ext_data);
                        Ok(CasOutcome::Match {
                            old_block,
                            old_ext_data,
                            extra,
                        })
                    }
                    CasVerdict::Mismatch(extra) => Ok(CasOutcome::Mismatch {
                        old_block,
                        new_ext_data,
                        extra,
                    }),
                }
            },
        )
    }

    /// Runs the given mutator on the block and its extended data.
    /// The function may mutate the data, or leave it as-is, and it may return a value to the caller
    /// through its own return value.
    ///
    /// Notes:
    /// * If the mutator changes the block type, it should set the extended data to
    /// None, or to an extended data object that the new block type can handle.
    /// * If the mutator returns a non-Ok status, any changes it made will still be applied.
    ///
    /// It is not safe to call other GameMap functions (e.g. get/set blocks) from the handler, nor
    /// inventory functions associated with the inventory manager - they may deadlock. However,
    /// accessing the inventories in the extended data passed into your callback *is* safe.
    ///
    /// It *is* safe to call non-mutating block_types functions (e.g. checking if a block is in a
    /// block group, or getting its name) from the mutator, but care should be taken to avoid
    /// particularly slow operations (e.g. checking a lot of groups, etc).
    ///
    /// TODO: See <https://play.rust-lang.org/?version=nightly&mode=debug&edition=2024&gist=d1809ad103fe25aa3d7e9e8284a71fac>
    /// Once auto traits and negative impls are stabilized, add a bound using this technique.
    ///
    /// Warning: If the mutator panics, the extended data may be lost.
    ///
    /// Warning: If your extended data includes interior mutability (mutex, refcell, etc), it is important
    /// to note that this function may fail to detect changes if the dirty bit is not set manually.
    /// See the docstring of [ExtendedDataHolder] for more details.
    pub fn mutate_block_atomically<F, T>(&self, coord: BlockCoordinate, mutator: F) -> Result<T>
    where
        F: FnOnce(&mut BlockId, &mut ExtendedDataHolder) -> Result<T>,
    {
        crate::block_in_place(|token| {
            let chunk_guard =
                self.get_chunk(coord.chunk(), WritebackPermitStrategy::MayWrite, token)?;
            let mut chunk = chunk_guard.wait_and_get_for_write(token)?;

            let (result, invalidations) = self.mutate_block_atomically_locked(
                &chunk_guard,
                &mut chunk,
                coord,
                mutator,
                self,
                BroadcastMode::DoBroadcast,
                token,
            )?;
            if invalidations.contains(Invalidations::Sunlight) {
                // mutate_block_atomically_locked already sent a broadcast.
                chunk_guard.update_lighting_after_edit_point(
                    &chunk_guard,
                    &chunk,
                    coord.offset(),
                    self.block_type_manager(),
                );
            }
            drop(chunk);
            if invalidations.contains(Invalidations::ChunkWriteback) {
                self.enqueue_writeback(chunk_guard)?;
            }
            Ok(result)
        })
    }

    /// Same as [Self::mutate_block_atomically], but returns None if it cannot immediately run the mutator without
    /// having to block (for a mutex, writeback permit, or IO).
    ///
    /// Args:
    /// * `coord` - the block coordinate
    /// * `mutator` - the function to run. Same signature and warnings apply as `mutate_block_atomically`
    /// * `wait_for_inner` - If true, we're willing to wait for the inner mutex; this is useful if
    ///                      the caller is OK with blocking but doesn't want to load unloaded chunks (which could cause disk IO or mapgen)
    ///
    /// Warning: If your extended data includes interior mutability (mutex, refcell, etc), it is important
    /// to note that this function may fail to detect changes if the dirty bit is not set manually.
    /// See the docstring of [ExtendedDataHolder] for more details.
    pub fn try_mutate_block_atomically<F, T>(
        &self,
        coord: BlockCoordinate,
        mutator: F,
        wait_for_inner: bool,
    ) -> Result<Option<T>>
    where
        F: FnOnce(&mut BlockId, &mut ExtendedDataHolder) -> Result<T>,
    {
        let chunk_guard = match self.try_get_chunk(coord.chunk(), true) {
            Some(x) => x,
            None => return Ok(None),
        };
        crate::block_in_place(|token| {
            let mut chunk = if wait_for_inner {
                chunk_guard.wait_and_get_for_write(token)?
            } else {
                match chunk_guard.try_get_write(token)? {
                    Some(x) => x,
                    None => return Ok(None),
                }
            };

            let (result, invalidations) = self.mutate_block_atomically_locked(
                &chunk_guard,
                &mut chunk,
                coord,
                mutator,
                self,
                BroadcastMode::DoBroadcast,
                token,
            )?;
            if invalidations.contains(Invalidations::Sunlight) {
                // mutate_block_atomically_locked already sent a broadcast.
                chunk_guard.update_lighting_after_edit_point(
                    &chunk_guard,
                    &chunk,
                    coord.offset(),
                    self.block_type_manager(),
                );
            }
            drop(chunk);
            if invalidations.contains(Invalidations::ChunkWriteback) {
                self.enqueue_writeback(chunk_guard)?;
            }
            Ok(Some(result))
        })
    }

    /// Internal impl detail of mutate_block_atomically and timers
    fn mutate_block_atomically_locked<F, T>(
        &self,
        holder: &MapChunkHolder<S>,
        chunk: &mut MapChunkInnerWriteGuard<'_, S>,
        coord: BlockCoordinate,
        mutator: F,
        game_map: &ServerGameMap<S, L>,
        broadcast_mode: BroadcastMode,
        _token: &BlockingRegionToken,
    ) -> Result<(T, BitFlags<Invalidations>)>
    where
        F: FnOnce(&mut BlockId, &mut ExtendedDataHolder) -> Result<T>,
    {
        let mut invalidations = Invalidations::empty();

        let offset = coord.offset();
        let mut extended_data = chunk.extended_data.remove(&offset.as_index());

        let mut data_holder = ExtendedDataHolder::new(&mut extended_data);

        let old_id = chunk.block_ids[offset.to_storage_offset()]
            .load(Ordering::Relaxed)
            .into();
        let mut new_id = old_id;
        let closure_result = mutator(&mut new_id, &mut data_holder);

        // The dirty bit is set automatically when extended data is modified through
        // DerefMut. Users of the API are warned that interior mutability can lead to
        // missed updates if the dirty bit is not set manually.
        let extended_data_dirty = data_holder.dirty();
        let client_ext_data = self.maybe_client_ext_data(coord, new_id, extended_data.as_ref())?;
        if let Some(new_data) = extended_data {
            chunk.extended_data.insert(offset.as_index(), new_data);
        }

        if new_id != old_id {
            chunk.block_ids[offset.to_storage_offset()].store(new_id.into(), Ordering::Relaxed);
            chunk.dirty = true;
            holder.block_bloom_filter.insert(new_id.base_id() as u64)
        }
        if extended_data_dirty {
            chunk.dirty = true;
            // data holder is dirty, so inventories might have been updated
            self.game_state
                .upgrade()
                .unwrap()
                .inventory_manager()
                .broadcast_block_update(chunk.coord.with_offset(offset));
        }

        if new_id != old_id {
            invalidations.insert(Invalidations::ChunkWriteback);

            let light_change = self.block_type_manager().allows_light_propagation(old_id)
                ^ self.block_type_manager().allows_light_propagation(new_id);
            if light_change {
                invalidations.insert(Invalidations::Sunlight);
            }
        }
        if client_ext_data.is_some() {
            invalidations.insert(Invalidations::ClientExtendedData);
        }

        // TODO: Unify this into Invalidations, and refactor it out of this core function.
        if broadcast_mode == BroadcastMode::DoBroadcast
            && (new_id != old_id || client_ext_data.is_some())
        {
            game_map.broadcast_block_id_change(BlockUpdate {
                location: coord,
                id: new_id,
                old_id,
                new_ext_data: client_ext_data,
            });
        }

        Ok((closure_result?, invalidations))
    }

    /// Digs a block, running its on-dig event handler. The items it drops are returned.
    ///
    /// This does not check whether the tool is able to select or dig the block.
    pub fn dig_block(
        &self,
        coord: BlockCoordinate,
        initiator: &EventInitiator,
        initiator_state: InitiatorState,
        tool: Option<&ItemStack>,
    ) -> Result<BlockInteractionResult> {
        self.run_block_interaction(
            coord,
            initiator,
            initiator_state,
            tool,
            |block| block.dig_handler_inline.as_deref(),
            |block| block.dig_handler_full.as_deref(),
        )
    }

    /// Taps a block, as if it were hit without being fully dug. The items it drops are returned.
    ///
    /// This does not check whether the tool is able to select or tap the block
    pub fn tap_block(
        &self,
        coord: BlockCoordinate,
        initiator: &EventInitiator,
        initiator_state: InitiatorState,
        tool: Option<&ItemStack>,
    ) -> Result<BlockInteractionResult> {
        self.run_block_interaction(
            coord,
            initiator,
            initiator_state,
            tool,
            |block| block.tap_handler_inline.as_deref(),
            |block| block.tap_handler_full.as_deref(),
        )
    }

    /// Fixes up a block that was just moved or rotated. See [`crate::game_state::blocks`]
    /// and [`crate::game_state::blocks::BlockType`] for more details about fixup handlers.
    ///
    /// tl;dr: you should call this after you handle a block type you do not control (e.g. move it in
    /// space. like with a piston) and need the block to adapt to its new location, neighbors, etc.
    ///
    /// TODO: Refine the exact semantics and identify when fixups might happen automatically.
    pub fn fixup_block(
        &self,
        coord: BlockCoordinate,
        initiator: &EventInitiator,
        initiator_state: InitiatorState,
        reason: FixupReason,
    ) -> Result<()> {
        self.run_block_interaction(
            coord,
            initiator,
            initiator_state,
            reason,
            |block| block.fixup_handler_inline.as_deref(),
            |block| block.fixup_handler_full.as_deref(),
        )
    }

    #[cfg(any(test, feature = "test-support", doctest))]
    /// Triggers a timer by name.
    ///
    /// The timer will still run as normal on a timer thread, perhaps concurrently with this call.
    ///
    /// This is meant for unit-testing; while it doesn't affect correctness of real gameplay,
    /// it does have an efficiency loss since it runs inline, without ability to deduplicate
    /// work between timer ticks.
    pub fn run_timer_inline(&self, name: &str) -> Result<()> {
        self.timer_controller
            .lock()
            .as_ref()
            .expect("Timer controller not initialized")
            .run_timer(name)
    }

    #[cfg(any(test, feature = "test-support", doctest))]
    /// Triggers all timers. This is only available in test builds.
    ///
    /// Clock-based ticks are not rescheduled.
    ///
    /// This is meant for unit-testing; while it doesn't affect correctness of real gameplay,
    /// it does have an efficiency loss since it runs inline, without ability to deduplicate
    /// work between timer ticks.
    pub fn run_all_timers_inline(&self) -> Result<()> {
        self.timer_controller
            .lock()
            .as_ref()
            .expect("Timer controller not initialized")
            .run_all_timers()
    }

    /// Runs the given dig or interact handler for the block at the specified coordinate.
    ///
    /// This method will retrieve the block at the provided coordinate, look up its dig or interact
    /// handler based on the provided callbacks, and invoke it with the given context.
    ///
    /// Any items dropped by the handler will be returned. Note that if a dig handler is provided,
    /// it is assumed the block's dig handler has already been run separately.
    ///
    /// # Arguments
    ///
    /// * `coord` - The block coordinate to run the handler for.
    /// * `initiator` - The initiator of this event, for handler context.
    /// * `param` - Additional parameter for the handler. Typically an Option<&ItemStack> for tool interactions
    /// * `get_block_inline_handler` - Callback to retrieve the desired inline handler from the block that was found.
    /// * `get_block_full_handler` - Callback to retrieve the desired full handler from the block that was found.
    ///
    /// # Returns
    ///
    /// A vector containing any item stacks dropped by the invoked handlers.
    ///
    /// # Errors
    ///
    /// Returns any error encountered while retrieving the block or invoking handlers.
    pub fn run_block_interaction<F, G, T: Copy, U: Default + CoalesceResult>(
        &self,
        coord: BlockCoordinate,
        initiator: &EventInitiator,
        initiator_state: InitiatorState,
        param: T,
        get_block_inline_handler: F,
        get_block_full_handler: G,
    ) -> Result<U>
    where
        F: Fn(&blocks::BlockType) -> Option<&blocks::InlineGenericHandler<T, U>>,
        G: Fn(&blocks::BlockType) -> Option<&blocks::FullGenericHandler<T, U>>,
    {
        let game_state = self.game_state();
        let tick = game_state.tick();
        let (blocktype, mut result, deferred_actions) =
            self.mutate_block_atomically(coord, |block, ext_data| {
                let (blocktype, _) = self.block_type_manager().get_block(*block)?;

                if let Some(ref inline_handler) = get_block_inline_handler(blocktype) {
                    let mut ctx = InlineContext {
                        tick,
                        initiator: initiator.clone(),
                        location: coord,
                        block_types: self.block_type_manager(),
                        items: game_state.item_manager(),
                        deferred_actions: smallvec::SmallVec::new(),
                    };
                    let result = run_handler!(
                        || (inline_handler)(&mut ctx, block, ext_data, param),
                        "block_inline",
                        initiator,
                    )?;
                    Ok((blocktype, result, ctx.deferred_actions))
                } else {
                    Ok((blocktype, Default::default(), smallvec::SmallVec::new()))
                }
            })?;

        let ctx = HandlerContext {
            tick,
            initiator: initiator.clone(),
            game_state: self.game_state(),
            initiator_state,
        };
        for action in deferred_actions {
            run_handler!(|| action(&ctx), "block_inline_deferred", initiator)?;
        }

        if let Some(full_handler) = get_block_full_handler(blocktype) {
            let new_result = run_handler!(
                || (full_handler)(&ctx, coord, param),
                "block_full",
                initiator,
            )?;
            result = U::coalesce(result, new_result);
        }

        Ok(result)
    }

    /// Runs an inline block interaction at the given coordinate.
    ///
    /// This is a lower-level method than [`Self::tap_block`]/[`Self::dig_block`] and friends
    /// since it doesn't look up the handler for you, coalesce results, etc. It simply
    /// sets up the right context and invokes the handler.
    pub fn run_inline_interaction<T: Copy, U: Default>(
        &self,
        coord: BlockCoordinate,
        initiator: &EventInitiator<'_>,
        handler: &blocks::InlineGenericHandler<T, U>,
        param: T,
    ) -> Result<U> {
        let game_state = self.game_state();
        let tick = game_state.tick();
        let (result, deferred_actions) =
            self.mutate_block_atomically(coord, |block, ext_data| {
                let mut ctx = InlineContext {
                    tick,
                    initiator: initiator.clone(),
                    location: coord,
                    block_types: self.block_type_manager(),
                    items: game_state.item_manager(),
                    deferred_actions: smallvec::SmallVec::new(),
                };
                let result = run_handler!(
                    || (handler)(&mut ctx, block, ext_data, param),
                    "block_inline",
                    initiator,
                )?;
                Ok((result, ctx.deferred_actions))
            })?;

        let ctx = HandlerContext {
            tick,
            initiator: initiator.clone(),
            game_state: self.game_state(),
            initiator_state: Default::default(),
        };
        for action in deferred_actions {
            run_handler!(|| action(&ctx), "block_inline_deferred", initiator)?;
        }

        Ok(result)
    }

    pub(crate) fn block_type_manager(&self) -> &BlockTypeManager {
        &self.block_type_manager
    }

    // Gets a chunk, loading it from database/generating it if it is not in memory
    #[tracing::instrument(level = "trace", name = "get_chunk", skip(self))]
    fn get_chunk(
        &self,
        coord: ChunkCoordinate,
        writeback_strategy: WritebackPermitStrategy,
        _token: &BlockingRegionToken,
    ) -> Result<MapChunkOuterGuard<'_, S, L>> {
        log_trace("get_chunk starting");
        let mut writeback_permit = match writeback_strategy {
            WritebackPermitStrategy::MayWrite => {
                let permit = Some(self.get_writeback_permit(shard_id(coord))?);
                log_trace("get_chunk acquired writeback permit");
                permit
            }
            WritebackPermitStrategy::ReadOnlyAccess => None,
        };
        let shard = shard_id(coord);
        let mut load_chunk_tries = 0;
        let result = loop {
            let read_guard = {
                let _span = span!("acquire game_map read lock");
                self.live_chunks[shard].lock_read()
            };
            log_trace("get_chunk acquired read lock");
            // All good. The chunk is loaded.
            if read_guard.chunks.contains_key(&coord) {
                log_trace("get_chunk chunk loaded");
                let chunk_guard = MapChunkOuterGuard {
                    read_guard,
                    coord,
                    writeback_permit,
                    force_writeback: false,
                };
                // We're under a lock preventing the cleanup thread from running, and getting
                // this wrong doesn't affect correctness (only performance)
                chunk_guard.last_accessed.update_now_relaxed();
                return Ok(chunk_guard);
            }

            load_chunk_tries += 1;
            drop(read_guard);
            log_trace("get_chunk read lock released");
            // The chunk is not loaded. Give up the lock, get a write lock, get an entry into the map, and then fill it
            // under a read lock
            // This can't be done with an upgradable lock due to a deadlock risk.

            {
                // In this block, we hold neither the read nor the write lock on the shard.
                // It is safe to block on other blockers, such as the writeback permit.
                if writeback_permit.is_none() {
                    let _span = span!("acquire writeback permit for a possible fill");
                    writeback_permit = Some(self.get_writeback_permit(shard_id(coord))?);
                    log_trace("get_chunk acquired writeback permit");
                }
            }

            let mch = MapChunkHolder::new_empty();
            let mut write_guard = {
                let _span = span!("acquire game_map write lock");
                self.live_chunks[shard].lock_write()
            };
            log_trace("get_chunk acquired write lock");
            if write_guard.chunks.contains_key(&coord) {
                // Someone raced with us. Try looping again.
                log_trace("get_chunk race detected");
                drop(write_guard);
                continue;
            }

            // We still hold the write lock. Insert, downgrade back to a read lock, and fill the chunk before returning.
            // Since we still hold the write lock, our check just above is still correct, and we can safely insert.
            write_guard.chunks.insert(coord, mch);
            write_guard
                .light_columns
                .entry((coord.x, coord.z))
                .or_insert_with(ChunkColumn::empty)
                .insert_empty(coord.y);

            // Now we downgrade the write lock.
            // If another thread races ahead of us and does the same lookup before we manage to fill the chunk,
            // they'll get an empty chunk holder and will wait for the condition variable to be signalled.
            // When that thread waits on the condition variable, it atomically releases the inner lock.
            let read_guard = S::RwLock::downgrade_writer(write_guard);
            log_trace("get_chunk downgraded write lock");
            // We had a write lock and downgraded it atomically. No other thread could have removed the entry.
            let chunk_holder = read_guard.chunks.get(&coord).unwrap();
            match self.load_uncached_or_generate_chunk(
                coord,
                chunk_holder.atomic_storage.clone(),
                ExtendedDataBehavior::Include,
            ) {
                Ok((chunk, force_writeback)) => {
                    log_trace("get_chunk chunk loaded, filling");
                    chunk_holder.fill(chunk, &read_guard.light_columns, self.block_type_manager());
                    log_trace("get_chunk chunk filled");
                    let outer_guard = MapChunkOuterGuard {
                        read_guard,
                        coord,
                        writeback_permit,
                        force_writeback,
                    };
                    break Ok(outer_guard);
                }
                Err(e) => {
                    chunk_holder.set_err(Error::msg(format!("Chunk load/generate failed: {e:?}")));
                    // Unfortunate duplication, anyhow::Error is not Clone
                    break Err(Error::msg(format!("Chunk load/generate failed: {e:?}")));
                }
            }
        };
        if load_chunk_tries > 1 {
            warn!("Took {load_chunk_tries} tries to load {coord:?}");
        }
        result
    }

    #[tracing::instrument(level = "trace", name = "try_get_chunk", skip(self))]
    fn try_get_chunk(
        &self,
        coord: ChunkCoordinate,
        want_permit: bool,
    ) -> Option<MapChunkOuterGuard<'_, S, L>> {
        let shard = shard_id(coord);
        let mut permit = None;
        if want_permit {
            match self.try_get_writeback_permit(shard) {
                Ok(Some(p)) => permit = Some(p),
                Ok(None) => return None,
                Err(e) => {
                    tracing::error!("Failed to get writeback permit: {:?}", e);
                    return None;
                }
            }
        }
        let guard = self.live_chunks[shard].lock_read();
        // We need this check - if the chunk isn't in memory, we cannot construct a MapChunkOuterGuard for it
        // (unwrapping will panic)
        //
        // As long as the guard lives, nobody can remove the entry from the map
        match guard.chunks.get(&coord) {
            None => return None,
            Some(holder) => {
                holder.last_accessed.update_now_relaxed();
            }
        }
        Some(MapChunkOuterGuard {
            read_guard: guard,
            coord,
            writeback_permit: permit,
            force_writeback: false,
        })
    }

    fn get_writeback_permit(&self, shard: usize) -> Result<mpsc::Permit<'_, WritebackReq>> {
        let _span = span!("get writeback permit");
        Ok(tokio::runtime::Handle::current().block_on(self.writeback_senders[shard].reserve())?)
    }

    fn try_get_writeback_permit(
        &self,
        shard: usize,
    ) -> Result<Option<mpsc::Permit<'_, WritebackReq>>> {
        match self.writeback_senders[shard].try_reserve() {
            Ok(permit) => Ok(Some(permit)),
            Err(mpsc::error::TrySendError::Full(_)) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    // Loads the chunk from the DB, or generates it if missing, REGARDLESS of whether the chunk
    // is in memory.
    // If the chunk is already in memory, this may cause data loss by reading a stale instance
    // from the DB/mapgen
    // Returns the chunk and a boolean - if true, the chunk was generated and should be written
    // back unconditionally.
    /// Side effect: writes to `storage`
    fn load_uncached_or_generate_chunk(
        &self,
        coord: ChunkCoordinate,
        storage: ChunkStorageBuffer,
        ext_data_behavior: ExtendedDataBehavior,
    ) -> Result<(MapChunk, bool)> {
        let data = self
            .database
            .get(&KeySpace::MapchunkData.make_key(&coord.as_bytes()))?;
        if let Some(data) = data {
            log_trace("db read done");
            return Ok((
                MapChunk::deserialize(
                    coord,
                    &data,
                    &self.game_state(),
                    storage,
                    ext_data_behavior,
                )?,
                false,
            ));
        }

        let mut chunk = MapChunk::new(coord, storage);
        chunk.dirty = true;
        {
            let _span = span!("mapgen running");

            run_handler!(
                || {
                    self.game_state().mapgen().fill_chunk(coord, &mut chunk);
                    Ok(())
                },
                "mapgen",
                &EventInitiator::Engine
            )?;

            log_trace("mapgen done");
        }
        Ok((chunk, true))
    }

    fn game_state(&self) -> Arc<GameState> {
        Weak::upgrade(&self.game_state).unwrap()
    }

    fn unload_chunk_locked(
        &self,
        lock: &mut S::WriteGuard<'_, MapShard<S, L>>,
        coord: ChunkCoordinate,
    ) -> Result<()> {
        let _span = span!("unload single chunk");
        let chunk = lock.chunks.remove(&coord);
        if let Some(chunk) = chunk {
            // The read/write type doesn't matter here. We already have a write lock on the mapshard.
            // If this is contended, something else has already gone terribly wrong.
            match chunk.chunk.into_inner() {
                HolderState::Empty => {
                    panic!("chunk unload got a chunk with an empty holder. This should not happen unless chunk loading crashed in a weird way - please file a bug");
                }
                HolderState::Err(e) => {
                    warn!("chunk unload trying to unload a chunk with an error: {e:?}");
                }
                HolderState::Ok(chunk) => {
                    if chunk.dirty {
                        self.database.put(
                            &KeySpace::MapchunkData.make_key(&coord.as_bytes()),
                            &chunk
                                .serialize(ChunkUsage::Server, &self.game_state())?
                                .encode_to_vec(),
                        )?;
                    }
                    let light_column = lock.light_columns.get_mut(&(coord.x, coord.z)).unwrap();
                    light_column.remove(coord.y);
                    if light_column.is_empty() {
                        lock.light_columns.remove(&(coord.x, coord.z));
                    }

                    // TODO(lighting) caller should recalc lighting from just above the chunk that was removed
                    // (this should be batched)
                }
            }
        }
        Ok(())
    }

    // Broadcasts when a block on the map changes
    fn broadcast_block_id_change(&self, update: BlockUpdate) {
        // The only error we expect is that there are no receivers. This is fine; we might
        // be running a timer for a block that's still loaded after all players log out
        let _ = self
            .block_update_sender
            .send(UpdateBroadcast::Block(update));
    }
    fn broadcast_bulk_chunk_update(&self, coord: ChunkCoordinate) {
        // The only error we expect is that there are no receivers. This is fine; we might
        // be running a timer for a block that's still loaded after all players log out
        let _ = self.block_update_sender.send(UpdateBroadcast::Chunk(coord));
    }
    /// Enqueues this chunk to be written back to the database.
    fn enqueue_writeback(&self, chunk: MapChunkOuterGuard<'_, S, L>) -> Result<()> {
        if self.shutdown.is_cancelled() {
            return Err(Error::msg("Writeback thread was shut down"));
        }
        plot!(
            "writeback queue capacity",
            self.writeback_senders[shard_id(chunk.coord)].capacity() as f64
        );
        chunk.write_back_inner();
        Ok(())
    }

    /// Create a receiver that is notified of changes to all block IDs (including variant changes).
    /// This receiver will not obtain messages for changes to extended data.
    pub(crate) fn subscribe(&self) -> broadcast::Receiver<UpdateBroadcast> {
        self.block_update_sender.subscribe()
    }

    /// Get a chunk from the map and return its client proto if either load_if_missing is true, or
    /// the chunk is already cached in memory. If this loads a chunk, the chunk will stay in memory.
    ///
    /// This is only made visible for benchmarking, and otherwise isn't useful or stable for most use-cases.
    ///
    /// mark_action is called with the chunk already loaded, before its lock is taken. It should
    /// still be fast, as it holds the read lock on the map shard.
    #[doc(hidden)]
    pub fn serialize_for_client(
        &self,
        coord: ChunkCoordinate,
        load_if_missing: bool,
        mark_action: impl FnOnce(),
    ) -> Result<Option<mapchunk_proto::StoredChunk>> {
        // todo: take a token and fix up call sites
        crate::block_in_place(|token| {
            if load_if_missing {
                let chunk_guard =
                    self.get_chunk(coord, WritebackPermitStrategy::ReadOnlyAccess, token)?;
                (mark_action)();
                let chunk = chunk_guard.wait_and_get_for_read(token)?;
                log_trace("chunk loaded, serializing");
                Ok(Some(
                    chunk.serialize(ChunkUsage::Client, &self.game_state())?,
                ))
            } else {
                let chunk_guard = self.try_get_chunk(coord, false);
                if let Some(chunk) = chunk_guard {
                    (mark_action)();

                    log_trace("wait_and_get_for_read");
                    let chunk = chunk.wait_and_get_for_read(token)?;
                    log_trace("chunk loaded, serializing");
                    Ok(Some(
                        chunk.serialize(ChunkUsage::Client, &self.game_state())?,
                    ))
                } else {
                    Ok(None)
                }
            }
        })
    }

    #[doc(hidden)]
    pub fn benchmark_serialize_for_server(
        &self,
        coord: ChunkCoordinate,
    ) -> Result<Option<mapchunk_proto::StoredChunk>> {
        crate::block_in_place(|token| {
            let chunk = self.get_chunk(coord, WritebackPermitStrategy::ReadOnlyAccess, token)?;
            let chunk = chunk.wait_and_get_for_read(token)?;
            Ok(Some(
                chunk.serialize(ChunkUsage::Server, &self.game_state())?,
            ))
        })
    }

    pub(crate) async fn do_shutdown(&self) -> Result<()> {
        self.fast_shutdown_check.store(true, Ordering::Relaxed);
        tracing::info!("Shutting down game map");
        let timers = self.timer_controller.lock().take();
        match timers {
            Some(timers) => {
                match tokio::time::timeout(Duration::from_secs(10), timers.shutdown()).await {
                    Ok(Ok(())) => {
                        tracing::info!("Shut down timer controller");
                    }
                    Ok(Err(e)) => {
                        tracing::error!("Error shutting down timer controller: {e:?}");
                    }
                    Err(_) => {
                        tracing::error!("Timed out waiting for timer controller to shut down");
                    }
                }
            }
            None => {
                tracing::warn!("Tried to shutdown timer controller but it was never brought up");
            }
        }
        self.early_shutdown.cancel();
        let await_task = async {
            let prefetch_handle = self
                .prefetch_dispatch_task
                .lock()
                .take()
                .context("Missing prefetcher task handle")?;
            prefetch_handle.await??;
            Ok::<_, Error>(())
        };
        match tokio::time::timeout(Duration::from_secs(10), await_task).await {
            Ok(Ok(())) => {
                tracing::info!("Shut down prefetchers");
            }
            Ok(Err(e)) => {
                tracing::error!("Error shutting down prefetchers: {e:?}");
            }
            Err(_) => {
                tracing::error!("Timed out waiting for prfetchers to shut down");
            }
        }

        // We need to stop the timers before we stop the writeback threads, since the timers might
        // try to write to the map, which requires a writeback thread to actually write back.
        self.shutdown.cancel();
        let await_task = async {
            for i in 0..NUM_CHUNK_SHARDS {
                let writeback_handle = self.writeback_handles[i].lock().take();
                writeback_handle
                    .context("Missing writeback task handle")?
                    .await??;

                let cleanup_handle = self.cleanup_handles[i].lock().take();
                cleanup_handle
                    .context("Missing cleanup task handle")?
                    .await??;
            }
            Ok::<_, Error>(())
        };
        match tokio::time::timeout(Duration::from_secs(10), await_task).await {
            Ok(Ok(())) => {
                tracing::info!("Shut down async map workers");
            }
            Ok(Err(e)) => {
                tracing::error!("Error shutting down async map workers: {e:?}");
            }
            Err(_) => {
                tracing::error!("Timed out waiting for async map workers to shut down");
            }
        }
        self.purge_and_flush()?;

        Ok(())
    }

    /// Flushes the database. This is *very* costly, effectively locking all shards and unloading
    /// all chunks. Player coroutine chunk trackers may take a substantial amount of time to recover
    /// as well.
    ///
    /// It should *only* be used in tests and at the end of shutdown; if you need better durability
    /// semantics, please file a feature request instead of using this function.
    pub fn purge_and_flush(&self) -> Result<()> {
        let mut first_error = None;
        let mut total_errors = 0;
        for shard in 0..NUM_CHUNK_SHARDS {
            let mut lock = self.live_chunks[shard].lock_write();
            let coords: Vec<_> = lock.chunks.keys().copied().collect();
            info!(
                "ServerGameMap shard {} being flushed: Writing back {} chunks",
                shard,
                coords.len()
            );
            for coord in coords {
                match self.unload_chunk_locked(&mut lock, coord) {
                    Ok(_) => { /* pass */ }
                    Err(e) => {
                        log::error!("Writeback error for {:?}: {:?}", coord, e);
                        if first_error.is_none() {
                            first_error = Some(e);
                        }
                        total_errors += 1;
                    }
                }
            }
        }
        match self.database.flush() {
            Ok(_) => { /* pass */ }
            Err(e) => {
                log::error!("Flushing DB failed: {:?}", e);
                if first_error.is_none() {
                    first_error = Some(e);
                }
                total_errors += 1;
            }
        }
        if let Some(e) = first_error {
            if total_errors == 1 {
                return Err(e);
            } else {
                return Err(anyhow::anyhow!(
                    "{} errors occurred during map flush, first error: {:?}",
                    total_errors,
                    e
                ));
            }
        }
        Ok(())
    }

    /// Rudimentary backpressure/flow control.
    pub(crate) fn in_pushback(&self) -> bool {
        self.writeback_senders
            .iter()
            .map(mpsc::Sender::capacity)
            .max()
            .unwrap()
            < (WRITEBACK_QUEUE_SIZE / 2)
    }

    pub(crate) fn debug_shard_sizes(&self) -> [usize; NUM_CHUNK_SHARDS] {
        let mut result = [0; NUM_CHUNK_SHARDS];
        for i in 0..NUM_CHUNK_SHARDS {
            result[i] = self.live_chunks[i].lock_read().chunks.len();
        }
        result
    }
    pub(crate) fn debug_writeback_pressures(&self) -> [usize; NUM_CHUNK_SHARDS] {
        let mut result = [0; NUM_CHUNK_SHARDS];
        for i in 0..NUM_CHUNK_SHARDS {
            result[i] = WRITEBACK_QUEUE_SIZE - self.writeback_senders[i].capacity()
        }
        result
    }

    /// A racy, hacky updater that rebuilds a chunk in-place, while misusing existing APIs for
    /// ensuring that clients see the update.
    ///
    /// This should only be used for mapgen development; if you need a productionized way of
    /// regenerating a chunk from scratch, please file a feature request.
    pub fn debug_only_regenerate_chunk(&self, coord: ChunkCoordinate) -> Result<()> {
        let mut detached_chunk = MapChunk {
            coord,
            block_ids: Arc::new(CachelineAligned(
                [const { AtomicU32::new(0) }; STORAGE_BUFFER_SIZE],
            )),
            extended_data: Box::new(Default::default()),
            dirty: false,
        };
        self.game_state
            .upgrade()
            .context("Missing gamestate")?
            .mapgen
            .fill_chunk(coord, &mut detached_chunk);

        self.bulk_write_chunk(coord, |dst| {
            // We're bypassing the packed index stuff here because we're iterating over the raw
            // storage array. The padding will get reset but that's OK.
            for (dst_el, src_el) in dst.block_ids.iter().zip(detached_chunk.block_ids.iter()) {
                dst_el.store(src_el.load(Ordering::Relaxed), Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn maybe_client_ext_data(
        &self,
        coord: BlockCoordinate,
        id: BlockId,
        ext_data: Option<&ExtendedData>,
    ) -> Result<Option<ClientExtendedData>> {
        if let Some(ext_data) = ext_data {
            if self.block_type_manager().has_client_side_extended_data(id) {
                serialize_single_client_extended_data(
                    coord,
                    ext_data,
                    self.game_state().block_types(),
                    id,
                )
            } else {
                Ok(None)
            }
        } else {
            Ok(None)
        }
    }

    /// Returns a clone of the block ids for a chunk, waiting for the chunk to be loaded.
    /// Only available on singleplayer; only useful on singleplayer. Behavior is undefined if
    /// any writes to the non-edge blocks are done through the returned atomic buffer (no memory
    /// safety violation will occur, but the changes may not be applied, may be applied inconsistently, etc)
    ///
    /// For sure, writeback and change notification will not reliably trigger for writes through this buffer;
    /// the downstream effects of misusing it for writes are not specified and could change with versions,
    /// timing, luck, etc.
    ///
    /// The client is free to write to the edge blocks; the server doesn't care about them; they're essentially
    /// the client's private scratchpad.
    #[cfg(feature = "singleplayer-shared-buffers")]
    pub fn singleplayer_buffer(&self, coord: ChunkCoordinate) -> Result<SharedPaddedChunkBuffer> {
        crate::block_in_place(|tok| {
            let chunk = self.get_chunk(coord, WritebackPermitStrategy::ReadOnlyAccess, tok)?;
            let inner = chunk.wait_and_get_for_read(tok)?;
            Ok(inner.block_ids.clone())
        })
    }

    fn eval_rotation_forward(dx: i32, dz: i32, rotation: u8) -> (i32, i32) {
        match rotation % 4 {
            0 => (dx, dz),
            1 => (dz, -dx),
            2 => (-dx, -dz),
            3 => (-dz, dx),
            _ => unreachable!("rotation % 4 should always be in [0, 3]"),
        }
    }

    pub fn apply_template(
        &self,
        template: &InMemTemplate,
        origin: BlockCoordinate,
        rotation: u8,
        initiator: &EventInitiator,
    ) -> Result<()> {
        use itertools::Itertools;
        let (sx, sz, sy) = template.size();
        let (sx, sz) = Self::eval_rotation_forward(sx, sz, rotation);
        if origin.try_delta(sx, sy, sz).is_none() {
            bail!("Template is out of bounds (after considering rotation)");
        }
        let mut fixups_needed = Vec::new();
        let mut chunks_to_broadcast = FxHashSet::default();

        let mut writes = Vec::new();

        for x in 0..template.size().0 {
            for z in 0..template.size().2 {
                for y in 0..template.size().1 {
                    let (dx, dz) = Self::eval_rotation_forward(x, z, rotation);
                    let coord = origin
                        .try_delta(dx, y, dz)
                        .expect("Bounds check should not allow this to fail");
                    let mut block_id = template.block_at(x, y, z);
                    if block_id == templates::MASK {
                        continue;
                    }

                    if self.block_type_manager().has_fixup_handler(block_id) {
                        fixups_needed.push(coord);
                    }

                    if self.block_type_manager().low_bits_are_rotation(block_id) {
                        // preserve all but the lowest two bits of the block ID and its variant
                        // Ensure that the rotation does not overflow out of its 2 bits
                        let old_rotation = block_id.0 & 0b11;
                        block_id = BlockId(
                            (block_id.0 & !0b11) | ((old_rotation + rotation as u32) & 0b11),
                        );
                    }

                    let ext_data = template.ext_data_at(x, y, z);
                    // TODO: consider doing this on a chunk-batched basis. This currently uses
                    // the public set_block which is a point write, and broadcasts each write.
                    //
                    // An ideal solution here would produce a batch write that other game content
                    // can use (although perhaps apply_template *is* the batch-write primitive that
                    // we really need)
                    writes.push((coord, block_id, ext_data.cloned()));
                }
            }
        }
        writes.sort_unstable_by_key(|(coord, _, _)| {
            let c = coord.chunk();
            (c.x, c.z, c.y)
        });

        for (chunk_coord, group) in writes
            .into_iter()
            .chunk_by(|(coord, _, _)| coord.chunk())
            .into_iter()
        {
            self.bulk_write_chunk(chunk_coord, |dst| {
                for (coord, block_id, ext_data) in group {
                    let local = coord.offset();
                    dst.set_block(local, block_id, ext_data);
                    chunks_to_broadcast.insert(chunk_coord);
                }
                Ok(())
            })?;
        }

        self.batch_fixups(
            fixups_needed,
            FixupReason::TemplateApplied,
            initiator,
            InitiatorState::default(),
        );

        Ok(())
    }

    fn batch_fixups(
        &self,
        coords: Vec<BlockCoordinate>,
        reason: FixupReason,
        initiator: &EventInitiator,
        initiator_state: InitiatorState,
    ) {
        // TODO: actually batch the fixups.
        // For now, we just iterate over the coords and run the fixup handler for each one,
        // doing individual locking interactions and broadcasting each one.
        for coord in coords {
            if let Err(e) = self.run_block_interaction(
                coord,
                initiator,
                initiator_state,
                reason,
                |bt| bt.fixup_handler_inline.as_deref(),
                |bt| bt.fixup_handler_full.as_deref(),
            ) {
                tracing::error!("Error running fixup handler for coord {:?}: {e:?}", coord);
            }
        }
    }

    /// Creates a read-only cursor for efficiently traversing the game map block by block. See the
    /// caveats on [BackgroundCursor] before using.
    pub fn new_cursor(&self) -> BackgroundCursor {
        // TODO: this feels kind of ugly - why are we going through the game map?
        BackgroundCursor::new(self.game_state().game_map_clone())
    }
}

impl<S: SyncBackend> ServerGameMap<S> {
    /// Registers a timer to run on the map with the specified settings.
    pub fn register_timer(
        &self,
        name: String,
        settings: timers::TimerSettings,
        callback: timers::TimerCallback,
    ) -> Result<()> {
        let mut guard = self.timer_controller.lock();
        guard
            .as_mut()
            .unwrap()
            .spawn_timer(self.game_state().clone(), name, settings, callback)
    }
}

impl<S: SyncBackend, L: SyncBackend> Drop for ServerGameMap<S, L> {
    fn drop(&mut self) {
        if let Err(e) = self.purge_and_flush() {
            tracing::error!("Error flushing game map during shutdown: {e:?}");
        }
        tracing::info!("ServerGameMap shut down");
    }
}

#[enumflags2::bitflags]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Invalidations {
    /// The chunk must be written back
    ChunkWriteback,
    /// Lighting was updated (in the sense of permitting sunlight, not locally emitted light)
    Sunlight,
    /// Client will need to be given new ext data
    ClientExtendedData,
}

pub trait CasPredicate<T, U> {
    fn matches(self, block: BlockId, ext: Option<&ExtendedData>) -> Result<CasVerdict<T, U>>;
}

impl<T: FnOnce(BlockId) -> bool> CasPredicate<(), ()> for T {
    fn matches(self, block: BlockId, _ext: Option<&ExtendedData>) -> Result<CasVerdict<(), ()>> {
        if (self)(block) {
            Ok(CasVerdict::Match(()))
        } else {
            Ok(CasVerdict::Mismatch(()))
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IgnoringVariant(pub BlockId);
impl CasPredicate<(), ()> for IgnoringVariant {
    fn matches(self, block: BlockId, _ext: Option<&ExtendedData>) -> Result<CasVerdict<(), ()>> {
        if self.0.equals_ignore_variant(block) {
            Ok(CasVerdict::Match(()))
        } else {
            Ok(CasVerdict::Mismatch(()))
        }
    }
}

impl CasPredicate<(), ()> for BlockId {
    fn matches(self, block: BlockId, _ext: Option<&ExtendedData>) -> Result<CasVerdict<(), ()>> {
        if self == block {
            Ok(CasVerdict::Match(()))
        } else {
            Ok(CasVerdict::Mismatch(()))
        }
    }
}

/// For functions that perform block mutations, whether the function
/// will broadcast the changes itself, or if the caller will broadcast
/// a coalesced update later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BroadcastMode {
    /// The function will broadcast the changes itself. Always safe, but
    /// potentially inefficient if many blocks are changed.
    DoBroadcast,
    /// The function will not broadcast the changes, and the caller
    /// promises to broadcast a coalesced update later. If the caller
    /// fails to do so, clients will be in a confused state.
    NoBroadcastIPromiseToBroadcastMyself,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WritebackPermitStrategy {
    /// Always get a writeback permit; we may need to write back a change to
    /// the chunk.
    MayWrite,
    /// We will only read the chunk data, not write it. A writeback permit will only be
    /// acquired if needed for map generation.
    ReadOnlyAccess,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExtendedDataBehavior {
    /// Do include extended data when loading/fetching/deserializing.
    Include,
    /// Do not necessarily include extended data when loading/fetching/deserializing
    /// Note that this is an optimization hint, and some code paths may end up including it.
    Skip,
}

enum WritebackReq {
    Chunk(ChunkCoordinate),
    Flush,
}

// TODO expose as flags or configs
pub(crate) const CACHE_CLEAN_MIN_AGE: Duration = Duration::from_secs(10);
const CACHE_CLEAN_INTERVAL: Duration = Duration::from_secs(3);
// TODO: Consider removing this functionality
const CACHE_CLEANUP_KEEP_N_RECENTLY_USED: usize = 0;
const CACHE_CLEANUP_RELOCK_EVERY_N: usize = 32;

struct MapCacheCleanup<S: SyncBackend, L: SyncBackend> {
    map: Arc<ServerGameMap<S, L>>,
    cancellation: CancellationToken,
    shard_id: usize,
}
impl<S: SyncBackend, L: SyncBackend> MapCacheCleanup<S, L> {
    async fn run_loop(&mut self) -> Result<()> {
        let mut interval = tokio::time::interval(CACHE_CLEAN_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        while !self.cancellation.is_cancelled() {
            tokio::select! {
                _ = interval.tick() => {
                    crate::block_in_place(|token| self.do_cleanup(token))?;
                }
                _ = self.cancellation.cancelled() => {
                    info!("Map cache cleanup thread shutting down for shard ID {}", self.shard_id);
                    break;
                }
            }
        }
        Ok(())
    }
    fn do_cleanup(&self, _token: &BlockingRegionToken) -> Result<()> {
        let _span = span!("map cache cleanup");
        loop {
            let _span = span!("map cache cleanup iteration");
            let now = Instant::now();
            let mut lock = {
                let _span = span!("game_map cleanup write lock");
                self.map.live_chunks[self.shard_id].lock_write()
            };
            if lock.chunks.len() <= CACHE_CLEANUP_KEEP_N_RECENTLY_USED {
                return Ok(());
            }
            let mut entries: Vec<_> = lock
                .chunks
                .iter()
                .map(|(k, v)| (v.last_accessed.get_acquire(), *k))
                .filter(|&entry| (now - entry.0) >= CACHE_CLEAN_MIN_AGE)
                .collect();
            entries.sort_unstable_by_key(|entry| entry.0);
            entries.reverse();
            let num_entries = entries.len();
            for entry in entries
                .into_iter()
                .skip(CACHE_CLEANUP_KEEP_N_RECENTLY_USED)
                .take(CACHE_CLEANUP_RELOCK_EVERY_N)
            {
                assert_eq!(self.shard_id, shard_id(entry.1));
                self.map.unload_chunk_locked(&mut lock, entry.1)?;
            }
            if num_entries > (CACHE_CLEANUP_RELOCK_EVERY_N + CACHE_CLEANUP_KEEP_N_RECENTLY_USED) {
                continue;
            } else {
                return Ok(());
            }
        }
    }
}

// TODO expose as flags or configs
const BROADCAST_CHANNEL_SIZE: usize = 8192;
const WRITEBACK_QUEUE_SIZE: usize = 256;
const WRITEBACK_COALESCE_TIME: Duration = Duration::from_secs(3);
const WRITEBACK_COALESCE_MAX_SIZE: usize = 256;

struct GameMapWriteback<S: SyncBackend, L: SyncBackend> {
    map: Arc<ServerGameMap<S, L>>,
    receiver: mpsc::Receiver<WritebackReq>,
    cancellation: CancellationToken,
    shard_id: usize,
}
impl<S: SyncBackend, L: SyncBackend> GameMapWriteback<S, L> {
    async fn run_loop(&mut self) -> Result<()> {
        while !self.cancellation.is_cancelled() {
            let writebacks = self.gather().await.unwrap();

            if writebacks.len() >= (WRITEBACK_COALESCE_MAX_SIZE) * 4 {
                warn!("Writeback backlog of {} chunks is unusually high; is the writeback thread falling behind?", writebacks.len());
            }
            crate::block_in_place(|token| self.do_writebacks(writebacks, token))?;
        }

        info!("Map writeback exiting for shard ID {}", self.shard_id);
        Ok(())
    }

    fn do_writebacks(
        &self,
        writebacks: Vec<ChunkCoordinate>,
        token: &BlockingRegionToken,
    ) -> Result<()> {
        let _span = span!("game_map do_writebacks");
        tracing::trace!("Writing back {} chunks", writebacks.len());
        let lock = {
            let _span = span!("acquire game_map read lock for writeback");
            // This lock needs to barge ahead of writers to avoid starvation.
            // If writeback is overloaded, writers may as well wait a bit.
            self.map.live_chunks[self.shard_id].read_recursive()
        };
        for coord in writebacks {
            assert_eq!(self.shard_id, shard_id(coord));
            match lock.chunks.get(&coord) {
                Some(chunk_holder) => {
                    if let Some(mut chunk) = chunk_holder.try_get_write(token)? {
                        // Performance: if writeback contends with reads (very unlikely), consider
                        // making dirty a suitably-ordered atomic
                        if chunk.dirty {
                            self.map.database.put(
                                &KeySpace::MapchunkData.make_key(&coord.as_bytes()),
                                &chunk
                                    .serialize(ChunkUsage::Server, &self.map.game_state())?
                                    .encode_to_vec(),
                            )?;
                        }
                        chunk.dirty = false;
                    } else {
                        warn!(
                            "Writeback thread got chunk {:?} but it wasn't loaded yet",
                            coord
                        );
                    }
                }
                None => {
                    // warn!(
                    //     "Writeback thread got chunk {:?} but it wasn't in memory",
                    //     coord
                    // );
                }
            }
        }
        Ok(())
    }

    async fn gather(&mut self) -> Option<Vec<ChunkCoordinate>> {
        let mut entries = Vec::new();
        let should_coalesce = tokio::select! {
            x = self.receiver.recv() => {
                match x {
                    Some(WritebackReq::Chunk(x)) => {
                        entries.push(x);
                        true
                    }
                    Some(WritebackReq::Flush) => {
                        // We're asked to flush but we're already caught up
                        return Some(vec![]);
                    }
                    None => return None,
                }
            },
            _ = self.cancellation.cancelled() => {
                log::info!("Map writeback detected cancellation while gathering");
                false
            }
        };
        if should_coalesce {
            let mut count = 1;
            let start = Instant::now();
            let deadline = start + WRITEBACK_COALESCE_TIME;
            while count < WRITEBACK_COALESCE_MAX_SIZE {
                tokio::select! {
                    _ = tokio::time::sleep_until(deadline.into()) => {
                        break;
                    }
                    _ = self.cancellation.cancelled() => {
                        break;
                    }
                    chunk = self.receiver.recv() => {
                        match chunk {
                            Some(WritebackReq::Chunk(chunk)) => {
                                count += 1;
                                entries.push(chunk);
                            }
                            Some(WritebackReq::Flush) => {
                                // Asked to flush. Stop coalescing and return now.
                                break;
                            }
                            None => {
                                // Other end is gone; we'll deal with that after writing back
                                break;
                            }
                        }

                    }
                }
            }
        }
        // Catch up anything already queued up after coalescing (but don't wait for more requests to arrive)
        loop {
            let maybe_chunk = self.receiver.try_recv();
            match maybe_chunk {
                Ok(WritebackReq::Chunk(x)) => entries.push(x),
                Ok(WritebackReq::Flush) => {
                    // pass, we're flushing right now
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    warn!("unexpected disconnected writeback queue receiver");
                    break;
                }
            }
        }
        entries.reverse();
        let entries_len = entries.len();
        let mut dedup = Vec::new();
        let mut seen = HashSet::new();
        for entry in entries {
            if seen.insert(entry) {
                dedup.push(entry)
            }
        }
        dedup.reverse();
        plot!("writeback_coalesce_items", entries_len as f64);
        plot!(
            "writeback_dedup_ratio",
            dedup.len() as f64 / entries_len as f64
        );
        Some(dedup)
    }
}
impl<S: SyncBackend, L: SyncBackend> Drop for GameMapWriteback<S, L> {
    fn drop(&mut self) {
        self.cancellation.cancel()
    }
}

struct PrefetchTaskList {
    items: Vec<ChunkCoordinate>,
    generation: usize,
}

struct PrefetcherSlot {
    /// Shared access to the work item list that the handle's owner wants
    /// to prefetch. If None, the handle has been dropped.
    items: Arc<ArcSwapOption<PrefetchTaskList>>,
    item_idx: usize,
    generation: usize,
}

enum PrefetchTask {
    SlotGone,
    NoItem,
    Item(ChunkCoordinate),
}
impl PrefetcherSlot {
    fn next_item(&mut self) -> PrefetchTask {
        match self.items.load().deref() {
            Some(items) => {
                if items.generation != self.generation {
                    self.generation = items.generation;
                    self.item_idx = 0;
                }
                if self.item_idx < items.items.len() {
                    let item = items.items[self.item_idx];
                    self.item_idx += 1;
                    PrefetchTask::Item(item)
                } else {
                    PrefetchTask::NoItem
                }
            }
            None => PrefetchTask::SlotGone,
        }
    }
}

pub(crate) struct PrefetcherHandle {
    items: Arc<ArcSwapOption<PrefetchTaskList>>,
    generation: usize,
}
impl Drop for PrefetcherHandle {
    fn drop(&mut self) {
        self.items.store(None);
    }
}
impl PrefetcherHandle {
    fn publish_task_list(&mut self, work_items: Vec<ChunkCoordinate>) {
        self.generation = self.generation + 1;
        self.items.store(Some(Arc::new(PrefetchTaskList {
            items: work_items,
            generation: self.generation,
        })));
    }
}

async fn run_prefetch_dispatch<S: SyncBackend, L: SyncBackend>(
    mut slot_receiver: mpsc::Receiver<Option<PrefetcherSlot>>,
    map: Arc<ServerGameMap<S, L>>,
    concurrency: usize,
    cancellation: CancellationToken,
) {
    let mut already_present: usize = 0;
    let mut prefetched: usize = 0;
    let sem = Arc::new(tokio::sync::Semaphore::new(concurrency));
    let mut slots: Vec<PrefetcherSlot> = vec![];
    let mut rx_buffer = vec![];
    'loopAndBlock: while !cancellation.is_cancelled() {
        tokio::select! {

            count = slot_receiver.recv_many(&mut rx_buffer, 4) => {
                if count == 0 {
                    tracing::warn!("Prefetcher control channel closed unexpected");
                    break 'loopAndBlock;
                }
                for message in rx_buffer.drain(..) {
                match message {
                    Some(slot) => {
                        tracing::info!("Adding a prefetch slot");
                        slots.push(slot);
                    },
                    None => {
                        // Do nothing, we're just being notified to wake up
                    },
                }}
            },
            _ = cancellation.cancelled() => {
                break 'loopAndBlock;
            }
        }

        if slots.is_empty() {
            continue 'loopAndBlock;
        }
        tracing::info!("starting prefetcher work loop");
        let mut current_slot: usize = 0;
        'busyLoop: while !cancellation.is_cancelled() {
            let mut break_once_out_of_slots = true;

            match slots[current_slot].next_item() {
                PrefetchTask::SlotGone => {
                    tracing::info!("Removing current prefetch slot");
                    slots.swap_remove(current_slot);
                }
                PrefetchTask::NoItem => {
                    // Nothing in this slot, leave break_once_out_of_slots alone
                }
                PrefetchTask::Item(coord) => {
                    if map.try_get_chunk(coord, false).is_some() {
                        already_present += 1;
                        continue;
                    } else {
                        prefetched += 1;
                    }
                    let permit = sem.clone().acquire_owned().await.unwrap();
                    let map_clone = map.clone();
                    break_once_out_of_slots = false;
                    crate::block_in_place(|token| {
                        match map_clone.get_chunk(
                            coord,
                            WritebackPermitStrategy::ReadOnlyAccess,
                            token,
                        ) {
                            Ok(chunk) => {
                                drop(chunk);
                            }
                            Err(e) => {
                                tracing::error!("Failed to prefetch chunk {:?}: {:?}", coord, e);
                            }
                        }
                        drop(permit);
                    });
                }
            };

            let next_slot: usize = current_slot.wrapping_add(1);
            current_slot = if next_slot >= slots.len() {
                match slot_receiver.try_recv() {
                    Ok(Some(slot)) => {
                        tracing::info!("Adding a prefetch slot and restarting busy loop");
                        slots.push(slot);
                        current_slot = 0;
                        continue 'busyLoop;
                    }
                    Ok(None) => {
                        tracing::info!("Awoken at the end, restarting busy loop. So far: {} already present, {} prefetched",
                            already_present,
                            prefetched);
                        // Do nothing, we're just being notified to wake up
                        current_slot = 0;
                        continue 'busyLoop;
                    }
                    Err(TryRecvError::Disconnected) => {
                        tracing::warn!("Prefetcher dispatcher sender disconnected; exiting");
                        return;
                    }
                    Err(TryRecvError::Empty) => {
                        // do nothing
                    }
                }
                if break_once_out_of_slots {
                    tracing::info!(
                        "Prefetcher going idle. So far: {} already present, {} prefetched",
                        already_present,
                        prefetched
                    );
                    break 'busyLoop;
                }
                // check for new slots
                match slot_receiver.try_recv() {
                    Ok(Some(s)) => {
                        slots.push(s);
                    }
                    Ok(None) => continue,
                    Err(TryRecvError::Disconnected) => {
                        tracing::warn!("Prefetcher dispatcher sender disconnected; exiting");
                        return;
                    }
                    Err(TryRecvError::Empty) => {
                        // Nothing received? Nothing of note.
                    }
                }
                0
            } else {
                next_slot
            };
        }
    }

    tracing::info!("Prefetcher dispatcher exiting");
    // Wait for all pending tasks to exit. We're the only
    // process that acquires permits, so this essentially
    // just waits for all permits to be released back to us.
    let _ = sem.acquire_many(concurrency as u32).await.unwrap();
    tracing::info!("All prefetch tasks complete");
}

/// A read-only efficient tool for reading block after block in a traversal or exploration-like pattern with a small private cache - see caveats below.
///
/// Goals:
/// * Minimal blocking of the main game map
/// * Focus: to be used for read-only accesses, that may explore or traverse the map, block by block. Eventually,
///     intended for both latency-sensitive
/// * Multiple can be held, if multiple independent or inter-dependent traversals are hitting disjoint chunks (a single one might thrash its small working-set cache)
/// * Intended for map-bound or nearly map-bound processing - the ideal pattern is get_block, small compute to decide next block, get_block, small compute, get_block, ...
/// * On miss on the main cache, the chunk will only be stored in the private local cache, and will not incur the cost of main cache writeback/cleanup or game map timers.
///
/// Caveats:
/// * Consistency: The cursor may take a snapshot of a chunk and store it - the cursor should not be stored for a long
///     time, as this cached snapshot will become stale. However, this is also not guaranteed - the implementation is free to make the snapshot
///     reflect concurrent updates to the main map. The current implementation clones initially an Arc of the atomic chunk data storage, but does not
///     guarantee whether the main map is still using that same Arc at any point after cloning (e.g. the chunk could be unloaded and then re-inserted,
///     in which case the Arc will be different)
/// * Resources: holding onto a background cursor for longer than necessary can leak on the order of hundreds of KiB of memory while it is live.
///     Also, holding or leaking a cursor can prevent graceful shutdown.
/// * Stability: The API is subject to change.
/// * Extended data: The API is most optimal with a workload that loads few or no extended data. (this is TBD based on use-cases,
///     and could potentially become configurable).
/// * Correctness: cold load preprocessors are not run on chunks that are first loaded through this mechanism.
/// * Correctness: mapgen result is not written back; if the result of traversal (e.g. a route or graph) is persisted somewhere,
///     it might become inconsistent if the mapgen is updated.
pub struct BackgroundCursor {
    map: Arc<ServerGameMap>,
    // Precondition: if this is populated, then the atomics are valid for relaxed read, either because the fast path ready flag was verified and observed,
    // or because we privately loaded the chunk into our own allocation, without any conflicting writers, and without a window where an incompletely loaded
    // atomic array was exposed.
    private_working_set: CursorLru,
}
impl BackgroundCursor {
    fn new(map: Arc<ServerGameMap>) -> Self {
        BackgroundCursor {
            map,
            private_working_set: CursorLru::default(),
        }
    }

    pub fn get_block(&mut self, coord: BlockCoordinate) -> Result<BlockId> {
        let chunk_coord = coord.chunk();
        let offset = coord.offset();
        if self.map.fast_shutdown_check.load(Ordering::Relaxed) {
            // Advisory: help holders of a background cursor exit sooner.
            return Err(anyhow::anyhow!("Game map is shutting down"));
        }
        if let Some(data) = self.private_working_set.get(chunk_coord) {
            // Relaxed reads: see precondition on self.private_working_set
            return Ok(BlockId(
                data[offset.to_storage_offset()].load(Ordering::Relaxed),
            ));
        }
        let real_chunk_outer = self.map.try_get_chunk(chunk_coord, false);
        if let Some(real_chunk) = real_chunk_outer {
            let holder = real_chunk.deref();
            if holder.fast_path_read_ready.load(Ordering::Acquire) {
                // The storage array is valid, and we can grab a clone of it.
                let data = Arc::clone(&holder.atomic_storage);
                let block_id = BlockId(data[offset.to_storage_offset()].load(Ordering::Relaxed));
                self.private_working_set.put(chunk_coord, data);
                return Ok(block_id);
            } else {
                // There's an outer guard so _someone_ is loading it. Wait for them to finish, then read and clone.
                return crate::block_in_place(|token| {
                    let inner = holder.wait_and_get_for_read(token)?;
                    let block_id = BlockId(
                        inner.block_ids[offset.to_storage_offset()].load(Ordering::Relaxed),
                    );
                    self.private_working_set
                        .put(chunk_coord, Arc::clone(&inner.block_ids));
                    Ok(block_id)
                });
            }
        }
        // We have to load the chunk ourselves. Use the lower-level load_uncached_or_generate_chunk
        // since we don't want to fill the main cache.
        let (chunk, _was_generated) = self.map.load_uncached_or_generate_chunk(
            chunk_coord,
            bytemuck::allocation::zeroed_arc(),
            ExtendedDataBehavior::Skip,
        )?;
        // Precondition still holds - we were the thread that did the load, and we finished running
        // the load/generate function.
        let block_id = BlockId(chunk.block_ids[offset.to_storage_offset()].load(Ordering::Relaxed));
        self.private_working_set.put(chunk_coord, chunk.block_ids);
        Ok(block_id)
    }
}

#[derive(Default)]
struct CursorLru {
    // LRU queue of cursor snapshots - most recent at index 0
    entries: [Option<(ChunkCoordinate, ChunkStorageBuffer)>; 2],
}

impl CursorLru {
    fn get(
        &self,
        coord: ChunkCoordinate,
    ) -> Option<&CachelineAligned<[AtomicU32; STORAGE_BUFFER_SIZE]>> {
        for entry in self.entries.iter() {
            if let Some((chunk_coord, data)) = entry {
                if *chunk_coord == coord {
                    return Some(data.as_ref());
                }
            }
        }
        None
    }

    fn put(&mut self, coord: ChunkCoordinate, data: ChunkStorageBuffer) {
        // 0 has the most recent, 1 has the older
        if self.entries[0].is_none() {
            self.entries[0] = Some((coord, data));
        } else if self.entries[0].as_ref().map_or(false, |(c, _)| c == &coord) {
            self.entries[0] = Some((coord, data));
        } else {
            // move to front.
            // Doesn't matter if we're here because self.entries[1] has the same coord or not;
            // whatever is in 0 doesn't match, so it's going to 1, and then we're putting our fresh
            // provided data into 0.
            self.entries[1] = self.entries[0].take();
            self.entries[0] = Some((coord, data));
        }
    }
}

/// Functionality for running map operations automatically in the background.
///
/// Includes abstractions for the actual work to be done, different locking/view-into-world strategies,
/// and configuration for when to run timers.
pub mod timers;

#[cfg(fuzzing)]
pub mod fuzz {
    use super::BlockCoordinate;

    pub fn fuzz_coordinate_serialization(data: &[u8]) {
        let block_coord = match BlockCoordinate::from_bytes(data) {
            Ok(x) => x,
            Err(_) => return,
        };
        let data2 = block_coord.to_bytes();
        assert_eq!(data, data2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZERO_COORD: BlockCoordinate = BlockCoordinate::new(0, 0, 0);

    #[test]
    /// Assert/demonstrate that the dummy mapgen fills with zeros.
    fn test_dummy_mapgen_fills_zeros() {
        let server = crate::server::testonly_in_memory().unwrap();
        server.run_task_in_server(|gs| {
            let batch_ids: Vec<BlockId> = gs
                .game_map()
                .bulk_read_chunk(ChunkCoordinate::new(0, 0, 0), |map_chunk| {
                    Ok(PackedChunkIndex::all_values()
                        .map(|i| map_chunk.get_block_by_index(i))
                        .collect())
                })
                .unwrap();
            assert!(batch_ids.iter().all(|id| *id == BlockId(0)));
        });
    }

    #[test]
    fn test_roundtrip() {
        let bc = BlockCoordinate {
            x: 1,
            y: -2,
            z: 2100000000,
        };
        let bytes = bc.as_bytes();
        let bc2 = BlockCoordinate::from_bytes(&bytes).unwrap();
        assert_eq!(bc, bc2);
    }

    #[test]
    fn test_mba_store_blockid() {
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                gs.game_map()
                    .mutate_block_atomically(ZERO_COORD, |block, _ext| {
                        *block = BlockId(1);
                        Ok(())
                    })?;

                gs.game_map().purge_and_flush().unwrap();

                assert_eq!(gs.game_map().get_block(ZERO_COORD).unwrap(), BlockId(1));

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_batch_read_matches_point_reads() {
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let chunk = ZERO_COORD.chunk();

                // Write a distinct block ID at every offset so the comparison is meaningful
                for index in PackedChunkIndex::all_values() {
                    let offset = ChunkOffset::from_packed_index(index);
                    let coord = chunk.with_offset(offset);
                    gs.game_map()
                        .mutate_block_atomically(coord, |block, _ext| {
                            *block = BlockId(index.0 as u32);
                            Ok(())
                        })?;
                }

                // Collect block IDs via batch_read
                let batch_ids: Vec<BlockId> =
                    gs.game_map().bulk_read_chunk(chunk, |map_chunk| {
                        Ok(PackedChunkIndex::all_values()
                            .map(|i| map_chunk.get_block_by_index(i))
                            .collect())
                    })?;

                // Compare every entry against individual point reads
                for index in PackedChunkIndex::all_values() {
                    let offset = ChunkOffset::from_packed_index(index);
                    let coord = chunk.with_offset(offset);
                    let point = gs.game_map().get_block(coord)?;
                    assert_eq!(
                        batch_ids[index.0 as usize], point,
                        "mismatch at chunk offset {:?}",
                        index
                    );
                }

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_bulk_write_persists() {
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let chunk = ZERO_COORD.chunk();

                // Write a distinct block ID at every offset via bulk_write_chunk
                gs.game_map().bulk_write_chunk(chunk, |map_chunk| {
                    for index in PackedChunkIndex::all_values() {
                        let offset = ChunkOffset::from_packed_index(index);
                        map_chunk.set_block(offset, BlockId(index.0 as u32 + 1), None);
                    }
                    Ok(())
                })?;

                // Verify via point reads before writeback
                for index in PackedChunkIndex::all_values() {
                    let offset = ChunkOffset::from_packed_index(index);
                    let coord = chunk.with_offset(offset);
                    let block = gs.game_map().get_block(coord)?;
                    assert_eq!(
                        block,
                        BlockId(index.0 as u32 + 1),
                        "pre-flush mismatch at chunk offset {index:?}"
                    );
                }

                // Flush to storage and reload
                gs.game_map().purge_and_flush().unwrap();

                // Verify the same values persist through writeback
                for index in PackedChunkIndex::all_values() {
                    let offset = ChunkOffset::from_packed_index(index);
                    let coord = chunk.with_offset(offset);
                    let block = gs.game_map().get_block(coord)?;
                    assert_eq!(
                        block,
                        BlockId(index.0 as u32 + 1),
                        "post-flush mismatch at chunk offset {index:?}"
                    );
                }

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_mba_store_ext() {
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                gs.game_map()
                    .mutate_block_atomically(ZERO_COORD, |block, ext| {
                        *block = BlockId(3);
                        ext.get_or_insert_with(Default::default)
                            .simple_data
                            .insert("foo".to_string(), "bar".to_string());
                        Ok(())
                    })?;

                gs.game_map().purge_and_flush().unwrap();

                let (block, ext) = gs
                    .game_map()
                    .get_block_with_extended_data(ZERO_COORD, |block, ext| {
                        assert_eq!(block, BlockId(3));
                        Ok(ext.simple_data.get("foo").cloned())
                    })
                    .unwrap();
                assert_eq!(ext, Some(String::from("bar")));
                assert_eq!(block, BlockId(3));

                anyhow::Ok(())
            })
            .unwrap();
    }

    // BackgroundCursor tests
    //
    // CHUNK_SIZE = 32, so chunk (0,0,0) covers x/y/z in [0, 31] and chunk (1,0,0) starts at x=32.

    #[test]
    fn test_cursor_simple_traversal_within_chunk() {
        // Mapgen fills with zeros; read several blocks in the same chunk and confirm the cursor
        // returns BlockId(0) for each without error.
        let server = crate::server::testonly_in_memory().unwrap();
        server.run_task_in_server(|gs| {
            let mut cursor = gs.game_map().new_cursor();
            for x in 0..4i32 {
                for z in 0..4i32 {
                    let coord = BlockCoordinate::new(x, 0, z);
                    assert_eq!(
                        cursor.get_block(coord).unwrap(),
                        BlockId(0),
                        "expected zero at {coord:?}"
                    );
                }
            }
        });
    }

    #[test]
    fn test_cursor_crosses_chunk_boundary() {
        // Write distinct block IDs on both sides of the x-axis chunk boundary (x=31 and x=32),
        // then verify the cursor reads them correctly as it crosses.
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let last_in_chunk0 = BlockCoordinate::new(31, 0, 0);
                let first_in_chunk1 = BlockCoordinate::new(32, 0, 0);

                gs.game_map()
                    .mutate_block_atomically(last_in_chunk0, |block, _ext| {
                        *block = BlockId(101);
                        Ok(())
                    })?;
                gs.game_map()
                    .mutate_block_atomically(first_in_chunk1, |block, _ext| {
                        *block = BlockId(202);
                        Ok(())
                    })?;

                let mut cursor = gs.game_map().new_cursor();

                // Several reads on the chunk-0 side (exercises cache hit after the first)
                for x in 28..=31i32 {
                    let coord = BlockCoordinate::new(x, 0, 0);
                    let expected = if x == 31 { BlockId(101) } else { BlockId(0) };
                    assert_eq!(
                        cursor.get_block(coord).unwrap(),
                        expected,
                        "chunk-0 side mismatch at x={x}"
                    );
                }

                // Cross the boundary - cursor must evict the chunk-0 cache entry
                assert_eq!(
                    cursor.get_block(first_in_chunk1).unwrap(),
                    BlockId(202),
                    "first block of chunk-1"
                );

                // Read a few more blocks in chunk 1 (exercises cache hit in the new chunk)
                for x in 33..=35i32 {
                    let coord = BlockCoordinate::new(x, 0, 0);
                    assert_eq!(
                        cursor.get_block(coord).unwrap(),
                        BlockId(0),
                        "chunk-1 interior mismatch at x={x}"
                    );
                }

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_cursor_crosses_multiple_chunk_boundaries() {
        // Write a sentinel in three separate chunks along the y axis and verify the cursor
        // reads all of them in a single traversal, crossing two chunk boundaries.
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                // CHUNK_SIZE = 32; chunk centres at y=0, y=32, y=64
                let coords = [
                    (BlockCoordinate::new(0, 0, 0), BlockId(10)),
                    (BlockCoordinate::new(0, 32, 0), BlockId(20)),
                    (BlockCoordinate::new(0, 64, 0), BlockId(30)),
                ];
                for (coord, id) in &coords {
                    gs.game_map()
                        .mutate_block_atomically(*coord, |block, _ext| {
                            *block = *id;
                            Ok(())
                        })?;
                }

                let mut cursor = gs.game_map().new_cursor();
                for (coord, expected) in &coords {
                    assert_eq!(
                        cursor.get_block(*coord).unwrap(),
                        *expected,
                        "mismatch at {coord:?}"
                    );
                }

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_cursor_cold_chunk() {
        // Write distinct values via point writes, then purge_and_flush to evict the chunk from
        // the main cache.  A cursor created afterwards must load the chunk from cold storage and
        // return the correct block IDs.
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                // Write into a chunk that mapgen would leave as all-zero.
                let sentinels: &[(BlockCoordinate, BlockId)] = &[
                    (BlockCoordinate::new(5, 5, 5), BlockId(111)),
                    (BlockCoordinate::new(5, 6, 5), BlockId(222)),
                    (BlockCoordinate::new(5, 7, 5), BlockId(333)),
                ];
                for (coord, id) in sentinels {
                    gs.game_map()
                        .mutate_block_atomically(*coord, |block, _ext| {
                            *block = *id;
                            Ok(())
                        })?;
                }

                // Evict the chunk - the cursor will have to load it cold from the backend.
                gs.game_map().purge_and_flush().unwrap();

                let mut cursor = gs.game_map().new_cursor();
                for (coord, expected) in sentinels {
                    assert_eq!(
                        cursor.get_block(*coord).unwrap(),
                        *expected,
                        "cold-load mismatch at {coord:?}"
                    );
                }
                // Second pass: cursor now holds the chunk privately - verify cache hits are correct.
                for (coord, expected) in sentinels {
                    assert_eq!(
                        cursor.get_block(*coord).unwrap(),
                        *expected,
                        "second-pass (warm private cache) mismatch at {coord:?}"
                    );
                }

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_cursor_warm_chunk() {
        // Write values, then immediately (without flushing) create the cursor.  The chunk is
        // still live in the main cache - this exercises the fast_path_read_ready branch.
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let sentinels: &[(BlockCoordinate, BlockId)] = &[
                    (BlockCoordinate::new(1, 0, 0), BlockId(7)),
                    (BlockCoordinate::new(2, 0, 0), BlockId(8)),
                    (BlockCoordinate::new(3, 0, 0), BlockId(9)),
                ];
                for (coord, id) in sentinels {
                    gs.game_map()
                        .mutate_block_atomically(*coord, |block, _ext| {
                            *block = *id;
                            Ok(())
                        })?;
                }

                // Cursor created while the chunk is still warm in the main cache.
                let mut cursor = gs.game_map().new_cursor();
                for (coord, expected) in sentinels {
                    assert_eq!(
                        cursor.get_block(*coord).unwrap(),
                        *expected,
                        "warm-chunk mismatch at {coord:?}"
                    );
                }

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_bulk_write_chunk_with_neighbors_simple_retrieval() {
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let chunk = ZERO_COORD.chunk();
                // A block in a neighboring chunk, present before we build neighbors.
                let neighbor_coord = BlockCoordinate::new(32, 5, 5);
                gs.game_map()
                    .set_block(neighbor_coord, BlockId(777), None)?;

                gs.game_map().bulk_write_chunk_with_neighbors(
                    chunk,
                    |map_chunk, neighbors, _light| {
                        // Write within the center chunk via the MapChunk handle.
                        map_chunk.set_block(ChunkOffset::new(5, 5, 5), BlockId(555), None);

                        // Read back what we just wrote, through the same MapChunk handle.
                        assert_eq!(map_chunk.get_block(ChunkOffset::new(5, 5, 5)), BlockId(555));

                        // Read a block in the neighboring chunk via the ChunkNeighbors view.
                        assert_eq!(
                            neighbors.get_block(neighbor_coord),
                            Some(BlockId(777)),
                            "expected to see the neighbor's block through ChunkNeighbors"
                        );

                        // A coordinate far outside the neighbor window should not resolve.
                        assert_eq!(neighbors.get_block(BlockCoordinate::new(1000, 5, 5)), None);

                        anyhow::Ok(())
                    },
                )?;

                // The write should be visible through the ordinary map API too.
                assert_eq!(
                    gs.game_map().get_block(BlockCoordinate::new(5, 5, 5))?,
                    BlockId(555)
                );

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_bulk_write_chunk_with_neighbors_weather_blocked_under_slab() {
        // A solid slab in the chunk above (0,0,1) casts a shadow onto the chunk below (0,0,0):
        // weather should be fully blocked directly underneath the slab, and open everywhere else.
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let simple_block = gs
                    .block_types()
                    .get_by_name(crate::server::test_constants::SIMPLE_BLOCK)
                    .expect("SIMPLE_BLOCK not registered");

                // 8x8 solid slab at the very bottom of the chunk above ours.
                for x in 12..20 {
                    for z in 12..20 {
                        gs.game_map().set_block(
                            BlockCoordinate::new(x, 32, z),
                            simple_block,
                            None,
                        )?;
                    }
                }

                let chunk = ChunkCoordinate::new(0, 0, 0);
                gs.game_map().bulk_write_chunk_with_neighbors(
                    chunk,
                    |_map_chunk, _neighbors, light| {
                        // Directly under the slab: weather is blocked everywhere in the footprint.
                        for x in 12..20 {
                            for z in 12..20 {
                                assert!(
                                    !light.get_weather(x, 31, z),
                                    "expected weather to be blocked at ({x}, 31, {z})"
                                );
                            }
                        }

                        // Just outside the footprint: weather reaches through unobstructed.
                        for (x, z) in [(11, 15), (20, 15), (15, 11), (15, 20)] {
                            assert!(
                                light.get_weather(x, 31, z),
                                "expected weather to be open at ({x}, 31, {z})"
                            );
                        }

                        anyhow::Ok(())
                    },
                )?;

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_bulk_write_chunk_with_neighbors_light_falloff_under_slab() {
        // Same slab as the weather test, but checking global (sky) light: it should fall off from
        // a low value directly under the center of the shadow to a higher value near its edges, as
        // light diffuses in sideways from the surrounding lit area.
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let simple_block = gs
                    .block_types()
                    .get_by_name(crate::server::test_constants::SIMPLE_BLOCK)
                    .expect("SIMPLE_BLOCK not registered");

                for x in 12..20 {
                    for z in 12..20 {
                        gs.game_map().set_block(
                            BlockCoordinate::new(x, 32, z),
                            simple_block,
                            None,
                        )?;
                    }
                }

                let chunk = ChunkCoordinate::new(0, 0, 0);
                gs.game_map().bulk_write_chunk_with_neighbors(
                    chunk,
                    |_map_chunk, _neighbors, light| {
                        // Fully lit, well away from the shadow.
                        let lit = light.get_global_light(2, 31, 2);
                        assert_eq!(lit, 15, "expected full sky light away from the shadow");

                        // Center of the shadow, directly under the slab: dimmest point. The
                        // footprint is 8 blocks wide (x/z in [12, 20)), so the center is 4 steps
                        // (Manhattan distance) from the nearest open sky column.
                        let center = light.get_global_light(15, 31, 15);
                        // Near the edge of the shadow, one step in from the open area.
                        let edge = light.get_global_light(12, 31, 15);

                        assert_eq!(
                            center, 11,
                            "empirically-observed center-of-shadow light level"
                        );
                        assert_eq!(edge, 14, "empirically-observed edge-of-shadow light level");
                        assert!(
                            edge > center,
                            "edge of shadow ({edge}) should be brighter than its center ({center})"
                        );

                        anyhow::Ok(())
                    },
                )?;

                anyhow::Ok(())
            })
            .unwrap();
    }

    #[test]
    fn test_bulk_write_chunk_with_neighbors_local_light_from_neighbor() {
        // A light emitter placed in a neighboring chunk should contribute local light that
        // diffuses (with falloff) into the chunk under test.
        let server = crate::server::testonly_in_memory().unwrap();
        server
            .run_task_in_server(|gs| {
                let light_emitter = gs
                    .block_types()
                    .get_by_name(crate::server::test_constants::LIGHT_EMITTER)
                    .expect("LIGHT_EMITTER not registered");

                // Placed just across the +x boundary, in the neighboring chunk (1, 0, 0).
                let emitter_coord = BlockCoordinate::new(32, 5, 5);
                gs.game_map()
                    .set_block(emitter_coord, light_emitter, None)?;

                let chunk = ZERO_COORD.chunk();
                gs.game_map().bulk_write_chunk_with_neighbors(
                    chunk,
                    |_map_chunk, _neighbors, light| {
                        // One step away from the emitter, inside our chunk.
                        let near = light.get_local_light(31, 5, 5);
                        // Farther away, local light should have fallen off (or vanished).
                        let far = light.get_local_light(20, 5, 5);

                        assert!(near > 0, "expected some local light near the emitter");
                        assert!(
                            near > far,
                            "local light should fall off with distance from the emitter"
                        );

                        anyhow::Ok(())
                    },
                )?;

                anyhow::Ok(())
            })
            .unwrap();
    }
}

pub mod neighbors;

#[cfg(test)]
mod loom_tests;

pub mod templates;

/// Trait implemented by all things that let you look up a block: the map itself, cursors, etc.
///
pub trait BlockLookup {
    fn get_block(&mut self, coord: BlockCoordinate) -> Result<BlockId>;
}

impl<'a> BlockLookup for &'a ServerGameMap {
    fn get_block(&mut self, coord: BlockCoordinate) -> Result<BlockId> {
        (*self).get_block(coord)
    }
}

impl<'a> BlockLookup for &'a mut BackgroundCursor {
    fn get_block(&mut self, coord: BlockCoordinate) -> Result<BlockId> {
        (*self).get_block(coord)
    }
}
