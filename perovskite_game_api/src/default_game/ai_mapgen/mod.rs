//! Stateful, geologically-informed map generator for Perovskite's default game.
//!
//! Architecture:
//! - `fast_noise`: auto-vectorizable f32 gradient/value/Worley noise and pure integer hashes
//! - `tectonics`: analytic Voronoi plate tectonics (orogens, rifts, trenches, volcanic arcs)
//! - `macro_sim`: stateful 4096x4096 `MacroTile` geomorphology (orographic rain shadows,
//!   Priority-Flood drainage, stream-power incision, alluvial deposition, karst dissolution)
//! - `detail_sim`: stateful 512x512 `DetailTile` (lithology micro-relief, local D8 river carving
//!   with bank containment, slope/soil/snow physics)
//! - `caves_ores`: stateful `CaveCell` conduit graphs (karst galleries, fissures, deep tubes)
//!   and geologically-placed ores
//! - `vegetation`: deterministic climate/slope-driven flora placement

use std::ops::RangeInclusive;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use perovskite_core::block_id::special_block_defs::AIR_ID;
use perovskite_core::block_id::BlockId;
use perovskite_core::chat::ChatMessage;
use perovskite_core::constants::{CHUNK_SIZE, CHUNK_SIZE_F64, CHUNK_SIZE_I32, CHUNK_SIZE_U8};
use perovskite_core::coordinates::{BlockCoordinate, ChunkCoordinate};
use perovskite_server::game_state::blocks::BlockTypeManager;
use perovskite_server::game_state::event::EventInitiator;
use perovskite_server::game_state::game_map::MapChunk;
use perovskite_server::game_state::mapgen::{FarMeshPoint, MapgenInterface};
use rustc_hash::FxHashMap;

use super::basic_blocks::{
    CLAY, DESERT_SAND, DESERT_STONE, DIRT, DIRT_WITH_GRASS, DIRT_WITH_SNOW, LIMESTONE,
    LIMESTONE_DARK, LIMESTONE_LIGHT, OBSIDIAN, SAND, SILT_DAMP, SILT_DRY, SNOW, SNOW_BLOCK, STONE,
    WATER,
};
use super::default_mapgen::OreDefinition;
use super::foliage::{
    CACTUS, MAPLE_LEAVES, MAPLE_TREE, MARSH_GRASS, PINE_NEEDLES, PINE_TREE, TALL_GRASS, TALL_REED,
    TERRESTRIAL_FLOWERS,
};

mod caves_ores;
mod detail_sim;
mod fast_noise;
mod macro_sim;
mod tectonics;
mod vegetation;

use caves_ores::{CaveCell, OreBlocks};
use detail_sim::{DetailSample, DetailTile};
use fast_noise::{fbm2, hash2_f32};
use macro_sim::{MacroSample, MacroTile};
use tectonics::Lithology;
use vegetation::{FloraBlocks, VegSurface};

const MAX_MACRO_TILES: usize = 64;
const MAX_DETAIL_TILES: usize = 256;
const MAX_CAVE_CELLS: usize = 256;
const MAX_COLUMN_CACHE: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Biome {
    OceanFloor = 0,
    SandyBeach = 1,
    Saltmarsh = 2,
    Desert = 3,
    Grassland = 4,
    Meadow = 5,
    TemperateForest = 6,
    BorealTaiga = 7,
    SnowyAlpine = 8,
    KarstValley = 9,
    KarstCliff = 10,
    BareRock = 11,
    VolcanicBarren = 12,
}

impl Biome {
    #[inline(always)]
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            0 => Biome::OceanFloor,
            1 => Biome::SandyBeach,
            2 => Biome::Saltmarsh,
            3 => Biome::Desert,
            4 => Biome::Grassland,
            5 => Biome::Meadow,
            6 => Biome::TemperateForest,
            7 => Biome::BorealTaiga,
            8 => Biome::SnowyAlpine,
            9 => Biome::KarstValley,
            10 => Biome::KarstCliff,
            11 => Biome::BareRock,
            _ => Biome::VolcanicBarren,
        }
    }

    #[inline(always)]
    fn name(self) -> &'static str {
        match self {
            Biome::OceanFloor => "OceanFloor",
            Biome::SandyBeach => "SandyBeach",
            Biome::Saltmarsh => "Saltmarsh",
            Biome::Desert => "Desert",
            Biome::Grassland => "Grassland",
            Biome::Meadow => "Meadow",
            Biome::TemperateForest => "TemperateForest",
            Biome::BorealTaiga => "BorealTaiga",
            Biome::SnowyAlpine => "SnowyAlpine",
            Biome::KarstValley => "KarstValley",
            Biome::KarstCliff => "KarstCliff",
            Biome::BareRock => "BareRock",
            Biome::VolcanicBarren => "VolcanicBarren",
        }
    }
}

/// Cached 32x32 column surface data shared across all Y chunks in an (cx, cz) pillar.
pub(crate) struct ChunkColumnData {
    pub(crate) ground_y: [i32; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) water_y: [i32; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) water_depth: [f32; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) slope: [f32; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) soil_depth: [u8; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) snow_eighths: [u8; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) lithology: [u8; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) biome: [u8; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) grass_desat: [u8; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) strata_fold: [f32; CHUNK_SIZE * CHUNK_SIZE],
    pub(crate) min_ground_y: i32,
    pub(crate) max_ground_y: i32,
    pub(crate) max_surface_y: i32,
}

#[derive(Default)]
struct MapgenState {
    macro_tiles: FxHashMap<(i32, i32), Arc<OnceLock<Arc<MacroTile>>>>,
    detail_tiles: FxHashMap<(i32, i32), Arc<OnceLock<Arc<DetailTile>>>>,
    cave_cells: FxHashMap<(i32, i32), Arc<OnceLock<Arc<CaveCell>>>>,
    column_cache: FxHashMap<(i32, i32), Arc<OnceLock<Arc<ChunkColumnData>>>>,
}

struct TerrainBlocks {
    dirt: BlockId,
    dirt_grass: BlockId,
    dirt_snow: BlockId,
    stone: BlockId,
    obsidian: BlockId,
    limestone: BlockId,
    limestone_light: BlockId,
    limestone_dark: BlockId,
    sand: BlockId,
    silt_dry: BlockId,
    silt_damp: BlockId,
    clay: BlockId,
    desert_sand: BlockId,
    desert_stone: BlockId,
    water: BlockId,
    snow: BlockId,
    snow_block: BlockId,
}

struct DefaultMapgen {
    seed: u32,
    blocks: TerrainBlocks,
    flora: FloraBlocks,
    ores: OreBlocks,
    state: Mutex<MapgenState>,
}

#[inline]
fn evict_some<K: Copy + Eq + std::hash::Hash, V>(map: &mut FxHashMap<K, V>, cap: usize) {
    if map.len() >= cap {
        let drop_count = (cap / 4).max(1);
        let keys: Vec<K> = map.keys().take(drop_count).copied().collect();
        for k in keys {
            map.remove(&k);
        }
    }
}

#[inline]
fn classify_biome(
    height: f32,
    water_depth: f32,
    slope: f32,
    precip: f32,
    temp: f32,
    lith: Lithology,
    soil_depth: f32,
) -> Biome {
    if water_depth > 0.35 && height <= 0.0 {
        return Biome::OceanFloor;
    }
    if soil_depth <= 0.05 {
        return match lith {
            Lithology::CarbonateKarst => Biome::KarstCliff,
            Lithology::VolcanicProvince if height > 35.0 => Biome::VolcanicBarren,
            _ => Biome::BareRock,
        };
    }
    if height <= 2.2 && water_depth <= 0.35 {
        if precip > 0.48 && slope < 0.22 {
            return Biome::Saltmarsh;
        }
        return Biome::SandyBeach;
    }
    if temp < 0.30 {
        return Biome::SnowyAlpine;
    }
    if temp < 0.43 {
        return Biome::BorealTaiga;
    }
    if precip < 0.28 && temp > 0.46 {
        return Biome::Desert;
    }
    if lith == Lithology::CarbonateKarst {
        return if slope > 0.38 || height > 36.0 {
            Biome::KarstCliff
        } else {
            Biome::KarstValley
        };
    }
    if lith == Lithology::VolcanicProvince && height > 65.0 && slope > 0.35 {
        return Biome::VolcanicBarren;
    }
    if precip > 0.50 {
        Biome::TemperateForest
    } else if precip > 0.36 {
        Biome::Meadow
    } else {
        Biome::Grassland
    }
}

#[inline(always)]
fn compute_grass_desat(precip: f32, temp: f32) -> u8 {
    // 0 = lush green, higher = drier golden-olive.
    let dryness = ((0.62 - precip) * 2.1 + (temp - 0.58).max(0.0) * 1.1).clamp(0.0, 0.72);
    (dryness * 255.0) as u8
}

impl DefaultMapgen {
    fn get_macro_tile(&self, tx: i32, tz: i32) -> Arc<MacroTile> {
        let cell = {
            let mut st = self.state.lock();
            if let Some(existing) = st.macro_tiles.get(&(tx, tz)) {
                Arc::clone(existing)
            } else {
                evict_some(&mut st.macro_tiles, MAX_MACRO_TILES);
                let entry = Arc::new(OnceLock::new());
                st.macro_tiles.insert((tx, tz), Arc::clone(&entry));
                entry
            }
        };
        Arc::clone(cell.get_or_init(|| Arc::new(MacroTile::generate(self.seed, tx, tz))))
    }

    fn get_detail_tile(&self, dx: i32, dz: i32) -> Arc<DetailTile> {
        let cell = {
            let mut st = self.state.lock();
            if let Some(existing) = st.detail_tiles.get(&(dx, dz)) {
                Arc::clone(existing)
            } else {
                evict_some(&mut st.detail_tiles, MAX_DETAIL_TILES);
                let entry = Arc::new(OnceLock::new());
                st.detail_tiles.insert((dx, dz), Arc::clone(&entry));
                entry
            }
        };
        Arc::clone(cell.get_or_init(|| {
            Arc::new(DetailTile::generate(self.seed, dx, dz, |tx, tz| {
                self.get_macro_tile(tx, tz)
            }))
        }))
    }

    fn get_cave_cell(&self, cx: i32, cz: i32) -> Arc<CaveCell> {
        let cell = {
            let mut st = self.state.lock();
            if let Some(existing) = st.cave_cells.get(&(cx, cz)) {
                Arc::clone(existing)
            } else {
                evict_some(&mut st.cave_cells, MAX_CAVE_CELLS);
                let entry = Arc::new(OnceLock::new());
                st.cave_cells.insert((cx, cz), Arc::clone(&entry));
                entry
            }
        };
        Arc::clone(cell.get_or_init(|| {
            Arc::new(CaveCell::generate(self.seed, cx, cz, |wx, wz| {
                self.sample_macro_world(wx, wz)
            }))
        }))
    }

    #[inline]
    fn sample_macro_world(&self, wx: f32, wz: f32) -> MacroSample {
        macro_sim::sample_macro_blended(wx, wz, |tx, tz| self.get_macro_tile(tx, tz))
    }

    #[inline]
    fn sample_detail_world(&self, wx: f32, wz: f32) -> DetailSample {
        detail_sim::sample_detail_blended(wx, wz, |dx, dz| self.get_detail_tile(dx, dz))
    }

    fn get_column_data(&self, cx: i32, cz: i32) -> Arc<ChunkColumnData> {
        let cell = {
            let mut st = self.state.lock();
            if let Some(existing) = st.column_cache.get(&(cx, cz)) {
                Arc::clone(existing)
            } else {
                evict_some(&mut st.column_cache, MAX_COLUMN_CACHE);
                let entry = Arc::new(OnceLock::new());
                st.column_cache.insert((cx, cz), Arc::clone(&entry));
                entry
            }
        };
        Arc::clone(cell.get_or_init(|| Arc::new(self.build_column_data(cx, cz))))
    }

    fn build_column_data(&self, cx: i32, cz: i32) -> ChunkColumnData {
        let base_x = cx * CHUNK_SIZE_I32;
        let base_z = cz * CHUNK_SIZE_I32;

        // Pre-fetch the 1..4 detail tiles overlapping this 32x32 chunk once (no per-column mutex hit).
        let min_x = base_x as f32;
        let min_z = base_z as f32;
        let max_x = (base_x + CHUNK_SIZE_I32) as f32;
        let max_z = (base_z + CHUNK_SIZE_I32) as f32;
        let dx0 = ((min_x - detail_sim::D_BLEND) / detail_sim::D_SIZE_BLOCKS).floor() as i32;
        let dx1 = ((max_x + detail_sim::D_BLEND) / detail_sim::D_SIZE_BLOCKS).floor() as i32;
        let dz0 = ((min_z - detail_sim::D_BLEND) / detail_sim::D_SIZE_BLOCKS).floor() as i32;
        let dz1 = ((max_z + detail_sim::D_BLEND) / detail_sim::D_SIZE_BLOCKS).floor() as i32;

        let mut local_tiles: Vec<((i32, i32), Arc<DetailTile>)> =
            Vec::with_capacity(((dx1 - dx0 + 1) * (dz1 - dz0 + 1)) as usize);
        for dzz in dz0..=dz1 {
            for dxx in dx0..=dx1 {
                local_tiles.push(((dxx, dzz), self.get_detail_tile(dxx, dzz)));
            }
        }
        let get_local = |dx: i32, dz: i32| -> Arc<DetailTile> {
            for (coord, tile) in &local_tiles {
                if *coord == (dx, dz) {
                    return Arc::clone(tile);
                }
            }
            Arc::clone(&local_tiles[0].1)
        };

        let mut ground_y = [0i32; CHUNK_SIZE * CHUNK_SIZE];
        let mut water_y = [i32::MIN; CHUNK_SIZE * CHUNK_SIZE];
        let mut water_depth = [0.0f32; CHUNK_SIZE * CHUNK_SIZE];
        let mut slope = [0.0f32; CHUNK_SIZE * CHUNK_SIZE];
        let mut soil_depth = [0u8; CHUNK_SIZE * CHUNK_SIZE];
        let mut snow_eighths = [0u8; CHUNK_SIZE * CHUNK_SIZE];
        let mut lithology = [0u8; CHUNK_SIZE * CHUNK_SIZE];
        let mut biome = [0u8; CHUNK_SIZE * CHUNK_SIZE];
        let mut grass_desat = [0u8; CHUNK_SIZE * CHUNK_SIZE];
        let mut strata_fold = [0.0f32; CHUNK_SIZE * CHUNK_SIZE];

        let mut min_ground_y = i32::MAX;
        let mut max_ground_y = i32::MIN;
        let mut max_surface_y = i32::MIN;

        let fold_seed = self.seed.wrapping_add(0x4a5b_6c7d);
        for lx in 0..CHUNK_SIZE {
            let wx = (base_x + lx as i32) as f32 + 0.5;
            for lz in 0..CHUNK_SIZE {
                let wz = (base_z + lz as i32) as f32 + 0.5;
                let idx = lx * CHUNK_SIZE + lz;
                let d = detail_sim::sample_detail_blended(wx, wz, |dx, dz| get_local(dx, dz));

                let gy = d.height.floor() as i32;
                let wy = if d.water_depth > 0.35 {
                    d.water_surface.floor() as i32
                } else {
                    i32::MIN
                };
                let b = classify_biome(
                    d.height,
                    d.water_depth,
                    d.slope,
                    d.precipitation,
                    d.temperature,
                    d.lithology,
                    d.soil_depth,
                );
                let sn = if d.water_depth <= 0.35 && d.snow_eighths >= 0.85 {
                    d.snow_eighths.round().clamp(1.0, 8.0) as u8
                } else {
                    0
                };
                let fold = fbm2(fold_seed, wx * (1.0 / 160.0), wz * (1.0 / 160.0), 2);

                ground_y[idx] = gy;
                water_y[idx] = wy;
                water_depth[idx] = d.water_depth;
                slope[idx] = d.slope;
                soil_depth[idx] = d.soil_depth.round().clamp(0.0, 6.0) as u8;
                snow_eighths[idx] = sn;
                lithology[idx] = d.lithology as u8;
                biome[idx] = b as u8;
                grass_desat[idx] = compute_grass_desat(d.precipitation, d.temperature);
                strata_fold[idx] = fold;

                min_ground_y = min_ground_y.min(gy);
                max_ground_y = max_ground_y.max(gy);
                let surf = gy.max(wy) + if sn > 0 { 1 } else { 0 };
                max_surface_y = max_surface_y.max(surf);
            }
        }

        ChunkColumnData {
            ground_y,
            water_y,
            water_depth,
            slope,
            soil_depth,
            snow_eighths,
            lithology,
            biome,
            grass_desat,
            strata_fold,
            min_ground_y,
            max_ground_y,
            max_surface_y,
        }
    }

    #[inline(always)]
    fn bedrock_block(
        &self,
        wx: i32,
        wy: i32,
        wz: i32,
        lith: Lithology,
        fold: f32,
        is_arid: bool,
    ) -> BlockId {
        match lith {
            Lithology::CarbonateKarst => {
                let band = (wy as f32 + fold * 9.0).rem_euclid(18.0);
                if band < 5.0 {
                    self.blocks.limestone_dark
                } else if band < 12.0 {
                    self.blocks.limestone
                } else {
                    self.blocks.limestone_light
                }
            }
            Lithology::SedimentaryBasin => {
                if wy < -48 && !is_arid {
                    self.blocks.stone
                } else {
                    let phase = (wy as f32 + fold * 14.0 + wx as f32 * 0.035 + wz as f32 * 0.02)
                        .rem_euclid(26.0);
                    if is_arid && phase < 15.0 {
                        self.blocks.desert_stone
                    } else if phase < 6.0 {
                        self.blocks.desert_stone
                    } else if phase < 8.5 && wy > -18 {
                        self.blocks.clay
                    } else {
                        self.blocks.stone
                    }
                }
            }
            Lithology::VolcanicProvince => {
                // Diagonal obsidian dikes slicing through basaltic/granitic stone.
                let dike = ((wx + wy * 2 - wz) as f32 * 0.08 + fold * 3.0).sin().abs();
                if dike > 0.965 {
                    self.blocks.obsidian
                } else {
                    self.blocks.stone
                }
            }
            Lithology::GraniticShield => self.blocks.stone,
        }
    }
}

impl MapgenInterface for DefaultMapgen {
    fn fill_chunk(&self, chunk_coord: ChunkCoordinate, chunk: &mut MapChunk) {
        let base_x = chunk_coord.x * CHUNK_SIZE_I32;
        let base_y = chunk_coord.y * CHUNK_SIZE_I32;
        let base_z = chunk_coord.z * CHUNK_SIZE_I32;

        let col = self.get_column_data(chunk_coord.x, chunk_coord.z);

        // Sky fast-path: chunk is safely above terrain, water, snow, and tallest tree canopies.
        if base_y > col.max_surface_y + 14 {
            return;
        }

        let mut col_buf = [AIR_ID; CHUNK_SIZE];
        for lx in 0..CHUNK_SIZE_U8 {
            let wx = base_x + lx as i32;
            for lz in 0..CHUNK_SIZE_U8 {
                let wz = base_z + lz as i32;
                let idx = (lx as usize) * CHUNK_SIZE + (lz as usize);

                let gy = col.ground_y[idx];
                let wy_water = col.water_y[idx];
                let wd = col.water_depth[idx];
                let top_y = gy.max(wy_water);
                let sn = col.snow_eighths[idx];

                if base_y > top_y + if sn > 0 { 1 } else { 0 } {
                    continue;
                }

                let lith = Lithology::from_u8(col.lithology[idx]);
                let biome = Biome::from_u8(col.biome[idx]);
                let s_depth = col.soil_depth[idx] as i32;
                let desat = col.grass_desat[idx] as u16;
                let fold = col.strata_fold[idx];
                let is_arid = biome == Biome::Desert;
                let underwater = wd > 0.35 && gy < wy_water;

                for ly in 0..CHUNK_SIZE_U8 {
                    let wy = base_y + ly as i32;
                    let block = if wy > gy {
                        if underwater && wy <= wy_water {
                            self.blocks.water
                        } else if !underwater && sn > 0 && wy == gy + 1 {
                            if sn >= 8 {
                                self.blocks.snow_block
                            } else {
                                self.blocks.snow.with_variant_unchecked((sn - 1) as u16)
                            }
                        } else {
                            AIR_ID
                        }
                    } else if wy == gy {
                        match biome {
                            Biome::OceanFloor => {
                                let dither = hash2_f32(self.seed.wrapping_add(17), wx, wz);
                                if gy > -4 && dither < 0.72 {
                                    self.blocks.sand
                                } else if dither < 0.45 {
                                    self.blocks.clay
                                } else {
                                    self.blocks.silt_damp
                                }
                            }
                            Biome::SandyBeach => self.blocks.sand,
                            Biome::Saltmarsh => {
                                let dither = hash2_f32(self.seed.wrapping_add(19), wx, wz);
                                if gy <= 0 || dither < 0.45 {
                                    self.blocks.silt_damp
                                } else if dither < 0.78 {
                                    self.blocks.silt_dry
                                } else {
                                    self.blocks.clay
                                }
                            }
                            Biome::Desert => self.blocks.desert_sand,
                            Biome::BareRock | Biome::KarstCliff | Biome::VolcanicBarren => {
                                self.bedrock_block(wx, wy, wz, lith, fold, is_arid)
                            }
                            Biome::SnowyAlpine => {
                                if sn > 0 {
                                    self.blocks.dirt_snow
                                } else {
                                    self.blocks.dirt_grass.with_variant_unchecked(desat)
                                }
                            }
                            Biome::Grassland
                            | Biome::Meadow
                            | Biome::TemperateForest
                            | Biome::BorealTaiga
                            | Biome::KarstValley => {
                                if underwater {
                                    if gy >= wy_water - 2 {
                                        self.blocks.sand
                                    } else {
                                        self.blocks.silt_damp
                                    }
                                } else if sn > 0 {
                                    self.blocks.dirt_snow
                                } else {
                                    self.blocks.dirt_grass.with_variant_unchecked(desat)
                                }
                            }
                        }
                    } else if wy > gy - s_depth {
                        match biome {
                            Biome::SandyBeach => self.blocks.sand,
                            Biome::Desert => self.blocks.desert_sand,
                            Biome::Saltmarsh => self.blocks.silt_dry,
                            Biome::OceanFloor => {
                                if gy > -5 {
                                    self.blocks.sand
                                } else {
                                    self.blocks.clay
                                }
                            }
                            Biome::BareRock | Biome::KarstCliff | Biome::VolcanicBarren => {
                                self.bedrock_block(wx, wy, wz, lith, fold, is_arid)
                            }
                            _ => self.blocks.dirt,
                        }
                    } else {
                        self.bedrock_block(wx, wy, wz, lith, fold, is_arid)
                    };
                    col_buf[ly as usize] = block;
                }
                chunk.fill_column_slice(lx, lz, 0, &col_buf);
            }
        }

        // Caves and geological ores (only where bedrock may exist).
        if base_y < col.max_ground_y {
            caves_ores::apply_caves_and_ores(
                self.seed,
                chunk_coord,
                chunk,
                &col,
                &self.ores,
                self.blocks.stone,
                self.blocks.desert_stone,
                self.blocks.sand,
                self.blocks.desert_sand,
                self.blocks.water,
                [
                    self.blocks.limestone,
                    self.blocks.limestone_light,
                    self.blocks.limestone_dark,
                ],
                self.blocks.obsidian,
                |cx, cz| self.get_cave_cell(cx, cz),
            );
        }

        // Deterministic vegetation pass.
        if base_y <= col.max_ground_y + 13 && base_y + CHUNK_SIZE_I32 > col.min_ground_y {
            vegetation::apply_vegetation(
                self.seed,
                chunk_coord,
                chunk,
                &col,
                &self.flora,
                |wx, wz| {
                    let d = self.sample_detail_world(wx as f32 + 0.5, wz as f32 + 0.5);
                    let b = classify_biome(
                        d.height,
                        d.water_depth,
                        d.slope,
                        d.precipitation,
                        d.temperature,
                        d.lithology,
                        d.soil_depth,
                    );
                    let sn = if d.water_depth <= 0.35 && d.snow_eighths >= 0.85 {
                        d.snow_eighths.round().clamp(1.0, 8.0) as u8
                    } else {
                        0
                    };
                    VegSurface {
                        ground_y: d.height.floor() as i32,
                        water_depth: d.water_depth,
                        slope: d.slope,
                        biome: b,
                        snow_eighths: sn,
                    }
                },
            );
        }
    }

    fn terrain_range_hint(&self, chunk_x: i32, chunk_z: i32) -> Option<RangeInclusive<i32>> {
        // Fast lookup on MacroTile (no DetailTile generation required!).
        let cx = (chunk_x as f64 + 0.5) * CHUNK_SIZE_F64;
        let cz = (chunk_z as f64 + 0.5) * CHUNK_SIZE_F64;
        let m = self.sample_macro_world(cx as f32, cz as f32);
        let ws = m.height + m.water_depth;
        let max_est = m.height.max(ws) + 38.0; // generous margin for karst towers, crags, and trees
        let min_est = m.height.min(-32.0) - 32.0;
        let min_c = (min_est as i32).max(-96).div_euclid(CHUNK_SIZE_I32);
        let max_c = (max_est as i32).clamp(32, 512).div_euclid(CHUNK_SIZE_I32);
        Some(min_c..=max_c)
    }

    fn far_mesh_estimate(&self, x: f64, z: f64) -> FarMeshPoint {
        if x < i32::MIN as f64 || x > i32::MAX as f64 || z < i32::MIN as f64 || z > i32::MAX as f64
        {
            return FarMeshPoint {
                height: -10.0,
                block_type: self.blocks.stone,
                water_height: -20.0,
            };
        }
        let wx = x as f32;
        let wz = z as f32;
        let m = self.sample_macro_world(wx, wz);
        let micro = detail_sim::micro_relief_offset(
            self.seed,
            wx,
            wz,
            m.height,
            m.ocean_mask,
            m.lake_mask,
            m.precipitation,
            m.uplift,
            m.lith_weights,
        );
        let mut h = m.height + micro;

        // Keep dry-land water_height strictly below terrain so FarMeshSender never floods dry basins.
        let is_ocean = m.ocean_mask > 0.25 && h <= 0.0;
        let is_lake = m.lake_mask > 0.5 && m.lake_surface > h;
        let mut water_height = if is_ocean {
            0.0
        } else if is_lake {
            m.lake_surface.floor()
        } else {
            (h - 2.0).min(m.water_table)
        };

        // Gently incise major rivers so they are visible on far_mesh and macro terrain previews.
        if !is_ocean && !is_lake && m.discharge >= macro_sim::Q_MACRO_RIVER * 0.9 && h > 1.5 {
            let inc = ((m.discharge / macro_sim::Q_MACRO_RIVER).ln().max(0.0) * 1.4 + 1.5).min(4.0);
            h -= inc;
            let r_ws = (h + 1.2).floor();
            if h < r_ws {
                water_height = r_ws;
            }
        }

        let block_type = if is_ocean {
            if h > -4.0 {
                self.blocks.sand
            } else {
                self.blocks.silt_damp
            }
        } else if h <= 2.2 {
            if m.precipitation > 0.48 {
                self.blocks.silt_damp
            } else {
                self.blocks.sand
            }
        } else if m.temperature < 0.30 {
            self.blocks.snow
        } else if m.precipitation < 0.28 && m.temperature > 0.46 {
            self.blocks.desert_sand
        } else if m.lithology == Lithology::CarbonateKarst && h > 34.0 {
            self.blocks.limestone
        } else if m.lithology == Lithology::VolcanicProvince && h > 65.0 {
            self.blocks.stone
        } else {
            self.blocks.dirt_grass
        };

        // Subtle z-fighting nudge right at sea level.
        let elev = if h == 0.0 { 0.25 } else { h };
        FarMeshPoint {
            height: elev,
            block_type,
            water_height,
        }
    }

    fn dump_debug(&self, pos: BlockCoordinate, initiator: &EventInitiator<'_>) {
        let wx = pos.x as f32;
        let wz = pos.z as f32;
        let m = self.sample_macro_world(wx, wz);
        let d = self.sample_detail_world(wx, wz);
        let b = classify_biome(
            d.height,
            d.water_depth,
            d.slope,
            d.precipitation,
            d.temperature,
            d.lithology,
            d.soil_depth,
        );
        let cc = pos.chunk();
        let cave_segs = {
            let cell_x = (pos.x.div_euclid(caves_ores::CAVE_CELL_SIZE)) as i32;
            let cell_z = (pos.z.div_euclid(caves_ores::CAVE_CELL_SIZE)) as i32;
            self.get_cave_cell(cell_x, cell_z)
                .chunk_index
                .get(&cc)
                .map_or(0, |v| v.len())
        };
        let (n_macro, n_detail, n_cave, n_col) = {
            let st = self.state.lock();
            (
                st.macro_tiles.len(),
                st.detail_tiles.len(),
                st.cave_cells.len(),
                st.column_cache.len(),
            )
        };
        let msg = format!(
            "pos=({},{},{}) lith={} biome={} macro_h={:.1} detail_h={:.1} wd={:.2} ws={:.1} q={:.1} precip={:.2} temp={:.2} slope={:.2} soil={:.1} snow={:.1} uplift={:.1} cave_segs={} cache=(M:{},D:{},C:{},Col:{})",
            pos.x,
            pos.y,
            pos.z,
            d.lithology.name(),
            b.name(),
            m.height,
            d.height,
            d.water_depth,
            d.water_surface,
            d.discharge,
            d.precipitation,
            d.temperature,
            d.slope,
            d.soil_depth,
            d.snow_eighths,
            m.uplift,
            cave_segs,
            n_macro,
            n_detail,
            n_cave,
            n_col,
        );
        let _ = initiator.send_chat_message(ChatMessage::new("mapgen", msg));
    }

    fn water_type(&self, _x: f64, _z: f64) -> BlockId {
        self.blocks.water
    }
}

pub(crate) fn build_mapgen(
    blocks: Arc<BlockTypeManager>,
    seed: u32,
    ores: Vec<OreDefinition>,
) -> Arc<dyn MapgenInterface> {
    let stone = blocks.get_by_name(STONE.0).expect("stone");
    let obsidian = blocks.get_by_name(OBSIDIAN.0).unwrap_or(stone);
    let water = blocks
        .get_by_name(WATER.0)
        .expect("water")
        .with_variant(0xfff)
        .unwrap();

    let coal_id = blocks.get_by_name("default:coal_ore");
    let iron_id = blocks.get_by_name("default:iron_ore");
    let gold_id = blocks.get_by_name("default:gold_ore");
    let diamond_id = blocks.get_by_name("default:diamond_ore");

    let mut ore_blocks = OreBlocks {
        coal: None,
        iron: None,
        gold: None,
        diamond: None,
        custom: Vec::new(),
    };
    for def in ores {
        let id = def.block;
        if Some(id) == coal_id {
            ore_blocks.coal = Some((id, def));
        } else if Some(id) == iron_id {
            ore_blocks.iron = Some((id, def));
        } else if Some(id) == gold_id {
            ore_blocks.gold = Some((id, def));
        } else if Some(id) == diamond_id {
            ore_blocks.diamond = Some((id, def));
        } else {
            ore_blocks.custom.push((id, def));
        }
    }

    Arc::new(DefaultMapgen {
        seed,
        blocks: TerrainBlocks {
            dirt: blocks.get_by_name(DIRT.0).expect("dirt"),
            dirt_grass: blocks.get_by_name(DIRT_WITH_GRASS.0).expect("dirt_grass"),
            dirt_snow: blocks
                .get_by_name(DIRT_WITH_SNOW.0)
                .expect("dirt_with_snow"),
            stone,
            obsidian,
            limestone: blocks.get_by_name(LIMESTONE.0).expect("limestone"),
            limestone_light: blocks
                .get_by_name(LIMESTONE_LIGHT.0)
                .expect("limestone_light"),
            limestone_dark: blocks
                .get_by_name(LIMESTONE_DARK.0)
                .expect("limestone_dark"),
            sand: blocks.get_by_name(SAND.0).expect("sand"),
            silt_dry: blocks.get_by_name(SILT_DRY.0).expect("silt_dry"),
            silt_damp: blocks.get_by_name(SILT_DAMP.0).expect("silt_damp"),
            clay: blocks.get_by_name(CLAY.0).expect("clay"),
            desert_sand: blocks.get_by_name(DESERT_SAND.0).expect("desert_sand"),
            desert_stone: blocks.get_by_name(DESERT_STONE.0).expect("desert_stone"),
            water,
            snow: blocks.get_by_name(SNOW.0).expect("snow"),
            snow_block: blocks.get_by_name(SNOW_BLOCK.0).expect("snow_block"),
        },
        flora: FloraBlocks {
            maple_tree: blocks.get_by_name(MAPLE_TREE.0).expect("maple_tree"),
            maple_leaves: blocks.get_by_name(MAPLE_LEAVES.0).expect("maple_leaves"),
            pine_tree: blocks.get_by_name(PINE_TREE.0).expect("pine_tree"),
            pine_needles: blocks.get_by_name(PINE_NEEDLES.0).expect("pine_needles"),
            cactus: blocks.get_by_name(CACTUS.0).expect("cactus"),
            tall_grass: blocks.get_by_name(TALL_GRASS.0).expect("tall_grass"),
            marsh_grass: blocks.get_by_name(MARSH_GRASS.0).expect("marsh_grass"),
            tall_reed: blocks.get_by_name(TALL_REED.0).expect("tall_reed"),
            flowers: TERRESTRIAL_FLOWERS
                .iter()
                .map(|f| blocks.get_by_name(f.0 .0).expect("flower missing"))
                .collect(),
        },
        ores: ore_blocks,
        state: Mutex::new(MapgenState::default()),
    })
}

/// Public geological diagnostics sampler used by `mapgen_preview` and unit tests.
pub struct DiagnosticsSampler {
    seed: u32,
    macro_tiles: Mutex<FxHashMap<(i32, i32), Arc<MacroTile>>>,
}

#[derive(Clone, Copy, Debug)]
pub struct DiagnosticsPoint {
    pub height: f32,
    pub water_depth: f32,
    pub discharge: f32,
    pub precipitation: f32,
    pub temperature: f32,
    pub uplift: f32,
    pub lithology_id: u8,
    pub lithology_name: &'static str,
}

impl DiagnosticsSampler {
    pub fn new(seed: u32) -> Self {
        Self {
            seed,
            macro_tiles: Mutex::new(FxHashMap::default()),
        }
    }

    pub fn build_macro_tile_timed(&self, tx: i32, tz: i32) -> std::time::Duration {
        let t0 = std::time::Instant::now();
        let tile = Arc::new(MacroTile::generate(self.seed, tx, tz));
        self.macro_tiles.lock().insert((tx, tz), tile);
        t0.elapsed()
    }

    pub fn build_detail_tile_timed(&self, dx: i32, dz: i32) -> std::time::Duration {
        let t0 = std::time::Instant::now();
        let _tile = DetailTile::generate(self.seed, dx, dz, |tx, tz| {
            let mut st = self.macro_tiles.lock();
            Arc::clone(
                st.entry((tx, tz))
                    .or_insert_with(|| Arc::new(MacroTile::generate(self.seed, tx, tz))),
            )
        });
        t0.elapsed()
    }

    pub fn sample_macro(&self, wx: f32, wz: f32) -> DiagnosticsPoint {
        let m = macro_sim::sample_macro_blended(wx, wz, |tx, tz| {
            let mut st = self.macro_tiles.lock();
            Arc::clone(
                st.entry((tx, tz))
                    .or_insert_with(|| Arc::new(MacroTile::generate(self.seed, tx, tz))),
            )
        });
        DiagnosticsPoint {
            height: m.height,
            water_depth: m.water_depth,
            discharge: m.discharge,
            precipitation: m.precipitation,
            temperature: m.temperature,
            uplift: m.uplift,
            lithology_id: m.lithology as u8,
            lithology_name: m.lithology.name(),
        }
    }
}
