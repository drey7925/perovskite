// Deterministic climate/slope-driven vegetation placement (varied maples, tiered pines,
// cacti, marsh reeds, tall grass, and deterministic wildflower meadows).

use perovskite_core::block_id::special_block_defs::AIR_ID;
use perovskite_core::block_id::BlockId;
use perovskite_core::constants::CHUNK_SIZE_I32;
use perovskite_core::coordinates::{BlockCoordinate, ChunkCoordinate};
use perovskite_server::game_state::game_map::MapChunk;

use super::fast_noise::{fbm2, hash2, hash2_f32};
use super::{Biome, ChunkColumnData};

pub(crate) struct FloraBlocks {
    pub(crate) maple_tree: BlockId,
    pub(crate) maple_leaves: BlockId,
    pub(crate) pine_tree: BlockId,
    pub(crate) pine_needles: BlockId,
    pub(crate) cactus: BlockId,
    pub(crate) tall_grass: BlockId,
    pub(crate) marsh_grass: BlockId,
    pub(crate) tall_reed: BlockId,
    pub(crate) flowers: Vec<BlockId>,
}

#[derive(Clone, Copy)]
pub(crate) struct VegSurface {
    pub(crate) ground_y: i32,
    pub(crate) water_depth: f32,
    pub(crate) slope: f32,
    pub(crate) biome: Biome,
    pub(crate) snow_eighths: u8,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_vegetation(
    seed: u32,
    chunk_coord: ChunkCoordinate,
    chunk: &mut MapChunk,
    col: &ChunkColumnData,
    flora: &FloraBlocks,
    mut sample_border: impl FnMut(i32, i32) -> VegSurface,
) {
    let base_x = chunk_coord.x * CHUNK_SIZE_I32;
    let base_y = chunk_coord.y * CHUNK_SIZE_I32;
    let base_z = chunk_coord.z * CHUNK_SIZE_I32;

    // Fast vertical skip: trees reach up to ~12 blocks above ground_y.
    if base_y > col.max_ground_y + 13 || base_y + CHUNK_SIZE_I32 <= col.min_ground_y {
        return;
    }

    const BORDER: i32 = 4;
    for i in -BORDER..(CHUNK_SIZE_I32 + BORDER) {
        let Some(wx) = base_x.checked_add(i) else {
            continue;
        };
        for j in -BORDER..(CHUNK_SIZE_I32 + BORDER) {
            let Some(wz) = base_z.checked_add(j) else {
                continue;
            };
            let surf = if (0..CHUNK_SIZE_I32).contains(&i) && (0..CHUNK_SIZE_I32).contains(&j) {
                let idx = (i as usize) * 32 + (j as usize);
                VegSurface {
                    ground_y: col.ground_y[idx],
                    water_depth: col.water_depth[idx],
                    slope: col.slope[idx],
                    biome: Biome::from_u8(col.biome[idx]),
                    snow_eighths: col.snow_eighths[idx],
                }
            } else {
                sample_border(wx, wz)
            };

            if surf.water_depth > 0.35 {
                continue;
            }
            let gy = surf.ground_y;
            if gy < base_y - 13 || gy > base_y + CHUNK_SIZE_I32 + 1 {
                continue;
            }

            let forest_density = fbm2(
                seed.wrapping_add(0x41c6_4e6d),
                wx as f32 * (1.0 / 260.0),
                wz as f32 * (1.0 / 260.0),
                2,
            );
            let roll = hash2_f32(seed.wrapping_add(0x1337_cafe), wx, wz);

            match surf.biome {
                Biome::TemperateForest | Biome::KarstValley => {
                    if surf.slope < 0.62 {
                        let grove = (forest_density * 0.5 + 0.5).max(0.0);
                        let tree_prob = (0.018 + grove * grove * 0.095)
                            * if surf.biome == Biome::KarstValley {
                                0.88
                            } else {
                                1.0
                            };
                        if roll < tree_prob && spacing_clear(seed, wx, wz, 2) {
                            make_maple_tree(seed, chunk_coord, chunk, wx, gy, wz, flora);
                            continue;
                        }
                    }
                    if surf.slope < 0.55 && surf.snow_eighths == 0 {
                        let grass_roll = hash2_f32(seed.wrapping_add(0x2468_ace0), wx, wz);
                        if grass_roll < 0.075 {
                            place_if_air(chunk_coord, chunk, wx, gy + 1, wz, flora.tall_grass);
                        } else if grass_roll > 0.968 && !flora.flowers.is_empty() {
                            let fi = (hash2(seed.wrapping_add(0x9876_5432), wx >> 3, wz >> 3)
                                as usize
                                + (hash2(seed.wrapping_add(0x1122_3344), wx, wz) as usize % 2))
                                % flora.flowers.len();
                            place_if_air(chunk_coord, chunk, wx, gy + 1, wz, flora.flowers[fi]);
                        }
                    }
                }
                Biome::BorealTaiga | Biome::SnowyAlpine => {
                    if surf.slope < 0.68 && gy < 128 {
                        let grove = (forest_density * 0.5 + 0.5).max(0.0);
                        let tree_prob = if surf.biome == Biome::BorealTaiga {
                            0.020 + grove * grove * 0.090
                        } else {
                            0.010 + grove * grove * 0.028
                        };
                        if roll < tree_prob && spacing_clear(seed, wx, wz, 2) {
                            make_pine_tree(seed, chunk_coord, chunk, wx, gy, wz, flora);
                        }
                    }
                }
                Biome::Meadow | Biome::Grassland => {
                    if surf.slope < 0.52 {
                        let tree_prob = 0.004 + (forest_density.max(0.0)) * 0.028;
                        if roll < tree_prob && spacing_clear(seed, wx, wz, 3) {
                            make_maple_tree(seed, chunk_coord, chunk, wx, gy, wz, flora);
                            continue;
                        }
                    }
                    if surf.slope < 0.55 && surf.snow_eighths == 0 {
                        let g_roll = hash2_f32(seed.wrapping_add(0x2468_ace0), wx, wz);
                        if g_roll < 0.085 {
                            place_if_air(chunk_coord, chunk, wx, gy + 1, wz, flora.tall_grass);
                        } else if g_roll > 0.945 && !flora.flowers.is_empty() {
                            let fi = (hash2(seed.wrapping_add(0x55aa_1234), wx >> 3, wz >> 3)
                                as usize)
                                % flora.flowers.len();
                            place_if_air(chunk_coord, chunk, wx, gy + 1, wz, flora.flowers[fi]);
                        }
                    }
                }
                Biome::Desert => {
                    if surf.slope < 0.45 && roll < 0.012 && spacing_clear(seed, wx, wz, 3) {
                        let h = 2 + (hash2(seed.wrapping_add(0x7777_8888), wx, wz) % 3) as i32;
                        for dy in 1..=h {
                            place_if_air(chunk_coord, chunk, wx, gy + dy, wz, flora.cactus);
                        }
                    }
                }
                Biome::Saltmarsh | Biome::SandyBeach => {
                    if surf.slope < 0.40 && surf.water_depth <= 0.15 {
                        let m_roll = hash2_f32(seed.wrapping_add(0x3141_5926), wx, wz);
                        if surf.biome == Biome::Saltmarsh && gy <= 2 && m_roll < 0.045 {
                            let h = 2 + (hash2(seed.wrapping_add(0x2718_2818), wx, wz) % 2) as i32;
                            for dy in 1..=h {
                                place_if_air(chunk_coord, chunk, wx, gy + dy, wz, flora.tall_reed);
                            }
                        } else if m_roll < 0.12 {
                            place_if_air(chunk_coord, chunk, wx, gy + 1, wz, flora.marsh_grass);
                        }
                    }
                }
                Biome::BareRock | Biome::KarstCliff | Biome::OceanFloor | Biome::VolcanicBarren => {
                    if surf.biome == Biome::KarstCliff
                        && surf.slope < 0.45
                        && gy > 18
                        && roll < 0.09
                    {
                        place_if_air(chunk_coord, chunk, wx, gy + 1, wz, flora.tall_grass);
                    }
                }
            }
        }
    }
}

/// Simple deterministic thinning check so trunks don't spawn jammed directly next to each other.
#[inline(always)]
fn spacing_clear(seed: u32, wx: i32, wz: i32, radius: i32) -> bool {
    let my = hash2(seed.wrapping_add(0xdead_beef), wx, wz);
    for dx in -radius..=radius {
        for dz in -radius..=radius {
            if dx == 0 && dz == 0 {
                continue;
            }
            if hash2(seed.wrapping_add(0xdead_beef), wx + dx, wz + dz) > my {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
fn place_if_air(
    chunk_coord: ChunkCoordinate,
    chunk: &mut MapChunk,
    wx: i32,
    wy: i32,
    wz: i32,
    block: BlockId,
) {
    let coord = BlockCoordinate::new(wx, wy, wz);
    if coord.chunk() == chunk_coord {
        let off = coord.offset();
        if chunk.get_block(off) == AIR_ID {
            chunk.set_block_no_ext(off, block);
        }
    }
}

#[inline(always)]
fn place_solid(
    chunk_coord: ChunkCoordinate,
    chunk: &mut MapChunk,
    wx: i32,
    wy: i32,
    wz: i32,
    block: BlockId,
) {
    let coord = BlockCoordinate::new(wx, wy, wz);
    if coord.chunk() == chunk_coord {
        chunk.set_block_no_ext(coord.offset(), block);
    }
}

fn make_maple_tree(
    seed: u32,
    chunk_coord: ChunkCoordinate,
    chunk: &mut MapChunk,
    wx: i32,
    gy: i32,
    wz: i32,
    flora: &FloraBlocks,
) {
    let height = 5 + (hash2(seed.wrapping_add(11), wx, wz) % 4) as i32; // 5..=8
    let crown_r = if height >= 7 { 3 } else { 2 };
    for h in 1..=(height - 1) {
        place_solid(chunk_coord, chunk, wx, gy + h, wz, flora.maple_tree);
    }
    let crown_start = height - 2;
    let crown_end = height + 1;
    for h in crown_start..=crown_end {
        let layer_r = if h == crown_end {
            (crown_r - 1).max(1)
        } else {
            crown_r
        };
        let r2 = layer_r * layer_r + 1;
        for dx in -layer_r..=layer_r {
            for dz in -layer_r..=layer_r {
                if dx == 0 && dz == 0 && h < height {
                    continue;
                }
                let d2 = dx * dx + dz * dz;
                if d2 > r2 {
                    continue;
                }
                // Trim occasional corner leaves deterministically for organic rounded crown.
                if d2 >= r2 - 1 && hash2_f32(seed.wrapping_add(19), wx + dx, wz + dz + h * 7) < 0.35
                {
                    continue;
                }
                place_if_air(
                    chunk_coord,
                    chunk,
                    wx + dx,
                    gy + h,
                    wz + dz,
                    flora.maple_leaves,
                );
            }
        }
    }
}

fn make_pine_tree(
    seed: u32,
    chunk_coord: ChunkCoordinate,
    chunk: &mut MapChunk,
    wx: i32,
    gy: i32,
    wz: i32,
    flora: &FloraBlocks,
) {
    let height = 7 + (hash2(seed.wrapping_add(23), wx, wz) % 5) as i32; // 7..=11
    let max_r = 2 + (hash2(seed.wrapping_add(29), wx, wz) % 2) as i32; // 2..=3
    for h in 1..height {
        place_solid(chunk_coord, chunk, wx, gy + h, wz, flora.pine_tree);
    }
    // Tiered needle whorls narrowing toward a pointed apex.
    for h in 3..=(height + 1) {
        let frac = (h - 3) as f32 / ((height - 1) as f32).max(1.0);
        let base_r = ((1.0 - frac) * (max_r as f32 + 0.6)).round() as i32;
        let tier_r = if (h % 2) == 0 && h < height {
            (base_r).max(1)
        } else {
            (base_r - 1).max(0)
        };
        if h == height + 1 {
            place_if_air(chunk_coord, chunk, wx, gy + h, wz, flora.pine_needles);
            continue;
        }
        for dx in -tier_r..=tier_r {
            for dz in -tier_r..=tier_r {
                if dx == 0 && dz == 0 && h < height {
                    continue;
                }
                if dx * dx + dz * dz > tier_r * tier_r + 1 {
                    continue;
                }
                place_if_air(
                    chunk_coord,
                    chunk,
                    wx + dx,
                    gy + h,
                    wz + dz,
                    flora.pine_needles,
                );
            }
        }
    }
}
