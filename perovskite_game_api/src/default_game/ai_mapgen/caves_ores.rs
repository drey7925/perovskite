// Stateful graph-based speleogenesis (CaveCell) and geologically-informed ore generation.

use std::f32::consts::TAU;
use std::sync::Arc;

use perovskite_core::block_id::special_block_defs::AIR_ID;
use perovskite_core::block_id::BlockId;
use perovskite_core::constants::{CHUNK_SIZE, CHUNK_SIZE_I32, CHUNK_SIZE_U8};
use perovskite_core::coordinates::{ChunkCoordinate, ChunkOffset};
use perovskite_server::game_state::game_map::MapChunk;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::fast_noise::{fbm2, hash2, hash3_f32, sample_coarse_9x9x9, value3_coarse_9x9x9};
use super::macro_sim::MacroSample;
use super::tectonics::Lithology;
use super::{ChunkColumnData, OreDefinition};

pub(crate) const CAVE_CELL_SIZE: i32 = 512;
const MAX_REACH: f32 = 155.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaveKind {
    KarstGallery,
    TectonicFissure,
    DeepTube,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CaveSegment {
    pub(crate) p0: [f32; 3],
    pub(crate) p1: [f32; 3],
    pub(crate) rx: f32,
    pub(crate) ry: f32,
    pub(crate) water_level: Option<f32>,
    pub(crate) kind: CaveKind,
}

pub(crate) struct CaveCell {
    pub(crate) segments: Vec<CaveSegment>,
    pub(crate) chunk_index: FxHashMap<ChunkCoordinate, SmallVec<[u32; 8]>>,
}

struct MiniRng {
    state: u64,
}
impl MiniRng {
    #[inline]
    fn new(seed: u32, a: i32, b: i32, salt: u32) -> Self {
        let lo = hash2(seed ^ salt, a, b) as u64;
        let hi = hash2(
            seed ^ salt.wrapping_add(0x9e37_79b9),
            a.wrapping_add(17),
            b.wrapping_sub(31),
        ) as u64;
        Self {
            state: ((hi << 32) | lo).max(1),
        }
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 16) as u32
    }
    #[inline]
    fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

impl CaveCell {
    pub(crate) fn generate(
        seed: u32,
        cx: i32,
        cz: i32,
        mut sample_macro: impl FnMut(f32, f32) -> MacroSample,
    ) -> Self {
        let base_x = (cx * CAVE_CELL_SIZE) as f32;
        let base_z = (cz * CAVE_CELL_SIZE) as f32;
        let center_x = base_x + (CAVE_CELL_SIZE as f32) * 0.5;
        let center_z = base_z + (CAVE_CELL_SIZE as f32) * 0.5;

        let mut rng = MiniRng::new(seed, cx, cz, 0xca7e_1234);
        let mut segments = Vec::with_capacity(96);

        let clamp_reach = |sx: f32, sz: f32, x: f32, z: f32| -> (f32, f32) {
            let dx = (x - sx).clamp(-MAX_REACH, MAX_REACH);
            let dz = (z - sz).clamp(-MAX_REACH, MAX_REACH);
            (sx + dx, sz + dz)
        };

        // 1. Deep exploration tubes (present everywhere, y in [-180, -24]).
        let num_deep = 5 + (rng.next_u32() % 4) as usize;
        for _ in 0..num_deep {
            let sx = base_x + rng.range(48.0, (CAVE_CELL_SIZE - 48) as f32);
            let sz = base_z + rng.range(48.0, (CAVE_CELL_SIZE - 48) as f32);
            let sy = rng.range(-148.0, -34.0);
            let mut yaw = rng.range(0.0, TAU);
            let mut pitch = rng.range(-0.22, 0.22);
            let mut cur = [sx, sy, sz];
            let steps = 7 + (rng.next_u32() % 6) as usize;
            for step in 0..steps {
                let seg_len = rng.range(16.0, 26.0);
                yaw += rng.range(-0.55, 0.55);
                pitch = (pitch + rng.range(-0.18, 0.18)).clamp(-0.42, 0.42);
                let cp = pitch.cos();
                let nx = cur[0] + yaw.cos() * cp * seg_len;
                let ny = (cur[1] + pitch.sin() * seg_len).clamp(-190.0, -22.0);
                let nz = cur[2] + yaw.sin() * cp * seg_len;
                let (nx, nz) = clamp_reach(sx, sz, nx, nz);

                let chamber = step == steps / 2 && rng.f32() < 0.45;
                let rx = if chamber {
                    rng.range(7.0, 11.5)
                } else {
                    rng.range(3.0, 5.2)
                };
                let ry = if chamber {
                    rng.range(5.5, 9.5)
                } else {
                    rng.range(2.6, 4.4)
                };

                segments.push(CaveSegment {
                    p0: cur,
                    p1: [nx, ny, nz],
                    rx,
                    ry,
                    water_level: None,
                    kind: CaveKind::DeepTube,
                });
                cur = [nx, ny, nz];

                // Occasional side branch.
                if step == 3 && rng.f32() < 0.55 {
                    let b_yaw = yaw + if rng.f32() < 0.5 { 1.1 } else { -1.1 };
                    let mut bcur = cur;
                    for _ in 0..3 {
                        let blen = rng.range(14.0, 22.0);
                        let by = (bcur[1] + rng.range(-5.0, 4.0)).clamp(-185.0, -24.0);
                        let (bx, bz) = clamp_reach(
                            sx,
                            sz,
                            bcur[0] + b_yaw.cos() * blen,
                            bcur[2] + b_yaw.sin() * blen,
                        );
                        segments.push(CaveSegment {
                            p0: bcur,
                            p1: [bx, by, bz],
                            rx: rng.range(2.6, 4.2),
                            ry: rng.range(2.4, 3.6),
                            water_level: None,
                            kind: CaveKind::DeepTube,
                        });
                        bcur = [bx, by, bz];
                    }
                }
            }
        }

        // 2. Karst galleries & vertical cenote chimneys in carbonate provinces.
        let center_m = sample_macro(center_x, center_z);
        let karst_samples = 4;
        for _ in 0..karst_samples {
            let sx = base_x + rng.range(40.0, (CAVE_CELL_SIZE - 40) as f32);
            let sz = base_z + rng.range(40.0, (CAVE_CELL_SIZE - 40) as f32);
            let m = sample_macro(sx, sz);
            if m.lithology != Lithology::CarbonateKarst || m.height < 6.0 {
                continue;
            }
            let wt = m.water_table.clamp(-14.0, 8.0);
            let mut cur = [sx, wt + rng.range(-1.5, 4.5), sz];
            let mut yaw = rng.range(0.0, TAU);
            let steps = 6 + (rng.next_u32() % 5) as usize;
            for step in 0..steps {
                let seg_len = rng.range(18.0, 28.0);
                yaw += rng.range(-0.48, 0.48);
                let dy = rng.range(-2.2, 2.2);
                let (nx, nz) = clamp_reach(
                    sx,
                    sz,
                    cur[0] + yaw.cos() * seg_len,
                    cur[2] + yaw.sin() * seg_len,
                );
                let lo = wt - 3.0;
                let hi = (m.height - 6.0).max(lo);
                let ny = (cur[1] + dy).clamp(lo, hi);
                let rx = rng.range(4.2, 8.2);
                let ry = rng.range(3.8, 7.2);
                let flooded = if ny - ry < wt && m.water_depth < 0.25 {
                    Some(wt.floor())
                } else {
                    None
                };
                segments.push(CaveSegment {
                    p0: cur,
                    p1: [nx, ny, nz],
                    rx,
                    ry,
                    water_level: flooded,
                    kind: CaveKind::KarstGallery,
                });
                cur = [nx, ny, nz];

                // Occasional vertical doline shaft up toward the karst plateau.
                if step == 2 && rng.f32() < 0.35 && m.height > wt + 12.0 && m.water_depth < 0.2 {
                    let top_m = sample_macro(cur[0], cur[2]);
                    if top_m.water_depth < 0.2 && top_m.height > cur[1] + 10.0 {
                        segments.push(CaveSegment {
                            p0: cur,
                            p1: [
                                cur[0] + rng.range(-3.0, 3.0),
                                top_m.height - 2.0,
                                cur[2] + rng.range(-3.0, 3.0),
                            ],
                            rx: rng.range(3.2, 5.2),
                            ry: rng.range(3.2, 5.2),
                            water_level: None,
                            kind: CaveKind::KarstGallery,
                        });
                    }
                }
            }
        }

        // 3. Tectonic fissures in uplifted / mountain / volcanic zones.
        if center_m.uplift > 22.0 || center_m.lithology == Lithology::VolcanicProvince {
            let num_fissures = 2 + (rng.next_u32() % 2) as usize;
            for _ in 0..num_fissures {
                let sx = base_x + rng.range(64.0, (CAVE_CELL_SIZE - 64) as f32);
                let sz = base_z + rng.range(64.0, (CAVE_CELL_SIZE - 64) as f32);
                let m = sample_macro(sx, sz);
                if m.uplift < 18.0 && m.lithology != Lithology::VolcanicProvince {
                    continue;
                }
                let start_y = (m.height - 14.0).clamp(-100.0, 42.0);
                let mut cur = [sx, start_y, sz];
                let strike_yaw = rng.range(0.0, TAU);
                for _ in 0..6 {
                    let seg_len = rng.range(18.0, 26.0);
                    let yaw = strike_yaw + rng.range(-0.25, 0.25);
                    let (nx, nz) = clamp_reach(
                        sx,
                        sz,
                        cur[0] + yaw.cos() * seg_len,
                        cur[2] + yaw.sin() * seg_len,
                    );
                    let ny = (cur[1] - rng.range(6.0, 14.0)).max(-160.0);
                    segments.push(CaveSegment {
                        p0: cur,
                        p1: [nx, ny, nz],
                        rx: rng.range(2.4, 4.0),
                        ry: rng.range(6.5, 11.5),
                        water_level: None,
                        kind: CaveKind::TectonicFissure,
                    });
                    cur = [nx, ny, nz];
                }
            }
        }

        // Build spatial chunk index for O(1) lookup during fill_chunk.
        let mut chunk_index: FxHashMap<ChunkCoordinate, SmallVec<[u32; 8]>> = FxHashMap::default();
        for (si, seg) in segments.iter().enumerate() {
            let pad_x = seg.rx + 2.5;
            let pad_y = seg.ry + 2.5;
            let min_x = seg.p0[0].min(seg.p1[0]) - pad_x;
            let max_x = seg.p0[0].max(seg.p1[0]) + pad_x;
            let min_y = seg.p0[1].min(seg.p1[1]) - pad_y;
            let max_y = seg.p0[1].max(seg.p1[1]) + pad_y;
            let min_z = seg.p0[2].min(seg.p1[2]) - pad_x;
            let max_z = seg.p0[2].max(seg.p1[2]) + pad_x;

            let cx0 = (min_x / CHUNK_SIZE as f32).floor() as i32;
            let cx1 = (max_x / CHUNK_SIZE as f32).floor() as i32;
            let cy0 = (min_y / CHUNK_SIZE as f32).floor() as i32;
            let cy1 = (max_y / CHUNK_SIZE as f32).floor() as i32;
            let cz0 = (min_z / CHUNK_SIZE as f32).floor() as i32;
            let cz1 = (max_z / CHUNK_SIZE as f32).floor() as i32;

            for czz in cz0..=cz1 {
                for cyy in cy0..=cy1 {
                    for cxx in cx0..=cx1 {
                        chunk_index
                            .entry(ChunkCoordinate::new(cxx, cyy, czz))
                            .or_default()
                            .push(si as u32);
                    }
                }
            }
        }

        Self {
            segments,
            chunk_index,
        }
    }
}

pub(crate) struct OreBlocks {
    pub(crate) coal: Option<(BlockId, OreDefinition)>,
    pub(crate) iron: Option<(BlockId, OreDefinition)>,
    pub(crate) gold: Option<(BlockId, OreDefinition)>,
    pub(crate) diamond: Option<(BlockId, OreDefinition)>,
    pub(crate) custom: Vec<(BlockId, OreDefinition)>,
}

/// Apply caves and geological ores to `chunk`.
/// `sand_id` and `desert_sand_id` are protected against being left floating over carved caves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_caves_and_ores(
    seed: u32,
    coord: ChunkCoordinate,
    chunk: &mut MapChunk,
    col: &ChunkColumnData,
    ore_blocks: &OreBlocks,
    stone_id: BlockId,
    desert_stone_id: BlockId,
    sand_id: BlockId,
    desert_sand_id: BlockId,
    water_id: BlockId,
    limestone_ids: [BlockId; 3],
    obsidian_id: BlockId,
    mut get_cave_cell: impl FnMut(i32, i32) -> Arc<CaveCell>,
) {
    let base_x = coord.x * CHUNK_SIZE_I32;
    let base_y = coord.y * CHUNK_SIZE_I32;
    let base_z = coord.z * CHUNK_SIZE_I32;

    if base_y >= col.max_ground_y + 2 {
        return;
    }

    // Collect relevant cave segments from the 3x3 neighborhood of CaveCells (only if within reach).
    let cell_x0 = ((base_x as f32 - MAX_REACH) / CAVE_CELL_SIZE as f32).floor() as i32;
    let cell_x1 =
        (((base_x + CHUNK_SIZE_I32) as f32 + MAX_REACH) / CAVE_CELL_SIZE as f32).floor() as i32;
    let cell_z0 = ((base_z as f32 - MAX_REACH) / CAVE_CELL_SIZE as f32).floor() as i32;
    let cell_z1 =
        (((base_z + CHUNK_SIZE_I32) as f32 + MAX_REACH) / CAVE_CELL_SIZE as f32).floor() as i32;

    let mut segs: SmallVec<[CaveSegment; 16]> = SmallVec::new();
    for cz in cell_z0..=cell_z1 {
        for cx in cell_x0..=cell_x1 {
            let cell = get_cave_cell(cx, cz);
            if let Some(indices) = cell.chunk_index.get(&coord) {
                for &si in indices {
                    segs.push(cell.segments[si as usize]);
                }
            }
        }
    }

    // Bitmask of carved proximity (1 bit per voxel, 4 KiB on stack) for ore cave_bias_effect.
    let mut cave_prox = [0u32; CHUNK_SIZE * CHUNK_SIZE];
    let any_caves = !segs.is_empty();

    if any_caves {
        let rough = value3_coarse_9x9x9(
            seed.wrapping_add(0xcafe_babe),
            base_x,
            base_y,
            base_z,
            1.0 / 9.0,
        );

        let is_replaceable_rock = |b: BlockId| -> bool {
            b == stone_id
                || b == desert_stone_id
                || b == obsidian_id
                || b == limestone_ids[0]
                || b == limestone_ids[1]
                || b == limestone_ids[2]
        };

        for seg in &segs {
            let ax = seg.p1[0] - seg.p0[0];
            let ay = seg.p1[1] - seg.p0[1];
            let az = seg.p1[2] - seg.p0[2];
            let len_sq = (ax * ax + ay * ay + az * az).max(1e-4);
            let inv_rx_sq = 1.0 / (seg.rx * seg.rx);
            let inv_ry_sq = 1.0 / (seg.ry * seg.ry);

            let pad_x = seg.rx + 2.5;
            let pad_y = seg.ry + 2.5;
            let lx0 = ((seg.p0[0].min(seg.p1[0]) - pad_x) as i32 - base_x).clamp(0, 31) as u8;
            let lx1 = ((seg.p0[0].max(seg.p1[0]) + pad_x) as i32 - base_x).clamp(0, 31) as u8;
            let ly0 = ((seg.p0[1].min(seg.p1[1]) - pad_y) as i32 - base_y).clamp(0, 31) as u8;
            let ly1 = ((seg.p0[1].max(seg.p1[1]) + pad_y) as i32 - base_y).clamp(0, 31) as u8;
            let lz0 = ((seg.p0[2].min(seg.p1[2]) - pad_x) as i32 - base_z).clamp(0, 31) as u8;
            let lz1 = ((seg.p0[2].max(seg.p1[2]) + pad_x) as i32 - base_z).clamp(0, 31) as u8;

            for lx in lx0..=lx1 {
                let wx = (base_x + lx as i32) as f32 + 0.5;
                for lz in lz0..=lz1 {
                    let wz = (base_z + lz as i32) as f32 + 0.5;
                    let col_idx = (lx as usize) * CHUNK_SIZE + (lz as usize);
                    let ground_y = col.ground_y[col_idx];
                    let has_surface_water = col.water_depth[col_idx] > 0.2;

                    for ly in ly0..=ly1 {
                        let wy = base_y + ly as i32;
                        // Keep a solid rock roof under surface water bodies and avoid leaving floating sand.
                        if has_surface_water && wy > ground_y - 6 {
                            continue;
                        }
                        if wy > ground_y + 1 {
                            continue;
                        }

                        let wyf = wy as f32 + 0.5;
                        let px = wx - seg.p0[0];
                        let py = wyf - seg.p0[1];
                        let pz = wz - seg.p0[2];
                        let t = ((px * ax + py * ay + pz * az) / len_sq).clamp(0.0, 1.0);
                        let dx = px - t * ax;
                        let dy = py - t * ay;
                        let dz = pz - t * az;

                        let d_norm = (dx * dx + dz * dz) * inv_rx_sq + (dy * dy) * inv_ry_sq;
                        let warp = sample_coarse_9x9x9(&rough, lx, ly, lz) * 0.34;
                        let d_warped = d_norm + warp;

                        if d_warped < 1.35 {
                            cave_prox[col_idx] |= 1u32 << (ly as u32);
                        }
                        if d_warped >= 1.0 {
                            continue;
                        }

                        let off = ChunkOffset {
                            x: lx,
                            y: ly,
                            z: lz,
                        };
                        let cur = chunk.get_block(off);
                        // Protect falling sand/desert sand and surface water.
                        if cur == AIR_ID
                            || cur == water_id
                            || cur == sand_id
                            || cur == desert_sand_id
                        {
                            continue;
                        }
                        if !is_replaceable_rock(cur) && seg.kind != CaveKind::KarstGallery {
                            continue;
                        }
                        // Don't carve out block immediately supporting sand/desert_sand.
                        if ly < 31 {
                            let above = chunk.get_block(ChunkOffset {
                                x: lx,
                                y: ly + 1,
                                z: lz,
                            });
                            if above == sand_id || above == desert_sand_id {
                                continue;
                            }
                        } else if wy == ground_y - 1 || wy == ground_y {
                            // At chunk top border, avoid removing support under surface sand.
                            continue;
                        }

                        let fill = if let Some(wl) = seg.water_level {
                            if (wy as f32) <= wl && wy <= ground_y - 6 {
                                water_id
                            } else {
                                AIR_ID
                            }
                        } else {
                            AIR_ID
                        };
                        chunk.set_block_no_ext(off, fill);
                    }
                }
            }
        }
    }

    // Geological ore generation (only if chunk intersects bedrock).
    if base_y >= col.max_ground_y - 2 {
        return;
    }

    // 1. Coal: folded sub-horizontal sedimentary seams (enriched in SedimentaryBasin).
    if let Some((coal_id, ref def)) = ore_blocks.coal {
        let coal_seed = seed.wrapping_add(0x1010_2020);
        for lx in 0..CHUNK_SIZE_U8 {
            let wx = base_x + lx as i32;
            for lz in 0..CHUNK_SIZE_U8 {
                let wz = base_z + lz as i32;
                let col_idx = (lx as usize) * CHUNK_SIZE + (lz as usize);
                let ground_y = col.ground_y[col_idx];
                if base_y > ground_y - 3 {
                    continue;
                }
                let is_sed = col.lithology[col_idx] == Lithology::SedimentaryBasin as u8;
                let lens = fbm2(
                    coal_seed,
                    wx as f32 * (1.0 / 54.0),
                    wz as f32 * (1.0 / 54.0),
                    2,
                );
                let threshold = if is_sed { 0.08 } else { 0.28 };
                if lens < threshold {
                    continue;
                }
                let fold = col.strata_fold[col_idx];
                // Folded organic sedimentary seam horizons (~32m period).
                for ly in 0..CHUNK_SIZE_U8 {
                    let wy = base_y + ly as i32;
                    if wy > ground_y - 4 {
                        break;
                    }
                    let depth = (ground_y - wy) as f64;
                    let seam_phase = (wy as f32 + fold * 16.0).rem_euclid(34.0);
                    if seam_phase < 2.2 {
                        let near_cave = (cave_prox[col_idx] & (1u32 << (ly as u32))) != 0;
                        let cutoff = def.noise_cutoff.clamped_sample(depth).unwrap_or(0.55)
                            - if near_cave {
                                def.cave_bias_effect * 0.25
                            } else {
                                0.0
                            };
                        let r = hash3_f32(coal_seed.wrapping_add(7), wx, wy, wz) as f64;
                        if r > cutoff {
                            let off = ChunkOffset {
                                x: lx,
                                y: ly,
                                z: lz,
                            };
                            if chunk.get_block(off) == stone_id {
                                chunk.set_block_no_ext(off, coal_id);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Iron: stratified lenses and veinlets (enriched near caves & granitic shields).
    if let Some((iron_id, ref def)) = ore_blocks.iron {
        place_vein_clusters(
            seed.wrapping_add(0x3030_4040),
            coord,
            chunk,
            col,
            stone_id,
            iron_id,
            def,
            &cave_prox,
            2,
            2.6,
            1.4,
            |lith| {
                if lith == Lithology::GraniticShield {
                    1.35
                } else {
                    1.0
                }
            },
            -99999,
            160,
        );
    }

    // 3. Gold: deep hydrothermal fault veins (y < -12, enriched in uplift/volcanic zones).
    if let Some((gold_id, ref def)) = ore_blocks.gold {
        if base_y < -8 {
            place_vein_clusters(
                seed.wrapping_add(0x5050_6060),
                coord,
                chunk,
                col,
                stone_id,
                gold_id,
                def,
                &cave_prox,
                2,
                1.8,
                2.2,
                |lith| {
                    if lith == Lithology::VolcanicProvince {
                        1.5
                    } else {
                        1.0
                    }
                },
                -99999,
                -10,
            );
        }
    }

    // 4. Diamond: deep kimberlite pipes (y < -72, ancient granitic shields).
    if let Some((diamond_id, ref def)) = ore_blocks.diamond {
        if base_y < -64 {
            place_vein_clusters(
                seed.wrapping_add(0x7070_8080),
                coord,
                chunk,
                col,
                stone_id,
                diamond_id,
                def,
                &cave_prox,
                1,
                1.3,
                3.4,
                |lith| {
                    if lith == Lithology::GraniticShield {
                        1.6
                    } else {
                        0.6
                    }
                },
                -99999,
                -68,
            );
        }
    }

    // 5. Any additional custom OreDefinitions registered by mods/plugins.
    for (idx, (ore_id, ref def)) in ore_blocks.custom.iter().enumerate() {
        place_vein_clusters(
            seed.wrapping_add(0x9000_0000)
                .wrapping_add(idx as u32 * 997),
            coord,
            chunk,
            col,
            stone_id,
            *ore_id,
            def,
            &cave_prox,
            2,
            2.0,
            1.6,
            |_| 1.0,
            -99999,
            160,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn place_vein_clusters(
    seed: u32,
    coord: ChunkCoordinate,
    chunk: &mut MapChunk,
    col: &ChunkColumnData,
    stone_id: BlockId,
    ore_id: BlockId,
    def: &OreDefinition,
    cave_prox: &[u32; CHUNK_SIZE * CHUNK_SIZE],
    max_clusters: u32,
    r_xz: f32,
    r_y: f32,
    lith_mult: impl Fn(Lithology) -> f32,
    min_y: i32,
    max_y: i32,
) {
    let base_x = coord.x * CHUNK_SIZE_I32;
    let base_y = coord.y * CHUNK_SIZE_I32;
    let base_z = coord.z * CHUNK_SIZE_I32;

    for ci in 0..max_clusters {
        let s = seed.wrapping_add(ci.wrapping_mul(0x9e37_79b9));
        let lx = (hash3_f32(s, coord.x, coord.y, coord.z) * 28.0 + 2.0) as i32;
        let ly = (hash3_f32(s.wrapping_add(1), coord.x, coord.y, coord.z) * 28.0 + 2.0) as i32;
        let lz = (hash3_f32(s.wrapping_add(2), coord.x, coord.y, coord.z) * 28.0 + 2.0) as i32;
        let wy = base_y + ly;
        if wy < min_y || wy > max_y {
            continue;
        }
        let col_idx = (lx as usize) * CHUNK_SIZE + (lz as usize);
        let ground_y = col.ground_y[col_idx];
        if wy > ground_y - 3 {
            continue;
        }
        let lith = Lithology::from_u8(col.lithology[col_idx]);
        let near_cave = (cave_prox[col_idx] & (1u32 << (ly as u32))) != 0;
        let depth = (ground_y - wy) as f64;
        let mut cutoff = def.noise_cutoff.clamped_sample(depth).unwrap_or(0.65);
        if near_cave {
            cutoff -= def.cave_bias_effect * 0.25;
        }
        let prob = ((1.0 - cutoff).clamp(0.05, 0.95) as f32) * lith_mult(lith);
        if hash3_f32(s.wrapping_add(3), coord.x, coord.y, coord.z) > prob {
            continue;
        }

        let rx_i = r_xz.ceil() as i32;
        let ry_i = r_y.ceil() as i32;
        for dx in -rx_i..=rx_i {
            let x = lx + dx;
            if !(0..32).contains(&x) {
                continue;
            }
            for dz in -rx_i..=rx_i {
                let z = lz + dz;
                if !(0..32).contains(&z) {
                    continue;
                }
                for dy in -ry_i..=ry_i {
                    let y = ly + dy;
                    if !(0..32).contains(&y) {
                        continue;
                    }
                    let d = (dx as f32 / r_xz).powi(2)
                        + (dz as f32 / r_xz).powi(2)
                        + (dy as f32 / r_y).powi(2);
                    if d <= 1.0
                        && hash3_f32(s.wrapping_add(11), base_x + x, base_y + y, base_z + z) < 0.72
                    {
                        let off = ChunkOffset {
                            x: x as u8,
                            y: y as u8,
                            z: z as u8,
                        };
                        if chunk.get_block(off) == stone_id {
                            chunk.set_block_no_ext(off, ore_id);
                        }
                    }
                }
            }
        }
    }
}
