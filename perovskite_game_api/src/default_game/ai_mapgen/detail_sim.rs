// Stateful 512x512 detail geomorphology tile (4m cells, 96m halo):
// lithology-specific micro-relief, local D8 river carving with bank containment,
// slope/aspect, soil depth, and physical snow accumulation.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use super::fast_noise::{clamp01, fbm2, lerp, ridged2, smootherstep01, smoothstep, worley2_f1_f2};
use super::macro_sim::{MacroSample, MacroTile, M_BLEND, M_SIZE_BLOCKS, Q_MACRO_RIVER};
use super::tectonics::Lithology;

pub(crate) const D_CELL: f32 = 4.0;
pub(crate) const D_INNER: usize = 128; // 512m owned domain
pub(crate) const D_HALO: usize = 24; // 96m halo
pub(crate) const D_GRID: usize = D_INNER + 2 * D_HALO; // 176
pub(crate) const D_SIZE_BLOCKS: f32 = (D_INNER as f32) * D_CELL; // 512.0
pub(crate) const D_BLEND: f32 = 32.0; // 1 chunk seamless cross-fade

const Q_DETAIL_RIVER: f32 = Q_MACRO_RIVER * 0.55;
const D8_DX: [isize; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];
const D8_DZ: [isize; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];
const D8_DIST: [f32; 8] = [
    1.414_213_5 * D_CELL,
    D_CELL,
    1.414_213_5 * D_CELL,
    D_CELL,
    D_CELL,
    1.414_213_5 * D_CELL,
    D_CELL,
    1.414_213_5 * D_CELL,
];

#[inline(always)]
fn f32_to_sortable_u32(v: f32) -> u32 {
    let bits = if v.is_nan() {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    };
    let mask = ((bits as i32) >> 31) as u32 | 0x8000_0000;
    bits ^ mask
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DetailSample {
    pub(crate) height: f32,
    pub(crate) water_surface: f32,
    pub(crate) water_depth: f32,
    pub(crate) water_table: f32,
    pub(crate) slope: f32,
    pub(crate) soil_depth: f32,
    pub(crate) snow_eighths: f32,
    pub(crate) precipitation: f32,
    pub(crate) temperature: f32,
    pub(crate) discharge: f32,
    pub(crate) lithology: Lithology,
}

pub(crate) struct DetailTile {
    pub(crate) origin_x: f32,
    pub(crate) origin_z: f32,
    pub(crate) height: Vec<f32>,
    pub(crate) water_surface: Vec<f32>,
    pub(crate) water_depth: Vec<f32>,
    pub(crate) water_table: Vec<f32>,
    pub(crate) slope: Vec<f32>,
    pub(crate) soil_depth: Vec<f32>,
    pub(crate) snow_eighths: Vec<f32>,
    pub(crate) precipitation: Vec<f32>,
    pub(crate) temperature: Vec<f32>,
    pub(crate) discharge: Vec<f32>,
    pub(crate) lithology: Vec<u8>,
}

/// Fast local cache of the 1..4 `MacroTile`s overlapping a `DetailTile`.
struct LocalMacroSampler {
    tiles: Vec<((i32, i32), Arc<MacroTile>)>,
}

impl LocalMacroSampler {
    fn new(
        min_x: f32,
        min_z: f32,
        max_x: f32,
        max_z: f32,
        get_macro: &mut impl FnMut(i32, i32) -> Arc<MacroTile>,
    ) -> Self {
        let tx0 = ((min_x - M_BLEND) / M_SIZE_BLOCKS).floor() as i32;
        let tx1 = ((max_x + M_BLEND) / M_SIZE_BLOCKS).floor() as i32;
        let tz0 = ((min_z - M_BLEND) / M_SIZE_BLOCKS).floor() as i32;
        let tz1 = ((max_z + M_BLEND) / M_SIZE_BLOCKS).floor() as i32;
        let mut tiles = Vec::with_capacity(((tx1 - tx0 + 1) * (tz1 - tz0 + 1)) as usize);
        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                tiles.push(((tx, tz), get_macro(tx, tz)));
            }
        }
        Self { tiles }
    }

    #[inline]
    fn get_tile(&self, tx: i32, tz: i32) -> &MacroTile {
        for (coord, tile) in &self.tiles {
            if *coord == (tx, tz) {
                return tile;
            }
        }
        &self.tiles[0].1
    }

    #[inline]
    fn sample(&self, wx: f32, wz: f32) -> MacroSample {
        let tx = (wx / M_SIZE_BLOCKS).floor() as i32;
        let tz = (wz / M_SIZE_BLOCKS).floor() as i32;
        let lx = wx - tx as f32 * M_SIZE_BLOCKS;
        let lz = wz - tz as f32 * M_SIZE_BLOCKS;

        let dx_tile = if lx < M_BLEND {
            Some((tx - 1, 0.5 + 0.5 * (lx / M_BLEND)))
        } else if lx > M_SIZE_BLOCKS - M_BLEND {
            Some((tx + 1, 0.5 + 0.5 * ((M_SIZE_BLOCKS - lx) / M_BLEND)))
        } else {
            None
        };
        let dz_tile = if lz < M_BLEND {
            Some((tz - 1, 0.5 + 0.5 * (lz / M_BLEND)))
        } else if lz > M_SIZE_BLOCKS - M_BLEND {
            Some((tz + 1, 0.5 + 0.5 * ((M_SIZE_BLOCKS - lz) / M_BLEND)))
        } else {
            None
        };

        let c = self.get_tile(tx, tz).sample_bilinear(wx, wz);
        match (dx_tile, dz_tile) {
            (None, None) => c,
            (Some((ntx, w)), None) => {
                let nx = self.get_tile(ntx, tz).sample_bilinear(wx, wz);
                super::macro_sim::lerp_macro(nx, c, smootherstep01(w))
            }
            (None, Some((ntz, w))) => {
                let nz = self.get_tile(tx, ntz).sample_bilinear(wx, wz);
                super::macro_sim::lerp_macro(nz, c, smootherstep01(w))
            }
            (Some((ntx, wx_k)), Some((ntz, wz_k))) => {
                let nx = self.get_tile(ntx, tz).sample_bilinear(wx, wz);
                let nz = self.get_tile(tx, ntz).sample_bilinear(wx, wz);
                let nxz = self.get_tile(ntx, ntz).sample_bilinear(wx, wz);
                let tx_s = smootherstep01(wx_k);
                let tz_s = smootherstep01(wz_k);
                let row0 = super::macro_sim::lerp_macro(nx, c, tx_s);
                let row1 = super::macro_sim::lerp_macro(nxz, nz, tx_s);
                super::macro_sim::lerp_macro(row1, row0, tz_s)
            }
        }
    }
}

/// Fast analytic micro-relief offset matching DetailTile for consistent `far_mesh_estimate`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn micro_relief_offset(
    seed: u32,
    wx: f32,
    wz: f32,
    macro_h: f32,
    ocean_mask: f32,
    lake_mask: f32,
    precip: f32,
    uplift: f32,
    lith_weights: [f32; 4],
) -> f32 {
    let land_fade = smoothstep(0.0, 4.0, macro_h)
        * (1.0 - ocean_mask.clamp(0.0, 1.0))
        * (1.0 - lake_mask.clamp(0.0, 1.0));
    if land_fade <= 1e-4 {
        return 0.0;
    }

    let s = seed.wrapping_add(0x85eb_ca6b);
    let base_fine = fbm2(s, wx * (1.0 / 64.0), wz * (1.0 / 64.0), 2) * 3.8;

    let mut extra = 0.0f32;
    if lith_weights[0] > 1e-3 {
        let crag = ridged2(s.wrapping_add(7), wx * (1.0 / 52.0), wz * (1.0 / 52.0));
        let uplift_amp = clamp01(uplift / 60.0);
        extra += lith_weights[0] * (base_fine * 1.2 + (crag - 0.35) * (4.0 + 13.0 * uplift_amp));
    }
    if lith_weights[1] > 1e-3 {
        let karst_relief = if precip > 0.25 && macro_h > 1.5 {
            let warp_x = fbm2(
                s.wrapping_add(13),
                wx * (1.0 / 140.0),
                wz * (1.0 / 140.0),
                2,
            ) * 40.0;
            let warp_z = fbm2(
                s.wrapping_add(17),
                wx * (1.0 / 140.0),
                wz * (1.0 / 140.0),
                2,
            ) * 40.0;
            let (f1, _) = worley2_f1_f2(
                s.wrapping_add(19),
                (wx + warp_x) * (1.0 / 110.0),
                (wz + warp_z) * (1.0 / 110.0),
                0.72,
            );
            let clump = smoothstep(
                -0.10,
                0.45,
                fbm2(
                    s.wrapping_add(29),
                    wx * (1.0 / 360.0),
                    wz * (1.0 / 360.0),
                    2,
                ),
            );
            let cone = smoothstep(0.52, 0.12, f1);
            let doline = if f1 < 0.13 && clump > 0.65 {
                -4.5 * (1.0 - f1 / 0.13)
            } else {
                0.0
            };
            let moist = smoothstep(0.25, 0.55, precip);
            let tower_h = (cone * clump * 28.0 - 2.5 * clump) * moist + doline;
            base_fine * 0.45 + tower_h
        } else {
            base_fine * 0.75
        };
        extra += lith_weights[1] * karst_relief;
    }
    if lith_weights[2] > 1e-3 {
        let h_mod = macro_h + base_fine * 1.5;
        let step = 8.0f32;
        let phase = (h_mod / step).fract();
        let p = if phase < 0.0 { phase + 1.0 } else { phase };
        let terrace = ((p - 0.5) * 4.2).tanh() * 0.5;
        let elev_fade = smoothstep(10.0, 32.0, macro_h);
        extra += lith_weights[2] * (base_fine * 0.95 - (p - 0.5 - terrace) * 4.0 * elev_fade);
    }
    if lith_weights[3] > 1e-3 {
        let ridge = ridged2(s.wrapping_add(31), wx * (1.0 / 68.0), wz * (1.0 / 68.0));
        let stepped = (ridge * 4.0).floor() / 4.0;
        extra += lith_weights[3] * (base_fine * 1.1 + (lerp(ridge, stepped, 0.4) - 0.35) * 10.0);
    }

    extra * land_fade
}

impl DetailTile {
    #[inline(always)]
    fn idx(gx: usize, gz: usize) -> usize {
        gz * D_GRID + gx
    }

    pub(crate) fn generate(
        seed: u32,
        dx: i32,
        dz: i32,
        mut get_macro: impl FnMut(i32, i32) -> Arc<MacroTile>,
    ) -> Self {
        let len = D_GRID * D_GRID;
        let origin_x = (dx as f32 * D_INNER as f32 - D_HALO as f32) * D_CELL;
        let origin_z = (dz as f32 * D_INNER as f32 - D_HALO as f32) * D_CELL;
        let max_x = origin_x + (D_GRID as f32) * D_CELL;
        let max_z = origin_z + (D_GRID as f32) * D_CELL;

        let macro_sampler =
            LocalMacroSampler::new(origin_x, origin_z, max_x, max_z, &mut get_macro);

        let mut height = vec![0.0f32; len];
        let mut macro_h = vec![0.0f32; len];
        let mut ocean_mask = vec![0.0f32; len];
        let mut lake_mask = vec![0.0f32; len];
        let mut lake_surface = vec![0.0f32; len];
        let mut water_table = vec![0.0f32; len];
        let mut macro_q = vec![0.0f32; len];
        let mut precipitation = vec![0.0f32; len];
        let mut temperature = vec![0.0f32; len];
        let mut sediment = vec![0.0f32; len];
        let mut lithology = vec![0u8; len];

        for gz in 0..D_GRID {
            let wz = origin_z + gz as f32 * D_CELL;
            for gx in 0..D_GRID {
                let wx = origin_x + gx as f32 * D_CELL;
                let i = Self::idx(gx, gz);
                let m = macro_sampler.sample(wx, wz);

                let micro = micro_relief_offset(
                    seed,
                    wx,
                    wz,
                    m.height,
                    m.ocean_mask,
                    m.lake_mask,
                    m.precipitation,
                    m.uplift,
                    m.lith_weights,
                );
                let h = m.height + micro;

                height[i] = h;
                macro_h[i] = m.height;
                ocean_mask[i] = m.ocean_mask;
                lake_mask[i] = m.lake_mask;
                lake_surface[i] = m.lake_surface;
                water_table[i] = m.water_table;
                macro_q[i] = m.discharge;
                precipitation[i] = m.precipitation;
                temperature[i] = m.temperature;
                sediment[i] = m.sediment;
                lithology[i] = m.lithology as u8;
            }
        }

        // Local Priority-Flood + D8 routing along exact 4m valley floors.
        let mut filled = vec![0.0f32; len];
        let mut visited = vec![false; len];
        let mut topo_order = Vec::with_capacity(len);
        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(D_GRID * 6);

        for gz in 0..D_GRID {
            for gx in 0..D_GRID {
                let on_edge = gx == 0 || gz == 0 || gx == D_GRID - 1 || gz == D_GRID - 1;
                let i = Self::idx(gx, gz);
                let is_sea = ocean_mask[i] > 0.5 && height[i] <= 0.0;
                if on_edge || is_sea {
                    visited[i] = true;
                    let fh = if is_sea { 0.0 } else { height[i].max(-75.0) };
                    filled[i] = fh;
                    heap.push(Reverse((f32_to_sortable_u32(fh), i as u32)));
                }
            }
        }

        const EPS: f32 = 1e-3;
        while let Some(Reverse((_, u_u32))) = heap.pop() {
            topo_order.push(u_u32);
            let u = u_u32 as usize;
            let fh_u = filled[u];
            let gx = (u % D_GRID) as isize;
            let gz = (u / D_GRID) as isize;
            for dir in 0..8 {
                let nx = gx + D8_DX[dir];
                let nz = gz + D8_DZ[dir];
                if nx < 0 || nx >= D_GRID as isize || nz < 0 || nz >= D_GRID as isize {
                    continue;
                }
                let v = Self::idx(nx as usize, nz as usize);
                if visited[v] {
                    continue;
                }
                visited[v] = true;
                let fh_v = height[v].max(fh_u + EPS);
                filled[v] = fh_v;
                heap.push(Reverse((f32_to_sortable_u32(fh_v), v as u32)));
            }
        }

        // Seed river discharge cleanly from macro river corridors.
        let mut receiver = vec![u32::MAX; len];
        let mut discharge = vec![0.0f32; len];
        for i in 0..len {
            let is_corridor = macro_q[i] >= Q_MACRO_RIVER * 0.65
                && macro_h[i] > 0.8
                && ocean_mask[i] < 0.3
                && lake_mask[i] < 0.3;
            discharge[i] = if is_corridor {
                macro_q[i] * 0.09
            } else {
                precipitation[i] * 0.03
            };
        }

        for &u_u32 in topo_order.iter().rev() {
            let u = u_u32 as usize;
            let gx = (u % D_GRID) as isize;
            let gz = (u / D_GRID) as isize;
            if gx == 0 || gz == 0 || gx == D_GRID as isize - 1 || gz == D_GRID as isize - 1 {
                continue;
            }
            let fh_u = filled[u];
            let mut best_slope = 0.0f32;
            let mut best_v = u32::MAX;
            for dir in 0..8 {
                let nx = (gx + D8_DX[dir]) as usize;
                let nz = (gz + D8_DZ[dir]) as usize;
                let v = Self::idx(nx, nz);
                let drop = fh_u - filled[v];
                if drop > 0.0 {
                    let slope = drop / D8_DIST[dir];
                    if slope > best_slope {
                        best_slope = slope;
                        best_v = v as u32;
                    }
                }
            }
            if best_v != u32::MAX {
                receiver[u] = best_v;
                discharge[best_v as usize] += discharge[u];
            }
        }

        // Compute monotonic downstream water surface for river centerline cells.
        let mut river_ws = vec![f32::NEG_INFINITY; len];
        let mut is_river_center = vec![false; len];
        for i in 0..len {
            if ocean_mask[i] < 0.3
                && lake_mask[i] < 0.3
                && discharge[i] >= Q_DETAIL_RIVER
                && height[i] > 0.8
            {
                is_river_center[i] = true;
                river_ws[i] = (height[i] - 1.35).max(0.0).floor();
            }
        }

        // Enforce downhill monotonicity along D8 chains (upstream -> downstream).
        for &u_u32 in topo_order.iter().rev() {
            let u = u_u32 as usize;
            if !is_river_center[u] {
                continue;
            }
            let r_u32 = receiver[u];
            if r_u32 != u32::MAX {
                let r = r_u32 as usize;
                if is_river_center[r] {
                    river_ws[r] = river_ws[r].min(river_ws[u]);
                }
            }
        }

        // Carve smooth parabolic U-channels around river centerlines.
        let mut carved_water_surface = vec![f32::NEG_INFINITY; len];
        for gz in 0..D_GRID {
            for gx in 0..D_GRID {
                let u = Self::idx(gx, gz);
                if !is_river_center[u] {
                    continue;
                }
                let ws = river_ws[u];
                let q_ln = discharge[u].max(1.0).ln();
                let r_cells = (1.15 + 0.6 * (q_ln - Q_DETAIL_RIVER.ln()).max(0.0)).clamp(1.15, 3.2);
                let bed_depth = (2.4 + 0.5 * r_cells).min(5.0);
                let r_ceil = r_cells.ceil() as isize;
                for oz in -r_ceil..=r_ceil {
                    let nz = gz as isize + oz;
                    if nz < 0 || nz >= D_GRID as isize {
                        continue;
                    }
                    for ox in -r_ceil..=r_ceil {
                        let nx = gx as isize + ox;
                        if nx < 0 || nx >= D_GRID as isize {
                            continue;
                        }
                        let dist = ((ox * ox + oz * oz) as f32).sqrt();
                        if dist <= r_cells {
                            let v = Self::idx(nx as usize, nz as usize);
                            let t = dist / r_cells;
                            let target = lerp(ws - bed_depth, ws + 1.4, t * t);
                            if target < height[v] {
                                height[v] = target;
                            }
                            if t < 0.72 {
                                if carved_water_surface[v] == f32::NEG_INFINITY {
                                    carved_water_surface[v] = ws;
                                } else {
                                    carved_water_surface[v] = carved_water_surface[v].min(ws);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Combine ocean (explicit ocean_mask), upland lakes (explicit lake_mask & flat lake_surface), and carved rivers.
        let mut water_surface = vec![0.0f32; len];
        let mut water_depth = vec![0.0f32; len];
        for i in 0..len {
            let h = height[i];
            if h <= 0.0 && ocean_mask[i] > 0.25 {
                // Ocean: strictly capped at sea level y = 0.0!
                water_surface[i] = 0.0;
                water_depth[i] = (-h).max(0.0);
            } else if lake_mask[i] > 0.5 && lake_surface[i] > h {
                // True upland lake: strictly flat integer surface!
                let ls = lake_surface[i].floor();
                water_surface[i] = ls;
                water_depth[i] = ls - h;
            } else if carved_water_surface[i] > h && carved_water_surface[i] != f32::NEG_INFINITY {
                let rws = carved_water_surface[i];
                water_surface[i] = rws;
                water_depth[i] = rws - h;
            } else {
                water_surface[i] = (h - 2.0).min(water_table[i]);
                water_depth[i] = 0.0;
            }
        }

        // Bank containment pass so liquid-flow timer never spills water out of rivers/lakes.
        for _ in 0..2 {
            for gz in 1..(D_GRID - 1) {
                for gx in 1..(D_GRID - 1) {
                    let i = Self::idx(gx, gz);
                    if water_depth[i] > 0.35 {
                        continue;
                    }
                    let mut required_bank = f32::NEG_INFINITY;
                    for dir in 0..8 {
                        let nx = (gx as isize + D8_DX[dir]) as usize;
                        let nz = (gz as isize + D8_DZ[dir]) as usize;
                        let v = Self::idx(nx, nz);
                        if water_depth[v] > 0.35 {
                            required_bank = required_bank.max(water_surface[v] + 1.2);
                        }
                    }
                    if required_bank > height[i] {
                        height[i] = required_bank;
                        water_surface[i] = (height[i] - 2.0).min(water_table[i]);
                    }
                }
            }
        }

        for i in 0..len {
            if water_depth[i] > 0.35 {
                water_table[i] = water_surface[i];
            } else {
                water_table[i] = water_table[i].min(height[i] - 1.5);
            }
        }

        let mut slope = vec![0.0f32; len];
        let mut soil_depth = vec![0.0f32; len];
        let mut snow_eighths = vec![0.0f32; len];
        for gz in 0..D_GRID {
            let zm = gz.saturating_sub(1);
            let zp = (gz + 1).min(D_GRID - 1);
            for gx in 0..D_GRID {
                let xm = gx.saturating_sub(1);
                let xp = (gx + 1).min(D_GRID - 1);
                let i = Self::idx(gx, gz);
                let dhdx = (height[Self::idx(xp, gz)] - height[Self::idx(xm, gz)]) / (2.0 * D_CELL);
                let dhdz = (height[Self::idx(gx, zp)] - height[Self::idx(gx, zm)]) / (2.0 * D_CELL);
                let s = (dhdx * dhdx + dhdz * dhdz).sqrt();
                slope[i] = s;

                let lith = Lithology::from_u8(lithology[i]);
                let cliff_thresh = match lith {
                    Lithology::CarbonateKarst => 0.56,
                    Lithology::GraniticShield => 0.68,
                    Lithology::VolcanicProvince => 0.64,
                    Lithology::SedimentaryBasin => 0.78,
                };
                if s >= cliff_thresh {
                    soil_depth[i] = 0.0;
                } else {
                    let flat_factor = 1.0 - (s / cliff_thresh);
                    soil_depth[i] =
                        (1.0 + flat_factor * 2.8 + (sediment[i] * 0.25).min(2.2)).clamp(1.0, 5.5);
                }

                let aspect_cool = (-dhdz).clamp(-0.5, 0.5) * 0.04;
                let eff_temp = temperature[i] - aspect_cool;
                if water_depth[i] <= 0.35 && eff_temp < 0.35 && s < 0.92 {
                    let cold = smoothstep(0.35, 0.14, eff_temp);
                    let precip_boost = smoothstep(0.18, 0.55, precipitation[i]);
                    let slope_shed = 1.0 - smoothstep(0.48, 0.92, s);
                    snow_eighths[i] =
                        (cold * (0.45 + 0.55 * precip_boost) * slope_shed * 8.0).clamp(0.0, 8.0);
                }
            }
        }

        Self {
            origin_x,
            origin_z,
            height,
            water_surface,
            water_depth,
            water_table,
            slope,
            soil_depth,
            snow_eighths,
            precipitation,
            temperature,
            discharge,
            lithology,
        }
    }

    #[inline]
    pub(crate) fn sample_bilinear(&self, wx: f32, wz: f32) -> DetailSample {
        let fx = ((wx - self.origin_x) / D_CELL).clamp(0.0, (D_GRID - 2) as f32 - 1e-4);
        let fz = ((wz - self.origin_z) / D_CELL).clamp(0.0, (D_GRID - 2) as f32 - 1e-4);
        let gx = fx as usize;
        let gz = fz as usize;
        let tx = fx - gx as f32;
        let tz = fz - gz as f32;

        let i00 = Self::idx(gx, gz);
        let i10 = i00 + 1;
        let i01 = i00 + D_GRID;
        let i11 = i01 + 1;

        let bilerp = |arr: &[f32]| -> f32 {
            let r0 = lerp(arr[i00], arr[i10], tx);
            let r1 = lerp(arr[i01], arr[i11], tx);
            lerp(r0, r1, tz)
        };

        let nearest = if tz < 0.5 {
            if tx < 0.5 {
                i00
            } else {
                i10
            }
        } else if tx < 0.5 {
            i01
        } else {
            i11
        };

        let wd00 = self.water_depth[i00];
        let wd10 = self.water_depth[i10];
        let wd01 = self.water_depth[i01];
        let wd11 = self.water_depth[i11];
        let water_depth = bilerp(&self.water_depth);
        let height = bilerp(&self.height);
        let water_surface = if wd00 > 0.35 || wd10 > 0.35 || wd01 > 0.35 || wd11 > 0.35 {
            // Use the minimum active surface (prevents climbing cliffs on wet/dry edges).
            let mut ws = f32::INFINITY;
            if wd00 > 0.35 {
                ws = ws.min(self.water_surface[i00]);
            }
            if wd10 > 0.35 {
                ws = ws.min(self.water_surface[i10]);
            }
            if wd01 > 0.35 {
                ws = ws.min(self.water_surface[i01]);
            }
            if wd11 > 0.35 {
                ws = ws.min(self.water_surface[i11]);
            }
            ws
        } else {
            bilerp(&self.water_surface)
        };

        DetailSample {
            height,
            water_surface,
            water_depth,
            water_table: bilerp(&self.water_table),
            slope: bilerp(&self.slope),
            soil_depth: bilerp(&self.soil_depth),
            snow_eighths: bilerp(&self.snow_eighths),
            precipitation: bilerp(&self.precipitation),
            temperature: bilerp(&self.temperature),
            discharge: bilerp(&self.discharge),
            lithology: Lithology::from_u8(self.lithology[nearest]),
        }
    }
}

#[inline]
fn lerp_detail(a: DetailSample, b: DetailSample, t: f32) -> DetailSample {
    let wd = lerp(a.water_depth, b.water_depth, t);
    let ws = if a.water_depth > 0.35 && b.water_depth > 0.35 {
        lerp(a.water_surface, b.water_surface, t)
    } else if a.water_depth > 0.35 {
        a.water_surface
    } else if b.water_depth > 0.35 {
        b.water_surface
    } else {
        lerp(a.water_surface, b.water_surface, t)
    };
    DetailSample {
        height: lerp(a.height, b.height, t),
        water_surface: ws,
        water_depth: wd,
        water_table: lerp(a.water_table, b.water_table, t),
        slope: lerp(a.slope, b.slope, t),
        soil_depth: lerp(a.soil_depth, b.soil_depth, t),
        snow_eighths: lerp(a.snow_eighths, b.snow_eighths, t),
        precipitation: lerp(a.precipitation, b.precipitation, t),
        temperature: lerp(a.temperature, b.temperature, t),
        discharge: lerp(a.discharge, b.discharge, t),
        lithology: if t < 0.5 { a.lithology } else { b.lithology },
    }
}

/// Sample detail tiles seamlessly with C1 smoothstep cross-fading over `D_BLEND` (32 blocks).
pub(crate) fn sample_detail_blended(
    wx: f32,
    wz: f32,
    mut get_tile: impl FnMut(i32, i32) -> Arc<DetailTile>,
) -> DetailSample {
    let dx = (wx / D_SIZE_BLOCKS).floor() as i32;
    let dz = (wz / D_SIZE_BLOCKS).floor() as i32;
    let lx = wx - dx as f32 * D_SIZE_BLOCKS;
    let lz = wz - dz as f32 * D_SIZE_BLOCKS;

    let nx_tile = if lx < D_BLEND {
        Some((dx - 1, 0.5 + 0.5 * (lx / D_BLEND)))
    } else if lx > D_SIZE_BLOCKS - D_BLEND {
        Some((dx + 1, 0.5 + 0.5 * ((D_SIZE_BLOCKS - lx) / D_BLEND)))
    } else {
        None
    };

    let nz_tile = if lz < D_BLEND {
        Some((dz - 1, 0.5 + 0.5 * (lz / D_BLEND)))
    } else if lz > D_SIZE_BLOCKS - D_BLEND {
        Some((dz + 1, 0.5 + 0.5 * ((D_SIZE_BLOCKS - lz) / D_BLEND)))
    } else {
        None
    };

    let c = get_tile(dx, dz).sample_bilinear(wx, wz);
    match (nx_tile, nz_tile) {
        (None, None) => c,
        (Some((ndx, w)), None) => {
            let nx = get_tile(ndx, dz).sample_bilinear(wx, wz);
            lerp_detail(nx, c, smootherstep01(w))
        }
        (None, Some((ndz, w))) => {
            let nz = get_tile(dx, ndz).sample_bilinear(wx, wz);
            lerp_detail(nz, c, smootherstep01(w))
        }
        (Some((ndx, wx_k)), Some((ndz, wz_k))) => {
            let nx = get_tile(ndx, dz).sample_bilinear(wx, wz);
            let nz = get_tile(dx, ndz).sample_bilinear(wx, wz);
            let nxz = get_tile(ndx, ndz).sample_bilinear(wx, wz);
            let tx_s = smootherstep01(wx_k);
            let tz_s = smootherstep01(wz_k);
            let row0 = lerp_detail(nx, c, tx_s);
            let row1 = lerp_detail(nxz, nz, tx_s);
            lerp_detail(row1, row0, tz_s)
        }
    }
}
