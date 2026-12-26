// Stateful 4096x4096 macro-basin geomorphology simulator (orographic climate with
// genuine rain shadows, Priority-Flood drainage, stream-power incision, alluvial
// deposition, organic karst dissolution, smooth lithology weights, and explicit ocean/lake masks).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::fast_noise::{clamp01, fbm2, lerp, ridged2, smootherstep01, smoothstep, worley2_f1_f2};
use super::tectonics::{self, Lithology};

pub(crate) const M_CELL: f32 = 32.0;
pub(crate) const M_INNER: usize = 128; // 4096m owned domain
pub(crate) const M_HALO: usize = 32; // 1024m simulated margin
pub(crate) const M_GRID: usize = M_INNER + 2 * M_HALO; // 192
pub(crate) const M_SIZE_BLOCKS: f32 = (M_INNER as f32) * M_CELL; // 4096.0
pub(crate) const M_BLEND: f32 = 256.0;

pub(crate) const Q_MACRO_RIVER: f32 = 38.0;
const D8_DX: [isize; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];
const D8_DZ: [isize; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];
const D8_DIST: [f32; 8] = [
    1.414_213_5 * M_CELL,
    M_CELL,
    1.414_213_5 * M_CELL,
    M_CELL,
    M_CELL,
    1.414_213_5 * M_CELL,
    M_CELL,
    1.414_213_5 * M_CELL,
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
pub(crate) struct MacroSample {
    pub(crate) height: f32,
    pub(crate) water_depth: f32,
    pub(crate) water_table: f32,
    pub(crate) discharge: f32,
    pub(crate) precipitation: f32,
    pub(crate) temperature: f32,
    pub(crate) sediment: f32,
    pub(crate) uplift: f32,
    pub(crate) ocean_mask: f32,
    pub(crate) lake_mask: f32,
    pub(crate) lake_surface: f32,
    pub(crate) lithology: Lithology,
    pub(crate) lith_weights: [f32; 4],
}

pub(crate) struct MacroTile {
    pub(crate) origin_x: f32,
    pub(crate) origin_z: f32,
    pub(crate) height: Vec<f32>,
    pub(crate) water_depth: Vec<f32>,
    pub(crate) water_table: Vec<f32>,
    pub(crate) discharge: Vec<f32>,
    pub(crate) precipitation: Vec<f32>,
    pub(crate) temperature: Vec<f32>,
    pub(crate) sediment: Vec<f32>,
    pub(crate) uplift: Vec<f32>,
    /// 1.0 for ocean cells, 0.0 otherwise. Prevents ocean depth from bleeding onto cliffs as "lakes".
    pub(crate) ocean_mask: Vec<f32>,
    /// 1.0 for upland lakes, 0.0 otherwise.
    pub(crate) lake_mask: Vec<f32>,
    /// Flat elevation of the upland lake surface (meaningful where lake_mask > 0).
    pub(crate) lake_surface: Vec<f32>,
    pub(crate) lithology: Vec<u8>,
    pub(crate) w_granite: Vec<f32>,
    pub(crate) w_karst: Vec<f32>,
    pub(crate) w_sedimentary: Vec<f32>,
    pub(crate) w_volcanic: Vec<f32>,
}

fn smooth_3x3_box(buf: &mut [f32], tmp: &mut [f32], passes: usize) {
    for _ in 0..passes {
        tmp.copy_from_slice(buf);
        for gz in 1..(M_GRID - 1) {
            for gx in 1..(M_GRID - 1) {
                let i = MacroTile::idx(gx, gz);
                let sum = buf[i - M_GRID - 1]
                    + buf[i - M_GRID]
                    + buf[i - M_GRID + 1]
                    + buf[i - 1]
                    + buf[i]
                    + buf[i + 1]
                    + buf[i + M_GRID - 1]
                    + buf[i + M_GRID]
                    + buf[i + M_GRID + 1];
                tmp[i] = sum * (1.0 / 9.0);
            }
        }
        buf.copy_from_slice(tmp);
    }
}

impl MacroTile {
    #[inline(always)]
    fn idx(gx: usize, gz: usize) -> usize {
        gz * M_GRID + gx
    }

    pub(crate) fn generate(seed: u32, tx: i32, tz: i32) -> Self {
        let len = M_GRID * M_GRID;
        let origin_x = (tx as f32 * M_INNER as f32 - M_HALO as f32) * M_CELL;
        let origin_z = (tz as f32 * M_INNER as f32 - M_HALO as f32) * M_CELL;

        let mut height = vec![0.0f32; len];
        let mut initial_height = vec![0.0f32; len];
        let mut erodibility = vec![0.7f32; len];
        let mut base_temp = vec![0.5f32; len];
        let mut uplift = vec![0.0f32; len];
        let mut lithology = vec![0u8; len];
        let mut sediment = vec![0.0f32; len];

        let mut w_granite = vec![0.0f32; len];
        let mut w_karst = vec![0.0f32; len];
        let mut w_sedimentary = vec![0.0f32; len];
        let mut w_volcanic = vec![0.0f32; len];

        let n_seed = seed.wrapping_add(0x9e37_79b9);
        for gz in 0..M_GRID {
            let wz = origin_z + gz as f32 * M_CELL;
            for gx in 0..M_GRID {
                let wx = origin_x + gx as f32 * M_CELL;
                let i = Self::idx(gx, gz);
                let ts = tectonics::sample(seed, wx, wz);

                let ridge = ridged2(n_seed, wx * (1.0 / 560.0), wz * (1.0 / 560.0));
                let detail = fbm2(
                    n_seed.wrapping_add(31),
                    wx * (1.0 / 340.0),
                    wz * (1.0 / 340.0),
                    3,
                );
                let uplift_norm = clamp01(ts.uplift / 85.0);
                let relief_amp = match ts.lithology {
                    Lithology::GraniticShield => 24.0 + uplift_norm * 54.0,
                    Lithology::CarbonateKarst => 16.0 + uplift_norm * 34.0,
                    Lithology::SedimentaryBasin => 14.0 + uplift_norm * 30.0,
                    Lithology::VolcanicProvince => 26.0 + uplift_norm * 52.0,
                };
                let land_h = ts.base_height
                    + detail * relief_amp * 0.72
                    + (ridge - 0.34) * relief_amp * (0.34 + 0.66 * uplift_norm);
                let ocean_h = ts.base_height + detail * 8.0;
                // Smooth continuous blend between seafloor detail and continental relief (no margin step!).
                let land_relief_w =
                    smoothstep(-6.0, 6.0, ts.base_height).max(smoothstep(6.0, 18.0, ts.uplift));
                let h = lerp(ocean_h, land_h, land_relief_w);

                height[i] = h;
                initial_height[i] = h;
                erodibility[i] = ts.erodibility;
                base_temp[i] = ts.base_temp;
                uplift[i] = ts.uplift;
                lithology[i] = ts.lithology as u8;
                match ts.lithology {
                    Lithology::GraniticShield => w_granite[i] = 1.0,
                    Lithology::CarbonateKarst => w_karst[i] = 1.0,
                    Lithology::SedimentaryBasin => w_sedimentary[i] = 1.0,
                    Lithology::VolcanicProvince => w_volcanic[i] = 1.0,
                }
            }
        }

        // Smooth lithology weights with 3 passes of 3x3 box filter and renormalize.
        let mut w_tmp = vec![0.0f32; len];
        smooth_3x3_box(&mut w_granite, &mut w_tmp, 3);
        smooth_3x3_box(&mut w_karst, &mut w_tmp, 3);
        smooth_3x3_box(&mut w_sedimentary, &mut w_tmp, 3);
        smooth_3x3_box(&mut w_volcanic, &mut w_tmp, 3);
        for i in 0..len {
            let sum = w_granite[i] + w_karst[i] + w_sedimentary[i] + w_volcanic[i];
            if sum > 1e-5 {
                let inv = 1.0 / sum;
                w_granite[i] *= inv;
                w_karst[i] *= inv;
                w_sedimentary[i] *= inv;
                w_volcanic[i] *= inv;
            } else {
                w_granite[i] = 1.0;
            }
        }

        let mut precip = vec![0.0f32; len];
        let mut temperature = vec![0.0f32; len];
        compute_orographic_climate(&height, &base_temp, &mut precip, &mut temperature);

        // Domain-warped organic clustered karst mogote towers rising from flat green karst valleys.
        let k_seed = seed.wrapping_add(0x3c6e_f372);
        for gz in 0..M_GRID {
            let wz = origin_z + gz as f32 * M_CELL;
            for gx in 0..M_GRID {
                let wx = origin_x + gx as f32 * M_CELL;
                let i = Self::idx(gx, gz);
                let kw = w_karst[i];
                if kw > 0.02 && height[i] > 1.5 && precip[i] > 0.25 {
                    let warp_x = fbm2(
                        k_seed.wrapping_add(11),
                        wx * (1.0 / 160.0),
                        wz * (1.0 / 160.0),
                        2,
                    ) * 48.0;
                    let warp_z = fbm2(
                        k_seed.wrapping_add(23),
                        wx * (1.0 / 160.0),
                        wz * (1.0 / 160.0),
                        2,
                    ) * 48.0;
                    let (f1, _) = worley2_f1_f2(
                        k_seed,
                        (wx + warp_x) * (1.0 / 240.0),
                        (wz + warp_z) * (1.0 / 240.0),
                        0.76,
                    );
                    let clump = smoothstep(
                        -0.12,
                        0.45,
                        fbm2(
                            k_seed.wrapping_add(41),
                            wx * (1.0 / 480.0),
                            wz * (1.0 / 480.0),
                            2,
                        ),
                    );
                    let cone = smoothstep(0.50, 0.14, f1);
                    let moisture_boost = smoothstep(0.25, 0.56, precip[i]);
                    let base_polje = (height[i] * 0.28).clamp(2.5, 16.0);
                    let tower_target = lerp(
                        base_polje,
                        base_polje + 46.0 * (0.45 + 0.55 * clump),
                        cone * clump,
                    );
                    height[i] = lerp(height[i], tower_target, 0.62 * kw * moisture_boost);
                }
            }
        }

        // Coupled fluvial erosion + deposition + lithology-aware hillslope diffusion.
        let mut filled = vec![0.0f32; len];
        let mut receiver = vec![u32::MAX; len];
        let mut discharge = vec![0.0f32; len];
        let mut topo_order = Vec::with_capacity(len);
        let mut sed_flux = vec![0.0f32; len];
        let mut visited = vec![false; len];
        let mut next_h = vec![0.0f32; len];
        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(M_GRID * 6);

        let num_iters = 6;
        for iter in 0..num_iters {
            priority_flood(
                &height,
                true,
                &mut filled,
                &mut visited,
                &mut topo_order,
                &mut heap,
            );
            compute_d8_and_discharge(&filled, &topo_order, &precip, &mut receiver, &mut discharge);

            sed_flux.fill(0.0);
            let dt = 0.085f32;
            for &u_u32 in topo_order.iter().rev() {
                let u = u_u32 as usize;
                let r_u32 = receiver[u];
                if r_u32 == u32::MAX {
                    continue;
                }
                let r = r_u32 as usize;
                let h_u = height[u];
                if h_u <= 0.0 {
                    continue;
                }
                let h_r = height[r];
                let d_edge = d8_dist_between(u, r);
                let drop = h_u - h_r;
                if drop <= 0.05 {
                    let dep = (sed_flux[u] * 0.45).min(2.2);
                    height[u] += dep;
                    sediment[u] += dep;
                    sed_flux[r] += (sed_flux[u] - dep).max(0.0);
                    continue;
                }
                let slope = drop / d_edge;
                let q = discharge[u];
                let k = erodibility[u];
                let capacity = k * q.sqrt() * slope * 2.2;
                let flux_in = sed_flux[u];
                if flux_in > capacity {
                    let dep = ((flux_in - capacity) * 0.35).min(drop * 0.35);
                    height[u] += dep;
                    sediment[u] += dep;
                    sed_flux[r] += (flux_in - dep).max(0.0);
                } else {
                    let inc = (dt * k * q.sqrt() * slope * 2.6).min(drop * 0.62).min(8.5);
                    height[u] -= inc;
                    sediment[u] = (sediment[u] - inc * 0.7).max(0.0);
                    sed_flux[r] += flux_in + inc * 0.8;
                }
            }

            // Lithology-aware thermal hillslope diffusion.
            next_h.copy_from_slice(&height);
            for gz in 1..(M_GRID - 1) {
                for gx in 1..(M_GRID - 1) {
                    let u = Self::idx(gx, gz);
                    let h_u = height[u];
                    if h_u <= -2.0 {
                        continue;
                    }
                    let talus = w_granite[u] * Lithology::GraniticShield.talus_slope()
                        + w_karst[u] * Lithology::CarbonateKarst.talus_slope()
                        + w_sedimentary[u] * Lithology::SedimentaryBasin.talus_slope()
                        + w_volcanic[u] * Lithology::VolcanicProvince.talus_slope();
                    let mut delta = 0.0f32;
                    for dir in [1usize, 3, 4, 6] {
                        let nx = (gx as isize + D8_DX[dir]) as usize;
                        let nz = (gz as isize + D8_DZ[dir]) as usize;
                        let diff = h_u - height[Self::idx(nx, nz)];
                        if diff > talus {
                            delta += diff - talus;
                        }
                    }
                    if delta > 0.0 {
                        let moved = delta * 0.14;
                        next_h[u] -= moved;
                        let share = moved / 4.0;
                        for dir in [1usize, 3, 4, 6] {
                            let nx = (gx as isize + D8_DX[dir]) as usize;
                            let nz = (gz as isize + D8_DZ[dir]) as usize;
                            let v = Self::idx(nx, nz);
                            if h_u - height[v] > talus {
                                next_h[v] += share;
                            }
                        }
                    }
                }
            }
            height.copy_from_slice(&next_h);

            if iter == 2 {
                for i in 0..len {
                    if uplift[i] > 18.0 && height[i] > 0.0 {
                        height[i] += uplift[i] * 0.015;
                    }
                }
                compute_orographic_climate(&height, &base_temp, &mut precip, &mut temperature);
            }
        }

        for i in 0..len {
            height[i] = height[i].clamp(-75.0, 220.0);
            if initial_height[i] < -8.0 && height[i] > initial_height[i] + 12.0 {
                height[i] = initial_height[i] + 12.0;
            }
        }

        compute_orographic_climate(&height, &base_temp, &mut precip, &mut temperature);

        // Final hydrology pass: keep arid interior basins dry (playas), flood wet basins (lakes).
        priority_flood(
            &height,
            false,
            &mut filled,
            &mut visited,
            &mut topo_order,
            &mut heap,
        );
        compute_d8_and_discharge(&filled, &topo_order, &precip, &mut receiver, &mut discharge);

        let mut is_ocean = vec![false; len];
        let mut queue = Vec::with_capacity(len / 4);
        for gz in 0..M_GRID {
            for gx in 0..M_GRID {
                let on_edge = gx == 0 || gz == 0 || gx == M_GRID - 1 || gz == M_GRID - 1;
                let i = Self::idx(gx, gz);
                if (on_edge && height[i] <= 0.0) || height[i] <= -6.0 {
                    is_ocean[i] = true;
                    queue.push(i as u32);
                }
            }
        }
        let mut qhead = 0;
        while qhead < queue.len() {
            let u = queue[qhead] as usize;
            qhead += 1;
            let gx = (u % M_GRID) as isize;
            let gz = (u / M_GRID) as isize;
            for dir in [1usize, 3, 4, 6] {
                let nx = gx + D8_DX[dir];
                let nz = gz + D8_DZ[dir];
                if nx >= 0 && nx < M_GRID as isize && nz >= 0 && nz < M_GRID as isize {
                    let v = Self::idx(nx as usize, nz as usize);
                    if !is_ocean[v] && height[v] <= 0.0 {
                        is_ocean[v] = true;
                        queue.push(v as u32);
                    }
                }
            }
        }

        let mut water_depth = vec![0.0f32; len];
        let mut water_table = vec![0.0f32; len];
        let mut ocean_mask = vec![0.0f32; len];
        let mut lake_mask = vec![0.0f32; len];
        let mut lake_surface = vec![0.0f32; len];

        for i in 0..len {
            let h = height[i];
            if is_ocean[i] {
                ocean_mask[i] = 1.0;
                water_depth[i] = (-h).max(0.0);
                water_table[i] = 0.0;
            } else {
                let basin_depth = filled[i] - h;
                if basin_depth > 0.8 && precip[i] > 0.30 {
                    let ls = filled[i].floor().max(1.0);
                    if ls > h {
                        lake_mask[i] = 1.0;
                        lake_surface[i] = ls;
                        water_depth[i] = ls - h;
                        water_table[i] = ls;
                    } else {
                        water_table[i] = (h * 0.45 - 6.0).max(-18.0);
                    }
                } else if discharge[i] >= Q_MACRO_RIVER && h > 0.0 {
                    water_depth[i] = 0.85;
                    water_table[i] = h;
                } else {
                    water_table[i] = (h * 0.45 - 6.0).max(-18.0);
                }
            }
        }

        let mut wt_next = water_table.clone();
        for _ in 0..4 {
            for gz in 1..(M_GRID - 1) {
                for gx in 1..(M_GRID - 1) {
                    let i = Self::idx(gx, gz);
                    if water_depth[i] > 0.25 {
                        wt_next[i] = water_table[i];
                    } else {
                        let avg = 0.25
                            * (water_table[i - 1]
                                + water_table[i + 1]
                                + water_table[i - M_GRID]
                                + water_table[i + M_GRID]);
                        wt_next[i] = lerp(water_table[i], avg, 0.5).min(height[i] - 1.5);
                    }
                }
            }
            std::mem::swap(&mut water_table, &mut wt_next);
        }

        Self {
            origin_x,
            origin_z,
            height,
            water_depth,
            water_table,
            discharge,
            precipitation: precip,
            temperature,
            sediment,
            uplift,
            ocean_mask,
            lake_mask,
            lake_surface,
            lithology,
            w_granite,
            w_karst,
            w_sedimentary,
            w_volcanic,
        }
    }

    #[inline]
    pub(crate) fn sample_bilinear(&self, wx: f32, wz: f32) -> MacroSample {
        let fx = ((wx - self.origin_x) / M_CELL).clamp(0.0, (M_GRID - 2) as f32 - 1e-4);
        let fz = ((wz - self.origin_z) / M_CELL).clamp(0.0, (M_GRID - 2) as f32 - 1e-4);
        let gx = fx as usize;
        let gz = fz as usize;
        let tx = fx - gx as f32;
        let tz = fz - gz as f32;

        let i00 = Self::idx(gx, gz);
        let i10 = i00 + 1;
        let i01 = i00 + M_GRID;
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

        let lm00 = self.lake_mask[i00];
        let lm10 = self.lake_mask[i10];
        let lm01 = self.lake_mask[i01];
        let lm11 = self.lake_mask[i11];
        let lake_surface = if lm00 > 0.5 || lm10 > 0.5 || lm01 > 0.5 || lm11 > 0.5 {
            let mut s = 0.0f32;
            if lm00 > 0.5 {
                s = s.max(self.lake_surface[i00]);
            }
            if lm10 > 0.5 {
                s = s.max(self.lake_surface[i10]);
            }
            if lm01 > 0.5 {
                s = s.max(self.lake_surface[i01]);
            }
            if lm11 > 0.5 {
                s = s.max(self.lake_surface[i11]);
            }
            s
        } else {
            0.0
        };

        MacroSample {
            height: bilerp(&self.height),
            water_depth: bilerp(&self.water_depth),
            water_table: bilerp(&self.water_table),
            discharge: bilerp(&self.discharge),
            precipitation: bilerp(&self.precipitation),
            temperature: bilerp(&self.temperature),
            sediment: bilerp(&self.sediment),
            uplift: bilerp(&self.uplift),
            ocean_mask: bilerp(&self.ocean_mask),
            lake_mask: bilerp(&self.lake_mask),
            lake_surface,
            lithology: Lithology::from_u8(self.lithology[nearest]),
            lith_weights: [
                bilerp(&self.w_granite),
                bilerp(&self.w_karst),
                bilerp(&self.w_sedimentary),
                bilerp(&self.w_volcanic),
            ],
        }
    }
}

#[inline(always)]
fn d8_dist_between(u: usize, r: usize) -> f32 {
    let ux = (u % M_GRID) as isize;
    let uz = (u / M_GRID) as isize;
    let rx = (r % M_GRID) as isize;
    let rz = (r / M_GRID) as isize;
    if ux != rx && uz != rz {
        1.414_213_5 * M_CELL
    } else {
        M_CELL
    }
}

fn compute_orographic_climate(
    height: &[f32],
    base_temp: &[f32],
    precip: &mut [f32],
    temperature: &mut [f32],
) {
    let mut moisture = vec![0.80f32; M_GRID * M_GRID];

    // Sweep 1: west-to-east (+X) with strong mountain rainout and gentle lowland recycling.
    for gz in 0..M_GRID {
        let mut m = 0.80f32;
        for gx in 0..M_GRID {
            let i = MacroTile::idx(gx, gz);
            let h = height[i];
            if gx > 0 && gz > 0 && gz + 1 < M_GRID {
                let m_up = moisture[MacroTile::idx(gx - 1, gz - 1)];
                let m_dn = moisture[MacroTile::idx(gx - 1, gz + 1)];
                m = m * 0.72 + 0.14 * (m_up + m_dn);
            }
            if h <= 0.0 {
                m = lerp(m, 0.96, 0.18);
                precip[i] = 0.56;
            } else {
                let h_prev = if gx > 0 {
                    height[i - 1].max(0.0)
                } else {
                    h.max(0.0)
                };
                let dh = (h - h_prev).max(0.0);
                let rainout = m * (0.006 + dh * 0.026).min(0.42);
                let windward_boost = (dh * 0.052).min(0.48);
                let p = clamp01(0.05 + m * 0.66 + windward_boost * m);
                precip[i] = p;
                let recycle = if h < 22.0 && m > 0.35 { 0.0012 } else { 0.0005 };
                m = (m - rainout + recycle).clamp(0.06, 1.0);
            }
            moisture[i] = m;
        }
    }

    // Sweep 2: mild north-to-south (+Z) blend for diagonal rain shadows.
    for gx in 0..M_GRID {
        let mut m = 0.74f32;
        for gz in 0..M_GRID {
            let i = MacroTile::idx(gx, gz);
            let h = height[i];
            if h <= 0.0 {
                m = lerp(m, 0.94, 0.14);
                precip[i] = lerp(precip[i], 0.56, 0.20);
            } else {
                let h_prev = if gz > 0 {
                    height[i - M_GRID].max(0.0)
                } else {
                    h.max(0.0)
                };
                let dh = (h - h_prev).max(0.0);
                let rainout = m * (0.006 + dh * 0.024).min(0.40);
                let windward_boost = (dh * 0.045).min(0.42);
                let p2 = clamp01(0.05 + m * 0.64 + windward_boost * m);
                precip[i] = lerp(precip[i], p2, 0.22);
                let recycle = if h < 22.0 && m > 0.35 { 0.0012 } else { 0.0005 };
                m = (m - rainout + recycle).clamp(0.06, 1.0);
            }
        }
    }

    // 3x3 Gaussian smooth to avoid scanline streaks.
    let mut tmp = precip.to_vec();
    for gz in 1..(M_GRID - 1) {
        for gx in 1..(M_GRID - 1) {
            let i = MacroTile::idx(gx, gz);
            tmp[i] = 0.25 * precip[i]
                + 0.125 * (precip[i - 1] + precip[i + 1] + precip[i - M_GRID] + precip[i + M_GRID])
                + 0.0625
                    * (precip[i - M_GRID - 1]
                        + precip[i - M_GRID + 1]
                        + precip[i + M_GRID - 1]
                        + precip[i + M_GRID + 1]);
        }
    }
    precip.copy_from_slice(&tmp);

    // Adiabatic elevation lapse rate for temperature.
    for i in 0..(M_GRID * M_GRID) {
        let elev = height[i].max(0.0);
        temperature[i] = clamp01(base_temp[i] - elev * 0.0046);
    }
}

fn priority_flood(
    height: &[f32],
    seed_all_subsea: bool,
    filled: &mut [f32],
    visited: &mut [bool],
    topo_order: &mut Vec<u32>,
    heap: &mut BinaryHeap<Reverse<(u32, u32)>>,
) {
    let len = M_GRID * M_GRID;
    visited.fill(false);
    topo_order.clear();
    heap.clear();

    for gz in 0..M_GRID {
        for gx in 0..M_GRID {
            let on_edge = gx == 0 || gz == 0 || gx == M_GRID - 1 || gz == M_GRID - 1;
            let i = MacroTile::idx(gx, gz);
            if on_edge || (seed_all_subsea && height[i] <= 0.0) {
                visited[i] = true;
                let fh = if seed_all_subsea {
                    height[i].max(0.0)
                } else {
                    height[i].max(-75.0)
                };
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
        let gx = (u % M_GRID) as isize;
        let gz = (u / M_GRID) as isize;

        for dir in 0..8 {
            let nx = gx + D8_DX[dir];
            let nz = gz + D8_DZ[dir];
            if nx < 0 || nx >= M_GRID as isize || nz < 0 || nz >= M_GRID as isize {
                continue;
            }
            let v = MacroTile::idx(nx as usize, nz as usize);
            if visited[v] {
                continue;
            }
            visited[v] = true;
            let fh_v = height[v].max(fh_u + EPS);
            filled[v] = fh_v;
            heap.push(Reverse((f32_to_sortable_u32(fh_v), v as u32)));
        }
    }
    debug_assert_eq!(topo_order.len(), len);
}

fn compute_d8_and_discharge(
    filled: &[f32],
    topo_order: &[u32],
    precip: &[f32],
    receiver: &mut [u32],
    discharge: &mut [f32],
) {
    receiver.fill(u32::MAX);
    for (i, d) in discharge.iter_mut().enumerate() {
        *d = precip[i].max(0.05);
    }

    for &u_u32 in topo_order.iter().rev() {
        let u = u_u32 as usize;
        let fh_u = filled[u];
        let gx = (u % M_GRID) as isize;
        let gz = (u / M_GRID) as isize;
        if gx == 0 || gz == 0 || gx == M_GRID as isize - 1 || gz == M_GRID as isize - 1 {
            continue;
        }
        let mut best_slope = 0.0f32;
        let mut best_v = u32::MAX;
        for dir in 0..8 {
            let nx = (gx + D8_DX[dir]) as usize;
            let nz = (gz + D8_DZ[dir]) as usize;
            let v = MacroTile::idx(nx, nz);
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
}

#[inline]
pub(crate) fn lerp_macro(a: MacroSample, b: MacroSample, t: f32) -> MacroSample {
    let lm = lerp(a.lake_mask, b.lake_mask, t);
    let ls = if a.lake_mask > 0.5 && b.lake_mask > 0.5 {
        a.lake_surface.max(b.lake_surface)
    } else if a.lake_mask > 0.5 {
        a.lake_surface
    } else if b.lake_mask > 0.5 {
        b.lake_surface
    } else {
        0.0
    };
    MacroSample {
        height: lerp(a.height, b.height, t),
        water_depth: lerp(a.water_depth, b.water_depth, t),
        water_table: lerp(a.water_table, b.water_table, t),
        discharge: lerp(a.discharge, b.discharge, t),
        precipitation: lerp(a.precipitation, b.precipitation, t),
        temperature: lerp(a.temperature, b.temperature, t),
        sediment: lerp(a.sediment, b.sediment, t),
        uplift: lerp(a.uplift, b.uplift, t),
        ocean_mask: lerp(a.ocean_mask, b.ocean_mask, t),
        lake_mask: lm,
        lake_surface: ls,
        lithology: if t < 0.5 { a.lithology } else { b.lithology },
        lith_weights: [
            lerp(a.lith_weights[0], b.lith_weights[0], t),
            lerp(a.lith_weights[1], b.lith_weights[1], t),
            lerp(a.lith_weights[2], b.lith_weights[2], t),
            lerp(a.lith_weights[3], b.lith_weights[3], t),
        ],
    }
}

/// Sample macro tiles seamlessly with C1 smoothstep cross-fading over `M_BLEND` blocks.
pub(crate) fn sample_macro_blended(
    wx: f32,
    wz: f32,
    mut get_tile: impl FnMut(i32, i32) -> std::sync::Arc<MacroTile>,
) -> MacroSample {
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

    let c = get_tile(tx, tz).sample_bilinear(wx, wz);
    match (dx_tile, dz_tile) {
        (None, None) => c,
        (Some((ntx, wx_keep)), None) => {
            let nx = get_tile(ntx, tz).sample_bilinear(wx, wz);
            lerp_macro(nx, c, smootherstep01(wx_keep))
        }
        (None, Some((ntz, wz_keep))) => {
            let nz = get_tile(tx, ntz).sample_bilinear(wx, wz);
            lerp_macro(nz, c, smootherstep01(wz_keep))
        }
        (Some((ntx, wx_keep)), Some((ntz, wz_keep))) => {
            let nx = get_tile(ntx, tz).sample_bilinear(wx, wz);
            let nz = get_tile(tx, ntz).sample_bilinear(wx, wz);
            let nxz = get_tile(ntx, ntz).sample_bilinear(wx, wz);
            let tx_s = smootherstep01(wx_keep);
            let tz_s = smootherstep01(wz_keep);
            let row0 = lerp_macro(nx, c, tx_s);
            let row1 = lerp_macro(nxz, nz, tx_s);
            lerp_macro(row1, row0, tz_s)
        }
    }
}
