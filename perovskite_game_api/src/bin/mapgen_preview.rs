//! Standalone fast mapgen visualizer & benchmark probe (no gRPC, no auth, no Vulkan).
//!
//! Usage:
//!   cargo run --release -p perovskite_game_api --bin mapgen_preview --features default_game,test-support -- \
//!     [--seed 0] [--out-dir /tmp/mapgen_preview] [--center-x 0] [--center-z 0] \
//!     [--macro-size 4096] [--voxel-size 512] [--cross-z 0]

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use image::{Rgba, RgbaImage};
use perovskite_core::block_id::special_block_defs::AIR_ID;
use perovskite_core::block_id::BlockId;
use perovskite_core::constants::{CHUNK_SIZE, CHUNK_SIZE_I32, CHUNK_SIZE_U8};
use perovskite_core::coordinates::{ChunkCoordinate, ChunkOffset};
use perovskite_game_api::default_game::ai_mapgen::DiagnosticsSampler;
use perovskite_game_api::game_builder::GameBuilder;
use perovskite_server::game_state::blocks::BlockTypeManager;
use perovskite_server::game_state::game_map::MapChunk;

struct Args {
    seed: u32,
    out_dir: PathBuf,
    center_x: i32,
    center_z: i32,
    macro_size: i32,
    voxel_size: i32,
    cross_z: Option<i32>,
}

fn parse_args() -> Result<Args> {
    let mut seed = 0u32;
    let mut out_dir = PathBuf::from("/tmp/mapgen_preview");
    let mut center_x = 0i32;
    let mut center_z = 0i32;
    let mut macro_size = 4096i32;
    let mut voxel_size = 512i32;
    let mut cross_z = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--seed" => seed = it.next().context("missing --seed value")?.parse()?,
            "--out-dir" => out_dir = PathBuf::from(it.next().context("missing --out-dir value")?),
            "--center-x" => center_x = it.next().context("missing --center-x value")?.parse()?,
            "--center-z" => center_z = it.next().context("missing --center-z value")?.parse()?,
            "--macro-size" => {
                macro_size = it.next().context("missing --macro-size value")?.parse()?
            }
            "--voxel-size" => {
                voxel_size = it.next().context("missing --voxel-size value")?.parse()?
            }
            "--cross-z" => cross_z = Some(it.next().context("missing --cross-z value")?.parse()?),
            other => bail!("unknown argument: {other}"),
        }
    }
    Ok(Args {
        seed,
        out_dir,
        center_x,
        center_z,
        macro_size,
        voxel_size,
        cross_z,
    })
}

fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
    ]
}

fn hypsometric_color(h: f32) -> [u8; 3] {
    if h <= -40.0 {
        [16, 36, 92]
    } else if h < 0.0 {
        lerp_rgb([16, 36, 92], [42, 118, 168], (h + 40.0) / 40.0)
    } else if h < 25.0 {
        lerp_rgb([64, 152, 74], [136, 186, 84], h / 25.0)
    } else if h < 65.0 {
        lerp_rgb([136, 186, 84], [214, 198, 108], (h - 25.0) / 40.0)
    } else if h < 110.0 {
        lerp_rgb([214, 198, 108], [168, 112, 74], (h - 65.0) / 45.0)
    } else if h < 160.0 {
        lerp_rgb([168, 112, 74], [160, 160, 165], (h - 110.0) / 50.0)
    } else {
        lerp_rgb([160, 160, 165], [242, 246, 250], (h - 160.0) / 50.0)
    }
}

fn hillshade(h: &[f32], w: usize, hh: usize, x: usize, z: usize, cell_m: f32) -> f32 {
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w - 1);
    let zm = z.saturating_sub(1);
    let zp = (z + 1).min(hh - 1);
    let dhdx = (h[z * w + xp] - h[z * w + xm]) / (2.0 * cell_m);
    let dhdz = (h[zp * w + x] - h[zm * w + x]) / (2.0 * cell_m);
    let inv = 1.0 / (dhdx * dhdx + dhdz * dhdz + 1.0).sqrt();
    let nx = -dhdx * inv;
    let ny = inv;
    let nz = -dhdz * inv;
    let dot = nx * (-0.5) + ny * 0.707_106_77 + nz * (-0.5);
    (0.45 + dot.max(0.0) * 0.90).clamp(0.45, 1.25)
}

fn shade_rgb(rgb: [u8; 3], factor: f32) -> Rgba<u8> {
    Rgba([
        (rgb[0] as f32 * factor).clamp(0.0, 255.0) as u8,
        (rgb[1] as f32 * factor).clamp(0.0, 255.0) as u8,
        (rgb[2] as f32 * factor).clamp(0.0, 255.0) as u8,
        255,
    ])
}

fn build_block_color_map(bt: &BlockTypeManager) -> HashMap<u32, [u8; 3]> {
    let mut map = HashMap::new();
    for info in bt.all_types() {
        let base_id = info.client_info.id & !0xfff;
        let name = info.client_info.short_name.as_str();
        let rgb = match name {
            "builtin:air" => [18, 20, 28],
            "default:dirt_with_grass" => [82, 146, 56],
            "default:dirt_with_snow" => [226, 234, 240],
            "default:dirt" => [122, 86, 54],
            "default:stone" => [128, 128, 132],
            "default:obsidian" => [45, 27, 78],
            "default:limestone" => [164, 162, 154],
            "default:limestone_light" => [198, 195, 184],
            "default:limestone_dark" => [102, 102, 98],
            "default:sand" => [222, 206, 146],
            "default:desert_sand" => [216, 166, 98],
            "default:desert_stone" => [174, 104, 68],
            "default:silt_dry" => [146, 136, 114],
            "default:silt_damp" => [92, 90, 74],
            "default:clay" => [148, 150, 158],
            "default:water" => [46, 104, 192],
            "default:snow" | "default:snow_block" => [242, 246, 250],
            "default:maple_tree" => [106, 72, 44],
            "default:maple_leaves" => [54, 128, 44],
            "default:pine_tree" => [82, 56, 36],
            "default:pine_needles" => [34, 88, 46],
            "default:cactus" => [52, 136, 54],
            "default:tall_grass" => [102, 166, 62],
            "default:marsh_grass" => [78, 128, 66],
            "default:tall_reed" => [104, 140, 72],
            "default:coal_ore" => [24, 24, 28],
            "default:iron_ore" => [198, 142, 106],
            "default:gold_ore" => [238, 198, 48],
            "default:diamond_ore" => [78, 224, 232],
            _ => {
                if let Some(lod) = info.client_info.lod_info.as_ref() {
                    let c = lod.top_color_argb;
                    [
                        ((c >> 16) & 0xff) as u8,
                        ((c >> 8) & 0xff) as u8,
                        (c & 0xff) as u8,
                    ]
                } else {
                    [200, 110, 160]
                }
            }
        };
        map.insert(base_id, rgb);
    }
    map
}

fn main() -> Result<()> {
    let args = parse_args()?;
    std::fs::create_dir_all(&args.out_dir)?;

    let (mut game, work_dir) = GameBuilder::testonly_in_memory(None)?;
    game.force_seed(Some(args.seed));
    perovskite_game_api::configure_default_game(&mut game)?;

    // Measure standalone tile sim timings (pre-warm neighboring MacroTiles before timing DetailTile).
    let diag = DiagnosticsSampler::new(args.seed);
    let t_macro = diag.build_macro_tile_timed(0, 0);
    let _ = diag.build_macro_tile_timed(-1, 0);
    let _ = diag.build_macro_tile_timed(0, -1);
    let _ = diag.build_macro_tile_timed(-1, -1);
    let t_detail = diag.build_detail_tile_timed(0, 0);
    println!(
        "Cold tile timings (seed={}): MacroTile={:.2} ms, DetailTile(warm macro)={:.2} ms",
        args.seed,
        t_macro.as_secs_f64() * 1000.0,
        t_detail.as_secs_f64() * 1000.0
    );

    game.run_task_in_server(|gs| {
        let mg = gs.mapgen();
        let bt = gs.block_types();
        let colors = build_block_color_map(bt);
        let color_of = |id: BlockId| -> [u8; 3] {
            colors.get(&id.base_id()).copied().unwrap_or([128, 0, 128])
        };

        // 1 & 2: Macro terrain + heightmap + landmarks via far_mesh_estimate (1024x1024).
        let res = 1024usize;
        let stride = args.macro_size as f64 / res as f64;
        let start_x = args.center_x as f64 - args.macro_size as f64 * 0.5;
        let start_z = args.center_z as f64 - args.macro_size as f64 * 0.5;

        let mut heights = vec![0.0f32; res * res];
        let mut water_h = vec![0.0f32; res * res];
        let mut block_ids = vec![AIR_ID; res * res];

        let t_fm = Instant::now();
        for gz in 0..res {
            let wz = start_z + gz as f64 * stride;
            for gx in 0..res {
                let wx = start_x + gx as f64 * stride;
                let p = mg.far_mesh_estimate(wx, wz);
                let i = gz * res + gx;
                heights[i] = p.height;
                water_h[i] = p.water_height;
                block_ids[i] = p.block_type;
            }
        }
        let fm_elapsed = t_fm.elapsed();
        println!(
            "far_mesh_estimate: {}x{} ({} pts) in {:.2} ms ({:.1} ns/pt)",
            res,
            res,
            res * res,
            fm_elapsed.as_secs_f64() * 1000.0,
            fm_elapsed.as_nanos() as f64 / (res * res) as f64
        );

        let mut terrain_img = RgbaImage::new(res as u32, res as u32);
        let mut height_img = RgbaImage::new(res as u32, res as u32);
        for gz in 0..res {
            for gx in 0..res {
                let i = gz * res + gx;
                let h = heights[i];
                let wh = water_h[i];
                let hs = hillshade(&heights, res, res, gx, gz, stride as f32);
                let contour = if (h.floor() as i32).rem_euclid(16) == 0
                    && ((gx > 0 && heights[i - 1].floor() < h.floor())
                        || (gz > 0 && heights[i - res].floor() < h.floor()))
                {
                    0.86
                } else {
                    1.0
                };

                let t_rgb = if wh > h {
                    let depth = (wh - h).clamp(0.0, 40.0) / 40.0;
                    lerp_rgb([54, 128, 198], [18, 48, 112], depth)
                } else {
                    color_of(block_ids[i])
                };
                terrain_img.put_pixel(gx as u32, gz as u32, shade_rgb(t_rgb, if wh > h { 1.0 } else { hs * contour }));

                let h_rgb = hypsometric_color(if wh > h { h } else { h });
                height_img.put_pixel(gx as u32, gz as u32, shade_rgb(h_rgb, hs * contour));
            }
        }
        terrain_img.save(args.out_dir.join("terrain_macro.png"))?;
        height_img.save(args.out_dir.join("heightmap_macro.png"))?;

        // 3: 2x2 geological diagnostics panel + landmark search.
        let panel = 512usize;
        let p_stride = args.macro_size as f32 / panel as f32;
        let mut diag_img = RgbaImage::new((panel * 2) as u32, (panel * 2) as u32);

        let mut peak = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
        let mut deep = (f32::INFINITY, 0.0f32, 0.0f32);
        let mut best_river = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut best_karst = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
        let mut best_desert = (f32::INFINITY, 0.0f32, 0.0f32, 0.0f32);
        let mut best_lake = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut lith_counts = [0usize; 4];
        for gz in 0..panel {
            let wz = start_z as f32 + gz as f32 * p_stride;
            for gx in 0..panel {
                let wx = start_x as f32 + gx as f32 * p_stride;
                let d = diag.sample_macro(wx, wz);
                lith_counts[(d.lithology_id as usize).min(3)] += 1;

                if d.height > peak.0 {
                    peak = (d.height, wx, wz);
                }
                if d.height < deep.0 {
                    deep = (d.height, wx, wz);
                }
                if d.height > 2.0 && d.discharge > best_river.0 {
                    best_river = (d.discharge, wx, wz, d.height);
                }
                if d.lithology_id == 1 && d.height > best_karst.0 {
                    best_karst = (d.height, wx, wz);
                }
                if d.height > 4.0 && d.temperature > 0.45 && d.precipitation < best_desert.0 {
                    best_desert = (d.precipitation, wx, wz, d.height);
                }
                if d.height > 4.0 && d.water_depth > best_lake.0 {
                    best_lake = (d.water_depth, wx, wz, d.height);
                }

                // Top-left: Lithology
                let l_rgb = match d.lithology_id {
                    0 => [128, 128, 138], // GraniticShield
                    1 => [110, 178, 132], // CarbonateKarst
                    2 => [212, 168, 104], // SedimentaryBasin
                    _ => [138, 86, 152],  // VolcanicProvince
                };
                let l_rgb = if d.height <= 0.0 {
                    lerp_rgb(l_rgb, [24, 48, 88], 0.55)
                } else {
                    l_rgb
                };
                diag_img.put_pixel(gx as u32, gz as u32, Rgba([l_rgb[0], l_rgb[1], l_rgb[2], 255]));

                // Top-right: Precipitation (brown arid -> green humid -> blue wet)
                let p_rgb = if d.precipitation < 0.35 {
                    lerp_rgb([204, 154, 72], [176, 198, 92], d.precipitation / 0.35)
                } else {
                    lerp_rgb([82, 168, 88], [32, 92, 196], (d.precipitation - 0.35) / 0.65)
                };
                diag_img.put_pixel(
                    (gx + panel) as u32,
                    gz as u32,
                    Rgba([p_rgb[0], p_rgb[1], p_rgb[2], 255]),
                );

                // Bottom-left: River Discharge & Lakes
                let q_norm = ((d.discharge.max(1.0).ln() - 2.0) / 5.5).clamp(0.0, 1.0);
                let q_rgb = if d.height <= 0.0 {
                    [20, 42, 92]
                } else if d.water_depth > 0.7 {
                    [58, 168, 232]
                } else {
                    lerp_rgb([46, 52, 46], [96, 224, 255], q_norm.powi(2))
                };
                diag_img.put_pixel(
                    gx as u32,
                    (gz + panel) as u32,
                    Rgba([q_rgb[0], q_rgb[1], q_rgb[2], 255]),
                );

                // Bottom-right: Temperature (icy blue -> temperate green -> warm orange)
                let t_rgb = if d.temperature < 0.35 {
                    lerp_rgb([168, 212, 248], [62, 138, 196], d.temperature / 0.35)
                } else if d.temperature < 0.65 {
                    lerp_rgb([82, 178, 88], [218, 206, 98], (d.temperature - 0.35) / 0.30)
                } else {
                    lerp_rgb([218, 152, 68], [204, 72, 48], (d.temperature - 0.65) / 0.35)
                };
                diag_img.put_pixel(
                    (gx + panel) as u32,
                    (gz + panel) as u32,
                    Rgba([t_rgb[0], t_rgb[1], t_rgb[2], 255]),
                );
            }
        }
        diag_img.save(args.out_dir.join("diagnostics.png"))?;

        let total_p = (panel * panel) as f32;
        println!(
            "Lithology share: Granite={:.1}%, Karst={:.1}%, Sedimentary={:.1}%, Volcanic={:.1}%",
            lith_counts[0] as f32 * 100.0 / total_p,
            lith_counts[1] as f32 * 100.0 / total_p,
            lith_counts[2] as f32 * 100.0 / total_p,
            lith_counts[3] as f32 * 100.0 / total_p,
        );
        println!("Landmarks:");
        println!("  Peak:   ({:.0}, {:.0}, {:.0})", peak.1, peak.0, peak.2);
        println!("  Deep:   ({:.0}, {:.0}, {:.0})", deep.1, deep.0, deep.2);
        println!(
            "  River:  ({:.0}, {:.0}, {:.0}) Q={:.1}",
            best_river.1, best_river.3, best_river.2, best_river.0
        );
        println!(
            "  Karst:  ({:.0}, {:.0}, {:.0})",
            best_karst.1, best_karst.0, best_karst.2
        );
        println!(
            "  Desert: ({:.0}, {:.0}, {:.0}) precip={:.2}",
            best_desert.1, best_desert.3, best_desert.2, best_desert.0
        );
        println!(
            "  Lake:   ({:.0}, {:.0}, {:.0}) depth={:.1}",
            best_lake.1, best_lake.3, best_lake.2, best_lake.0
        );

        // 4: Exact 1:1 voxel top-down slice via fill_chunk.
        let v_chunks = (args.voxel_size / CHUNK_SIZE_I32).max(1);
        let v_size = (v_chunks * CHUNK_SIZE_I32) as usize;
        let cx0 = (args.center_x - args.voxel_size / 2).div_euclid(CHUNK_SIZE_I32);
        let cz0 = (args.center_z - args.voxel_size / 2).div_euclid(CHUNK_SIZE_I32);

        let mut top_h = vec![f32::NEG_INFINITY; v_size * v_size];
        let mut top_b = vec![AIR_ID; v_size * v_size];

        let mut surf_chunks = 0usize;
        let mut surf_dur = std::time::Duration::ZERO;
        let mut sky_chunks = 0usize;
        let mut sky_dur = std::time::Duration::ZERO;
        let mut ug_chunks = 0usize;
        let mut ug_dur = std::time::Duration::ZERO;

        for cz in 0..v_chunks {
            for cx in 0..v_chunks {
                let wcx = cx0 + cx;
                let wcz = cz0 + cz;
                let hint = mg.terrain_range_hint(wcx, wcz).unwrap_or(-2..=5);
                let cy_min = (*hint.start()).max(-4);
                let cy_max = (*hint.end()).min(8);

                for cy in (cy_min..=cy_max).rev() {
                    let c = ChunkCoordinate::new(wcx, cy, wcz);
                    let mut chunk = MapChunk::new_empty_for_test_or_preview(c);
                    let t0 = Instant::now();
                    mg.fill_chunk(c, &mut chunk);
                    let dt = t0.elapsed();
                    if cy >= 6 {
                        sky_chunks += 1;
                        sky_dur += dt;
                    } else if cy <= -2 {
                        ug_chunks += 1;
                        ug_dur += dt;
                    } else {
                        surf_chunks += 1;
                        surf_dur += dt;
                    }

                    let base_y = cy * CHUNK_SIZE_I32;
                    for lx in 0..CHUNK_SIZE_U8 {
                        for lz in 0..CHUNK_SIZE_U8 {
                            let gx = (cx * CHUNK_SIZE_I32 + lx as i32) as usize;
                            let gz = (cz * CHUNK_SIZE_I32 + lz as i32) as usize;
                            let di = gz * v_size + gx;
                            if top_b[di] != AIR_ID {
                                continue;
                            }
                            for ly in (0..CHUNK_SIZE_U8).rev() {
                                let id = chunk.get_block(ChunkOffset { x: lx, y: ly, z: lz });
                                if id != AIR_ID {
                                    top_b[di] = id;
                                    top_h[di] = (base_y + ly as i32) as f32;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut v_img = RgbaImage::new(v_size as u32, v_size as u32);
        for gz in 0..v_size {
            for gx in 0..v_size {
                let i = gz * v_size + gx;
                let hs = hillshade(&top_h, v_size, v_size, gx, gz, 1.0);
                // Soften extreme 1-block grass/foliage shade spikes.
                let hs = 0.72 + (hs - 0.72) * 0.55;
                v_img.put_pixel(gx as u32, gz as u32, shade_rgb(color_of(top_b[i]), hs));
            }
        }
        v_img.save(args.out_dir.join("voxel_topdown.png"))?;

        println!(
            "fill_chunk timings: sky={:.1} us ({} chunks), surface={:.1} us ({} chunks), underground={:.1} us ({} chunks)",
            if sky_chunks > 0 { sky_dur.as_micros() as f64 / sky_chunks as f64 } else { 0.0 },
            sky_chunks,
            if surf_chunks > 0 { surf_dur.as_micros() as f64 / surf_chunks as f64 } else { 0.0 },
            surf_chunks,
            if ug_chunks > 0 { ug_dur.as_micros() as f64 / ug_chunks as f64 } else { 0.0 },
            ug_chunks,
        );

        // 5: Vertical X-Y cross section (y in [-128..128]) revealing strata, soil, rivers, caves, ores.
        let cross_z = args.cross_z.unwrap_or(args.center_z);
        let cz_cross = cross_z.div_euclid(CHUNK_SIZE_I32);
        let lz_cross = cross_z.rem_euclid(CHUNK_SIZE_I32) as u8;
        let xs_h = 256usize; // y from -128 to +127
        let mut xs_img = RgbaImage::new(v_size as u32, xs_h as u32);
        let mut xs_blocks = vec![AIR_ID; v_size * xs_h];
        for cx in 0..v_chunks {
            let wcx = cx0 + cx;
            for cy in -4..4 {
                let c = ChunkCoordinate::new(wcx, cy, cz_cross);
                let mut chunk = MapChunk::new_empty_for_test_or_preview(c);
                mg.fill_chunk(c, &mut chunk);
                let base_y = cy * CHUNK_SIZE_I32;
                for lx in 0..CHUNK_SIZE {
                    let px = (cx * CHUNK_SIZE_I32 + lx as i32) as usize;
                    for ly in 0..CHUNK_SIZE {
                        let wy = base_y + ly as i32;
                        let py = (127 - wy) as usize;
                        xs_blocks[py * v_size + px] = chunk.get_block(ChunkOffset {
                            x: lx as u8,
                            y: ly as u8,
                            z: lz_cross,
                        });
                    }
                }
            }
        }
        for px in 0..v_size {
            let mut seen_solid = false;
            for py in 0..xs_h {
                let id = xs_blocks[py * v_size + px];
                let rgb = if id == AIR_ID {
                    if seen_solid {
                        [12, 10, 18] // cave air
                    } else {
                        [134, 182, 232] // open sky
                    }
                } else {
                    seen_solid = true;
                    color_of(id)
                };
                xs_img.put_pixel(px as u32, py as u32, Rgba([rgb[0], rgb[1], rgb[2], 255]));
            }
        }
        xs_img.save(args.out_dir.join("cross_section.png"))?;
        println!("Saved previews to {}", args.out_dir.display());
        anyhow::Ok(())
    })?;

    let _ = std::fs::remove_dir_all(work_dir);
    Ok(())
}
