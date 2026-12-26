// Analytic Scale-0 plate tectonics and lithology provinces.
// Every elevation and uplift term is strictly continuous across Voronoi plate boundaries.

use std::f32::consts::TAU;

use super::fast_noise::{fbm2, grad2_single, hash2_f32, lerp, ridged2, smoothstep};

pub(crate) const PLATE_SCALE: f32 = 1536.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Lithology {
    GraniticShield = 0,
    CarbonateKarst = 1,
    SedimentaryBasin = 2,
    VolcanicProvince = 3,
}

impl Lithology {
    #[inline(always)]
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            0 => Lithology::GraniticShield,
            1 => Lithology::CarbonateKarst,
            2 => Lithology::SedimentaryBasin,
            _ => Lithology::VolcanicProvince,
        }
    }

    #[inline(always)]
    pub(crate) fn erodibility(self) -> f32 {
        match self {
            Lithology::GraniticShield => 0.45,
            Lithology::CarbonateKarst => 0.72,
            Lithology::SedimentaryBasin => 1.0,
            Lithology::VolcanicProvince => 0.62,
        }
    }

    #[inline(always)]
    pub(crate) fn talus_slope(self) -> f32 {
        // Max elevation drop per 32m macro cell before hillslope diffusion activates.
        match self {
            Lithology::GraniticShield => 18.0,
            Lithology::CarbonateKarst => 24.0,
            Lithology::SedimentaryBasin => 10.5,
            Lithology::VolcanicProvince => 16.0,
        }
    }

    #[inline(always)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Lithology::GraniticShield => "GraniticShield",
            Lithology::CarbonateKarst => "CarbonateKarst",
            Lithology::SedimentaryBasin => "SedimentaryBasin",
            Lithology::VolcanicProvince => "VolcanicProvince",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Plate {
    cx: f32,
    cz: f32,
    vx: f32,
    vz: f32,
    base_elevation: f32,
    is_continental: bool,
    lithology: Lithology,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TectonicSample {
    pub(crate) base_height: f32,
    pub(crate) uplift: f32,
    pub(crate) erodibility: f32,
    pub(crate) lithology: Lithology,
    pub(crate) base_temp: f32,
}

#[inline]
fn plate_for_cell(seed: u32, ix: i32, iz: i32) -> Plate {
    let s = seed.wrapping_add(0x27d4_eb2d);
    let jx = 0.14 + 0.72 * hash2_f32(s, ix, iz);
    let jz = 0.14 + 0.72 * hash2_f32(s.wrapping_add(1), ix, iz);
    let cx = (ix as f32 + jx) * PLATE_SCALE;
    let cz = (iz as f32 + jz) * PLATE_SCALE;

    let angle = hash2_f32(s.wrapping_add(2), ix, iz) * TAU;
    let speed = 0.35 + 0.65 * hash2_f32(s.wrapping_add(3), ix, iz);
    let vx = angle.cos() * speed;
    let vz = angle.sin() * speed;

    let cont_roll = hash2_f32(s.wrapping_add(4), ix, iz);
    let is_continental = cont_roll < 0.68;

    let lith_roll = hash2_f32(s.wrapping_add(6), ix, iz);
    let lithology = if !is_continental {
        Lithology::GraniticShield
    } else if lith_roll < 0.28 {
        Lithology::GraniticShield
    } else if lith_roll < 0.56 {
        Lithology::CarbonateKarst
    } else if lith_roll < 0.84 {
        Lithology::SedimentaryBasin
    } else {
        Lithology::VolcanicProvince
    };

    let elev_roll = hash2_f32(s.wrapping_add(5), ix, iz);
    let base_elevation = if !is_continental {
        -34.0 + elev_roll * 20.0
    } else if lithology == Lithology::CarbonateKarst {
        // Karst platforms sit modestly above sea level natively (smoothly blended across margins).
        16.0 + elev_roll * 16.0
    } else {
        10.0 + elev_roll * 24.0
    };

    Plate {
        cx,
        cz,
        vx,
        vz,
        base_elevation,
        is_continental,
        lithology,
    }
}

#[inline]
pub(crate) fn sample(seed: u32, x: f32, z: f32) -> TectonicSample {
    // 3-octave domain warp so coastlines and mountain arcs curve organically.
    let warp_s = seed.wrapping_add(0x1656_67b1);
    let wx = x
        + grad2_single(warp_s, x * (1.0 / 1150.0), z * (1.0 / 1150.0)) * 390.0
        + grad2_single(
            warp_s.wrapping_add(11),
            x * (1.0 / 420.0),
            z * (1.0 / 420.0),
        ) * 135.0
        + grad2_single(
            warp_s.wrapping_add(19),
            x * (1.0 / 180.0),
            z * (1.0 / 180.0),
        ) * 42.0;
    let wz = z
        + grad2_single(
            warp_s.wrapping_add(23),
            x * (1.0 / 1150.0),
            z * (1.0 / 1150.0),
        ) * 390.0
        + grad2_single(
            warp_s.wrapping_add(37),
            x * (1.0 / 420.0),
            z * (1.0 / 420.0),
        ) * 135.0
        + grad2_single(
            warp_s.wrapping_add(43),
            x * (1.0 / 180.0),
            z * (1.0 / 180.0),
        ) * 42.0;

    let gx = (wx / PLATE_SCALE).floor() as i32;
    let gz = (wz / PLATE_SCALE).floor() as i32;

    let mut d1_sq = f32::MAX;
    let mut d2_sq = f32::MAX;
    let mut p1 = plate_for_cell(seed, gx, gz);
    let mut p2 = p1;

    for dz in -2..=2 {
        for dx in -2..=2 {
            let p = plate_for_cell(seed, gx + dx, gz + dz);
            let rx = p.cx - wx;
            let rz = p.cz - wz;
            let d_sq = rx * rx + rz * rz;
            if d_sq < d1_sq {
                d2_sq = d1_sq;
                p2 = p1;
                d1_sq = d_sq;
                p1 = p;
            } else if d_sq < d2_sq {
                d2_sq = d_sq;
                p2 = p;
            }
        }
    }

    let d1 = d1_sq.sqrt();
    let d2 = d2_sq.sqrt();
    let d_edge = (d2 - d1).max(0.0);

    // Symmetric boundary normal pointing from plate 1 toward plate 2.
    let bx = p2.cx - p1.cx;
    let bz = p2.cz - p1.cz;
    let blen = (bx * bx + bz * bz).sqrt().max(1.0);
    let nx = bx / blen;
    let nz = bz / blen;
    let v_conv = (p1.vx - p2.vx) * nx + (p1.vz - p2.vz) * nz;

    // Smoothly blend base elevation & erodibility across every plate margin (strictly C1 at d_edge=0).
    let margin_blend = smoothstep(0.0, 560.0, d_edge);
    let edge_avg_elev = 0.5 * (p1.base_elevation + p2.base_elevation);
    let mut base_height = lerp(edge_avg_elev, p1.base_elevation, margin_blend);
    let erodibility = lerp(
        0.5 * (p1.lithology.erodibility() + p2.lithology.erodibility()),
        p1.lithology.erodibility(),
        margin_blend,
    );

    // Rich continental interior hills, broad valleys, and upland basins (no flat plateaus!).
    let interior_fbm = fbm2(
        seed.wrapping_add(0x4cf5_ad43),
        wx * (1.0 / 950.0),
        wz * (1.0 / 950.0),
        3,
    );
    let interior_ridge = ridged2(
        seed.wrapping_add(0x4cf5_ad99),
        wx * (1.0 / 1100.0),
        wz * (1.0 / 1100.0),
    );
    let cont_weight = smoothstep(-8.0, 12.0, base_height);
    base_height +=
        interior_fbm * lerp(10.0, 26.0, cont_weight) + (interior_ridge - 0.32) * 24.0 * cont_weight;

    // Symmetric fold modulation (does not flip sign when p1/p2 swap across d_edge=0).
    let fold = ridged2(
        seed.wrapping_add(0x632b_e59b),
        wx * (1.0 / 480.0),
        wz * (1.0 / 480.0),
    );

    // Fade asymmetric side-specific features to 0 at d_edge = 0 so coastlines never form sheer walls.
    let side_fade = smoothstep(0.0, 320.0, d_edge);
    let mut uplift = 0.0f32;

    match (p1.is_continental, p2.is_continental) {
        (true, true) => {
            if v_conv > 0.10 {
                // Continent-continent collision: broad folded alpine orogen (symmetric at seam).
                let strength = smoothstep(0.10, 0.80, v_conv);
                let falloff = (-(d_edge / 460.0).powi(2)).exp();
                uplift += strength * falloff * (72.0 + 92.0 * fold);
            } else if v_conv < -0.16 {
                // Continental rift: sunken graben trough flanked by rift shoulders (symmetric at seam).
                let strength = smoothstep(-0.16, -0.80, v_conv);
                let graben = (-(d_edge / 150.0).powi(2)).exp();
                let shoulder = (-((d_edge - 300.0) / 160.0).powi(2)).exp();
                base_height -= strength * graben * 24.0;
                uplift += strength * shoulder * (28.0 + 24.0 * fold);
            } else {
                // Transform / passive continental suture: gentle hills.
                let hill = (-(d_edge / 320.0).powi(2)).exp();
                uplift += hill * (12.0 + 18.0 * fold);
            }
        }
        (true, false) => {
            if v_conv > 0.10 {
                // Active continental margin: coastal cordillera smoothly rising inland from shore.
                let strength = smoothstep(0.10, 0.78, v_conv);
                let falloff = (-((d_edge - 260.0) / 280.0).powi(2)).exp();
                uplift += strength * side_fade * falloff * (64.0 + 78.0 * fold);
            } else {
                // Passive margin gently sloping down to shelf.
                let shelf = (-(d_edge / 300.0).powi(2)).exp();
                base_height -= shelf * 5.0;
            }
        }
        (false, true) => {
            if v_conv > 0.10 {
                // Subduction trench smoothly descending offshore.
                let strength = smoothstep(0.10, 0.78, v_conv);
                let trench = (-((d_edge - 200.0) / 220.0).powi(2)).exp();
                base_height -= strength * side_fade * trench * 24.0;
            }
        }
        (false, false) => {
            if v_conv > 0.22 {
                // Oceanic island arc + flanking trench (faded cleanly at seam).
                let strength = smoothstep(0.22, 0.90, v_conv);
                let arc = (-((d_edge - 180.0) / 120.0).powi(2)).exp();
                uplift += strength * side_fade * arc * (52.0 + 48.0 * fold);
            } else if v_conv < -0.20 {
                // Mid-ocean spreading ridge (symmetric at seam).
                let strength = smoothstep(-0.20, -0.80, v_conv);
                let ridge = (-(d_edge / 200.0).powi(2)).exp();
                base_height += strength * ridge * 18.0;
            }
        }
    }

    // Volcanic cones faded smoothly away from plate boundaries.
    if p1.lithology == Lithology::VolcanicProvince && p1.is_continental {
        let cone = ridged2(
            seed.wrapping_add(0x7f4a_7c15),
            wx * (1.0 / 560.0),
            wz * (1.0 / 560.0),
        );
        uplift += side_fade * (cone - 0.50).max(0.0) * 82.0;
    }

    // Broad climate temperature wave (~4500m-9000m) keeping lowlands temperate and alpine peaks snowy.
    let temp_s = seed.wrapping_add(0x517c_c1b7);
    let temp_wave = 0.64
        + 0.22
            * (z * (TAU / 8200.0)
                + grad2_single(temp_s, x * (1.0 / 2800.0), z * (1.0 / 2800.0)) * 2.4)
                .sin()
        + 0.12
            * grad2_single(
                temp_s.wrapping_add(7),
                x * (1.0 / 2200.0),
                z * (1.0 / 2200.0),
            );
    let base_temp = temp_wave.clamp(0.36, 0.94);

    TectonicSample {
        base_height: base_height + uplift * 0.62,
        uplift,
        erodibility,
        lithology: p1.lithology,
        base_temp,
    }
}
