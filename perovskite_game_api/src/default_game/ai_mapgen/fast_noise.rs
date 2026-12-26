// Auto-vectorizable f32 noise and deterministic integer hashing primitives.
// Zero LUTs, pure arithmetic, no unsafe code, deterministic across platforms.

#[inline(always)]
pub(crate) fn mix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

#[inline(always)]
pub(crate) fn hash2(seed: u32, x: i32, z: i32) -> u32 {
    let h = seed
        .wrapping_add((x as u32).wrapping_mul(0x9e37_79b1))
        .wrapping_add((z as u32).wrapping_mul(0x85eb_ca77));
    mix32(h)
}

#[inline(always)]
pub(crate) fn hash3(seed: u32, x: i32, y: i32, z: i32) -> u32 {
    let h = seed
        .wrapping_add((x as u32).wrapping_mul(0x9e37_79b1))
        .wrapping_add((y as u32).wrapping_mul(0xc2b2_ae3d))
        .wrapping_add((z as u32).wrapping_mul(0x85eb_ca77));
    mix32(h)
}

#[inline(always)]
pub(crate) fn hash2_f32(seed: u32, x: i32, z: i32) -> f32 {
    (hash2(seed, x, z) >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
pub(crate) fn hash3_f32(seed: u32, x: i32, y: i32, z: i32) -> f32 {
    (hash3(seed, x, y, z) >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
pub(crate) fn clamp01(t: f32) -> f32 {
    t.clamp(0.0, 1.0)
}

#[inline(always)]
pub(crate) fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp01((x - edge0) / (edge1 - edge0));
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
pub(crate) fn smootherstep01(t: f32) -> f32 {
    let t = clamp01(t);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

const GRAD2_X: [f32; 8] = [
    1.0,
    -1.0,
    0.0,
    0.0,
    0.707_106_77,
    -0.707_106_77,
    0.707_106_77,
    -0.707_106_77,
];
const GRAD2_Z: [f32; 8] = [
    0.0,
    0.0,
    1.0,
    -1.0,
    0.707_106_77,
    0.707_106_77,
    -0.707_106_77,
    -0.707_106_77,
];

#[inline(always)]
fn grad2_dot(h: u32, dx: f32, dz: f32) -> f32 {
    let idx = (h & 7) as usize;
    GRAD2_X[idx] * dx + GRAD2_Z[idx] * dz
}

/// 2D gradient noise in approximately [-1.0, 1.0].
#[inline(always)]
pub(crate) fn grad2_single(seed: u32, x: f32, z: f32) -> f32 {
    let xf = x.floor();
    let zf = z.floor();
    let xi = xf as i32;
    let zi = zf as i32;
    let tx = x - xf;
    let tz = z - zf;
    let u = fade(tx);
    let v = fade(tz);

    let g00 = grad2_dot(hash2(seed, xi, zi), tx, tz);
    let g10 = grad2_dot(hash2(seed, xi.wrapping_add(1), zi), tx - 1.0, tz);
    let g01 = grad2_dot(hash2(seed, xi, zi.wrapping_add(1)), tx, tz - 1.0);
    let g11 = grad2_dot(
        hash2(seed, xi.wrapping_add(1), zi.wrapping_add(1)),
        tx - 1.0,
        tz - 1.0,
    );

    let nx0 = lerp(g00, g10, u);
    let nx1 = lerp(g01, g11, u);
    lerp(nx0, nx1, v) * 1.414_213_5
}

/// Ridged 2D gradient noise in [0.0, 1.0], peaks along zero crossings.
#[inline(always)]
pub(crate) fn ridged2(seed: u32, x: f32, z: f32) -> f32 {
    let n = grad2_single(seed, x, z);
    let r = 1.0 - n.abs().min(1.0);
    r * r
}

/// Multi-octave 2D fBm noise in approximately [-1.0, 1.0].
#[inline]
pub(crate) fn fbm2(seed: u32, x: f32, z: f32, octaves: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = 1.0f32;
    for oct in 0..octaves {
        sum += amp
            * grad2_single(
                seed.wrapping_add(oct.wrapping_mul(1013)),
                x * freq,
                z * freq,
            );
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

/// Batch-evaluate one row of 32 samples of 2D gradient noise for auto-vectorization.
#[allow(dead_code)]
#[inline]
pub(crate) fn grad2_row_32(seed: u32, x_start: f32, dx: f32, z: f32, out: &mut [f32; 32]) {
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = grad2_single(seed, x_start + (i as f32) * dx, z);
    }
}

/// Evaluate a row-major `width * height` grid of multi-octave 2D fBm.
#[allow(dead_code)]
#[inline]
pub(crate) fn fbm2_grid(
    seed: u32,
    origin_x: f32,
    origin_z: f32,
    step: f32,
    width: usize,
    height: usize,
    scale: f32,
    octaves: u32,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), width * height);
    for gz in 0..height {
        let wz = (origin_z + (gz as f32) * step) * scale;
        let row = &mut out[gz * width..(gz + 1) * width];
        for (gx, dst) in row.iter_mut().enumerate() {
            let wx = (origin_x + (gx as f32) * step) * scale;
            *dst = fbm2(seed, wx, wz, octaves);
        }
    }
}

/// Evaluate a 2D cellular (Worley) feature returning (f1, f2) distances in cell units.
#[inline]
pub(crate) fn worley2_f1_f2(seed: u32, x: f32, z: f32, jitter: f32) -> (f32, f32) {
    let xi = x.floor() as i32;
    let zi = z.floor() as i32;
    let mut f1 = f32::MAX;
    let mut f2 = f32::MAX;
    for dz in -1..=1 {
        for dx in -1..=1 {
            let cx = xi.wrapping_add(dx);
            let cz = zi.wrapping_add(dz);
            let px = cx as f32 + 0.5 + (hash2_f32(seed, cx, cz) - 0.5) * jitter;
            let pz =
                cz as f32 + 0.5 + (hash2_f32(seed.wrapping_add(0x51a7), cx, cz) - 0.5) * jitter;
            let ddx = px - x;
            let ddz = pz - z;
            let d2 = ddx * ddx + ddz * ddz;
            if d2 < f1 {
                f2 = f1;
                f1 = d2;
            } else if d2 < f2 {
                f2 = d2;
            }
        }
    }
    (f1.sqrt(), f2.sqrt())
}

/// Coarse 3D value noise on a 9x9x9 lattice (stride 4 blocks across a 32x32x32 chunk),
/// indexed as `grid[x][z][y]`, outputting values in [-1.0, 1.0].
#[inline]
pub(crate) fn value3_coarse_9x9x9(
    seed: u32,
    base_x: i32,
    base_y: i32,
    base_z: i32,
    scale: f32,
) -> Box<[[[f32; 9]; 9]; 9]> {
    let mut grid = Box::new([[[0.0f32; 9]; 9]; 9]);
    for gx in 0..9 {
        let wx = (base_x + (gx as i32) * 4) as f32 * scale;
        let xf = wx.floor();
        let xi = xf as i32;
        let ux = fade(wx - xf);
        for gz in 0..9 {
            let wz = (base_z + (gz as i32) * 4) as f32 * scale;
            let zf = wz.floor();
            let zi = zf as i32;
            let uz = fade(wz - zf);
            for gy in 0..9 {
                let wy = (base_y + (gy as i32) * 4) as f32 * scale;
                let yf = wy.floor();
                let yi = yf as i32;
                let uy = fade(wy - yf);

                let c000 = hash3_f32(seed, xi, yi, zi);
                let c100 = hash3_f32(seed, xi + 1, yi, zi);
                let c010 = hash3_f32(seed, xi, yi + 1, zi);
                let c110 = hash3_f32(seed, xi + 1, yi + 1, zi);
                let c001 = hash3_f32(seed, xi, yi, zi + 1);
                let c101 = hash3_f32(seed, xi + 1, yi, zi + 1);
                let c011 = hash3_f32(seed, xi, yi + 1, zi + 1);
                let c111 = hash3_f32(seed, xi + 1, yi + 1, zi + 1);

                let x00 = lerp(c000, c100, ux);
                let x10 = lerp(c010, c110, ux);
                let x01 = lerp(c001, c101, ux);
                let x11 = lerp(c011, c111, ux);
                let y0 = lerp(x00, x10, uy);
                let y1 = lerp(x01, x11, uy);
                grid[gx][gz][gy] = lerp(y0, y1, uz) * 2.0 - 1.0;
            }
        }
    }
    grid
}

/// Trilinearly sample a `value3_coarse_9x9x9` grid at chunk-local `(lx, ly, lz)` in `0..32`.
#[inline(always)]
pub(crate) fn sample_coarse_9x9x9(grid: &[[[f32; 9]; 9]; 9], lx: u8, ly: u8, lz: u8) -> f32 {
    let gx = (lx >> 2) as usize;
    let gy = (ly >> 2) as usize;
    let gz = (lz >> 2) as usize;
    let tx = (lx & 3) as f32 * 0.25;
    let ty = (ly & 3) as f32 * 0.25;
    let tz = (lz & 3) as f32 * 0.25;

    let c000 = grid[gx][gz][gy];
    let c001 = grid[gx][gz][gy + 1];
    let c010 = grid[gx][gz + 1][gy];
    let c011 = grid[gx][gz + 1][gy + 1];
    let c100 = grid[gx + 1][gz][gy];
    let c101 = grid[gx + 1][gz][gy + 1];
    let c110 = grid[gx + 1][gz + 1][gy];
    let c111 = grid[gx + 1][gz + 1][gy + 1];

    let y00 = lerp(c000, c001, ty);
    let y01 = lerp(c010, c011, ty);
    let y10 = lerp(c100, c101, ty);
    let y11 = lerp(c110, c111, ty);

    let z0 = lerp(y00, y01, tz);
    let z1 = lerp(y10, y11, tz);
    lerp(z0, z1, tx)
}
