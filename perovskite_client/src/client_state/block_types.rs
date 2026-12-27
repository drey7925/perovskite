use anyhow::{ensure, Context, Result};
use perovskite_core::block_id::special_block_defs::UNLOADED_CHUNK_BLOCK_ID;
use perovskite_core::block_id::BlockId;
use std::collections::HashSet;
use std::num::NonZeroU32;

use crate::client_state::make_fallback_blockdef;
use bitvec::prelude as bv;
use perovskite_core::protocol::blocks::block_type_def::RenderInfo;
use perovskite_core::protocol::blocks::{
    BlockTypeDef, CubeRenderInfo, CubeRenderMode, CubeVariantEffect,
};
use perovskite_core::protocol::render::TextureReference;
use rustc_hash::FxHashMap;

pub(crate) struct ClientBlockTypeManager {
    block_defs: Vec<Option<BlockTypeDef>>,
    fallback_block_def: BlockTypeDef,
    light_propagators: bv::BitVec,
    light_emitters: Vec<u8>,
    weather_propagators: bv::BitVec,
    opaque_nonspecular_blocks: bv::BitVec,
    opaque_specular_blocks: bv::BitVec,
    solid_opaque_blocks: bv::BitVec,
    allow_suppression_same_base_block: bv::BitVec,
    allow_face_suppress_on_exact_match: bv::BitVec,
    transparent_render_blocks: bv::BitVec,
    transparent_with_specular: bv::BitVec,
    translucent_render_blocks: bv::BitVec,
    raytrace_present: bv::BitVec,
    raytrace_heavy: bv::BitVec,
    raytrace_fallback_render_blocks: bv::BitVec,
    name_to_id: FxHashMap<String, BlockId>,
    audio_emitters: Vec<Option<(NonZeroU32, f32)>>,
    lod_color_argb: Vec<LodColors>,
    sorted_block_names: Vec<String>,
    groups: Vec<String>,
    plugin_prefixes: Vec<String>,
}
impl ClientBlockTypeManager {
    pub(crate) fn new(server_defs: Vec<BlockTypeDef>) -> Result<ClientBlockTypeManager> {
        let max_id = server_defs
            .iter()
            .map(|x| x.id)
            .max()
            .with_context(|| "Server defs were empty")?;

        let mut block_defs = Vec::new();
        block_defs.resize_with(BlockId(max_id).index() + 1, || None);

        let mut light_propagators = bv::BitVec::new();
        light_propagators.resize(BlockId(max_id).index() + 1, false);
        let mut weather_propagators = bv::BitVec::new();
        weather_propagators.resize(BlockId(max_id).index() + 1, false);

        let mut opaque_nonspecular_blocks = bv::BitVec::new();
        opaque_nonspecular_blocks.resize(BlockId(max_id).index() + 1, false);
        let mut opaque_specular_blocks = bv::BitVec::new();
        opaque_specular_blocks.resize(BlockId(max_id).index() + 1, false);
        let mut solid_opaque_blocks = bv::BitVec::new();
        solid_opaque_blocks.resize(BlockId(max_id).index() + 1, false);
        let mut allow_suppression_same_base_block = bv::BitVec::new();
        allow_suppression_same_base_block.resize(BlockId(max_id).index() + 1, false);
        let mut allow_face_suppress_on_exact_match = bv::BitVec::new();
        allow_face_suppress_on_exact_match.resize(BlockId(max_id).index() + 1, false);

        let mut transparent_render_blocks = bv::BitVec::new();
        transparent_render_blocks.resize(BlockId(max_id).index() + 1, false);

        let mut transparent_with_specular = bv::BitVec::new();
        transparent_with_specular.resize(BlockId(max_id).index() + 1, false);

        let mut translucent_render_blocks = bv::BitVec::new();
        translucent_render_blocks.resize(BlockId(max_id).index() + 1, false);

        let mut raytrace_present = bv::BitVec::new();
        raytrace_present.resize(BlockId(max_id).index() + 1, false);
        let mut raytrace_heavy = bv::BitVec::new();
        raytrace_heavy.resize(BlockId(max_id).index() + 1, false);

        let mut raytrace_fallback_render_blocks = bv::BitVec::new();
        raytrace_fallback_render_blocks.resize(BlockId(max_id).index() + 1, false);

        let mut light_emitters = Vec::new();
        light_emitters.resize(BlockId(max_id).index() + 1, 0);
        let mut audio_emitters = Vec::new();
        audio_emitters.resize(BlockId(max_id).index() + 1, None);
        let mut lod_color_argb = Vec::new();
        // Copy out relevant fields, in case we add more (heavyweight) fields later
        lod_color_argb.resize(
            BlockId(max_id).index() + 1,
            LodColors {
                top_argb: 0xffff00ff,
                side_argb: 0xffff00ff,
                lod_orientation_bias: 0.0,
            },
        );
        let mut name_to_id = FxHashMap::default();
        let mut groups_set = HashSet::new();
        let mut plugin_prefixes_set = HashSet::new();

        for def in server_defs {
            groups_set.extend(def.groups.iter().cloned());
            if def.short_name.contains(':') {
                if let Some(prefix) = def.short_name.split(':').next() {
                    plugin_prefixes_set.insert(prefix.to_string());
                }
            }
            let id = BlockId(def.id);
            ensure!(id.variant() == 0);
            ensure!(block_defs[id.index()].is_none());
            name_to_id.insert(def.short_name.clone(), id);
            if def.allow_light_propagation {
                light_propagators.set(id.index(), true);
            }
            if def.allow_weather_propagation {
                weather_propagators.set(id.index(), true);
            }

            let light_emission = if def.light_emission > 15 {
                log::warn!(
                    "Clamping light emission of {} from {} to 15",
                    def.short_name,
                    def.light_emission
                );
                15
            } else {
                def.light_emission as u8
            };
            match &def.render_info {
                Some(ori @ RenderInfo::Cube(render_info)) => {
                    raytrace_present.set(id.index(), true);
                    if render_info.render_mode() == CubeRenderMode::SolidOpaque {
                        if has_any_specular_texture(&ori) {
                            opaque_specular_blocks.set(id.index(), true);
                        } else {
                            opaque_nonspecular_blocks.set(id.index(), true);
                        }
                        solid_opaque_blocks.set(
                            id.index(),
                            render_info.variant_effect() != CubeVariantEffect::Liquid
                                && render_info.variant_effect()
                                    != CubeVariantEffect::CubeVariantHeight,
                        );
                    }

                    if render_info.variant_effect() == CubeVariantEffect::Liquid {
                        allow_suppression_same_base_block.set(id.index(), true);
                        raytrace_heavy.set(id.index(), true);
                    }
                    // Only liquids blend smoothly to their neighbors
                    if render_info.variant_effect() == CubeVariantEffect::CubeVariantHeight {
                        allow_face_suppress_on_exact_match.set(id.index(), true);
                        raytrace_heavy.set(id.index(), true);
                    }
                }
                None | Some(RenderInfo::Empty(_)) => { /* pass */ }
                Some(RenderInfo::PlantLike(_)) => {
                    // present but fallback: write it into the buffer, but don't let it get used
                    // for primary rays
                    raytrace_present.set(id.index(), true);
                    // TODO: Remove this once we can render plants properly in primary rays
                    raytrace_fallback_render_blocks.set(id.index(), true);
                    raytrace_heavy.set(id.index(), true);
                    transparent_render_blocks.set(id.index(), true);
                }
                Some(RenderInfo::AxisAlignedBoxes(_)) => {
                    raytrace_present.set(id.index(), false);
                    raytrace_heavy.set(id.index(), false);
                    // set to fallback while raytracer can't do AABB
                    raytrace_fallback_render_blocks.set(id.index(), true);
                    transparent_render_blocks.set(id.index(), true);
                }
            }

            if def
                .render_info
                .as_ref()
                .is_some_and(has_any_dynamic_textures)
            {
                raytrace_present.set(id.index(), false);
                raytrace_fallback_render_blocks.set(id.index(), true);
            }

            let is_transparent = match &def.render_info {
                Some(RenderInfo::Cube(CubeRenderInfo { render_mode: x, .. })) => {
                    *x == i32::from(CubeRenderMode::Transparent)
                }
                // plant-like blocks always go into the transparent pass
                Some(RenderInfo::PlantLike(_)) => true,
                // axis-aligned boxes always go into the transparent pass
                Some(RenderInfo::AxisAlignedBoxes(_)) => true,
                Some(_) | None => false,
            };

            if is_transparent {
                transparent_render_blocks.set(id.index(), true);
            }

            let is_translucent = def.render_info.as_ref().is_some_and(|x| match x {
                RenderInfo::Cube(CubeRenderInfo { render_mode: x, .. }) => {
                    *x == i32::from(CubeRenderMode::Translucent)
                }
                _ => false,
            });

            // transparent_with_specular also includes translucent having specular
            if (is_transparent || is_translucent)
                && def
                    .render_info
                    .as_ref()
                    .is_some_and(has_any_specular_texture)
            {
                transparent_with_specular.set(id.index(), true);
            }

            if is_translucent {
                translucent_render_blocks.set(id.index(), true);
                raytrace_heavy.set(id.index(), true);
            }

            if let Some(sound_id) = NonZeroU32::new(def.sound_id) {
                audio_emitters[id.index()] = Some((sound_id, def.sound_volume));
            }

            light_emitters[id.index()] = light_emission;
            if let Some(lod_info) = def.lod_info {
                lod_color_argb[id.index()] = LodColors {
                    top_argb: lod_info.top_color_argb,
                    side_argb: lod_info.side_color_argb,
                    lod_orientation_bias: lod_info.lod_orientation_bias,
                };
            }
            block_defs[id.index()] = Some(def);
        }

        let mut groups: Vec<String> = groups_set.into_iter().collect();
        groups.sort_unstable();
        let mut plugin_prefixes: Vec<String> = plugin_prefixes_set.into_iter().collect();
        plugin_prefixes.sort_unstable();
        let mut sorted_block_names: Vec<String> = name_to_id.keys().cloned().collect();
        sorted_block_names.sort_unstable();

        Ok(ClientBlockTypeManager {
            block_defs,
            fallback_block_def: make_fallback_blockdef(),
            light_propagators,
            light_emitters,
            weather_propagators,
            opaque_nonspecular_blocks,
            opaque_specular_blocks,
            solid_opaque_blocks,
            allow_suppression_same_base_block,
            allow_face_suppress_on_exact_match,
            transparent_render_blocks,
            transparent_with_specular,
            translucent_render_blocks,
            raytrace_present,
            raytrace_heavy,
            raytrace_fallback_render_blocks,
            name_to_id,
            audio_emitters,
            lod_color_argb,
            sorted_block_names,
            groups,
            plugin_prefixes,
        })
    }

    pub(crate) fn all_block_defs(&self) -> impl Iterator<Item = &BlockTypeDef> {
        self.block_defs.iter().flatten()
    }

    pub(crate) fn groups(&self) -> &[String] {
        &self.groups
    }

    pub(crate) fn plugin_prefixes(&self) -> &[String] {
        &self.plugin_prefixes
    }

    pub(crate) fn sorted_blocks_by_name(&self) -> impl Iterator<Item = &BlockTypeDef> {
        self.sorted_block_names
            .iter()
            .map(|name| self.get_blockdef(self.name_to_id[name.as_str()]).unwrap())
    }

    pub(crate) fn debug_properties(&self, id: BlockId) -> String {
        let mut result = String::new();
        for (tag, data) in [
            ("OpaNS", &self.opaque_nonspecular_blocks),
            ("OpaSpec", &self.opaque_specular_blocks),
            ("SldOpa", &self.solid_opaque_blocks),
            ("光Prop", &self.light_propagators),
            ("SuppressBaseBlk", &self.allow_suppression_same_base_block),
            ("SuppressExact", &self.allow_face_suppress_on_exact_match),
            ("Transparent", &self.transparent_render_blocks),
            ("TransparSpec", &self.transparent_with_specular),
            ("Translucent", &self.translucent_render_blocks),
            ("Rt", &self.raytrace_present),
            ("RtHvy", &self.raytrace_heavy),
            ("RtFb", &self.raytrace_fallback_render_blocks),
        ] {
            if id.index() < data.len() && data[id.index()] {
                result += &format!("[{}]", tag);
            }
        }
        result
    }

    pub(crate) fn get_fallback_blockdef(&self) -> &BlockTypeDef {
        &self.fallback_block_def
    }
    pub(crate) fn get_blockdef(&self, id: BlockId) -> Option<&BlockTypeDef> {
        match self.block_defs.get(id.index()) {
            // none if get() failed due to bounds check
            None => None,
            Some(x) => {
                // Still an option, since we might be missing block defs from the server
                x.as_ref()
            }
        }
    }

    pub(crate) fn get_block_by_name(&self, name: &str) -> Option<BlockId> {
        self.name_to_id.get(name).copied()
    }

    /// Determines whether this block propagates light
    #[inline]
    pub(crate) fn propagates_light(&self, id: BlockId) -> bool {
        // Optimization note: This is called from the neighbor propagation code, which is single-threaded for
        // consistency. Unlike mesh generation, which can be parallelized to as many cores as are available, this
        // is *much* more important to speed up. Therefore, these functions get special implementations rather than
        // going through the usual get_blockdef() path. In particular, going through get_blockdef() involves large structs, hence cache pressure
        //
        // Todo: actually benchmark and optimize this. (this comment only provides rationale, but the code hasn't been optimized yet)
        // A typical cacheline on x86 has a size of 64 bytes == 512 bits. A typical l1d cache size is on the order of double-digit KiB -> triple digit kilobits
        // This is plenty of space to fit the bitvecs, although there will still be some cache misses since the chunk won't fit in a typical L1$.
        // Hence, a bitvec is the initial, and likely the fastest, approach. I can't imagine that bloom filtering would be cheap compared to bit reads, even if
        // we do have some caches misses along the way.
        //
        // n.b. the working set for the light propagation algorithm was at least 110 KiB with chunk16, and is presumably much
        // larger for chunk32.
        if id.index() < self.light_propagators.len() {
            self.light_propagators[id.index()]
        } else {
            // unknown blocks don't propagate light
            false
        }
    }

    /// Determines whether this block propagates weather
    #[inline]
    pub(crate) fn propagates_weather(&self, id: BlockId) -> bool {
        if id.index() < self.weather_propagators.len() {
            self.weather_propagators[id.index()]
        } else {
            // unknown blocks don't propagate weather
            false
        }
    }

    #[inline]
    pub(crate) fn light_emission(&self, id: BlockId) -> u8 {
        if id.index() < self.light_emitters.len() {
            self.light_emitters[id.index()]
        } else {
            0
        }
    }
    #[inline]
    pub(crate) fn is_opaque_nonspecular(&self, id: BlockId) -> bool {
        if id.index() < self.opaque_nonspecular_blocks.len() {
            self.opaque_nonspecular_blocks[id.index()]
        } else {
            // unknown blocks are solid opaque
            true
        }
    }

    #[inline]
    pub(crate) fn is_opaque_specular(&self, id: BlockId) -> bool {
        if id.index() < self.opaque_specular_blocks.len() {
            self.opaque_specular_blocks[id.index()]
        } else {
            false
        }
    }
    #[inline]
    pub(crate) fn is_solid_opaque(&self, id: BlockId) -> bool {
        if id.index() < self.solid_opaque_blocks.len() {
            self.solid_opaque_blocks[id.index()]
        } else {
            // unknown blocks are solid opaque
            true
        }
    }

    #[inline]
    pub(crate) fn allow_face_suppress_on_same_base_block(&self, id: BlockId) -> bool {
        if id.index() < self.allow_suppression_same_base_block.len() {
            self.allow_suppression_same_base_block[id.index()]
        } else {
            // unknown blocks are solid opaque
            false
        }
    }

    #[inline]
    pub(crate) fn allow_face_suppress_on_exact_match(&self, id: BlockId) -> bool {
        if id.index() < self.allow_face_suppress_on_exact_match.len() {
            self.allow_face_suppress_on_exact_match[id.index()]
        } else {
            // unknown blocks are solid opaque
            false
        }
    }
    /// Determines whether `neighbor` counts as "present" for the purposes of the
    /// neighbor-presence bits of the render selector (see
    /// [`perovskite_core::render_selector`]), when computing the selector for `block`.
    ///
    /// The current rule: a neighbor is present if it is a solid opaque cube, or if it is
    /// the same base block (so e.g. fence segments connect to each other regardless of
    /// their variants). This may be extended in the future, e.g. with a server-controlled
    /// connectivity group.
    #[inline]
    pub(crate) fn neighbor_present_for_selector(&self, block: BlockId, neighbor: BlockId) -> bool {
        self.is_solid_opaque(neighbor) || neighbor.equals_ignore_variant(block)
    }

    #[inline]
    pub(crate) fn is_transparent_render(&self, id: BlockId) -> bool {
        if id.index() < self.transparent_render_blocks.len() {
            self.transparent_render_blocks[id.index()]
        } else {
            // unknown blocks are solid opaque
            false
        }
    }

    #[inline]
    /// transparent_with_specular also includes translucent having specular
    pub(crate) fn is_transparent_with_specular(&self, id: BlockId) -> bool {
        if id.index() < self.transparent_with_specular.len() {
            self.transparent_with_specular[id.index()]
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn is_translucent_render(&self, id: BlockId) -> bool {
        if id.index() < self.translucent_render_blocks.len() {
            self.translucent_render_blocks[id.index()]
        } else {
            // unknown blocks are solid opaque
            false
        }
    }

    #[inline]
    pub(crate) fn is_raytrace_present(&self, id: BlockId) -> bool {
        if id.index() < self.raytrace_present.len() {
            self.raytrace_present[id.index()]
        } else {
            true
        }
    }

    // Unused: Currently only hybrid raytracing, but no reason why we wouldn't
    // distinguish light vs heavy blocks in the future
    #[allow(unused)]
    #[inline]
    pub(crate) fn is_raytrace_heavy(&self, id: BlockId) -> bool {
        if id.index() < self.raytrace_heavy.len() {
            self.raytrace_heavy[id.index()]
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn is_raytrace_fallback_render(&self, id: BlockId) -> bool {
        if id.index() < self.raytrace_fallback_render_blocks.len() {
            self.raytrace_fallback_render_blocks[id.index()]
        } else {
            // unknown blocks are solid opaque
            false
        }
    }

    #[inline]
    pub(crate) fn block_sound(&self, id: BlockId) -> Option<(NonZeroU32, f32)> {
        if id.index() < self.audio_emitters.len() {
            self.audio_emitters[id.index()]
        } else {
            None
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn lod_color_argb(&self, id: BlockId) -> LodColors {
        self.lod_color_argb_from_index(id.index())
    }

    #[inline]
    pub(crate) fn lod_color_argb_from_index(&self, index: usize) -> LodColors {
        if index < self.lod_color_argb.len() {
            self.lod_color_argb[index]
        } else {
            LodColors {
                top_argb: 0xff808080,
                side_argb: 0xff808080,
                lod_orientation_bias: 0.0,
            }
        }
    }

    pub(crate) fn block_defs(&self) -> &[Option<BlockTypeDef>] {
        &self.block_defs
    }
}

fn has_any_tex_with_predicate(
    ri: &RenderInfo,
    predicate: &impl Fn(&Option<TextureReference>) -> bool,
) -> bool {
    match ri {
        RenderInfo::Empty(_) => false,
        RenderInfo::Cube(cube) => {
            predicate(&cube.tex_right)
                || predicate(&cube.tex_left)
                || predicate(&cube.tex_top)
                || predicate(&cube.tex_bottom)
                || predicate(&cube.tex_front)
                || predicate(&cube.tex_back)
        }
        RenderInfo::PlantLike(plant) => predicate(&plant.tex),
        RenderInfo::AxisAlignedBoxes(aabbs) => aabbs.boxes.iter().any(|aabb| {
            predicate(&aabb.tex_right)
                || predicate(&aabb.tex_left)
                || predicate(&aabb.tex_top)
                || predicate(&aabb.tex_bottom)
                || predicate(&aabb.tex_front)
                || predicate(&aabb.tex_back)
        }),
    }
}

fn has_any_dynamic_textures(ri: &RenderInfo) -> bool {
    has_any_tex_with_predicate(ri, &has_dynamic_texture)
}

fn has_dynamic_texture(tex: &Option<TextureReference>) -> bool {
    tex.as_ref()
        .is_some_and(|x| x.crop.is_some_and(|x| x.dynamic.is_some()))
}

fn has_specular_channel(tex: &Option<TextureReference>) -> bool {
    tex.as_ref().is_some_and(|x| !x.rt_specular.is_empty())
}

fn has_any_specular_texture(ri: &RenderInfo) -> bool {
    has_any_tex_with_predicate(ri, &has_specular_channel)
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LodColors {
    pub top_argb: u32,
    pub side_argb: u32,
    pub lod_orientation_bias: f32,
}
