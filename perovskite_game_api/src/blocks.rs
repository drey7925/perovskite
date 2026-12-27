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

use std::fmt::{Debug, Formatter};
use std::time::Duration;

use crate::NonExhaustive;
use anyhow::{bail, Context, Result};
use perovskite_core::chat::ChatMessage;
use perovskite_core::constants::CHUNK_SIZE_U8;
use perovskite_core::protocol::blocks::{InteractKeyOption, SolidPhysicsInfo};
use perovskite_core::protocol::items::item_def::Appearance;
use perovskite_core::vertical_occlusion::Occlusions;
use perovskite_core::{
    block_id::{special_block_defs::AIR_ID, BlockId},
    constants::{
        block_groups::{DEFAULT_GAS, DEFAULT_LIQUID, DEFAULT_SOLID, TRIVIALLY_REPLACEABLE},
        items::default_item_interaction_rules,
        textures::FALLBACK_UNKNOWN_TEXTURE,
    },
    coordinates::{BlockCoordinate, ChunkCoordinate, ChunkOffset},
    protocol::{
        self,
        blocks::{
            block_type_def::{PhysicsInfo, RenderInfo},
            AxisAlignedBox, AxisAlignedBoxRotation, AxisAlignedBoxes, BlockTypeDef, CubeRenderInfo,
            CubeRenderMode, CubeVariantEffect, Empty, PlantLikeRenderInfo,
        },
        items::{self as items_proto, item_def::QuantityType, ItemDef},
        render::TextureReference,
    },
};
/// Unstable re-export of the raw blocks API. This API is subject to
/// breaking changes that do not follow semver, before 1.0
#[cfg(feature = "unstable_api")]
pub use perovskite_server::game_state::blocks as server_api;

/// Bit layout of the render selector, used for conditional axis-aligned box geometry
/// (see [`AxisAlignedBoxesAppearanceBuilder::add_box_with_variant_mask`]).
pub use perovskite_core::render_selector;
use perovskite_server::game_state::game_map::neighbors::ChunkNeighbors;

use crate::default_game::block_groups::VARIANT_ENCODES_PLACER;
use crate::{
    game_builder::{BlockName, GameBuilder, ItemName, StaticItemName},
    maybe_export,
};
use perovskite_server::game_state::items::{
    ItemInteractionResult, PlaceHandler, PointeeBlockCoords,
};
use perovskite_server::game_state::{
    blocks::{BlockInteractionResult, BlockType, ExtendedData, InlineInteractionHandler},
    event::HandlerContext,
    game_map::timers::{BulkUpdateCallback, TimerState, VerticalNeighborTimerCallback},
    game_map::{CasOutcome, MapChunk},
    items::{Item, ItemStack},
};
use perovskite_server::media::SoundKey;

/// The parameter passed to the dropped item closure (see [`DroppedItem::Dynamic`]).
///
/// This may gain additional fields in the future.
#[derive(Clone, Debug)]
pub struct DroppedItemClosureParam {
    pub coord: BlockCoordinate,
    pub variant: u16,
    pub _ne: NonExhaustive,
}

/// The item obtained when the block is dug.
// TODO stabilize item stack and expose a vec<itemstack> option
#[non_exhaustive]
pub enum DroppedItem {
    None,
    Fixed(String, u32),
    Dynamic(Box<dyn Fn(DroppedItemClosureParam) -> (StaticItemName, u32) + Sync + Send + 'static>),
    NotDiggable,
}
impl DroppedItem {
    pub fn dynamic<F>(closure: F) -> Self
    where
        F: Fn(DroppedItemClosureParam) -> (StaticItemName, u32) + Sync + Send + 'static,
    {
        Self::Dynamic(Box::new(closure))
    }

    pub(crate) fn build_dig_handler_inner<F>(
        closure: F,
        _game_builder: &GameBuilder,
    ) -> Box<InlineInteractionHandler>
    where
        F: Fn(DroppedItemClosureParam) -> Vec<ItemStack> + Sync + Send + 'static,
    {
        Box::new(move |ctx, target_block, ext_data, stack| {
            if ext_data
                .iter()
                .flat_map(|ext| ext.inventories.values())
                .flat_map(|inv| inv.contents())
                .any(|stack| stack.is_some())
            {
                ctx.send_initiator_chat_message(ChatMessage::new_server_error(
                    "Block inventories not empty",
                ));
                return Ok(Default::default());
            }

            let block_type = ctx.block_types().get_block(*target_block)?.0;
            let variant = target_block.variant();

            if let Some((_, wear)) = ctx.items().dig_time_and_wear(stack, block_type)? {
                *target_block = AIR_ID;
                ext_data.clear();

                Ok(BlockInteractionResult {
                    item_stacks: closure(DroppedItemClosureParam {
                        coord: ctx.location(),
                        variant,
                        _ne: NonExhaustive(()),
                    }),
                    tool_wear: wear,
                })
            } else {
                Ok(Default::default())
            }
        })
    }

    pub(crate) fn get_item(&self, coord: BlockCoordinate, variant: u16) -> Vec<ItemStack> {
        match &self {
            DroppedItem::None => {
                vec![]
            }
            DroppedItem::Fixed(item, count) => {
                vec![ItemStack {
                    proto: protocol::items::ItemStack {
                        item_name: item.clone(),
                        quantity: *count,
                        current_wear: 1,
                        quantity_type: Some(items_proto::item_stack::QuantityType::Stack(256)),
                    },
                }]
            }
            DroppedItem::Dynamic(closure) => {
                let (item, count) = closure(DroppedItemClosureParam {
                    coord,
                    variant,
                    _ne: NonExhaustive(()),
                });
                vec![ItemStack {
                    proto: protocol::items::ItemStack {
                        item_name: item.0.to_string(),
                        quantity: count,
                        current_wear: 1,
                        quantity_type: Some(items_proto::item_stack::QuantityType::Stack(256)),
                    },
                }]
            }
            DroppedItem::NotDiggable => {
                vec![]
            }
        }
    }

    pub(crate) fn build_dig_handler(
        self,
        game_builder: &GameBuilder,
    ) -> Box<InlineInteractionHandler> {
        match self {
            DroppedItem::None => Self::build_dig_handler_inner(|_| Vec::new(), game_builder),
            DroppedItem::Fixed(item, count) => Self::build_dig_handler_inner(
                move |_| {
                    vec![ItemStack {
                        proto: protocol::items::ItemStack {
                            item_name: item.clone(),
                            quantity: count,
                            current_wear: 1,
                            quantity_type: Some(items_proto::item_stack::QuantityType::Stack(256)),
                        },
                    }]
                },
                game_builder,
            ),
            DroppedItem::Dynamic(closure) => Self::build_dig_handler_inner(
                move |param| {
                    let (item, count) = closure(param);
                    vec![ItemStack {
                        proto: protocol::items::ItemStack {
                            item_name: item.0.to_string(),
                            quantity: count,
                            current_wear: 1,
                            quantity_type: Some(items_proto::item_stack::QuantityType::Stack(256)),
                        },
                    }]
                },
                game_builder,
            ),
            DroppedItem::NotDiggable => Box::new(|ctx, block, _, _| {
                tracing::warn!(
                    "Block {:?} is not diggable, but {:?} tried to dig it",
                    block,
                    ctx.initiator()
                );
                Ok(Default::default())
            }),
        }
    }
}
#[cfg(feature = "unstable_api")]
pub type ExtendedDataInitializer = Box<
    dyn Fn(HandlerContext, PointeeBlockCoords, &ItemStack) -> Result<Option<ExtendedData>>
        + Send
        + Sync,
>;

#[cfg(not(feature = "unstable_api"))]
pub(crate) type ExtendedDataInitializer = Box<
    dyn Fn(HandlerContext, PointeeBlockCoords, &ItemStack) -> Result<Option<ExtendedData>>
        + Send
        + Sync,
>;
#[cfg(not(feature = "unstable_api"))]
pub(crate) type ExtraVariantFunc =
    Box<dyn Fn(HandlerContext, PointeeBlockCoords, &ItemStack, u16) -> Result<u16> + Send + Sync>;
#[cfg(feature = "unstable_api")]
pub type ExtraVariantFunc =
    Box<dyn Fn(HandlerContext, PointeeBlockCoords, &ItemStack, u16) -> Result<u16> + Send + Sync>;

/// Defines how the lower handful of bits of the variant are used.
///
/// This only contains options that correspond to special engine logic, and is not complete - e.g.
/// dynamically cropped textures are not supported here (as their API, use-cases, etc are still in flux)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockVariantLowerBits {
    /// Variant has no effect
    None,
    /// Rotate the block depending on its variant. When placing, use player face direction to
    /// specify rotation. The lower 2 bits of the variant are used for this.
    RotateNesw,
    /// Variant 0-7 adjusts height. Currently,
    LiquidLikeHeight,
}

/// Defines how the upper two bits of the variant are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockVariantUpperBits {
    /// Leave the upper bits alone
    ForceNone,
    /// The upper bits encode how and why the block was placed.
    /// 0x000: placed by maogeb
    /// 0x800: placed by player
    /// 0x400: placed by auto-builder
    /// 0xc00: reserved for future use
    EncodePlacerIfPossible,
    /// Same as EncodePlacerIfPossible, but will panic if the block has incompatible
    /// variant settings.
    ForceEncodePlacer,
}

/// Represents a block built by [GameBuilder::add_block]
#[derive(Debug, Clone)]
pub struct BuiltBlock {
    /// The ID of the block
    pub id: BlockId,
    /// The autogenerated item for this blocktype
    pub item_name: ItemName,
}

/// The type of matter that this block is. This affects physics, tool interactions, and auto-applied [block groups](crate::constants::block_groups).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatterType {
    /// Most tools target this block, and can try to dig it.
    Solid,
    /// Most tools target *through* this block, and most placed blocks can displace this block (removing it if the placed block occupies the same space).
    /// Buckets can target this block.
    Liquid,
    /// Most tools target *through* this block, and most placed blocks can displace this block (removing it if the placed block occupies the same space).
    /// The item interactions of this block are not yet well-defined, but will likely follow game content/plugins that are created in the future.
    Gas,
}

/// Builder for simple blocks.
/// Note that there are behaviors that this builder cannot express, but
/// [perovskite_server::game_state::blocks::BlockType] can express.
///
/// As a bridge to allow the convenience of the block builder with custom logic,
/// `BlockBuilder::add_modifier` allows arbitrary modifications and handlers to be added to the
/// block (only when the `unstable_api` feature is enabled)
#[must_use = "Builders do nothing unless used; setters will return a new builder."]
pub struct BlockBuilder {
    _block_name: String,
    item: Item,
    dropped_item: DroppedItem,
    modifiers: Vec<Box<dyn FnOnce(&mut BlockType)>>,
    item_modifiers: Vec<Box<dyn FnOnce(&mut Item)>>,
    /// Same parameters as [perovskite_server::game_state::items::PlaceHandler]
    extended_data_initializer: Option<ExtendedDataInitializer>,
    extra_variant_func: Option<ExtraVariantFunc>,
    // Exposed within the crate while not all APIs are complete
    pub(crate) client_info: BlockTypeDef,
    footstep_sound_override: Option<Vec<SoundKey>>,
    variant_lower_bits: BlockVariantLowerBits,
    variant_upper_bits: BlockVariantUpperBits,
    liquid_flow_period: Option<Duration>,
    falls_down: bool,
    matter_type: MatterType,
    trivially_replaceable: bool,
    lod_orientation_bias: f32,
    override_lod_info: Option<protocol::blocks::LodInfo>,
}
impl BlockBuilder {
    /// Create a new block builder that will build a block and a corresponding inventory
    /// item for it.
    pub fn new(name: impl Into<BlockName>) -> BlockBuilder {
        let name = name.into().0;
        let item = Item {
            place_on_block_handler: Some(Box::new(|_, _, _| {
                panic!("Incomplete place_handler; item registration was not completed properly");
            })),
            ..Item::default_with_proto(ItemDef {
                short_name: name.clone(),
                display_name: name.clone(),
                appearance: Some(Appearance::BlockApperance(name.clone())),
                groups: vec![],
                interaction_rules: default_item_interaction_rules(),
                quantity_type: Some(QuantityType::Stack(256)),
                sort_key: "".to_string(),
                tool_range: 6.0,
            })
        };

        BlockBuilder {
            _block_name: name.clone(),
            item,
            dropped_item: DroppedItem::Fixed(name.clone(), 1),
            modifiers: vec![],
            item_modifiers: vec![],
            extended_data_initializer: None,
            extra_variant_func: None,
            client_info: BlockTypeDef {
                id: 0,
                short_name: name.clone(),
                base_dig_time: 1.0,
                groups: vec![],
                wear_multiplier: 1.0,
                light_emission: 0,
                allow_light_propagation: false,
                footstep_sound: vec![],
                footstep_rate: 1.0,
                render_info: Some(RenderInfo::Cube(CubeRenderInfo {
                    tex_left: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                    tex_right: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                    tex_top: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                    tex_bottom: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                    tex_front: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                    tex_back: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                    // todo autodetect this
                    render_mode: CubeRenderMode::SolidOpaque.into(),
                    variant_effect: CubeVariantEffect::None.into(),
                })),
                tool_custom_hitbox: None,
                physics_info: Some(PhysicsInfo::Solid(SolidPhysicsInfo {
                    variant_effect: CubeVariantEffect::None.into(),
                })),
                sound_id: 0,
                sound_volume: 0.0,
                interact_key_option: vec![],
                has_client_extended_data: false,
                lod_info: Some(protocol::blocks::LodInfo {
                    // Generic grey for now
                    top_color_argb: 0xff808080,
                    side_color_argb: 0xff808080,
                    lod_orientation_bias: 0.0,
                }),
                static_hover_text: String::new(),
                allow_weather_propagation: false,
            },
            variant_lower_bits: BlockVariantLowerBits::None,
            variant_upper_bits: BlockVariantUpperBits::EncodePlacerIfPossible,
            footstep_sound_override: None,
            liquid_flow_period: None,
            falls_down: false,
            matter_type: MatterType::Solid,
            trivially_replaceable: false,
            lod_orientation_bias: 0.0,
            override_lod_info: None,
        }
    }
    /// Sets the item which will be given to a player that digs this block.
    ///
    /// By default, the block will drop the corresponding item with the same name
    /// (e.g. block `foo:dirt` will drop item `foo:dirt`).
    ///
    /// Note that even if a block (e.g. `foo:iron_ore`) drops a different material
    /// (`foo:iron_ore_chunk`), an item `foo:iron_ore` will be registered. That item
    /// may be unobtainable without special game admin abilities, but if obtained
    /// it will still place the indicated block.
    pub fn set_simple_dropped_item(mut self, item_name: &str, count: u32) -> Self {
        self.dropped_item = DroppedItem::Fixed(item_name.into(), count);
        self
    }

    /// Sets the sort key for the item in inventories/menus
    pub fn set_item_sort_key(mut self, sort_key: impl Into<String>) -> Self {
        self.item.proto.sort_key = sort_key.into();
        self
    }

    /// Sets a closure that indicates what item a player will get when digging this
    /// block. Examples may include randomized drop rates.
    ///
    /// This closure takes no arguments. In the future, additional setters may be
    /// added that take closures with parameters to provide more details about the
    /// block being dug; this will be done in a non-API-breaking way.
    #[deprecated(
        since = "0.2.1",
        note = "Construct a DroppedItem w/ a closure instead and pass it to set_dropped_item"
    )]
    pub fn set_dropped_item_closure(
        mut self,
        closure: impl Fn() -> (StaticItemName, u32) + Send + Sync + 'static,
    ) -> Self {
        self.dropped_item = DroppedItem::dynamic(move |_param| closure());
        self
    }

    /// Sets the item dropped when the block is dug
    pub fn set_dropped_item(mut self, dropped_item: DroppedItem) -> Self {
        self.dropped_item = dropped_item;
        self
    }

    /// Sets a closure that indicates what item a player will get when digging this
    /// block. Examples may include a different number of items based on the variant
    pub fn set_dropped_item_closure_extended(
        mut self,
        closure: impl Fn(DroppedItemClosureParam) -> (StaticItemName, u32) + Send + Sync + 'static,
    ) -> Self {
        self.dropped_item = DroppedItem::dynamic(closure);
        self
    }

    /// Sets that this block should drop nothing when dug
    pub fn set_no_drops(mut self) -> Self {
        self.dropped_item = DroppedItem::None;
        self
    }

    /// Adds a group to the list of groups for this block.
    /// These can affect diggability, dig speed, and other behavior in
    /// the map.
    ///
    /// See [perovskite_core::constants::block_groups] and [crate::default_game::block_groups] for some useful values.
    pub fn add_block_group(mut self, group: impl Into<String>) -> Self {
        let group = group.into();
        if !self.client_info.groups.contains(&group) {
            self.client_info.groups.push(group);
        }
        self
    }

    /// Adds multiple block groups to the list of groups for this block.
    /// These can affect diggability, dig speed, and other behavior in
    /// the map.
    ///
    /// See [perovskite_core::constants::block_groups] and [crate::default_game::block_groups] for some useful values.
    pub fn add_block_groups(mut self, groups: impl IntoIterator<Item = impl Into<String>>) -> Self {
        for group in groups {
            self = self.add_block_group(group);
        }
        self
    }

    /// Sets that this block should not be diggable
    pub fn set_not_diggable(mut self) -> Self {
        self.dropped_item = DroppedItem::NotDiggable;
        self
    }

    /// Adds a group to the list of groups for the item corresponding to this block.
    /// These can affect crafting with this block (crafting API is TBD)
    ///
    /// See [perovskite_core::constants::item_groups] for useful values.
    pub fn add_item_group(mut self, group: impl Into<String>) -> Self {
        self.item.proto.groups.push(group.into());
        self
    }

    /// Adds groups to the list of groups for the item corresponding to this block.
    /// These can affect crafting with this block (crafting API is TBD)
    ///
    /// See [perovskite_core::constants::item_groups] for useful values.
    pub fn add_item_groups(mut self, groups: impl IntoIterator<Item = impl Into<String>>) -> Self {
        for group in groups {
            self = self.add_item_group(group);
        }
        self
    }
    /// Set the display name visible when hovering in the inventory.
    pub fn set_display_name(mut self, display_name: impl Into<String>) -> Self {
        self.item.proto.display_name = display_name.into();
        self
    }

    /// Set the text shown when the block is hovered.
    ///
    /// Note that certain other changes done via `BlockBuilder::add_modifier` (e.g.
    /// client extended data) will take precedence over this.
    pub fn set_static_hover_text(mut self, text: impl Into<String>) -> Self {
        self.client_info.static_hover_text = text.into();
        self
    }

    /// Set the relative amount of wear applied to tools that dig this block. (1.0 by default)
    pub fn set_wear_multiplier(mut self, wear_multiplier: f64) -> Self {
        self.client_info.wear_multiplier = wear_multiplier;
        self
    }

    /// Set the base time (in seconds) required to dig this block with a matching tool. (1.0 by default)
    pub fn set_base_dig_time(mut self, base_dig_time: f64) -> Self {
        self.client_info.base_dig_time = base_dig_time;
        self
    }

    /// Sets the color of the block in the far geometry. Accepts a color in ARGB format,
    /// e.g. 0xffff0000 for red. Note that this will take precedence over any value set by
    /// `set_lod_orientation_bias`.
    pub fn override_lod_colors(
        mut self,
        top_argb: u32,
        side_argb: u32,
        lod_orientation_bias: f32,
    ) -> Self {
        self.override_lod_info = Some(protocol::blocks::LodInfo {
            top_color_argb: top_argb,
            side_color_argb: side_argb,
            lod_orientation_bias,
        });
        self
    }

    /// Sets the orientation bias of the block in the far geometry. This affects
    /// how this block is seen from a distance.
    /// When positive, bias toward seeing the top texture. When negative, bias toward seeing the side texture.
    ///
    /// Note that `override_lod_colors` will take precedence over this value.
    pub fn set_lod_orientation_bias(mut self, lod_orientation_bias: f32) -> Self {
        self.lod_orientation_bias = lod_orientation_bias;
        self
    }

    maybe_export!(
        /// Run arbitrary changes on the block definition just before it's registered
        fn add_modifier(
            mut self,
            modifier: impl FnOnce(&mut BlockType) + Send + Sync + 'static,
        ) -> Self {
            self.modifiers.push(Box::new(modifier));
            self
        }
    );
    maybe_export!(
        /// Run arbitrary changes on the associated item definition just before it's registered
        fn add_item_modifier(
            mut self,
            modifier: impl FnOnce(&mut Item) + Send + Sync + 'static,
        ) -> Self {
            self.item_modifiers.push(Box::new(modifier));
            self
        }
    );
    maybe_export!(
        /// Sets a function to generate extended data just before the block is placed
        /// This may be run even if the block is not placed due to a conflicting material
        fn set_extended_data_initializer(
            mut self,
            extended_data_initializer: ExtendedDataInitializer,
        ) -> Self {
            self.extended_data_initializer = Some(extended_data_initializer);
            self
        }
    );

    maybe_export!(
        /// Sets a function to tweak the variant just before the block is placed
        /// This may be run even if the block is not placed due to a conflicting material
        fn set_extra_variant_func(mut self, func: ExtraVariantFunc) -> Self {
            self.extra_variant_func = Some(func);
            self
        }
    );

    maybe_export!(
        /// Adds a named entry to the interact key menu. Signature TBD.
        /// If you only need one option, but want to show it to the user to
        /// convey the meaning of interaction, internal_name can be left empty
        fn add_interact_key_menu_entry(
            mut self,
            internal_name: impl Into<String>,
            display_name: impl Into<String>,
        ) -> Self {
            self.client_info
                .interact_key_option
                .push(InteractKeyOption {
                    id: internal_name.into(),
                    label: display_name.into(),
                });
            self
        }
    );

    /// Set the appearance of the block to that specified by the given builder
    pub fn set_appearance(self, appearance: BlockAppearanceBuilder) -> Self {
        match appearance {
            BlockAppearanceBuilder::Cube(c) => self.set_cube_appearance(c),
            BlockAppearanceBuilder::Plantlike(p) => self.set_plant_like_appearance(p),
            BlockAppearanceBuilder::AxisAlignedBoxes(a) => {
                self.set_axis_aligned_boxes_appearance(a)
            }
        }
    }

    /// Set the appearance of the block to a cube with textured faces.
    pub fn set_cube_appearance(mut self, appearance: CubeAppearanceBuilder) -> Self {
        self.variant_lower_bits = match appearance.render_info.variant_effect() {
            CubeVariantEffect::None => BlockVariantLowerBits::None,
            CubeVariantEffect::RotateNesw => BlockVariantLowerBits::RotateNesw,
            CubeVariantEffect::Liquid | CubeVariantEffect::CubeVariantHeight => {
                BlockVariantLowerBits::LiquidLikeHeight
            }
        };
        self.client_info.physics_info = Some(PhysicsInfo::Solid(SolidPhysicsInfo {
            variant_effect: appearance.render_info.variant_effect().into(),
        }));
        self.client_info.render_info = Some(RenderInfo::Cube(appearance.render_info));
        self
    }
    /// Sets the texture shown for this block's item in the inventory.
    pub fn set_inventory_texture(mut self, texture: impl Into<TextureReference>) -> Self {
        self.item.proto.appearance = Some(Appearance::InventoryTexture(texture.into().diffuse));
        self
    }
    /// Convenience method that sets this block to a simple appearance as a cube with the same texture on all faces,
    /// no transparency/translucency, no light propagation or emission, and no additional appearance settings
    /// (which may be added in the future and will be accessible via the full [CubeAppearanceBuilder])
    pub fn set_cube_single_texture(self, texture: impl Into<TextureReference>) -> Self {
        self.set_cube_appearance(CubeAppearanceBuilder::new().set_single_texture(texture))
    }

    /// Sets the appearance of the block to a set of axis-aligned boxes.
    pub fn set_axis_aligned_boxes_appearance(
        mut self,
        appearance: AxisAlignedBoxesAppearanceBuilder,
    ) -> Self {
        self.variant_lower_bits = if appearance
            .display_proto
            .boxes
            .iter()
            .any(|b| b.rotation() == AxisAlignedBoxRotation::Nesw)
        {
            BlockVariantLowerBits::RotateNesw
        } else {
            BlockVariantLowerBits::None
        };
        self.client_info.render_info = Some(RenderInfo::AxisAlignedBoxes(
            appearance.display_proto.clone(),
        ));
        self.client_info.physics_info = Some(PhysicsInfo::SolidCustomCollisionboxes(
            appearance.collision_proto,
        ));
        self.client_info.tool_custom_hitbox = Some(appearance.tool_proto);
        self
    }

    /// Sets the block to have a plant-like appearance
    pub fn set_plant_like_appearance(mut self, appearance: PlantLikeAppearanceBuilder) -> Self {
        self.client_info.render_info = Some(RenderInfo::PlantLike(appearance.render_info));
        if !appearance.is_solid {
            self.client_info.physics_info = Some(PhysicsInfo::Air(Empty {}));
        }
        self.client_info.allow_light_propagation = true;
        self.client_info.allow_weather_propagation = true;
        self
    }

    /// Sets the light emission of this block, causing it to glow and illuminate other blocks.
    /// The meaningful range of light emission is 0-15.
    ///
    /// Moving one block causes light to fall off by one.
    pub fn set_light_emission(mut self, light_emission: u32) -> Self {
        assert!(light_emission < 16);
        self.client_info.light_emission = light_emission;
        self
    }

    /// Sets whether the block allows light to propagate through it.
    ///
    /// This is separate from appearance builder calls like set_needs_transparency and/or
    /// set_needs_translucency; those affect how the block is rasterized on the GPU, but
    /// not how map lighting is calculated.
    pub fn set_allow_light_propagation(mut self, allow_light_propagation: bool) -> Self {
        self.client_info.allow_light_propagation = allow_light_propagation;
        self
    }

    /// Sets whether the block allows weather effects to propagate through it.
    pub fn set_allow_weather_propagation(mut self, allow_weather_propagation: bool) -> Self {
        self.client_info.allow_weather_propagation = allow_weather_propagation;
        self
    }

    /// Makes the block flow as a liquid on a regular basis. Setting period to None disables flow
    /// Note that you should also call set_matter_type(Liquid) if you want the block to interact
    /// as a liquid (e.g. tools/blocks point through it/can replace it when placing,
    /// buckets point at it/fill it)
    ///
    /// When multiple liquids share the same period, they can share a timer worker, which improves
    /// CPU efficiency.
    pub fn set_liquid_flow(mut self, period: Option<Duration>) -> Self {
        self.liquid_flow_period = period;
        self
    }

    /// Makes the block fall when there's nothing under it.
    ///
    /// The exact implementation is subject to change. At the moment,
    /// it is approximate, best-effort, and an abrupt, un-animated fall
    pub fn set_falls_down(mut self, falls_down: bool) -> Self {
        self.falls_down = falls_down;
        self
    }

    /// Sets the matter type of this block for tool interactions, and adds the corresponding block groun (see [crate::constants::block_groups]).
    /// The default is Solid
    pub fn set_matter_type(mut self, matter_type: MatterType) -> Self {
        self.matter_type = matter_type;
        self
    }

    /// Overrides the footstep sound for this block. Note that footstep sounds for liquid blocks
    /// have tbd behavior (and gas blocks, for that matter)
    pub fn set_footstep_sound(mut self, sound: &[SoundKey]) -> Self {
        self.footstep_sound_override = Some(sound.to_vec());
        self
    }

    /// Overrides the rate at which footstep sounds are played for this block.
    ///
    /// This is a value between 0.0 and 1.0, where 0.0 means that footstep sounds will never
    /// play, 1.0 means that footstep sounds will always play, and 0.5 means that footstep sounds
    /// will play 50% of the time.
    pub fn set_footstep_rate(mut self, rate: f32) -> Self {
        assert!(
            (0.0..=1.0).contains(&rate),
            "rate must be between 0.0 and 1.0"
        );
        self.client_info.footstep_rate = rate;
        self
    }

    /// Marks this block trivially replaceable:
    ///   * Placing items on this block will replace it, without giving an item to the player
    ///   * Various other game content will treat this block as air-like, e.g. the carts track tool
    ///         will place through it
    pub fn set_trivially_replaceable(mut self, trivially_replaceable: bool) -> Self {
        self.trivially_replaceable = trivially_replaceable;
        self
    }

    /// Track who is placing this block. This will add the block to the
    /// ENCODES_PLACER block group, and the upper two bits of this block's variant will track
    /// who placed it and how. See the constants in the [`variants`] submodule.
    ///
    /// This is currently not supported for liquid blocks, and will conflict with extra variant effect
    /// if it also tries to set the upper two bits.
    pub fn set_track_placer(mut self) -> Self {
        self.variant_upper_bits = BlockVariantUpperBits::ForceEncodePlacer;
        self
    }

    /// Force the block to not have any special upper bits set. This is useful for blocks that
    /// would otherwise have special upper bits set, but should not have them set.
    pub fn force_disable_track_placer(mut self) -> Self {
        self.variant_upper_bits = BlockVariantUpperBits::ForceNone;
        self
    }

    /// Sets the physics info of this block to air, meaning that it will not collide.
    pub fn set_physics_air(mut self) -> Self {
        self.client_info.physics_info = Some(PhysicsInfo::Air(Empty {}));
        self
    }

    /// Set the appearance of the block to that specified by the given builder. The textures for this
    /// block should have already been registered with the game builder at this point, otherwise the
    /// low-LOD (far mesh) color will be a bright magenta as a fallback.
    pub(crate) fn build_and_deploy_into(
        self,
        game_builder: &mut GameBuilder,
    ) -> Result<BuiltBlock> {
        let mut block = BlockType::default();
        block.client_info = self.client_info;
        block.client_info.groups.push(match self.matter_type {
            MatterType::Solid => DEFAULT_SOLID.to_string(),
            MatterType::Liquid => DEFAULT_LIQUID.to_string(),
            MatterType::Gas => DEFAULT_GAS.to_string(),
        });
        if self.matter_type == MatterType::Solid {
            block.client_info.footstep_sound = vec![game_builder.default_solid_footstep_sound.0];
        }
        if self.matter_type == MatterType::Gas {
            block.client_info.physics_info = Some(PhysicsInfo::Air(Empty {}));
        }
        if self.trivially_replaceable {
            block
                .client_info
                .groups
                .push(TRIVIALLY_REPLACEABLE.to_string());
        }

        let eligible_for_placer = self.variant_lower_bits
            != BlockVariantLowerBits::LiquidLikeHeight
            && self.extra_variant_func.is_none();

        let effective_upper_bits = match self.variant_upper_bits {
            BlockVariantUpperBits::ForceNone => BlockVariantUpperBits::ForceNone,
            BlockVariantUpperBits::EncodePlacerIfPossible => {
                if !self.modifiers.is_empty() {
                    tracing::warn!("Block {} has modifiers but does not specify an upper variant bits behavior; the placer will not be encoded in the variant to be safe. Please specify desired behavior explicitly using .set_track_placer() or .force_disable_track_placer()", &block.client_info.short_name);
                    BlockVariantUpperBits::ForceNone
                } else if eligible_for_placer {
                    BlockVariantUpperBits::ForceEncodePlacer
                } else {
                    BlockVariantUpperBits::ForceNone
                }
            }
            BlockVariantUpperBits::ForceEncodePlacer => {
                if !eligible_for_placer {
                    bail!("Cannot force placer encoding on a block that is not eligible for placer encoding, either because it has liquid-like height or because it has an extra variant function");
                }
                BlockVariantUpperBits::ForceEncodePlacer
            }
        };

        if effective_upper_bits == BlockVariantUpperBits::ForceEncodePlacer {
            block
                .client_info
                .groups
                .push(VARIANT_ENCODES_PLACER.to_string());
        }

        if let Some(sound) = self.footstep_sound_override {
            block.client_info.footstep_sound = sound.into_iter().map(|x| x.0).collect();
        }

        if let Some(color) = self.override_lod_info {
            block.client_info.lod_info = Some(color);
        } else {
            let top_color_argb = match make_lod_color_heuristic(
                block.client_info.render_info.as_ref(),
                &game_builder,
                HeuristicFace::Top,
            ) {
                Ok(color) => color,
                Err(e) => {
                    tracing::warn!(
                        "Failed to make LOD color heuristic for block {}: {}",
                        block.client_info.short_name,
                        e
                    );
                    0xff00ffff
                }
            };
            let side_color_argb = match make_lod_color_heuristic(
                block.client_info.render_info.as_ref(),
                &game_builder,
                HeuristicFace::Front,
            ) {
                Ok(color) => color,
                Err(e) => {
                    tracing::warn!(
                        "Failed to make LOD color heuristic for block {}: {}",
                        block.client_info.short_name,
                        e
                    );
                    0xff00ffff
                }
            };
            block.client_info.lod_info = Some(protocol::blocks::LodInfo {
                top_color_argb,
                side_color_argb,
                lod_orientation_bias: self.lod_orientation_bias,
            });
        }

        block.client_info.groups.sort();
        block.client_info.groups.dedup();
        block.dig_handler_inline = Some(self.dropped_item.build_dig_handler(game_builder));
        for modifier in self.modifiers {
            modifier(&mut block);
        }
        let block_id = game_builder.inner.blocks_mut().register_block(block)?;

        let mut item = self.item;
        let item_name = ItemName(item.proto.short_name.clone());
        // todo factor out a default place handler and export it to users of the API
        item.place_on_block_handler = Some(build_place_handler(
            self.variant_lower_bits,
            effective_upper_bits,
            self.extended_data_initializer,
            self.extra_variant_func,
            block_id,
        )?);
        for modifier in self.item_modifiers {
            modifier(&mut item);
        }
        game_builder.inner.items_mut().register_item(item)?;

        if let Some(period) = self.liquid_flow_period {
            if !matches!(
                self.variant_lower_bits,
                BlockVariantLowerBits::LiquidLikeHeight
            ) {
                tracing::warn!(
                    "Liquid flow is only supported for blocks with a liquid variant effect"
                );
            } else {
                game_builder
                    .liquids_by_flow_time
                    .entry(period)
                    .or_default()
                    .push(block_id);
            }
        }

        if self.falls_down {
            game_builder.falling_blocks.push(block_id);
        }

        Ok(BuiltBlock {
            id: block_id,
            item_name,
        })
    }
}

enum HeuristicFace {
    Top,
    Front,
}

fn make_lod_color_heuristic(
    render_info: Option<&RenderInfo>,
    game_builder: &GameBuilder,
    face: HeuristicFace,
) -> Result<u32> {
    fn get_tex(game_builder: &GameBuilder, tex: &TextureReference) -> Result<image::Rgba32FImage> {
        let tex = game_builder
            .inner
            .media()
            .get(&tex.diffuse)
            .context("Missing texture")?;
        let rgba = image::load_from_memory(&tex.data()?)
            .context("Failed to load texture")?
            .into_rgba32f();
        Ok(rgba)
    }

    fn convert_channel(val: f32) -> u8 {
        (val * 256.0).clamp(0.0, 255.0) as u8
    }

    fn average_tex_argb(tex: &image::Rgba32FImage) -> u32 {
        let sum_color =
            tex.pixels()
                .fold(image::Rgba::<f32>([0.0, 0.0, 0.0, 0.0]), |acc, pixel| {
                    image::Rgba::<f32>([
                        acc[0] + pixel[0],
                        acc[1] + pixel[1],
                        acc[2] + pixel[2],
                        acc[3] + pixel[3],
                    ])
                });
        let divisor = (tex.len() / 4) as f32;
        let rgba = image::Rgba::<f32>([
            sum_color[0] / divisor,
            sum_color[1] / divisor,
            sum_color[2] / divisor,
            sum_color[3] / divisor,
        ]);
        // Converting RGBA to ARGB
        (convert_channel(rgba[3]) as u32) << 24
            | (convert_channel(rgba[0]) as u32) << 16
            | (convert_channel(rgba[1]) as u32) << 8
            | (convert_channel(rgba[2]) as u32)
    }

    match render_info {
        // TODO make these actual colors
        Some(RenderInfo::Cube(cube)) => {
            let tex = get_tex(
                game_builder,
                match face {
                    HeuristicFace::Top => cube.tex_top.as_ref(),
                    HeuristicFace::Front => cube.tex_front.as_ref(),
                }
                .context("Missing tex_top in cube render info")?,
            )?;
            Ok(average_tex_argb(&tex))
        }
        Some(RenderInfo::PlantLike(plant_like)) => {
            let tex = get_tex(
                game_builder,
                plant_like
                    .tex
                    .as_ref()
                    .context("Missing tex in plantlike render info")?,
            )?;
            Ok(average_tex_argb(&tex))
        }
        Some(RenderInfo::AxisAlignedBoxes(axis_aligned_boxes)) => {
            let tex = get_tex(
                game_builder,
                match face {
                    HeuristicFace::Top => axis_aligned_boxes
                        .boxes
                        .get(0)
                        .context("axis aligned boxes were empty")?
                        .tex_top
                        .as_ref()
                        .context("Missing tex_top in axisalignedboxes render info")?,
                    HeuristicFace::Front => axis_aligned_boxes
                        .boxes
                        .get(0)
                        .context("axis aligned boxes were empty")?
                        .tex_front
                        .as_ref()
                        .context("Missing tex_front in axisalignedboxes render info")?,
                },
            )?;
            Ok(average_tex_argb(&tex))
        }
        Some(RenderInfo::Empty(_)) => Ok(0x00000000),
        None => Ok(0xff00ffff),
    }
}

/// Enum encompassing all of the appearance builders available.
#[derive(Clone, Debug)]
pub enum BlockAppearanceBuilder {
    Cube(CubeAppearanceBuilder),
    Plantlike(PlantLikeAppearanceBuilder),
    AxisAlignedBoxes(AxisAlignedBoxesAppearanceBuilder),
}
impl From<CubeAppearanceBuilder> for BlockAppearanceBuilder {
    fn from(builder: CubeAppearanceBuilder) -> Self {
        BlockAppearanceBuilder::Cube(builder)
    }
}
impl From<PlantLikeAppearanceBuilder> for BlockAppearanceBuilder {
    fn from(builder: PlantLikeAppearanceBuilder) -> Self {
        BlockAppearanceBuilder::Plantlike(builder)
    }
}

impl From<AxisAlignedBoxesAppearanceBuilder> for BlockAppearanceBuilder {
    fn from(builder: AxisAlignedBoxesAppearanceBuilder) -> Self {
        BlockAppearanceBuilder::AxisAlignedBoxes(builder)
    }
}

/// Builder for how a cubical block should look. Use with [`BlockBuilder::set_cube_appearance`].
#[derive(Clone, Debug)]
pub struct CubeAppearanceBuilder {
    render_info: CubeRenderInfo,
}
impl CubeAppearanceBuilder {
    pub fn new() -> Self {
        Self {
            render_info: CubeRenderInfo {
                tex_left: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                tex_right: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                tex_top: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                tex_bottom: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                tex_front: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                tex_back: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                render_mode: CubeRenderMode::SolidOpaque.into(),
                variant_effect: CubeVariantEffect::None.into(),
            },
        }
    }

    /// Sets this block to render as a cube and applies the same texture for all six faces.
    pub fn set_single_texture<T>(self, texture: T) -> Self
    where
        T: Into<TextureReference>,
    {
        let tex = texture.into();
        self.set_individual_textures(
            tex.clone(),
            tex.clone(),
            tex.clone(),
            tex.clone(),
            tex.clone(),
            tex,
        )
    }

    /// Sets the texture for all six faces of this block as well as the inventory item, one by one
    pub fn set_individual_textures(
        mut self,
        left: impl Into<TextureReference>,
        right: impl Into<TextureReference>,
        top: impl Into<TextureReference>,
        bottom: impl Into<TextureReference>,
        front: impl Into<TextureReference>,
        back: impl Into<TextureReference>,
    ) -> Self {
        self.render_info.tex_left = Some(left.into());
        self.render_info.tex_right = Some(right.into());
        self.render_info.tex_top = Some(top.into());
        self.render_info.tex_bottom = Some(bottom.into());
        self.render_info.tex_front = Some(front.into());
        self.render_info.tex_back = Some(back.into());

        self
    }

    /// Indicates that the textures may have transparent pixels. This does not support translucency.
    ///
    /// This does not cause in-game light to propagate through the block; use set_allow_light_propagation for that.
    ///
    /// Stability note: It's possible that we may start autodetecting transparent pixels in texture files.
    /// If that happens, this method will become a deprecated no-op.
    pub fn set_needs_transparency(mut self) -> Self {
        self.render_info
            .set_render_mode(CubeRenderMode::Transparent);
        self
    }

    /// Indicates that the textures may have translucent pixels. The behavior of this is still TBD.
    ///
    /// This does not cause in-game light to propagate through the block; use set_allow_light_propagation for that.
    ///
    /// Stability note: The signature of this method will likely remain the same, but the render behavior may change.
    /// Additional controls might be added in the future (as separate methods)
    pub fn set_needs_translucency(mut self) -> Self {
        self.render_info
            .set_render_mode(CubeRenderMode::Translucent);
        self
    }

    /// Makes the block able to point in the four lateral directions, rotating it when placed
    pub fn set_rotate_laterally(mut self) -> Self {
        self.render_info.variant_effect = CubeVariantEffect::RotateNesw.into();
        self
    }

    /// Makes the block act like a liquid during meshing. Variants 0-7 are partial (flowing)
    /// liquid, 0xfff is liquid source. Other values are undefined (but may be given a meaning
    /// in the future).
    pub(crate) fn set_liquid_shape(mut self) -> Self {
        self.render_info.variant_effect = CubeVariantEffect::Liquid.into();
        self
    }

    /// Same as [Self::set_liquid_shape], but does not smoothly connect neighboring blocks
    pub(crate) fn set_variant_from_height(mut self) -> Self {
        self.render_info.variant_effect = CubeVariantEffect::CubeVariantHeight.into();
        self
    }
}

impl Default for CubeAppearanceBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder to make a block look like an (optionally-waving) plant with two diagnoal intersecting faces.
/// Use with [`BlockBuilder::set_plant_like_appearance`].
#[derive(Clone, Debug)]
pub struct PlantLikeAppearanceBuilder {
    render_info: PlantLikeRenderInfo,
    is_solid: bool,
}
impl PlantLikeAppearanceBuilder {
    /// Constructs a new plant-like appearance builder, with a dummy texture and reasonable defaults.
    pub fn new() -> Self {
        Self {
            render_info: PlantLikeRenderInfo {
                tex: make_texture_ref(FALLBACK_UNKNOWN_TEXTURE.to_string()),
                wave_effect_scale: 0.1,
            },
            is_solid: false,
        }
    }
    /// Sets the block's texture.
    pub fn set_texture<T>(mut self, texture: T) -> Self
    where
        T: Into<TextureReference>,
    {
        let tex = texture.into();
        self.render_info.tex = Some(tex);
        self
    }
    /// Sets the magnitude of the waving animation effect on the top of the block.
    pub fn set_wave_effect_scale(mut self, scale: f32) -> Self {
        self.render_info.wave_effect_scale = scale;
        self
    }

    /// Sets whether the block is a physics obstacle or can be walked through
    pub fn set_is_solid(mut self, is_solid: bool) -> Self {
        self.is_solid = is_solid;
        self
    }

    /// Convenience method to generate a plant-like appearance builder with this texture.
    ///
    /// Equivalent to `PlantLikeAppearanceBuilder::new().set_texture(tex)`.
    pub fn from_tex(tex: impl Into<TextureReference>) -> PlantLikeAppearanceBuilder {
        PlantLikeAppearanceBuilder::new().set_texture(tex)
    }
}
impl Default for PlantLikeAppearanceBuilder {
    fn default() -> Self {
        Self::new()
    }
}

pub use protocol::render::TextureCrop;

fn make_texture_ref(diffuse: String) -> Option<TextureReference> {
    Some(TextureReference {
        diffuse,
        rt_specular: String::new(),
        crop: None,
        emissive: String::new(),
        normal_map: String::new(),
        texture_transform: 0,
        alt_diffuse: String::new(),
        flags: 0,
    })
}

fn build_place_handler(
    lower_bits: BlockVariantLowerBits,
    upper_bits: BlockVariantUpperBits,
    extended_data_initializer: Option<ExtendedDataInitializer>,
    extra_variant_func: Option<ExtraVariantFunc>,
    block_id: BlockId,
) -> Result<Box<PlaceHandler>> {
    if upper_bits == BlockVariantUpperBits::EncodePlacerIfPossible {
        panic!("EncodePlacerIfPossible is not supported - it should have been resolved to ForceEncodePlacer or ForceNone earlier.")
    }

    Ok(Box::new(move |ctx, coord, stack| {
        if stack.proto().quantity == 0 {
            return Ok(ItemInteractionResult {
                updated_stack: None,
                obtained_items: vec![],
            });
        }
        let extended_data = match &extended_data_initializer {
            Some(x) => x(ctx.clone(), coord, stack)?,
            None => None,
        };
        let mut variant = match lower_bits {
            BlockVariantLowerBits::None => 0,
            BlockVariantLowerBits::RotateNesw => ctx
                .initiator_state()
                .position()
                .map(|pos| variants::rotate_nesw_azimuth_to_variant(pos.face_direction.0))
                .unwrap_or(0),
            BlockVariantLowerBits::LiquidLikeHeight => 0xfff,
        };
        if let Some(func) = &extra_variant_func {
            variant = func(ctx.clone(), coord, stack, variant)?;
        }

        if upper_bits == BlockVariantUpperBits::ForceEncodePlacer {
            variant |= if ctx.initiator().is_interactive_player() {
                variants::VARIANT_PLACER_PLAYER
            } else {
                variants::VARIANT_PLACED_AUTOBUILD
            } as u16;
        }

        let place_step = |coord, extended_data| {
            ctx.game_map().compare_and_set_block(
                coord,
                |block| block == AIR_ID || ctx.block_types().is_trivially_replaceable(block),
                block_id.with_variant(variant)?,
                extended_data,
            )
        };

        // First step: are we placing onto a trivially replaceable block? If so, that block (the
        // anchor) ought to be overwritten
        let outcome = place_step(coord.selected, extended_data)?;
        let leftover_ext_data = match outcome {
            CasOutcome::Match { .. } => {
                return Ok(ItemInteractionResult {
                    updated_stack: stack.decrement(),
                    obtained_items: vec![],
                });
            }
            // mismatch, our attempt failed and extended data is returned back to us for our next attempt.
            CasOutcome::Mismatch { new_ext_data, .. } => new_ext_data,
        };
        // Second step: try to place in the actual addressed spot
        let stack = if let Some(preceding) = coord.preceding {
            match place_step(preceding, leftover_ext_data)? {
                CasOutcome::Match { .. } => stack.decrement(),
                CasOutcome::Mismatch { .. } => Some(stack.clone()),
            }
        } else {
            Some(stack.clone())
        };
        Ok(ItemInteractionResult {
            updated_stack: stack,
            obtained_items: vec![],
        })
    }))
}

/// Contains utilities for block variant schemes that are built into the game engine
pub mod variants {
    use perovskite_server::game_state::blocks::CompassDirection;

    /// Given an azimuth angle of a player (in degrees), returns the variant that makes the block face the player
    /// when placed.
    pub fn rotate_nesw_azimuth_to_variant(azimuth: f64) -> u16 {
        CompassDirection::from_azimuth_degrees(azimuth as f32).to_variant()
    }

    /// The mask used to decode variant bits that encode placer information.
    pub const VARIANT_PLACER_MASK: u16 = 0xc00;
    /// For blocks having the ENCODES_PLACER block group, this indicates that the block was placed by a player.
    pub const VARIANT_PLACER_PLAYER: u16 = 0x800;
    /// For blocks having the ENCODES_PLACER block group, this indicates that the block was placed by an autobuilder.
    pub const VARIANT_PLACED_AUTOBUILD: u16 = 0x400;

    #[test]
    pub fn test_azimuth_round_trip() {
        use perovskite_server::game_state::blocks::CompassDirection;
        for dir in [
            CompassDirection::XMinus,
            CompassDirection::XPlus,
            CompassDirection::ZMinus,
            CompassDirection::ZPlus,
        ] {
            assert_eq!(
                dir.to_variant(),
                rotate_nesw_azimuth_to_variant(dir.to_azimuth())
            );
        }
    }
}

pub(crate) struct FallingBlocksChunkEdgePropagator {
    pub(crate) blocks: Vec<BlockId>,
}
impl VerticalNeighborTimerCallback for FallingBlocksChunkEdgePropagator {
    fn vertical_neighbor_callback(
        &self,
        ctx: &HandlerContext,
        _upper: ChunkCoordinate,
        _lower: ChunkCoordinate,
        upper_chunk: &mut MapChunk,
        lower_chunk: &mut MapChunk,
        _upper_occlusions: Occlusions,
        _lower_occlusions: Occlusions,
        _timer_state: &TimerState,
    ) -> Result<()> {
        let replaceable_blocks = ctx
            .block_types()
            .fast_block_group(TRIVIALLY_REPLACEABLE)
            .expect("Missing replaceable block group");

        let blocks = self.blocks.iter().map(|&b| b.base_id()).collect::<Vec<_>>();
        // consider whether we might have enough falling blocks that a linear scan becomes slow
        for x in 0..CHUNK_SIZE_U8 {
            for z in 0..CHUNK_SIZE_U8 {
                // Upper chunk first
                for y in (0..CHUNK_SIZE_U8 - 1).rev() {
                    // Reverse iteration isn't the most efficient, but 16 entries of four bytes
                    // is 64 bytes, which fits in a cache line.
                    //
                    // Y covers 0 to 15. The block just above this Y covers 1 to 16.
                    let bottom = ChunkOffset { x, y, z };
                    let top = ChunkOffset { x, y: y + 1, z };
                    let bottom_block = upper_chunk.get_block(bottom);
                    let top_block = upper_chunk.get_block(top);
                    // TODO enhance this. we need some additional callbacks
                    // added to the block type that the falling block falls into, to
                    // actually damage/break the bottom block. For now we just replace it
                    // with the falling block and leave air where the falling block fell from
                    if top_block != AIR_ID
                        && replaceable_blocks.contains(bottom_block)
                        && blocks.contains(&top_block.base_id())
                    {
                        upper_chunk.swap_blocks(bottom, top);
                        upper_chunk.set_block(top, AIR_ID, None);
                    }
                }
                // then the seam
                let lower_coord = ChunkOffset {
                    x,
                    y: CHUNK_SIZE_U8 - 1,
                    z,
                };
                let upper_coord = ChunkOffset { x, y: 0, z };
                let bottom_block = lower_chunk.get_block(lower_coord);
                let top_block = upper_chunk.get_block(upper_coord);
                if top_block != AIR_ID
                    && replaceable_blocks.contains(bottom_block)
                    && blocks.contains(&top_block.base_id())
                {
                    MapChunk::swap_blocks_across_chunks(
                        lower_chunk,
                        upper_chunk,
                        lower_coord,
                        upper_coord,
                    );
                    upper_chunk.set_block(upper_coord, AIR_ID, None);
                }

                // and now for the lower chunk
                for y in (0..CHUNK_SIZE_U8 - 1).rev() {
                    let bottom = ChunkOffset { x, y, z };
                    let top = ChunkOffset { x, y: y + 1, z };
                    let bottom_block: BlockId = lower_chunk.get_block(bottom);
                    let top_block = lower_chunk.get_block(top);

                    if top_block != AIR_ID
                        && replaceable_blocks.contains(bottom_block)
                        && blocks.contains(&top_block.base_id())
                    {
                        lower_chunk.swap_blocks(bottom, top);
                        lower_chunk.set_block(top, AIR_ID, None);
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct LiquidPropagator {
    pub(crate) liquids: Vec<BlockId>,
}
impl BulkUpdateCallback for LiquidPropagator {
    fn bulk_update_callback(
        &self,
        _ctx: &HandlerContext,
        chunk_coordinate: ChunkCoordinate,
        _timer_state: &TimerState,
        chunk: &mut MapChunk,
        neighbors: Option<&ChunkNeighbors>,
        _lights: Option<&perovskite_core::vertical_occlusion::LightScratchpad>,
    ) -> Result<()> {
        let neighbors = neighbors.expect("Missing neighbor for liquid propagator");
        if !neighbors.is_complete() {
            return Ok(());
        }
        for liquid_type in self.liquids.iter() {
            for x in 0..CHUNK_SIZE_U8 {
                for z in 0..CHUNK_SIZE_U8 {
                    for y in 0..CHUNK_SIZE_U8 {
                        let offset = ChunkOffset { x, y, z };
                        let coord = chunk_coordinate.with_offset(offset);
                        let block = chunk.get_block(offset);
                        if block == liquid_type.with_variant_unchecked(0xfff) {
                            // liquid sources are invariant.
                            continue;
                        }
                        let is_air = AIR_ID.equals_ignore_variant(block);
                        let is_same_liquid = liquid_type.equals_ignore_variant(block);
                        if is_air || is_same_liquid {
                            // Apply the decay rule first
                            let variant_from_decay = match block.variant() {
                                // Air stays air, regardless of what variant it has
                                _ if is_air => -1,
                                // By default, decay one liquid level.
                                // Zero becomes air
                                0 => -1,
                                // Source stays source
                                0xfff if is_same_liquid => 0xfff,
                                // and flowing water drops by a level
                                x => x.saturating_sub(1).min(7) as i32,
                            };
                            let mut variant_from_flow = -1;
                            for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)] {
                                if let Some(neighbor_liquid) = coord
                                    .try_delta(dx, dy, dz)
                                    .and_then(|x| neighbors.get_block(x))
                                {
                                    // if there's a matching liquid at the neighbor...
                                    if liquid_type.equals_ignore_variant(neighbor_liquid) {
                                        // and the material below it causes it to spread...
                                        if coord
                                            .try_delta(dx, dy - 1, dz)
                                            .and_then(|x| neighbors.get_block(x))
                                            .is_some_and(|x| {
                                                self.can_flow_laterally_over(x, liquid_type)
                                            })
                                        {
                                            variant_from_flow = variant_from_flow
                                                .max((neighbor_liquid.variant() as i32) - 1)
                                                .min(7);
                                        }
                                    }
                                }
                            }

                            if !coord
                                .try_delta(0, -1, 0)
                                .and_then(|x| neighbors.get_block(x))
                                .is_some_and(|x| self.can_flow_laterally_over(x, liquid_type))
                            {
                                // If this block is draining directly down, clamp its variant (from flow) to 0.
                                variant_from_flow = variant_from_flow.min(0);
                            }

                            if coord
                                .try_delta(0, 1, 0)
                                .and_then(|x| neighbors.get_block(x))
                                .is_some_and(|x| x.equals_ignore_variant(*liquid_type))
                            {
                                // If there's liquid above, let it flow into here. This happens after clamping-to-zero (on downflow)
                                // and overrides it.
                                variant_from_flow = 7;
                            }

                            let new_variant = variant_from_flow.max(variant_from_decay);

                            let new_block = if new_variant < 0 {
                                AIR_ID
                            } else {
                                liquid_type.with_variant_unchecked(new_variant as u16)
                            };
                            if block != new_block {
                                chunk.set_block(coord.offset(), new_block, None);
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

impl LiquidPropagator {
    fn can_flow_laterally_over(&self, x: BlockId, liquid_type: &BlockId) -> bool {
        if x.equals_ignore_variant(AIR_ID) {
            // if it's air below, don't let it flow laterally
            false
        } else if x.equals_ignore_variant(*liquid_type) {
            // if it's the same liquid below, don't let it flow laterally unless it's a source
            x.variant() == 0xfff
        } else {
            // It's a different block
            true
        }
    }
}

/// How textures for an axis-aligned box should be cropped
#[derive(Clone, Copy, Debug)]
pub enum TextureCropping {
    /// The texture is sized to span the entire 1x1x1 cube in world space. It is then cropped down to fit the axis-aligned box being drawn.
    /// This prevents visual artifacts (z-flickering) when two axis-aligned boxes overlap on a face, as long as both use the same texture.
    AutoCrop,
    /// The texture is scaled to fit the axis-aligned box.
    NoCrop,
}

#[derive(Clone, Copy, Debug)]
/// How axis-aligned boxes rotate
pub enum RotationMode {
    /// No rotation, the box always faces the same direction
    None,
    /// The box rotates horizontally around the center of the block.
    /// When placed, the player's facing direction sets the rotation.
    RotateHorizontally,
}

/// The textures to apply to an axis-aligned box.
#[derive(Clone, Debug)]
pub struct AaBoxProperties {
    left: Option<TextureReference>,
    right: Option<TextureReference>,
    top: Option<TextureReference>,
    bottom: Option<TextureReference>,
    front: Option<TextureReference>,
    back: Option<TextureReference>,
    crop_mode: TextureCropping,
    rotation_mode: RotationMode,
    is_visible: bool,
    is_colliding: bool,
    is_tool_hitbox: bool,
    plantlike: Option<TextureReference>,
}
impl AaBoxProperties {
    /// Create an axis-aligned box with the given textures. See [Self::new_custom_usage] for greater
    /// control, or [Self::new_single_tex] for a simpler single-texture box.
    pub fn new(
        left: impl Into<TextureReference>,
        right: impl Into<TextureReference>,
        top: impl Into<TextureReference>,
        bottom: impl Into<TextureReference>,
        front: impl Into<TextureReference>,
        back: impl Into<TextureReference>,
        crop_mode: TextureCropping,
        rotation_mode: RotationMode,
    ) -> Self {
        Self {
            left: Some(left.into()),
            right: Some(right.into()),
            top: Some(top.into()),
            bottom: Some(bottom.into()),
            front: Some(front.into()),
            back: Some(back.into()),
            crop_mode,
            rotation_mode,
            is_visible: true,
            is_colliding: true,
            is_tool_hitbox: true,
            plantlike: None,
        }
    }
    /// Create an axis-aligned box with the given textures, and custom usage flags.
    ///
    /// This is the same as [AaBoxProperties::new] but with additional parameters to control whether the box is visible,
    /// whether it is used for collision, and whether it is used for tool hitboxes.
    ///
    /// This is useful for creating blocks that have a different appearance than their collision box, or for creating blocks
    /// that have a different hitbox for tools than their collision box.
    ///
    /// If you don't need these features, use [AaBoxProperties::new] instead.
    ///
    /// If you set is_visible to false, the box will not be rendered.
    /// If you set is_colliding to false, the box will not be used for collision detection.
    /// If you set is_tool_hitbox to false, the box will not be used for tool hitboxes.
    pub fn new_custom_usage(
        left: impl Into<TextureReference>,
        right: impl Into<TextureReference>,
        top: impl Into<TextureReference>,
        bottom: impl Into<TextureReference>,
        front: impl Into<TextureReference>,
        back: impl Into<TextureReference>,
        crop_mode: TextureCropping,
        rotation_mode: RotationMode,
        is_visible: bool,
        is_colliding: bool,
        is_tool_hitbox: bool,
    ) -> Self {
        Self {
            left: Some(left.into()),
            right: Some(right.into()),
            top: Some(top.into()),
            bottom: Some(bottom.into()),
            front: Some(front.into()),
            back: Some(back.into()),
            crop_mode,
            rotation_mode,
            is_visible,
            is_colliding,
            is_tool_hitbox,
            plantlike: None,
        }
    }
    /// Create an axis-aligned box with the same texture on all faces.
    ///
    /// This is the same as [AaBoxProperties::new] but with a single texture.
    ///
    /// If you need more control over the textures, use [AaBoxProperties::new] instead.
    ///
    /// If you need to set custom usage flags, use [AaBoxProperties::new_custom_usage] instead.
    pub fn new_single_tex(
        texture: impl Into<TextureReference>,
        crop_mode: TextureCropping,
        rotation_mode: RotationMode,
    ) -> Self {
        let tex = texture.into();
        Self {
            left: Some(tex.clone()),
            right: Some(tex.clone()),
            top: Some(tex.clone()),
            bottom: Some(tex.clone()),
            front: Some(tex.clone()),
            back: Some(tex),
            crop_mode,
            rotation_mode,
            is_visible: true,
            is_colliding: true,
            is_tool_hitbox: true,
            plantlike: None,
        }
    }

    /// Create a box whose diagonals are rendered (like plants). This does not support texture
    /// cropping.
    pub fn new_plantlike(
        texture: impl Into<TextureReference>,
        rotation_mode: RotationMode,
    ) -> Self {
        Self {
            left: None,
            right: None,
            top: None,
            bottom: None,
            front: None,
            back: None,
            crop_mode: TextureCropping::NoCrop,
            rotation_mode,
            is_visible: true,
            is_colliding: true,
            is_tool_hitbox: true,
            plantlike: Some(texture.into()),
        }
    }
}

/// Block appearance builder for blocks that have custom axis-aligned box geometry
#[derive(Clone)]
pub struct AxisAlignedBoxesAppearanceBuilder {
    display_proto: AxisAlignedBoxes,
    collision_proto: AxisAlignedBoxes,
    tool_proto: AxisAlignedBoxes,
}
impl AxisAlignedBoxesAppearanceBuilder {
    pub fn new() -> Self {
        Self {
            display_proto: AxisAlignedBoxes::default(),
            collision_proto: AxisAlignedBoxes::default(),
            tool_proto: AxisAlignedBoxes::default(),
        }
    }

    /// Adds a box to the block appearance builder.
    ///
    /// x, y, z are given as (min, max) with the center of the cube at 0.0.
    /// A full cube would span from -0.5 to 0.5 in all directions.
    pub fn add_box(
        self,
        box_properties: AaBoxProperties,
        x: (f32, f32),
        y: (f32, f32),
        z: (f32, f32),
    ) -> Self {
        self.add_box_with_variant_mask(box_properties, x, y, z, 0)
    }

    /// Same as [`AxisAlignedBoxesAppearanceBuilder::add_box`] but with an additional variant mask.
    ///
    /// The mask is matched against the block's *render selector*, a 32-bit word built by
    /// the client (see [`render_selector`]): bits `[0,12)` are the block variant as sent
    /// by the server, and bits `[12,18)` are neighbor-presence bits computed locally by
    /// the client (e.g. [`render_selector::NEIGHBOR_XPLUS`]). If the mask is 0, or
    /// `variant_mask & selector` is nonzero, the box is active (drawn, collided with,
    /// and/or hit by the tool raycast, depending on the box properties).
    ///
    /// Masks that only use the low 12 bits behave exactly as before: the box is active
    /// when `variant_mask & block.variant()` is nonzero.
    ///
    /// Neighbor-presence bits allow geometry such as fence arms to appear automatically
    /// when a connecting neighbor is present, with no server round trip and no variant
    /// updates. A neighbor currently counts as present if it is a solid opaque cube or
    /// the same base block; this rule may be extended in the future.
    pub fn add_box_with_variant_mask(
        self,
        box_properties: AaBoxProperties,
        x: (f32, f32),
        y: (f32, f32),
        z: (f32, f32),
        variant_mask: u32,
    ) -> Self {
        self.add_box_with_variant_mask_and_slope(
            box_properties,
            x,
            y,
            z,
            variant_mask,
            0.0,
            0.0,
            0.0,
            0.0,
        )
    }

    /// Same as [`AxisAlignedBoxesAppearanceBuilder::add_box_with_variant_mask`] but with an additional slope_x and slope_z.
    /// If the slopes are 0.0, the top face is flat. Otherwise, the top face slopes with the actual top y equal to
    /// y.1 + (x*slope_x) + (z*slope_z). If the axis-aligned box is configured to rotate, then rotation is applied after the slope calculation.
    pub fn add_box_with_variant_mask_and_slope(
        mut self,
        box_properties: AaBoxProperties,
        x: (f32, f32),
        y: (f32, f32),
        z: (f32, f32),
        variant_mask: u32,
        top_slope_x: f32,
        top_slope_z: f32,
        bottom_slope_x: f32,
        bottom_slope_z: f32,
    ) -> Self {
        // TODO: When slope is nonzero and the crop mode is set to autocrop, we need
        // to adjust the corners of the texture to account for the slope.
        let the_box = AxisAlignedBox {
            x_min: x.0,
            x_max: x.1,
            y_min: y.0,
            y_max: y.1,
            z_min: z.0,
            z_max: z.1,
            tex_left: box_properties.left.map(|left| {
                Self::maybe_crop(
                    left,
                    box_properties.crop_mode,
                    (0.5 - z.1, 0.5 - z.0),
                    (0.5 - y.1, 0.5 - y.0),
                )
            }),
            tex_right: box_properties.right.map(|right| {
                Self::maybe_crop(
                    right,
                    box_properties.crop_mode,
                    (z.0 + 0.5, z.1 + 0.5),
                    (0.5 - y.1, 0.5 - y.0),
                )
            }),
            tex_top: box_properties.top.map(|top| {
                Self::maybe_crop(
                    top,
                    box_properties.crop_mode,
                    (0.5 - x.1, 0.5 - x.0),
                    (z.0 + 0.5, z.1 + 0.5),
                )
            }),
            tex_bottom: box_properties.bottom.map(|bottom| {
                Self::maybe_crop(
                    bottom,
                    box_properties.crop_mode,
                    (x.0 + 0.5, x.1 + 0.5),
                    (z.0 + 0.5, z.1 + 0.5),
                )
            }),
            tex_front: box_properties.front.map(|front| {
                Self::maybe_crop(
                    front,
                    box_properties.crop_mode,
                    (x.0 + 0.5, x.1 + 0.5),
                    (0.5 - y.1, 0.5 - y.0),
                )
            }),
            tex_back: box_properties.back.map(|back| {
                Self::maybe_crop(
                    back,
                    box_properties.crop_mode,
                    (0.5 - x.1, 0.5 - x.0),
                    (0.5 - y.1, 0.5 - y.0),
                )
            }),
            rotation: match box_properties.rotation_mode {
                RotationMode::None => AxisAlignedBoxRotation::None.into(),
                RotationMode::RotateHorizontally => AxisAlignedBoxRotation::Nesw.into(),
            },
            variant_mask,
            top_slope_x,
            top_slope_z,
            bottom_slope_x,
            bottom_slope_z,
            plant_like_tex: box_properties.plantlike.map(|plantlike| {
                Self::maybe_crop(plantlike, TextureCropping::NoCrop, (0.0, 1.0), (0.0, 1.0))
            }),
        };
        if box_properties.is_visible {
            self.display_proto.boxes.push(the_box.clone());
        }
        if box_properties.is_colliding {
            self.collision_proto.boxes.push(the_box.clone());
        }
        if box_properties.is_tool_hitbox {
            self.tool_proto.boxes.push(the_box);
        }
        self
    }

    fn maybe_crop(
        tex: TextureReference,
        crop_mode: TextureCropping,
        extents_u: (f32, f32),
        extents_v: (f32, f32),
    ) -> TextureReference {
        match crop_mode {
            TextureCropping::AutoCrop => TextureReference {
                crop: Some(TextureCrop {
                    left: extents_u.0,
                    right: extents_u.1,
                    top: extents_v.0,
                    bottom: extents_v.1,
                    dynamic: None,
                }),
                ..tex
            },
            TextureCropping::NoCrop => TextureReference { crop: None, ..tex },
        }
    }
}
impl Debug for AxisAlignedBoxesAppearanceBuilder {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AxisAlignedBoxesAppearanceBuilder")
            .field("display", &self.display_proto.boxes.len())
            .field("collision", &self.collision_proto.boxes.len())
            .field("tool", &self.tool_proto.boxes.len())
            .finish()
    }
}

impl Default for AxisAlignedBoxesAppearanceBuilder {
    fn default() -> Self {
        Self::new()
    }
}
