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

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};

use arc_swap::ArcSwap;
use cgmath::{vec3, InnerSpace, Vector3};
use log::info;
use perovskite_core::constants::CHUNK_SIZE_F64;

use super::{
    shaders::{
        cube_geometry::{self, CubeDrawStep, CubeGeometryDrawCall},
        egui_adapter::EguiAdapter,
        entity_geometry, far_mesh, flat_texture, post_process,
    },
    FramebufferAndLoadOpId, FramebufferHolder, ImageId, LoadOp, VulkanContext, VulkanWindow,
    CLEARING_RASTER_FRAMEBUFFER,
};
use crate::client_state::input::Keybind;
use crate::client_state::tool_controller::ToolState;
use crate::loading_diagram::LoadingProgress;
use crate::main_menu::InputCapture;
use crate::vulkan::raytrace_buffer::{RaytraceBuffer, RenderThreadAction, RtFrameData};
use crate::vulkan::shaders::flat_texture::FlatPipelineConfig;
use crate::vulkan::shaders::raytracer::RaytracingBindings;
use crate::vulkan::shaders::{raytracer, sky, text_pipeline, SceneState};
use crate::vulkan::text_renderer::MaybeUnchanged;
use crate::vulkan::CommandBufferBuilder;
use crate::vulkan::{text_renderer, CLEAR_RASTER_DEPTH_ONLY};
use crate::{
    client_state::{settings::GameSettings, ClientState, FrameState},
    main_menu::MainMenu,
    net_client,
};
use parking_lot::Mutex;
use tokio::sync::{oneshot, watch};
use tokio_util::sync::{CancellationToken, DropGuard};
use tracy_client::{plot, span, Client};
use vulkano::command_buffer::{
    CommandBufferExecFuture, CopyBufferInfo, CopyImageInfo, SubpassContents, SubpassEndInfo,
};
use vulkano::swapchain::{PresentFuture, SwapchainAcquireFuture};
use vulkano::sync::future::JoinFuture;
use vulkano::{
    command_buffer::PrimaryAutoCommandBuffer,
    swapchain::{self, SwapchainPresentInfo},
    sync::{future::FenceSignalFuture, GpuFuture},
    Validated, VulkanError,
};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState};
use winit::event_loop::ActiveEventLoop;
use winit::window::WindowId;
use winit::{
    dpi::{PhysicalPosition, PhysicalSize},
    event::WindowEvent,
};

pub(crate) struct ActiveGame {
    cube_provider: cube_geometry::CubePipelineProvider,
    cube_pipeline: cube_geometry::CubePipelineWrapper,

    flat_provider: flat_texture::FlatTexPipelineProvider,
    flat_pipeline: flat_texture::FlatTexPipelineWrapper,

    entities_provider: entity_geometry::EntityPipelineProvider,
    entities_pipeline: entity_geometry::EntityPipelineWrapper,

    far_mesh_provider: far_mesh::FarMeshPipelineProvider,
    far_mesh_pipeline: far_mesh::FarMeshPipelineWrapper,

    sky_provider: sky::SkyPipelineProvider,
    sky_pipeline: sky::SkyPipelineWrapper,

    post_process_provider: post_process::PostProcessingPipelineProvider,
    post_process_pipeline: post_process::PostProcessingPipelineWrapper,

    raytraced_provider: Option<raytracer::RaytracedPipelineProvider>,
    raytraced_pipeline: Option<raytracer::RaytracedPipelineWrapper>,

    text_provider: text_pipeline::TextPipelineProvider,
    text_pipeline: text_pipeline::TextPipeline,
    text_data: Option<text_renderer::TextOutput>,

    egui_adapter: Option<EguiAdapter>,

    client_state: Arc<ClientState>,
    // Held across frames to avoid constant reallocations. Only the allocation itself is important,
    // the actual logical contents are emptied at the end of each frame.
    cube_draw_calls: Vec<CubeGeometryDrawCall>,

    raytrace_data: Option<RaytraceBuffer>,

    /// Whether to draw the HUD (crosshair, hotbar, etc). Always true for the interactive game.
    pub(super) render_hud: bool,
}

/// Command buffers for one frame, plus window-related state that the caller should apply.
pub(super) struct FrameCommandBuffers {
    pub(super) primary: Arc<PrimaryAutoCommandBuffer>,
    /// Work (e.g. raytrace buffer uploads) that must be executed before `primary`
    pub(super) prework: Option<Arc<PrimaryAutoCommandBuffer>>,
    pub(super) ime_enabled: bool,
}

impl ActiveGame {
    pub(super) fn advance_without_rendering(&mut self) {
        let _ = self
            .client_state
            .next_frame(1.0, self.client_state.timekeeper.now());
    }
    /// Records all of the work needed to render one frame into `framebuffer`.
    ///
    /// This does not touch the window or swapchain (beyond recording draws into the framebuffer's
    /// images), so it can be used both for the interactive game and for headless rendering.
    pub(super) fn build_command_buffers(
        &mut self,
        window_size: PhysicalSize<u32>,
        ctx: &VulkanWindow,
        framebuffer: &FramebufferHolder,
        input_capture: &mut InputCapture,
    ) -> Result<FrameCommandBuffers> {
        let _span = span!("build renderer buffers");
        let mut command_buf_builder = ctx.start_command_buffer()?;
        let start_tick = self.client_state.timekeeper.now();
        {
            let mut lock = self.client_state.entities.lock();

            lock.advance_all_states(
                start_tick,
                &self.client_state.audio,
                // This position is only needed for audio
                self.client_state.weakly_ordered_last_position().position,
            );
        }
        let FrameState {
            scene_state,
            player_position,
            tool_state,
            ime_enabled,
        } = self.client_state.next_frame(
            (window_size.width as f64) / (window_size.height as f64),
            start_tick,
        );

        if let MaybeUnchanged::Changed(x) = self.client_state.text_renderer.take_text_data() {
            self.text_data = x;
        }

        ctx.u32_reclaimer.unsequester(framebuffer.image_i);
        let prework_buffer = self.record_raytrace_prework(ctx, framebuffer)?;

        self.record_world(
            ctx,
            framebuffer,
            &mut command_buf_builder,
            start_tick,
            scene_state,
            player_position,
            &tool_state,
        )?;

        self.record_overlays(
            ctx,
            framebuffer,
            &mut command_buf_builder,
            input_capture,
            &tool_state,
        )?;

        let primary = {
            let _span = span!("primary_cmd_buffer_build");
            command_buf_builder
                .build()
                .with_context(|| "Command buffer build failed")?
        };
        let prework = match prework_buffer {
            None => None,
            Some(x) => {
                let _span = span!("prework_cmd_buffer_build");
                Some(
                    x.build()
                        .with_context(|| "Command buffer build failed for prework buffer")?,
                )
            }
        };

        Ok(FrameCommandBuffers {
            primary,
            prework,
            ime_enabled,
        })
    }

    /// If raytracing is enabled, applies any pending raytrace buffer updates and returns a command
    /// buffer that must run before the main frame's command buffer.
    fn record_raytrace_prework(
        &mut self,
        ctx: &VulkanWindow,
        framebuffer: &FramebufferHolder,
    ) -> Result<Option<CommandBufferBuilder<PrimaryAutoCommandBuffer>>> {
        Ok(
            if ctx.raytracing_supported && self.client_state.settings.load().render.raytracing {
                let RtFrameData {
                    new_buffer,
                    update_steps,
                } = self.client_state.chunks.raytrace_buffers().acquire()?;
                if let Some(new_buffer) = new_buffer {
                    if let Some(old) = self.raytrace_data.replace(new_buffer) {
                        ctx.u32_reclaimer.give_buffer(
                            old.data,
                            Some(framebuffer.image_i),
                            Duration::from_secs(5),
                        );
                    }
                }
                if update_steps.is_empty() {
                    None
                } else {
                    let mut buf = ctx.start_command_buffer()?;
                    for step in update_steps {
                        match step {
                            RenderThreadAction::Incremental {
                                staging_buffer,
                                scatter_gather_list,
                            } => {
                                let dst_buffer = self
                                    .raytrace_data
                                    .as_ref()
                                    .context(
                                        "Got raytrace incremental update without a raytrace buffer",
                                    )?
                                    .data
                                    .buffer
                                    .clone();

                                buf.copy_buffer(CopyBufferInfo {
                                    regions: scatter_gather_list.into_iter().collect(),
                                    ..CopyBufferInfo::buffers(
                                        staging_buffer.buffer.clone(),
                                        dst_buffer,
                                    )
                                })?;
                                ctx.u32_reclaimer.give_buffer(
                                    staging_buffer,
                                    Some(framebuffer.image_i),
                                    Duration::from_secs(5),
                                );
                            }
                        }
                    }

                    Some(buf)
                }
            } else {
                if let Some(buf) = self.raytrace_data.take() {
                    ctx.u32_reclaimer.give_buffer(
                        buf.data,
                        Some(framebuffer.image_i),
                        Duration::from_secs(5),
                    );
                }
                None
            },
        )
    }

    /// Records the 3D scene (sky, far geometry, blocks, entities, raytracing, post-processing).
    /// When this returns, the scene is in [ImageId::MainColorResolved], outside of any renderpass.
    fn record_world(
        &mut self,
        ctx: &VulkanWindow,
        framebuffer: &FramebufferHolder,
        command_buf_builder: &mut CommandBufferBuilder<PrimaryAutoCommandBuffer>,
        start_tick: u64,
        scene_state: SceneState,
        mut player_position: Vector3<f64>,
        tool_state: &ToolState,
    ) -> Result<()> {
        framebuffer.begin_render_pass(
            command_buf_builder,
            CLEARING_RASTER_FRAMEBUFFER,
            &ctx.renderpasses,
            SubpassContents::Inline,
        )?;

        self.sky_pipeline
            .bind_and_draw(ctx, scene_state, command_buf_builder)?;

        self.cube_draw_calls.clear();

        {
            let entity_lock = self.client_state.entities.lock();
            if let Some(entity_target) = entity_lock.attached_to_entity {
                if let Some(entity) = entity_lock.entities.get(&entity_target.entity_id) {
                    if let Some(position) = entity.attach_position(
                        start_tick,
                        &self.client_state.entity_renderer,
                        entity_target.trailing_entity_index,
                    ) {
                        player_position = position;
                        let debug_speed = entity.debug_speed(start_tick);
                        self.client_state
                            .physics_state
                            .lock()
                            .set_position(player_position);

                        plot!(
                            "entity_buffer",
                            entity.estimated_buffer(start_tick).max(0.0) as f64
                        );
                        plot!(
                            "entity_buffer_count",
                            entity.estimated_buffer_count() as f64
                        );
                        // Most test tracks run in the Z direction, so this is an easy metric to debug with.
                        plot!("entity_z_coord", player_position.z);
                        plot!("entity_cms", entity.debug_cms() as f64);
                        plot!("entity_cme", entity.debug_cme(start_tick) as f64);
                        plot!("entity_speed", debug_speed as f64);
                    }
                }
            }
        }

        if let Some(pointee) = tool_state.pointee.as_ref() {
            let pointee_cube = self.client_state.block_renderer.make_pointee_cube(
                player_position,
                pointee.target(),
                &self.client_state,
                start_tick,
            )?;
            if let Some(pointee_cube) = pointee_cube {
                self.cube_draw_calls.push(pointee_cube);
            }
        }

        let mut chunks: Vec<_> = {
            let _span = span!("cloning chunk view");
            self.client_state.chunks.renderable_chunks_cloned_view()
        };
        plot!("total_chunks", chunks.len() as f64);

        let (batched_calls, mut batched_handled) = self
            .client_state
            .chunks
            .make_batched_draw_calls(player_position, scene_state.vp_matrix);
        // Sort by expected draw order, closest to farthest
        const HALF_CHUNK: f64 = CHUNK_SIZE_F64 / 2.0;
        chunks.sort_unstable_by_key(|(coord, _)| {
            let world_coord = vec3(
                coord.x as f64 * CHUNK_SIZE_F64 + HALF_CHUNK,
                coord.y as f64 * CHUNK_SIZE_F64 + HALF_CHUNK,
                coord.z as f64 * CHUNK_SIZE_F64 + HALF_CHUNK,
            );
            -1 * ((player_position - world_coord).magnitude2() as i64)
        });

        self.cube_draw_calls
            .extend(chunks.iter().filter_map(|(coord, chunk)| {
                if !batched_handled.contains(coord) {
                    batched_handled.insert(*coord);
                    chunk.make_draw_call(*coord, player_position, scene_state.vp_matrix)
                } else {
                    None
                }
            }));
        // Put in the batched calls later; they're likely to (but not guaranteed) to be further away
        self.cube_draw_calls.extend(batched_calls);
        plot!(
            "chunk_rate",
            self.cube_draw_calls.len() as f64 / chunks.len() as f64
        );

        let entity_draw_calls = {
            let lock = self.client_state.entities.lock();
            lock.render_calls(
                player_position,
                start_tick,
                &self.client_state.entity_renderer,
            )
        };

        let cube_uniform = self.cube_pipeline.make_uniform_buffer(ctx, scene_state)?;

        let far_mesh_calls = if self
            .client_state
            .far_geometry_enabled
            .load(Ordering::Relaxed)
        {
            let lock = self.client_state.far_geometry.lock();
            lock.draw_calls(player_position, scene_state.vp_matrix, &batched_handled)
        } else {
            Vec::new()
        };

        // At this point, we are in the Color + Depth renderpass
        let hybrid_rt_enabled = ctx.renderpasses.config.raytracing
            && ctx.renderpasses.config.hybrid_rt
            && ctx.raytracing_supported;
        if self.raytrace_data.is_none() || hybrid_rt_enabled {
            // Either we aren't raytracing, or we're raytracing reflections but rasterizing
            // all geometry.
            if !far_mesh_calls.is_empty() {
                self.far_mesh_pipeline
                    .draw(ctx, command_buf_builder, &far_mesh_calls, scene_state)
                    .context("Far mesh pipeline draw failed")?;

                command_buf_builder.end_render_pass(SubpassEndInfo::default())?;
                framebuffer.begin_render_pass(
                    command_buf_builder,
                    CLEAR_RASTER_DEPTH_ONLY,
                    &ctx.renderpasses,
                    SubpassContents::Inline,
                )?;
            }

            self.cube_pipeline
                .draw_single_step(
                    ctx,
                    command_buf_builder,
                    cube_uniform.clone(),
                    &mut self.cube_draw_calls,
                    CubeDrawStep::OpaqueSimple,
                    &scene_state,
                )
                .context("Opaque pipeline draw failed")?;

            self.cube_pipeline
                .draw_single_step(
                    ctx,
                    command_buf_builder,
                    cube_uniform.clone(),
                    &mut self.cube_draw_calls,
                    CubeDrawStep::Transparent,
                    &scene_state,
                )
                .context("Transparent pipeline draw failed")?;

            if let Some(text_data) = self.text_data.as_ref() {
                self.text_pipeline.bind_and_draw(
                    ctx,
                    scene_state,
                    command_buf_builder,
                    text_data,
                )?;
            }

            if self.raytrace_data.is_none() || hybrid_rt_enabled {
                self.cube_pipeline
                    .draw_single_step(
                        ctx,
                        command_buf_builder,
                        cube_uniform.clone(),
                        &mut self.cube_draw_calls,
                        CubeDrawStep::Translucent,
                        &scene_state,
                    )
                    .context("Translucent pipeline draw failed")?;
            }

            if hybrid_rt_enabled {
                command_buf_builder.end_render_pass(SubpassEndInfo::default())?;

                // If we're doing hybrid RT, switch to the specular + secondary depth renderpass
                // This has to happen even if we don't have anything to render, since we rely on this
                // clear for correctness
                framebuffer.begin_render_pass(
                    command_buf_builder,
                    cube_geometry::UNIFIED_FRAMEBUFFER_CLEAR_SPECULAR,
                    &ctx.renderpasses,
                    SubpassContents::Inline,
                )?;

                self.cube_pipeline
                    .draw_single_step(
                        ctx,
                        command_buf_builder,
                        cube_uniform.clone(),
                        &mut self.cube_draw_calls,
                        CubeDrawStep::OpaqueSpecular,
                        &scene_state,
                    )
                    .context("Opaque specular draw failed")?;

                // Entities draw transparent, maybe with a unified framebuffer, so they go here.
                self.entities_pipeline
                    .draw(ctx, command_buf_builder, scene_state, &entity_draw_calls)
                    .context("Entities pipeline draw failed")?;
                command_buf_builder.end_render_pass(SubpassEndInfo::default())?;
                command_buf_builder.copy_image(CopyImageInfo {
                    ..CopyImageInfo::images(
                        framebuffer
                            .get_image(ImageId::MainDepthStencil)?
                            .image()
                            .clone(),
                        framebuffer
                            .get_image(ImageId::TransparentWithSpecularDepth)?
                            .image()
                            .clone(),
                    )
                })?;
                framebuffer.begin_render_pass(
                    command_buf_builder,
                    cube_geometry::MAIN_FRAMEBUFFER,
                    &ctx.renderpasses,
                    SubpassContents::Inline,
                )?;
            } else {
                self.cube_pipeline
                    .draw_single_step(
                        ctx,
                        command_buf_builder,
                        cube_uniform.clone(),
                        &mut self.cube_draw_calls,
                        CubeDrawStep::OpaqueSpecular,
                        &scene_state,
                    )
                    .context("Opaque specular draw failed")?;
                self.entities_pipeline
                    .draw(ctx, command_buf_builder, scene_state, &entity_draw_calls)
                    .context("Entities pipeline draw failed")?;
            }
        } else {
            // This only applies if we're using raytracing for the primary geometry,
            // which is a test-only feature.
            self.cube_pipeline
                .draw_single_step(
                    ctx,
                    command_buf_builder,
                    cube_uniform.clone(),
                    &mut self.cube_draw_calls,
                    CubeDrawStep::RaytraceFallback,
                    &scene_state,
                )
                .context("Raytrace fallback pipeline draw failed")?;
        }

        if hybrid_rt_enabled {
            command_buf_builder.end_render_pass(SubpassEndInfo::default())?;

            framebuffer.begin_render_pass(
                command_buf_builder,
                cube_geometry::SPECULAR_FRAMEBUFFER,
                &ctx.renderpasses,
                SubpassContents::Inline,
            )?;

            self.cube_pipeline
                .draw_single_step(
                    ctx,
                    command_buf_builder,
                    cube_uniform.clone(),
                    &mut self.cube_draw_calls,
                    CubeDrawStep::TransparentSpecular,
                    &scene_state,
                )
                .context("TransparentSpecular pipeline draw failed")?;
        }

        command_buf_builder.end_render_pass(SubpassEndInfo::default())?;

        if let Some(buf) = self.raytrace_data.as_ref() {
            self.raytraced_pipeline
                .as_ref()
                .context("Missing raytracing pipeline; is raytracing unsupported?")?
                .run_raytracing_renderpasses(
                    ctx,
                    RaytracingBindings {
                        scene_state,
                        data: buf.data.clone(),
                        header: buf.header.clone(),
                        framebuffer,
                        player_pos: player_position,
                        render_distance: self.client_state.render_distance.load(Ordering::Relaxed),
                    },
                    command_buf_builder,
                )?;
        }

        if ctx.renderpasses.config.approx_gaussian_blit {
            self.post_process_pipeline
                .gaussian_blit(&ctx, framebuffer, command_buf_builder)?;
        } else {
            framebuffer
                .blit_supersampling_non_gaussian(command_buf_builder)
                .context("Supersampling blit failed")?;
        }

        // Begin work done in final swapchain resolution (i.e., not supersampled), but still
        // potentially HDR.
        if ctx.renderpasses.config.hdr {
            self.post_process_pipeline
                .bind_and_draw(ctx, framebuffer, command_buf_builder)?;
        }
        Ok(())
    }

    /// Records the HUD, the final blit to the output image, and the egui UI (if an egui adapter
    /// is present; it's absent when rendering headlessly).
    fn record_overlays(
        &mut self,
        ctx: &VulkanWindow,
        framebuffer: &FramebufferHolder,
        command_buf_builder: &mut CommandBufferBuilder<PrimaryAutoCommandBuffer>,
        input_capture: &mut InputCapture,
        tool_state: &ToolState,
    ) -> Result<()> {
        if self.render_hud {
            // Unlike most other pipeline holders, the flat pipeline does not manage its own
            // renderpasses
            framebuffer.begin_render_pass(
                command_buf_builder,
                FramebufferAndLoadOpId {
                    color_attachments: [(ImageId::MainColorResolved, LoadOp::Load)],
                    depth_stencil_attachment: None,
                    input_attachments: [],
                },
                &ctx.renderpasses,
                SubpassContents::Inline,
            )?;

            self.flat_pipeline
                .bind(ctx, command_buf_builder, None)
                .context("Flat pipeline bind failed")?;
            // HUD update-and-render must happen after the frame state is completed, since other layers
            // (especially tool controller) may want to consume input at higher priority than HUD
            self.flat_pipeline
                .draw(
                    command_buf_builder,
                    &self
                        .client_state
                        .hud
                        .lock()
                        .update_render_main_hud(ctx, &self.client_state, tool_state)
                        .context("HUD update-and-render failed")?,
                )
                .context("Flat pipeline draw failed")?;

            if self.client_state.minimap_enabled.load(Ordering::Relaxed) {
                let minimap = self
                    .client_state
                    .hud
                    .lock()
                    .render_minimap(ctx, &self.client_state)?;
                if let Some((draw_call, tex)) = minimap {
                    self.flat_pipeline
                        .bind(ctx, command_buf_builder, Some(&tex))?;
                    self.flat_pipeline.draw(command_buf_builder, &[draw_call])?;
                }
            }

            command_buf_builder.end_render_pass(SubpassEndInfo {
                ..Default::default()
            })?;
        }

        framebuffer
            .blit_final(command_buf_builder)
            .context("Final blit to swapchain failed")?;

        if let Some(egui_adapter) = self.egui_adapter.as_mut() {
            framebuffer.begin_render_pass(
                command_buf_builder,
                FramebufferAndLoadOpId {
                    color_attachments: [(ImageId::SwapchainColor, LoadOp::Load)],
                    depth_stencil_attachment: None,
                    input_attachments: [],
                },
                &ctx.renderpasses,
                SubpassContents::SecondaryCommandBuffers,
            )?;

            // Then draw the UI
            egui_adapter
                .draw(
                    ctx,
                    command_buf_builder,
                    &self.client_state,
                    input_capture,
                    tool_state,
                )
                .context("Egui draw failed")?;

            command_buf_builder.end_render_pass(SubpassEndInfo {
                ..Default::default()
            })?;
        }
        Ok(())
    }

    fn handle_swapchain_recreate(&mut self, ctx: &mut VulkanWindow) -> Result<()> {
        let global_config = self
            .client_state
            .settings
            .load()
            .render
            .build_global_config(&ctx);
        self.cube_pipeline = self.cube_provider.make_pipeline(
            ctx,
            self.client_state.block_renderer.atlas(),
            &global_config,
        )?;
        self.entities_pipeline = self.entities_provider.make_pipeline(
            ctx,
            self.client_state.entity_renderer.atlas(),
            &global_config,
        )?;
        self.flat_pipeline = {
            let hud_lock = self.client_state.hud.lock();
            self.flat_provider.make_pipeline(
                ctx,
                FlatPipelineConfig {
                    atlas: hud_lock.texture_atlas.as_ref(),
                    image_id: ImageId::MainColorResolved,
                },
                &global_config,
            )?
        };
        self.far_mesh_pipeline = self.far_mesh_provider.make_pipeline(ctx, &global_config)?;
        self.sky_pipeline = self.sky_provider.make_pipeline(ctx, &global_config)?;
        self.post_process_pipeline = self
            .post_process_provider
            .make_pipeline(ctx, &global_config)?;
        if let Some(provider) = self.raytraced_provider.as_ref() {
            self.raytraced_pipeline = Some(provider.make_pipeline(
                ctx,
                &self.client_state.block_renderer,
                &global_config,
            )?);
        }
        self.text_pipeline = self.text_provider.make_pipeline(&ctx, &global_config)?;
        self.egui_adapter
            .as_mut()
            .context("Missing egui adapter")?
            .notify_resize(ctx)?;
        Ok(())
    }
}

pub(crate) struct ConnectionState {
    pub(crate) progress: watch::Receiver<LoadingProgress>,
    pub(crate) result: oneshot::Receiver<Result<Option<Arc<ClientState>>>>,
    pub(crate) cancellation: CancellationToken,
    pub(crate) drop_guard: Option<DropGuard>,
}

pub(crate) enum GameLifecycle {
    MainMenu,
    Connecting(ConnectionState),
    Error(anyhow::Error),
    Active(ActiveGame),
}
impl GameLifecycle {
    fn active_game_mut(&mut self) -> Option<&mut ActiveGame> {
        if let GameLifecycle::Active(game) = self {
            Some(game)
        } else {
            None
        }
    }

    fn update_if_connected(&mut self, ctx: &VulkanWindow, event_loop: &ActiveEventLoop) {
        if let GameLifecycle::Connecting(state) = self {
            match state.result.try_recv() {
                Ok(Ok(Some(client_state))) => {
                    let mut game = match catch_unwind(AssertUnwindSafe(|| {
                        make_active_game(ctx, client_state)
                    })) {
                        Ok(Ok(game)) => {
                            match state.drop_guard.take() {
                                Some(x) => {
                                    x.disarm();
                                }
                                None => {
                                    log::error!("Expected a DropGuard in connection state but didn't find one");
                                }
                            }
                            game
                        }
                        Ok(Err(e)) => {
                            *self = GameLifecycle::Error(e);
                            return;
                        }
                        Err(payload) => {
                            let desc = payload
                                .downcast_ref::<&str>()
                                .map(|s| s.to_string())
                                .or_else(|| payload.downcast_ref::<String>().cloned())
                                .unwrap_or_else(|| "Box<dyn Any>".to_string());
                            *self = GameLifecycle::Error(anyhow!("Game setup panicked: {desc}"));
                            return;
                        }
                    };
                    let egui_adapter =
                        EguiAdapter::new(ctx, event_loop, game.client_state.egui.clone());
                    match egui_adapter {
                        Ok(mut x) => {
                            // Deliver the initial state of the window when the adapter is set up.
                            let _ = x.window_event(&WindowEvent::Focused(ctx.window().has_focus()));
                            let _ =
                                x.window_event(&WindowEvent::Resized(ctx.window().inner_size()));
                            game.egui_adapter = Some(x);
                            *self = GameLifecycle::Active(game);
                        }
                        Err(x) => *self = GameLifecycle::Error(x),
                    };
                }
                Ok(Ok(None)) => {
                    // Connection cancelled
                    *self = GameLifecycle::MainMenu;
                }
                Ok(Err(e)) => {
                    *self = GameLifecycle::Error(e);
                }
                Err(oneshot::error::TryRecvError::Closed) => {
                    *self = GameLifecycle::Error(anyhow!(
                        "Connection thread crashed without details".to_string()
                    ))
                }
                Err(oneshot::error::TryRecvError::Empty) => {
                    // pass
                }
            }
        } else if let GameLifecycle::Active(game) = self {
            let pending_error = game.client_state.pending_error.lock().take();
            if let Some(err) = pending_error {
                *self = GameLifecycle::Error(err)
            } else if game.client_state.cancel_requested() {
                if *game.client_state.wants_exit_from_game.lock() {
                    event_loop.exit();
                }
                *self = GameLifecycle::MainMenu;
            }
        }
    }
}

pub(super) fn make_active_game(
    vk_wnd: &VulkanWindow,
    client_state: Arc<ClientState>,
) -> Result<ActiveGame> {
    let global_render_config = client_state
        .settings
        .load()
        .render
        .build_global_config(vk_wnd);

    let cube_provider = cube_geometry::CubePipelineProvider::new(vk_wnd.vk_device.clone())?;
    let cube_pipeline = cube_provider.make_pipeline(
        &vk_wnd,
        client_state.block_renderer.atlas(),
        &global_render_config,
    )?;

    let entities_provider = entity_geometry::EntityPipelineProvider::new(vk_wnd.vk_device.clone())?;
    let entities_pipeline = entities_provider.make_pipeline(
        &vk_wnd,
        client_state.entity_renderer.atlas(),
        &global_render_config,
    )?;

    let flat_provider = flat_texture::FlatTexPipelineProvider::new(vk_wnd.vk_device.clone())?;
    let flat_pipeline = {
        let hud_lock = client_state.hud.lock();
        flat_provider.make_pipeline(
            &vk_wnd,
            FlatPipelineConfig {
                atlas: hud_lock.texture_atlas.as_ref(),
                image_id: ImageId::MainColorResolved,
            },
            &global_render_config,
        )?
    };

    let far_mesh_provider = far_mesh::FarMeshPipelineProvider::new(&vk_wnd)?;
    let far_mesh_pipeline = far_mesh_provider.make_pipeline(&vk_wnd, &global_render_config)?;

    let sky_provider = sky::SkyPipelineProvider::new(vk_wnd.vk_device.clone())?;
    let sky_pipeline = sky_provider.make_pipeline(&vk_wnd, &global_render_config)?;

    let post_process_provider =
        post_process::PostProcessingPipelineProvider::new(vk_wnd.vk_device.clone())?;
    let post_process_pipeline =
        post_process_provider.make_pipeline(vk_wnd, &global_render_config)?;

    let mut raytraced_provider = None;
    let mut raytraced_pipeline = None;
    if vk_wnd.vk_ctx.raytracing_supported {
        let provider = raytracer::RaytracedPipelineProvider::new(vk_wnd.vk_device.clone())?;
        raytraced_pipeline = Some(provider.make_pipeline(
            &vk_wnd,
            &client_state.block_renderer,
            &global_render_config,
        )?);
        raytraced_provider = Some(provider)
    }

    let text_provider = text_pipeline::TextPipelineProvider::new(vk_wnd.vk_device.clone())?;
    let text_pipeline = text_provider.make_pipeline(&vk_wnd, &global_render_config)?;

    let game = ActiveGame {
        cube_provider,
        cube_pipeline,
        flat_provider,
        flat_pipeline,
        entities_provider,
        entities_pipeline,
        far_mesh_provider,
        far_mesh_pipeline,
        sky_provider,
        sky_pipeline,
        post_process_provider,
        post_process_pipeline,
        raytraced_provider,
        raytraced_pipeline,
        text_provider,
        text_pipeline,
        text_data: None,
        client_state,
        egui_adapter: None,
        cube_draw_calls: vec![],
        raytrace_data: None,
        render_hud: true,
    };

    Ok(game)
}

type FutureType = FenceSignalFuture<
    PresentFuture<CommandBufferExecFuture<JoinFuture<Box<dyn GpuFuture>, SwapchainAcquireFuture>>>,
>;

pub struct GameRenderer {
    vk_wnd: VulkanWindow,
    settings: Arc<ArcSwap<GameSettings>>,
    game: Mutex<GameLifecycle>,

    main_menu: Mutex<MainMenu>,
    rt: Arc<tokio::runtime::Runtime>,

    warned_about_capture_issue: bool,

    fences: Vec<Option<Arc<FutureType>>>,
    previous_fence_i: usize,
    input_capture: InputCapture,
    need_swapchain_recreate: bool,
}
impl GameRenderer {
    pub(crate) fn create(event_loop: &ActiveEventLoop) -> Result<GameRenderer> {
        let settings = Arc::new(ArcSwap::new(GameSettings::load_from_disk()?.into()));

        let ctx = VulkanWindow::create(event_loop, &settings)?;
        let rt = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?,
        );
        let main_menu = MainMenu::new(&ctx, event_loop, settings.clone());
        let frames_in_flight = ctx.swapchain_images.len();
        let fences = vec![None; frames_in_flight];
        Ok(GameRenderer {
            vk_wnd: ctx,
            settings,
            game: Mutex::new(GameLifecycle::MainMenu),
            main_menu: Mutex::new(main_menu),
            rt,
            warned_about_capture_issue: false,
            fences,
            previous_fence_i: 0,
            input_capture: InputCapture::NotCapturing,
            need_swapchain_recreate: false,
        })
    }
}

pub struct GameApplication {
    renderer: Option<GameRenderer>,
}
impl GameApplication {
    pub fn new() -> Self {
        Self { renderer: None }
    }
}

impl ApplicationHandler for GameApplication {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.renderer.is_none() {
            self.renderer = Some(GameRenderer::create(event_loop).unwrap());
            platform_specific_resume();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(renderer) = &mut self.renderer {
            renderer.window_event(event_loop, window_id, event);
        }
    }

    fn device_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let Some(renderer) = &mut self.renderer {
            renderer.device_event(event_loop, device_id, event);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(renderer) = &mut self.renderer {
            renderer.vk_wnd.window().request_redraw();
        }
    }
}

impl GameRenderer {
    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if event == WindowEvent::RedrawRequested {
            return self.redraw(event_loop);
        }

        if let InputCapture::Capturing(action) = self.input_capture {
            match &event {
                WindowEvent::KeyboardInput { event, .. } => {
                    self.input_capture =
                        InputCapture::Captured(action, Keybind::Key(event.physical_key));
                    return;
                }
                WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    button,
                    ..
                } => {
                    self.input_capture =
                        InputCapture::Captured(action, Keybind::MouseButton(*button));
                    return;
                }
                _ => {}
            }
        }
        if let WindowEvent::Resized(_) = &event {
            self.need_swapchain_recreate = true;
        }

        let mut game_lock = self.game.lock();
        game_lock.update_if_connected(&self.vk_wnd, event_loop);

        if let Some(game) = game_lock.active_game_mut() {
            if event == WindowEvent::CloseRequested || event == WindowEvent::Destroyed {
                game.client_state.shutdown.cancel();
                event_loop.exit();
                return;
            }
            let consumed = game
                .egui_adapter
                .as_mut()
                .expect("Running game should have egui adapter")
                .window_event(&event);

            if !consumed {
                game.client_state.window_event(&event);
            }
        } else {
            if event == WindowEvent::CloseRequested || event == WindowEvent::Destroyed {
                event_loop.exit();
                return;
            }
            self.main_menu.lock().update(&event);
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let mut game_lock = self.game.lock();

        if let Some(game) = game_lock.active_game_mut() {
            game.client_state.device_event(&event);
        }
    }

    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        let mut game_lock = self.game.lock();

        game_lock.update_if_connected(&self.vk_wnd, event_loop);
        if self.vk_wnd.want_recreate.swap(false, Ordering::AcqRel) {
            self.need_swapchain_recreate = true;
        }
        if let Some(game) = game_lock.active_game_mut() {
            let _span = span!("MainEventsCleared");
            if self.vk_wnd.window().has_focus()
                && game.client_state.input.lock().is_mouse_captured()
            {
                let size = self.vk_wnd.window().inner_size();
                match self
                    .vk_wnd
                    .window()
                    .set_cursor_position(PhysicalPosition::new(size.width / 2, size.height / 2))
                {
                    Ok(_) => (),
                    Err(e) => {
                        if !self.warned_about_capture_issue {
                            self.warned_about_capture_issue = true;
                            log::warn!(
                                "Failed to move cursor position to center of window. This message will only display once per session. {:?}",
                                e
                            );
                        }
                    }
                }
                let mode = if cfg!(target_os = "macos") {
                    winit::window::CursorGrabMode::Locked
                } else {
                    winit::window::CursorGrabMode::Confined
                };
                match self.vk_wnd.window().set_cursor_grab(mode) {
                    Ok(_) => (),
                    Err(e) => {
                        if !self.warned_about_capture_issue {
                            self.warned_about_capture_issue = true;
                            log::warn!(
                                "Failed to grab cursor, falling back to non-confined. This message will only display once per session. {:?}",
                                e
                            );
                        }
                    }
                }
                self.vk_wnd.window().set_cursor_visible(false);
            } else {
                self.vk_wnd.window().set_cursor_visible(true);
                match self
                    .vk_wnd
                    .window()
                    .set_cursor_grab(winit::window::CursorGrabMode::None)
                {
                    Ok(_) => (),
                    Err(_) => {
                        if !self.warned_about_capture_issue {
                            self.warned_about_capture_issue = true;
                            log::warn!(
                                "Failed to release cursor, falling back to non-confined. This message will only display once per session."
                            );
                        }
                    }
                }
            }
        } else {
            self.vk_wnd
                .window()
                .set_cursor_grab(winit::window::CursorGrabMode::None)
                .unwrap();
            self.vk_wnd.window().set_cursor_visible(true);
        }

        if self.need_swapchain_recreate {
            let _span = span!("Recreate swapchain");
            let size = self.vk_wnd.window().inner_size();

            if size.height == 0 || size.width == 0 {
                if let Some(game) = game_lock.active_game_mut() {
                    game.advance_without_rendering();
                    // Hacky, otherwise we spin really fast here, while also messing
                    // with physics state thanks to tiny updates.
                    //
                    // This has to hold together long enough until vulkano releases the
                    // taskgraph and this whole module is rewritten anyway.
                    std::thread::sleep(Duration::from_millis(100));
                }
                return;
            }

            self.need_swapchain_recreate = false;
            if let Err(e) = self.vk_wnd.recreate_swapchain(
                size,
                self.settings
                    .load()
                    .render
                    .build_global_config(&self.vk_wnd),
            ) {
                *game_lock = GameLifecycle::Error(e);
            }
            self.vk_wnd.viewport.extent = size.into();
            if let Some(game) = game_lock.active_game_mut() {
                if let Err(e) = game.handle_swapchain_recreate(&mut self.vk_wnd) {
                    *game_lock = GameLifecycle::Error(e);
                };
            }
        }

        let _swapchain_span = span!("Acquire swapchain image");
        let (image_i, suboptimal, acquire_future) =
            match swapchain::acquire_next_image(self.vk_wnd.swapchain().clone(), None) {
                Ok(r) => r,
                Err(Validated::Error(VulkanError::OutOfDate)) => {
                    info!("Swapchain out of date");
                    self.need_swapchain_recreate = true;
                    if let Some(game) = game_lock.active_game_mut() {
                        game.advance_without_rendering();
                    }
                    return;
                }
                Err(e) => panic!("failed to acquire next image: {:?}", e),
            };
        Client::running()
            .expect("tracy client must be running")
            .frame_mark();
        if suboptimal {
            self.need_swapchain_recreate = true;
        }
        if let Some(image_fence) = &self.fences[image_i as usize] {
            // TODO: This sometimes stalls for a long time. Figure out why.
            image_fence.wait(None).unwrap();
        }
        let mut previous_future = match self.fences[self.previous_fence_i].clone() {
            // Create a NowFuture
            None => {
                let mut now = vulkano::sync::now(self.vk_wnd.vk_device.clone());
                now.cleanup_finished();
                now.boxed()
            }
            // Use the existing FenceSignalFuture
            Some(fence) => fence.boxed(),
        };
        drop(_swapchain_span);
        let window_size = self.vk_wnd.window().inner_size();

        let fb_holder = &self.vk_wnd.framebuffers[image_i as usize];

        let game_command_buffers = if let Some(game) = game_lock.active_game_mut() {
            match game.build_command_buffers(
                window_size,
                &self.vk_wnd,
                fb_holder,
                &mut self.input_capture,
            ) {
                Ok(x) => Some(x),
                Err(e) => {
                    *game_lock = GameLifecycle::Error(e);
                    None
                }
            }
        } else {
            None
        };
        let command_buffers = if let Some(FrameCommandBuffers {
            primary,
            prework,
            ime_enabled,
        }) = game_command_buffers
        {
            self.vk_wnd.window().set_ime_allowed(ime_enabled);
            (primary, prework)
        } else {
            // either we're in the main menu or we got an error building the real
            // game buffers
            let mut command_buf_builder = self.vk_wnd.start_command_buffer().unwrap();
            // we're not in the active game, allow the IME
            self.vk_wnd.window().set_ime_allowed(true);

            fb_holder
                .begin_render_pass(
                    &mut command_buf_builder,
                    FramebufferAndLoadOpId {
                        color_attachments: [(ImageId::SwapchainColor, LoadOp::DontCare)],
                        depth_stencil_attachment: None,
                        input_attachments: [],
                    },
                    &self.vk_wnd.renderpasses(),
                    SubpassContents::SecondaryCommandBuffers,
                )
                .unwrap();

            if let Some(connection_settings) = self.main_menu.lock().draw(
                &mut self.vk_wnd,
                &mut game_lock,
                &mut command_buf_builder,
                &mut self.input_capture,
            ) {
                self.start_connection(connection_settings);
            }
            command_buf_builder
                .end_render_pass(SubpassEndInfo {
                    ..Default::default()
                })
                .unwrap();

            (
                command_buf_builder
                    .build()
                    .with_context(|| "Command buffer build failed")
                    .unwrap(),
                None,
            )
        };

        let (primary, prework) = command_buffers;

        if let Some(prework) = prework {
            let _span = span!("prework submit");
            previous_future = Box::new(
                previous_future
                    .then_execute(self.vk_wnd.graphics_queue.clone(), prework)
                    .unwrap()
                    .then_signal_fence_and_flush()
                    .unwrap(),
            );
        }

        {
            let _span = span!("submit to Vulkan");
            let future = previous_future
                .join(acquire_future)
                .then_execute(self.vk_wnd.graphics_queue.clone(), primary)
                .unwrap()
                .then_swapchain_present(
                    self.vk_wnd.graphics_queue.clone(),
                    SwapchainPresentInfo::swapchain_image_index(
                        self.vk_wnd.swapchain().clone(),
                        image_i,
                    ),
                )
                .then_signal_fence_and_flush();
            self.fences[image_i as usize] = match future {
                // Holding this in an Arc makes this easier
                #[allow(clippy::arc_with_non_send_sync)]
                Ok(value) => Some(Arc::new(value)),
                Err(Validated::Error(VulkanError::OutOfDate)) => {
                    self.need_swapchain_recreate = true;
                    None
                }
                Err(e) => {
                    log::error!("failed to flush future: {e}");
                    None
                }
            };
        }
        self.previous_fence_i = image_i as usize;
    }

    fn start_connection(&self, connection: ConnectionSettings) {
        let game_settings = self.settings.clone();

        {
            let ctx = self.vk_wnd.clone_context();
            self.rt.spawn(async move {
                let active_game = connect_impl(
                    ctx,
                    game_settings,
                    connection.host,
                    connection.user,
                    connection.pass,
                    connection.register,
                    connection.progress,
                    connection.cancellation,
                )
                .await;
                match connection.result.send(active_game) {
                    Ok(_) => {}
                    Err(_) => {
                        panic!("Failed to hand off the active game to the renderer.")
                    }
                }
            });
        }
    }
}

impl Drop for ActiveGame {
    fn drop(&mut self) {
        log::warn!("Dropping ActiveGame");
        self.client_state.shutdown.cancel()
    }
}

pub(crate) struct ConnectionSettings {
    pub(crate) host: String,
    pub(crate) user: String,
    pub(crate) pass: String,
    pub(crate) register: bool,

    pub(crate) progress: watch::Sender<LoadingProgress>,
    pub(crate) result: oneshot::Sender<Result<Option<Arc<ClientState>>>>,
    pub(crate) cancellation: CancellationToken,
}

pub(crate) async fn connect_impl(
    ctx: Arc<VulkanContext>,
    settings: Arc<ArcSwap<GameSettings>>,
    server_addr: String,
    username: String,
    password: String,
    register: bool,
    progress: watch::Sender<LoadingProgress>,
    cancel: CancellationToken,
) -> Result<Option<Arc<ClientState>>> {
    connect_impl_with_options(
        ctx,
        settings,
        server_addr,
        username,
        password,
        register,
        progress,
        cancel,
        false,
    )
    .await
}

pub(crate) async fn connect_impl_with_options(
    ctx: Arc<VulkanContext>,
    settings: Arc<ArcSwap<GameSettings>>,
    server_addr: String,
    username: String,
    password: String,
    register: bool,
    mut progress: watch::Sender<LoadingProgress>,
    cancel: CancellationToken,
    insecure_no_auth: bool,
) -> Result<Option<Arc<ClientState>>> {
    let addr_for_status = server_addr.clone();
    progress.send_modify(|p| {
        p.server_addr = addr_for_status.clone();
        p.set_status(format!("Connecting to {}", addr_for_status));
    });
    let connect_outcome = cancel
        .run_until_cancelled(net_client::connect_game(
            server_addr,
            username,
            password,
            register,
            settings,
            ctx,
            &mut progress,
            cancel.clone(),
            insecure_no_auth,
        ))
        .await;
    match connect_outcome {
        None => Ok(None),
        Some(maybe_state) => Ok(Some(maybe_state?)),
    }
}

#[cfg(windows)]
fn platform_specific_resume() {
    let mut index: u32 = 0;
    let name: &[u8] = b"Games\0";
    unsafe {
        use windows_sys::Win32::System::Threading::AvSetMmThreadCharacteristicsA;

        let h = AvSetMmThreadCharacteristicsA(name.as_ptr(), &mut index);
        if h.is_null() {
            use windows_sys::Win32::Foundation::GetLastError;
            let err = GetLastError();
            log::error!("Failed to set thread characteristics: {:x}", err);
        }
    }
}
#[cfg(not(windows))]
fn platform_specific_resume() {
    // Do nothing
}
