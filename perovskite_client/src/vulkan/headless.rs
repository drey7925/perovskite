// Copyright 2026 drey7925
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

//! Headless, single-shot rendering: log in, wait for chunks around a fixed camera to load, render
//! one frame into an offscreen image, and write it out as a PNG.
//!
//! There is no window, surface, swapchain, egui, or audio output, so this works with a software
//! Vulkan implementation (e.g. Mesa's lavapipe/llvmpipe) on a machine without a display.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use arc_swap::ArcSwap;
use cgmath::Vector3;
use perovskite_core::coordinates::BlockCoordinate;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use vulkano::sync::GpuFuture;
use winit::dpi::PhysicalSize;

use super::game_renderer::{make_active_game, FrameCommandBuffers};
use super::VulkanWindow;
use crate::client_state::chunk::minimap::{Minimap, MinimapScratchpad};
use crate::client_state::settings::{GameSettings, Supersampling};
use crate::loading_diagram::LoadingProgress;
use crate::main_menu::InputCapture;
use crate::net_client::{connect_with_progress, AuthData, ConnectionTarget};

/// Which menu screen to render in headless menu-preview mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadlessMenuScreen {
    /// The main connection menu.
    MainMenu,
    /// The architectural block-diagram loading screen at the given initialization step (0..=13).
    LoadingDemo { step: usize },
}

pub struct HeadlessMenuRequest {
    pub screen: HeadlessMenuScreen,
    pub width: u32,
    pub height: u32,
    pub output: PathBuf,
    pub pixels_per_point: f32,
    pub settings_from_disk: bool,
}

/// Renders a menu or loading screen headlessly via `egui-wgpu` and writes it as a PNG.
///
/// Requires the `headless-menu` Cargo feature.
#[cfg(feature = "headless-menu")]
pub fn render_headless_menu(request: HeadlessMenuRequest) -> Result<()> {
    use egui_wgpu::{Renderer as EguiWgpuRenderer, ScreenDescriptor};
    use tokio::sync::oneshot;

    use super::game_renderer::{ConnectionState, GameLifecycle};
    use super::shaders::egui_adapter::set_up_fonts;
    use crate::main_menu::MainMenuState;

    anyhow::ensure!(
        request.width > 0 && request.height > 0,
        "Headless target must be non-empty"
    );
    anyhow::ensure!(request.pixels_per_point > 0.0, "UI scale must be positive");

    let mut settings = if request.settings_from_disk {
        GameSettings::load_from_disk()?
    } else {
        GameSettings::default()
    };
    settings.audio.enable_audio = false;
    let settings = Arc::new(ArcSwap::new(Arc::new(settings)));

    let mut egui_ctx = egui::Context::default();
    set_up_fonts(&mut egui_ctx);
    let mut style = (*egui_ctx.style()).clone();
    style
        .text_styles
        .insert(egui::TextStyle::Body, egui::FontId::proportional(16.0));
    egui_ctx.set_style(style);
    egui_extras::install_image_loaders(&egui_ctx);

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .or_else(|| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
    })
    .context("No suitable wgpu adapter found for headless menu rendering")?;
    log::info!(
        "Headless menu rendering on {:?} ({:?})",
        adapter.get_info().name,
        adapter.get_info().backend
    );

    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .context("Failed to create wgpu device for headless menu rendering")?;

    let target_format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = EguiWgpuRenderer::new(&device, target_format, None, 1, false);

    let mut menu_state = MainMenuState::new(settings, false);
    let mut input_capture = InputCapture::NotCapturing;

    let mut game_state = match request.screen {
        HeadlessMenuScreen::MainMenu => GameLifecycle::MainMenu,
        HeadlessMenuScreen::LoadingDemo { step } => {
            let (_tx, rx) = watch::channel(LoadingProgress::demo_at_step(step));
            let (_res_tx, res_rx) = oneshot::channel();
            let cancellation = CancellationToken::new();
            GameLifecycle::Connecting(ConnectionState {
                progress: rx,
                result: res_rx,
                cancellation: cancellation.clone(),
                drop_guard: Some(cancellation.drop_guard()),
            })
        }
    };

    let logical_w = request.width as f32 / request.pixels_per_point;
    let logical_h = request.height as f32 / request.pixels_per_point;

    // Run two warmup frames so egui finishes initial layout and font atlas uploads before capture.
    let mut last_output = None;
    for frame_idx in 0..3 {
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(logical_w, logical_h),
            )),
            time: Some(frame_idx as f64 * 0.25),
            viewports: std::iter::once((
                egui::ViewportId::ROOT,
                egui::ViewportInfo {
                    native_pixels_per_point: Some(request.pixels_per_point),
                    ..Default::default()
                },
            ))
            .collect(),
            ..Default::default()
        };
        let full_output = egui_ctx.run(raw_input, |ctx| {
            let _ = menu_state.draw_ui(ctx, &mut game_state, None, &mut input_capture);
        });
        for (id, delta) in &full_output.textures_delta.set {
            renderer.update_texture(&device, &queue, *id, delta);
        }
        for id in &full_output.textures_delta.free {
            renderer.free_texture(id);
        }
        last_output = Some(full_output);
    }

    let full_output = last_output.expect("loop ran at least once");
    let screen = ScreenDescriptor {
        size_in_pixels: [request.width, request.height],
        pixels_per_point: request.pixels_per_point,
    };
    let primitives = egui_ctx.tessellate(full_output.shapes, request.pixels_per_point);

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("headless-menu-target"),
        size: wgpu::Extent3d {
            width: request.width,
            height: request.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("headless-menu-encoder"),
    });
    let user_cmds = renderer.update_buffers(&device, &queue, &mut encoder, &primitives, &screen);

    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("headless-menu-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &texture_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        let mut pass = pass.forget_lifetime();
        renderer.render(&mut pass, &primitives, &screen);
    }

    let bytes_per_pixel = 4u32;
    let unpadded_bytes_per_row = request.width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("headless-menu-readback"),
        size: (padded_bytes_per_row as u64) * (request.height as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(request.height),
            },
        },
        wgpu::Extent3d {
            width: request.width,
            height: request.height,
            depth_or_array_layers: 1,
        },
    );

    queue.submit(
        user_cmds
            .into_iter()
            .chain(std::iter::once(encoder.finish())),
    );

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .context("wgpu readback channel closed")?
        .context("Failed to map wgpu readback buffer")?;

    let mapped = slice.get_mapped_range();
    let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * request.height) as usize);
    for row in 0..request.height {
        let start = (row * padded_bytes_per_row) as usize;
        let end = start + unpadded_bytes_per_row as usize;
        pixels.extend_from_slice(&mapped[start..end]);
    }
    drop(mapped);
    readback.unmap();

    let mut image = ::image::RgbaImage::from_raw(request.width, request.height, pixels)
        .context("Readback buffer had an unexpected size")?;
    for pixel in image.pixels_mut() {
        pixel.0[3] = 255;
    }
    image
        .save(&request.output)
        .with_context(|| format!("Failed to write {}", request.output.display()))?;
    log::info!("Wrote {}", request.output.display());
    Ok(())
}

/// Stub when compiled without the `headless-menu` Cargo feature.
#[cfg(not(feature = "headless-menu"))]
pub fn render_headless_menu(_request: HeadlessMenuRequest) -> Result<()> {
    bail!(
        "Headless menu rendering requires the `headless-menu` feature; \
         rebuild with `--features headless-menu`"
    );
}

pub struct HeadlessRenderRequest {
    /// Server address, e.g. `grpc://localhost:28275`
    pub server: String,
    pub username: String,
    pub password: String,
    /// Register a new account rather than logging into an existing one
    pub register: bool,
    /// Connect using insecure no-auth mode (for trusted local/dev servers)
    pub insecure_no_auth: bool,

    /// Camera (eye) position in world coordinates
    pub position: Vector3<f64>,
    /// Camera azimuth, in degrees
    pub azimuth: f64,
    /// Camera elevation, in degrees. Positive looks up.
    pub elevation: f64,

    pub width: u32,
    pub height: u32,
    pub output: Option<PathBuf>,
    pub minimap_out: Option<PathBuf>,
    pub heightmap_out: Option<PathBuf>,
    pub minimap_size: i32,
    pub skip_3d_render: bool,
    pub fast_render: bool,

    /// Chunk loading is considered done once every chunk within `near_radius` of the camera has
    /// arrived, and after that the number of renderable (i.e. meshed, non-empty) chunks has not
    /// changed for this long. The server sends, and the mesh workers process, chunks nearest to
    /// the camera first, so this is a reasonable proxy for "the view is loaded".
    ///
    /// The total number of *loaded* chunks is not used, since the server keeps streaming distant
    /// (often all-air, hence never renderable) chunks long after the visible ones arrive.
    /// A stable renderable count alone isn't enough either: on a slow client/server, chunks
    /// can trickle in slowly enough to look settled before the nearby ones have arrived.
    pub settle_time: Duration,
    /// Radius, in chunks (per axis), around the camera that must be fully loaded before
    /// rendering. The server always sends chunks within 3 chunks of the player, so values up to 3
    /// are safe; larger values may never be satisfied (and will wait until `max_wait`).
    pub near_radius: i32,
    /// Render anyway (with a warning) if chunks haven't settled after this long.
    pub max_wait: Duration,
    /// Number of frames to render before the captured one. Some state (e.g. raytrace buffers,
    /// text, HUD contents) is only uploaded during a frame, so a warmup frame helps.
    pub warmup_frames: u32,
    pub render_hud: bool,
    /// Use the interactive client's settings file (e.g. to match render settings) instead of
    /// defaults. Audio is disabled either way.
    pub settings_from_disk: bool,
    /// Overrides the render distance (in chunks) from settings.
    pub render_distance: Option<u32>,
}

/// Runs a full headless render as described by the request, blocking until the PNG is written.
pub fn render_headless(request: HeadlessRenderRequest) -> Result<()> {
    let mut settings = if request.settings_from_disk {
        GameSettings::load_from_disk()?
    } else {
        GameSettings::default()
    };
    settings.audio.enable_audio = false;
    if let Some(render_distance) = request.render_distance {
        settings.render.render_distance = render_distance;
    }
    if request.fast_render {
        settings.render.supersampling = Supersampling::None;
        settings.render.hdr = false;
        settings.render.bloom_strength = 0.0;
        settings.render.lens_flare_strength = 0.0;
        settings.render.blur_steps = 0;
        settings.render.raytracing = false;
        settings.render.force_primary_rt = false;
        settings.render.on_demand_raytracing = false;
    }
    if !request.skip_3d_render && request.output.is_none() {
        bail!("--out is required unless --skip-3d-render is set");
    }
    let settings = Arc::new(ArcSwap::new(Arc::new(settings)));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    let vk_wnd = VulkanWindow::create_headless(&settings, request.width, request.height)
        .context("Failed to create headless Vulkan context")?;
    log::info!("Headless rendering on {}", vk_wnd.current_gpu_name());

    let cancellation = CancellationToken::new();
    let (progress_tx, mut progress_rx) =
        watch::channel(LoadingProgress::new(request.server.clone()));

    let auth = if request.insecure_no_auth {
        AuthData::InsecureNoAuth {
            user: request.username.clone(),
        }
    } else {
        AuthData::OpaqueLogin {
            user: request.username.clone(),
            pass: request.password.clone(),
        }
    };

    let target = ConnectionTarget::Grpc {
        host: request.server.clone(),
    };

    let connection = rt.spawn(connect_with_progress(
        vk_wnd.clone_context(),
        settings.clone(),
        target,
        auth,
        progress_tx,
        cancellation.clone(),
    ));
    rt.spawn(async move {
        while progress_rx.changed().await.is_ok() {
            let progress = progress_rx.borrow_and_update().clone();
            log::info!(
                "Connecting: {:.0}% {}",
                progress.fraction() * 100.0,
                progress.status_message
            );
        }
    });
    let client_state = rt
        .block_on(connection)
        .context("Connection task panicked")??
        .context("Connection was cancelled")?;

    client_state.physics_state.lock().pin_camera(
        request.position,
        request.azimuth,
        request.elevation,
    );

    let mut game = make_active_game(&vk_wnd, client_state.clone())?;
    game.render_hud = request.render_hud;

    wait_for_chunks(
        &mut game,
        &client_state,
        request.position,
        request.near_radius,
        request.settle_time,
        request.max_wait,
    )?;

    if request.minimap_out.is_some() || request.heightmap_out.is_some() {
        anyhow::ensure!(request.minimap_size > 0, "--minimap-size must be positive");
        let half = request.minimap_size / 2;
        let min_coord = (
            request.position.x.floor() as i32 - half,
            request.position.z.floor() as i32 - half,
        );
        let mut scratchpad = MinimapScratchpad::default();
        let (terrain_image, heightmap_image) = Minimap::build_cpu_images(
            &client_state.chunks,
            min_coord,
            (request.minimap_size, request.minimap_size),
            &mut scratchpad,
            &client_state.block_types,
            true,
        );
        if let Some(path) = &request.minimap_out {
            terrain_image
                .save(path)
                .with_context(|| format!("Failed to write {}", path.display()))?;
            log::info!("Wrote minimap {}", path.display());
        }
        if let Some(path) = &request.heightmap_out {
            heightmap_image
                .save(path)
                .with_context(|| format!("Failed to write {}", path.display()))?;
            log::info!("Wrote heightmap {}", path.display());
        }
    }

    if !request.skip_3d_render {
        let output = request
            .output
            .as_ref()
            .context("--out is required unless --skip-3d-render is set")?;
        let size = PhysicalSize::new(request.width, request.height);
        let framebuffer = &vk_wnd.framebuffers[0];
        let mut input_capture = InputCapture::NotCapturing;
        for i in 0..=request.warmup_frames {
            let FrameCommandBuffers {
                primary, prework, ..
            } = game
                .build_command_buffers(size, &vk_wnd, framebuffer, &mut input_capture)
                .with_context(|| format!("Failed to build command buffers for frame {i}"))?;
            let mut future = vulkano::sync::now(vk_wnd.vk_device.clone()).boxed();
            if let Some(prework) = prework {
                future = future
                    .then_execute(vk_wnd.graphics_queue.clone(), prework)?
                    .boxed();
            }
            future
                .then_execute(vk_wnd.graphics_queue.clone(), primary)?
                .then_signal_fence_and_flush()?
                .wait(None)?;
        }
        if let Some(err) = client_state.pending_error.lock().take() {
            return Err(err.context("Client failed while rendering"));
        }

        let mut image = vk_wnd.read_back_target(0)?;
        // The output image may have garbage alpha (e.g. from the sky or UI blending); a screenshot
        // should be opaque.
        for pixel in image.pixels_mut() {
            pixel.0[3] = 255;
        }
        image
            .save(output)
            .with_context(|| format!("Failed to write {}", output.display()))?;
        log::info!("Wrote {}", output.display());
    }

    drop(game);
    client_state.shutdown.cancel();
    cancellation.cancel();
    drop(client_state);
    rt.shutdown_timeout(Duration::from_secs(2));
    Ok(())
}

fn wait_for_chunks(
    game: &mut super::game_renderer::ActiveGame,
    client_state: &crate::client_state::ClientState,
    camera_position: Vector3<f64>,
    near_radius: i32,
    settle_time: Duration,
    max_wait: Duration,
) -> Result<()> {
    let camera_chunk = BlockCoordinate::try_from(camera_position)
        .context("Camera position out of bounds")?
        .chunk();
    let start = Instant::now();
    let mut near_loaded_at = None;
    let mut last_renderable = 0;
    let mut last_change = Instant::now();
    loop {
        if let Some(err) = client_state.pending_error.lock().take() {
            return Err(err.context("Client failed while waiting for chunks"));
        }
        if client_state.cancel_requested() {
            bail!("Client shut down while waiting for chunks");
        }
        // Runs the per-frame client state update (with the camera pinned, so no physics). This
        // also publishes the camera position to the mesh workers and the network.
        game.advance_without_rendering();

        let (loaded, renderable) = client_state.chunks.chunk_counts();
        if renderable != last_renderable {
            last_renderable = renderable;
            last_change = Instant::now();
        }
        let (near_loaded, near_total) =
            client_state.chunks.loaded_within(camera_chunk, near_radius);
        if near_loaded_at.is_none() && near_loaded == near_total {
            log::info!(
                "All {near_total} chunks near the camera loaded after {:.1}s",
                start.elapsed().as_secs_f64()
            );
            near_loaded_at = Some(Instant::now());
        }
        let settled = near_loaded_at.is_some_and(|t| t.elapsed() >= settle_time)
            && last_change.elapsed() >= settle_time;
        if settled {
            log::info!(
                "Chunks settled after {:.1}s: {loaded} loaded, {renderable} renderable",
                start.elapsed().as_secs_f64()
            );
            return Ok(());
        }
        if start.elapsed() >= max_wait {
            log::warn!(
                "Chunks did not settle within {:.1}s ({near_loaded}/{near_total} near the camera, \
                 {loaded} loaded, {renderable} renderable); rendering anyway",
                max_wait.as_secs_f64()
            );
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}
