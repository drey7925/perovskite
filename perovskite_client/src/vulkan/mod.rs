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

pub(crate) mod block_renderer;
pub(crate) mod entity_renderer;
pub(crate) mod far_geometry;
pub mod game_renderer;
pub mod headless;
pub(crate) mod mini_renderer;
pub(crate) mod shaders;
pub(crate) mod util;
// Public for benchmarking
mod atlas;
pub mod gpu_chunk_table;
pub(crate) mod raytrace_buffer;
pub(crate) mod text_renderer;

use anyhow::{bail, ensure, Context, Error, Result};
use arc_swap::ArcSwap;
use enum_map::EnumMap;

use log::warn;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::smallvec;
use std::collections::hash_map::Entry;
use std::collections::BTreeMap;
use std::fmt::{Debug, Display, Formatter, Write};
use std::sync::atomic::AtomicBool;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use std::{ops::Deref, sync::Arc};
use texture_packer::Rect;
use tracy_client::span;
use vulkano::buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, Subbuffer};
use vulkano::command_buffer::allocator::StandardCommandBufferAllocatorCreateInfo;
use vulkano::command_buffer::{
    BlitImageInfo, BufferImageCopy, CommandBufferUsage, CopyBufferInfo, CopyBufferToImageInfo,
    CopyImageToBufferInfo, SubpassBeginInfo,
};
use vulkano::descriptor_set::DescriptorSet;
use vulkano::format::NumericFormat;
use vulkano::image::sampler::{Filter, Sampler, SamplerCreateInfo};
use vulkano::image::view::ImageViewCreateInfo;
use vulkano::image::{
    Image, ImageAspects, ImageCreateInfo, ImageLayout, ImageSubresourceLayers,
    ImageSubresourceRange, ImageType,
};
use vulkano::memory::allocator::{
    AllocationCreateInfo, GenericMemoryAllocatorCreateInfo, MemoryTypeFilter,
};
use vulkano::memory::{MemoryProperties, MemoryPropertyFlags};
use vulkano::pipeline::graphics::viewport::{Scissor, ViewportState};
use vulkano::render_pass::{
    AttachmentDescription, AttachmentLoadOp, AttachmentReference, AttachmentStoreOp,
    RenderPassCreateInfo, SubpassDescription,
};
use vulkano::swapchain::{ColorSpace, Surface};
use vulkano::{
    command_buffer::{
        allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder,
        PrimaryAutoCommandBuffer, PrimaryCommandBufferAbstract, RenderPassBeginInfo,
        SubpassContents,
    },
    descriptor_set::{allocator::StandardDescriptorSetAllocator, WriteDescriptorSet},
    device::{
        physical::PhysicalDevice, Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures,
        Queue, QueueCreateInfo,
    },
    format::{ClearValue, Format, FormatFeatures},
    image::{view::ImageView, ImageUsage},
    memory::allocator::{BuddyAllocator, GenericMemoryAllocator},
    pipeline::{graphics::viewport::Viewport, GraphicsPipeline, Pipeline},
    render_pass::{Framebuffer, FramebufferCreateInfo, RenderPass},
    swapchain::{Swapchain, SwapchainCreateInfo},
    sync::GpuFuture,
    DeviceSize, Validated, Version,
};
use winit::dpi::Size;
use winit::event_loop::ActiveEventLoop;
use winit::{dpi::PhysicalSize, window::Window};

pub(crate) type CommandBufferBuilder<L> = AutoCommandBufferBuilder<L>;

use self::util::select_physical_device;
use crate::client_state::settings::{GameSettings, Supersampling};
use crate::vulkan::shaders::cube_geometry::CubeGeometryVertex;
use crate::vulkan::shaders::raytracer::{
    TexRef, RAYTRACING_REQUIRED_EXTENSIONS, RAYTRACING_REQUIRED_FEATURES,
};
use crate::vulkan::shaders::LiveRenderConfig;
use crate::vulkan::text_renderer::TextVertex;

pub(crate) type VkAllocator = GenericMemoryAllocator<BuddyAllocator>;

pub(crate) struct VulkanContext {
    vk_device: Arc<Device>,
    graphics_queue: Arc<Queue>,
    transfer_queue: Arc<Queue>,
    memory_allocator: Arc<VkAllocator>,
    command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    /// The format of the image buffer used for rendering to *screen*. Render-to-texture always uses R8G8B8A8_SRGB
    swapchain_format: Format,
    /// Probed at startup
    depth_stencil_format: Format,

    swapchain_len: usize,
    /// For settings, all GPUs detected on this machine
    all_gpus: Vec<String>,
    max_draw_indexed_index_value: u32,

    u32_reclaimer: Arc<BufferReclaim<u32>>,
    cgv_reclaimer: Arc<BufferReclaim<CubeGeometryVertex>>,
    txv_reclaimer: Arc<BufferReclaim<TextVertex>>,

    raytracing_supported: bool,
}

impl VulkanContext {
    pub(crate) fn command_buffer_allocator(&self) -> Arc<StandardCommandBufferAllocator> {
        self.command_buffer_allocator.clone()
    }

    pub(crate) fn clone_allocator(&self) -> Arc<VkAllocator> {
        self.memory_allocator.clone()
    }

    pub(crate) fn clone_graphics_queue(&self) -> Arc<Queue> {
        self.graphics_queue.clone()
    }

    pub(crate) fn clone_transfer_queue(&self) -> Arc<Queue> {
        self.transfer_queue.clone()
    }

    pub(crate) fn current_gpu_name(&self) -> &str {
        self.vk_device
            .physical_device()
            .properties()
            .device_name
            .as_ref()
    }

    pub(crate) fn all_gpus(&self) -> &[String] {
        &self.all_gpus
    }

    pub(crate) fn raytracing_supported(&self) -> bool {
        self.raytracing_supported
    }

    pub(crate) fn swapchain_format(&self) -> Format {
        self.swapchain_format
    }

    pub(crate) fn depth_stencil_format(&self) -> Format {
        self.depth_stencil_format
    }

    fn start_command_buffer(&self) -> Result<AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>> {
        let _span = span!("start_command_buffer");
        let builder = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator.clone(),
            self.graphics_queue.queue_family_index(),
            vulkano::command_buffer::CommandBufferUsage::OneTimeSubmit,
        )?;

        Ok(builder)
    }

    pub(crate) fn depth_clear_value(&self) -> ClearValue {
        if self
            .depth_stencil_format
            .aspects()
            .contains(ImageAspects::STENCIL)
        {
            ClearValue::DepthStencil((1.0, 0))
        } else {
            ClearValue::Depth(1.0)
        }
    }

    pub(crate) fn iter_to_device_via_staging<T: BufferContents>(
        &self,
        data: impl ExactSizeIterator<Item = T>,
        usage: BufferUsage,
    ) -> Result<Subbuffer<[T]>> {
        let staging_buffer = {
            let _span = span!("build staging buffer");
            Buffer::from_iter(
                self.clone_allocator(),
                BufferCreateInfo {
                    usage: BufferUsage::TRANSFER_SRC,
                    ..Default::default()
                },
                AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_HOST
                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                    ..Default::default()
                },
                data,
            )?
        };
        let target_buffer = {
            let _span = span!("build target buffer");
            Buffer::new_slice(
                self.clone_allocator(),
                BufferCreateInfo {
                    usage: BufferUsage::TRANSFER_DST | usage,
                    ..Default::default()
                },
                AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
                staging_buffer.len(),
            )?
        };

        let transfer_queue = self.clone_transfer_queue();
        let mut command_buffer = AutoCommandBufferBuilder::primary(
            self.command_buffer_allocator(),
            transfer_queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )?;
        command_buffer.copy_buffer(CopyBufferInfo::buffers(
            staging_buffer,
            target_buffer.clone(),
        ))?;
        let fut = {
            let _span = span!("build target buffer future");
            command_buffer.build()?.execute(transfer_queue)?
        };
        {
            let _span = span!("flush target buffer future");
            fut.flush()?
        }

        Ok(target_buffer)
    }

    pub(crate) fn start_transfer_buffer(&self) -> Result<TransferBuffer> {
        let transfer_queue = self.clone_transfer_queue();

        Ok(TransferBuffer {
            builder: AutoCommandBufferBuilder::primary(
                self.command_buffer_allocator(),
                transfer_queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )?,
            cleanups: vec![],
        })
    }

    pub(crate) fn finish_transfer_buffer(&self, mut buf: TransferBuffer) -> Result<()> {
        let fut = {
            let _span = span!("build target buffer future");
            buf.builder.build()?.execute(self.transfer_queue.clone())?
        };
        {
            let _span = span!("flush target buffer future");
            fut.then_signal_fence_and_flush()?.wait(None)?;
        }
        {
            let _span = span!("transfer buffer cleanups");
            for cleanup in buf.cleanups.drain(..) {
                cleanup();
            }
        }

        Ok(())
    }

    #[must_use = "This function allocates a new buffer and returns it; dropping it is wasted work without benefit."]
    pub(crate) fn iter_to_device_via_staging_with_reclaim<T: BufferContents>(
        &self,
        data: impl ExactSizeIterator<Item = T>,
        reclaim_type: ReclaimType,
        reclaim: Arc<BufferReclaim<T>>,
        size_class: DeviceSize,
        command_buffer: &mut TransferBuffer,
    ) -> Result<ReclaimableBuffer<T>> {
        let data_len = data.len();
        ensure!(data_len <= size_class as usize);
        let mut staging_buffer = {
            let _span = span!("build staging buffer");
            let buf =
                reclaim.take_or_create_slice(&self, ReclaimType::CpuTransferSrc, size_class)?;
            let mut guard = buf.buffer.write()?;
            for (src, dst) in data.zip(guard.iter_mut()) {
                *dst = src;
            }
            drop(guard);
            buf
        };
        staging_buffer.valid_len = data_len as DeviceSize;

        let mut target_buffer = {
            let _span = span!("build target buffer");
            reclaim.take_or_create_slice(&self, reclaim_type, size_class)?
        };
        target_buffer.valid_len = data_len as DeviceSize;

        command_buffer.builder.copy_buffer(CopyBufferInfo::buffers(
            staging_buffer.buffer.clone(),
            target_buffer.buffer.clone(),
        ))?;
        command_buffer.cleanups.push(Box::new(move || {
            reclaim.give_buffer(staging_buffer, None, Duration::from_secs(5));
        }));
        Ok(target_buffer)
    }

    #[must_use = "This function allocates a new buffer and returns it; dropping it is wasted work without benefit."]
    pub(crate) fn send_to_device_via_staging_with_reclaim<T: BufferContents>(
        &self,
        src: ReclaimableBuffer<T>,
        reclaim_type: ReclaimType,
        reclaim: Arc<BufferReclaim<T>>,
        size_class: DeviceSize,
        command_buffer: &mut TransferBuffer,
    ) -> Result<ReclaimableBuffer<T>> {
        let data_len = src.buffer.len();
        ensure!(data_len <= size_class);
        let mut target_buffer = {
            let _span = span!("build target buffer");
            reclaim.take_or_create_slice(&self, reclaim_type, size_class)?
        };
        target_buffer.valid_len = data_len as DeviceSize;

        command_buffer.builder.copy_buffer(CopyBufferInfo::buffers(
            src.buffer.clone(),
            target_buffer.buffer.clone(),
        ))?;
        command_buffer.cleanups.push(Box::new(move || {
            reclaim.give_buffer(src, None, Duration::from_secs(5));
        }));
        Ok(target_buffer)
    }

    /// Constructs a render config suitable for render-to-texture only
    pub(crate) fn non_swapchain_config(&self) -> LiveRenderConfig {
        LiveRenderConfig {
            supersampling: Supersampling::None,
            hdr: false,
            raytracing: false,
            hybrid_rt: false,
            render_distance: 1,
            raytracer_debug: false,
            raytracing_specular_downsampling: 1,
            blur_steps: 0,
            bloom_strength: 0.0,
            lens_flare_strength: 0.0,
            formats: SelectedFormats {
                swapchain: Format::R8G8B8A8_SRGB,
                color: Format::R8G8B8A8_SRGB,
                depth_stencil: self.depth_stencil_format,
            },
            approx_gaussian_blit: false,
            clamp_global_brightness_to_zero_debug: false,
        }
    }

    pub fn cgv_reclaimer(&self) -> &Arc<BufferReclaim<CubeGeometryVertex>> {
        &self.cgv_reclaimer
    }

    pub fn txv_reclaimer(&self) -> &Arc<BufferReclaim<TextVertex>> {
        &self.txv_reclaimer
    }

    pub fn u32_reclaimer(&self) -> &Arc<BufferReclaim<u32>> {
        &self.u32_reclaimer
    }

    pub fn vk_reclaimer_stats(&self) -> String {
        let cpu_cgv = self.cgv_reclaimer().total_bytes_cpu();
        let gpu_cgv = self.cgv_reclaimer().total_bytes_gpu();
        let cpu_txv = self.txv_reclaimer().total_bytes_cpu();
        let gpu_txv = self.txv_reclaimer().total_bytes_gpu();
        let cpu_u32 = self.u32_reclaimer().total_bytes_cpu();
        let gpu_u32 = self.u32_reclaimer().total_bytes_gpu();
        format!(
            "Outstanding in reclaimers: CGV: CPU: {:.2} MB, GPU: {:.2} MB | TXV: CPU: {:.2} MB, GPU: {:.2} MB | U32: CPU: {:.2} MB, GPU: {:.2} MB",
            cpu_cgv as f64 / 1e6,
            gpu_cgv as f64 / 1e6,
            cpu_txv as f64 / 1e6,
            gpu_txv as f64 / 1e6,
            cpu_u32 as f64 / 1e6,
            gpu_u32 as f64 / 1e6
        )
    }
}

pub(crate) struct TransferBuffer {
    builder: AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    cleanups: Vec<Box<dyn FnOnce()>>,
}

pub(crate) struct RenderPassHolder {
    vk_device: Arc<Device>,
    passes: Mutex<FxHashMap<RenderPassId, Arc<RenderPass>>>,
    config: LiveRenderConfig,
}

impl RenderPassHolder {
    pub(crate) fn get_by_framebuffer_id<const M: usize, const N: usize>(
        &self,
        framebuffer_id: FramebufferAndLoadOpId<M, N>,
    ) -> Result<Arc<RenderPass>> {
        let renderpass_id = RenderPassId {
            color_attachments: framebuffer_id
                .color_attachments
                .iter()
                .map(|(image, op)| (image.image_format(&self.config.formats), *op))
                .collect(),
            depth_stencil_attachment: framebuffer_id
                .depth_stencil_attachment
                .iter()
                .map(|(image, op)| (image.image_format(&self.config.formats), *op))
                .next(),
            input_attachments: framebuffer_id
                .input_attachments
                .iter()
                .map(|(image, op)| (image.image_format(&self.config.formats), *op))
                .collect(),
        };
        self.get(renderpass_id)
    }
}

impl RenderPassHolder {
    fn new(vk_device: Arc<Device>, config: LiveRenderConfig) -> Self {
        Self {
            vk_device,
            config,
            passes: Mutex::new(FxHashMap::default()),
        }
    }
    fn get(&self, id: RenderPassId) -> Result<Arc<RenderPass>> {
        match self.passes.lock().entry(id) {
            Entry::Occupied(entry) => Ok(entry.get().clone()),
            Entry::Vacant(entry) => Ok(entry
                .insert(Self::build_render_pass(id, &self.vk_device)?)
                .clone()),
        }
    }

    fn build_render_pass(id: RenderPassId, vk_device: &Arc<Device>) -> Result<Arc<RenderPass>> {
        log::debug!("Building render pass: {}", id);
        let mut attachments = vec![];
        let mut subpass = SubpassDescription {
            input_attachments: vec![],
            color_attachments: vec![],
            depth_stencil_attachment: None,
            ..Default::default()
        };

        for (format, op) in id.color_attachments {
            let idx = attachments.len();
            attachments.push(AttachmentDescription {
                format,
                load_op: op.to_vulkano(),
                store_op: AttachmentStoreOp::Store,
                initial_layout: ImageLayout::ColorAttachmentOptimal,
                final_layout: ImageLayout::ColorAttachmentOptimal,
                ..Default::default()
            });
            subpass.color_attachments.push(Some(AttachmentReference {
                attachment: idx as u32,
                layout: ImageLayout::ColorAttachmentOptimal,
                ..Default::default()
            }));
        }
        if let Some((format, op)) = id.depth_stencil_attachment {
            let idx = attachments.len();
            attachments.push(AttachmentDescription {
                format,
                load_op: op.to_vulkano(),
                store_op: AttachmentStoreOp::Store,
                initial_layout: ImageLayout::DepthStencilAttachmentOptimal,
                final_layout: ImageLayout::DepthStencilAttachmentOptimal,
                ..Default::default()
            });
            subpass.depth_stencil_attachment = Some(AttachmentReference {
                attachment: idx as u32,
                layout: ImageLayout::DepthStencilAttachmentOptimal,
                ..Default::default()
            });
        }

        for (format, op) in id.input_attachments {
            let idx = attachments.len();
            attachments.push(AttachmentDescription {
                format,
                load_op: op.to_vulkano(),
                store_op: AttachmentStoreOp::Store,
                initial_layout: ImageLayout::ShaderReadOnlyOptimal,
                final_layout: ImageLayout::ShaderReadOnlyOptimal,
                ..Default::default()
            });
            subpass.input_attachments.push(Some(AttachmentReference {
                attachment: idx as u32,
                layout: ImageLayout::ShaderReadOnlyOptimal,
                ..Default::default()
            }));
        }

        let info = RenderPassCreateInfo {
            attachments,
            subpasses: vec![subpass],
            ..Default::default()
        };

        RenderPass::new(vk_device.clone(), info)
            .with_context(|| format!("Failed to build renderpass for {id}"))
    }
}

impl Debug for RenderPassHolder {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderPassHolder")
            .field(
                "passes",
                &self
                    .passes
                    .lock()
                    .keys()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>(),
            )
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// The window and swapchain that a [VulkanWindow] presents to. Absent when rendering headlessly.
struct Presentation {
    swapchain: Arc<Swapchain>,
    window: Arc<Window>,
}

/// A device plus the set of render targets that frames are drawn into.
///
/// Normally, the render targets are swapchain images and the frame is presented to a window.
/// When created via [VulkanWindow::create_headless], the render targets are plain offscreen
/// images (one per "swapchain" slot) that can be read back to the CPU, and there is no window.
pub(crate) struct VulkanWindow {
    vk_ctx: Arc<VulkanContext>,
    renderpasses: RenderPassHolder,
    presentation: Option<Presentation>,
    // Swapchain images when windowed, offscreen images when headless
    swapchain_images: Vec<Arc<Image>>,
    framebuffers: Vec<FramebufferHolder>,
    viewport: Viewport,
    want_recreate: AtomicBool,
}

impl Deref for VulkanWindow {
    type Target = VulkanContext;
    fn deref(&self) -> &Self::Target {
        &self.vk_ctx
    }
}

/// Intermediate state while bringing up a device, before the presentation target (and hence the
/// final color format) is known.
struct DeviceSetup {
    physical_device: Arc<PhysicalDevice>,
    vk_device: Arc<Device>,
    graphics_queue: Arc<Queue>,
    transfer_queue: Arc<Queue>,
    all_gpus: Vec<String>,
    raytracing_supported: bool,
}

impl DeviceSetup {
    fn new(
        instance: &Arc<vulkano::instance::Instance>,
        surface: Option<&Arc<Surface>>,
        settings: &Arc<ArcSwap<GameSettings>>,
    ) -> Result<DeviceSetup> {
        let mandatory_extensions = DeviceExtensions {
            khr_swapchain: surface.is_some(),
            khr_storage_buffer_storage_class: true,
            ..DeviceExtensions::empty()
        };
        // For now, no features are mandatory
        let mandatory_features = DeviceFeatures::empty();

        let all_gpus = instance
            .enumerate_physical_devices()?
            .map(|x| x.properties().device_name.clone())
            .collect::<Vec<String>>();

        let (physical_device, graphics_family_index, transfer_family_index) =
            select_physical_device(
                instance,
                surface,
                &mandatory_extensions,
                &mandatory_features,
                &settings.load().render.preferred_gpu,
            )?;

        let queue_create_infos = if graphics_family_index == transfer_family_index {
            vec![QueueCreateInfo {
                queue_family_index: graphics_family_index,
                ..Default::default()
            }]
        } else {
            vec![
                QueueCreateInfo {
                    queue_family_index: graphics_family_index,
                    ..Default::default()
                },
                QueueCreateInfo {
                    queue_family_index: transfer_family_index,
                    ..Default::default()
                },
            ]
        };

        let mut enabled_extensions = mandatory_extensions;
        let mut enabled_features = mandatory_features;
        if physical_device
            .supported_extensions()
            .khr_portability_subset
        {
            enabled_extensions.khr_portability_subset = true;
            // These features aren't mandatory, but are detected by other code at runtime based on
            // what the device _supports_ - even if the check is gated by device support, we must
            // still ensure that the feature is _enabled_
            let desired_portability_features = DeviceFeatures {
                image_view_format_swizzle: true,
                ..Default::default()
            };
            let detected_portability_features = physical_device
                .supported_features()
                .intersection(&desired_portability_features);
            log::info!(
                "Detected the following desired portability features: {:?}",
                detected_portability_features
            );
            enabled_features |= detected_portability_features;
        }
        let mut raytracing_supported = false;
        if physical_device
            .supported_features()
            .contains(&RAYTRACING_REQUIRED_FEATURES)
            && physical_device
                .supported_extensions()
                .contains(&RAYTRACING_REQUIRED_EXTENSIONS)
        {
            enabled_extensions |= RAYTRACING_REQUIRED_EXTENSIONS;
            enabled_features |= RAYTRACING_REQUIRED_FEATURES;
            raytracing_supported = true;
        }

        let (vk_device, mut queues) = Device::new(
            physical_device.clone(),
            DeviceCreateInfo {
                queue_create_infos,
                enabled_extensions,
                enabled_features,
                ..Default::default()
            },
        )?;

        let graphics_queue;
        let transfer_queue;
        if graphics_family_index == transfer_family_index {
            graphics_queue = queues.next().with_context(|| "expected a graphics queue")?;
            transfer_queue = graphics_queue.clone();
        } else {
            graphics_queue = queues.next().with_context(|| "expected a graphics queue")?;
            transfer_queue = queues.next().with_context(|| "expected a transfer queue")?;
        }
        Ok(DeviceSetup {
            physical_device,
            vk_device,
            graphics_queue,
            transfer_queue,
            all_gpus,
            raytracing_supported,
        })
    }

    /// Builds allocators and finishes the context, once the final color format and number of
    /// render targets are known.
    fn into_context(
        self,
        swapchain_format: Format,
        swapchain_len: usize,
    ) -> Result<Arc<VulkanContext>> {
        let DeviceSetup {
            physical_device,
            vk_device,
            graphics_queue,
            transfer_queue,
            all_gpus,
            raytracing_supported,
        } = self;
        let depth_stencil_format = find_best_depth_format(&physical_device)?;

        // Copied from vulkano source - they implement it only for the freelist allocator, but we
        // need it for the buddy allocator
        let MemoryProperties {
            memory_types,
            memory_heaps,
            ..
        } = vk_device.physical_device().memory_properties();

        let mut block_sizes = vec![0; memory_types.len()];
        let mut memory_type_bits = u32::MAX;

        for (index, memory_type) in memory_types.iter().enumerate() {
            const LARGE_HEAP_THRESHOLD: DeviceSize = 1024 * 1024 * 1024;

            let heap_size = memory_heaps[memory_type.heap_index as usize].size;

            block_sizes[index] = if heap_size >= LARGE_HEAP_THRESHOLD {
                256 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };

            if memory_type.property_flags.intersects(
                MemoryPropertyFlags::LAZILY_ALLOCATED
                    | MemoryPropertyFlags::PROTECTED
                    | MemoryPropertyFlags::DEVICE_COHERENT
                    | MemoryPropertyFlags::RDMA_CAPABLE,
            ) {
                // VUID-VkMemoryAllocateInfo-memoryTypeIndex-01872
                // VUID-vkAllocateMemory-deviceCoherentMemory-02790
                // Lazily allocated memory would just cause problems for suballocation in general.
                memory_type_bits &= !(1 << index);
            }
        }

        let allocator_params = GenericMemoryAllocatorCreateInfo {
            block_sizes: &block_sizes,
            memory_type_bits,
            ..Default::default()
        };

        let memory_allocator = Arc::new(GenericMemoryAllocator::new(
            vk_device.clone(),
            allocator_params,
        ));
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            vk_device.clone(),
            StandardCommandBufferAllocatorCreateInfo {
                // TODO: where did these numbers come from, and do they align with our buffer pool needs?
                primary_buffer_count: 256,
                secondary_buffer_count: 64,
                ..Default::default()
            },
        ));
        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            vk_device.clone(),
            Default::default(),
        ));

        Ok(Arc::new(VulkanContext {
            vk_device,
            graphics_queue,
            transfer_queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            swapchain_format,
            depth_stencil_format,
            all_gpus,
            swapchain_len,
            max_draw_indexed_index_value: physical_device.properties().max_draw_indexed_index_value,
            u32_reclaimer: Arc::new(BufferReclaim::new()),
            cgv_reclaimer: Arc::new(BufferReclaim::new()),
            txv_reclaimer: Arc::new(BufferReclaim::new()),
            raytracing_supported,
        }))
    }
}

/// The color format used for the final render target when rendering headlessly.
pub(crate) const HEADLESS_TARGET_FORMAT: Format = Format::R8G8B8A8_SRGB;

impl VulkanWindow {
    pub(crate) fn request_recreate(&self) {
        self.want_recreate
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn context(&self) -> &VulkanContext {
        &self.vk_ctx
    }

    pub fn clone_context(&self) -> Arc<VulkanContext> {
        self.vk_ctx.clone()
    }

    pub(crate) fn renderpasses(&self) -> &RenderPassHolder {
        &self.renderpasses
    }

    fn presentation(&self) -> &Presentation {
        self.presentation
            .as_ref()
            .expect("Window/swapchain requested from a headless VulkanWindow")
    }

    /// The window being rendered to.
    ///
    /// Panics if this is a headless context; only the windowed game loop should call this.
    pub(crate) fn window(&self) -> &Arc<Window> {
        &self.presentation().window
    }

    pub(crate) fn is_headless(&self) -> bool {
        self.presentation.is_none()
    }

    pub(crate) fn create(
        event_loop: &ActiveEventLoop,
        settings: &Arc<ArcSwap<GameSettings>>,
    ) -> Result<VulkanWindow> {
        let instance = make_instance(Surface::required_extensions(event_loop)?)?;

        let attrs = Window::default_attributes()
            .with_title("Perovskite Game Client")
            .with_min_inner_size(Size::Physical((1200, 800).into()));
        let window = Arc::new(event_loop.create_window(attrs)?);
        let surface = Surface::from_window(instance.clone(), window.clone())?;

        let viewport = Viewport {
            offset: [0.0, 0.0],
            extent: window.inner_size().into(),
            depth_range: 0.0..=1.0,
        };

        let device_setup = DeviceSetup::new(&instance, Some(&surface), settings)?;

        let (swapchain, swapchain_images, swapchain_color_format) = {
            let physical_device = &device_setup.physical_device;
            let caps = physical_device
                .surface_capabilities(&surface, Default::default())
                .expect("failed to get surface capabilities");

            let composite_alpha = caps
                .supported_composite_alpha
                .into_iter()
                .next()
                .context("No supported composite alpha")?;
            let formats = physical_device.surface_formats(&surface, Default::default())?;
            log::info!("Surface available color formats: {formats:?}");
            let (image_format, color_space) = best_swapchain_format(formats)?;
            log::info!("Will render to {image_format:?}, {color_space:?}");
            let mut image_count = caps.min_image_count;
            if let Some(max_image_count) = caps.max_image_count {
                if max_image_count >= 3 {
                    image_count = caps.min_image_count.max(3);
                }
            }

            let (swapchain, images) = Swapchain::new(
                device_setup.vk_device.clone(),
                surface,
                SwapchainCreateInfo {
                    min_image_count: image_count,
                    image_format,
                    image_extent: window.inner_size().into(),
                    image_usage: ImageId::SwapchainColor.usage(),
                    composite_alpha,
                    image_color_space: color_space,
                    ..Default::default()
                },
            )?;
            (swapchain, images, image_format)
        };
        let vk_ctx = device_setup.into_context(swapchain_color_format, swapchain_images.len())?;

        Self::finish(
            vk_ctx,
            settings,
            Some(Presentation { swapchain, window }),
            swapchain_images,
            viewport,
        )
    }

    /// Creates a context that renders into a single offscreen image of the given size, with no
    /// window, surface, or swapchain. Suitable for software rasterizers (e.g. lavapipe) on
    /// machines without a display.
    ///
    /// The final frame (equivalent to what would have been presented) can be read back with
    /// [VulkanWindow::read_back_target].
    pub(crate) fn create_headless(
        settings: &Arc<ArcSwap<GameSettings>>,
        width: u32,
        height: u32,
    ) -> Result<VulkanWindow> {
        ensure!(width > 0 && height > 0, "Headless target must be non-empty");
        let instance = make_instance(vulkano::instance::InstanceExtensions::empty())?;
        let device_setup = DeviceSetup::new(&instance, None, settings)?;
        let vk_ctx = device_setup.into_context(HEADLESS_TARGET_FORMAT, 1)?;

        let target = Image::new(
            vk_ctx.clone_allocator(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: HEADLESS_TARGET_FORMAT,
                extent: [width, height, 1],
                usage: ImageId::SwapchainColor.usage() | ImageUsage::TRANSFER_SRC,
                initial_layout: ImageLayout::Undefined,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
        )?;
        let viewport = Viewport {
            offset: [0.0, 0.0],
            extent: [width as f32, height as f32],
            depth_range: 0.0..=1.0,
        };
        Self::finish(vk_ctx, settings, None, vec![target], viewport)
    }

    fn finish(
        vk_ctx: Arc<VulkanContext>,
        settings: &Arc<ArcSwap<GameSettings>>,
        presentation: Option<Presentation>,
        swapchain_images: Vec<Arc<Image>>,
        viewport: Viewport,
    ) -> Result<VulkanWindow> {
        let render_config = settings.load().render.build_global_config(&vk_ctx);

        let renderpasses = RenderPassHolder::new(vk_ctx.vk_device.clone(), render_config);

        let framebuffers =
            FramebufferHolder::make_framebuffers(&swapchain_images, vk_ctx.clone(), render_config)?;
        Ok(VulkanWindow {
            vk_ctx,
            renderpasses,
            presentation,
            swapchain_images,
            framebuffers,
            viewport,
            want_recreate: AtomicBool::new(false),
        })
    }

    /// Copies the given render target (i.e. what would have been presented) into a tightly packed
    /// RGBA8 (sRGB) buffer. Only valid for headless contexts. Waits for the GPU to finish.
    pub(crate) fn read_back_target(&self, image_i: usize) -> Result<::image::RgbaImage> {
        ensure!(
            self.is_headless(),
            "read_back_target is only supported for headless contexts"
        );
        let target = self
            .swapchain_images
            .get(image_i)
            .context("Render target index out of range")?
            .clone();
        let [width, height, _] = target.extent();
        let readback = Buffer::new_slice::<u8>(
            self.clone_allocator(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            (width as DeviceSize) * (height as DeviceSize) * 4,
        )?;
        let mut builder = self.start_command_buffer()?;
        builder.copy_image_to_buffer(CopyImageToBufferInfo::image_buffer(
            target,
            readback.clone(),
        ))?;
        builder
            .build()?
            .execute(self.graphics_queue.clone())?
            .then_signal_fence_and_flush()?
            .wait(None)?;
        let data = readback.read()?.to_vec();
        ::image::RgbaImage::from_raw(width, height, data)
            .context("Readback buffer had an unexpected size")
    }

    fn recreate_swapchain(
        &mut self,
        size: PhysicalSize<u32>,
        config: LiveRenderConfig,
    ) -> Result<()> {
        let size = PhysicalSize::new(size.width.max(1), size.height.max(1));
        let swapchain = &self.presentation().swapchain;
        let (new_swapchain, new_images) = match swapchain.recreate(SwapchainCreateInfo {
            image_extent: size.into(),
            ..swapchain.create_info()
        }) {
            Ok(r) => r,
            Err(Validated::Error(e)) => {
                warn!("Ignoring swapchain creation error: {e}");
                return Ok(());
            }
            Err(Validated::ValidationError(e)) => return Err(anyhow::Error::from(e)),
        };

        self.presentation
            .as_mut()
            .expect("checked by presentation() above")
            .swapchain = new_swapchain;
        self.swapchain_images = new_images.clone();
        self.renderpasses.config = config;
        self.framebuffers =
            FramebufferHolder::make_framebuffers(&new_images, self.vk_ctx.clone(), config)?;
        Ok(())
    }

    pub(crate) fn window_size(&self) -> (u32, u32) {
        let dims = self.viewport.extent;
        (dims[0] as u32, dims[1] as u32)
    }

    /// The swapchain being presented to.
    ///
    /// Panics if this is a headless context; only the windowed game loop should call this.
    pub(crate) fn swapchain(&self) -> &Arc<Swapchain> {
        &self.presentation().swapchain
    }

    pub(crate) fn ui_renderpass(&self) -> Result<Arc<RenderPass>> {
        self.renderpasses
            .get_by_framebuffer_id(FramebufferAndLoadOpId {
                color_attachments: [(ImageId::SwapchainColor, LoadOp::Load)],
                depth_stencil_attachment: None,
                input_attachments: [],
            })
    }

    pub(crate) fn gpu_debug(&self) -> String {
        let mut result = String::new();
        result += &format!("=== Device ===\n {:?}", &self.vk_device);
        result += &format!(
            "\n\n=== PhysicalDevice ===\n {:?}",
            &self.vk_device.physical_device()
        );

        result += &format!(
            "\n\n=== Misc VkContext ===\n Graphics QFI: {}, Transfer QFI: {}\nFormats: swapchain {:?} (len {}), depth/stencil {:?}\nmax indexed draw: {}, rt supported: {}\n",
            self.graphics_queue.queue_family_index(),
            self.transfer_queue.queue_family_index(),
            self.swapchain_format,
            self.swapchain_len,
            self.depth_stencil_format,
            self.max_draw_indexed_index_value,
            self.raytracing_supported
        );
        result += &format!("\n\n=== Renderpasses ===\n {:#?}", &self.renderpasses);
        result += &format!("\n\n=== Framebuffers ===\n {:#?}", &self.framebuffers);
        result
    }
}

pub(crate) const CLEARING_RASTER_FRAMEBUFFER: FramebufferAndLoadOpId<1, 0> =
    FramebufferAndLoadOpId {
        color_attachments: [(ImageId::MainColor, LoadOp::DontCare)],
        depth_stencil_attachment: Some((ImageId::MainDepthStencil, LoadOp::Clear)),
        input_attachments: [],
    };

pub(crate) const CLEAR_RASTER_DEPTH_ONLY: FramebufferAndLoadOpId<1, 0> = FramebufferAndLoadOpId {
    color_attachments: [(ImageId::MainColor, LoadOp::Load)],
    depth_stencil_attachment: Some((ImageId::MainDepthStencil, LoadOp::Clear)),
    input_attachments: [],
};

fn find_best_depth_format(physical_device: &PhysicalDevice) -> Result<Format> {
    const FORMATS_TO_TRY: [Format; 2] = [Format::D24_UNORM_S8_UINT, Format::D32_SFLOAT_S8_UINT];
    for format in FORMATS_TO_TRY {
        if physical_device
            .format_properties(format)?
            .optimal_tiling_features
            .contains(FormatFeatures::DEPTH_STENCIL_ATTACHMENT)
        {
            log::info!("Depth format found: {format:?}");
            return Ok(format);
        }
    }
    bail!("No depth format found");
}

fn best_swapchain_format(formats: Vec<(Format, ColorSpace)>) -> Result<(Format, ColorSpace)> {
    formats
        .iter()
        .find(|(format, space)| {
            *space == ColorSpace::SrgbNonLinear
                && format.numeric_format_color() == Some(NumericFormat::SRGB)
        })
        .copied()
        .with_context(|| "Could not find an image format")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SelectedFormats {
    pub(crate) swapchain: Format,
    pub(crate) color: Format,
    pub(crate) depth_stencil: Format,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, enum_map::Enum)]
pub(crate) enum ImageId {
    MainColor,
    MainDepthStencil,
    MainDepthStencilDepthOnly,
    /// A special depth buffer to allow glass to have separate depth/overdraw control for its
    /// emission pass: Transparent-but-shiny fragments are discarded in color and don't write to the
    /// main depth buffer; on the second pass they do write to this depth buffer while emitting
    /// reflection information into the deferred reflection buffer
    TransparentWithSpecularDepth,
    MainColorResolved,
    SwapchainColor,
    RtSpecRawColor,
    RtSpecStencil,
    RtSpecStrength,
    RtSpecRayDir,
    RtSpecRayDirDownsampled,
    Blur(u8),
    BlitPath(u8),
}

impl ImageId {
    fn image_format(&self, f: &SelectedFormats) -> Format {
        match self {
            ImageId::MainColor | ImageId::MainColorResolved => f.color,
            ImageId::MainDepthStencil => f.depth_stencil,
            ImageId::MainDepthStencilDepthOnly => f.depth_stencil,
            ImageId::TransparentWithSpecularDepth => f.depth_stencil,
            ImageId::SwapchainColor => f.swapchain,
            ImageId::RtSpecRawColor => Format::R16G16B16A16_SFLOAT,
            ImageId::RtSpecStencil => f.depth_stencil,
            ImageId::RtSpecStrength => Format::R8G8B8A8_UNORM,
            ImageId::RtSpecRayDir => Format::R32G32B32A32_UINT,
            ImageId::RtSpecRayDirDownsampled => Format::R32G32B32A32_UINT,
            ImageId::Blur(_) => f.color,
            ImageId::BlitPath(_) => f.color,
        }
    }

    fn dimension(&self, base_x: u32, base_y: u32, config: LiveRenderConfig) -> (u32, u32) {
        let supersampling = config.supersampling.to_int();
        let base = (base_x, base_y);
        let upsampled = (base_x * supersampling, base_y * supersampling);
        let rt_deferred = (
            upsampled.0 / config.raytracing_specular_downsampling,
            upsampled.1 / config.raytracing_specular_downsampling,
        );

        match self {
            ImageId::MainColor => upsampled,
            ImageId::MainDepthStencil => upsampled,
            ImageId::MainDepthStencilDepthOnly => upsampled,
            ImageId::TransparentWithSpecularDepth => upsampled,
            ImageId::MainColorResolved => base,
            ImageId::SwapchainColor => base,
            ImageId::RtSpecRawColor => rt_deferred,
            ImageId::RtSpecStencil => rt_deferred,
            ImageId::RtSpecStrength => upsampled,
            ImageId::RtSpecRayDir => upsampled,
            ImageId::RtSpecRayDirDownsampled => rt_deferred,
            ImageId::Blur(n) => (base.0 >> n, base.1 >> n),
            ImageId::BlitPath(n) => (upsampled.0 >> (n + 1), upsampled.1 >> (n + 1)),
        }
    }

    fn abbreviation(&self) -> &'static str {
        match self {
            // I give up on trying to use a letter for each attachment
            // all the raytrace specular buffers get really annoying abbreviations
            // Have some CJK instead; worthwhile terminals should support them anyway
            ImageId::MainColor => "色",
            ImageId::MainDepthStencil => "深",
            ImageId::MainDepthStencilDepthOnly => "半",
            ImageId::TransparentWithSpecularDepth => "玻",
            ImageId::MainColorResolved => "小",
            ImageId::SwapchainColor => "面",
            ImageId::RtSpecRawColor => "光映",
            ImageId::RtSpecStencil => "光切",
            ImageId::RtSpecStrength => "光艶",
            ImageId::RtSpecRayDir => "光方",
            ImageId::RtSpecRayDirDownsampled => "光角",
            ImageId::Blur(0) => "暈原",
            ImageId::Blur(_) => "暈路",
            ImageId::BlitPath(_) => "縮路",
        }
    }

    fn usage(&self) -> ImageUsage {
        match self {
            ImageId::MainColor => {
                ImageUsage::COLOR_ATTACHMENT
                    | ImageUsage::TRANSFER_SRC
                    | ImageUsage::INPUT_ATTACHMENT
                    | ImageUsage::SAMPLED
            }
            ImageId::MainDepthStencil => {
                ImageUsage::DEPTH_STENCIL_ATTACHMENT
                    | ImageUsage::INPUT_ATTACHMENT
                    | ImageUsage::TRANSFER_SRC
            }
            ImageId::MainDepthStencilDepthOnly => {
                ImageUsage::DEPTH_STENCIL_ATTACHMENT
                    | ImageUsage::INPUT_ATTACHMENT
                    | ImageUsage::TRANSFER_SRC
            }
            ImageId::TransparentWithSpecularDepth => {
                ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::TRANSFER_DST
            }
            ImageId::MainColorResolved => {
                ImageUsage::COLOR_ATTACHMENT
                    | ImageUsage::TRANSFER_SRC
                    | ImageUsage::TRANSFER_DST
                    | ImageUsage::SAMPLED
            }
            ImageId::SwapchainColor => ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_DST,
            ImageId::RtSpecRawColor => ImageUsage::COLOR_ATTACHMENT | ImageUsage::STORAGE,
            ImageId::RtSpecStencil => ImageUsage::DEPTH_STENCIL_ATTACHMENT,
            ImageId::RtSpecStrength => ImageUsage::COLOR_ATTACHMENT | ImageUsage::STORAGE,
            ImageId::RtSpecRayDir => ImageUsage::COLOR_ATTACHMENT | ImageUsage::STORAGE,
            ImageId::RtSpecRayDirDownsampled => ImageUsage::COLOR_ATTACHMENT | ImageUsage::STORAGE,
            ImageId::Blur(0) => {
                ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST
            }
            ImageId::Blur(_) => ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED,
            ImageId::BlitPath(_) => ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED,
        }
    }

    pub(crate) fn clear_value(&self) -> ClearValue {
        const FLOAT: ClearValue = ClearValue::Float([0.0; 4]);
        const DEPTH_STENCIL: ClearValue = ClearValue::DepthStencil((1.0, 0));
        const DEPTH: ClearValue = ClearValue::Depth(1.0);
        const UINT: ClearValue = ClearValue::Uint([0; 4]);
        match self {
            ImageId::MainColor | ImageId::MainColorResolved => FLOAT,
            ImageId::MainDepthStencil => DEPTH_STENCIL,
            ImageId::MainDepthStencilDepthOnly => DEPTH,
            ImageId::TransparentWithSpecularDepth => DEPTH_STENCIL,
            ImageId::SwapchainColor => FLOAT,
            ImageId::RtSpecRawColor => FLOAT,
            ImageId::RtSpecStencil => DEPTH_STENCIL,
            ImageId::RtSpecStrength => FLOAT,
            ImageId::RtSpecRayDir => UINT,
            ImageId::RtSpecRayDirDownsampled => UINT,
            ImageId::Blur(_) => FLOAT,
            ImageId::BlitPath(_) => FLOAT,
        }
    }

    pub(crate) fn viewport_state(
        &self,
        viewport: &Viewport,
        config: LiveRenderConfig,
    ) -> ViewportState {
        let (x, y) = self.dimension(viewport.extent[0] as u32, viewport.extent[1] as u32, config);
        ViewportState {
            viewports: smallvec![Viewport {
                offset: [0.0, 0.0],
                depth_range: 0.0..=1.0,
                extent: [x as f32, y as f32],
            }],
            scissors: smallvec![Scissor {
                offset: [0, 0],
                extent: [x, y],
            }],
            ..Default::default()
        }
    }
}

impl Default for ImageId {
    fn default() -> Self {
        Self::MainColor
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FramebufferAndLoadOpId<const M: usize, const N: usize> {
    pub(crate) color_attachments: [(ImageId, LoadOp); M],
    pub(crate) depth_stencil_attachment: Option<(ImageId, LoadOp)>,
    pub(crate) input_attachments: [(ImageId, LoadOp); N],
}
impl<const M: usize, const N: usize> FramebufferAndLoadOpId<M, N> {
    fn framebuffer_id(&self) -> FramebufferId {
        FramebufferId {
            color_attachments: self.color_attachments.iter().map(|x| x.0).collect(),
            depth_stencil_attachment: self.depth_stencil_attachment.map(|x| x.0),
            input_attachments: self.input_attachments.iter().map(|x| x.0).collect(),
        }
    }
}
impl<const M: usize, const N: usize> Display for FramebufferAndLoadOpId<M, N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("Co:")?;
        for (attachment, op) in self.color_attachments.iter() {
            f.write_str(attachment.abbreviation())?;
            f.write_char(op.op_char())?
        }
        if let Some((attachment, op)) = &self.depth_stencil_attachment {
            f.write_str("/Dp:")?;
            f.write_str(attachment.abbreviation())?;
            f.write_char(op.op_char())?
        }
        f.write_str("/Rd:")?;
        for (attachment, op) in self.input_attachments.iter() {
            f.write_str(attachment.abbreviation())?;
            f.write_char(op.op_char())?
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct FramebufferId {
    color_attachments: tinyvec::ArrayVec<[ImageId; 8]>,
    depth_stencil_attachment: Option<ImageId>,
    input_attachments: tinyvec::ArrayVec<[ImageId; 8]>,
}
impl Display for FramebufferId {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("Co:")?;
        for attachment in self.color_attachments.iter() {
            f.write_str(attachment.abbreviation())?;
        }
        if let Some(attachment) = &self.depth_stencil_attachment {
            f.write_str("/Dp:")?;
            f.write_str(attachment.abbreviation())?;
        }
        f.write_str("/Rd:")?;
        for attachment in self.input_attachments.iter() {
            f.write_str(attachment.abbreviation())?;
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum LoadOp {
    Load,
    DontCare,
    Clear,
}
impl Default for LoadOp {
    fn default() -> Self {
        LoadOp::Load
    }
}
impl LoadOp {
    fn to_vulkano(&self) -> AttachmentLoadOp {
        match self {
            LoadOp::Load => AttachmentLoadOp::Load,
            LoadOp::Clear => AttachmentLoadOp::Clear,
            LoadOp::DontCare => AttachmentLoadOp::DontCare,
        }
    }

    fn op_char(self) -> char {
        match self {
            LoadOp::Load => ' ',
            LoadOp::Clear => '#',
            LoadOp::DontCare => '?',
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct RenderPassId {
    color_attachments: tinyvec::ArrayVec<[(Format, LoadOp); 8]>,
    depth_stencil_attachment: Option<(Format, LoadOp)>,
    input_attachments: tinyvec::ArrayVec<[(Format, LoadOp); 4]>,
}
impl Display for RenderPassId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn lookup(f: Format) -> &'static str {
            match f {
                Format::R8G8B8A8_UNORM => "U08",
                Format::A2R10G10B10_UNORM_PACK32 => "U10",
                Format::R16G16B16A16_SFLOAT => "F16",
                Format::R32G32B32A32_UINT => "I32",
                Format::D32_SFLOAT => "D32",
                Format::D32_SFLOAT_S8_UINT => "Z32",
                Format::D24_UNORM_S8_UINT => "D24",
                Format::X8_D24_UNORM_PACK32 => "Z24",
                Format::R8G8B8A8_SRGB => "s08",
                Format::B8G8R8A8_SRGB => "b08",
                _ => "???",
            }
        }

        f.write_str("Co:")?;
        for (format, op) in self.color_attachments.iter() {
            f.write_str(lookup(*format))?;
            f.write_char(op.op_char())?;
        }
        if let Some((format, op)) = &self.depth_stencil_attachment {
            f.write_str("/Dp:")?;
            f.write_str(lookup(*format))?;
            f.write_char(op.op_char())?;
        }
        f.write_str("/Rd:")?;
        for (format, op) in self.input_attachments.iter() {
            f.write_str(lookup(*format))?;
            f.write_char(op.op_char())?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, enum_map::Enum)]
pub(crate) enum SamplerId {
    Linear(ImageId),
    Nearest(ImageId),
}

pub(crate) struct FramebufferHolder {
    ctx: Arc<VulkanContext>,
    image_i: usize,
    base_extent: [u32; 3],
    config: LiveRenderConfig,
    image_views: Mutex<EnumMap<ImageId, Option<Arc<ImageView>>>>,
    samplers: Mutex<EnumMap<SamplerId, Option<Arc<Sampler>>>>,
    // All images to blit through
    blit_path: Vec<Arc<Image>>,
    framebuffers: Mutex<FxHashMap<FramebufferId, Arc<Framebuffer>>>,
}

impl FramebufferHolder {
    pub(crate) fn blit_supersampling_non_gaussian(
        &self,
        command_buf_builder: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    ) -> Result<()> {
        for i in 0..(self.blit_path.len() - 1) {
            command_buf_builder.blit_image(BlitImageInfo {
                filter: Filter::Linear,
                ..BlitImageInfo::images(self.blit_path[i].clone(), self.blit_path[i + 1].clone())
            })?;
        }
        Ok(())
    }

    pub(crate) fn blit_final(
        &self,
        command_buf_builder: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    ) -> Result<()> {
        command_buf_builder.blit_image(BlitImageInfo {
            filter: Filter::Nearest,
            ..BlitImageInfo::images(
                self.blit_path.last().unwrap().clone(),
                self.try_get_image(ImageId::SwapchainColor)?.image().clone(),
            )
        })?;
        Ok(())
    }

    pub(crate) fn make_framebuffers(
        images: &[Arc<Image>],
        ctx: Arc<VulkanContext>,
        config: LiveRenderConfig,
    ) -> Result<Vec<FramebufferHolder>> {
        images
            .iter()
            .enumerate()
            .map(|(image_i, swapchain_image)| -> anyhow::Result<_> {
                Self::new(ctx.clone(), config, image_i, swapchain_image)
            })
            .collect::<Result<Vec<_>>>()
    }

    /// Returns a framebuffer for the given ID, as well as a renderpass with all color and depth
    /// attachments set to the specified load op. For custom combinations of load ops, the caller
    /// must retrieve their own renderpass from the renderpass holder with a manually specified key.
    pub(crate) fn get_framebuffer<const M: usize, const N: usize>(
        &self,
        framebuffer_id: FramebufferAndLoadOpId<M, N>,
        renderpasses: &RenderPassHolder,
    ) -> Result<(Arc<Framebuffer>, Arc<RenderPass>)> {
        let renderpass = renderpasses.get_by_framebuffer_id(framebuffer_id)?;
        let framebuffer = match self
            .framebuffers
            .lock()
            .entry(framebuffer_id.framebuffer_id())
        {
            Entry::Occupied(entry) => Ok::<Arc<Framebuffer>, anyhow::Error>(entry.get().clone()),
            Entry::Vacant(entry) => Ok(entry
                .insert(
                    self.build_framebuffer(framebuffer_id.framebuffer_id(), renderpass.clone())?,
                )
                .clone()),
        }?;
        Ok((framebuffer, renderpass))
    }

    fn build_framebuffer(
        &self,
        framebuffer_id: FramebufferId,
        renderpass: Arc<RenderPass>,
    ) -> Result<Arc<Framebuffer>> {
        log::debug!("Building framebuffer {}", framebuffer_id);
        let mut attachments = vec![];
        for id in framebuffer_id.color_attachments {
            attachments.push(self.get_image(id)?);
        }
        if let Some(id) = framebuffer_id.depth_stencil_attachment {
            attachments.push(self.get_image(id)?);
        }
        for id in framebuffer_id.input_attachments {
            attachments.push(self.get_image(id)?);
        }

        Ok(Framebuffer::new(
            renderpass,
            FramebufferCreateInfo {
                attachments,
                ..Default::default()
            },
        )
        .with_context(|| format!("building framebuffer {}", framebuffer_id))?)
    }

    fn get_image(&self, id: ImageId) -> Result<Arc<ImageView>> {
        let mut guard = self.image_views.lock();
        let entry = &mut guard[id];
        if let Some(entry) = entry {
            Ok(entry.clone())
        } else {
            let image = Self::make_image_and_view(&self.ctx, self.base_extent, id, self.config)?;
            *entry = Some(image.clone());
            Ok(image)
        }
    }

    fn try_get_image(&self, id: ImageId) -> Result<Arc<ImageView>> {
        let guard = self.image_views.lock();
        if let Some(x) = guard[id].clone() {
            Ok(x)
        } else {
            bail!("image_view doesn't exist for {id:?}");
        }
    }

    fn new(
        ctx: Arc<VulkanContext>,
        config: LiveRenderConfig,
        image_i: usize,
        swapchain_image: &Arc<Image>,
    ) -> Result<FramebufferHolder> {
        let mut views = EnumMap::default();
        let swapchain_view = ImageView::new_default(swapchain_image.clone())?;
        let base_extent = swapchain_image.extent();
        let depth_stencil_view =
            Self::make_image_and_view(&ctx, base_extent, ImageId::MainDepthStencil, config)?;

        let depth_only_create_info = ImageViewCreateInfo {
            subresource_range: ImageSubresourceRange {
                aspects: ImageAspects::DEPTH,
                ..depth_stencil_view.image().subresource_range()
            },
            ..ImageViewCreateInfo::from_image(depth_stencil_view.image())
        };
        let depth_only_view =
            ImageView::new(depth_stencil_view.image().clone(), depth_only_create_info)?;
        views[ImageId::MainDepthStencil] = Some(depth_stencil_view);
        views[ImageId::MainDepthStencilDepthOnly] = Some(depth_only_view);
        views[ImageId::SwapchainColor] = Some(swapchain_view);
        let main_color = Self::make_image_and_view(&ctx, base_extent, ImageId::MainColor, config)?;
        views[ImageId::MainColor] = Some(main_color.clone());

        let mut blit_path = vec![];
        blit_path.push(main_color.image().clone());

        let mut multiplier = config.supersampling.to_int() / 2;
        for i in 0..config.supersampling.blit_steps() {
            log::debug!("Creating blit path image {i}, {multiplier}x samples");
            let mut usage = ImageUsage::TRANSFER_SRC
                | ImageUsage::TRANSFER_DST
                | ImageUsage::SAMPLED
                | ImageUsage::COLOR_ATTACHMENT;
            if i == config.supersampling.blit_steps() - 1 {
                usage |= ImageUsage::COLOR_ATTACHMENT
                    | ImageUsage::INPUT_ATTACHMENT
                    | ImageUsage::SAMPLED;
            }
            let buffer = Image::new(
                ctx.clone_allocator(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: config.formats.color,
                    extent: [base_extent[0] * multiplier, base_extent[1] * multiplier, 1],
                    usage,
                    initial_layout: ImageLayout::Undefined,
                    ..Default::default()
                },
                AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                    ..Default::default()
                },
            )?;
            blit_path.push(buffer.clone());
            multiplier /= 2;
            views[ImageId::BlitPath(i as u8)] = Some(ImageView::new_default(buffer)?);
        }
        views[ImageId::MainColorResolved] = Some(ImageView::new_default(
            blit_path
                .last()
                .context("Blit path was empty; this should never happen")?
                .clone(),
        )?);

        Ok(FramebufferHolder {
            image_i,
            config,
            base_extent,
            ctx,
            image_views: Mutex::new(views),
            framebuffers: Mutex::new(FxHashMap::default()),
            samplers: Mutex::new(EnumMap::default()),
            blit_path,
        })
    }

    fn make_image_and_view(
        ctx: &VulkanContext,
        base_extent: [u32; 3],
        image_type: ImageId,
        config: LiveRenderConfig,
    ) -> Result<Arc<ImageView>> {
        let format = image_type.image_format(&config.formats);
        let usage = image_type.usage();
        let extent = image_type.dimension(base_extent[0], base_extent[1], config);
        let extent = [extent.0, extent.1, 1];
        let image = Image::new(
            ctx.clone_allocator(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format,
                extent,
                usage,
                initial_layout: ImageLayout::Undefined,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
        )?;
        Ok(ImageView::new_default(image)?)
    }

    pub(crate) fn begin_render_pass<L, const M: usize, const N: usize>(
        &self,
        cmd: &mut AutoCommandBufferBuilder<L>,
        framebuffer_and_load_op_id: FramebufferAndLoadOpId<M, N>,
        renderpasses: &RenderPassHolder,
        contents: SubpassContents,
    ) -> Result<()> {
        let (framebuffer, render_pass) =
            self.get_framebuffer(framebuffer_and_load_op_id, renderpasses)?;
        let mut clear_values = Vec::with_capacity(framebuffer.attachments().len());

        for (image, op) in framebuffer_and_load_op_id
            .color_attachments
            .iter()
            .chain(framebuffer_and_load_op_id.depth_stencil_attachment.iter())
            .chain(framebuffer_and_load_op_id.input_attachments.iter())
        {
            clear_values.push(if *op == LoadOp::Clear {
                Some(image.clear_value())
            } else {
                None
            });
        }

        cmd.begin_render_pass(
            RenderPassBeginInfo {
                render_pass,
                clear_values,
                ..RenderPassBeginInfo::framebuffer(framebuffer)
            },
            SubpassBeginInfo {
                contents,
                ..Default::default()
            },
        )?;
        Ok(())
    }
}

impl Debug for FramebufferHolder {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FramebufferHolder")
            .field("image_i", &self.image_i)
            .field("base_extent", &self.base_extent)
            .field(
                "image_views",
                &self
                    .image_views
                    .lock()
                    .iter()
                    .filter(|(_x, y)| y.is_some())
                    .map(|(x, _y)| x)
                    .collect::<Vec<_>>(),
            )
            .field(
                "samplers",
                &self
                    .samplers
                    .lock()
                    .iter()
                    .filter(|(_x, y)| y.is_some())
                    .map(|(x, _y)| x)
                    .collect::<Vec<_>>(),
            )
            .field("blit_path", &self.blit_path)
            .field(
                "framebuffers",
                &self
                    .framebuffers
                    .lock()
                    .keys()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub(crate) struct Texture2DHolder {
    descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    sampler: Arc<Sampler>,
    image_view: Arc<ImageView>,
    dimensions: [u32; 2],
}
impl Texture2DHolder {
    pub(crate) fn from_image<P: image::Pixel>(
        ctx: &VulkanContext,
        image: &image::ImageBuffer<P, impl Deref<Target = [P::Subpixel]>>,
        load_format: Format,
        sampler_info: SamplerCreateInfo,
        transfer_buffer: Option<&mut TransferBuffer>,
    ) -> Result<Self>
    where
        P::Subpixel: BufferContents,
    {
        let dimensions = image.dimensions();
        let img_raw = image.as_raw();

        if load_format.block_extent() != [1, 1, 1] {
            bail!("Texture2DHolder with RgbaImage does not support format {load_format:?} whose block extent is not [1, 1, 1], got block extent {:?}", load_format.block_extent())
        }
        let component_count = match load_format.components() {
            [8, 8, 8, 8] => 4,
            [8, 8, 8, 0] => 3,
            [8, 8, 0, 0] => 2,
            [8, 0, 0, 0] => 1,
            _ => bail!("Texture2DHolder with RgbaImage does not support format {load_format:?} whose components are not all 8-bit, got components {:?}", load_format.components()),
        };
        if img_raw.len() != (dimensions.0 * dimensions.1 * component_count) as usize {
            bail!(
                "Mismatched image size: expected {} elements ({} x {} x {}), got {} elements",
                dimensions.0 * dimensions.1 * component_count,
                dimensions.0,
                dimensions.1,
                component_count,
                img_raw.len()
            )
        }

        let image = Image::new(
            ctx.memory_allocator.clone(),
            ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: load_format,
                extent: [dimensions.0, dimensions.1, 1],
                usage: ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
        )?;

        let region = BufferImageCopy {
            buffer_offset: 0,
            image_subresource: ImageSubresourceLayers::from_parameters(load_format, 1),
            image_extent: [dimensions.0, dimensions.1, 1],
            ..Default::default()
        };

        let source = Buffer::from_iter(
            ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            img_raw.iter().cloned(),
        )?;

        let copy_info = CopyBufferToImageInfo {
            regions: smallvec![region],
            ..CopyBufferToImageInfo::buffer_image(source, image.clone())
        };

        if let Some(transfer_buffer) = transfer_buffer {
            transfer_buffer.builder.copy_buffer_to_image(copy_info)?;
        } else {
            let _span = span!("copy image w/ standalone buffer");
            let mut copy_builder = AutoCommandBufferBuilder::primary(
                ctx.command_buffer_allocator.clone(),
                ctx.transfer_queue.queue_family_index(),
                vulkano::command_buffer::CommandBufferUsage::OneTimeSubmit,
            )?;

            copy_builder.copy_buffer_to_image(copy_info)?;

            copy_builder
                .build()?
                .execute(ctx.transfer_queue.clone())?
                .flush()?;
        }
        let sampler = Sampler::new(ctx.vk_device.clone(), sampler_info)?;
        let image_view = ImageView::new_default(image)?;

        Ok(Texture2DHolder {
            descriptor_set_allocator: ctx.descriptor_set_allocator.clone(),
            sampler,
            image_view,
            dimensions: [dimensions.0, dimensions.1],
        })
    }

    fn descriptor_set(
        &self,
        pipeline: &GraphicsPipeline,
        set: usize,
        binding: u32,
    ) -> Result<Arc<DescriptorSet>> {
        let layout = pipeline
            .layout()
            .set_layouts()
            .get(set)
            .with_context(|| "uniform set missing")?;
        let descriptor_set = DescriptorSet::new(
            self.descriptor_set_allocator.clone(),
            layout.clone(),
            [self.write_descriptor_set(binding)],
            [],
        )?;
        Ok(descriptor_set)
    }

    pub(crate) fn write_descriptor_set(&self, binding: u32) -> WriteDescriptorSet {
        WriteDescriptorSet::image_view_sampler(
            binding,
            self.image_view.clone(),
            self.sampler.clone(),
        )
    }

    pub(crate) fn dimensions(&self) -> (u32, u32) {
        (self.dimensions[0], self.dimensions[1])
    }
    pub(crate) fn clone_image_view(&self) -> Arc<ImageView> {
        self.image_view.clone()
    }
}

pub(crate) struct TexWithCachedDescriptorSet<const SET: usize, const BINDING: u32> {
    tex: Texture2DHolder,
    descriptor_set: OnceLock<Arc<DescriptorSet>>,
}
impl<const SET: usize, const BINDING: u32> TexWithCachedDescriptorSet<SET, BINDING> {
    pub(crate) fn descriptor_set(&self, pipeline: &GraphicsPipeline) -> Result<Arc<DescriptorSet>> {
        Ok(self
            .descriptor_set
            .get_or_init(|| {
                self.tex
                    .descriptor_set(pipeline, SET, BINDING)
                    // once_cell_try not yet stable...
                    // https://github.com/rust-lang/rust/issues/109737
                    .expect("Failed to make descriptor set")
            })
            .clone())
    }
    pub(crate) fn tex(&self) -> &Texture2DHolder {
        &self.tex
    }
    pub(crate) fn new(tex: Texture2DHolder) -> Self {
        Self {
            tex,
            descriptor_set: OnceLock::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RectF32 {
    // UV corners stored explicitly to support transforms (flips, rotations).
    // For an unmodified axis-aligned rect: tl=(l,t), tr=(r,t), bl=(l,b), br=(r,b).
    tl: [f32; 2],
    tr: [f32; 2],
    bl: [f32; 2],
    br: [f32; 2],
}
impl RectF32 {
    fn new(l: f32, t: f32, w: f32, h: f32) -> Self {
        let r = l + w;
        let b = t + h;
        Self {
            tl: [l, t],
            tr: [r, t],
            bl: [l, b],
            br: [r, b],
        }
    }

    // Corner accessors
    pub(crate) fn tl(&self) -> [f32; 2] {
        self.tl
    }
    pub(crate) fn tr(&self) -> [f32; 2] {
        self.tr
    }
    pub(crate) fn bl(&self) -> [f32; 2] {
        self.bl
    }
    pub(crate) fn br(&self) -> [f32; 2] {
        self.br
    }

    // Axis-aligned helpers (valid for unrotated rects; used by crop and DynamicRect).
    fn l(&self) -> f32 {
        self.tl[0]
    }
    fn t(&self) -> f32 {
        self.tl[1]
    }
    fn w(&self) -> f32 {
        self.tr[0] - self.tl[0]
    }
    fn h(&self) -> f32 {
        self.bl[1] - self.tl[1]
    }

    // Transform helpers — each returns a new RectF32 with corners rearranged.
    pub(crate) fn flip_horizontal(&self) -> RectF32 {
        RectF32 {
            tl: self.tr,
            tr: self.tl,
            bl: self.br,
            br: self.bl,
        }
    }
    pub(crate) fn flip_vertical(&self) -> RectF32 {
        RectF32 {
            tl: self.bl,
            tr: self.br,
            bl: self.tl,
            br: self.tr,
        }
    }
    /// Rotate 90 degrees clockwise.
    pub(crate) fn rotate_clockwise(&self) -> RectF32 {
        RectF32 {
            tl: self.bl,
            tr: self.tl,
            bl: self.br,
            br: self.tr,
        }
    }
    pub(crate) fn rotate_180(&self) -> RectF32 {
        RectF32 {
            tl: self.br,
            tr: self.bl,
            bl: self.tr,
            br: self.tl,
        }
    }
    /// Rotate 270 degrees clockwise (90 degrees counter-clockwise).
    pub(crate) fn rotate_counter_clockwise(&self) -> RectF32 {
        RectF32 {
            tl: self.tr,
            tr: self.br,
            bl: self.tl,
            br: self.bl,
        }
    }

    /// Apply a [`TextureTransform`] and return the resulting rect.
    pub(crate) fn with_transform(
        &self,
        transform: perovskite_core::protocol::render::TextureTransform,
    ) -> RectF32 {
        use perovskite_core::protocol::render::TextureTransform;
        match transform {
            TextureTransform::None => *self,
            TextureTransform::FlipHorizontal => self.flip_horizontal(),
            TextureTransform::FlipVertical => self.flip_vertical(),
            TextureTransform::RotateClockwise => self.rotate_clockwise(),
            TextureTransform::Rotate180 => self.rotate_180(),
            TextureTransform::RotateCounterClockwise => self.rotate_counter_clockwise(),
        }
    }

    fn div(&self, dimensions: (u32, u32)) -> RectF32 {
        let dw = dimensions.0 as f32;
        let dh = dimensions.1 as f32;
        RectF32 {
            tl: [self.tl[0] / dw, self.tl[1] / dh],
            tr: [self.tr[0] / dw, self.tr[1] / dh],
            bl: [self.bl[0] / dw, self.bl[1] / dh],
            br: [self.br[0] / dw, self.br[1] / dh],
        }
    }

    // Converts this rect to the float32 normalized format and TexRef struct used in the raytracer config.
    fn rt_texref(&self, dimensions: (u32, u32)) -> TexRef {
        // Use the axis-aligned bounding box; rotation is not supported in the raytracer.
        let l = self.l();
        let t = self.t();
        let w = self.w();
        let h = self.h();
        TexRef {
            top_left: [l / dimensions.0 as f32, t / dimensions.1 as f32],
            width_height: [w / dimensions.0 as f32, h / dimensions.1 as f32],
        }
    }
}
impl From<Rect> for RectF32 {
    fn from(rect: Rect) -> Self {
        Self::new(rect.x as f32, rect.y as f32, rect.w as f32, rect.h as f32)
    }
}
impl From<&Rect> for RectF32 {
    fn from(rect: &Rect) -> Self {
        (*rect).into()
    }
}

#[derive(Clone, Copy, Debug, enum_map::Enum, PartialEq, Eq)]
pub(crate) enum ReclaimType {
    CpuTransferSrc,
    GpuSsboTransferDst,
    GpuVtxTransferDst,
    GpuIdxTransferDst,
}

impl ReclaimType {
    fn buffer_create_info(&self) -> BufferCreateInfo {
        match self {
            ReclaimType::CpuTransferSrc => BufferCreateInfo {
                usage: BufferUsage::TRANSFER_SRC,
                ..Default::default()
            },
            ReclaimType::GpuSsboTransferDst => BufferCreateInfo {
                usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            ReclaimType::GpuVtxTransferDst => BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            ReclaimType::GpuIdxTransferDst => BufferCreateInfo {
                usage: BufferUsage::INDEX_BUFFER | BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
        }
    }
    fn allocation_create_info(&self) -> AllocationCreateInfo {
        match self {
            ReclaimType::CpuTransferSrc => AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            _ => AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE,
                ..Default::default()
            },
        }
    }
}

pub(crate) struct ReclaimableBuffer<T> {
    reclaim_type: ReclaimType,
    buffer: Subbuffer<[T]>,
    valid_len: DeviceSize,
    expiration: Instant,
    sequester: Option<usize>,
}
impl<T> ReclaimableBuffer<T> {
    pub(crate) fn valid_len(&self) -> DeviceSize {
        self.valid_len
    }
}

impl<T> Deref for ReclaimableBuffer<T> {
    type Target = Subbuffer<[T]>;
    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

struct ReclaimInner<T> {
    pending: Vec<ReclaimableBuffer<T>>,
    ready: enum_map::EnumMap<ReclaimType, ReclaimBuffersByType<T>>,
}

pub(crate) struct BufferReclaim<T> {
    inner: Mutex<ReclaimInner<T>>,
}

impl<T: BufferContents> BufferReclaim<T> {
    pub(crate) fn take_or_create_slice(
        &self,
        ctx: &VulkanContext,
        reclaim_type: ReclaimType,
        capacity: DeviceSize,
    ) -> Result<ReclaimableBuffer<T>> {
        if let Some(x) = self.take_buffer(reclaim_type, capacity) {
            Ok(x)
        } else {
            let _span = span!("alloc new vk buffer");
            let inner = Buffer::new_slice(
                ctx.memory_allocator.clone(),
                reclaim_type.buffer_create_info(),
                reclaim_type.allocation_create_info(),
                capacity,
            )?;
            Ok(ReclaimableBuffer {
                reclaim_type,
                buffer: inner,
                // doesn't matter, will be updated when received for reclaim
                expiration: Instant::now(),
                sequester: None,
                valid_len: 0,
            })
        }
    }

    pub(crate) fn total_bytes_cpu(&self) -> u64 {
        let inner = self.inner.lock();
        inner
            .pending
            .iter()
            .filter(|r| r.reclaim_type == ReclaimType::CpuTransferSrc)
            .map(|b| b.buffer.size())
            .sum::<u64>()
            + inner
                .ready
                .iter()
                .filter(|(t, _)| *t == ReclaimType::CpuTransferSrc)
                .map(|(_, b)| b.total_bytes())
                .sum::<u64>()
    }

    pub(crate) fn total_bytes_gpu(&self) -> u64 {
        let inner = self.inner.lock();
        inner
            .pending
            .iter()
            .filter(|r| r.reclaim_type != ReclaimType::CpuTransferSrc)
            .map(|b| b.buffer.size())
            .sum::<u64>()
            + inner
                .ready
                .iter()
                .filter(|(t, _)| *t != ReclaimType::CpuTransferSrc)
                .map(|(_, b)| b.total_bytes())
                .sum::<u64>()
    }

    pub(crate) fn size_class(capacity: DeviceSize) -> DeviceSize {
        let size = size_of::<T>() as DeviceSize;
        let bytes = capacity * size;
        bytes.next_power_of_two() / size
    }

    fn new() -> BufferReclaim<T> {
        BufferReclaim {
            inner: Mutex::new(ReclaimInner {
                pending: vec![],
                ready: Default::default(),
            }),
        }
    }

    fn give_buffer(
        &self,
        mut buffer: ReclaimableBuffer<T>,
        sequester: Option<usize>,
        ttl: Duration,
    ) {
        buffer.expiration = Instant::now() + ttl;
        buffer.sequester = sequester;
        let mut inner = self.inner.lock();
        Self::clean_expired(&mut inner);
        if buffer.sequester.is_some() {
            inner.pending.push(buffer);
        } else {
            inner.ready[buffer.reclaim_type].give_buffer(buffer);
        }
    }

    fn take_buffer(
        &self,
        reclaim_type: ReclaimType,
        size: DeviceSize,
    ) -> Option<ReclaimableBuffer<T>> {
        let mut inner = self.inner.lock();
        Self::clean_expired(&mut inner);
        inner.ready[reclaim_type].take_buffer(size)
    }

    fn clean_expired(inner: &mut ReclaimInner<T>) {
        clean_expired(Instant::now(), &mut inner.pending);
        inner.ready.iter_mut().for_each(|(_, v)| {
            v.clean_expired();
        });
    }
    fn unsequester(&self, frame: usize) {
        let _span = span!("unsequester");
        let mut inner = self.inner.lock();
        Self::clean_expired(&mut inner);
        let mut i = 0;
        while i < inner.pending.len() {
            let candidate = &inner.pending[i];
            if candidate.sequester == Some(frame) {
                let buffer = inner.pending.swap_remove(i);
                inner.ready[buffer.reclaim_type].give_buffer(buffer);
            } else {
                i += 1;
            }
        }
    }
}

fn clean_expired<T>(exp: Instant, buffers: &mut Vec<ReclaimableBuffer<T>>) {
    let mut i = 0;
    while i < buffers.len() {
        let candidate = &buffers[i];
        if candidate.expiration < exp {
            drop(buffers.swap_remove(i));
        } else {
            i += 1;
        }
    }
}

struct ReclaimBuffersByType<T> {
    by_size_class: BTreeMap<DeviceSize, Vec<ReclaimableBuffer<T>>>,
}

impl<T> ReclaimBuffersByType<T> {
    fn new() -> Self {
        Self {
            by_size_class: Default::default(),
        }
    }
    fn give_buffer(&mut self, buffer: ReclaimableBuffer<T>) {
        use std::collections::btree_map::Entry;
        match self.by_size_class.entry(buffer.len()) {
            Entry::Vacant(x) => {
                x.insert(vec![buffer]);
            }
            Entry::Occupied(x) => {
                x.into_mut().push(buffer);
            }
        }
    }

    fn total_bytes(&self) -> u64 {
        self.by_size_class
            .values()
            .map(|x| x.iter().map(|b| b.buffer.size()).sum::<u64>())
            .sum()
    }

    fn take_buffer(&mut self, size: DeviceSize) -> Option<ReclaimableBuffer<T>> {
        self.by_size_class.get_mut(&size).and_then(|x| x.pop())
    }

    fn clean_expired(&mut self) {
        let now = Instant::now();
        for class in self.by_size_class.values_mut() {
            clean_expired(now, class);
        }
    }
}

impl<T> Default for ReclaimBuffersByType<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(feature = "static-mvk"))]
fn make_instance(
    required_extensions: vulkano::instance::InstanceExtensions,
) -> Result<Arc<vulkano::instance::Instance>, Error> {
    let library: Arc<vulkano::VulkanLibrary> =
        vulkano::VulkanLibrary::new().expect("no local Vulkan library/DLL");
    let instance =
        vulkano::instance::Instance::new(library, make_instance_create_info(required_extensions))?;
    Ok(instance)
}

fn make_instance_create_info(
    required_extensions: vulkano::instance::InstanceExtensions,
) -> vulkano::instance::InstanceCreateInfo {
    vulkano::instance::InstanceCreateInfo {
        enabled_extensions: required_extensions,
        application_name: Some("perovskite".to_string()),
        engine_name: Some("perovskite".to_string()),
        application_version: Version {
            major: 0,
            minor: 2,
            patch: 0,
        },
        engine_version: Version {
            major: 0,
            minor: 2,
            patch: 0,
        },
        flags: vulkano::instance::InstanceCreateFlags::ENUMERATE_PORTABILITY,
        ..Default::default()
    }
}

#[cfg(feature = "static-mvk")]
fn make_instance(
    required_extensions: vulkano::instance::InstanceExtensions,
) -> Result<Arc<vulkano::instance::Instance>, Error> {
    use anyhow::anyhow;
    use std::ffi::CString;
    use vulkano::statically_linked_vulkan_loader;
    // These imports are apparently needed by the statically_linked_vulkan_loader macro
    // (building on the mac runner is a pain so I don't feel like verifying/debugging fully)
    use std::ffi::c_char;
    use vulkano::library::Loader;

    let library: Arc<vulkano::VulkanLibrary> =
        vulkano::VulkanLibrary::with_loader(statically_linked_vulkan_loader!())?;
    let entry = ash_molten::load();

    let vulkano_create_info = make_instance_create_info(required_extensions.clone());

    let appinfo = ash::vk::ApplicationInfo::default()
        .application_name(c"perovskite")
        .application_version(
            vulkano_create_info
                .application_version
                .try_into()
                .map_err(|_| anyhow!("Version out of range"))?,
        )
        .engine_name(c"perovskite")
        .engine_version(
            vulkano_create_info
                .engine_version
                .try_into()
                .map_err(|_| anyhow!("Version out of range"))?,
        )
        .api_version(
            vulkano_create_info
                .max_api_version
                .unwrap_or(vulkano::Version::HEADER_VERSION)
                .try_into()
                .map_err(|_| anyhow!("Version out of range"))?,
        );

    let enabled_extensions: Vec<CString> = (&required_extensions).into();

    let extension_names = enabled_extensions
        .iter()
        .map(|extension| extension.as_ptr())
        .collect::<Vec<_>>();
    let create_info = ash::vk::InstanceCreateInfo::default()
        .application_info(&appinfo)
        .flags(ash::vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR)
        .enabled_extension_names(&extension_names);

    let instance: &'static mut ash::Instance = Box::leak(Box::new(unsafe {
        entry.create_instance(&create_info, None)?
    }));

    unsafe {
        Ok(vulkano::instance::Instance::from_handle(
            library,
            instance.handle(),
            vulkano_create_info,
        ))
    }
}
