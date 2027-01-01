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

use std::{sync::Arc, time::Duration};

use self::client_workers::*;
use anyhow::{anyhow, bail, Context, Error, Result};

use arc_swap::ArcSwap;

use futures::StreamExt;
use perovskite_core::protocol::game_rpc::{
    server_login_response, GetAudioDefsRequest, ServerLoginResponse,
};
use perovskite_core::protocol_stubs::PerovskiteGrpcStub;
use perovskite_core::{
    auth::PerovskiteOpaqueAuth,
    protocol::game_rpc::{
        self as rpc, perovskite_game_client::PerovskiteGameClient, stream_to_client::ServerMessage,
        stream_to_server::ClientMessage, GetBlockDefsRequest, GetEntityDefsRequest,
        GetItemDefsRequest, GetMediaRequest, ListMediaRequest, StartAuth, StreamToClient,
        StreamToServer,
    },
};
use perovskite_game_api::game_builder::GameBuilder;
use perovskite_game_api::server_exports::AuthMode;
use rand::rngs::OsRng;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::block_in_place;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::transport::ClientTlsConfig;
use tonic::{async_trait, transport::Channel, Request};
use unicode_normalization::UnicodeNormalization;

use crate::client_state::chunk::ChunkManager;
use crate::loading_diagram::{LoadingComponent, LoadingProgress};
use crate::vulkan::far_geometry::FarGeometryState;
use crate::vulkan::raytrace_buffer::RaytraceBufferManager;
use crate::vulkan::VulkanContext;
use crate::{
    audio,
    client_state::{
        block_types::ClientBlockTypeManager, items::ClientItemManager, settings::GameSettings,
        timekeeper::Timekeeper, ClientState,
    },
    media_cache::CacheManager,
    vulkan::{block_renderer::BlockRenderer, entity_renderer::EntityRenderer},
};

mod client_workers;
pub(crate) mod mesh_worker;

pub(crate) const MIN_PROTOCOL_VERSION: u32 = 11;
pub(crate) const MAX_PROTOCOL_VERSION: u32 = 11;

pub(crate) enum ConnectionTarget {
    Grpc {
        host: String,
    },
    SingleplayerInProcess {
        // more fields to come...
    },
}
impl ConnectionTarget {
    pub(crate) fn short_target_str(&self) -> &str {
        match self {
            ConnectionTarget::Grpc { host, .. } => host.as_str(),
            ConnectionTarget::SingleplayerInProcess { .. } => "[singleplayer]",
        }
    }
}

pub(crate) enum AuthData {
    OpaqueLogin { user: String, pass: String },
    OpaqueRegister { user: String, pass: String },
    InsecureNoAuth { user: String },
}
impl AuthData {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            AuthData::OpaqueLogin { .. } => "OPAQUE Login",
            AuthData::OpaqueRegister { .. } => "OPAQUE Registration",
            AuthData::InsecureNoAuth { .. } => "Null",
        }
    }
}

async fn connect_grpc(server_addr: String) -> Result<PerovskiteGameClient<Channel>> {
    let tls = ClientTlsConfig::new()
        .with_native_roots()
        .with_webpki_roots();
    let channel = Channel::from_shared(server_addr)?
        .tls_config(tls)?
        .connect_timeout(Duration::from_secs(10))
        .user_agent("PerovskiteClient")?
        .connect()
        .await?;

    Ok(PerovskiteGameClient::new(channel))
}

pub(crate) trait WithVersionHeaders: Sized {
    fn into_versioned_request(self) -> Request<Self>;
}

impl<T> WithVersionHeaders for T {
    fn into_versioned_request(self) -> Request<T> {
        let mut request = Request::new(self);
        request.metadata_mut().append(
            perovskite_core::protocol::MIN_VERSION_HEADER,
            MIN_PROTOCOL_VERSION.to_string().try_into().unwrap(),
        );
        request.metadata_mut().append(
            perovskite_core::protocol::MAX_VERSION_HEADER,
            MAX_PROTOCOL_VERSION.to_string().try_into().unwrap(),
        );
        request
    }
}
pub(crate) async fn make_grpc_stub(
    server_addr: String,
    progress: &mut watch::Sender<LoadingProgress>,
) -> Result<PerovskiteGameClient<Channel>> {
    progress.send_modify(|p| {
        p.begin(LoadingComponent::GrpcTransport, "Connecting to server...");
    });
    log::info!("Connecting to {}...", &server_addr);
    Ok(connect_grpc(server_addr.clone())
        .await?
        .max_decoding_message_size(1024 * 1024 * 256))
}

pub(crate) struct ConnectionRequest {
    pub(crate) target: ConnectionTarget,
    pub(crate) auth_data: AuthData,
    pub(crate) progress: watch::Sender<LoadingProgress>,
    pub(crate) result: oneshot::Sender<Result<Option<Arc<ClientState>>>>,
    pub(crate) cancellation: CancellationToken,
}

pub(crate) async fn connect_with_progress(
    ctx: Arc<VulkanContext>,
    settings: Arc<ArcSwap<GameSettings>>,
    target: ConnectionTarget,
    auth_data: AuthData,
    mut progress: watch::Sender<LoadingProgress>,
    cancel: CancellationToken,
) -> Result<Option<Arc<ClientState>>> {
    let addr_for_status = target.short_target_str().to_string();
    progress.send_modify(|p| {
        p.server_addr = addr_for_status.clone();
        p.set_status(format!("Connecting to {}", addr_for_status));
    });
    let connect_outcome = cancel
    .clone()
        .run_until_cancelled(async move {
            match target {
                ConnectionTarget::Grpc { host } => {
                    let stub = make_grpc_stub(host, &mut progress).await?;
                    connect_to_game(stub, auth_data, settings, ctx, &mut progress, cancel, true).await
                }
                ConnectionTarget::SingleplayerInProcess {} => {
                    /* still remaining:
                    
                    - Shutdown safety. rn we get panics because of overlapping runtimes, being in an async
                        context when dropping the server, etc. Either put it on its own thread, or have a way to start
                        a game-state using the existing parent runtime. Better yet, maybe server can stop owning its
                        own runtime, and have the caller bring a runtime in all cases (or the test helpers can bring
                        a runtime, #[tokio::test(flavor = "multi_thread")], etc)
                    - this singleplayer world is just in-memory, not configured, etc. We want an actual world selectorm
                        some config seeded into its settings file, etc.
                     */
                    log::info!("todo this is hacky, player needs to configure the game and it needs to be persistent");
                    let (gs, _path) = tokio::task::block_in_place(|| -> anyhow::Result<_> {
                        let (mut game, path) = GameBuilder::testonly_in_memory(None)?;
                        perovskite_game_api::configure_default_game(&mut game)?;
                        let gs = game.into_game_state()?;
                        Ok((gs, path))
                    })?;

                    let stub = gs.clone().make_stubs(AuthMode::InsecureAllowUnauthenticated);
                    let cancel_clone = cancel.clone();
                    tokio::task::spawn(async move {
                        cancel_clone.cancelled().await;
                        log::info!("Singleplayer server shutting down");
                        match gs.shut_down().await {
                            Ok(_v) => log::info!("Singleplayer server shut down successfully"),
                            Err(e) => {
                                log::error!("Singleplayer server shut down with error: {}", e)
                            }
                        }
                    });
                    // Singleplayer: we're loading media from our own process, presumably in our own executable's
                    // pages; I do not have the hubris to think I can beat the OS page cache.
                    connect_to_game(stub, auth_data, settings, ctx, &mut progress, cancel, false).await
                }
            }
        })
        .await;
    match connect_outcome {
        None => Ok(None),
        Some(maybe_state) => Ok(Some(maybe_state?)),
    }
}

pub(crate) async fn connect_to_game<T: PerovskiteGrpcStub>(
    mut client_stub: T,
    auth_data: AuthData,
    settings: Arc<ArcSwap<GameSettings>>,
    vk_ctx: Arc<VulkanContext>,
    progress: &mut watch::Sender<LoadingProgress>,
    cancel: CancellationToken,
    want_cache: bool,
) -> Result<Arc<ClientState>> {
    // todo tune depth
    let (tx_send, tx_recv) = mpsc::channel(4);

    let mut stream = client_stub
        .game_stream(ReceiverStream::new(tx_recv))
        .await?;
    progress.send_modify(|p| {
        p.finish(
            LoadingComponent::GrpcTransport,
            Some("HTTP/2 stream".to_string()),
        );
        p.begin(LoadingComponent::AuthHandshake, "Logging into server...");
    });
    log::info!("Logging into server...");

    let auth_name = auth_data.name().to_string();
    let AuthSuccess {
        protocol_version,
        tick: initial_tick,
    } = do_auth_handshake(&tx_send, &mut stream, auth_data).await?;

    let timekeeper = Arc::new(Timekeeper::new(initial_tick));

    if protocol_version < MIN_PROTOCOL_VERSION {
        bail!(
            "Client is too new to handle protocol version {}",
            protocol_version
        )
    }
    if protocol_version > MAX_PROTOCOL_VERSION {
        bail!(
            "Client is too old to handle protocol version {}",
            protocol_version
        )
    }
    log::info!(
        "Connection established with protocol version {}",
        protocol_version
    );

    let auth_label = format!("auth: {auth_name}; game: {protocol_version}");
    progress.send_modify(|p| {
        p.finish(LoadingComponent::AuthHandshake, Some(auth_label));
        p.begin(LoadingComponent::MediaCache, "Fetching media list...");
    });
    log::info!("Fetching media list...");
    let media_list = {
        let mut all_media = Vec::new();
        let mut pagination_token = 0u64;
        loop {
            let resp = client_stub
                .list_media(ListMediaRequest { pagination_token }.into_versioned_request())
                .await?
                .into_inner();
            all_media.extend(resp.media);
            pagination_token = resp.next_pagination_token;
            if pagination_token == 0 {
                break;
            }
        }
        log::info!("{} media items loaded from server", all_media.len());
        perovskite_core::protocol::game_rpc::ListMediaResponse {
            media: all_media,
            next_pagination_token: 0,
        }
    };
    let media_count = media_list.media.len();
    let texture_loader = GrpcTextureLoader {
        connection: client_stub.clone(),
    };
    let mut cache_manager = CacheManager::new(
        media_list,
        Box::new(texture_loader),
        if want_cache {
            Some(settings.load().cache_dir.clone())
        } else {
            None
        },
    )?;

    progress.send_modify(|p| {
        p.finish(
            LoadingComponent::MediaCache,
            Some(format!("{media_count} assets")),
        );
        p.begin(LoadingComponent::BlockDefs, "Loading block definitions...");
    });
    log::info!("Loading block definitions...");
    let block_types_vec = {
        let mut all = Vec::new();
        let mut pagination_token = 0u64;
        loop {
            let resp = client_stub
                .get_block_defs(GetBlockDefsRequest { pagination_token }.into_versioned_request())
                .await?
                .into_inner();
            all.extend(resp.block_types);
            pagination_token = resp.next_pagination_token;
            if pagination_token == 0 {
                break;
            }
        }
        log::info!("{} block defs loaded from server", all.len());
        all
    };
    let block_def_count = block_types_vec.len();

    progress.send_modify(|p| {
        p.set_status("Indexing block definitions...");
    });
    log::info!("Loading block textures...");
    let block_types = Arc::new(block_in_place(|| {
        ClientBlockTypeManager::new(block_types_vec)
    })?);

    progress.send_modify(|p| {
        p.finish(
            LoadingComponent::BlockDefs,
            Some(format!("{block_def_count} blocks")),
        );
        p.begin(
            LoadingComponent::BlockRenderer,
            "Setting up blocks and textures...",
        );
    });
    log::info!("Setting up block renderer...");
    let block_renderer = {
        BlockRenderer::new(
            block_types.clone(),
            &mut cache_manager,
            vk_ctx.clone(),
            settings.clone(),
        )
        .await?
    };

    progress.send_modify(|p| {
        p.finish(
            LoadingComponent::BlockRenderer,
            Some("Atlas ready".to_string()),
        );
        p.begin(LoadingComponent::ChunkBuffers, "Preparing raytracer...");
    });
    let chunks = block_in_place(|| -> Result<_> {
        Ok(ChunkManager::new(Arc::new(RaytraceBufferManager::new(
            vk_ctx.clone(),
        )?)))
    })?;

    progress.send_modify(|p| {
        p.finish(LoadingComponent::ChunkBuffers, None);
        p.begin(LoadingComponent::ItemDefs, "Loading items...");
    });
    log::info!("Loading item definitions...");
    let item_defs_vec = {
        let mut all = Vec::new();
        let mut pagination_token = 0u64;
        loop {
            let resp = client_stub
                .get_item_defs(GetItemDefsRequest { pagination_token }.into_versioned_request())
                .await?
                .into_inner();
            all.extend(resp.item_defs);
            pagination_token = resp.next_pagination_token;
            if pagination_token == 0 {
                break;
            }
        }
        log::info!("{} item defs loaded from server", all.len());
        all
    };
    let item_def_count = item_defs_vec.len();
    let items = Arc::new(ClientItemManager::new(item_defs_vec)?);

    progress.send_modify(|p| {
        p.finish(
            LoadingComponent::ItemDefs,
            Some(format!("{item_def_count} items")),
        );
        p.begin(LoadingComponent::GameUi, "Item textures + HUD...");
    });
    log::info!("Loading item textures...");
    let (hud, egui) = crate::game_ui::make_uis(
        items.clone(),
        &mut cache_manager,
        vk_ctx.clone(),
        &block_renderer,
    )
    .await?;

    progress.send_modify(|p| {
        p.finish(LoadingComponent::GameUi, Some("HUD ready".to_string()));
        p.begin(LoadingComponent::EntityRenderer, "Loading entities...");
    });
    log::info!("Loading entity definitions...");
    let entity_defs_vec = {
        let mut all = Vec::new();
        let mut pagination_token = 0u64;
        loop {
            let resp = client_stub
                .get_entity_defs(GetEntityDefsRequest { pagination_token }.into_versioned_request())
                .await?
                .into_inner();
            all.extend(resp.entity_defs);
            pagination_token = resp.next_pagination_token;
            if pagination_token == 0 {
                break;
            }
        }
        log::info!("{} entity defs loaded from server", all.len());
        all
    };
    let entity_def_count = entity_defs_vec.len();
    let entitity_renderer =
        EntityRenderer::new(entity_defs_vec, &mut cache_manager, &vk_ctx).await?;

    progress.send_modify(|p| {
        p.finish(
            LoadingComponent::EntityRenderer,
            Some(format!("{entity_def_count} entities")),
        );
        p.begin(LoadingComponent::AudioEngine, "Loading audio files...");
    });
    log::info!("Loading audio files...");
    let audio_defs_vec = {
        let mut all = Vec::new();
        let mut pagination_token = 0u64;
        loop {
            let resp = client_stub
                .get_audio_defs(GetAudioDefsRequest { pagination_token }.into_versioned_request())
                .await?
                .into_inner();
            all.extend(resp.sampled_sounds);
            pagination_token = resp.next_pagination_token;
            if pagination_token == 0 {
                break;
            }
        }
        log::info!("{} audio defs loaded from server", all.len());
        all
    };
    let audio_def_count = audio_defs_vec.len();
    let audio = Arc::new(
        audio::start_engine(
            settings.clone(),
            timekeeper.clone(),
            &audio_defs_vec,
            &mut cache_manager,
        )
        .await
        .context("Failed to start audio engine")?,
    );

    progress.send_modify(|p| {
        p.finish(
            LoadingComponent::AudioEngine,
            Some(format!("{audio_def_count} samples")),
        );
        p.begin(LoadingComponent::FarGeometry, "Preparing...");
    });
    let far_geometry = FarGeometryState::new(block_types.clone());

    progress.send_modify(|p| {
        p.finish(LoadingComponent::FarGeometry, None);
        p.begin(LoadingComponent::ClientStateBus, "Starting workers...");
    });
    let (action_sender, action_receiver) = mpsc::channel(4);

    let client_state = Arc::new(ClientState::new(
        settings,
        cancel,
        block_types,
        chunks,
        items,
        action_sender,
        hud,
        egui,
        block_renderer,
        entitity_renderer,
        far_geometry,
        timekeeper,
        audio,
    )?);
    tx_send
        .send(StreamToServer {
            sequence: 0,
            client_tick: 0,
            client_message: Some(ClientMessage::ClientInitialReady(rpc::Nop {})),
            want_performance_metrics: false,
        })
        .await?;
    let initial_state_notification = Arc::new(tokio::sync::Notify::new());
    let (mut inbound, mut outbound) = make_contexts(
        client_state.clone(),
        tx_send,
        stream,
        action_receiver,
        protocol_version,
        initial_state_notification.clone(),
    )
    .await?;
    spawn_and_monitor_loop("inbound", client_state.clone(), async move {
        inbound.run_inbound_loop().await
    });

    progress.send_modify(|p| {
        p.finish(LoadingComponent::ClientStateBus, None);
        p.begin(LoadingComponent::WorldSync, "Waiting for sync...");
    });
    initial_state_notification.notified().await;
    spawn_and_monitor_loop("outbound", client_state.clone(), async move {
        outbound.run_outbound_loop().await
    });

    progress.send_modify(|p| {
        p.finish(LoadingComponent::WorldSync, None);
        p.set_status("Connected!");
    });
    // Sleep for a moment so the user can see the all-green connected diagram
    tokio::time::sleep(Duration::from_secs_f64(0.25)).await;
    Ok(client_state)
}

fn spawn_and_monitor_loop(
    description: &'static str,
    client_state: Arc<ClientState>,
    future: impl std::future::Future<Output = Result<()>> + Send + 'static,
) {
    let client_state_clone = client_state.clone();
    tokio::spawn(async move {
        let handle = tokio::spawn(future);
        match handle.await {
            Ok(Ok(_)) => log::info!("{description} loop shut down normally"),
            Ok(Err(e)) => {
                log::error!("{description} loop crashed: {e:?}");
                *client_state_clone.pending_error.lock() = Some(e);
            }
            Err(e) => {
                if e.is_panic() {
                    log::error!("{description} loop panicked: {e:?}");
                    *client_state_clone.pending_error.lock() = Some(anyhow!(
                        "{description} loop panicked; please check the log for further details"
                    ));
                } else {
                    log::error!("{description} loop disconnected: {e:?}");
                    *client_state_clone.pending_error.lock() =
                        Some(anyhow!("{description} loop unexpectedly cancelled"));
                }
            }
        }
    });
}

// To avoid inconsistencies between operating systems and environments, attempt to normalize any
// unicode in the password.
fn normalize_password(password: String) -> String {
    password.nfkc().to_string()
}

struct AuthSuccess {
    protocol_version: u32,
    tick: u64,
}

async fn do_auth_handshake(
    tx: &mpsc::Sender<StreamToServer>,
    rx: &mut (impl tokio_stream::Stream<Item = tonic::Result<StreamToClient>> + Unpin),
    auth_data: AuthData,
) -> Result<AuthSuccess> {
    match auth_data {
        AuthData::InsecureNoAuth { user } => do_insecure_no_auth_handshake(tx, rx, user).await,
        AuthData::OpaqueLogin { user, pass } => {
            do_login_handshake(tx, rx, user, normalize_password(pass)).await
        }
        AuthData::OpaqueRegister { user, pass } => {
            do_register_handshake(tx, rx, user, normalize_password(pass)).await
        }
    }
}

async fn do_insecure_no_auth_handshake(
    tx: &mpsc::Sender<StreamToServer>,
    rx: &mut (impl tokio_stream::Stream<Item = tonic::Result<StreamToClient>> + Unpin),
    username: String,
) -> Result<AuthSuccess> {
    log::warn!(
        "Connecting with --insecure-no-auth for user {}; skipping OPAQUE authentication",
        username
    );
    tx.send(StreamToServer {
        sequence: 0,
        client_tick: 0,
        client_message: Some(ClientMessage::StartAuthentication(StartAuth {
            username,
            register: false,
            opaque_request: Vec::new(),
            min_protocol_version: MIN_PROTOCOL_VERSION,
            max_protocol_version: MAX_PROTOCOL_VERSION,
        })),
        want_performance_metrics: false,
    })
    .await?;
    match rx.next().await {
        Some(Ok(StreamToClient {
            server_message: Some(ServerMessage::AuthSuccess(success)),
            tick,
            ..
        })) => Ok(AuthSuccess {
            protocol_version: success.effective_protocol_version,
            tick,
        }),
        Some(Ok(StreamToClient {
            server_message: Some(ServerMessage::ServerRegistrationResponse(_)),
            ..
        })) => bail!(
            "Server requested OPAQUE registration; does the server have --insecure-no-auth enabled?"
        ),
        Some(Ok(StreamToClient {
            server_message: Some(ServerMessage::ServerLoginResponse(_)),
            ..
        })) => {
            bail!("Server requested OPAQUE login; does the server have --insecure-no-auth enabled?")
        }
        Some(Ok(x)) => {
            bail!("Server sent an unexpected message instead of confirming auth success: {x:?}")
        }
        Some(Err(e)) => bail!("Server sent an error instead of confirming auth success: {e:?}"),
        None => bail!("Server disconnected before confirming auth success"),
    }
}

async fn do_register_handshake(
    tx: &mpsc::Sender<StreamToServer>,
    rx: &mut (impl tokio_stream::Stream<Item = tonic::Result<StreamToClient>> + Unpin),
    username: String,
    password: String,
) -> Result<AuthSuccess> {
    let mut client_rng = OsRng;
    // block in place since argon2 is slow (intentionally)
    let client_state = tokio::task::block_in_place(|| {
        opaque4::ClientRegistration::<PerovskiteOpaqueAuth>::start(
            &mut client_rng,
            password.as_bytes(),
        )
    })
    .map_err(|e| Error::msg(format!("OPAQUE ClientRegistration start failed: {e:?}")))?;
    tx.send(StreamToServer {
        sequence: 0,
        client_tick: 0,
        client_message: Some(ClientMessage::StartAuthentication(StartAuth {
            username,
            register: true,
            opaque_request: client_state.message.serialize().to_vec(),
            min_protocol_version: MIN_PROTOCOL_VERSION,
            max_protocol_version: MAX_PROTOCOL_VERSION,
        })),
        want_performance_metrics: false,
    })
    .await?;
    let registration_response = match rx.next().await {
        Some(Ok(StreamToClient {
            server_message: Some(ServerMessage::ServerRegistrationResponse(resp)),
            ..
        })) => opaque4::RegistrationResponse::deserialize(&resp).map_err(|e| {
            Error::msg(format!(
                "OPAQUE RegistrationResponse couldn't be decoded: {e:?}"
            ))
        })?,
        Some(Ok(x)) => bail!(
            "Server sent an unexpected message in response to the registration request: {x:?}"
        ),
        Some(Err(e)) => bail!("Server sent an error instead of finishing registration: {e:?}"),
        None => bail!("Server disconnected before finishing registration"),
    };
    let finish_registration_result = client_state
        .state
        .finish(
            &mut client_rng,
            password.as_bytes(),
            registration_response,
            opaque4::ClientRegistrationFinishParameters::default(),
        )
        .map_err(|e| Error::msg(format!("OPAQUE ClientRegistration finish failed: {e:?}")))?;
    tx.send(StreamToServer {
        sequence: 0,
        client_tick: 0,
        client_message: Some(ClientMessage::ClientRegistrationUpload(
            finish_registration_result.message.serialize().to_vec(),
        )),
        want_performance_metrics: false,
    })
    .await?;
    match rx.next().await {
        Some(Ok(StreamToClient {
            server_message: Some(ServerMessage::AuthSuccess(success)),
            tick,
            ..
        })) => Ok(AuthSuccess {
            protocol_version: success.effective_protocol_version,
            tick,
        }),
        Some(Ok(x)) => {
            bail!("Server sent an unexpected message instead of confirming auth success: {x:?}")
        }
        Some(Err(e)) => bail!("Server sent an error instead of confirming auth success: {e:?}"),
        None => bail!("Server disconnected before confirming auth success"),
    }
}

async fn do_login_handshake(
    tx: &mpsc::Sender<StreamToServer>,
    rx: &mut (impl tokio_stream::Stream<Item = tonic::Result<StreamToClient>> + Unpin),
    username: String,
    password: String,
) -> Result<AuthSuccess> {
    let mut client_rng = OsRng;
    // block in place since argon2 is slow (intentionally)
    let client_state = tokio::task::block_in_place(|| {
        opaque4::ClientLogin::<PerovskiteOpaqueAuth>::start(&mut client_rng, password.as_bytes())
    })
    .map_err(|e| Error::msg(format!("OPAQUE ClientLogin start failed: {e:?}")))?;

    tx.send(StreamToServer {
        sequence: 0,
        client_tick: 0,
        client_message: Some(ClientMessage::StartAuthentication(StartAuth {
            username: username.clone(),
            register: false,
            opaque_request: client_state.message.serialize().to_vec(),
            min_protocol_version: MIN_PROTOCOL_VERSION,
            max_protocol_version: MAX_PROTOCOL_VERSION,
        })),
        want_performance_metrics: false,
    })
    .await?;
    let login_response = match rx.next().await {
        Some(Ok(StreamToClient {
            server_message:
                Some(ServerMessage::ServerLoginResponse(ServerLoginResponse {
                    login_result: Some(server_login_response::LoginResult::RawOpaque4Response(resp)),
                })),
            ..
        })) => opaque4::CredentialResponse::deserialize(&resp).map_err(|e| {
            Error::msg(format!(
                "OPAQUE login CredentialResponse couldn't be decoded: {e:?}"
            ))
        })?,
        Some(Ok(StreamToClient {
            server_message:
                Some(ServerMessage::ServerLoginResponse(ServerLoginResponse {
                    login_result: Some(server_login_response::LoginResult::DoLegacyOpaque2(true)),
                })),
            ..
        })) => return legacy_opaque2::do_legacy_login_handshake(tx, rx, username, password).await,
        Some(Ok(x)) => {
            bail!("Server sent an unexpected message in response to the login request: {x:?}")
        }
        Some(Err(e)) => bail!("Server sent an error instead of finishing login: {e:?}"),
        None => bail!("Server disconnected before finishing login"),
    };
    let finish_login_result = client_state
        .state
        .finish(
            &mut client_rng,
            password.as_bytes(),
            login_response,
            opaque4::ClientLoginFinishParameters::default(),
        )
        .map_err(|e| Error::msg(format!("OPAQUE ClientLogin finish failed: {e:?}")))?;
    tx.send(StreamToServer {
        sequence: 0,
        client_tick: 0,
        client_message: Some(ClientMessage::ClientLoginCredential(
            finish_login_result.message.serialize().to_vec(),
        )),
        want_performance_metrics: false,
    })
    .await?;

    match rx.next().await {
        Some(Ok(StreamToClient {
            server_message: Some(ServerMessage::AuthSuccess(success)),
            tick,
            ..
        })) => Ok(AuthSuccess {
            protocol_version: success.effective_protocol_version,
            tick,
        }),
        Some(x) => {
            bail!("Server sent an unexpected message instead of confirming auth success: {x:?}")
        }
        None => bail!("Server disconnected before finishing login"),
    }
}

#[derive(Clone)]
struct GrpcTextureLoader<T: PerovskiteGrpcStub> {
    connection: T,
}
#[async_trait]
impl<T: PerovskiteGrpcStub> AsyncMediaLoader for GrpcTextureLoader<T> {
    async fn load_media(&mut self, tex_name: &str) -> Result<Vec<u8>> {
        log::info!("Loading resource {}", tex_name);
        let resp = self
            .connection
            .get_media(
                GetMediaRequest {
                    media_name: tex_name.to_string(),
                }
                .into_versioned_request(),
            )
            .await?;
        Ok(resp.into_inner().media)
    }
}

#[async_trait]
pub(crate) trait AsyncMediaLoader {
    async fn load_media(&mut self, tex_name: &str) -> Result<Vec<u8>>;
}

mod legacy_opaque2 {
    use futures::StreamExt;
    use perovskite_core::{
        auth::LegacyPerovskiteOpaqueAuth,
        protocol::game_rpc::{
            server_login_response, stream_to_client::ServerMessage,
            stream_to_server::ClientMessage, ServerLoginResponse, StreamToClient, StreamToServer,
        },
    };

    use crate::net_client::AuthSuccess;
    use anyhow::{bail, Error, Result};
    use rand::rngs::OsRng;
    use tokio::sync::mpsc;

    pub(super) async fn do_legacy_login_handshake(
        tx: &mpsc::Sender<StreamToServer>,
        rx: &mut (impl tokio_stream::Stream<Item = tonic::Result<StreamToClient>> + Unpin),
        username: String,
        password: String,
    ) -> Result<AuthSuccess> {
        log::info!("Starting legacy OPAQUE2 login for user {}", username);
        let mut client_rng = OsRng;
        let client_state = opaque2::ClientLogin::<LegacyPerovskiteOpaqueAuth>::start(
            &mut client_rng,
            password.as_bytes(),
        )
        .map_err(|e| Error::msg(format!("OPAQUE ClientLogin start failed: {e:?}")))?;
        tx.send(StreamToServer {
            sequence: 0,
            client_tick: 0,
            client_message: Some(ClientMessage::LegacyOpaque2InitialRequest(
                client_state.message.serialize().to_vec(),
            )),
            want_performance_metrics: false,
        })
        .await?;
        let registration_response = match rx.next().await {
            Some(Ok(StreamToClient {
                server_message:
                    Some(ServerMessage::ServerLoginResponse(ServerLoginResponse {
                        login_result:
                            Some(server_login_response::LoginResult::RawOpaque2Response(resp)),
                    })),
                ..
            })) => opaque2::CredentialResponse::deserialize(&resp).map_err(|e| {
                Error::msg(format!(
                    "OPAQUE login CredentialResponse couldn't be decoded: {e:?}"
                ))
            })?,
            Some(Ok(x)) => {
                bail!("Server sent an unexpected message in response to the login request: {x:?}")
            }
            Some(Err(e)) => bail!("Server sent an error instead of finishing login: {e:?}"),
            None => bail!("Server disconnected before finishing login"),
        };
        let finish_login_result = client_state
            .state
            .finish(
                password.as_bytes(),
                registration_response,
                opaque2::ClientLoginFinishParameters::default(),
            )
            .map_err(|e| Error::msg(format!("OPAQUE ClientLogin finish failed: {e:?}")))?;
        tx.send(StreamToServer {
            sequence: 0,
            client_tick: 0,
            client_message: Some(ClientMessage::ClientLoginCredential(
                finish_login_result.message.serialize().to_vec(),
            )),
            want_performance_metrics: false,
        })
        .await?;

        match rx.next().await {
            Some(Ok(StreamToClient {
                server_message: Some(ServerMessage::AuthSuccess(success)),
                tick,
                ..
            })) => Ok(AuthSuccess {
                protocol_version: success.effective_protocol_version,
                tick,
            }),
            Some(Ok(x)) => {
                bail!("Server sent an unexpected message instead of confirming auth success: {x:?}")
            }
            Some(Err(e)) => bail!("Server sent an error instead of finishing login: {e:?}"),
            None => bail!("Server disconnected before finishing login"),
        }
    }
}
