use std::time::{Duration, Instant};

use crate::default_game::basic_blocks::{SNOW, SNOW_BLOCK};
use crate::game_builder::GameBuilder;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use cgmath::Vector3;
use noise::NoiseFn;
use perovskite_core::block_id::special_block_defs::AIR_ID;
use perovskite_core::block_id::BlockId;
use perovskite_core::constants::permissions::{PERFORMANCE_METRICS, WORLD_STATE};
use perovskite_core::constants::CHUNK_VOLUME;
use perovskite_core::coordinates::{ChunkOffset, PackedChunkIndex};
use perovskite_core::protocol::game_rpc::EntityTarget;
use perovskite_core::util::TraceBuffer;
use perovskite_core::{
    chat::{ChatMessage, SERVER_WARNING_COLOR},
    constants::permissions,
    coordinates::BlockCoordinate,
};
use perovskite_server::game_state::event::run_traced_sync;
use perovskite_server::game_state::{
    chat::commands::ChatCommandHandler,
    event::{EventInitiator, HandlerContext},
    items::ItemStack,
};
use rand::Rng;

pub(crate) fn register_default_commands(game_builder: &mut GameBuilder) -> Result<()> {
    game_builder.add_command(
        "whereami",
        Box::new(WhereAmICommand),
        ": Tells you your current coordinates.",
    )?;
    game_builder.add_command(
        "give",
        Box::new(GiveCommand),
        "<recipient> <item> [count]: Gives someone an item.",
    )?;
    game_builder.add_command(
        "giveme",
        Box::new(GiveMeCommand),
        "<item> [count]: Gives you an item.",
    )?;
    game_builder.add_command(
        "settime",
        Box::new(SetTimeCommand),
        "<days>: Sets the game time to the given number of days. 0.0 is midnight, 0.5 is noon, and 1.0 is midnight the next day."
    )?;
    game_builder.add_command(
        "discard",
        Box::new(DiscardCommand),
        ": Discards the currently selected item.",
    )?;
    game_builder.add_command(
        "discardall",
        Box::new(DiscardAllCommand),
        ": Discards ALL items in your inventory.",
    )?;
    game_builder.add_command(
        "teleport",
        Box::new(TeleportCommand),
        "[player] <x> <y> <z>: Teleports a player to the given coordinates. If no player specified, teleports you.",
    )?;
    game_builder.add_command(
        "benchmark",
        Box::new(TestonlyBenchmarkCommand),
        ": Runs a benchmark to measure the performance of the game.",
    )?;
    game_builder.add_command(
        "panic",
        Box::new(TestonlyPanicCommand),
        ": Panics the player's coroutine.",
    )?;
    game_builder.add_command(
        "attach_to_entity",
        Box::new(AttachEntityCommand),
        "<entity_id>: Attaches yourself to the given entity.",
    )?;
    game_builder.add_command(
        "detach_from_entity",
        Box::new(DetachEntityCommand),
        ": Detaches yourself from the entity you're attached to.",
    )?;
    game_builder.add_command(
        "mgd",
        Box::new(MapgenDebugCommand),
        ": Logs mapgen details at the current location to server log",
    )?;
    game_builder.add_command(
        "mgr",
        Box::new(MapgenRegenerateCommand),
        ": Regenerates the current chunk",
    )?;

    for chunks in [1, 4, 16, 64, 256, 1024] {
        game_builder.add_command(
            &format!("clc{}", chunks),
            Box::new(ClearChunkCommandN(chunks)),
            ": Clears the current chunk and chunks below, for testing only",
        )?;
        game_builder.add_command(
            &format!("bclc{}", chunks),
            Box::new(BatchClearNChunks(chunks)),
            ": Bulk clears the current chunk and chunks below, for testing only",
        )?;
        game_builder.add_command(
            &format!("pr{}", chunks),
            Box::new(PointReadNChunks(chunks)),
            ": Point reads the current chunk and chunks below, for testing only",
        )?;
        game_builder.add_command(
            &format!("br{}", chunks),
            Box::new(BatchReadNChunks(chunks)),
            ": Bulk reads the current chunk and chunks below, for testing only",
        )?;
    }

    for chunks in 0..8 {
        game_builder.add_command(
            &format!("csc{}", chunks),
            Box::new(BulkClearSnowCommand(chunks)),
            ": Bulk clears snow in the current chunk and chunks below, for testing only",
        )?;
    }

    Ok(())
}

struct WhereAmICommand;
#[async_trait]
impl ChatCommandHandler for WhereAmICommand {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if let EventInitiator::Player(p) = context.initiator() {
            p.player
                .send_chat_message_async(ChatMessage::new_server_message(format!(
                    "You are at {:?}",
                    context.initiator_state().position()
                )))
                .await?;
        }
        Ok(())
    }
}

struct GiveMeCommand;
#[async_trait]
impl ChatCommandHandler for GiveMeCommand {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context
            .initiator()
            .check_permission_if_player(permissions::GIVE)
        {
            bail!("Insufficient permissions");
        }
        // message is either /giveme item or /give item count
        let params = message.split_whitespace().collect::<Vec<_>>();
        let (item, count) = match params.len() {
            2 => (params[1], 1),
            3 => (params[1], params[2].parse().context("Invalid count")?),
            _ => bail!("Incorrect usage: should be /giveme <item> [count]"),
        };

        if let EventInitiator::Player(p) = context.initiator() {
            let player_inventory = p.player.main_inventory();
            let stack = make_stack(item, count, context).await?;

            let leftover = context
                .inventory_manager()
                .mutate_inventory_atomically(&player_inventory, |inv| Ok(inv.try_insert(stack)))?;
            if leftover.is_some() {
                p.player
                    .send_chat_message_async(
                        ChatMessage::new_server_message("Not enough space in inventory")
                            .with_color(SERVER_WARNING_COLOR),
                    )
                    .await?;
            }
        }
        Ok(())
    }
    fn should_show_in_help_menu(&self, context: &HandlerContext<'_>) -> bool {
        context
            .initiator()
            .check_permission_if_player(permissions::GIVE)
    }
}

async fn make_stack(item: &str, count: u32, context: &HandlerContext<'_>) -> Result<ItemStack> {
    let item = match context.item_manager().get_item(item) {
        Some(item) => item,
        None => bail!("Item not found"),
    };
    if !item.stackable() && count != 1 {
        context
            .initiator()
            .send_chat_message_async(
                ChatMessage::new_server_message("Item is not stackable; count will be ignored")
                    .with_color(SERVER_WARNING_COLOR),
            )
            .await?;
    }
    Ok(item.make_stack(count))
}

struct GiveCommand;
#[async_trait]
impl ChatCommandHandler for GiveCommand {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context
            .initiator()
            .check_permission_if_player(permissions::GIVE)
        {
            bail!("Insufficient permissions");
        }
        let params = message.split_whitespace().collect::<Vec<_>>();
        let (recipient, item, count) = match params.len() {
            3 => (params[1], params[2], 1),
            4 => (
                params[1],
                params[2],
                params[3].parse().context("Invalid count")?,
            ),
            _ => bail!("Incorrect usage: should be /giveme <item> [count]"),
        };
        let player_inventory = context
            .player_manager()
            .with_connected_player(recipient, |p| Ok(p.main_inventory()))?;
        let stack = make_stack(item, count, context).await?;
        let leftover = context
            .inventory_manager()
            .mutate_inventory_atomically(&player_inventory, |inv| Ok(inv.try_insert(stack)))?;
        if leftover.is_some() {
            context
                .initiator()
                .send_chat_message_async(
                    ChatMessage::new_server_message("Not enough space in inventory")
                        .with_color(SERVER_WARNING_COLOR),
                )
                .await?;
        }
        Ok(())
    }
    fn should_show_in_help_menu(&self, context: &HandlerContext<'_>) -> bool {
        context
            .initiator()
            .check_permission_if_player(permissions::GIVE)
    }
}

struct SetTimeCommand;
#[async_trait]
impl ChatCommandHandler for SetTimeCommand {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context
            .initiator()
            .check_permission_if_player(permissions::WORLD_STATE)
        {
            bail!("Insufficient permissions");
        }
        let params = message.split_whitespace().collect::<Vec<_>>();
        if params.len() != 2 {
            bail!("Incorrect usage: should be /settime <time>");
        }
        let time: f64 = params[1].parse()?;
        context.set_time_of_day(time)?;
        Ok(())
    }
    fn should_show_in_help_menu(&self, context: &HandlerContext<'_>) -> bool {
        context
            .initiator()
            .check_permission_if_player(permissions::WORLD_STATE)
    }
}

struct DiscardCommand;
#[async_trait]
impl ChatCommandHandler for DiscardCommand {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context
            .initiator()
            .check_permission_if_player(permissions::INVENTORY)
        {
            bail!("Insufficient permissions");
        }
        if let EventInitiator::Player(p) = context.initiator() {
            let inv = p.player.main_inventory();
            let slot = p
                .player
                .selected_hotbar_slot()
                .context("Unknown selected_inv_slot, this is a bug")?;
            context
                .inventory_manager()
                .mutate_inventory_atomically(&inv, |inv| {
                    *inv.contents_mut()
                        .get_mut(slot as usize)
                        .context("Item slot was out of bounds; this is a bug")? = None;
                    Ok(())
                })?;
        }
        Ok(())
    }
    fn should_show_in_help_menu(&self, context: &HandlerContext<'_>) -> bool {
        context
            .initiator()
            .check_permission_if_player(permissions::INVENTORY)
    }
}

struct DiscardAllCommand;
#[async_trait]
impl ChatCommandHandler for DiscardAllCommand {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context
            .initiator()
            .check_permission_if_player(permissions::INVENTORY)
        {
            bail!("Insufficient permissions");
        }
        if let EventInitiator::Player(p) = context.initiator() {
            let inv = p.player.main_inventory();
            context
                .inventory_manager()
                .mutate_inventory_atomically(&inv, |inv| {
                    for slot in inv.contents_mut().iter_mut() {
                        *slot = None;
                    }
                    Ok(())
                })?;
        }
        Ok(())
    }
    fn should_show_in_help_menu(&self, context: &HandlerContext<'_>) -> bool {
        context
            .initiator()
            .check_permission_if_player(permissions::INVENTORY)
    }
}

const TELEPORT_USAGE_MESSAGE: &str = r"Incorrect usage: should be:
    /teleport <x> <y> <z> - teleport yourself to a coordinate,
    /teleport <player> <x> <y> <z> - teleport a player to a coordinate,
    /teleport <player> - teleport yourself to a player
    /teleport <player1> <player2> - teleport player1 to player2.
    
    You can use _ as a placeholder for a coordinate, which leaves that coordinate unchanged.
    e.g. /teleport _ 10 _ will teleport you to y=10, leaving your x and z coordinates unchanged.
";

struct TeleportCommand;
#[async_trait]
impl ChatCommandHandler for TeleportCommand {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context
            .initiator()
            .check_permission_if_player(permissions::WORLD_STATE)
        {
            bail!("Insufficient permissions");
        }
        let params = message.split_whitespace().collect::<Vec<_>>();

        fn parse_or_fallback(val: &str, fallback: Option<f64>) -> Result<f64> {
            if val == "_" {
                fallback.ok_or(anyhow::anyhow!(
                    "Cannot use _ in teleport coordinates when caller is not a player"
                ))
            } else {
                val.parse()
                    .map_err(|e| anyhow::anyhow!("Invalid number: {}", e))
            }
        }

        let (name, coords) = match params.len() {
            2 => {
                let player = match context.initiator() {
                    EventInitiator::Player(p) => p.player.name(),
                    _ => bail!("Incorrect usage: trying to teleport to a player, and caller was not a player"),
                };
                let dst = context
                    .player_manager()
                    .with_connected_player(params[1], |p| Ok(p.last_position().position))?;
                (player, dst)
            }
            3 => {
                let player = params[1];
                let dst = context
                    .player_manager()
                    .with_connected_player(params[2], |p| Ok(p.last_position().position))?;
                (player, dst)
            }
            4 => {
                let name = match context.initiator() {
                    EventInitiator::Player(p) => p.player.name(),
                    _ => bail!("Incorrect usage: no player specified and caller was not a player"),
                };

                let our_pos = match context.initiator() {
                    EventInitiator::Player(p) => context
                        .player_manager()
                        .with_connected_player(p.player.name(), |p| {
                            Ok(Some(p.last_position().position))
                        })?,
                    _ => None,
                };

                (
                    name,
                    Vector3::new(
                        parse_or_fallback(params[1], our_pos.map(|p| p.x))?,
                        parse_or_fallback(params[2], our_pos.map(|p| p.y))?,
                        parse_or_fallback(params[3], our_pos.map(|p| p.z))?,
                    ),
                )
            }
            5 => {
                let name = params[1];
                let their_pos = context
                    .player_manager()
                    .with_connected_player(name, |p| Ok(p.last_position().position))?;
                let coords = Vector3::new(
                    parse_or_fallback(params[2], Some(their_pos.x))?,
                    parse_or_fallback(params[3], Some(their_pos.y))?,
                    parse_or_fallback(params[4], Some(their_pos.z))?,
                );
                (name, coords)
            }
            _ => bail!(TELEPORT_USAGE_MESSAGE),
        };

        if !coords.x.is_finite() || !coords.y.is_finite() || !coords.z.is_finite() {
            bail!("Incorrect usage: a coordinate was infinite/NaN");
        }

        context.player_manager().with_connected_player(name, |p| {
            p.set_position_blocking(coords)?;
            Ok(())
        })?;

        Ok(())
    }
}

struct TestonlyBenchmarkCommand;
#[async_trait]
impl ChatCommandHandler for TestonlyBenchmarkCommand {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        {
            if !context
                .initiator()
                .check_permission_if_player(PERFORMANCE_METRICS)
            {
                bail!("{PERFORMANCE_METRICS} permission requied")
            }
            let start = Instant::now();
            let sgm = context.game_map();
            let mut oks = 0;
            tokio::task::block_in_place(|| {
                for _ in 0..1000000 {
                    if std::hint::black_box(sgm.try_get_block(BlockCoordinate::new(0, 0, 0)))
                        .is_some()
                    {
                        oks += 1;
                    };
                }
            });

            let end = Instant::now();
            context
                .initiator()
                .send_chat_message_async(ChatMessage::new_server_message(format!(
                    "Fastpath took {} ms ({:?} per iter), {} ok",
                    (end - start).as_millis(),
                    (end - start) / 1000000,
                    oks
                )))
                .await?;
        }
        {
            let start = Instant::now();
            let sgm = context.game_map();
            let mut oks = 0;
            tokio::task::block_in_place(|| {
                for i in 0..100 {
                    for j in 0..100 {
                        for k in 0..100 {
                            if std::hint::black_box(
                                sgm.try_get_block(BlockCoordinate::new(i, j, k)),
                            )
                            .is_some()
                            {
                                oks += 1;
                            };
                        }
                    }
                }
            });

            let end = Instant::now();
            context
                .initiator()
                .send_chat_message_async(ChatMessage::new_server_message(format!(
                    "Fastpath moving took {} ms ({:?} per iter), {} ok",
                    (end - start).as_millis(),
                    (end - start) / 1000000,
                    oks
                )))
                .await?;
        }
        {
            let start = Instant::now();
            let sgm = context.game_map();
            let mut oks = 0;
            tokio::task::block_in_place(|| {
                for _ in 0..1000000 {
                    if std::hint::black_box(sgm.get_block(BlockCoordinate::new(0, 0, 0))).is_ok() {
                        oks += 1;
                    };
                }
            });

            let end = Instant::now();
            context
                .initiator()
                .send_chat_message_async(ChatMessage::new_server_message(format!(
                    "Slowpath took {} ms ({:?} per iter), {} ok",
                    (end - start).as_millis(),
                    (end - start) / 1000000,
                    oks
                )))
                .await?;
        }
        {
            let start = Instant::now();
            let sgm = context.game_map();
            let mut oks = 0;
            tokio::task::block_in_place(|| {
                for i in 0..100 {
                    for j in 0..100 {
                        for k in 0..100 {
                            if std::hint::black_box(sgm.get_block(BlockCoordinate::new(i, j, k)))
                                .is_ok()
                            {
                                oks += 1;
                            };
                        }
                    }
                }
            });

            let end = Instant::now();
            context
                .initiator()
                .send_chat_message_async(ChatMessage::new_server_message(format!(
                    "Slowpath moving took {} ms ({:?} per iter), {} ok",
                    (end - start).as_millis(),
                    (end - start) / 1000000,
                    oks
                )))
                .await?;
        }
        {
            let start = Instant::now();
            for _ in 1..1000000 {
                std::hint::black_box(tokio::task::block_in_place(|| {}))
            }
            let end = Instant::now();
            context
                .initiator()
                .send_chat_message_async(ChatMessage::new_server_message(format!(
                    "1 million null block_in_place took {} ms ({:?} per iter)",
                    (end - start).as_millis(),
                    (end - start) / 1000000,
                )))
                .await?;
        }
        {
            let start = Instant::now();
            for _ in 1..100000 {
                tokio::task::spawn_blocking(|| {}).await?;
            }
            let end = Instant::now();
            context
                .initiator()
                .send_chat_message_async(ChatMessage::new_server_message(format!(
                    "100k null spawn_blocking w/ await took {} ms ({:?} per iter)",
                    (end - start).as_millis(),
                    (end - start) / 100000,
                )))
                .await?;
        }
        Ok(())
    }
}

struct TestonlyPanicCommand;
#[async_trait]
impl ChatCommandHandler for TestonlyPanicCommand {
    async fn handle(&self, _message: &str, _context: &HandlerContext<'_>) -> Result<()> {
        panic!("Test panic");
    }
}

struct AttachEntityCommand;
#[async_trait]
impl ChatCommandHandler for AttachEntityCommand {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context.initiator().check_permission_if_player(WORLD_STATE) {
            bail!("{WORLD_STATE} permission requied")
        }
        if let EventInitiator::Player(p) = context.initiator() {
            let parts = message.split(' ').collect::<Vec<_>>();

            let (entity_id, trailing_entity_index) = match parts.len() {
                2 => {
                    let entity_id = parts[1].parse::<u64>()?;
                    (entity_id, 0)
                }
                3 => {
                    let entity_id = parts[1].parse::<u64>()?;
                    let trailing_entity_id = parts[2].parse::<u32>()?;
                    (entity_id, trailing_entity_id)
                }
                _ => {
                    bail!("Incorrect usage: should be /attach entity_id [trailing_entity_id]");
                }
            };

            p.player
                .attach_to_entity(EntityTarget {
                    entity_id,
                    trailing_entity_index,
                })
                .await?;
            Ok(())
        } else {
            bail!("Only players can attach entities");
        }
    }

    fn should_show_in_help_menu(&self, context: &HandlerContext<'_>) -> bool {
        context
            .initiator()
            .check_permission_if_player(permissions::WORLD_STATE)
    }
}

struct DetachEntityCommand;
#[async_trait]
impl ChatCommandHandler for DetachEntityCommand {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context.initiator().check_permission_if_player(WORLD_STATE) {
            bail!("{WORLD_STATE} permission requied")
        }
        if let EventInitiator::Player(p) = context.initiator() {
            p.player.detach_from_entity().await?;
            Ok(())
        } else {
            bail!("Only players can attach entities");
        }
    }

    fn should_show_in_help_menu(&self, context: &HandlerContext<'_>) -> bool {
        context
            .initiator()
            .check_permission_if_player(permissions::WORLD_STATE)
    }
}

struct MapgenDebugCommand;

#[async_trait]
impl ChatCommandHandler for MapgenDebugCommand {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !context
            .initiator()
            .check_permission_if_player(PERFORMANCE_METRICS)
        {
            bail!("{PERFORMANCE_METRICS} permission requied")
        }
        let pos = if let EventInitiator::Player(p) = context.initiator() {
            p.player.last_position().position
        } else {
            bail!("Only players can attach entities");
        };

        let noise = noise::SuperSimplex::new(12345);
        let mut v = vec![];
        let mut rng = rand::thread_rng();
        for _ in 0..100 {
            let x = rng.gen_range(-999999.0..999999.0);
            let y = rng.gen_range(-999999.9..999999.0);
            v.push(noise.get([x, y]));
        }
        v.sort_by(|x, y| x.total_cmp(y));
        tracing::info!("100 samples of supersimplex: {v:?}");
        let coord = BlockCoordinate::try_from(pos)?;
        tokio::task::block_in_place(|| {
            context.mapgen().dump_debug(coord, context.initiator());
        });
        Ok(())
    }
}

struct MapgenRegenerateCommand;

#[async_trait]
impl ChatCommandHandler for MapgenRegenerateCommand {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !message.contains("--force") {
            bail!("Destructive operation, use --force to confirm");
        }
        let pos = if let EventInitiator::Player(p) = context.initiator() {
            p.player.last_position().position
        } else {
            bail!("Only players can regenerate a chunk");
        };
        if !context.initiator().check_permission_if_player(WORLD_STATE) {
            bail!("Insufficient permissions")
        }
        let block_coord: BlockCoordinate = pos.try_into()?;
        let chunk_coord = block_coord.chunk();
        context
            .game_map()
            .debug_only_regenerate_chunk(chunk_coord)?;

        Ok(())
    }
}

struct ClearChunkCommandN(i32);

#[async_trait]
impl ChatCommandHandler for ClearChunkCommandN {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !message.contains("--force") {
            bail!("Destructive operation, use --force to confirm");
        }
        let pos = if let EventInitiator::Player(p) = context.initiator() {
            p.player.last_position().position
        } else {
            bail!("Only players can clear a chunk");
        };
        if !context.initiator().check_permission_if_player(WORLD_STATE) {
            bail!("Insufficient permissions")
        }
        let block_coord: BlockCoordinate = pos.try_into()?;
        let chunk_coord = block_coord.chunk();
        let start = Instant::now();
        for y in 0..self.0 {
            let c2 = chunk_coord.try_delta(0, -y, 0).context("Y out of range")?;
            for index in PackedChunkIndex::all_values() {
                let offset = ChunkOffset::from_packed_index(index);
                let coord = c2.with_offset(offset);
                let block = if index.0 == 0 { BlockId(4096) } else { AIR_ID };
                context.game_map().set_block(coord, block, None)?;
            }
        }
        let end = Instant::now();
        let message = format!(
            "Cleared {} chunks in {:.2} ms; {:.2} ns per block",
            self.0,
            (end - start).as_nanos() as f64 / 1_000_000.0,
            (end - start).as_nanos() as f64 / (CHUNK_VOLUME as u128 * self.0 as u128) as f64
        );
        context
            .initiator()
            .send_chat_message_async(ChatMessage::new_server_message(message))
            .await?;
        Ok(())
    }
}

struct BatchClearNChunks(i32);

#[async_trait]
impl ChatCommandHandler for BatchClearNChunks {
    async fn handle(&self, message: &str, context: &HandlerContext<'_>) -> Result<()> {
        if !message.contains("--force") {
            bail!("Destructive operation, use --force to confirm");
        }
        let pos = if let EventInitiator::Player(p) = context.initiator() {
            p.player.last_position().position
        } else {
            bail!("Only players can clear a chunk");
        };
        if !context.initiator().check_permission_if_player(WORLD_STATE) {
            bail!("Insufficient permissions")
        }
        let block_coord: BlockCoordinate = pos.try_into()?;
        let chunk_coord = block_coord.chunk();
        let duration = run_traced_sync(TraceBuffer::new(true), || -> anyhow::Result<Duration> {
            let start = Instant::now();
            for y in 0..self.0 {
                let c2 = chunk_coord.try_delta(0, -y, 0).context("Y out of range")?;

                context.game_map().bulk_write_chunk(c2, |chunk| {
                    for index in PackedChunkIndex::all_values() {
                        let offset = ChunkOffset::from_packed_index(index);
                        let block = if index.0 == 0 { BlockId(4096) } else { AIR_ID };
                        chunk.set_block(offset, block, None);
                    }
                    Ok(())
                })?;
            }
            let end = Instant::now();
            anyhow::Result::Ok(end - start)
        })?;
        let message = format!(
            "Bulk cleared {} chunks in {:.2} ms; {:.2} ns per block",
            self.0,
            duration.as_nanos() as f64 / 1_000_000.0,
            duration.as_nanos() as f64 / (CHUNK_VOLUME as u128 * self.0 as u128) as f64
        );
        context
            .initiator()
            .send_chat_message_async(ChatMessage::new_server_message(message))
            .await?;
        Ok(())
    }
}

struct PointReadNChunks(i32);

#[async_trait]
impl ChatCommandHandler for PointReadNChunks {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        let pos = if let EventInitiator::Player(p) = context.initiator() {
            p.player.last_position().position
        } else {
            bail!("Only players can bulk-read chunks through this debug tool");
        };
        if !context
            .initiator()
            .check_permission_if_player(PERFORMANCE_METRICS)
        {
            bail!("Insufficient permissions")
        }
        let block_coord: BlockCoordinate = pos.try_into()?;
        let chunk_coord = block_coord.chunk();
        let start = Instant::now();
        let mut checksum: u32 = 0;
        for y in 0..self.0 {
            let c2 = chunk_coord.try_delta(0, -y, 0).context("Y out of range")?;
            for index in PackedChunkIndex::all_values() {
                let offset = ChunkOffset::from_packed_index(index);
                let coord = c2.with_offset(offset);
                checksum = checksum.wrapping_add(context.game_map().get_block(coord)?.0);
            }
        }
        let end = Instant::now();
        let message = format!(
            "Read {} chunks in {:.2} ms; {:.2} ns per block (checksum: {checksum})",
            self.0,
            (end - start).as_nanos() as f64 / 1_000_000.0,
            (end - start).as_nanos() as f64 / (CHUNK_VOLUME as u128 * self.0 as u128) as f64
        );
        context
            .initiator()
            .send_chat_message_async(ChatMessage::new_server_message(message))
            .await?;
        Ok(())
    }
}

struct BatchReadNChunks(i32);

#[async_trait]
impl ChatCommandHandler for BatchReadNChunks {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        let pos = if let EventInitiator::Player(p) = context.initiator() {
            p.player.last_position().position
        } else {
            bail!("Only players can bulk-read chunks through this debug tool");
        };
        if !context
            .initiator()
            .check_permission_if_player(PERFORMANCE_METRICS)
        {
            bail!("Insufficient permissions")
        }
        let block_coord: BlockCoordinate = pos.try_into()?;
        let chunk_coord = block_coord.chunk();
        let start = Instant::now();
        let mut checksum: u32 = 0;
        for y in 0..self.0 {
            let c2 = chunk_coord.try_delta(0, -y, 0).context("Y out of range")?;
            context.game_map().bulk_read_chunk(c2, |chunk_ref| {
                for index in PackedChunkIndex::all_values() {
                    checksum = checksum.wrapping_add(chunk_ref.get_block_by_index(index).0);
                }
                Ok(())
            })?;
        }
        let end = Instant::now();
        let message = format!(
            "Batch-read {} chunks in {:.2} ms; {:.2} ns per block (checksum: {checksum})",
            self.0,
            (end - start).as_nanos() as f64 / 1_000_000.0,
            (end - start).as_nanos() as f64 / (CHUNK_VOLUME as u128 * self.0 as u128) as f64
        );
        context
            .initiator()
            .send_chat_message_async(ChatMessage::new_server_message(message))
            .await?;
        Ok(())
    }
}

struct BulkClearSnowCommand(i32);
#[async_trait]
impl ChatCommandHandler for BulkClearSnowCommand {
    async fn handle(&self, _message: &str, context: &HandlerContext<'_>) -> Result<()> {
        let pos = if let EventInitiator::Player(p) = context.initiator() {
            p.player.last_position().position
        } else {
            bail!("Only players can bulk-clear snow through this debug tool");
        };
        if !context
            .initiator()
            .check_permission_if_player(PERFORMANCE_METRICS)
        {
            bail!("Insufficient permissions")
        }
        let block_coord: BlockCoordinate = pos.try_into()?;
        let chunk_coord = block_coord.chunk();
        let start = Instant::now();
        let mut checksum: u32 = 0;

        let snow_block = context
            .block_types()
            .get_by_name(SNOW_BLOCK.0)
            .expect("snow block");
        let snow = context.block_types().get_by_name(SNOW.0).expect("snow");

        for dx in -self.0..=self.0 {
            for dz in -self.0..=self.0 {
                for dy in -5..=5 {
                    let cc = match chunk_coord.try_delta(dx, dy, dz) {
                        Some(c) => c,
                        None => continue,
                    };
                    context.game_map().bulk_write_chunk(cc, |chk| {
                        for index in PackedChunkIndex::all_values() {
                            let block = chk.get_block_by_index(index);
                            if block.equals_ignore_variant(snow)
                                || block.equals_ignore_variant(snow_block)
                            {
                                chk.set_block_by_index(index, AIR_ID, None);
                                checksum = checksum.wrapping_add(block.0);
                            }
                        }
                        Ok(())
                    })?;
                }
            }
        }

        let end = Instant::now();
        let message = format!(
            "Updated {} chunks in {:.2} ms; {:.2} ns per block (checksum: {checksum})",
            self.0,
            (end - start).as_nanos() as f64 / 1_000_000.0,
            (end - start).as_nanos() as f64 / (CHUNK_VOLUME as u128 * self.0 as u128) as f64
        );
        context
            .initiator()
            .send_chat_message_async(ChatMessage::new_server_message(message))
            .await?;
        Ok(())
    }
}
