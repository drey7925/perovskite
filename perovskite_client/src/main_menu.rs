use std::cmp::Ordering;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::{ops::Deref, sync::Arc};

use crate::client_state::input::{BoundAction, Keybind, KeybindSettings};
use crate::client_state::settings::{SingleplayerEntry, Supersampling};
use crate::loading_diagram::{draw_loading_screen, LoadingProgress};
use crate::net_client::{
    AuthData, ConnectionRequest, ConnectionTarget, MAX_PROTOCOL_VERSION, MIN_PROTOCOL_VERSION,
};
use crate::vulkan::shaders::egui_adapter::set_up_fonts;
use crate::vulkan::VulkanContext;
use crate::{
    client_state::settings::GameSettings,
    vulkan::{
        game_renderer::{ConnectionState, GameLifecycle},
        VulkanWindow,
    },
};
use anyhow::Context;
use arc_swap::ArcSwap;
use directories::ProjectDirs;
use egui::{
    Align, CollapsingHeader, Color32, FontId, ImageSource, InnerResponse, Key, Layout, RichText,
    Sense, TextEdit, TextureOptions, Ui,
};
use egui_extras::{Column, TableBody};
use egui_selectable_table::{ColumnOperations, ColumnOrdering, SelectableTable};
use jiff::tz::TimeZone;
use perovskite_game_api::default_game::game_settings::DefaultGameSettings;
use rustc_hash::FxHashMap;
use tokio::sync::{oneshot, watch};
use tokio_util::sync::CancellationToken;
use vulkano::{image::SampleCount, render_pass::Subpass};
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;

#[derive(PartialEq, Eq, Debug, Copy, Clone)]
pub(crate) enum InputCapture {
    NotCapturing,
    Capturing(BoundAction),
    Captured(BoundAction, Keybind),
}

pub(crate) struct MainMenuState {
    host_field: String,
    user_field: String,
    pass_field: String,
    register_host_field: String,
    register_user_field: String,
    register_pass_field: String,
    confirm_pass_field: String,
    settings: Arc<ArcSwap<GameSettings>>,
    settings_menu_state: Option<SettingsMenuState>,
    singleplayer_wizard: Option<NewSingleplayerPopupState>,
    singleplayer_table: SelectableTable<SingleplayerEntry, SingleplayerCol, ()>,
    active_tab: MenuTab,
    active_popup: Popup,
}

static TZ: LazyLock<TimeZone> = LazyLock::new(|| TimeZone::system());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MenuTab {
    Multiplayer,
    Singleplayer,
    Settings,
}
impl MenuTab {
    fn title(&self) -> &str {
        match self {
            MenuTab::Multiplayer => "Multiplayer",
            MenuTab::Singleplayer => "Singleplayer",
            MenuTab::Settings => "Settings",
        }
    }
    const ALL: [MenuTab; 3] = [
        MenuTab::Multiplayer,
        MenuTab::Singleplayer,
        MenuTab::Settings,
    ];
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Popup {
    None,
    // Indicates the tab we were trying to switch to
    SettingsNotSaved(MenuTab),
    SettingsParseError,
    Register,
    SingleplayerWizard,
}

impl MainMenuState {
    pub(crate) fn new(settings: Arc<ArcSwap<GameSettings>>) -> Self {
        let settings_guard = settings.load();

        let active_popup = if settings_guard.internal_parsing_failure_message.is_some() {
            Popup::SettingsParseError
        } else {
            Popup::None
        };

        let mut singleplayer_table =
            SelectableTable::new(vec![SingleplayerCol::Name, SingleplayerCol::LastPlayed])
                .auto_reload(1)
                .select_full_row();
        for world in &settings_guard.singleplayer_worlds {
            singleplayer_table.add_modify_row(|_rows| Some(world.clone()));
        }

        MainMenuState {
            host_field: settings_guard.last_hostname.clone(),
            user_field: settings_guard.last_username.clone(),
            pass_field: "".to_string(),
            register_host_field: "".to_string(),
            register_user_field: "".to_string(),
            register_pass_field: "".to_string(),
            confirm_pass_field: "".to_string(),
            settings,
            settings_menu_state: None,
            active_tab: MenuTab::Multiplayer,
            active_popup,
            singleplayer_wizard: None,
            singleplayer_table,
        }
    }

    pub(crate) fn draw_ui(
        &mut self,
        egui_ctx: &egui::Context,
        game_state: &mut GameLifecycle,
        vk_ctx: Option<&VulkanWindow>,
        input_capture: &mut InputCapture,
    ) -> Option<ConnectionRequest> {
        if let GameLifecycle::Connecting(state) = game_state {
            let cancel_clicked = draw_loading_screen(egui_ctx, &state.progress.borrow());
            if cancel_clicked {
                state.cancellation.cancel();
            }
            return None;
        }

        egui::TopBottomPanel::top("top_panel").show(egui_ctx, |ui| {
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Min), |ui| {
                for tab in MenuTab::ALL {
                    ui.selectable_value(
                        &mut self.active_tab,
                        tab,
                        RichText::new(tab.title()).size(16.0),
                    );
                }
            });
        });

        egui::TopBottomPanel::bottom("bottom_panel").show(egui_ctx, |ui| {
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Min), |ui| {
                ui.small(format!(
                    "Perovskite Client v{} (protocol version {}-{})",
                    option_env!("CARGO_PKG_VERSION").unwrap_or("unknown version"),
                    MIN_PROTOCOL_VERSION,
                    MAX_PROTOCOL_VERSION
                ));
                ui.hyperlink_to(
                    "[\u{E624} github]",
                    "https://github.com/drey7925/perovskite",
                );
                ui.hyperlink_to("[\u{1F4AC} discord]", "https://discord.gg/PYFzvefHgE");
            });
        });

        let mut connection_request = egui::CentralPanel::default()
            .show(egui_ctx, |ui| {
                if !self.should_enable_main_controls(game_state) {
                    ui.disable();
                }
                if self.settings_menu_state.as_ref().is_some_and(|x| x.file_picker_open()) {
                    ui.disable();
                }

                if self.active_tab != MenuTab::Settings
                {
                    if !matches!(self.active_popup, Popup::SettingsNotSaved(_))
                    && self.settings_menu_state.as_ref().map_or(false, |x| x.has_unsaved_changes()) {
                        self.active_popup = Popup::SettingsNotSaved(self.active_tab);
                        self.active_tab = MenuTab::Settings;
                    } else {
                        self.settings_menu_state = None;
                    }
                }

                match self.active_tab {
                    MenuTab::Multiplayer => self.multiplayer_menu(ui, game_state),
                    MenuTab::Singleplayer => self.singleplayer_menu(ui, game_state),
                    MenuTab::Settings => {
                        let settings_mut = self.settings_menu_state.get_or_insert_with(|| SettingsMenuState::new(self.settings.clone()));

                        if let Some(vk_ctx) = vk_ctx {
                            if let ControlFlow::Break(true) = settings_mut.draw_settings_menu(
                                ui,
                                input_capture,
                                vk_ctx,
                                false, // this settings pane is in a tab, don't show cancel button
                            ) {
                                vk_ctx.request_recreate();
                            }
                        } else {
                            ui.visuals_mut().override_text_color = Some(Color32::WHITE);
                            ui.label(
                                "Settings menu cannot be displayed without an active Vulkan context.",
                            );
                        }
                        None
                    }
                }
            })
            .inner;

        match self.active_popup {
            Popup::None => {}
            Popup::SettingsParseError => {
                if let Some(err) = self
                    .settings
                    .load()
                    .internal_parsing_failure_message
                    .as_ref()
                {
                    egui::Window::new("Settings error").collapsible(false).show(
                    egui_ctx,
                    |ui| {
                        ui.visuals_mut().override_text_color = Some(Color32::WHITE);
                        ui.label(
                            "The settings file could not be parsed. Default settings will be used; recent servers will not be saved.",
                        );
                        ui.label(err);
                        if ui.button("OK").clicked()
                            || ui.input(|i| i.key_pressed(egui::Key::Enter))
                        {
                            self.active_popup = Popup::None;
                        }
                    },
                );
                }
            }
            Popup::SettingsNotSaved(next) => {
                egui::Window::new("Unsaved settings")
                    .collapsible(false)
                    .show(egui_ctx, |ui| {
                        ui.visuals_mut().override_text_color = Some(Color32::WHITE);
                        ui.label("Settings were modified. Do you want to save them?");
                        ui.horizontal(|ui| {
                            if ui.button("Save").clicked()
                                || ui.input(|i| i.key_pressed(egui::Key::Enter))
                            {
                                if save_settings(
                                    vk_ctx.as_ref().map(|x| x.context()),
                                    &self.settings,
                                    &mut self.settings_menu_state.take().unwrap().prospective,
                                ) {
                                    if let Some(vk_ctx) = vk_ctx {
                                        vk_ctx.request_recreate();
                                    }
                                }
                                self.settings_menu_state = None;
                                self.active_popup = Popup::None;
                                self.active_tab = next;
                            }
                            if ui.button("Discard").clicked() {
                                self.settings_menu_state = None;
                                self.active_popup = Popup::None;
                                self.active_tab = next;
                            }
                            if ui.button("Back to editing").clicked() {
                                self.active_popup = Popup::None;
                            }
                        })
                    });
            }
            Popup::Register => {
                self.render_register_popup(egui_ctx, game_state, &mut connection_request);
            }
            Popup::SingleplayerWizard => {
                let state = self.singleplayer_wizard.get_or_insert_with(|| {
                    NewSingleplayerPopupState::new(
                        self.settings.load().singleplayer_worlds_dir.clone(),
                    )
                });
                state.draw(egui_ctx);
                if let ControlFlow::Break(result) = &state.completion {
                    self.settings.rcu(|x| {
                        let mut new = (**x).clone();

                        if let Some(result) = result {
                            log::info!("New singleplayer world created at {}", result.display());
                            let ts = jiff::Timestamp::now();
                            let new_entry = SingleplayerEntry {
                                name: result
                                    .file_name()
                                    .map(|x| x.to_string_lossy().to_string())
                                    .unwrap_or_else(|| result.to_string_lossy().to_string()),
                                last_played: Some(ts),
                                path: result.to_path_buf(),
                            };
                            new.singleplayer_worlds.push(new_entry);
                        } else {
                            log::warn!("No new singleplayer world created.");
                        }
                        new
                    });
                    let new_settings = self.settings.load();
                    if let Err(e) = new_settings.save_to_disk() {
                        log::error!("Failure saving settings: {}", e);
                    }
                    self.active_popup = Popup::None;
                    self.singleplayer_wizard = None;
                    self.singleplayer_table.clear_all_rows();
                    for world in &new_settings.singleplayer_worlds {
                        self.singleplayer_table
                            .add_modify_row(|_rows| Some(world.clone()));
                    }
                    self.singleplayer_table.recreate_rows();
                }
            }
        };

        match game_state {
            GameLifecycle::MainMenu => {}
            GameLifecycle::Connecting(_) => {
                // Handled above by the full-screen loading diagram.
            }
            GameLifecycle::Error(e) => {
                let message = e.to_string();
                let causes: Vec<_> = e.chain().map(|e| format!("> {e}")).collect();
                let backtrace = e.backtrace().to_string();
                let gpu_info = vk_ctx
                    .map(|ctx| ctx.gpu_debug())
                    .unwrap_or_else(|| "(headless / no Vulkan context)".to_string());
                egui::Window::new("Connection error")
                    .collapsible(false)
                    .show(egui_ctx, |ui| {
                        ui.visuals_mut().override_text_color = Some(Color32::WHITE);
                        let message_first_line = match message.split_once("\n") {
                            Some((first_line, _)) => first_line,
                            None => message.as_str(),
                        };
                        ui.label(message_first_line);
                        ui.collapsing("Details:", |ui| {
                            let mut details = format!(
                                "\n{}\n\nCause:\n{}\n\n Backtrace:\n{}\n\nGPU info:\n{}",
                                message,
                                causes.join("\n"),
                                backtrace,
                                gpu_info
                            );
                            egui::ScrollArea::vertical()
                                .max_height(320.0)
                                .show(ui, |ui| {
                                    TextEdit::multiline(&mut details).show(ui);
                                });
                            if ui.button("Copy to clipboard").clicked() {
                                ui.ctx().copy_text(details);
                            }
                        });
                        if ui.button("OK").clicked()
                            || ui.input(|i| i.key_pressed(Key::Enter) || i.key_pressed(Key::Escape))
                        {
                            *game_state = GameLifecycle::MainMenu;
                        }
                    });
            }
            GameLifecycle::Active(_) => {
                egui::Window::new("Connection error")
                    .collapsible(false)
                    .show(egui_ctx, |ui| {
                        ui.visuals_mut().override_text_color = Some(Color32::WHITE);
                        ui.label(
                            "Game is active. This message should not appear (please file a bug)",
                        );
                    });
            }
        }

        connection_request
    }

    fn render_register_popup(
        &mut self,
        egui_ctx: &egui::Context,
        game_state: &mut GameLifecycle,
        connection_request: &mut Option<ConnectionRequest>,
    ) {
        egui::Window::new("Register new account").show(egui_ctx, |ui| {
            ui.visuals_mut().override_text_color = Some(Color32::WHITE);
            ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
                let label = ui.label("Server address: ");
                let editor = TextEdit::singleline(&mut self.register_host_field);
                ui.add(editor).labelled_by(label.id);
            });
            ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
                let label = ui.label("Username: ");
                let editor = TextEdit::singleline(&mut self.register_user_field);
                ui.add(editor).labelled_by(label.id);
            });

            ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
                let label = ui.label("Password: ");
                let editor = TextEdit::singleline(&mut self.register_pass_field).password(true);
                ui.add(editor).labelled_by(label.id);
            });
            ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
                let label = ui.label("Confirm password: ");
                let editor = TextEdit::singleline(&mut self.confirm_pass_field).password(true);
                ui.add(editor).labelled_by(label.id);
            });
            if password_has_special_chars(self.register_pass_field.trim()) {
                ui.colored_label(Color32::LIGHT_RED, textwrap::dedent("
                    Warning: Password contains special characters.
                    This is not recommended because special characters might be encoded inconsistently on different systems.").trim());
            }
            if self.register_pass_field.trim() != self.confirm_pass_field.trim() {
                ui.colored_label(Color32::LIGHT_RED, "Passwords do not match.");
            }

            let enable_button = !self.register_host_field.trim().is_empty()
                && !self.register_user_field.trim().is_empty()
                && !self.register_pass_field.trim().is_empty()
                && self.register_pass_field.trim() == self.confirm_pass_field.trim();

            let register_button = egui::Button::new("Register");
            if ui.add_enabled(enable_button, register_button).clicked() {
                self.active_popup = Popup::None;

                   self.settings.rcu(|x| {
                        let mut new = (**x).clone();
                        new.last_hostname = self.register_host_field.trim().to_string();
                        new.last_username = self.register_user_field.trim().to_string();
                        new.push_hostname(self.register_host_field.trim().to_string());
                        new
                    });
                    let new_settings = self.settings.load();
                    if let Err(e) = new_settings.save_to_disk() {
                        log::error!("Failure saving settings: {}", e);
                    }
                    let (state, settings) = make_connection_request(
                        ConnectionTarget::Grpc { host: self.register_host_field.trim().to_string() },
                        AuthData::OpaqueRegister {
                            user: self.register_user_field.trim().to_string(),
                            pass: self.register_pass_field.trim().to_string(),
                        },
                    );
                    *game_state = GameLifecycle::Connecting(state);
                    *connection_request = Some(settings);
                    self.pass_field.clear();
                    self.register_pass_field.clear();
                    self.confirm_pass_field.clear();
                }

            let cancel_button = egui::Button::new("Cancel");
            if ui.add(cancel_button).clicked() || ui.input(|x| x.key_pressed(egui::Key::Escape)) {
                self.active_popup = Popup::None;
                self.register_pass_field.clear();
                self.confirm_pass_field.clear();
            }
        });
    }

    fn multiplayer_menu(
        &mut self,
        ui: &mut egui::Ui,
        game_state: &mut GameLifecycle,
    ) -> Option<ConnectionRequest> {
        let mut conn_request = None;

        ui.visuals_mut().override_text_color = Some(Color32::WHITE);
        if cfg!(debug_assertions) {
            ui.label(
                RichText::new("Debug binary; will be unplayably slow.\nRecompile with --release!")
                    .color(Color32::RED)
                    .size(16.0)
                    .strong(),
            );
        }

        ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
            let label = ui.label("Server address: ");
            let editor = TextEdit::singleline(&mut self.host_field);
            ui.add(editor).labelled_by(label.id);
        });

        ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
            let label = ui.label("Recent servers: ");
            egui::ComboBox::from_id_salt(label.id)
                .selected_text("Select...")
                .width(256.0)
                .show_ui(ui, |ui| {
                    let mut fake_selectable = self.host_field.clone();
                    ui.selectable_value(&mut fake_selectable, "select".to_string(), "Select...");
                    let settings = self.settings.load();
                    for server in settings.previous_servers.iter().rev() {
                        ui.selectable_value(&mut self.host_field, server.clone(), server);
                    }
                });
        });

        ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
            let label = ui.label("Username: ");
            let editor = TextEdit::singleline(&mut self.user_field);
            ui.add(editor).labelled_by(label.id);
        });
        ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
            let label = ui.label("Password: ");
            let editor = TextEdit::singleline(&mut self.pass_field).password(true);
            ui.add(editor).labelled_by(label.id);
        });

        ui.with_layout(egui::Layout::left_to_right(egui::Align::Min), |ui| {
            let connect_button = egui::Button::new("Connect");
            let connect_enabled = matches!(game_state, GameLifecycle::MainMenu);
            let button_response = ui.add_enabled(connect_enabled, connect_button);
            if button_response.clicked()
                || (connect_enabled && ui.input(|i| i.key_pressed(egui::Key::Enter)))
            {
                self.settings.rcu(|x| {
                    let old = x.clone();
                    let mut new = GameSettings {
                        last_hostname: self.host_field.trim().to_string(),
                        last_username: self.user_field.trim().to_string(),
                        ..old.deref().clone()
                    };
                    new.push_hostname(self.host_field.trim().to_string());
                    new
                });
                if let Err(e) = self.settings.load().save_to_disk() {
                    log::error!("Failure saving settings: {}", e);
                }
                let (state, settings) = make_connection_request(
                    ConnectionTarget::Grpc {
                        host: self.host_field.trim().to_string(),
                    },
                    AuthData::OpaqueLogin {
                        user: self.user_field.trim().to_string(),
                        pass: self.pass_field.trim().to_string(),
                    },
                );
                self.pass_field.clear();
                *game_state = GameLifecycle::Connecting(state);
                conn_request = Some(settings);
            }
            let register_button = egui::Button::new("Register New Account");

            if ui.add(register_button).clicked() {
                self.register_host_field = self.host_field.clone();
                self.register_user_field = self.user_field.clone();
                self.register_pass_field = std::mem::take(&mut self.pass_field);
                self.active_popup = Popup::Register;
            }
        });
        conn_request
    }

    fn singleplayer_menu(
        &mut self,
        ui: &mut Ui,
        game_state: &mut GameLifecycle,
    ) -> Option<ConnectionRequest> {
        let selected = self.singleplayer_table.get_selected_rows();
        let selected = if selected.len() == 1 {
            Some(selected[0].row_data.clone())
        } else {
            None
        };

        let mut request = None;

        ui.horizontal(|ui| {
            if ui.button("New").clicked() {
                self.active_popup = Popup::SingleplayerWizard;
            }
            match &selected {
                Some(selected) => {
                    if ui.button("Start Game").clicked()
                        || ui.input(|i| i.key_pressed(egui::Key::Enter))
                    {
                        request = Some(selected.clone());
                    }
                }
                None => {
                    ui.add_enabled(false, egui::Button::new("Start Game"));
                }
            }
        });

        let _ = ui.memory_mut(|mem| {
            mem.data
                .remove_temp::<SingleplayerEntry>(sp_double_clicked_row_id())
        });

        let total_width = ui.available_width();
        self.singleplayer_table.show_ui(ui, |table| {
            table
                .drag_to_scroll(false)
                .striped(true)
                .resizable(false)
                .cell_layout(Layout::left_to_right(Align::Center))
                .auto_shrink([false, false])
                .id_salt("singleplayer_table")
                .column(Column::exact(total_width - 240.0))
                .column(Column::exact(240.0))
        });

        if let Some(double_click) = ui.memory_mut(|mem| {
            mem.data
                .get_temp::<SingleplayerEntry>(sp_double_clicked_row_id())
        }) {
            request = Some(double_click.clone());
        }

        if let Some(request) = request {
            self.settings.rcu(|x| {
                let mut new = (**x).clone();
                let time = jiff::Timestamp::now();
                if let Ok(request_path) = std::path::absolute(&request.path) {
                    log::info!("Double-clicked world at path: {}", request_path.display());
                    for entry in new.singleplayer_worlds.iter_mut() {
                        if let Ok(entry_path) = std::path::absolute(&entry.path) {
                            log::info!(
                                "Comparing world path: {} {}",
                                entry_path.display(),
                                request_path.display()
                            );
                            if entry_path == request_path {
                                entry.last_played = Some(time);
                            }
                        }
                    }
                }
                new
            });
            let new_settings = self.settings.load();
            if let Err(e) = new_settings.save_to_disk() {
                log::error!("Failure saving settings: {}", e);
            }
            self.singleplayer_table.clear_all_rows();
            for world in &new_settings.singleplayer_worlds {
                self.singleplayer_table
                    .add_modify_row(|_rows| Some(world.clone()));
            }
            self.singleplayer_table.recreate_rows();

            let (state, settings) = make_connection_request(
                ConnectionTarget::SingleplayerInProcess {
                    dir: request.path.clone(),
                },
                AuthData::InsecureNoAuth {
                    // todo: plumb superuser permissions to the singleplayer user.
                    user: "singleplayer".to_string(),
                },
            );
            *game_state = GameLifecycle::Connecting(state);
            Some(settings)
        } else {
            None
        }
    }

    fn should_enable_main_controls(&self, game_state: &GameLifecycle) -> bool {
        matches!(game_state, GameLifecycle::MainMenu) && self.active_popup == Popup::None
    }
}

pub(crate) struct MainMenu {
    egui_gui: egui_winit_vulkano::Gui,
    state: MainMenuState,
}

impl MainMenu {
    pub(crate) fn new(
        ctx: &VulkanWindow,
        event_loop: &ActiveEventLoop,
        settings: Arc<ArcSwap<GameSettings>>,
    ) -> MainMenu {
        let gui_config = egui_winit_vulkano::GuiConfig {
            allow_srgb_render_target: true,
            is_overlay: true,
            samples: SampleCount::Sample1,
        };
        let mut egui_gui = egui_winit_vulkano::Gui::new_with_subpass(
            event_loop,
            ctx.swapchain().surface().clone(),
            ctx.clone_graphics_queue(),
            Subpass::from(ctx.ui_renderpass().unwrap(), 0)
                .context("Could not find subpass 0")
                .unwrap(),
            ctx.swapchain().image_format(),
            gui_config,
        );
        set_up_fonts(&mut egui_gui.egui_ctx);
        let mut style = (*egui_gui.egui_ctx.style()).clone();
        style
            .text_styles
            .insert(egui::TextStyle::Body, FontId::proportional(16.0));
        egui_gui.egui_ctx.set_style(style);
        egui_extras::install_image_loaders(&egui_gui.egui_ctx);

        MainMenu {
            egui_gui,
            state: MainMenuState::new(settings),
        }
    }

    pub(crate) fn draw<L>(
        &mut self,
        ctx: &mut VulkanWindow,
        game_state: &mut GameLifecycle,
        builder: &mut crate::vulkan::CommandBufferBuilder<L>,
        input_capture: &mut InputCapture,
    ) -> Option<ConnectionRequest> {
        self.egui_gui.begin_frame();
        let result = self.state.draw_ui(
            &self.egui_gui.egui_ctx,
            game_state,
            Some(ctx),
            input_capture,
        );
        let secondary = self
            .egui_gui
            .draw_on_subpass_image([ctx.window_size().0, ctx.window_size().1]);

        builder.execute_commands(secondary).unwrap();
        result
    }
    pub(crate) fn update(&mut self, event: &WindowEvent) {
        self.egui_gui.update(event);
    }
}

fn password_has_special_chars(password: &str) -> bool {
    password.chars().any(|x| !x.is_ascii_graphic())
}

fn make_connection_request(
    target: ConnectionTarget,
    auth_data: AuthData,
) -> (ConnectionState, ConnectionRequest) {
    let host = match &target {
        ConnectionTarget::Grpc { host, .. } => host.clone(),
        _ => "[singleplayer]".to_string(),
    };
    let progress = watch::channel(LoadingProgress::new(host));
    let result = oneshot::channel();
    let cancellation = CancellationToken::new();

    let state = ConnectionState {
        progress: progress.1,
        result: result.1,
        cancellation: cancellation.clone(),
        drop_guard: Some(cancellation.clone().drop_guard()),
    };
    let request = ConnectionRequest {
        target,
        auth_data,
        progress: progress.0,
        result: result.0,
        cancellation,
    };
    (state, request)
}

enum FolderPicker {
    CacheFolder,
    SingleplayerFolder,
}

pub(crate) struct SettingsMenuState {
    old: Arc<ArcSwap<GameSettings>>,
    prospective: GameSettings,
    active_folder_picker: Option<(
        FolderPicker,
        tokio::task::JoinHandle<Option<rfd::FileHandle>>,
    )>,
}
impl SettingsMenuState {
    pub(crate) fn new(settings: Arc<ArcSwap<GameSettings>>) -> Self {
        let mut prospective = (**settings.load()).clone();
        match prospective.audio.fill_audio_devices() {
            Ok(_) => {}
            Err(e) => {
                log::error!("Failure loading audio devices: {}", e);
                prospective.audio.output_devices.clear();
                prospective
                    .audio
                    .output_devices
                    .push("[No devices]".to_string());
            }
        };

        Self {
            prospective,
            old: settings,
            active_folder_picker: None,
        }
    }

    pub(crate) fn has_unsaved_changes(&self) -> bool {
        self.prospective != **self.old.load()
    }
    /// Returns true if the swapchain should be recreated.
    pub(crate) fn draw_settings_menu(
        &mut self,
        ui: &mut egui::Ui,
        input_capture: &mut InputCapture,
        vk_ctx: &VulkanContext,
        show_cancel_button: bool,
    ) -> ControlFlow<bool, ()> {
        if self.active_folder_picker.is_some() {
            ui.disable();
        }

        let mut result = ControlFlow::Continue(());
        let old_settings = (**self.old.load()).clone();
        ui.label("Mouse over the name of a setting to view its description.");
        if self.prospective.internal_parsing_failure_message.is_some() {
            ui.label(
                "Warning: Settings file is corrupt; saving will overwrite with default settings.",
            );
        }
        egui::ScrollArea::vertical()
            .max_height(ui.available_height() - 16.0)
            .show(ui, |ui| {
                CollapsingHeader::new("Input settings")
                    .default_open(true)
                    .show(ui, |ui| {
                        draw_input_settings(
                            ui,
                            &old_settings,
                            &mut self.prospective,
                            input_capture,
                        );
                    });

                CollapsingHeader::new("Display settings")
                    .default_open(true)
                    .show(ui, |ui| {
                        draw_display_settings(ui, &old_settings, &mut self.prospective);
                    });
                CollapsingHeader::new("Render settings")
                    .default_open(true)
                    .show(ui, |ui| {
                        draw_render_settings(ui, &old_settings, &mut self.prospective, vk_ctx);
                    });
                CollapsingHeader::new("Audio settings")
                    .default_open(true)
                    .show(ui, |ui| {
                        draw_audio_settings(ui, &old_settings, &mut self.prospective);
                    });
                CollapsingHeader::new("Game folders")
                    .default_open(false)
                    .show(ui, |ui| {
                        self.draw_folder_settings(ui, &old_settings);
                    });
                CollapsingHeader::new("Build info")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(BUILD_INFO));
                        if ui.button("Copy to clipboard").clicked() {
                            ui.ctx().copy_text(BUILD_INFO.to_string());
                        }
                    });
            });
        ui.with_layout(Layout::left_to_right(egui::Align::Min), |ui| {
            let save_button = egui::Button::new("Save");
            if ui.add(save_button).clicked() {
                result = ControlFlow::Break(save_settings(
                    Some(vk_ctx),
                    &self.old,
                    &mut self.prospective,
                ));
            }
            let revert_button = egui::Button::new("Revert");
            if ui.add(revert_button).clicked() {
                self.prospective = old_settings.clone();
            }
            if show_cancel_button {
                let cancel_button = egui::Button::new("Cancel");
                if ui.add(cancel_button).clicked() {
                    result = ControlFlow::Break(false);
                }
            }
        });
        result
    }

    pub(crate) fn file_picker_open(&self) -> bool {
        self.active_folder_picker.is_some()
    }

    fn draw_folder_settings(&mut self, ui: &mut Ui, old: &GameSettings) {
        if let Some((folder, task)) = self.active_folder_picker.as_mut() {
            if task.is_finished() {
                // This is incredibly messy, and a reflection of the fact that I started this
                // project, and locked in a bunch of design decisions, before I really understood
                // async and runtimes. We're on the main thread, which at the time of writing should
                // be driven synchronously and/or with the OS-provided event loop, not a tokio event
                // loop. However, this may change at some point in the future.
                //
                // While there's a fun angle toward trying a single-threaded tokio runtime in this
                // project someday, that's pretty unlikely because of how deep the issues run.
                //
                // For now, we are assured that when we are in a menu, we have a handle to the tokio
                // runtime.
                let result = tokio::task::block_in_place(|| {
                    tokio::runtime::Handle::current().block_on(task)
                });
                if let Ok(Some(path)) = result {
                    match folder {
                        FolderPicker::CacheFolder => {
                            self.prospective.cache_dir = path.path().to_path_buf()
                        }
                        FolderPicker::SingleplayerFolder => {
                            self.prospective.singleplayer_worlds_dir = path.path().to_path_buf()
                        }
                    }
                } else {
                    log::error!("Folder picker failed for cache: {result:?}");
                }
                self.active_folder_picker = None;
            }
        }

        let config_dir = self
            .prospective
            .project_dirs
            .as_ref()
            .map(ProjectDirs::config_dir);
        const TEXT_SIZE: egui::Vec2 = egui::Vec2::new(256.0, 0.0);
        egui::Grid::new("folders_grid")
            .num_columns(3)
            .spacing([40.0, 4.0])
            .striped(true)
            .show(ui, |ui| {
                ui.label("Settings");
                ui.add(
                    TextEdit::singleline(
                        &mut config_dir
                            .map(|p| p.display().to_string())
                            .unwrap_or("???".to_string())
                            // make immutable textbuffer for egui
                            .as_str(),
                    )
                    .min_size(TEXT_SIZE),
                );
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(config_dir.is_some(), egui::Button::new("📁"))
                        .clicked()
                    {
                        if let Some(dir) = &config_dir {
                            let _ = open::that_detached(dir);
                        }
                    };
                });
                ui.end_row();

                ui.label(rt("Cache", &old.cache_dir, &self.prospective.cache_dir));
                let mut cache_string = self.prospective.cache_dir.to_string_lossy().into_owned();
                if ui
                    .add(TextEdit::singleline(&mut cache_string).min_size(TEXT_SIZE))
                    .changed()
                {
                    self.prospective.cache_dir = PathBuf::from(cache_string);
                };

                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new("📁"))
                        .on_hover_text("Open...")
                        .clicked()
                    {
                        let _ = open::that_detached(&self.prospective.cache_dir);
                    };
                    if ui
                        .add(egui::Button::new("🔎"))
                        .on_hover_text("Browse...")
                        .clicked()
                    {
                        let task = tokio::spawn(rfd::AsyncFileDialog::new().pick_folder());
                        self.active_folder_picker = Some((FolderPicker::CacheFolder, task));
                    };
                });
                ui.end_row();

                ui.label(rt(
                    "Singleplayer worlds",
                    &old.singleplayer_worlds_dir,
                    &self.prospective.singleplayer_worlds_dir,
                ));
                let mut cache_string = self
                    .prospective
                    .singleplayer_worlds_dir
                    .to_string_lossy()
                    .into_owned();
                if ui
                    .add(TextEdit::singleline(&mut cache_string).min_size(TEXT_SIZE))
                    .changed()
                {
                    self.prospective.singleplayer_worlds_dir = PathBuf::from(cache_string);
                };

                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new("📁"))
                        .on_hover_text("Open...")
                        .clicked()
                    {
                        let _ = open::that_detached(&self.prospective.singleplayer_worlds_dir);
                    };
                    if ui
                        .add(egui::Button::new("🔎"))
                        .on_hover_text("Browse...")
                        .clicked()
                    {
                        let task = tokio::spawn(rfd::AsyncFileDialog::new().pick_folder());
                        self.active_folder_picker = Some((FolderPicker::SingleplayerFolder, task));
                    };
                });
                ui.end_row();
            });
    }
}

fn save_settings(
    vk_ctx: Option<&VulkanContext>,
    dst: &ArcSwap<GameSettings>,
    new: &GameSettings,
) -> bool {
    let new = dst.rcu(|x| {
        let mut new = new.clone();
        new.previous_servers = x.previous_servers.clone();
        new.singleplayer_worlds = x.singleplayer_worlds.clone();
        new.generation += 1;
        new
    });
    if let Err(e) = new.save_to_disk() {
        log::error!("Failure saving settings: {}", e);
    }
    if let Some(vk_ctx) = vk_ctx {
        new.render.build_global_config(vk_ctx) != dst.load().render.build_global_config(vk_ctx)
    } else {
        false
    }
}

fn rt<T: PartialEq>(label: &str, before: &T, after: &T) -> RichText {
    if before == after {
        RichText::new(label)
    } else {
        RichText::new(label).color(Color32::from_rgb(0, 255, 255))
    }
}

fn rto<T: PartialOrd>(label: &str, before: &T, after: &T) -> RichText {
    match after.partial_cmp(before) {
        Some(Ordering::Equal) => RichText::new(label),
        Some(Ordering::Greater) => {
            RichText::new(format!("{label}↑")).color(Color32::from_rgb(0, 255, 255))
        }
        Some(Ordering::Less) => {
            RichText::new(format!("{label}↓")).color(Color32::from_rgb(0, 255, 255))
        }
        None => RichText::new(label).color(Color32::from_rgb(0, 255, 255)),
    }
}

fn draw_input_settings(
    ui: &mut Ui,
    old: &GameSettings,
    new: &mut GameSettings,
    input_capture: &mut InputCapture,
) -> InnerResponse<()> {
    const CAMERA_SENSITIVITY_HOVER_TEXT: &str =
        "How sensitive the camera is. Higher values are more sensitive.";
    const INVERSE_SCROLL_SENSITIVITY_HOVER_TEXT: &str = "How many pixels of scrolling correspond to one slot in the hotbar. Higher values mean lower sensitivity.";

    egui::Grid::new("input_grid")
        .num_columns(4)
        .spacing([40.0, 4.0])
        .striped(true)
        .show(ui, |ui| {
            ui.label(rto(
                "Camera sensitivity",
                &old.input.camera_sensitivity,
                &new.input.camera_sensitivity,
            ))
            .on_hover_text(CAMERA_SENSITIVITY_HOVER_TEXT);
            ui.add(egui::Slider::new(
                &mut new.input.camera_sensitivity,
                0.01..=1.0,
            ))
            .on_hover_text(CAMERA_SENSITIVITY_HOVER_TEXT);
            ui.end_row();
            ui.label(rto(
                "Inverse scroll sensitivity",
                &old.input.scroll_inverse_sensitivity,
                &new.input.scroll_inverse_sensitivity,
            ))
            .on_hover_text(INVERSE_SCROLL_SENSITIVITY_HOVER_TEXT);
            ui.add(egui::Slider::new(
                &mut new.input.scroll_inverse_sensitivity,
                20..=400,
            ))
            .on_hover_text(INVERSE_SCROLL_SENSITIVITY_HOVER_TEXT);
            ui.end_row();

            if let InputCapture::Captured(action, keybind) = input_capture {
                new.input.set(*action, *keybind);
                *input_capture = InputCapture::NotCapturing;
            }

            let mut counts = FxHashMap::default();
            for action in BoundAction::ALL {
                *counts.entry(new.input.get(*action)).or_insert(0) += 1;
            }

            for action in BoundAction::ALL {
                ui.label(rt(
                    action.user_friendly_name(),
                    &old.input.get(*action),
                    &new.input.get(*action),
                ))
                .on_hover_text(action.tooltip());

                let button_text = if *input_capture == InputCapture::Capturing(*action) {
                    "...".to_string()
                } else {
                    new.input.get(*action).to_ui_string()
                };

                let formatted_button =
                    if counts.get(&new.input.get(*action)).is_some_and(|&x| x > 1) {
                        RichText::new(button_text).color(Color32::from_rgb(255, 128, 0))
                    } else {
                        RichText::new(button_text)
                    };

                if ui
                    .button(formatted_button)
                    .on_hover_text(action.tooltip())
                    .clicked()
                {
                    *input_capture = InputCapture::Capturing(*action);
                }

                if ui.button("Reset").on_hover_text(action.tooltip()).clicked() {
                    let default = KeybindSettings::default().get(*action);
                    new.input.set(*action, default);
                }

                ui.end_row();
            }
        })
}

fn draw_display_settings(ui: &mut Ui, old: &GameSettings, new: &mut GameSettings) {
    const HOVER_MENU_ON_BOTTOM_PANEL_HOVER_TEXT: &str = "When checked, the hover menu (interact options, hover text, etc) is on the bottom of the screen. If unchecked, make a popup near the middle of the screen instead.";
    egui::Grid::new("display_grid")
        .num_columns(2)
        .spacing([40.0, 4.0])
        .striped(true)
        .show(ui, |ui| {
            ui.label(rt(
                "Hover menu on bottom panel",
                &old.display.hover_text_on_bottom_panel,
                &new.display.hover_text_on_bottom_panel,
            ))
            .on_hover_text(HOVER_MENU_ON_BOTTOM_PANEL_HOVER_TEXT);
            ui.add(egui::Checkbox::new(
                &mut new.display.hover_text_on_bottom_panel,
                "Enable",
            ))
            .on_hover_text(HOVER_MENU_ON_BOTTOM_PANEL_HOVER_TEXT);
            ui.end_row();
        });
}

fn draw_render_settings(
    ui: &mut Ui,
    old: &GameSettings,
    new: &mut GameSettings,
    vk_ctx: &VulkanContext,
) {
    const MESH_THREADS_HOVER_TEXT: &str =
        "Mesh threads convert preprocessed chunk data into 3D meshes that can be rendered.";
    const PRE_MESH_THREADS_HOVER_TEXT: &str =
        "Pre-mesh threads compute lighting and prepare neighbor data as input to mesh threads.";
    const SCALE_INVENTORY_HOVER_TEXT: &str = "When on a high-density display, whether to make inventory tiles larger based on the display's scale.";
    const FOV_HOVER_TEXT: &str = "The field of view. Higher values give a wider view.";
    const RENDER_DISTANCE_HOVER_TEXT: &str = "How many chunks away to load and render.";
    const TERRAIN_PREVIEW_HOVER_TEXT: &str =
        "Whether to render the terrain preview for chunks that are not currently loaded. May have small visual artifacts, and may be weird if the mapgen changes over time.";
    const MINIMAP_HOVER_TEXT: &str = "Show a minimap on the screen. This feature is a work in progress, and its exact appearance is subject to change.";
    const HDR_HOVER_TEXT: &str = "HDR effects (lens flares, light bloom)";
    const HDR_BLOOM_STRENGTH_HOVER_TEXT: &str = "Relative strength of the HDR bloom effect.";
    const HDR_BLOOM_SIZE_HOVER_TEXT: &str = "Relative size of the HDR bloom effect.";
    const HDR_LENS_FLARE_STRENGTH_HOVER_TEXT: &str = "Relative strength of lens flares.";
    const ON_DEMAND_RAYTRACING_HOVER_TEXT: &str = "If enabled, raytracing data is only uploaded for the current area, on demand when [TBD key] is pressed. This may improve usability on older or integrated GPUs that lag during data uploads, allowing raytraced screenshots to be taken, at the expense of realtime raytracing experience.";
    const FORCE_PRIMARY_RAYTRACING_HOVER_TEXT: &str = "If enabled, force the main view of the scene (not just the reflections) to use the raytracer. At the moment, this provides worse performance/quality and is intended for debugging.";
    const RAYTRACER_DEBUGGING_HOVER_TEXT: &str = "If enabled, inverts colors on non-raytraced geometry and shows low-level details about the BVH directly in the output. Only applicable if raytracing is enabled.";
    const SPECULAR_DOWNSAMPLING_HOVER_TEXT: &str = "Specular reflection downsampling factor. Higher values improve performance at the expense of visual quality. Only applicable if raytracing is enabled.";
    const SUPERSAMPLING_HOVER_TEXT: &str =
        "Smooths edges of geometry and textures, at the expense of performance.";
    const APPROX_GAUSSIAN_BLIT_HOVER_TEXT: &str =
        "Uses a more complex kernel to smooth the image when supersampling is enabled. Some glitches and bugs may result.";
    const DEBUG_SHOW_INVISIBLE_AA_BOXES_HOVER_TEXT: &str =
        "Shows invisible tool-hit and collision-hit boxes. Restart required. Note that this only applies to blocks that have both axis-aligned render and axis-aligned physics";
    const CLAMP_GLOBAL_BRIGHTNESS_TO_ZERO_HOVER_TEXT: &str =
        "Suppresses indirect sunlight for debugging";

    egui::Grid::new("render_grid")
        .num_columns(2)
        .spacing([40.0, 4.0])
        .striped(true)
        .show(ui, |ui| {
            ui.label(rto("Mesh threads", &old.render.num_mesh_workers, &new.render.num_mesh_workers))
                .on_hover_text(MESH_THREADS_HOVER_TEXT);
            ui.add(
                egui::Slider::new(
                    &mut new.render.num_mesh_workers,
                    1..=8,
                )
                    .suffix(" threads"),
            )
                .on_hover_text(MESH_THREADS_HOVER_TEXT);
            ui.end_row();

            ui.label(rto("Pre-mesh threads", &old.render.num_neighbor_propagators, &new.render.num_neighbor_propagators)).on_hover_text(PRE_MESH_THREADS_HOVER_TEXT);
            ui.add(
                egui::Slider::new(
                    &mut new
                        .render
                        .num_neighbor_propagators,
                    1..=8,
                )
                    .suffix(" threads"),
            )
                .on_hover_text(PRE_MESH_THREADS_HOVER_TEXT);
            ui.end_row();

            // TODO: Re-implement the placement guide in a less obtrusive manner
            // before re-enabling.
            //
            // ui.label("Show placement guide");
            // ui.checkbox(
            //     &mut self.prospective_settings.render.show_placement_guide,
            //     "Enable",
            // );
            // ui.end_row();

            let mut preferred_gpu_label = rt("Preferred GPU", &old.render.preferred_gpu, &new.render.preferred_gpu);
            let mut gpu_hover_text = "The GPU to use, if available";
            if (!new.render.preferred_gpu.is_empty())
                && (new.render.preferred_gpu != vk_ctx.current_gpu_name())
            {
                preferred_gpu_label = preferred_gpu_label.italics();
                gpu_hover_text = "The GPU to use, if available. Changes apply after program restart (login/logout is not enough)";
            }

            let gpu_label = ui.label(preferred_gpu_label).on_hover_text(gpu_hover_text);
            let selected_gpu = if new.render.preferred_gpu.is_empty() {
                "Select..."
            } else {
                &new.render.preferred_gpu
            };
            let mut preferred_gpu = new.render.preferred_gpu.clone();
            egui::ComboBox::from_id_salt(gpu_label.id)
                .selected_text(selected_gpu)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut preferred_gpu, String::new(), "No preference");
                    for gpu in vk_ctx.all_gpus() {
                        ui.selectable_value(
                            &mut preferred_gpu,
                            gpu.to_string(),
                            gpu.to_string(),
                        );
                    }
                })
                .response
                .on_hover_text(gpu_hover_text);
            new.render.preferred_gpu = preferred_gpu;
            ui.end_row();

            ui.label(rt("Scale inventory at high DPI", &old.render.scale_inventories_with_high_dpi, &new.render.scale_inventories_with_high_dpi)).on_hover_text(SCALE_INVENTORY_HOVER_TEXT);
            ui.checkbox(
                &mut new
                    .render
                    .scale_inventories_with_high_dpi,
                "Enable",
            )
                .on_hover_text(SCALE_INVENTORY_HOVER_TEXT);
            ui.end_row();

            ui.label(rto("FOV", &old.render.fov_degrees, &new.render.fov_degrees)).on_hover_text(FOV_HOVER_TEXT);
            ui.add(
                egui::Slider::new(&mut new.render.fov_degrees, 30.0..=170.0)
                    .suffix("°"),
            )
                .on_hover_text(FOV_HOVER_TEXT);
            ui.end_row();
            ui.label(rto("Render distance", &old.render.render_distance, &new.render.render_distance)).on_hover_text(RENDER_DISTANCE_HOVER_TEXT);
            ui.add(
                egui::Slider::new(
                    &mut new.render.render_distance,
                    10..=150,
                )
                    .suffix(" chunks"),
            )
                .on_hover_text(RENDER_DISTANCE_HOVER_TEXT);
            ui.end_row();

            ui.label(rt("Terrain preview (beta)", &old.render.enable_far_geometry, &new.render.enable_far_geometry)).on_hover_text(TERRAIN_PREVIEW_HOVER_TEXT);
            ui.add(egui::Checkbox::new(
                &mut new.render.enable_far_geometry,
                "Enabled",
            ))
                .on_hover_text(TERRAIN_PREVIEW_HOVER_TEXT);
            ui.end_row();

            ui.label(rt("Minimap (WIP)", &old.render.minimap, &new.render.minimap)).on_hover_text(MINIMAP_HOVER_TEXT);
            ui.add(egui::Checkbox::new(
                &mut new.render.minimap,
                "Enabled",
            ))
                .on_hover_text(MINIMAP_HOVER_TEXT);
            ui.end_row();

            ui.label(rt("HDR", &old.render.hdr, &new.render.hdr)).on_hover_text(HDR_HOVER_TEXT);
            ui.add(egui::Checkbox::new(
                &mut new.render.hdr,
                "Enabled",
            ))
                .on_hover_text(HDR_HOVER_TEXT);
            ui.end_row();
            ui.label(rto("HDR bloom strength", &old.render.bloom_strength, &new.render.bloom_strength)).on_hover_text(HDR_BLOOM_STRENGTH_HOVER_TEXT);
            ui.add_enabled(
                new.render.hdr,
                egui::Slider::new(&mut new.render.bloom_strength, 0.0..=4.0)
                    .suffix("x"),
            )
                .on_hover_text(HDR_BLOOM_STRENGTH_HOVER_TEXT);
            ui.end_row();
            ui.label(rto("HDR bloom size", &old.render.blur_steps, &new.render.blur_steps)).on_hover_text(HDR_BLOOM_SIZE_HOVER_TEXT);
            ui.add_enabled(
                new.render.hdr,
                egui::Slider::new(&mut new.render.blur_steps, 1..=16),
            )
                .on_hover_text(HDR_BLOOM_SIZE_HOVER_TEXT);
            ui.end_row();
            ui.label(rto("HDR lens flare strength", &old.render.lens_flare_strength, &new.render.lens_flare_strength)).on_hover_text(HDR_LENS_FLARE_STRENGTH_HOVER_TEXT);
            ui.add_enabled(
                new.render.hdr,
                egui::Slider::new(
                    &mut new.render.lens_flare_strength,
                    0.0..=4.0,
                )
                    .suffix("x"),
            )
                .on_hover_text(HDR_LENS_FLARE_STRENGTH_HOVER_TEXT);
            ui.end_row();

            let raytracing_label = if vk_ctx.raytracing_supported() {
                rt("Raytracing", &old.render.raytracing, &new.render.raytracing)
            } else {
                RichText::new("Raytracing").strikethrough()
            };
            let raytracing_hover_text = if vk_ctx.raytracing_supported() {
                "If set, enables raytracing. A powerful GPU is recommended; does not (currently) require hardware-accelerated raytracing (e.g. RTX/RDNA2)"
            } else {
                "If set, raytracing would be enabled - However this GPU is missing basic GPU features required for the raytracer (this has nothing to do with RTX/RDNA2 raytracing)"
            };
            ui.label(raytracing_label)
                .on_hover_text(raytracing_hover_text);
            ui.add(egui::Checkbox::new(
                &mut new.render.raytracing,
                "Enabled",
            ))
                .on_hover_text(raytracing_hover_text);
            ui.end_row();

            ui.label(rt("On-demand raytracing", &old.render.on_demand_raytracing, &new.render.on_demand_raytracing)).on_hover_text(ON_DEMAND_RAYTRACING_HOVER_TEXT);
            ui.add_enabled(
                new.render.raytracing,
                egui::Checkbox::new(
                    &mut new.render.on_demand_raytracing,
                    "Enabled",
                ),
            )
                .on_hover_text(ON_DEMAND_RAYTRACING_HOVER_TEXT);
            ui.end_row();
            ui.label(rt("Force primary raytrace (test only)", &old.render.force_primary_rt, &new.render.force_primary_rt)).on_hover_text(FORCE_PRIMARY_RAYTRACING_HOVER_TEXT);
            ui.add_enabled(
                new.render.raytracing,
                egui::Checkbox::new(
                    &mut new.render.force_primary_rt,
                    "Enabled",
                ),
            )
                .on_hover_text(FORCE_PRIMARY_RAYTRACING_HOVER_TEXT);
            ui.end_row();
            ui.label(rt("Raytracer debugging", &old.render.raytracer_debug, &new.render.raytracer_debug)).on_hover_text(RAYTRACER_DEBUGGING_HOVER_TEXT);
            ui.add_enabled(
                new.render.raytracing,
                egui::Checkbox::new(&mut new.render.raytracer_debug, "Enabled"),
            )
                .on_hover_text(RAYTRACER_DEBUGGING_HOVER_TEXT);
            ui.end_row();
            ui.label(rto("Specular downsampling", &old.render.raytracing_specular_downsampling, &new.render.raytracing_specular_downsampling)).on_hover_text(SPECULAR_DOWNSAMPLING_HOVER_TEXT);
            ui.add_enabled(
                new.render.raytracing,
                egui::Slider::new(
                    &mut new
                        .render
                        .raytracing_specular_downsampling,
                    1..=8,
                )
                    .suffix("x"),
            )
                .on_hover_text(SPECULAR_DOWNSAMPLING_HOVER_TEXT);
            ui.end_row();
            let ssaa_label = ui
                .label(rto("Supersampling", &old.render.supersampling.to_int(), &new.render.supersampling.to_int())).on_hover_text(SUPERSAMPLING_HOVER_TEXT);
            egui::ComboBox::from_id_salt(ssaa_label.id)
                .selected_text(match new.render.supersampling {
                    Supersampling::None => "Disabled",
                    Supersampling::X2 => "x2",
                    Supersampling::X4 => "x4",
                    Supersampling::X8 => "x8",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut new.render.supersampling,
                        Supersampling::None,
                        "Disabled",
                    );
                    ui.selectable_value(
                        &mut new.render.supersampling,
                        Supersampling::X2,
                        "x2",
                    );
                    ui.selectable_value(
                        &mut new.render.supersampling,
                        Supersampling::X4,
                        "x4",
                    );
                    ui.selectable_value(
                        &mut new.render.supersampling,
                        Supersampling::X8,
                        "x8",
                    );
                })
                .response
                .on_hover_text(SUPERSAMPLING_HOVER_TEXT);
            ui.end_row();

            ui.label(rt("Experimental supersampling kernel", &old.render.approx_gaussian_blit, &new.render.approx_gaussian_blit)).on_hover_text(APPROX_GAUSSIAN_BLIT_HOVER_TEXT);
            ui.add_enabled(
                new.render.supersampling != Supersampling::None,
                egui::Checkbox::new(
                    &mut new.render.approx_gaussian_blit,
                    "Enabled",
                ),
            )
                .on_hover_text(APPROX_GAUSSIAN_BLIT_HOVER_TEXT);
            ui.end_row();

            ui.label(rt("Debug: show invisible boxes", &old.render.debug_show_invisible_aa_boxes, &new.render.debug_show_invisible_aa_boxes)).on_hover_text(DEBUG_SHOW_INVISIBLE_AA_BOXES_HOVER_TEXT);
            ui.add(egui::Checkbox::new(
                &mut new.render.debug_show_invisible_aa_boxes,
                "Enabled",
            ))
                .on_hover_text(DEBUG_SHOW_INVISIBLE_AA_BOXES_HOVER_TEXT);
            ui.end_row();

            ui.label(rt("Debug: clamp partial sunlight to zero", &old.render.clamp_global_brightness_to_zero_debug, &new.render.clamp_global_brightness_to_zero_debug)).on_hover_text(CLAMP_GLOBAL_BRIGHTNESS_TO_ZERO_HOVER_TEXT);
            ui.add(egui::Checkbox::new(
                &mut new.render.clamp_global_brightness_to_zero_debug,
                "Enabled",
            ))
                .on_hover_text(CLAMP_GLOBAL_BRIGHTNESS_TO_ZERO_HOVER_TEXT);
            ui.end_row();
        });
}

fn draw_audio_settings(ui: &mut Ui, old: &GameSettings, new: &mut GameSettings) {
    const GLOBAL_VOLUME_HOVER_TEXT: &str = "The overall volume of the game.";
    const BACKGROUND_VOLUME_HOVER_TEXT: &str =
        "The volume of background effects (not implemented yet).";
    const SELF_VOLUME_HOVER_TEXT: &str = "The volume of sounds from your own actions.";
    const OTHER_PLAYER_VOLUME_HOVER_TEXT: &str = "The volume of sounds from other players.";
    const WORLD_VOLUME_HOVER_TEXT: &str = "The volume of sounds from the world.";
    const PREFERRED_OUTPUT_DEVICE_HOVER_TEXT: &str =
        "The output audio device to use, if available.";

    egui::Grid::new("audio_grid")
        .num_columns(2)
        .spacing([40.0, 4.0])
        .striped(true)
        .show(ui, |ui| {
            ui.label(rt(
                "Enable audio",
                &old.audio.enable_audio,
                &new.audio.enable_audio,
            ));
            ui.add(egui::Checkbox::new(&mut new.audio.enable_audio, "Enabled"));
            ui.end_row();
            ui.label(rto(
                "Global volume",
                &old.audio.volumes.global_volume,
                &new.audio.volumes.global_volume,
            ))
            .on_hover_text(GLOBAL_VOLUME_HOVER_TEXT);
            ui.add(egui::Slider::new(
                &mut new.audio.volumes.global_volume,
                0.0..=1.0,
            ))
            .on_hover_text(GLOBAL_VOLUME_HOVER_TEXT);
            ui.end_row();

            ui.label(rto(
                "Background volume",
                &old.audio.volumes.background_volume,
                &new.audio.volumes.background_volume,
            ))
            .on_hover_text(BACKGROUND_VOLUME_HOVER_TEXT);
            ui.add(egui::Slider::new(
                &mut new.audio.volumes.background_volume,
                0.0..=1.0,
            ))
            .on_hover_text(BACKGROUND_VOLUME_HOVER_TEXT);
            ui.end_row();

            ui.label(rto(
                "Self volume",
                &old.audio.volumes.self_volume,
                &new.audio.volumes.self_volume,
            ))
            .on_hover_text(SELF_VOLUME_HOVER_TEXT);
            ui.add(egui::Slider::new(
                &mut new.audio.volumes.self_volume,
                0.0..=1.0,
            ))
            .on_hover_text(SELF_VOLUME_HOVER_TEXT);
            ui.end_row();

            ui.label(rto(
                "Other player volume",
                &old.audio.volumes.other_players_volume,
                &new.audio.volumes.other_players_volume,
            ))
            .on_hover_text(OTHER_PLAYER_VOLUME_HOVER_TEXT);
            ui.add(egui::Slider::new(
                &mut new.audio.volumes.other_players_volume,
                0.0..=1.0,
            ))
            .on_hover_text(OTHER_PLAYER_VOLUME_HOVER_TEXT);
            ui.end_row();

            ui.label(rto(
                "World volume",
                &old.audio.volumes.world_volume,
                &new.audio.volumes.world_volume,
            ))
            .on_hover_text(WORLD_VOLUME_HOVER_TEXT);
            ui.add(egui::Slider::new(
                &mut new.audio.volumes.world_volume,
                0.0..=1.0,
            ))
            .on_hover_text(WORLD_VOLUME_HOVER_TEXT);
            ui.end_row();

            let output_label = ui
                .label(rt(
                    "Preferred output device",
                    &old.audio.preferred_output_device,
                    &new.audio.preferred_output_device,
                ))
                .on_hover_text(PREFERRED_OUTPUT_DEVICE_HOVER_TEXT);
            let selected_audio_device = if new.audio.preferred_output_device.is_empty() {
                "Select..."
            } else {
                &new.audio.preferred_output_device
            };
            let mut preferred_device = new.audio.preferred_output_device.clone();
            egui::ComboBox::from_id_salt(output_label.id)
                .selected_text(selected_audio_device)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut preferred_device, String::new(), "No preference");
                    for device in &new.audio.output_devices {
                        ui.selectable_value(
                            &mut preferred_device,
                            device.to_string(),
                            device.to_string(),
                        );
                    }
                })
                .response
                .on_hover_text(PREFERRED_OUTPUT_DEVICE_HOVER_TEXT);
            new.audio.preferred_output_device = preferred_device;
            ui.end_row();
        });
}

enum NewSingleplayerWizardStep {
    Initial,
    PerGameSettings,
    PathSelection,
    Confirmation,
    Error(String),
}

enum NameError {
    Empty,
    AlreadyExists,
    InvalidCharacter,
}

static WORLD_IMAGE: ImageSource = egui::include_image!("icons/world.png");
const SINGLEPLAYER_WIZARD_HEADING: &str = "New Singleplayer Game";
struct NewSingleplayerPopupState {
    world_name: String,
    singleplayer_directory: PathBuf,
    prospective_settings: DefaultGameSettings,
    step: NewSingleplayerWizardStep,
    completion: ControlFlow<Option<PathBuf>>,
    name_error: Option<NameError>,
}
impl NewSingleplayerPopupState {
    fn new(singleplayer_directory: PathBuf) -> NewSingleplayerPopupState {
        NewSingleplayerPopupState {
            world_name: String::new(),
            singleplayer_directory,
            prospective_settings: DefaultGameSettings::default(),
            step: NewSingleplayerWizardStep::Initial,
            completion: ControlFlow::Continue(()),
            name_error: Some(NameError::Empty),
        }
    }

    fn can_go_back(&self) -> bool {
        match self.step {
            NewSingleplayerWizardStep::Initial => false,
            NewSingleplayerWizardStep::PerGameSettings => true,
            NewSingleplayerWizardStep::PathSelection => true,
            NewSingleplayerWizardStep::Confirmation => true,
            NewSingleplayerWizardStep::Error(_) => false,
        }
    }

    fn can_go_forward(&self) -> bool {
        match self.step {
            NewSingleplayerWizardStep::Initial => true,
            NewSingleplayerWizardStep::PerGameSettings => true,
            NewSingleplayerWizardStep::PathSelection => self.name_error.is_none(),
            NewSingleplayerWizardStep::Confirmation => true,
            // going forward dismisses the error.
            NewSingleplayerWizardStep::Error(_) => true,
        }
    }

    fn forward_button_text(&self) -> &'static str {
        match self.step {
            NewSingleplayerWizardStep::Confirmation | NewSingleplayerWizardStep::Error(_) => {
                "Finish"
            }
            _ => "Next >",
        }
    }

    fn go_forward(&mut self) {
        self.step = match &self.step {
            NewSingleplayerWizardStep::Initial => NewSingleplayerWizardStep::PerGameSettings,
            NewSingleplayerWizardStep::PerGameSettings => NewSingleplayerWizardStep::PathSelection,
            NewSingleplayerWizardStep::PathSelection => NewSingleplayerWizardStep::Confirmation,
            NewSingleplayerWizardStep::Confirmation => match self.commit() {
                Ok(path) => {
                    self.completion = ControlFlow::Break(Some(path));
                    NewSingleplayerWizardStep::Confirmation
                }
                Err(err) => NewSingleplayerWizardStep::Error(err),
            },
            NewSingleplayerWizardStep::Error(_) => {
                // user clicked button to acknowledge the error.
                self.completion = ControlFlow::Break(None);
                NewSingleplayerWizardStep::Confirmation
            }
        };
    }

    fn go_back(&mut self) {
        self.step = match &self.step {
            NewSingleplayerWizardStep::Initial => unreachable!(),
            NewSingleplayerWizardStep::PerGameSettings => NewSingleplayerWizardStep::Initial,
            NewSingleplayerWizardStep::PathSelection => NewSingleplayerWizardStep::PerGameSettings,
            NewSingleplayerWizardStep::Confirmation => NewSingleplayerWizardStep::PathSelection,
            NewSingleplayerWizardStep::Error(_) => unreachable!(),
        };
    }

    fn draw(&mut self, ctx: &egui::Context) {
        egui::Window::new("New Game Wizard")
            .collapsible(false)
            .fixed_size((720.0, 480.0))
            .show(ctx, |ui| {
                egui::TopBottomPanel::bottom("new_sp_forward_back").show_inside(ui, |ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Cancel").clicked() {
                            self.completion = ControlFlow::Break(None);
                        }
                        if ui
                            .add_enabled(
                                self.can_go_forward(),
                                egui::Button::new(self.forward_button_text()),
                            )
                            .clicked()
                        {
                            self.go_forward();
                        }
                        if ui
                            .add_enabled(self.can_go_back(), egui::Button::new("< Back"))
                            .clicked()
                        {
                            self.go_back();
                        }
                    });
                });

                // Nostalgia note: resembles the InstallShield layout with the clip-art in the left panel.
                let left_panel_frame = egui::containers::Frame {
                    inner_margin: egui::Margin::ZERO,
                    outer_margin: egui::Margin::ZERO,
                    corner_radius: egui::CornerRadius::ZERO,
                    shadow: egui::Shadow::NONE,
                    fill: Color32::from_rgb(15, 10, 44),
                    stroke: egui::Stroke::new(1.0_f32, egui::Color32::BLACK),
                };

                egui::panel::SidePanel::left("new_sp_left_panel")
                    .frame(left_panel_frame)
                    .resizable(false)
                    .exact_width(128.0)
                    .show_inside(ui, |ui| {
                        ui.style_mut().spacing.window_margin = egui::Margin::ZERO;
                        ui.style_mut().visuals.panel_fill = Color32::from_rgb(15, 10, 44);
                        ui.style_mut().visuals.window_fill = Color32::from_rgb(15, 10, 44);
                        let image = egui::include_image!("icons/logo_colorized.png");
                        ui.vertical(|ui| {
                            ui.add(
                                egui::Image::new(image)
                                    .fit_to_exact_size(egui::vec2(128.0, 128.0))
                                    .texture_options(TextureOptions::NEAREST),
                            );
                        });
                    });

                egui::CentralPanel::default().show_inside(ui, |ui| match &self.step {
                    NewSingleplayerWizardStep::Initial => {
                        self.draw_initial_page(ui);
                    }
                    NewSingleplayerWizardStep::PathSelection => {
                        self.draw_path_selection_page(ui);
                    }
                    NewSingleplayerWizardStep::PerGameSettings => {
                        self.draw_per_game_settings_page(ui);
                    }
                    NewSingleplayerWizardStep::Confirmation => {
                        self.draw_confirmation_page(ui);
                    }
                    NewSingleplayerWizardStep::Error(err) => {
                        // Messed up ahead of time, the clean thing doesn't borrow-check properly.
                        self.draw_error_page(ui, err.to_string().as_str());
                    }
                });
            });
    }

    fn draw_initial_page(&mut self, ui: &mut egui::Ui) {
        // Nostalgia note: typical long-form phrasing for a 2000s era installer wizard.
        ui.heading(SINGLEPLAYER_WIZARD_HEADING);
        ui.horizontal(|ui| {
            ui.add_sized(
                egui::vec2(64.0, 64.0),
                egui::Image::new(WORLD_IMAGE.clone())
                    .texture_options(TextureOptions::NEAREST),
            );
            ui.vertical(|ui| {
                ui.label(RichText::new("Welcome to the new game wizard").strong());
                ui.label("The new game wizard will guide you through the process of creating a new game. To continue, click Next.");
            });
        });
    }

    fn draw_confirmation_page(&mut self, ui: &mut egui::Ui) {
        // Nostalgia note: typical long-form phrasing for a 2000s era installer wizard.
        ui.heading("New Singleplayer Game");
        ui.horizontal(|ui| {
            ui.add_sized(
                egui::vec2(64.0, 64.0),
                egui::Image::new(egui::include_image!("icons/folder_success.png"))
                    .texture_options(TextureOptions::NEAREST),
            );
            ui.vertical(|ui| {
                ui.label(RichText::new("Ready to create.").strong());
                ui.label("The new game wizard has collected all the information it needs to create your game world.");
                ui.label("Click Finish to create the game world.");
            });
        });
    }

    fn draw_error_page(&mut self, ui: &mut egui::Ui, mut error_details: &str) {
        // Nostalgia note: typical long-form phrasing for a 2000s era installer wizard.
        ui.heading("New Singleplayer Game");
        ui.horizontal(|ui| {
            ui.add_sized(
                egui::vec2(64.0, 64.0),
                egui::Image::new(egui::include_image!("icons/folder_error.png"))
                    .texture_options(TextureOptions::NEAREST),
            );
            ui.vertical(|ui| {
                ui.label(RichText::new("Unable to create game world.").strong());
                ui.label("The new game wizard was interrupted or encountered an error before creating the game world.");
                ui.label("Error details: ");
                // this is a really weird type, but we want to pass a &mut impl TextBuffer, and &str implements it.
                // really this is a mut reference to an immutable string slice reference.
                ui.text_edit_multiline(&mut error_details);
                ui.label("Click Finish to close the wizard.");
            });
        });
    }

    fn draw_path_selection_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("New Singleplayer Game");
        ui.horizontal(|ui| {
            let image = egui::include_image!("icons/folder.png");
            ui.add_sized(
                egui::vec2(64.0, 64.0),
                egui::Image::new(image).texture_options(TextureOptions::NEAREST),
            );
            ui.vertical(|ui| {
                ui.label(RichText::new("Pick a name for the new game world.").strong());
                ui.label("The name can contain letters, numbers, hyphens, and underscores.");

                ui.horizontal(|ui| {
                    ui.label("World name:");
                    if ui.text_edit_singleline(&mut self.world_name).changed() {
                        if self.world_name.is_empty() {
                            self.name_error = Some(NameError::Empty);
                        } else if !self
                            .world_name
                            .chars()
                            .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
                        {
                            self.name_error = Some(NameError::InvalidCharacter);
                        } else if self.singleplayer_directory.join(&self.world_name).exists() {
                            self.name_error = Some(NameError::AlreadyExists);
                        } else {
                            self.name_error = None;
                        }
                    };
                }); // </horizontal>
                if let Some(name_error) = &self.name_error {
                    ui.label(match name_error {
                        NameError::Empty => "World name cannot be empty.",
                        NameError::InvalidCharacter => "World name contains invalid characters.",
                        NameError::AlreadyExists => "World name already exists.",
                    });
                }
            });
        });
    }
    fn draw_per_game_settings_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("New Singleplayer Game");
        ui.horizontal(|ui| {
            ui.add_sized(
                egui::vec2(64.0, 64.0),
                egui::Image::new(WORLD_IMAGE.clone()).texture_options(TextureOptions::NEAREST),
            );
            ui.vertical(|ui| {
                ui.label(RichText::new("Choose your game world's settings.").strong());
                ui.label("As the game gains new features, you will see them in this menu.");

                use egui_extras::TableBuilder;

                let row = |body: &mut TableBody,
                           field: &mut bool,
                           name: &'static str,
                           desc: &'static str| {
                    body.row(20.0, |mut row| {
                        row.col(|ui: &mut Ui| {
                            ui.checkbox(field, "");
                        });
                        row.col(|ui| {
                            if ui.label(name).clicked() {
                                *field = !*field;
                            }
                        });
                        row.col(|ui| {
                            ui.label(desc);
                        });
                    });
                };

                TableBuilder::new(ui)
                    .column(Column::auto().resizable(false))
                    .column(Column::exact(128.0))
                    .column(Column::remainder())
                    .header(20.0, |mut row| {
                        row.col(|_ui| {});
                        row.col(|ui| {
                            ui.strong("Name");
                        });
                        row.col(|ui| {
                            ui.strong("Description");
                        });
                    })
                    .body(|mut body| {
                        row(
                            &mut body,
                            &mut self.prospective_settings.use_ai_mapgen,
                            "AI Mapgen",
                            "A more advanced but AI-developed map generator.",
                        );
                        row(
                            &mut body,
                            &mut self.prospective_settings.creative_mode,
                            "Creative mode",
                            "Recommended for now (non-creative is missing too many crafting recipes)"
                        );
                    });
            });
        });
    }

    fn commit(&mut self) -> Result<PathBuf, String> {
        let path = self.singleplayer_directory.join(&self.world_name);
        if path.exists() {
            return Err(format!(
                "A world named '{}' already exists.",
                self.world_name
            ));
        }
        if !self.singleplayer_directory.exists() {
            std::fs::create_dir_all(&self.singleplayer_directory).map_err(|e| e.to_string())?;
        }
        std::fs::create_dir(&path).map_err(|e| e.to_string())?;

        let file_contents =
            ron::ser::to_string_pretty(&self.prospective_settings, Default::default())
                .map_err(|e| e.to_string())?;
        let config_path =
            path.join(perovskite_game_api::default_game::game_settings::SETTINGS_FILENAME);
        std::fs::write(&config_path, file_contents).map_err(|e| e.to_string())?;

        Ok(path)
    }
}

const BUILD_INFO: &'static str = include_str!(concat!(env!("OUT_DIR"), "/build_info.txt"));
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
enum SingleplayerCol {
    #[default]
    Name,
    LastPlayed,
}

impl ColumnOrdering<SingleplayerEntry> for SingleplayerCol {
    fn order_by(&self, row_1: &SingleplayerEntry, row_2: &SingleplayerEntry) -> Ordering {
        match self {
            SingleplayerCol::Name => row_1.name.cmp(&row_2.name),
            SingleplayerCol::LastPlayed => row_1
                .last_played
                .partial_cmp(&row_2.last_played)
                .unwrap_or(Ordering::Equal),
        }
    }
}

fn sp_double_clicked_first_click_id() -> egui::Id {
    egui::Id::new("sp_double_clicked_first_click")
}
fn sp_double_clicked_row_id() -> egui::Id {
    egui::Id::new("sp_double_clicked_row")
}

impl ColumnOperations<SingleplayerEntry, SingleplayerCol, ()> for SingleplayerCol {
    fn create_header(
        &self,
        ui: &mut Ui,
        sort_order: Option<egui_selectable_table::SortOrder>,
        _table: &mut egui_selectable_table::SelectableTable<SingleplayerEntry, SingleplayerCol, ()>,
    ) -> Option<egui::Response> {
        let text = match self {
            SingleplayerCol::Name => "Name",
            SingleplayerCol::LastPlayed => "Last Played",
        };
        let arrow = match sort_order {
            Some(egui_selectable_table::SortOrder::Ascending) => "↑",
            Some(egui_selectable_table::SortOrder::Descending) => "↓",
            None => "",
        };
        let resp = ui.add_sized(
            ui.available_size(),
            egui::Label::new(format!("{}{}", text, arrow))
                .selectable(false)
                .sense(Sense::click()),
        );
        Some(resp)
    }

    fn create_table_row(
        &self,
        ui: &mut Ui,
        row: &egui_selectable_table::SelectableRow<SingleplayerEntry, SingleplayerCol>,
        _column_selected: bool,
        table: &mut egui_selectable_table::SelectableTable<SingleplayerEntry, SingleplayerCol, ()>,
    ) -> egui::Response {
        let text = self.column_text(&row.row_data);
        let rt = if !row.selected_columns.is_empty() {
            RichText::new(text).strong().underline()
        } else {
            RichText::new(text)
        };
        let response = ui
            .with_layout(Layout::left_to_right(Align::Center), |ui| {
                ui.add_sized(
                    ui.available_size(),
                    egui::Label::new(rt).selectable(false).sense(Sense::click()),
                )
            })
            .inner;

        let prev_click = if response.clicked() {
            table.unselect_all();
            table.mark_row_as_selected(row.id, None);
            // egui will deliver a double-click on two fast clicks to different rows.
            // Work around this with our own check.
            ui.memory_mut(|mem| {
                let prev = mem
                    .data
                    .remove_temp::<i64>(sp_double_clicked_first_click_id());
                mem.data
                    .insert_temp(sp_double_clicked_first_click_id(), row.id);
                prev
            })
        } else {
            ui.memory_mut(|mem| mem.data.get_temp::<i64>(sp_double_clicked_first_click_id()))
        };
        if response.double_clicked() && prev_click.is_none_or(|x| x == row.id) {
            ui.memory_mut(|mem| {
                mem.data
                    .insert_temp(sp_double_clicked_row_id(), row.row_data.clone())
            })
        }
        response
    }

    fn column_text(&self, row: &SingleplayerEntry) -> String {
        match self {
            SingleplayerCol::Name => row.name.clone(),
            SingleplayerCol::LastPlayed => row.last_played.map_or("Never".to_string(), |t| {
                t.to_zoned_datetime(TZ.clone()).to_string()
            }),
        }
    }
}
