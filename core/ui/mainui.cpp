/*
	Copyright 2020 flyinghead

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "mainui.h"
#include "hw/pvr/Renderer_if.h"
#include "gui.h"
#include "oslib/oslib.h"
#include "wsi/context.h"
#include "cfg/option.h"
#include "emulator.h"
#include "imgui_driver.h"
#include "profiler/fc_profiler.h"
#include "oslib/i18n.h"
#include <unistd.h>          // _exit() for FLYCAST_DUMP_STATE_AT

#include <chrono>
#include <thread>

static bool mainui_enabled;
u32 MainFrameCount;
static bool forceReinit;

// Golden-frame harness: FLYCAST_DUMP_STATE_AT=N@path. At main-thread frame N,
// stop the emu cleanly (settles SH4 at instruction boundary), dc_savestate to
// the requested path, then exit. Running this from the main thread — not the
// render hook in Renderer_if — is the difference between a valid state and
// "SH4 exception when blocked" on reload, because emu.stop() blocks until the
// SH4 reaches a quiescent point.
static void maybeHarnessDumpState()
{
	static int dumpAt = -1;
	static std::string dumpPath;
	static bool fired = false;
	if (dumpAt < 0 && !fired) {
		const char *s = getenv("FLYCAST_DUMP_STATE_AT");
		if (s != nullptr) {
			const char *at = strchr(s, '@');
			if (at != nullptr) {
				dumpAt = atoi(s);
				dumpPath = at + 1;
			} else {
				dumpAt = 0;
			}
		} else {
			dumpAt = 0;
		}
	}
	if (fired || dumpAt <= 0 || dumpPath.empty()) return;
	if ((int)MainFrameCount < dumpAt) return;

	// Use gui_saveState() — the same path the user's "Save State" button
	// uses — so all the GUI-side state quiescing (gui mutex, emu.stop +
	// restart) happens. Calling dc_savestate directly was producing
	// states that deserialize OK but immediately throw "SH4 exception
	// when blocked" on reload; the GUI wrapper is doing something we
	// haven't reverse-engineered.
	constexpr int kHarnessSlot = 99;
	int prevSlot = config::SavestateSlot;
	config::SavestateSlot.set(kHarnessSlot);
	gui_saveState(true /*stopRestart*/, false /*inRam*/);
	config::SavestateSlot.set(prevSlot);
	std::string src = hostfs::getSavestatePath(kHarnessSlot, false);
	FILE *sfp = std::fopen(src.c_str(), "rb");
	FILE *dfp = sfp ? std::fopen(dumpPath.c_str(), "wb") : nullptr;
	if (sfp && dfp) {
		char buf[64 * 1024];
		size_t n;
		while ((n = std::fread(buf, 1, sizeof(buf), sfp)) > 0)
			std::fwrite(buf, 1, n, dfp);
		NOTICE_LOG(COMMON, "[harness] dumped state to %s at main-frame %u",
				dumpPath.c_str(), MainFrameCount);
	} else {
		WARN_LOG(COMMON, "[harness] failed to copy slot %d -> %s",
				kHarnessSlot, dumpPath.c_str());
	}
	if (sfp) std::fclose(sfp);
	if (dfp) std::fclose(dfp);
	fired = true;
	// Hard-exit; we're done. _exit skips destructor chains that would race
	// with whatever the emu thread is still holding.
	std::fflush(nullptr);
	_exit(0);
}

bool mainui_rend_frame()
{
	FC_PROFILE_SCOPE;

	os_DoEvents();
	os_UpdateInputState();

	maybeHarnessDumpState();

	if (gui_is_open())
	{
		try {
			gui_display_ui();
		} catch (const FlycastException& e) {
			// Assume this is a graphics API issue
			forceReinit = true;
			return false;
		}
#ifndef TARGET_IPHONE
		std::this_thread::sleep_for(std::chrono::milliseconds(16));
#endif
	}
	else
	{
		try {
			if (!emu.render())
				return false;
			if (config::ProfilerEnabled && config::ProfilerDrawToGUI)
				gui_display_profiler();
		} catch (const RendererException& e) {
			gui_error(i18n::Ts("Renderer error:") + "\n" + e.what() + "\n\n"
					+ i18n::Ts("The game has been paused but it is recommended to restart Flycast"));
			rend_term_renderer();
			if (!rend_init_renderer())
				ERROR_LOG(RENDERER, "Renderer re-initialization failed");
			gui_open_settings();
			return false;
		} catch (const FlycastException& e) {
			gui_stop_game(e.what());
			return false;
		}
	}
	MainFrameCount++;

	return true;
}

void mainui_init()
{
	if (!rend_init_renderer()) {
		ERROR_LOG(RENDERER, "Renderer initialization failed");
		gui_error(i18n::T("Renderer initialization failed.\nPlease select a different graphics API"));
	}
}

void mainui_term()
{
	rend_term_renderer();
}

void mainui_loop(bool forceStart)
{
	ThreadName _("Flycast-rend");
	if (forceStart)
		mainui_enabled = true;
	mainui_init();
	RenderType currentRenderer = config::RendererType;

	while (mainui_enabled)
	{
		fc_profiler::startThread("main");

		if (mainui_rend_frame() && imguiDriver != nullptr)
		{
			try {
				imguiDriver->present();
			} catch (const FlycastException& e) {
				forceReinit = true;
			}
		}
		if (imguiDriver == nullptr)
			forceReinit = true;

		if (config::RendererType != currentRenderer || forceReinit)
		{
			mainui_term();
			int prevApi = isOpenGL(currentRenderer) ? 0 : isVulkan(currentRenderer) ? 1 : currentRenderer == RenderType::DirectX9 ? 2 : isMetal(currentRenderer) ? 4 : 3;
			int newApi = isOpenGL(config::RendererType) ? 0 : isVulkan(config::RendererType) ? 1 : config::RendererType == RenderType::DirectX9 ? 2 : isMetal(config::RendererType) ? 4 : 3;
			if (newApi != prevApi || forceReinit)
			{
				try {
					switchRenderApi();
				} catch (const FlycastException& e) {
					ERROR_LOG(RENDERER, "switchRenderApi failed: %s", e.what());
					if (prevApi == newApi)
						// fatal
						throw;
					// try to go back to the previous API
					config::RendererType = currentRenderer;
					try {
						switchRenderApi();
					} catch (const FlycastException& e) {
						ERROR_LOG(RENDERER, "Falling back to previous renderer also failed: %s", e.what());
						// fatal
						throw;
					}
				}
			}
			mainui_init();
			forceReinit = false;
			currentRenderer = config::RendererType;
		}

		fc_profiler::endThread(config::ProfilerFrameWarningTime);
	}

	mainui_term();
}

void mainui_start()
{
	mainui_enabled = true;
}

void mainui_stop()
{
	mainui_enabled = false;
}

void mainui_reinit()
{
	forceReinit = true;
}
