/*
	Copyright 2025 flyinghead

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
#include "cfg/cfg.h"
#include "stdclass.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// External flags used by the golden-frame harness (see tools/compare_renderers.sh,
// tools/check_goldens.sh).
//
// stateOverridePath: when set, the emulator will copy this file over the slot-0
// savestate path right before AutoLoadState fires, then load it. Defined in
// emulator.cpp so dc_loadstate can read it without a header dependency loop.
extern std::string flycast_stateOverridePath;

namespace config
{

static void usage(const char *exe)
{
	fprintf(stderr, "Usage: %s [option]... [<rom path>]\n", exe);
	fprintf(stderr, "Options:\n");
	fprintf(stderr, "-config section:key=value,...  set a transient config value.\n");
	fprintf(stderr, "                               Transient config values won't be saved to emu.cfg.\n");
	fprintf(stderr, "-state <file>                  load this save state right after boot.\n");
	fprintf(stderr, "                               Used by tools/compare_renderers.sh.\n");
	fprintf(stderr, "-help                          display this help\n");
}

// Pin everything that's allowed to drift between Vulkan and Metal so the
// renderer-agnostic capture hook produces byte-comparable frames. Anything
// genuinely backend-dependent (shader rounding, depth precision) is below
// our resolution and accepted by the diff tolerance.
static void applyDeterministicHarness()
{
	const bool deterministic = getenv("FLYCAST_DETERMINISTIC") != nullptr;
	const bool headless = getenv("FLYCAST_HEADLESS") != nullptr;
	if (!deterministic && !headless)
		return;
	// Disable audio for headless / deterministic. Audio output rate-limits
	// the emulator to wall-clock 44.1 kHz via the AICA push() callback —
	// even the "null" backend sleeps to pace (audiobackend_null.cpp). The
	// actual uncap happens in InitAudio() which bails out early on these
	// envs so currentBackend stays nullptr and WriteSample skips push().
	// We still set audio.backend="null" so any user-visible UI reflects
	// the no-audio state.
	setTransient("audio", "backend", "null");
	if (!deterministic)
		return;
	// Option<T>(name, default, section="config") — these are read with
	// section="config" and key=<name>. Names match the cfg-file keys
	// exactly (case-sensitive — Flycast uses "WideScreen" not
	// "Widescreen" for the option name).
	setTransient("config", "Dreamcast.AutoLoadState", "yes");
	setTransient("config", "rend.Resolution", "480");
	setTransient("config", "rend.AnisotropicFiltering", "1");
	setTransient("config", "rend.TextureFiltering", "0");
	setTransient("config", "rend.RenderToTextureBuffer", "no");
	setTransient("config", "rend.WideScreen", "no");
	setTransient("config", "rend.SuperWideScreen", "no");
	setTransient("config", "rend.ShowFPS", "no");
	setTransient("config", "rend.PerStripSorting", "no");
	setTransient("config", "rend.EmulateFramebuffer", "no");
}

static void parseConfigOption(const std::string& str)
{
	size_t pos = 0;
	while (pos < str.length())
	{
		size_t comma = str.find(',', pos);
		if (comma == str.npos)
			comma = str.length();
		std::string option = str.substr(pos, comma - pos);
		size_t colpos = option.find(':');
		size_t eqpos = option.npos;
		if (colpos != option.npos)
		{
			std::string section = option.substr(0, colpos);
			eqpos = option.find('=', colpos);
			if (eqpos != option.npos)
			{
				std::string key = option.substr(colpos + 1, eqpos - (colpos + 1));
				std::string value = option.substr(eqpos + 1);
				setTransient(section, key, value);
				DEBUG_LOG(COMMON, "-config [%s] %s = %s", section.c_str(), key.c_str(), value.c_str());
			}
		}
		if (colpos == option.npos || eqpos == option.npos) {
			WARN_LOG(COMMON, "Invalid -config option '%s'. Format is: -config section:key=value,...", str.c_str());
			return;
		}
		pos = comma + 1;
	}
}

void parseCommandLine(int argc, const char * const argv[])
{
	settings.content.path.clear();
	flycast_stateOverridePath.clear();
	const char *exe = argv[0];
	for (int i = 1; i < argc; i++)
	{
		if (!strcmp(argv[i], "-help") || !strcmp(argv[i], "--help")) {
			usage(exe);
			exit(0);
		}
		if (!strcmp(argv[i], "-config") || !strcmp(argv[i], "--config"))
		{
			if (i < argc - 1)
				parseConfigOption(argv[++i]);
			continue;
		}
		if (!strcmp(argv[i], "-state") || !strcmp(argv[i], "--state"))
		{
			if (i < argc - 1) {
				flycast_stateOverridePath = argv[++i];
				INFO_LOG(COMMON, "Will load state '%s' after boot",
						flycast_stateOverridePath.c_str());
				setTransient("config", "Dreamcast.AutoLoadState", "yes");
			}
			continue;
		}
		// macOS
		if (!strncmp(argv[i], "-NSDocumentRevisions", 20)) {
			i++;
			continue;
		}
		if (argv[i][0] == '-') {
			WARN_LOG(COMMON, "Ignoring unknown command line option '%s'", argv[i]);
			continue;
		}
		std::string extension = get_file_extension(argv[i]);
		if (extension == "cdi" || extension == "chd"
				|| extension == "gdi"|| extension == "cue")
		{
			INFO_LOG(COMMON, "Using '%s' as CD image", argv[i]);
			settings.content.path = argv[i];
		}
		else if (extension == "elf")
		{
			INFO_LOG(COMMON, "Using '%s' as reios elf file", argv[i]);
			setTransient("config", "bios.UseReios", "yes");
			settings.content.path = argv[i];
		}
		else {
			INFO_LOG(COMMON, "Using '%s' as rom", argv[i]);
			settings.content.path = argv[i];
		}
		if (i < argc - 1)
			WARN_LOG(COMMON, "Rest of command line ignored: '%s'...", argv[i + 1]);
		break;
	}
	applyDeterministicHarness();
}

}	// namespace config
