/*
	Copyright 2026 flycast-metal contributors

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
#pragma once

#ifdef USE_METAL

#include "wsi/context.h"

// Pure C++ facade. The implementation (.mm) carries the Objective-C state
// behind `void*` so this header is safe to include from any C++ TU.
//
// The class follows the pattern of the OpenGL / Vulkan / DirectX contexts:
//   - setWindow() inherited from GraphicsContext stores the SDL_Window*
//   - init() creates the MTLDevice, MTLCommandQueue and the CAMetalLayer
//     (via SDL_Metal_CreateView) attached to that window
//   - term() releases everything
//   - The MetalRenderer pulls drawables off the layer and submits command
//     buffers to the queue each frame.
class MetalContext : public GraphicsContext
{
public:
	bool init();
	void term() override;
	void resize() override;
	// SDL window is sometimes attached AFTER init() (the SDL path calls
	// initRenderApi() before creating the actual SDL_Window). Override to
	// create the CAMetalLayer at the moment the window becomes available.
	void setWindow(void *window, void *display = nullptr);
	bool attachWindow();

	std::string getDriverName() override { return driverName; }
	std::string getDriverVersion() override { return driverVersion; }
	bool isAMD() override { return amd; }
	bool hasPerPixel() override { return perPixelSupported; }

	void setSwapInterval(int interval) override { swapInterval = interval; }
	int getSwapInterval() const { return swapInterval; }

	// Opaque accessors. Cast in .mm to id<MTLDevice>, id<MTLCommandQueue>,
	// CAMetalLayer*.
	void *device() const { return _device; }
	void *commandQueue() const { return _commandQueue; }
	void *metalLayer() const { return _metalLayer; }
	void *metalView() const { return _metalView; }

	// Per-frame state — the game renderer acquires the drawable and parks it
	// here so the ImGui driver can paint UI on top of the same drawable and
	// present it once at the end of the frame. Without this, game and UI
	// alternate over independent drawables and the user only ever sees one.
	void *pendingDrawable() const { return _pendingDrawable; }
	void setPendingDrawable(void *d) { _pendingDrawable = d; }
	void *pendingDepthTexture() const { return _pendingDepthTexture; }
	void setPendingDepthTexture(void *t) { _pendingDepthTexture = t; }

	static MetalContext *Instance();

private:
	bool initialized = false;
	std::string driverName;
	std::string driverVersion;
	bool amd = false;
	bool perPixelSupported = false;
	int swapInterval = 1;

	// __bridge_retained void* references — held across the C++ boundary.
	void *_device = nullptr;
	void *_commandQueue = nullptr;
	void *_metalLayer = nullptr;        // CAMetalLayer*
	void *_metalView = nullptr;         // SDL_MetalView (NSView-backed)

	// Drawable that the game renderer has produced and is waiting for
	// the ImGui driver to overlay + present. Lifetime: one frame.
	void *_pendingDrawable = nullptr;    // __strong id<CAMetalDrawable>
	void *_pendingDepthTexture = nullptr;
};

extern MetalContext theMetalContext;

#endif
