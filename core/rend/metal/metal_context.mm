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
#ifdef USE_METAL

// Carbon's MacTypes.h defines `struct Rect` which collides with Flycast's.
// Hide Carbon's symbol before pulling the Apple SDK in.
#define Rect _CarbonRect_renamed_
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#undef Rect

#include <SDL.h>
#include <SDL_metal.h>

#include "metal_context.h"
#include "metal_driver.h"
#include "sdl/sdl.h"
#include "ui/gui.h"
#include "cfg/option.h"
#include "stdclass.h"

MetalContext theMetalContext;

MetalContext *MetalContext::Instance() { return &theMetalContext; }

bool MetalContext::init()
{
	if (initialized)
		return true;

	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	if (dev == nil)
	{
		ERROR_LOG(RENDERER, "Metal: MTLCreateSystemDefaultDevice() returned nil "
			"(no Metal-capable GPU)");
		return false;
	}
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	if (queue == nil)
	{
		ERROR_LOG(RENDERER, "Metal: newCommandQueue returned nil");
		return false;
	}

	driverName = std::string("Apple Metal — ") + [[dev name] UTF8String];
	driverVersion = "Metal 3";
	amd = [[[dev name] lowercaseString] containsString:@"radeon"]
		|| [[[dev name] lowercaseString] containsString:@"amd"];
	perPixelSupported = true;            // raster-order groups available on Apple/AMD GPUs

	_device = (__bridge_retained void *)dev;
	_commandQueue = (__bridge_retained void *)queue;
	initialized = true;
	instance = this;

	NOTICE_LOG(RENDERER, "%s (device acquired)", driverName.c_str());

	// Mirror Vulkan/DX/GL: drive sdl_recreate_window() so the SDL window is
	// created with the right flag (METAL) and so GraphicsContext::Instance()
	// gets our `window` populated.
	if (!sdl_recreate_window(SDL_WINDOW_METAL))
	{
		ERROR_LOG(RENDERER, "Metal: sdl_recreate_window(SDL_WINDOW_METAL) failed");
		term();
		return false;
	}

	if (window != nullptr && !attachWindow())
	{
		ERROR_LOG(RENDERER, "Metal: attachWindow failed after sdl_recreate_window");
		term();
		return false;
	}

	imguiDriver.reset();
	imguiDriver = std::unique_ptr<ImGuiDriver>(new MetalDriver());
	return true;
}

void MetalContext::setWindow(void *win, void *disp)
{
	GraphicsContext::setWindow(win, disp);
	if (initialized && win != nullptr && _metalLayer == nullptr)
		attachWindow();
}

bool MetalContext::attachWindow()
{
	if (window == nullptr || _device == nullptr) return false;
	if (_metalLayer != nullptr) return true;   // already attached

	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;
	SDL_MetalView mview = SDL_Metal_CreateView((SDL_Window *)window);
	if (mview == nullptr)
	{
		ERROR_LOG(RENDERER, "Metal: SDL_Metal_CreateView failed: %s", SDL_GetError());
		return false;
	}
	// SDL's Metal sub-view sets its own NSViewWidth/HeightSizable
	// autoresizingMask in initWithFrame (SDL_cocoametalview.m:91), so the
	// sub-view tracks its superview on window resize. But defensively
	// re-stamp the frame in case the view was added before the parent
	// was sized correctly.
	NSView *nsview = (__bridge NSView *)mview;
	if (nsview.superview != nil)
		[nsview setFrame:nsview.superview.bounds];
	CAMetalLayer *layer = (__bridge CAMetalLayer *)SDL_Metal_GetLayer(mview);
	[layer setDevice:dev];
	[layer setPixelFormat:MTLPixelFormatBGRA8Unorm];
	[layer setFramebufferOnly:YES];
	[layer setDisplaySyncEnabled:config::VSync ? YES : NO];
	// Mark the layer opaque so the window-server compositor doesn't blend the
	// alpha channel against the desktop background. Without this, our renders
	// look washed out because the rendered alpha is < 1 (the TA outputs alpha
	// from polygon colors, which is rarely 1.0).
	[layer setOpaque:YES];
	// If the rendered drawable ever ends up sized differently from the
	// layer's bounds (e.g. a window resize while a frame is in flight),
	// stretch to fill rather than dropping the content into a corner of
	// the layer (the default gravity for some SDL versions). Belt-and-
	// braces with drawableSize tracking below.
	[layer setContentsGravity:kCAGravityResize];

	int dw = 0, dh = 0;
	SDL_Metal_GetDrawableSize((SDL_Window *)window, &dw, &dh);
	// Don't call [layer setDrawableSize:] — explicitly setting it locks
	// the drawable to that size forever (Apple docs: "Setting this
	// property disables the automatic update of drawableSize when the
	// layer's bounds or contentsScale change.") We want auto-tracking so
	// a window resize / display-scale change updates the drawable. We
	// still need the initial dw/dh below to seed settings.display.

	// Match the Vulkan/GL convention: settings.display tracks the actual
	// framebuffer (drawable) size, not the SDL logical-pixel size. Otherwise
	// ImGui sets DisplaySize to logical pixels each frame and renders into
	// the upper-left quarter of a HiDPI drawable.
	if (dw > 0 && dh > 0) {
		settings.display.width = dw;
		settings.display.height = dh;
		// Also set pointScale so the mouse-position pipeline in
		// gui.cpp scales SDL logical-pixel coords up to drawable
		// (HiDPI) coords. Vulkan does this at vulkan_context.cpp:874;
		// without it, ImGui hit-tests use the unscaled logical coords
		// against an HiDPI-sized DisplaySize and the cursor appears
		// offset (hover on item N highlights item N-1).
		int lw = 1, lh = 1;
		SDL_GetWindowSize((SDL_Window *)window, &lw, &lh);
		if (lw > 0)
			settings.display.pointScale = (float)dw / (float)lw;
	}

	_metalView = (void *)mview;
	_metalLayer = (__bridge_retained void *)layer;
	NOTICE_LOG(RENDERER, "Metal: window attached, drawable %dx%d", dw, dh);
	return true;
}

void MetalContext::term()
{
	if (!initialized)
		return;

	imguiDriver.reset();

	if (_metalLayer != nullptr)
	{
		CFBridgingRelease(_metalLayer);
		_metalLayer = nullptr;
	}
	if (_metalView != nullptr)
	{
		SDL_Metal_DestroyView((SDL_MetalView)_metalView);
		_metalView = nullptr;
	}
	if (_commandQueue != nullptr)
	{
		CFBridgingRelease(_commandQueue);
		_commandQueue = nullptr;
	}
	if (_device != nullptr)
	{
		CFBridgingRelease(_device);
		_device = nullptr;
	}

	if (instance == this)
		instance = nullptr;
	initialized = false;
}

void MetalContext::resize()
{
	if (!initialized || _metalLayer == nullptr || window == nullptr)
		return;
	// Don't touch [layer drawableSize] — once it's auto-tracking the
	// view's bounds × contentsScale, calling setDrawableSize again
	// would lock it to whatever value we pass and re-introduce the
	// "content shrinks into a corner after resize" bug.
	int dw = 0, dh = 0;
	SDL_Metal_GetDrawableSize((SDL_Window *)window, &dw, &dh);
	if (dw > 0 && dh > 0) {
		settings.display.width = dw;
		settings.display.height = dh;
		int lw = 1, lh = 1;
		SDL_GetWindowSize((SDL_Window *)window, &lw, &lh);
		if (lw > 0)
			settings.display.pointScale = (float)dw / (float)lw;
	}
}

#endif // USE_METAL
