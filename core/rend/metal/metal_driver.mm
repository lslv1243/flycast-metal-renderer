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

// Carbon `struct Rect` collision workaround — see metal_renderer.mm.
#define Rect _CarbonRect_renamed_
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Foundation/Foundation.h>
#undef Rect

#include "metal_driver.h"
#include "metal_context.h"
#include "stdclass.h"
#include "imgui_impl_metal.h"
#include "imgui.h"
#include "rend/TexCache.h"
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace {
struct MetalImTex {
	void *texture = nullptr;       // id<MTLTexture>
	ImTextureID textureId{};
};
std::unordered_map<std::string, MetalImTex> g_textures;

void releaseTexture(MetalImTex& t)
{
	if (t.texture != nullptr) {
		CFBridgingRelease(t.texture);
		t.texture = nullptr;
	}
}
}

MetalDriver::MetalDriver()
{
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr) {
		ERROR_LOG(RENDERER, "MetalDriver: no MetalContext device");
		return;
	}
	id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();
	if (!ImGui_ImplMetal_Init(dev)) {
		ERROR_LOG(RENDERER, "MetalDriver: ImGui_ImplMetal_Init failed");
		return;
	}
	initialized = true;
	NOTICE_LOG(RENDERER, "MetalDriver: ImGui Metal backend initialized");
}

MetalDriver::~MetalDriver()
{
	reset();
}

void MetalDriver::reset()
{
	ImGuiDriver::reset();
	for (auto& kv : g_textures)
		releaseTexture(kv.second);
	g_textures.clear();
	if (initialized) {
		ImGui_ImplMetal_Shutdown();
		initialized = false;
	}
}

void MetalDriver::newFrame()
{
	if (!initialized) return;
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr) return;
	// Lazy window attach: SDL sometimes assigns the window after init().
	if (ctx->metalLayer() == nullptr) {
		if (!ctx->attachWindow()) return;
	}
	static int calls = 0;
	if (calls++ < 3)
		NOTICE_LOG(RENDERER, "MetalDriver::newFrame call %d (layer=%p)",
			calls, ctx->metalLayer());

	CAMetalLayer *layer = (__bridge CAMetalLayer *)ctx->metalLayer();
	// Tell ImGui the drawable's physical resolution so its draw lists land
	// at native pixels (Retina). Flycast otherwise treats the SDL logical
	// size as the only canvas, leaving 3/4 of the drawable black.
	CGSize dsize = layer.drawableSize;
	ImGuiIO& io = ImGui::GetIO();
	if (dsize.width > 0 && dsize.height > 0) {
		io.DisplaySize = ImVec2((float)dsize.width, (float)dsize.height);
		io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
	}
	MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor new];
	rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
	rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.05, 0.07, 0.12, 1.0);
	rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

	// Track the descriptor for renderDrawData(). Real texture is bound when
	// we have a drawable in hand; ImGui_ImplMetal_NewFrame is deferred until
	// then so it can read the drawable's pixel format + sample count.
	if (renderPassDescriptor != nullptr) {
		CFBridgingRelease(renderPassDescriptor);
		renderPassDescriptor = nullptr;
	}
	renderPassDescriptor = (__bridge_retained void *)rpd;
}

void MetalDriver::renderDrawData(ImDrawData *drawData, bool gui_open)
{
	if (!initialized || renderPassDescriptor == nullptr) return;
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->metalLayer() == nullptr || ctx->commandQueue() == nullptr) return;
	static int calls = 0;
	if (calls++ < 3)
		NOTICE_LOG(RENDERER, "MetalDriver::renderDrawData call %d", calls);

	CAMetalLayer *layer = (__bridge CAMetalLayer *)ctx->metalLayer();
	id<CAMetalDrawable> drawable = [layer nextDrawable];
	if (drawable == nil) {
		WARN_LOG(RENDERER, "MetalDriver: nextDrawable returned nil");
		return;
	}

	id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->commandQueue();
	id<MTLCommandBuffer> cb = [queue commandBuffer];
	[cb setLabel:@"Flycast UI"];

	MTLRenderPassDescriptor *rpd = (__bridge MTLRenderPassDescriptor *)renderPassDescriptor;
	rpd.colorAttachments[0].texture = drawable.texture;

	// Tell imgui_impl_metal about this frame *now* that we have the real
	// drawable; it reads `texture.sampleCount` + `pixelFormat` from rpd to
	// (re)build its internal pipeline state.
	ImGui_ImplMetal_NewFrame(rpd);

	id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
	[enc setLabel:@"ImGui"];
	ImGui_ImplMetal_RenderDrawData(drawData, cb, enc);
	[enc endEncoding];

	// Optional capture: FLYCAST_METAL_CAPTURE_FRAMES=N dumps the first N
	// drawable contents to /tmp/flycast-metal-frame-XX.bgra (raw header
	// 'BGRA' + uint32 w + uint32 h + pixel data). Lets us verify the
	// renderer is painting expected pixels without inspecting a screen.
	static int frameNum = 0;
	static int captureBudget = []() {
		const char *s = getenv("FLYCAST_METAL_CAPTURE_FRAMES");
		return s ? atoi(s) : 0;
	}();
	if (frameNum < captureBudget) {
		const NSUInteger w = drawable.texture.width;
		const NSUInteger h = drawable.texture.height;
		id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();
		MTLTextureDescriptor *dd = [MTLTextureDescriptor
			texture2DDescriptorWithPixelFormat:drawable.texture.pixelFormat
			width:w height:h mipmapped:NO];
		dd.usage = MTLTextureUsageUnknown;
		dd.storageMode = MTLStorageModeShared;
		id<MTLTexture> sharedTex = [dev newTextureWithDescriptor:dd];

		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit copyFromTexture:drawable.texture
			sourceSlice:0 sourceLevel:0
			sourceOrigin:MTLOriginMake(0, 0, 0)
			sourceSize:MTLSizeMake(w, h, 1)
			toTexture:sharedTex
			destinationSlice:0 destinationLevel:0
			destinationOrigin:MTLOriginMake(0, 0, 0)];
		[blit endEncoding];

		int thisFrame = frameNum;
		[cb addCompletedHandler:^(id<MTLCommandBuffer> _) {
			NSUInteger bytesPerRow = w * 4;
			std::vector<uint8_t> bgra(h * bytesPerRow);
			[sharedTex getBytes:bgra.data() bytesPerRow:bytesPerRow
				fromRegion:MTLRegionMake2D(0, 0, w, h)
				mipmapLevel:0];
			char path[256];
			snprintf(path, sizeof(path), "/tmp/flycast-metal-frame-%02d.bgra",
				thisFrame);
			FILE *f = fopen(path, "wb");
			if (f) {
				uint32_t hdr[3] = {0x41524742u, (uint32_t)w, (uint32_t)h};
				fwrite(hdr, sizeof(hdr), 1, f);
				fwrite(bgra.data(), bgra.size(), 1, f);
				fclose(f);
				NOTICE_LOG(RENDERER, "Captured driver frame %d to %s (%lux%lu)",
					thisFrame, path, (unsigned long)w, (unsigned long)h);
			}
		}];
	}
	++frameNum;

	[cb presentDrawable:drawable];
	[cb commit];

	if (renderPassDescriptor != nullptr) {
		CFBridgingRelease(renderPassDescriptor);
		renderPassDescriptor = nullptr;
	}
}

void MetalDriver::present()
{
	// Presentation is bundled with renderDrawData (presentDrawable + commit).
	// Nothing to do here.
}

ImTextureID MetalDriver::getTexture(const std::string& name)
{
	auto it = g_textures.find(name);
	if (it != g_textures.end())
		return it->second.textureId;
	return ImTextureID{};
}

ImTextureID MetalDriver::updateTexture(const std::string& name, const u8 *data,
		int width, int height, bool nearestSampling)
{
	if (!initialized) return ImTextureID{};
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr) return ImTextureID{};
	id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();

	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		width:width height:height mipmapped:NO];
	desc.usage = MTLTextureUsageShaderRead;
	id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
	if (tex == nil) return ImTextureID{};
	MTLRegion region = MTLRegionMake2D(0, 0, width, height);
	[tex replaceRegion:region mipmapLevel:0 withBytes:data bytesPerRow:width * 4];

	auto it = g_textures.find(name);
	if (it != g_textures.end())
		releaseTexture(it->second);

	MetalImTex entry;
	entry.texture = (__bridge_retained void *)tex;
	// ImGui Metal backend uses MTLTexture* as ImTextureID.
	entry.textureId = (ImTextureID)(uintptr_t)entry.texture;
	g_textures[name] = entry;
	return entry.textureId;
}

void MetalDriver::deleteTexture(const std::string& name)
{
	auto it = g_textures.find(name);
	if (it == g_textures.end()) return;
	releaseTexture(it->second);
	g_textures.erase(it);
}

#endif // USE_METAL
