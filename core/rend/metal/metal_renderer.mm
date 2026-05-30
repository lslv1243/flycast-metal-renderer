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

// Apple SDK first — `struct Rect` collision workaround.
#define Rect _CarbonRect_renamed_
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#undef Rect

#include "metal_renderer.h"
#include "metal_context.h"
#include "metal_drawer.h"
#include "metal_texture.h"
#include "metal_oit_buffer.h"
#include "rend/TexCache.h"
#include "hw/pvr/pvr_mem.h"
#include "rend/transform_matrix.h"
#include "hw/pvr/ta.h"
#include "stdclass.h"
#include "cfg/option.h"

#include <chrono>
#include <cstring>
#include <mutex>

// -----------------------------------------------------------------------------
// Metal-side renderer. Mirrors `BaseVulkanRenderer` from
// core/rend/vulkan/vulkan_renderer.cpp: holds the texture cache, computes
// the projection matrix per frame, owns the depth attachment, dispatches
// the TA context to MetalDrawer, and implements RenderFramebuffer for FMVs
// via a VRAM-blit + fullscreen quad.
// -----------------------------------------------------------------------------
namespace {

class MetalRenderer : public Renderer
{
public:
	MetalRenderer(bool oit) : oitMode(oit) {}
	~MetalRenderer() override { Term(); }

	bool Init() override
	{
		if (!MetalContext::Instance() || MetalContext::Instance()->device() == nullptr) {
			ERROR_LOG(RENDERER, "MetalRenderer::Init: MetalContext has no device");
			return false;
		}
		if (!_drawer.init()) {
			ERROR_LOG(RENDERER, "MetalRenderer::Init: drawer init failed");
			return false;
		}
		NOTICE_LOG(RENDERER, "MetalRenderer init OK (oit=%d)", (int)oitMode);
		startTime = std::chrono::steady_clock::now();
		return true;
	}

	void Term() override
	{
		_drawer.term();
		_textureCache.Clear();
		if (_offscreenTexture != nullptr) {
			CFBridgingRelease(_offscreenTexture);
			_offscreenTexture = nullptr;
		}
		if (_depthTexture != nullptr) {
			CFBridgingRelease(_depthTexture);
			_depthTexture = nullptr;
		}
		if (_rttDepthTexture != nullptr) {
			CFBridgingRelease(_rttDepthTexture);
			_rttDepthTexture = nullptr;
		}
		if (_fmvTexture != nullptr) {
			CFBridgingRelease(_fmvTexture);
			_fmvTexture = nullptr;
		}
		if (_fmvSampler != nullptr) {
			CFBridgingRelease(_fmvSampler);
			_fmvSampler = nullptr;
		}
		if (_fogTexture != nullptr) {
			CFBridgingRelease(_fogTexture);
			_fogTexture = nullptr;
		}
		if (_fogSampler != nullptr) {
			CFBridgingRelease(_fogSampler);
			_fogSampler = nullptr;
		}
		if (_paletteTexture != nullptr) {
			CFBridgingRelease(_paletteTexture);
			_paletteTexture = nullptr;
		}
		if (_paletteSampler != nullptr) {
			CFBridgingRelease(_paletteSampler);
			_paletteSampler = nullptr;
		}
	}

	BaseTextureCacheData *GetTexture(TSP tsp, TCW tcw, int area) override
	{
		MetalTexture *tex = _textureCache.getTextureCacheData(tsp, tcw, area);
		if (tex->NeedsUpdate()) {
			if (!tex->Update())
				return nullptr;
		} else if (tex->IsCustomTextureAvailable()) {
			tex->CheckCustomTexture();
		}
		return tex;
	}

	void Process(TA_context *ctx) override
	{
		// Process runs on the emu thread which has no AppKit runloop
		// draining the outermost autorelease pool. Wrap so the per-frame
		// MTLTextureDescriptor / MTLSamplerDescriptor temporaries from
		// checkFogTexture / checkPaletteTexture / texture cache uploads
		// don't accumulate until the process exits.
		@autoreleasepool {
			_pendingContext = ctx;
			// A non-RTT TA context replaces whatever the previous frame
			// was showing (game or FMV). Matches Vulkan
			// BaseVulkanRenderer::Process (vulkan_renderer.cpp:91).
			// Without this, an FMV that already played remains drawn on
			// every frame where ctx is later dropped (nil drawable etc).
			// Also clear clearLastFrame so RenderLastFrame() stops
			// asking the host to repaint the previous frame.
			if (!ctx->rend.isRTT) {
				_fmvTextureReady = false;
				clearLastFrame = false;
			}
			if (resetTextureCache) {
				_textureCache.Clear();
				resetTextureCache = false;
			}
			_textureCache.CollectCleanup();
			ta_parse(ctx, true);
			checkFogTexture();
			checkPaletteTexture();
		}
	}

	void checkPaletteTexture()
	{
		if (!updatePalette && _paletteTexture != nullptr) return;
		updatePalette = false;
		auto *mctx = MetalContext::Instance();
		if (mctx == nullptr || mctx->device() == nullptr) return;
		id<MTLDevice> dev = (__bridge id<MTLDevice>)mctx->device();
		if (_paletteTexture == nullptr) {
			MTLTextureDescriptor *desc = [MTLTextureDescriptor
				texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
				width:1024 height:1 mipmapped:NO];
			desc.usage = MTLTextureUsageShaderRead;
			desc.storageMode = MTLStorageModeShared;
			id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
			_paletteTexture = (__bridge_retained void *)tex;
		}
		id<MTLTexture> tex = (__bridge id<MTLTexture>)_paletteTexture;
		MTLRegion region = MTLRegionMake2D(0, 0, 1024, 1);
		[tex replaceRegion:region mipmapLevel:0
			withBytes:palette32_ram bytesPerRow:1024 * 4];

		// Nearest sampler — paletted lookup needs exact index→color
		// mapping; linear filtering blends adjacent palette entries.
		if (_paletteSampler == nullptr) {
			MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
			sd.minFilter = MTLSamplerMinMagFilterNearest;
			sd.magFilter = MTLSamplerMinMagFilterNearest;
			sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
			sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
			id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
			_paletteSampler = (__bridge_retained void *)smp;
		}
	}

	void checkFogTexture()
	{
		if (!config::Fog) return;
		if (!updateFogTable && _fogTexture != nullptr) return;
		updateFogTable = false;

		u8 texData[256];
		MakeFogTexture(texData);
		auto *mctx = MetalContext::Instance();
		if (mctx == nullptr || mctx->device() == nullptr) return;
		id<MTLDevice> dev = (__bridge id<MTLDevice>)mctx->device();

		if (_fogTexture == nullptr) {
			MTLTextureDescriptor *desc = [MTLTextureDescriptor
				texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
				width:128 height:2 mipmapped:NO];
			desc.usage = MTLTextureUsageShaderRead;
			desc.storageMode = MTLStorageModeShared;
			id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
			_fogTexture = (__bridge_retained void *)tex;
		}
		id<MTLTexture> tex = (__bridge id<MTLTexture>)_fogTexture;
		MTLRegion region = MTLRegionMake2D(0, 0, 128, 2);
		[tex replaceRegion:region mipmapLevel:0 withBytes:texData bytesPerRow:128];

		if (_fogSampler == nullptr) {
			MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
			sd.minFilter = MTLSamplerMinMagFilterLinear;
			sd.magFilter = MTLSamplerMinMagFilterLinear;
			sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
			sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
			id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
			_fogSampler = (__bridge_retained void *)smp;
		}
	}

	// -- RTT path. Render the pending TA context (which has isRTT=true) to a
	// MetalTexture allocated for the target VRAM address.
	void renderToTexture(id<MTLCommandQueue> queue)
	{
		if (_pendingContext == nullptr) return;
		rend_context& rc = _pendingContext->rend;
		if (!rc.isRTT) return;

		u32 width = rc.framebufferWidth;
		u32 height = rc.framebufferHeight;
		if (width == 0 || height == 0) return;
		u32 textureAddr = rc.fb_W_SOF1 & VRAM_MASK;

		// Get the RTT texture (creates if needed). The TexCache keys it by
		// the VRAM address so subsequent normal passes that sample at the
		// same address pick up our render result.
		int wpo2 = (int)width, hpo2 = (int)height;
		getPvrFramebufferSize(rc, wpo2, hpo2);
		(void)wpo2; (void)hpo2;
		MetalTexture *target = _textureCache.getRTTexture(textureAddr,
				rc.fb_W_CTRL.fb_packmode, width, height);
		target->setupAsRenderTarget(width, height);
		void *handle = target->getHandle();
		if (handle == nullptr) return;
		id<MTLTexture> mtlTex = (__bridge id<MTLTexture>)handle;

		// Reuse a depth attachment scaled to the RTT size.
		id<MTLTexture> rttDepth = ensureRTTDepthTexture(width, height);

		id<MTLCommandBuffer> cb = [queue commandBuffer];
		[cb setLabel:@"Flycast RTT"];

		MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor new];
		rpd.colorAttachments[0].texture = mtlTex;
		rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
		rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
		rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
		rpd.depthAttachment.texture = rttDepth;
		rpd.depthAttachment.loadAction = MTLLoadActionClear;
		rpd.depthAttachment.clearDepth = 0.0;
		rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
		rpd.stencilAttachment.texture = rttDepth;
		rpd.stencilAttachment.loadAction = MTLLoadActionClear;
		rpd.stencilAttachment.clearStencil = 0;
		rpd.stencilAttachment.storeAction = MTLStoreActionDontCare;

		id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
		[enc setLabel:@"RTT"];
		MTLViewport vp = { 0.0, 0.0, (double)width, (double)height, 0.0, 1.0 };
		[enc setViewport:vp];

		_matrices.CalcMatrices(&rc, (int)width, (int)height);
		bool rttDrew = _drawer.draw(_pendingContext, _matrices,
				(__bridge void *)cb, (__bridge void *)enc,
				_fogTexture, _fogSampler,
				_paletteTexture, _paletteSampler,
				width, height);
		[enc endEncoding];

		if (!rttDrew) {
			// draw() bailed (empty rc, alloc fail) — the RTT texture
			// contains only the clear color. Commit the cb so the GPU
			// queue stays in order, but don't mark the texture as
			// up-to-date or do VRAM readback: subsequent passes that
			// sample at this address should fall through to the cached
			// content rather than seeing a black image.
			[cb commit];
			return;
		}

		// RenderToTextureBuffer: if set, copy the rendered RTT image back
		// to VRAM so games that read it from SH4 (CPU-side framebuffer
		// effects, software decompression, palette tricks) see the
		// rendered pixels. Vulkan's TextureDrawer::EndRenderPass does
		// the equivalent with copyImageToBuffer + WriteTextureToVRam.
		id<MTLBuffer> readbackBuf = nil;
		if (config::RenderToTextureBuffer)
		{
			id<MTLDevice> dev = (__bridge id<MTLDevice>)MetalContext::Instance()->device();
			readbackBuf = [dev newBufferWithLength:(NSUInteger)width * height * 4
				options:MTLResourceStorageModeShared];
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			[blit setLabel:@"RTT readback"];
			[blit copyFromTexture:mtlTex
				sourceSlice:0 sourceLevel:0
				sourceOrigin:MTLOriginMake(0, 0, 0)
				sourceSize:MTLSizeMake(width, height, 1)
				toBuffer:readbackBuf
				destinationOffset:0
				destinationBytesPerRow:width * 4
				destinationBytesPerImage:width * height * 4];
			[blit endEncoding];
		}

		MetalDrawer *drawerPtr = &_drawer;
		[cb addCompletedHandler:^(id<MTLCommandBuffer> _) {
			drawerPtr->signalFrameComplete();
		}];
		[cb commit];

		if (config::RenderToTextureBuffer && readbackBuf != nil)
		{
			// Block until the GPU finishes — the SH4-side will read
			// VRAM next.
			[cb waitUntilCompleted];
			u16 *dst = (u16 *)&vram[textureAddr];
			WriteTextureToVRam(width, height,
					(const u8 *)[readbackBuf contents], dst,
					rc.fb_W_CTRL,
					rc.fb_W_LINESTRIDE * 8,
					rc.fbClip);
		}

		// Mark the texture as up-to-date in the cache so subsequent normal
		// rendering can sample it.
		target->dirty = 0;
		target->unprotectVRam();
	}

	id<MTLTexture> ensureRTTDepthTexture(u32 width, u32 height)
	{
		id<MTLTexture> tex = (__bridge id<MTLTexture>)_rttDepthTexture;
		if (tex != nil && tex.width >= width && tex.height >= height)
			return tex;
		if (_rttDepthTexture != nullptr) {
			CFBridgingRelease(_rttDepthTexture);
			_rttDepthTexture = nullptr;
		}
		id<MTLDevice> dev = (__bridge id<MTLDevice>)MetalContext::Instance()->device();
		MTLTextureDescriptor *dd = [MTLTextureDescriptor
			texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
			width:width height:height mipmapped:NO];
		dd.usage = MTLTextureUsageRenderTarget;
		dd.storageMode = MTLStorageModePrivate;
		tex = [dev newTextureWithDescriptor:dd];
		_rttDepthTexture = (__bridge_retained void *)tex;
		return tex;
	}

	bool Render() override
	{
		// Render runs on the emu thread; without an autoreleasepool the
		// per-frame MTLRenderPassDescriptor + encoder + cb + temporary
		// MTLTextureDescriptor chains accumulate until the process exits.
		@autoreleasepool {
			return renderImpl();
		}
	}

	bool renderImpl()
	{
		auto *mctx = MetalContext::Instance();
		if (mctx == nullptr || mctx->metalLayer() == nullptr)
			return true;

		id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)mctx->commandQueue();

		if (_pendingContext != nullptr && _pendingContext->rend.isRTT) {
			renderToTexture(queue);
			_pendingContext = nullptr;
			return true;
		}

		// Compute the emulator's internal render resolution (matches Vulkan).
		// Rendering at this resolution instead of the drawable's native size
		// reduces fragment count and decouples geometry encoding from
		// drawable acquisition.
		NSUInteger fbW = 0, fbH = 0;
		if (_pendingContext != nullptr) {
			fbW = _pendingContext->rend.framebufferWidth;
			fbH = _pendingContext->rend.framebufferHeight;
		}

		CAMetalLayer *layer = (__bridge CAMetalLayer *)mctx->metalLayer();

		// Fall back to drawable size for FMV/empty frames.
		if (fbW == 0 || fbH == 0) {
			CGSize sz = layer.drawableSize;
			fbW = sz.width > 0 ? (NSUInteger)sz.width : 640;
			fbH = sz.height > 0 ? (NSUInteger)sz.height : 480;
		}

		id<MTLTexture> offscreen = ensureOffscreenTexture(fbW, fbH);
		id<MTLTexture> depthTex = ensureDepthTexture(fbW, fbH);

		id<MTLCommandBuffer> cb = [queue commandBuffer];
		[cb setLabel:@"Flycast frame"];

		const MTLStoreAction depthStore = oitMode
			? MTLStoreActionStore : MTLStoreActionDontCare;

		MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor new];
		rpd.colorAttachments[0].texture = offscreen;
		rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
		rpd.colorAttachments[0].clearColor = MTLClearColorMake(
				VO_BORDER_COL.red(), VO_BORDER_COL.green(),
				VO_BORDER_COL.blue(), 1.0);
		rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
		rpd.depthAttachment.texture = depthTex;
		rpd.depthAttachment.loadAction = MTLLoadActionClear;
		rpd.depthAttachment.clearDepth = 0.0;
		rpd.depthAttachment.storeAction = depthStore;
		rpd.stencilAttachment.texture = depthTex;
		rpd.stencilAttachment.loadAction = MTLLoadActionClear;
		rpd.stencilAttachment.clearStencil = 0;
		rpd.stencilAttachment.storeAction = oitMode
			? MTLStoreActionStore : MTLStoreActionDontCare;

		id<MTLRenderCommandEncoder> enc =
			[cb renderCommandEncoderWithDescriptor:rpd];
		[enc setLabel:@"Flycast game"];

		MTLViewport vp = { 0.0, 0.0, (double)fbW, (double)fbH, 0.0, 1.0 };
		[enc setViewport:vp];

		bool drewAnything = false;
		bool drawerEntered = false;

		if (_pendingContext != nullptr && !_pendingContext->rend.isRTT) {
			drawerEntered = true;
			_matrices.CalcMatrices(&_pendingContext->rend, (int)fbW, (int)fbH);
			drewAnything = _drawer.draw(_pendingContext, _matrices,
					(__bridge void *)cb, (__bridge void *)enc,
					_fogTexture, _fogSampler,
					_paletteTexture, _paletteSampler,
					(u32)fbW, (u32)fbH,
					oitMode);

			// OIT path: after the regular OP/PT/TR/MV pass, run the OIT
			// writer + resolve passes for proper per-pixel transparency.
			// Gate on drewAnything — if draw() bailed early (empty rc
			// or alloc failure), _lastVBHandle/_lastIBHandle are stale
			// (they point at last frame's pool slot which may have been
			// recycled). drawOITTr would replay garbage geometry.
			if (oitMode && drewAnything) {
				[enc endEncoding];
				_drawer.oitBuffers()->init((int)fbW, (int)fbH);
				_drawer.oitBuffers()->resetCounter((__bridge void *)cb);

				MTLRenderPassDescriptor *wpd = [MTLRenderPassDescriptor new];
				wpd.colorAttachments[0].texture = offscreen;
				wpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
				wpd.colorAttachments[0].storeAction = MTLStoreActionStore;
				wpd.depthAttachment.texture = depthTex;
				wpd.depthAttachment.loadAction = MTLLoadActionLoad;
				wpd.depthAttachment.storeAction = MTLStoreActionDontCare;
				id<MTLRenderCommandEncoder> wenc =
					[cb renderCommandEncoderWithDescriptor:wpd];
				[wenc setLabel:@"OIT writer"];
				[wenc setViewport:vp];
				_drawer.drawOITTr(_pendingContext, (__bridge void *)wenc,
						_matrices, (u32)fbW, (u32)fbH);
				[wenc endEncoding];

				MTLRenderPassDescriptor *rpd2 = [MTLRenderPassDescriptor new];
				rpd2.colorAttachments[0].texture = offscreen;
				rpd2.colorAttachments[0].loadAction = MTLLoadActionLoad;
				rpd2.colorAttachments[0].storeAction = MTLStoreActionStore;
				rpd2.depthAttachment.texture = depthTex;
				rpd2.depthAttachment.loadAction = MTLLoadActionLoad;
				rpd2.depthAttachment.storeAction = MTLStoreActionDontCare;
				id<MTLRenderCommandEncoder> renc =
					[cb renderCommandEncoderWithDescriptor:rpd2];
				[renc setLabel:@"OIT resolve"];
				[renc setViewport:vp];
				_drawer.drawOITResolve((__bridge void *)renc, (u32)fbW);
				[renc endEncoding];

				enc = nil;
				_pendingContext = nullptr;
				goto skip_main_enc_end;
			}
		}
		_pendingContext = nullptr;

		if (_fmvTextureReady) {
			drawFmvQuad(enc, fbW, fbH);
			drewAnything = true;
		}

		(void)drewAnything;

		[enc endEncoding];
	skip_main_enc_end:

		// Acquire the drawable only now — all heavy rendering is done
		// into the offscreen texture. This minimizes the time the
		// drawable is held and avoids nextDrawable stalls blocking the
		// geometry encoding.
		id<CAMetalDrawable> drawable = [layer nextDrawable];
		if (drawable == nil) {
			if (drawerEntered && drewAnything) {
				MetalDrawer *drawerPtr = &_drawer;
				[cb addCompletedHandler:^(id<MTLCommandBuffer> _) {
					drawerPtr->signalFrameComplete();
				}];
			}
			[cb commit];
			return true;
		}

		// Blit offscreen → drawable (scales if resolutions differ).
		const NSUInteger dw = drawable.texture.width;
		const NSUInteger dh = drawable.texture.height;
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		[blit setLabel:@"Flycast blit to drawable"];
		if (fbW == dw && fbH == dh) {
			[blit copyFromTexture:offscreen toTexture:drawable.texture];
		} else {
			// Scaled blit via a tiny render pass with a fullscreen quad.
			[blit endEncoding];
			blit = nil;
			MTLRenderPassDescriptor *blitRpd = [MTLRenderPassDescriptor new];
			blitRpd.colorAttachments[0].texture = drawable.texture;
			blitRpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
			blitRpd.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLRenderCommandEncoder> blitEnc =
				[cb renderCommandEncoderWithDescriptor:blitRpd];
			[blitEnc setLabel:@"Flycast scale blit"];
			MTLViewport blitVp = { 0, 0, (double)dw, (double)dh, 0, 1 };
			[blitEnc setViewport:blitVp];
			void *blitPipe = _drawer.pipelines()->getFullscreenQuadPipeline();
			if (blitPipe != nullptr) {
				[blitEnc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)blitPipe];
				[blitEnc setFragmentTexture:offscreen atIndex:0];
				if (_fogSampler != nullptr)
					[blitEnc setFragmentSamplerState:(__bridge id<MTLSamplerState>)_fogSampler atIndex:0];
				[blitEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			}
			[blitEnc endEncoding];
		}
		if (blit != nil)
			[blit endEncoding];

		static int frameNum = 0;
		static int captureBudget = -1;
		static int captureSkip = 0;
		if (captureBudget < 0) {
			const char *s = getenv("FLYCAST_GAME_CAPTURE_FRAMES");
			if (s == nullptr) { captureBudget = 0; }
			else {
				const char *at = strchr(s, '@');
				captureBudget = atoi(s);
				captureSkip = at ? atoi(at + 1) : 0;
			}
		}
		if (frameNum >= captureSkip
				&& frameNum - captureSkip < captureBudget)
			captureFrame(mctx, cb, drawable, frameNum - captureSkip);
		++frameNum;

		static bool wantGenericCapture =
				getenv("FLYCAST_CAPTURE_FRAMES") != nullptr
				|| getenv("FLYCAST_CAPTURE_AFTER_LOAD") != nullptr;
		dispatch_semaphore_t captureSem = nullptr;
		if (wantGenericCapture) {
			captureSem = dispatch_semaphore_create(0);
			captureLastFrame(mctx, cb, drawable, captureSem);
		}

		[cb presentDrawable:drawable];
		if (drawerEntered && drewAnything) {
			MetalDrawer *drawerPtr = &_drawer;
			[cb addCompletedHandler:^(id<MTLCommandBuffer> _) {
				drawerPtr->signalFrameComplete();
			}];
		}
		[cb commit];
		if (captureSem != nullptr) {
			dispatch_semaphore_wait(captureSem, DISPATCH_TIME_FOREVER);
		}
		return true;
	}

	void RenderFramebuffer(const FramebufferInfo& info) override
	{
		// Per-frame entry point — wrap so any FMV-texture-upload
		// autoreleased temporaries drain immediately.
		@autoreleasepool {
			auto *mctx = MetalContext::Instance();
			if (mctx == nullptr || mctx->device() == nullptr)
				return;

			int width = 1, height = 1;
			if (info.fb_r_ctrl.fb_enable == 0 || info.vo_control.blank_video == 1) {
				// Video disabled — single-pixel border colour.
				u8 rgba[4] = {
					(u8)info.vo_border_col._red,
					(u8)info.vo_border_col._green,
					(u8)info.vo_border_col._blue,
					255 };
				uploadFmvTexture(1, 1, rgba);
			} else {
				PixelBuffer<u32> pb;
				ReadFramebuffer<BGRAPacker>(info, pb, width, height);
				uploadFmvTexture(width, height, (const u8 *)pb.data());
			}
			_fmvTextureReady = true;
		}
	}

	bool Present() override { return true; }

	bool RenderLastFrame() override
	{
		// When a save state is loaded, Renderer_if sets clearLastFrame=true.
		// Until the next non-RTT TA context arrives, the host should keep
		// showing the previous frame instead of going black for a moment.
		// Process() resets clearLastFrame=false once a non-RTT ctx lands.
		return !clearLastFrame;
	}

	bool GetLastFrame(std::vector<u8>& data, int& width, int& height) override
	{
		// Used by Renderer_if's FLYCAST_CAPTURE_FRAMES hook.
		std::lock_guard<std::mutex> lock(_lastFrameMutex);
		if (_lastFrameRGB.empty()) return false;
		data = _lastFrameRGB;
		width = _lastFrameWidth;
		height = _lastFrameHeight;
		return true;
	}

	void captureLastFrame(MetalContext *ctx,
			id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable,
			dispatch_semaphore_t doneSem)
	{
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

		auto *self = this;
		[cb addCompletedHandler:^(id<MTLCommandBuffer> _) {
			NSUInteger bytesPerRow = w * 4;
			std::vector<u8> rgba(h * bytesPerRow);
			std::vector<u8> bgra(h * bytesPerRow);
			[sharedTex getBytes:bgra.data() bytesPerRow:bytesPerRow
				fromRegion:MTLRegionMake2D(0, 0, w, h)
				mipmapLevel:0];
			for (size_t i = 0; i < bgra.size(); i += 4) {
				rgba[i + 0] = bgra[i + 2];
				rgba[i + 1] = bgra[i + 1];
				rgba[i + 2] = bgra[i + 0];
				rgba[i + 3] = bgra[i + 3];
			}
			{
				std::lock_guard<std::mutex> lock(self->_lastFrameMutex);
				self->_lastFrameWidth = (int)w;
				self->_lastFrameHeight = (int)h;
				self->_lastFrameRGB.swap(rgba);
			}
			if (doneSem != nullptr)
				dispatch_semaphore_signal(doneSem);
		}];
	}

private:
	// ---------------------------------------------------------------------
	// Depth attachment
	// ---------------------------------------------------------------------
	id<MTLTexture> ensureDepthTexture(NSUInteger dw, NSUInteger dh)
	{
		// In non-OIT mode the depth attachment is only used within a
		// single encoder (the main pass — ModVol Final reads stencil
		// via tile memory in the same encoder). On Apple Silicon that
		// means we can use MTLStorageModeMemoryless: tile memory only,
		// never spills to DRAM, no writeback bandwidth, no resident
		// memory footprint for the depth+stencil buffer.
		// In OIT mode the depth/stencil must survive across encoders
		// (main → writer → resolve), so we need Private storage.
		MTLStorageMode wantStorage = oitMode
			? MTLStorageModePrivate : MTLStorageModeMemoryless;
		id<MTLTexture> depthTex = (__bridge id<MTLTexture>)_depthTexture;
		if (depthTex != nil
				&& depthTex.width == dw
				&& depthTex.height == dh
				&& depthTex.storageMode == wantStorage)
			return depthTex;
		if (_depthTexture != nullptr) {
			CFBridgingRelease(_depthTexture);
			_depthTexture = nullptr;
		}
		id<MTLDevice> dev = (__bridge id<MTLDevice>)MetalContext::Instance()->device();
		MTLTextureDescriptor *dd = [MTLTextureDescriptor
			texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
			width:dw height:dh mipmapped:NO];
		dd.usage = MTLTextureUsageRenderTarget;
		dd.storageMode = wantStorage;
		depthTex = [dev newTextureWithDescriptor:dd];
		_depthTexture = (__bridge_retained void *)depthTex;
		return depthTex;
	}

	// ---------------------------------------------------------------------
	// Offscreen colour attachment (emulator internal resolution)
	// ---------------------------------------------------------------------
	id<MTLTexture> ensureOffscreenTexture(NSUInteger w, NSUInteger h)
	{
		id<MTLTexture> tex = (__bridge id<MTLTexture>)_offscreenTexture;
		if (tex != nil && tex.width == w && tex.height == h)
			return tex;
		if (_offscreenTexture != nullptr) {
			CFBridgingRelease(_offscreenTexture);
			_offscreenTexture = nullptr;
		}
		id<MTLDevice> dev = (__bridge id<MTLDevice>)MetalContext::Instance()->device();
		MTLTextureDescriptor *dd = [MTLTextureDescriptor
			texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
			width:w height:h mipmapped:NO];
		dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		dd.storageMode = MTLStorageModePrivate;
		tex = [dev newTextureWithDescriptor:dd];
		_offscreenTexture = (__bridge_retained void *)tex;
		return tex;
	}

	// ---------------------------------------------------------------------
	// FMV upload + draw
	// ---------------------------------------------------------------------
	void uploadFmvTexture(int width, int height, const u8 *data)
	{
		auto *mctx = MetalContext::Instance();
		if (mctx == nullptr || mctx->device() == nullptr) return;
		id<MTLDevice> dev = (__bridge id<MTLDevice>)mctx->device();

		id<MTLTexture> tex = (__bridge id<MTLTexture>)_fmvTexture;
		if (tex == nil || (int)tex.width != width || (int)tex.height != height
				|| tex.pixelFormat != MTLPixelFormatBGRA8Unorm) {
			if (_fmvTexture != nullptr) {
				CFBridgingRelease(_fmvTexture);
				_fmvTexture = nullptr;
			}
			MTLTextureDescriptor *desc = [MTLTextureDescriptor
				texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
				width:(NSUInteger)width height:(NSUInteger)height mipmapped:NO];
			desc.usage = MTLTextureUsageShaderRead;
			desc.storageMode = MTLStorageModeShared;
			tex = [dev newTextureWithDescriptor:desc];
			_fmvTexture = (__bridge_retained void *)tex;
		}
		MTLRegion region = MTLRegionMake2D(0, 0, width, height);
		[tex replaceRegion:region mipmapLevel:0
			withBytes:data bytesPerRow:(NSUInteger)width * 4];

		if (_fmvSampler == nullptr) {
			MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
			sd.minFilter = MTLSamplerMinMagFilterLinear;
			sd.magFilter = MTLSamplerMinMagFilterLinear;
			sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
			sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
			id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
			_fmvSampler = (__bridge_retained void *)smp;
		}
	}

	void drawFmvQuad(id<MTLRenderCommandEncoder> enc, NSUInteger dw, NSUInteger dh)
	{
		if (_fmvTexture == nullptr) return;
		auto *mgr = _drawer.pipelines();
		if (mgr == nullptr) return;
		void *pipe = mgr->getFullscreenQuadPipeline();
		if (pipe == nullptr) return;
		[enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)pipe];
		MTLScissorRect scissor = { 0, 0, dw, dh };
		[enc setScissorRect:scissor];
		[enc setFragmentTexture:(__bridge id<MTLTexture>)_fmvTexture atIndex:0];
		[enc setFragmentSamplerState:(__bridge id<MTLSamplerState>)_fmvSampler atIndex:0];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	}

	// ---------------------------------------------------------------------
	// Debug capture path (raw BGRA dump). Same as before.
	// ---------------------------------------------------------------------
	void captureFrame(MetalContext *ctx, id<MTLCommandBuffer> cb,
			id<CAMetalDrawable> drawable, int frameNum)
	{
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

		[cb addCompletedHandler:^(id<MTLCommandBuffer> _) {
			NSUInteger bytesPerRow = w * 4;
			std::vector<uint8_t> bgra(h * bytesPerRow);
			[sharedTex getBytes:bgra.data() bytesPerRow:bytesPerRow
				fromRegion:MTLRegionMake2D(0, 0, w, h)
				mipmapLevel:0];
			char path[256];
			snprintf(path, sizeof(path), "/tmp/flycast-game-frame-%02d.bgra",
				frameNum);
			FILE *f = fopen(path, "wb");
			if (f) {
				uint32_t hdr[3] = {0x41524742u, (uint32_t)w, (uint32_t)h};
				fwrite(hdr, sizeof(hdr), 1, f);
				fwrite(bgra.data(), bgra.size(), 1, f);
				fclose(f);
				NOTICE_LOG(RENDERER, "Captured frame %d to %s (%lux%lu)",
					frameNum, path, (unsigned long)w, (unsigned long)h);
			}
		}];
	}

	bool oitMode;
	void *_offscreenTexture = nullptr;
	void *_depthTexture = nullptr;
	void *_rttDepthTexture = nullptr;
	void *_fmvTexture = nullptr;
	void *_fmvSampler = nullptr;
	void *_fogTexture = nullptr;
	void *_fogSampler = nullptr;
	void *_paletteTexture = nullptr;
	void *_paletteSampler = nullptr;
	bool _fmvTextureReady = false;
	TA_context *_pendingContext = nullptr;
	MetalDrawer _drawer;

	// Snapshot of the last presented drawable, populated on each Render()
	// for the Renderer-agnostic FLYCAST_CAPTURE_FRAMES hook. The Metal
	// completion handler runs on a GPU-driven thread; GetLastFrame is
	// called from the main thread immediately after Render() returns.
	// `_lastFrameMutex` serializes the async write against the sync read
	// and against Term()-time teardown.
	std::vector<u8> _lastFrameRGB;
	int _lastFrameWidth = 0;
	int _lastFrameHeight = 0;
	std::mutex _lastFrameMutex;
	BaseTextureCache<MetalTexture> _textureCache;
	// Metal clip space is +Y up (like OpenGL / DirectX); TransformMatrix's
	// default `directx=false` produces a Y-down matrix that's correct for
	// Vulkan but Y-flipped on Metal. Pass directx=true so the matrix
	// negates Y to match Metal's NDC convention.
	TransformMatrix _matrices{ /*directx*/ true };
	std::chrono::steady_clock::time_point startTime;
};

} // namespace

Renderer *rend_Metal()    { return new MetalRenderer(false); }
Renderer *rend_OITMetal() { return new MetalRenderer(true);  }

#endif // USE_METAL
