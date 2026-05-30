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

// Carbon `struct Rect` collision workaround — same pattern as
// metal_renderer.mm / metal_context.mm.
#define Rect _CarbonRect_renamed_
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#undef Rect

#include "metal_texture.h"
#include "metal_context.h"
#include "stdclass.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

// PVR TextureType -> MTLPixelFormat + bytes-per-pixel for level 0.
//
// Notes:
// - PVR _5551 is 1555 (alpha in high bit). Metal's BGR5A1Unorm matches that
//   when the data is in the same bit layout the Dreamcast emits (R5G5B5A1
//   little-endian — see Vulkan's eR5G5B5A1UnormPack16). On Metal we use
//   BGR5A1Unorm because the texconv produces blue-first.
// - PVR _4444 is ABGR4 in little-endian; Metal's ABGR4Unorm matches.
// - The 8888 path expects RGBA8 from the texconv (matches Vulkan path).
// - Paletted formats and YUV/Bumpmap are decoded by the TexCache layer to
//   BGRA8 (when Force32BitTexture returns true) — we never see them here as
//   their original PVR encoding.
struct MtlFormatInfo {
	MTLPixelFormat fmt;
	u32 bytesPerPixel;
};

MtlFormatInfo pvrToMetal(TextureType type)
{
	// The packed-16bpp formats (BGR5A1 / B5G6R5 / ABGR4) are macOS 11+
	// API-availability-wise but always available at runtime on Apple
	// Silicon (this fork's only target). Guard with @available to keep
	// clang's deployment-target check quiet without forcing a project-wide
	// minimum bump.
	switch (type)
	{
	case TextureType::_5551:
		if (@available(macOS 11.0, iOS 8.0, *))
			return { MTLPixelFormatBGR5A1Unorm, 2 };
		return { MTLPixelFormatRGBA8Unorm, 4 };
	case TextureType::_565:
		if (@available(macOS 11.0, iOS 8.0, *))
			return { MTLPixelFormatB5G6R5Unorm, 2 };
		return { MTLPixelFormatRGBA8Unorm, 4 };
	case TextureType::_4444:
		if (@available(macOS 11.0, iOS 8.0, *))
			return { MTLPixelFormatABGR4Unorm, 2 };
		return { MTLPixelFormatRGBA8Unorm, 4 };
	case TextureType::_8888:
		return { MTLPixelFormatRGBA8Unorm, 4 };
	case TextureType::_8:
		// 8bpp palette-index — we shouldn't reach this path because the
		// cache forces 32-bit conversion for paletted formats, but expose
		// R8Unorm to match Vulkan's R8Unorm fallback if it ever does.
		return { MTLPixelFormatR8Unorm, 1 };
	}
	return { MTLPixelFormatRGBA8Unorm, 4 };
}

// Returns true if the device supports the given native PVR format AND
// the byte order matches what Flycast's TexCache produces.
//
// Apple's 16-bit packed formats (BGR5A1Unorm, B5G6R5Unorm, ABGR4Unorm)
// are B-channel-first, while Vulkan/GL Flycast packs them R-first
// (eR5G5B5A1UnormPack16 etc.) — so if we naively claim BGR5A1 for a
// 5551 texture, R and B end up swapped. Returning false here makes
// `Force32BitTexture` route the upload through `texconv32` which
// produces canonical RGBA8 we can sample without a swizzle.
bool deviceSupportsFormat(TextureType type)
{
	switch (type)
	{
	case TextureType::_5551:
	case TextureType::_565:
	case TextureType::_4444:
		// Native formats are B-first; force 32-bit conversion to RGBA8
		// so byte order matches the texconv output.
		return false;
	case TextureType::_8888:
		return true;
	case TextureType::_8:
		// 8bpp palette indices — TexCache feeds the shader-side palette
		// path; the texture itself is sampled as R8 by the fragment
		// shader's palette lookup.
		return true;
	}
	return true;
}

} // anonymous namespace

// -----------------------------------------------------------------------------
// MetalTexture
// -----------------------------------------------------------------------------

MetalTexture::MetalTexture(MetalTexture&& other) noexcept
	: BaseTextureCacheData(std::move(other))
{
	std::swap(_texture, other._texture);
	std::swap(widthPx, other.widthPx);
	std::swap(heightPx, other.heightPx);
	std::swap(mipLevels, other.mipLevels);
	std::swap(storedPixelFormat, other.storedPixelFormat);
}

MetalTexture::~MetalTexture()
{
	releaseTexture();
}

void MetalTexture::releaseTexture()
{
	if (_texture != nullptr) {
		CFBridgingRelease(_texture);
		_texture = nullptr;
	}
	widthPx = heightPx = 0;
	mipLevels = 1;
	storedPixelFormat = 0;
}

bool MetalTexture::Force32BitTexture(TextureType type) const
{
	return !deviceSupportsFormat(type);
}

void MetalTexture::createTexture(u32 width, u32 height, int mtlPixelFormat,
		u32 levels)
{
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr) {
		ERROR_LOG(RENDERER, "MetalTexture: no MetalContext device");
		return;
	}
	id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();

	MTLTextureDescriptor *desc = [MTLTextureDescriptor
			texture2DDescriptorWithPixelFormat:(MTLPixelFormat)mtlPixelFormat
			width:width height:height
			mipmapped:(levels > 1) ? YES : NO];
	desc.mipmapLevelCount = levels;
	desc.usage = MTLTextureUsageShaderRead;
	// Private storage would be faster but requires a staging blit; for now
	// we use Shared (CPU-writable, GPU-readable) which is what Vulkan's
	// LinearTiled path does anyway. PVR textures are small (≤1024² typical).
	desc.storageMode = MTLStorageModeShared;

	id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
	if (tex == nil) {
		ERROR_LOG(RENDERER, "MetalTexture: newTextureWithDescriptor failed (%ux%u fmt=%d)",
				width, height, mtlPixelFormat);
		return;
	}

	releaseTexture();
	_texture = (__bridge_retained void *)tex;
	widthPx = width;
	heightPx = height;
	mipLevels = levels;
	storedPixelFormat = mtlPixelFormat;
}

void MetalTexture::uploadLevel(u32 level, u32 width, u32 height,
		const u8 *data, u32 bytesPerRow)
{
	if (_texture == nullptr) return;
	id<MTLTexture> tex = (__bridge id<MTLTexture>)_texture;
	MTLRegion region = MTLRegionMake2D(0, 0, width, height);
	[tex replaceRegion:region
			mipmapLevel:level
			withBytes:data
			bytesPerRow:bytesPerRow];
}

void MetalTexture::generateMipmapsViaBlit()
{
	if (_texture == nullptr) return;
	if (mipLevels <= 1) return;

	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->commandQueue() == nullptr) return;
	id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->commandQueue();

	id<MTLCommandBuffer> cb = [queue commandBuffer];
	[cb setLabel:@"MetalTexture::generateMipmaps"];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit setLabel:@"GenerateMipmaps"];
	id<MTLTexture> tex = (__bridge id<MTLTexture>)_texture;
	[blit generateMipmapsForTexture:tex];
	[blit endEncoding];
	[cb commit];
	// We don't waitUntilCompleted — Metal guarantees ordering between this
	// command buffer and any subsequent ones submitted on the same queue.
}

void MetalTexture::UploadToGPU(int width, int height, const u8 *data,
		bool mipmapped, bool mipmapsIncluded)
{
	// Wrap in an autoreleasepool — UploadToGPU is called from the emu
	// thread during ta_parse, off the main runloop, and the MTL APIs
	// here (newTextureWithDescriptor, replaceRegion, mipmap blit) all
	// stash autoreleased objects. Without a pool they accumulate in
	// the thread's outermost autoreleasepool (often never drained
	// during gameplay), bloating resident memory until a game change.
	@autoreleasepool {
		MtlFormatInfo info = pvrToMetal(tex_type);

		u32 levels = 1;
		if (mipmapped)
			levels += (u32)std::floor(std::log2((double)std::max(width, height)));

		const bool needsRecreate = (_texture == nullptr)
				|| widthPx != (u32)width
				|| heightPx != (u32)height
				|| mipLevels != levels
				|| storedPixelFormat != (int)info.fmt;

		if (needsRecreate)
			createTexture((u32)width, (u32)height, (int)info.fmt, levels);
		if (_texture == nullptr)
			return;

		if (mipmapsIncluded && levels > 1)
		{
			// PVR-style mip pyramid: smallest level first, each level padded to
			// a 4-byte boundary. Mirror the layout the Vulkan path expects.
			const u8 *src = data;
			// Smallest is 1x1, then 2x2, ... up to widthPx x heightPx.
			// Iterate from smallest to largest, mapping to mip level
			// `levels - 1 - i` (matching the Vulkan buffer-image-copy logic).
			for (u32 i = 0; i < levels; i++)
			{
				const u32 dim = 1u << i;
				const u32 sizeBytes = dim * dim * info.bytesPerPixel;
				const u32 paddedSize = ((sizeBytes + 3) >> 2) << 2;
				const u32 level = levels - 1 - i;
				uploadLevel(level, dim, dim, src, dim * info.bytesPerPixel);
				src += paddedSize;
			}
		}
		else
		{
			uploadLevel(0, (u32)width, (u32)height, data,
					(u32)width * info.bytesPerPixel);
			if (mipmapped && levels > 1)
				generateMipmapsViaBlit();
		}
	}
}

void MetalTexture::setupAsRenderTarget(u32 width, u32 height)
{
	const int fmt = (int)MTLPixelFormatBGRA8Unorm;
	if (_texture != nullptr && widthPx == width && heightPx == height
			&& storedPixelFormat == fmt)
		return;
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr)
		return;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();

	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:(MTLPixelFormat)fmt
		width:width height:height mipmapped:NO];
	desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	desc.storageMode = MTLStorageModePrivate;

	id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
	if (tex == nil) {
		ERROR_LOG(RENDERER, "MetalTexture: RT alloc failed (%ux%u)", width, height);
		return;
	}
	releaseTexture();
	_texture = (__bridge_retained void *)tex;
	widthPx = width;
	heightPx = height;
	mipLevels = 1;
	storedPixelFormat = fmt;
}

// -----------------------------------------------------------------------------
// MetalSamplerCache
// -----------------------------------------------------------------------------

MetalSamplerCache::Key MetalSamplerCache::keyFromTSP(TSP tsp, bool punchThrough,
		bool hasMipmaps, u32 maxAnisotropy)
{
	Key k;
	const Filter f = tsp.FilterMode == 0 ? Filter::Nearest : Filter::Linear;
	k.mag = f;
	k.min = f;
	k.u = tsp.ClampU ? Address::Clamp : (tsp.FlipU ? Address::Mirror : Address::Wrap);
	k.v = tsp.ClampV ? Address::Clamp : (tsp.FlipV ? Address::Mirror : Address::Wrap);
	k.mipLinear = hasMipmaps && f == Filter::Linear && !punchThrough;
	k.anisotropy = (f == Filter::Linear && !punchThrough && maxAnisotropy > 1)
			? (u8)std::min<u32>(maxAnisotropy, 16) : 1;
	return k;
}

void *MetalSamplerCache::get(const Key& key)
{
	const u32 packed = key.packed();
	if (packed == _lastKey)
		return _lastVal;
	auto it = cache.find(packed);
	if (it != cache.end()) {
		_lastKey = packed;
		_lastVal = it->second;
		return it->second;
	}

	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr)
		return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();

	auto toMTLFilter = [](Filter f) {
		return f == Filter::Linear ? MTLSamplerMinMagFilterLinear
				: MTLSamplerMinMagFilterNearest;
	};
	auto toMTLAddress = [](Address a) {
		switch (a) {
		case Address::Clamp:  return MTLSamplerAddressModeClampToEdge;
		case Address::Mirror: return MTLSamplerAddressModeMirrorRepeat;
		case Address::Wrap:
		default:              return MTLSamplerAddressModeRepeat;
		}
	};

	MTLSamplerDescriptor *desc = [MTLSamplerDescriptor new];
	desc.minFilter = toMTLFilter(key.min);
	desc.magFilter = toMTLFilter(key.mag);
	desc.mipFilter = key.mipLinear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
	desc.sAddressMode = toMTLAddress(key.u);
	desc.tAddressMode = toMTLAddress(key.v);
	desc.rAddressMode = toMTLAddress(key.v);   // W reuses V (Arm best-practice mirror)
	desc.maxAnisotropy = std::max<NSUInteger>(1, key.anisotropy);
	desc.normalizedCoordinates = YES;
	desc.lodMinClamp = 0.0f;
	desc.lodMaxClamp = FLT_MAX;
	desc.supportArgumentBuffers = NO;

	id<MTLSamplerState> sampler = [dev newSamplerStateWithDescriptor:desc];
	if (sampler == nil) {
		ERROR_LOG(RENDERER, "MetalSamplerCache: newSamplerStateWithDescriptor failed");
		return nullptr;
	}

	void *retained = (__bridge_retained void *)sampler;
	cache.emplace(packed, retained);
	return retained;
}

void MetalSamplerCache::clear()
{
	for (auto& kv : cache) {
		if (kv.second != nullptr)
			CFBridgingRelease(kv.second);
	}
	cache.clear();
}

#endif // USE_METAL
