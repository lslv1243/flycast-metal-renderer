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

#include "types.h"
#include "rend/TexCache.h"

#include <cstdint>
#include <string>
#include <unordered_map>

// Pure C++ facade over an id<MTLTexture>. All Objective-C state lives behind
// opaque void*s so this header is safe to include from any C++ TU.
//
// Mirrors core/rend/vulkan/texture.h. PowerVR2 (Dreamcast) texture types are
// translated to MTLPixelFormat at upload time:
//
//     PVR _5551 (1555)        -> BGR5A1Unorm
//     PVR _565                -> B5G6R5Unorm
//     PVR _4444               -> ABGR4Unorm   (re-shuffled to BGRA8 if needed)
//     PVR _8888               -> RGBA8Unorm
//     PVR paletted (4/8)      -> decoded to BGRA8 by the TexCache layer
//     PVR YUV422 / Bumpmap    -> decoded to BGRA8 by the TexCache layer
//
// Paletted textures (and any PVR formats not natively supported by Metal on
// the current device) are reported as needing a 32-bit conversion via
// Force32BitTexture(); the TexCache then expands to BGRA8 before calling
// UploadToGPU().
class MetalTexture final : public BaseTextureCacheData
{
public:
	MetalTexture(TSP tsp = {}, TCW tcw = {}, int area = 0)
		: BaseTextureCacheData(tsp, tcw, area)
	{}
	MetalTexture(MetalTexture&& other) noexcept;
	MetalTexture(const MetalTexture&) = delete;
	MetalTexture& operator=(const MetalTexture&) = delete;
	~MetalTexture() override;

	// Build / refresh the GPU side from `data`. `width`/`height` are pixels;
	// `mipmapped` requests mip chain generation; if `mipmapsIncluded` is true
	// the source buffer already contains the mip pyramid (PVR format) and
	// we upload each level individually instead of running the blit-encoder
	// generator.
	void UploadToGPU(int width, int height, const u8 *data,
			bool mipmapped, bool mipmapsIncluded = false) override;

	std::string GetId() override {
		char s[20];
		snprintf(s, sizeof(s), "%p", this);
		return s;
	}
	u64 GetIntId() const { return (u64)reinterpret_cast<uintptr_t>(this); }

	// True when the source format isn't natively expressible on this device,
	// forcing the TexCache to expand the texture to BGRA8 before upload.
	bool Force32BitTexture(TextureType type) const override;

	// Opaque id<MTLTexture>. Cast in `.mm` only.
	void *getTextureHandle() const { return _texture; }
	// Alias used by some drawer-facing call sites.
	void *getHandle() const { return _texture; }

	u32 getWidth() const { return widthPx; }
	u32 getHeight() const { return heightPx; }
	u32 getMipmapLevels() const { return mipLevels; }

	// Allocate (or resize) the backing `id<MTLTexture>` as a render-target.
	// Used by the RTT path in MetalRenderer to obtain a texture whose
	// `MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead` flags let
	// the GPU paint into it and subsequent passes sample it.
	void setupAsRenderTarget(u32 width, u32 height);

private:
	void releaseTexture();
	void createTexture(u32 width, u32 height, int mtlPixelFormat,
			u32 mipLevels);
	void uploadLevel(u32 level, u32 width, u32 height,
			const u8 *data, u32 bytesPerRow);
	void generateMipmapsViaBlit();

	void *_texture = nullptr;          // id<MTLTexture>, __bridge_retained
	u32 widthPx = 0;
	u32 heightPx = 0;
	u32 mipLevels = 1;
	int storedPixelFormat = 0;         // MTLPixelFormat (NSUInteger)
};

// Tiny cache of id<MTLSamplerState> keyed by (filter, addressMode, aniso).
//
// On Metal we don't need a per-poly sampler in the same way Vulkan does —
// the address mode + filter pair is the only thing that's part of the
// pipeline state. We start with the minimal "4 combinations" required by
// the spec (linear/nearest x clamp/wrap) plus mirror-repeat & anisotropy
// for completeness; everything else is collapsed during lookup.
class MetalSamplerCache
{
public:
	enum class Filter : u8 { Nearest = 0, Linear = 1 };
	enum class Address : u8 { Clamp = 0, Wrap = 1, Mirror = 2 };

	struct Key {
		Filter mag = Filter::Linear;
		Filter min = Filter::Linear;
		Address u = Address::Wrap;
		Address v = Address::Wrap;
		bool mipLinear = true;
		u8 anisotropy = 1;       // 1 = off

		u32 packed() const {
			return (u32)mag
				| ((u32)min << 2)
				| ((u32)u << 4)
				| ((u32)v << 6)
				| ((u32)mipLinear << 8)
				| ((u32)anisotropy << 12);
		}
	};

	// Build a key from a TSP (Dreamcast texture sampling params). Mirrors
	// the Vulkan SamplerManager::GetSampler() logic but stripped of the
	// LOD-bias plumbing which Metal doesn't expose per-sampler.
	static Key keyFromTSP(TSP tsp, bool punchThrough, bool hasMipmaps,
			u32 maxAnisotropy);

	// Returns an id<MTLSamplerState> (cast in .mm). Caller does not own.
	void *get(const Key& key);

	void clear();

private:
	std::unordered_map<u32, void *> cache;     // key.packed() -> id<MTLSamplerState>
	u32 _lastKey = ~0u;
	void *_lastVal = nullptr;
};

#endif // USE_METAL
