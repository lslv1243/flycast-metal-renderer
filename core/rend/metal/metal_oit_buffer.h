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

#include <cstddef>
#include <cstdint>

// Metal equivalent of `core/rend/vulkan/oit/oit_buffer.h`.
//
// Per-pixel linked-list OIT needs three GPU buffers:
//   - `pixelBuffer`  : large pool of fragment entries (color + depth +
//                      next-pointer). Sized to config::PixelBufferSize
//                      (default 512 MB on Vulkan; we cap lower on Metal
//                      to fit Apple Silicon's max buffer size).
//   - `pixelCounter` : single `atomic_uint` allocator. Each TR fragment
//                      runs `atomicAdd(counter, 1)` to claim a slot.
//   - `abufferPointer`: width * height head pointers. Each TR fragment
//                       does `atomicExchange(abufferPointer[pixel], slot)`
//                       and stores the previous head as the new entry's
//                       `next`. The resolve pass walks the list per pixel.
class MetalOITBuffers
{
public:
	~MetalOITBuffers() { term(); }

	// Lazily allocate / resize for the given viewport. The Vulkan path
	// keeps the buffers around between frames; we do the same here.
	void init(int width, int height);
	void term();

	// Reset the per-frame allocator. Called at the start of every frame
	// (before the OIT pass).
	void resetCounter(void *mtlCommandBuffer);

	// Bind all three buffers at the SSBO slots the OIT shader expects
	// (`pixelBuffer` → 7, `pixelCounter` → 8, `abufferPointer` → 9 in the
	// Vulkan layout — SPIRV-Cross maps these to matching Metal buffer
	// slots when `enable_decoration_binding` is on).
	void bindFragment(void *mtlRenderCommandEncoder) const;

	// Per-frame state — the resolve pass needs to know the head buffer
	// dimensions so it can compute the per-pixel index.
	int width()  const { return _width; }
	int height() const { return _height; }
	uint32_t pixelBufferEntries() const { return _pixelBufferEntries; }

	// True only on the very first frame after init/resize — the Vulkan
	// path uses this to skip the "load previous depth" optimisation.
	bool isFirstFrameAfterInit() const { return _firstFrame; }
	void clearFirstFrame() { _firstFrame = false; }

	void *pixelBuffer()    const { return _pixelBuffer; }
	void *pixelCounter()   const { return _pixelCounter; }
	void *abufferPointer() const { return _abufferPointer; }

private:
	void *_pixelBuffer    = nullptr;   // id<MTLBuffer>
	void *_pixelCounter   = nullptr;   // id<MTLBuffer>, sizeof(uint32_t)
	void *_abufferPointer = nullptr;   // id<MTLBuffer>, w * h * sizeof(uint32_t)

	int _width = 0;
	int _height = 0;
	uint32_t _pixelBufferEntries = 0;
	bool _firstFrame = true;
};

// Layout of a single OIT pixel entry. Must match the GLSL `Pixel` struct
// in the OIT fragment shader. Vulkan's struct (oit_shaders.h
// `OIT_POLY_PARAM`) packs the same fields.
struct MetalOITPixel
{
	uint32_t color;       // packed RGBA8
	float    depth;
	uint32_t next;        // index into pixelBuffer, or 0xffffffff for tail
	uint32_t polyParamIdx;
};

#endif // USE_METAL
