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
#include <vector>

// Metal equivalent of `core/rend/vulkan/buffer.h`.
//
// On Apple Silicon (our arm64 target) the simplest CPU upload path is a
// `MTLResourceStorageModeShared` buffer: the GPU and CPU share the same
// backing store, so we just memcpy into [buffer contents] without any
// explicit map/unmap or VMA-style allocator. That keeps this file tiny
// compared to the Vulkan version while exposing the same surface to the
// drawer.
//
// All Objective-C state lives behind opaque `void*` so this header is
// safely includable from plain C++ translation units. The `.mm` uses
// `__bridge_retained` for handle storage (ARC).
class MetalBuffer
{
public:
	MetalBuffer();
	// Allocate an `id<MTLBuffer>` of `size` bytes (StorageModeShared).
	explicit MetalBuffer(size_t size);

	MetalBuffer(const MetalBuffer&) = delete;
	MetalBuffer& operator=(const MetalBuffer&) = delete;

	MetalBuffer(MetalBuffer&& other) noexcept;
	MetalBuffer& operator=(MetalBuffer&& other) noexcept;

	~MetalBuffer();

	// Copy `size` bytes from `data` into the buffer at `bufOffset`.
	void upload(size_t size, const void *data, size_t bufOffset = 0) const;

	// Scatter/gather upload: equivalent to BufferData::upload(count, sizes, data).
	void upload(size_t count, const u32 *sizes, const void * const *data, size_t bufOffset = 0) const;

	// Opaque `id<MTLBuffer>` handle. Cast in `.mm` files only.
	void *handle() const { return _buffer; }

	// Capacity of the underlying MTLBuffer in bytes.
	size_t size() const { return bufferSize; }

	// Current write offset (set by the pool's bump allocator).
	size_t offset() const { return writeOffset; }
	void setOffset(size_t o) { writeOffset = o; }

	bool valid() const { return _buffer != nullptr; }

private:
	void *_buffer = nullptr;     // id<MTLBuffer>, __bridge_retained
	size_t bufferSize = 0;
	size_t writeOffset = 0;
};

// Per-frame bump allocator over a small ring of `MetalBuffer`s.
//
// Usage from the drawer (rough sketch):
//     pool.beginFrame();
//     MetalBuffer *vb = pool.alloc(vertexBytes);
//     vb->upload(vertexBytes, verts);
//     // ... record draw commands using vb->handle() at vb->offset()
//     pool.endFrame();
//
// We bump within the current frame's buffer; if a single allocation
// doesn't fit, we grow that frame's buffer (geometric resize, contents
// discarded — the drawer must re-upload everything that frame).
//
// MAX_FRAMES_IN_FLIGHT mirrors what the Vulkan path uses; on Metal we
// rotate so the GPU can still be reading frame N's data while the CPU
// writes frame N+1.
class MetalBufferPool
{
public:
	static constexpr int MAX_FRAMES_IN_FLIGHT = 3;

	// `initialBytes` is the starting capacity per frame buffer. The pool
	// grows on demand. `minAlignment` is the alignment imposed on every
	// allocation start (e.g. 256 for argument-buffer-style uniforms).
	void init(size_t initialBytes = 1 << 20, size_t minAlignment = 256);
	void term();

	// Rotate to the next frame slot. Must be called once per frame
	// before any alloc(). Blocks if MAX_FRAMES_IN_FLIGHT slots are
	// already in flight (i.e. signalFrameComplete() has not yet caught
	// up with beginFrame()).
	void beginFrame();
	// Optional bookkeeping hook (kept for symmetry with future fences).
	void endFrame() {}
	// Signal that the GPU has finished consuming a previously-acquired
	// slot. Must be called exactly once per beginFrame(), typically from
	// an MTLCommandBuffer addCompletedHandler block.
	void signalFrameComplete();

	// Bump-allocate `size` bytes from the current frame's buffer and
	// return a pointer to it. The pointer remains valid until the next
	// beginFrame() reuses this slot — i.e. for at least
	// MAX_FRAMES_IN_FLIGHT frames.
	//
	// The returned MetalBuffer wraps the *whole* frame buffer; its
	// `offset()` is the start of this allocation. The drawer is expected
	// to bind the buffer with that offset.
	MetalBuffer *alloc(size_t size);

private:
	struct FrameBuffer
	{
		MetalBuffer buffer;
		size_t used = 0;
	};
	FrameBuffer frames[MAX_FRAMES_IN_FLIGHT];
	int currentFrame = 0;
	size_t initialBytes = 0;
	size_t minAlignment = 256;
	bool initialized = false;
	// dispatch_semaphore_t, __bridge_retained. Counts available frame
	// slots; init to MAX_FRAMES_IN_FLIGHT.
	void *_inFlightSem = nullptr;
};

#endif // USE_METAL
