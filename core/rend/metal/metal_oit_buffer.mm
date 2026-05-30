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

#define Rect _CarbonRect_renamed_
#import <Metal/Metal.h>
#undef Rect

#include "metal_oit_buffer.h"
#include "metal_context.h"
#include "cfg/option.h"
#include "stdclass.h"

#include <algorithm>

namespace {
// Hard cap on pixel buffer size — Apple Silicon's max buffer length is
// usually ~25% of GPU memory but capping at 256 MB keeps memory pressure
// low. With sizeof(MetalOITPixel) == 16 bytes, 256 MB = 16M entries.
constexpr size_t kMaxPixelBufferBytes = 256ull * 1024 * 1024;
}

void MetalOITBuffers::init(int width, int height)
{
	if (width <= _width && height <= _height && _pixelBuffer != nullptr)
		return;

	_width = std::max(_width, width);
	_height = std::max(_height, height);

	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr) return;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();

	if (_pixelBuffer == nullptr)
	{
		// `config::PixelBufferSize` is a 64-bit byte count. Clamp to our
		// per-device cap.
		const size_t requested = (size_t)config::PixelBufferSize;
		const size_t maxBytes = std::min(kMaxPixelBufferBytes,
				(size_t)[dev maxBufferLength]);
		const size_t size = std::min(requested, maxBytes);
		_pixelBufferEntries = (uint32_t)(size / sizeof(MetalOITPixel));
		id<MTLBuffer> buf = [dev newBufferWithLength:size
			options:MTLResourceStorageModePrivate];
		[buf setLabel:@"OIT pixelBuffer"];
		_pixelBuffer = (__bridge_retained void *)buf;
		NOTICE_LOG(RENDERER, "OIT pixelBuffer: %zu bytes (%u entries)",
			size, _pixelBufferEntries);
	}

	if (_pixelCounter == nullptr)
	{
		// 4-byte atomic counter. Private storage on Apple Silicon —
		// every steady-state reset goes through a blit fillBuffer in
		// resetCounter(), so there's no need for CPU access. (The
		// previous Shared mode forced the driver into a cache-coherent
		// path that the GPU writes via atomic operations every frame.)
		// The first resetCounter() call will zero the buffer before any
		// shader reads it.
		id<MTLBuffer> buf = [dev newBufferWithLength:sizeof(uint32_t)
			options:MTLResourceStorageModePrivate];
		[buf setLabel:@"OIT pixelCounter"];
		_pixelCounter = (__bridge_retained void *)buf;
	}

	if (_abufferPointer != nullptr) {
		CFBridgingRelease(_abufferPointer);
		_abufferPointer = nullptr;
	}
	const size_t headBytes = (size_t)_width * _height * sizeof(uint32_t);
	id<MTLBuffer> head = [dev newBufferWithLength:headBytes
		options:MTLResourceStorageModePrivate];
	[head setLabel:@"OIT abufferPointer"];
	_abufferPointer = (__bridge_retained void *)head;
	_firstFrame = true;
}

void MetalOITBuffers::term()
{
	if (_pixelBuffer    != nullptr) { CFBridgingRelease(_pixelBuffer);    _pixelBuffer = nullptr; }
	if (_pixelCounter   != nullptr) { CFBridgingRelease(_pixelCounter);   _pixelCounter = nullptr; }
	if (_abufferPointer != nullptr) { CFBridgingRelease(_abufferPointer); _abufferPointer = nullptr; }
	_width = _height = 0;
	_pixelBufferEntries = 0;
}

void MetalOITBuffers::resetCounter(void *mtlCommandBuffer)
{
	if (_pixelCounter == nullptr) return;
	id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtlCommandBuffer;
	id<MTLBuffer> counter = (__bridge id<MTLBuffer>)_pixelCounter;

	// `_pixelCounter` is StorageModeShared, but writing from the host
	// while the GPU is reading is racy. The Vulkan path does a buffer
	// copy from a tiny "zero" staging buffer. We do the equivalent: blit
	// 4 zero bytes from a temporary blit using fillBuffer.
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit setLabel:@"OIT reset counter"];
	[blit fillBuffer:counter range:NSMakeRange(0, sizeof(uint32_t)) value:0];

	// Also clear the per-pixel head pointers to 0 (Vulkan uses
	// VK_ATTACHMENT_LOAD_OP_CLEAR on the head buffer via fragment shader
	// trick; here we just zero the whole buffer each frame). Cheap on
	// Apple Silicon (memory is unified).
	if (_abufferPointer != nullptr) {
		const size_t headBytes = (size_t)_width * _height * sizeof(uint32_t);
		[blit fillBuffer:(__bridge id<MTLBuffer>)_abufferPointer
			range:NSMakeRange(0, headBytes) value:0];
	}
	[blit endEncoding];
}

void MetalOITBuffers::bindFragment(void *mtlRenderCommandEncoder) const
{
	id<MTLRenderCommandEncoder> enc =
		(__bridge id<MTLRenderCommandEncoder>)mtlRenderCommandEncoder;

	// SPIRV-Cross with enable_decoration_binding maps `set=0 binding=N`
	// uniform/storage buffers to fragment buffer slot N. The OIT shader
	// uses 7/8/9 for pixelBuffer/pixelCounter/abufferPointer.
	if (_pixelBuffer != nullptr)
		[enc setFragmentBuffer:(__bridge id<MTLBuffer>)_pixelBuffer
			offset:0 atIndex:7];
	if (_pixelCounter != nullptr)
		[enc setFragmentBuffer:(__bridge id<MTLBuffer>)_pixelCounter
			offset:0 atIndex:8];
	if (_abufferPointer != nullptr)
		[enc setFragmentBuffer:(__bridge id<MTLBuffer>)_abufferPointer
			offset:0 atIndex:9];
}

#endif // USE_METAL
