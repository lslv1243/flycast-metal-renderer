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
#import <Foundation/Foundation.h>
#undef Rect

#include "metal_buffer.h"
#include "metal_context.h"
#include "stdclass.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace {

inline size_t alignUp(size_t v, size_t a)
{
	if (a <= 1) return v;
	return (v + a - 1) & ~(a - 1);
}

// Create an `id<MTLBuffer>` of `size` bytes with shared storage. Returns
// a `__bridge_retained void*` ready to be stashed in MetalBuffer::_buffer.
void *newSharedBuffer(size_t size)
{
	if (size == 0)
		return nullptr;
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr)
	{
		ERROR_LOG(RENDERER, "MetalBuffer: no MetalContext device");
		return nullptr;
	}
	id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device();
	id<MTLBuffer> buf = [dev newBufferWithLength:size
		options:MTLResourceStorageModeShared];
	if (buf == nil)
	{
		ERROR_LOG(RENDERER, "MetalBuffer: newBufferWithLength(%zu) returned nil", size);
		return nullptr;
	}
	[buf setLabel:[NSString stringWithFormat:@"flycast.MetalBuffer(%zu)", size]];
	return (__bridge_retained void *)buf;
}

void releaseBuffer(void *&handle)
{
	if (handle != nullptr)
	{
		CFBridgingRelease(handle);
		handle = nullptr;
	}
}

} // namespace

// ---------------------------------------------------------------- MetalBuffer

MetalBuffer::MetalBuffer() = default;

MetalBuffer::MetalBuffer(size_t size)
	: _buffer(newSharedBuffer(size)), bufferSize(_buffer != nullptr ? size : 0)
{
}

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
	: _buffer(other._buffer), bufferSize(other.bufferSize), writeOffset(other.writeOffset)
{
	other._buffer = nullptr;
	other.bufferSize = 0;
	other.writeOffset = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept
{
	if (this != &other)
	{
		releaseBuffer(_buffer);
		_buffer = other._buffer;
		bufferSize = other.bufferSize;
		writeOffset = other.writeOffset;
		other._buffer = nullptr;
		other.bufferSize = 0;
		other.writeOffset = 0;
	}
	return *this;
}

MetalBuffer::~MetalBuffer()
{
	releaseBuffer(_buffer);
}

void MetalBuffer::upload(size_t size, const void *data, size_t bufOffset) const
{
	verify(_buffer != nullptr);
	verify(bufOffset + size <= bufferSize);
	if (size == 0 || data == nullptr) return;
	id<MTLBuffer> buf = (__bridge id<MTLBuffer>)_buffer;
	u8 *dst = (u8 *)[buf contents] + bufOffset;
	std::memcpy(dst, data, size);
	// StorageModeShared is coherent on Apple Silicon; no didModifyRange needed.
}

void MetalBuffer::upload(size_t count, const u32 *sizes, const void * const *data, size_t bufOffset) const
{
	verify(_buffer != nullptr);
	size_t total = 0;
	for (size_t i = 0; i < count; i++)
		total += sizes[i];
	verify(bufOffset + total <= bufferSize);

	id<MTLBuffer> buf = (__bridge id<MTLBuffer>)_buffer;
	u8 *dst = (u8 *)[buf contents] + bufOffset;
	for (size_t i = 0; i < count; i++)
	{
		if (sizes[i] == 0) continue;
		if (data[i] != nullptr)
			std::memcpy(dst, data[i], sizes[i]);
		dst += sizes[i];
	}
}

// ------------------------------------------------------------ MetalBufferPool

void MetalBufferPool::init(size_t initialBytes_, size_t minAlignment_)
{
	if (initialized) return;
	initialBytes = std::max<size_t>(initialBytes_, 4096);
	minAlignment = std::max<size_t>(minAlignment_, 4);
	for (auto& f : frames)
	{
		f.buffer = MetalBuffer(initialBytes);
		f.used = 0;
	}
	currentFrame = 0;
	if (_inFlightSem == nullptr) {
		dispatch_semaphore_t sem = dispatch_semaphore_create(MAX_FRAMES_IN_FLIGHT);
		_inFlightSem = (__bridge_retained void *)sem;
	}
	initialized = true;
}

void MetalBufferPool::term()
{
	for (auto& f : frames)
	{
		f.buffer = MetalBuffer();
		f.used = 0;
	}
	currentFrame = 0;
	if (_inFlightSem != nullptr) {
		// Drain any waiters before tearing down (defensive — the drawer's
		// term() runs after the queue is idle, so there shouldn't be any).
		CFBridgingRelease(_inFlightSem);
		_inFlightSem = nullptr;
	}
	initialized = false;
}

void MetalBufferPool::beginFrame()
{
	if (!initialized) init();
	dispatch_semaphore_t sem = (__bridge dispatch_semaphore_t)_inFlightSem;
	dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
	currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
	frames[currentFrame].used = 0;
}

void MetalBufferPool::signalFrameComplete()
{
	if (_inFlightSem == nullptr) return;
	dispatch_semaphore_t sem = (__bridge dispatch_semaphore_t)_inFlightSem;
	dispatch_semaphore_signal(sem);
}

MetalBuffer *MetalBufferPool::alloc(size_t size)
{
	if (!initialized) init();
	FrameBuffer& f = frames[currentFrame];
	size_t start = alignUp(f.used, minAlignment);
	size_t end = start + size;
	if (!f.buffer.valid() || end > f.buffer.size())
	{
		// Grow the slot. Anything already written this frame is discarded —
		// caller hasn't bound it yet because they're still recording.
		size_t newSize = std::max<size_t>(f.buffer.size() * 2, end);
		newSize = std::max<size_t>(newSize, initialBytes);
		f.buffer = MetalBuffer(newSize);
		start = 0;
		end = size;
		if (!f.buffer.valid())
			return nullptr;
	}
	f.used = end;
	f.buffer.setOffset(start);
	return &f.buffer;
}

#endif // USE_METAL
