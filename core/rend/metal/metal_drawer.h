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
#include "metal_buffer.h"
#include "metal_pipeline.h"
#include "metal_texture.h"
#include "metal_oit_buffer.h"
#include "rend/transform_matrix.h"
#include "hw/pvr/ta_ctx.h"

#include <memory>

// Metal equivalent of `core/rend/vulkan/drawer.{h,cpp}`. Walks the
// Dreamcast TA context and emits Metal draw calls into an encoder owned
// by `MetalRenderer`.
class MetalDrawer
{
public:
	bool init();
	void term();

	// Called from MetalRenderer::Render() once it has a drawable in hand.
	// `mtlRenderEncoder` is `id<MTLRenderCommandEncoder>` from the caller's
	// render pass. `fogTexture`/`fogSampler` and `paletteTexture`/
	// `paletteSampler` are bound at fragment slots 2 and 3 respectively,
	// matching the SPIRV-Cross enable_decoration_binding mapping.
	bool draw(TA_context *ctx,
			TransformMatrix &matrices,
			void *mtlCommandBuffer,
			void *mtlRenderEncoder,
			void *fogTexture, void *fogSampler,
			void *paletteTexture, void *paletteSampler,
			u32 drawableWidth, u32 drawableHeight,
			bool oitMode = false);

	int lastFrameDrawCalls() const { return _lastDrawCalls; }

	// Signal that the GPU has finished consuming the buffer pool slots
	// acquired by the most-recent draw() call. Must be hooked into the
	// completion handler of the MTLCommandBuffer that the caller commits.
	void signalFrameComplete();

	MetalPipelineManager *pipelines() { return _pipelines.get(); }
	MetalSamplerCache *samplers() { return &_samplers; }
	MetalOITBuffers *oitBuffers() { return &_oitBuffers; }

	// OIT TR pass — re-draw TR polys with the OIT writer pipeline so each
	// fragment lands in the per-pixel linked list instead of the
	// framebuffer. Run after the regular OP/PT pass and before the resolve
	// pass.
	void drawOITTr(TA_context *ctx,
			void *mtlRenderEncoder,
			TransformMatrix &matrices,
			u32 drawableWidth, u32 drawableHeight);

	// OIT resolve pass — draws a fullscreen quad with the resolve pipeline
	// that walks the linked list, sorts by depth, blends, and writes to
	// the color attachment via straight alpha compositing.
	void drawOITResolve(void *mtlRenderEncoder, u32 drawableWidth);

private:
	void drawList(void *mtlRenderEncoder,
			u32 listType, bool sortTriangles,
			const std::vector<PolyParam>& polys, u32 first, u32 last,
			TransformMatrix &matrices,
			void *mtlIB, size_t ibBaseOffset);
	void drawSorted(void *mtlRenderEncoder,
			const std::vector<SortedTriangle>& polys,
			u32 first, u32 last,
			TransformMatrix &matrices,
			void *mtlIB, size_t ibBaseOffset);
	void drawPoly(void *mtlRenderEncoder,
			u32 listType, bool sortTriangles,
			const PolyParam& poly, u32 first, u32 count,
			TransformMatrix &matrices,
			void *mtlIB, size_t ibBaseOffset);
	void drawModVols(void *mtlRenderEncoder,
			int first, int count,
			void *mtlModVolBuffer, size_t mvBaseOffset);

	bool _initialized = false;
	int _lastDrawCalls = 0;
	int _lastDroppedPipelineFails = 0;

	MetalBufferPool _vertexPool;
	MetalBufferPool _indexPool;
	MetalBufferPool _modVolPool;
	std::unique_ptr<MetalPipelineManager> _pipelines;
	MetalSamplerCache _samplers;
	MetalOITBuffers _oitBuffers;

	// Per-frame: pixel size of the drawable we're rendering into, used
	// to convert TransformMatrix tile clips to MTLScissorRects.
	u32 _drawableWidth = 0;
	u32 _drawableHeight = 0;

	rend_context *_rc = nullptr;
	MTLScissorRect _baseScissor = {};

	MetalFragmentUniforms _frameFragUniforms;

	// Per-frame state tracking to skip redundant GPU state changes.
	void *_curPipeline = nullptr;
	void *_curDSS = nullptr;
	MTLCullMode _curCull = (MTLCullMode)0xFF;
	u32 _curStencilRef = ~0u;
	void *_curTexture = nullptr;
	void *_curSampler = nullptr;
	u32 _curScissorX = ~0u;
	u32 _curScissorY = ~0u;
	u32 _curScissorW = ~0u;
	u32 _curScissorH = ~0u;
	bool _curFragUniformsDirty = true;
	float _curPaletteIndex = 0.0f;
	float _curTrilinearAlpha = 1.0f;
	float _curClipTest[4] = {};

	void resetDrawState()
	{
		_curPipeline = nullptr;
		_curDSS = nullptr;
		_curCull = (MTLCullMode)0xFF;
		_curStencilRef = ~0u;
		_curTexture = nullptr;
		_curSampler = nullptr;
		_curScissorX = ~0u;
		_curScissorY = ~0u;
		_curScissorW = ~0u;
		_curScissorH = ~0u;
		_curFragUniformsDirty = true;
	}

	// Cached vertex/index buffer handles from the most-recent draw() call.
	// Used by drawOITTr() so it doesn't have to re-upload — the OP/PT pass
	// just ended and the buffers are still alive.
	void *_lastVBHandle = nullptr;
	size_t _lastVBOffset = 0;
	void *_lastIBHandle = nullptr;
	size_t _lastIBOffset = 0;
};

#endif // USE_METAL
