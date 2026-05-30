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
#include "hw/pvr/ta_ctx.h"

#include <cstdint>
#include <unordered_map>

// Metal equivalent of `core/rend/vulkan/pipeline.{h,cpp}`.
//
// Caches `id<MTLRenderPipelineState>` and `id<MTLDepthStencilState>` keyed
// by the same render-state fields the Vulkan PipelineManager uses (blend
// src/dst, cull, depth fn, z-write, stencil/shadow, list type, …) packed
// into a single 64-bit integer.
//
// On a cache miss we synthesize GLSL on the fly with a small variant
// header (pp_Texture, pp_AlphaTest, pp_Gouraud, pp_FogCtrl), feed it
// through `metal_shader_compiler::glslToMsl`, compile the MSL into an
// MTLLibrary, then build an MTLRenderPipelineState.

using MetalPipelineKey = uint64_t;

// Modifier-volume modes — match `core/rend/vulkan/pipeline.h::ModVolMode`.
enum class MetalModVolMode {
	Xor = 0,
	Or,
	Inclusion,
	Exclusion,
	Final,
};

// Push-constant block shared with the fragment shader. Mirrors Vulkan's
// pushBlock in `core/rend/vulkan/shaders.cpp` (16 floats so we can hit
// Metal's setFragmentBytes path).
struct MetalPushConstants {
	float clipTest[4];      // x0, y0, x1, y1 (0..1 — translated to NDC in shader)
	float trilinearAlpha;   // 1.0 when unused
	float palette_index;    // 0.0 when unused
	float padding[2];       // align to 16 bytes
};

// Vertex shader uniform block (matches VertexShaderUniforms layout).
struct MetalVertexUniforms {
	float ndcMat[16];
};

// Fragment shader uniform block (matches FragmentShaderUniforms layout).
// Re-bound per polygon — palette_index, trilinearAlpha and clipTest vary per draw.
struct MetalFragmentUniforms {
	float colorClampMin[4];
	float colorClampMax[4];
	float sp_FOG_COL_RAM[4];
	float sp_FOG_COL_VERT[4];
	float ditherDivisor[4];
	// (x0, y0, x1, y1) in pixel coords. Used by the pp_ClipInside=1
	// variant to discard fragments inside the rect (PVR tile-clip
	// "Inside" mode). Unused when pp_ClipInside=0.
	float clipTest[4];
	float cp_AlphaTestValue;
	float sp_FOG_DENSITY;
	float palette_index;
	float trilinearAlpha;
};

class MetalPipelineManager
{
public:
	MetalPipelineManager();
	~MetalPipelineManager();

	MetalPipelineManager(const MetalPipelineManager&) = delete;
	MetalPipelineManager& operator=(const MetalPipelineManager&) = delete;

	bool init(void *mtlDevice, void *colorPixelFormat /* MTLPixelFormat as void* */);
	void term();

	// Standard rendering pipeline. Returns retained id<MTLRenderPipelineState>
	// as void* (owned by the manager).
	void *getPipeline(u32 listType, bool sortTriangles, const PolyParam& pp,
			int gpuPalette, bool dithering);

	// Depth-stencil state companion.
	void *getDepthStencilState(u32 listType, bool sortTriangles,
			const PolyParam& pp);

	// Modifier-volume pipeline (mode + cull + naomi2). Returns retained
	// id<MTLRenderPipelineState>. Companion depth/stencil obtained via
	// getModVolDepthStencilState().
	void *getModVolPipeline(MetalModVolMode mode, u32 cullMode, bool naomi2);
	void *getModVolDepthStencilState(MetalModVolMode mode);

	// Fullscreen quad pipeline used by RenderFramebuffer / FMV path.
	// Samples a single RGBA texture and writes it 1:1 to the framebuffer.
	void *getFullscreenQuadPipeline();

	// ModVol Final darken pass — a vertex-less fullscreen triangle that
	// blends a translucent dark color over pixels flagged in the stencil
	// buffer. Driven by `[enc setStencilReferenceValue:0x81]` so the
	// stencil compareEqual against 0x81 only passes for pixels with both
	// the shadow bit (0x80) and the low bit set.
	void *getModVolFinalFullscreenPipeline();

	// OIT pipelines (Phase 5). The "writer" runs against TR polygons and
	// appends each fragment to a per-pixel linked list stored in
	// MetalOITBuffers. The "resolve" pipeline runs as a fullscreen quad,
	// walks each pixel's list, sorts the entries by depth and blends them
	// back-to-front to produce the final compositied color.
	void *getOITWriterPipeline(u32 listType, bool sortTriangles,
			const PolyParam& pp, int gpuPalette, bool dithering);
	void *getOITResolvePipeline();

	void reset();

	void *device() const { return _device; }
	size_t cachedPipelineCount() const { return _pipelines.size(); }

private:
	void *_device = nullptr;
	uint64_t _colorPixelFormat = 0;

	std::unordered_map<MetalPipelineKey, void *> _pipelines;
	MetalPipelineKey _lastPipeKey = ~0ULL;
	void *_lastPipeVal = nullptr;
	std::unordered_map<uint32_t, void *> _depthStencilStates;
	uint32_t _lastDssKey = ~0u;
	void *_lastDssVal = nullptr;
	std::unordered_map<uint32_t, void *> _modvolPipelines;
	uint32_t _lastMvPipeKey = ~0u;
	void *_lastMvPipeVal = nullptr;
	std::unordered_map<uint32_t, void *> _modvolDepthStencilStates;
	uint32_t _lastMvDssKey = ~0u;
	void *_lastMvDssVal = nullptr;
	void *_fullscreenQuadPipeline = nullptr;
	void *_modVolFinalFullscreenPipeline = nullptr;
	void *_oitWriterTextured = nullptr;
	void *_oitWriterUntextured = nullptr;
	void *_oitResolvePipeline = nullptr;

	bool _initialized = false;

	void *createPipeline(u32 listType, bool sortTriangles,
			const PolyParam& pp, int gpuPalette, bool dithering);
	void *createDepthStencilState(u32 listType, bool sortTriangles,
			const PolyParam& pp);
	void *createModVolPipeline(MetalModVolMode mode, u32 cullMode, bool naomi2);
	void *createModVolDepthStencilState(MetalModVolMode mode);
	void *createFullscreenQuadPipeline();
	void *createModVolFinalFullscreenPipeline();
	void *createOITWriterPipeline(u32 listType, bool sortTriangles,
			const PolyParam& pp, int gpuPalette, bool dithering);
	void *createOITResolvePipeline();
};

#endif  // USE_METAL
