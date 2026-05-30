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

#include "metal_drawer.h"
#include "metal_context.h"
#include "stdclass.h"
#include "cfg/option.h"
#include "hw/pvr/pvr_regs.h"
#include "rend/sorter.h"  // setFirstProvokingVertex

#include <algorithm>
#include <cstring>

bool MetalDrawer::init()
{
	if (_initialized)
		return true;
	auto *ctx = MetalContext::Instance();
	if (ctx == nullptr || ctx->device() == nullptr) {
		ERROR_LOG(RENDERER, "MetalDrawer::init: no MetalContext device");
		return false;
	}

	_vertexPool.init(1u << 20, 16);
	_indexPool.init(256u * 1024, 4);
	_modVolPool.init(64u * 1024, 16);

	_pipelines = std::make_unique<MetalPipelineManager>();
	if (!_pipelines->init(ctx->device(),
			(void *)(uintptr_t)MTLPixelFormatBGRA8Unorm)) {
		ERROR_LOG(RENDERER, "MetalDrawer::init: pipeline manager init failed");
		return false;
	}

	_initialized = true;
	NOTICE_LOG(RENDERER, "MetalDrawer initialized");
	return true;
}

void MetalDrawer::term()
{
	if (!_initialized)
		return;
	// Drain any in-flight command buffers before tearing down the
	// pools. The renderer hooks each cb's completion handler to call
	// signalFrameComplete() on these pools, and an outstanding cb
	// would UAF the (now-released) dispatch_semaphore_t. Submit a
	// no-op sentinel cb and waitUntilCompleted on it — Metal serializes
	// cbs on the queue, so this blocks until every prior cb finishes.
	auto *ctx = MetalContext::Instance();
	if (ctx != nullptr && ctx->commandQueue() != nullptr) {
		id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)ctx->commandQueue();
		id<MTLCommandBuffer> sentinel = [q commandBuffer];
		[sentinel setLabel:@"MetalDrawer::term drain"];
		[sentinel commit];
		[sentinel waitUntilCompleted];
	}
	_samplers.clear();
	if (_pipelines) {
		_pipelines->term();
		_pipelines.reset();
	}
	_vertexPool.term();
	_indexPool.term();
	_modVolPool.term();
	_oitBuffers.term();
	_initialized = false;
}

void MetalDrawer::signalFrameComplete()
{
	_vertexPool.signalFrameComplete();
	_indexPool.signalFrameComplete();
	_modVolPool.signalFrameComplete();
}

static MTLScissorRect makeScissor(Rect r, u32 drawableW, u32 drawableH)
{
	int x = std::max(0, r.origin.x);
	int y = std::max(0, r.origin.y);
	int w = std::max(0, r.size.x);
	int h = std::max(0, r.size.y);
	if (x > (int)drawableW) x = drawableW;
	if (y > (int)drawableH) y = drawableH;
	if (x + w > (int)drawableW) w = drawableW - x;
	if (y + h > (int)drawableH) h = drawableH - y;
	MTLScissorRect s = { (NSUInteger)x, (NSUInteger)y,
			(NSUInteger)w, (NSUInteger)h };
	return s;
}

void MetalDrawer::drawPoly(void *mtlRenderEncoder,
		u32 listType, bool sortTriangles,
		const PolyParam& poly, u32 first, u32 count,
		TransformMatrix &matrices,
		void *mtlIB, size_t ibBaseOffset)
{
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)mtlRenderEncoder;

	Rect clipRect;
	TileClipping clipMode = matrices.getTileClip(poly.tileclip, clipRect);
	{
		MTLScissorRect s = (clipMode == TileClipping::Outside)
			? makeScissor(clipRect, _drawableWidth, _drawableHeight)
			: _baseScissor;
		if ((u32)s.x != _curScissorX || (u32)s.y != _curScissorY
				|| (u32)s.width != _curScissorW || (u32)s.height != _curScissorH) {
			[enc setScissorRect:s];
			_curScissorX = (u32)s.x;
			_curScissorY = (u32)s.y;
			_curScissorW = (u32)s.width;
			_curScissorH = (u32)s.height;
		}
	}

	// gpuPalette is non-zero when the texture is paletted and the TexCache
	// kept it as raw 8-bit indices (IsGpuHandledPaletted). In that case the
	// fragment shader does its own palette lookup against the bound palette
	// texture. The 1/2 selection picks between nearest and bilinear palette
	// sampling — matches `vulkan/drawer.cpp::DrawPoly`.
	int gpuPalette = 0;
	float palette_index = 0.0f;
	if (poly.texture != nullptr) {
		MetalTexture *mt = static_cast<MetalTexture*>(poly.texture);
		if (mt->gpuPalette) {
			gpuPalette = poly.tsp.FilterMode + 1;
			// Compute palette_index so the shader can offset into the
			// 1024-entry palette texture for the right palette bank.
			if (poly.tcw.PixelFmt == PixelPal4)
				palette_index = (float)(poly.tcw.PalSelect << 4) / 1023.f;
			else
				palette_index = (float)((poly.tcw.PalSelect >> 4) << 8) / 1023.f;
		}
	}
	void *pipeline = _pipelines->getPipeline(listType, sortTriangles, poly,
			gpuPalette, /*dithering*/ false);
	if (pipeline == nullptr) {
		_lastDroppedPipelineFails++;
		return;
	}
	void *dss = _pipelines->getDepthStencilState(listType, sortTriangles, poly);

	if (pipeline != _curPipeline) {
		[enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)pipeline];
		_curPipeline = pipeline;
	}
	if (dss != nullptr && dss != _curDSS) {
		[enc setDepthStencilState:(__bridge id<MTLDepthStencilState>)dss];
		_curDSS = dss;
	}

	u32 stencilRef = poly.pcw.Shadow ? 0x80u : 0x00u;
	if (stencilRef != _curStencilRef) {
		[enc setStencilReferenceValue:stencilRef];
		_curStencilRef = stencilRef;
	}

	// Trilinear LOD blend factor — matches Vulkan drawer.cpp:127-134.
	// FilterMode 2/3 with mipmap on TR polys uses two passes (A,B) with
	// alphas that sum to 1, blending adjacent mip levels.
	float trilinearAlpha = 1.0f;
	if (poly.tsp.FilterMode > 1 && poly.pcw.Texture
			&& listType != ListType_Punch_Through
			&& poly.tcw.MipMapped == 1)
	{
		trilinearAlpha = 0.25f * (poly.tsp.MipMapD & 0x3);
		if (poly.tsp.FilterMode == 2)
			trilinearAlpha = 1.0f - trilinearAlpha;   // Trilinear pass A
	}

	// Re-bind FragmentUniforms with per-poly state — palette_index,
	// clipTest (when in Inside mode), and trilinearAlpha. Cheap because
	// Metal's setFragmentBytes inlines small data per-draw rather than
	// going through a buffer descriptor update.
	const bool needsPerPolyFu = (gpuPalette != 0)
			|| (clipMode == TileClipping::Inside)
			|| (trilinearAlpha != 1.0f);
	if (needsPerPolyFu) {
		float ct[4] = {};
		if (clipMode == TileClipping::Inside) {
			ct[0] = (float)clipRect.origin.x;
			ct[1] = (float)clipRect.origin.y;
			ct[2] = (float)(clipRect.origin.x + clipRect.size.x);
			ct[3] = (float)(clipRect.origin.y + clipRect.size.y);
		}
		bool changed = _curFragUniformsDirty
				|| palette_index != _curPaletteIndex
				|| trilinearAlpha != _curTrilinearAlpha
				|| memcmp(ct, _curClipTest, sizeof(ct)) != 0;
		if (changed) {
			MetalFragmentUniforms perPoly = _frameFragUniforms;
			perPoly.palette_index = palette_index;
			perPoly.trilinearAlpha = trilinearAlpha;
			memcpy(perPoly.clipTest, ct, sizeof(ct));
			[enc setFragmentBytes:&perPoly length:sizeof(perPoly) atIndex:1];
			_curPaletteIndex = palette_index;
			_curTrilinearAlpha = trilinearAlpha;
			memcpy(_curClipTest, ct, sizeof(ct));
			_curFragUniformsDirty = false;
		}
	} else if (_curFragUniformsDirty
			|| _curPaletteIndex != 0.0f
			|| _curTrilinearAlpha != 1.0f) {
		[enc setFragmentBytes:&_frameFragUniforms length:sizeof(_frameFragUniforms) atIndex:1];
		_curPaletteIndex = 0.0f;
		_curTrilinearAlpha = 1.0f;
		memset(_curClipTest, 0, sizeof(_curClipTest));
		_curFragUniformsDirty = false;
	}

	MTLCullMode cull;
	switch (poly.isp.CullMode & 3) {
		case 2: cull = MTLCullModeFront; break;
		case 3: cull = MTLCullModeBack;  break;
		default: cull = MTLCullModeNone; break;
	}
	if (cull != _curCull) {
		[enc setCullMode:cull];
		_curCull = cull;
	}

	if (poly.pcw.Texture && poly.texture != nullptr) {
		MetalTexture *mt = static_cast<MetalTexture*>(poly.texture);
		void *texHandle = mt->getHandle();
		if (texHandle != nullptr) {
			if (texHandle != _curTexture) {
				[enc setFragmentTexture:(__bridge id<MTLTexture>)texHandle atIndex:0];
				_curTexture = texHandle;
			}

			TSP tsp = poly.tsp;
			if (mt->gpuPalette)
				tsp.FilterMode = 0;
			else if (config::TextureFiltering == 1)
				tsp.FilterMode = 0;
			else if (config::TextureFiltering == 2)
				tsp.FilterMode = 1;
			MetalSamplerCache::Key skey = MetalSamplerCache::keyFromTSP(
					tsp, listType == ListType_Punch_Through,
					poly.tcw.MipMapped != 0,
					(u32)config::AnisotropicFiltering);
			void *samplerHandle = _samplers.get(skey);
			if (samplerHandle != nullptr && samplerHandle != _curSampler) {
				[enc setFragmentSamplerState:(__bridge id<MTLSamplerState>)samplerHandle atIndex:0];
				_curSampler = samplerHandle;
			}
		}
	}

	MTLPrimitiveType primType = sortTriangles
		? MTLPrimitiveTypeTriangle : MTLPrimitiveTypeTriangleStrip;
	[enc drawIndexedPrimitives:primType
		indexCount:count
		indexType:MTLIndexTypeUInt32
		indexBuffer:(__bridge id<MTLBuffer>)mtlIB
		indexBufferOffset:ibBaseOffset + first * sizeof(u32)];
	++_lastDrawCalls;
}

void MetalDrawer::drawList(void *mtlRenderEncoder,
		u32 listType, bool sortTriangles,
		const std::vector<PolyParam>& polys, u32 first, u32 last,
		TransformMatrix &matrices,
		void *mtlIB, size_t ibBaseOffset)
{
	if (first == last) return;
	for (u32 i = first; i < last; i++) {
		const PolyParam& pp = polys[i];
		if (pp.count < 3) continue;
		drawPoly(mtlRenderEncoder, listType, sortTriangles, pp, pp.first, pp.count,
				matrices, mtlIB, ibBaseOffset);
	}
}

void MetalDrawer::drawModVols(void *mtlRenderEncoder,
		int first, int count,
		void *mtlModVolBuffer, size_t mvBaseOffset)
{
	if (count == 0 || _rc == nullptr || _rc->modtrig.empty()
			|| !config::ModifierVolumes)
		return;

	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)mtlRenderEncoder;
	id<MTLBuffer> mvBuf = (__bridge id<MTLBuffer>)mtlModVolBuffer;

	// Rebind vertex buffer to the modvol section (12-byte stride).
	[enc setVertexBuffer:mvBuf offset:mvBaseOffset atIndex:30];

	ModifierVolumeParam *params = &_rc->global_param_mvo[first];
	int mod_base = -1;

	for (int i = 0; i < count; i++) {
		ModifierVolumeParam& p = params[i];
		if (p.count == 0) continue;

		u32 mv_mode = p.isp.DepthMode;
		if (mod_base == -1) mod_base = p.first;

		MetalModVolMode mode;
		if (!p.isp.VolumeLast && mv_mode > 0)
			mode = MetalModVolMode::Or;       // open volume
		else
			mode = MetalModVolMode::Xor;      // closed volume

		void *pipe = _pipelines->getModVolPipeline(mode, p.isp.CullMode, p.isNaomi2());
		void *dss = _pipelines->getModVolDepthStencilState(mode);
		if (pipe == nullptr) continue;
		if (pipe != _curPipeline) {
			[enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)pipe];
			_curPipeline = pipe;
		}
		if (dss != nullptr && dss != _curDSS) {
			[enc setDepthStencilState:(__bridge id<MTLDepthStencilState>)dss];
			_curDSS = dss;
		}
		if (_curStencilRef != 0x02u) {
			[enc setStencilReferenceValue:0x02u];
			_curStencilRef = 0x02u;
		}

		[enc drawPrimitives:MTLPrimitiveTypeTriangle
			vertexStart:(NSUInteger)(p.first * 3)
			vertexCount:(NSUInteger)(p.count * 3)];
		++_lastDrawCalls;

		if (mv_mode == 1 || mv_mode == 2) {
			MetalModVolMode area = (mv_mode == 1)
				? MetalModVolMode::Inclusion : MetalModVolMode::Exclusion;
			pipe = _pipelines->getModVolPipeline(area, p.isp.CullMode, p.isNaomi2());
			dss = _pipelines->getModVolDepthStencilState(area);
			if (pipe != nullptr && dss != nullptr) {
				if (pipe != _curPipeline) {
					[enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)pipe];
					_curPipeline = pipe;
				}
				if (dss != _curDSS) {
					[enc setDepthStencilState:(__bridge id<MTLDepthStencilState>)dss];
					_curDSS = dss;
				}
				if (_curStencilRef != 0x01u) {
					[enc setStencilReferenceValue:0x01u];
					_curStencilRef = 0x01u;
				}
				[enc drawPrimitives:MTLPrimitiveTypeTriangle
					vertexStart:(NSUInteger)(mod_base * 3)
					vertexCount:(NSUInteger)((p.first + p.count - mod_base) * 3)];
				++_lastDrawCalls;
			}
			mod_base = -1;
		}
	}

	// ModVol Final — vertex-less fullscreen triangle that darkens any
	// pixel whose stencil & 0x81 == 0x81 (low bit set by the OP/PT pass
	// when the poly is opaque, shadow bit 0x80 set by the Inclusion/
	// Exclusion sweep above). Pipeline is vertex-procedural; no buffer
	// rebind needed.
	void *finalPipe = _pipelines->getModVolFinalFullscreenPipeline();
	void *finalDss  = _pipelines->getModVolDepthStencilState(MetalModVolMode::Final);
	if (finalPipe != nullptr && finalDss != nullptr) {
		[enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)finalPipe];
		[enc setDepthStencilState:(__bridge id<MTLDepthStencilState>)finalDss];
		// Pass FPU_SHAD_SCALE-derived alpha to the fragment shader.
		// Vulkan: 1 - FPU_SHAD_SCALE.scale_factor / 256 (drawer.cpp:287).
		float shadow_alpha = 1.0f - (float)FPU_SHAD_SCALE.scale_factor / 256.0f;
		[enc setFragmentBytes:&shadow_alpha length:sizeof(shadow_alpha) atIndex:0];
		// Final DSS reads bits 0x81 — pixel must have BOTH the inside-
		// volume bit 0x01 (from Inclusion) AND the shadow-poly bit 0x80
		// (from an OP/PT poly with pcw.Shadow=1) to be darkened.
		[enc setStencilReferenceValue:0x81u];
		[enc setCullMode:MTLCullModeNone];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		++_lastDrawCalls;
	}
}

void MetalDrawer::drawSorted(void *mtlRenderEncoder,
		const std::vector<SortedTriangle>& polys,
		u32 first, u32 last,
		TransformMatrix &matrices,
		void *mtlIB, size_t ibBaseOffset)
{
	if (first == last) return;
	for (u32 i = first; i < last; i++) {
		const PolyParam& pp = _rc->global_param_tr[polys[i].polyIndex];
		drawPoly(mtlRenderEncoder, ListType_Translucent, true, pp,
				polys[i].first, polys[i].count,
				matrices, mtlIB, ibBaseOffset);
	}
}

bool MetalDrawer::draw(TA_context *ctx, TransformMatrix &matrices,
		void *mtlCommandBuffer, void *mtlRenderEncoder,
		void *fogTexture, void *fogSampler,
		void *paletteTexture, void *paletteSampler,
		u32 drawableWidth, u32 drawableHeight,
		bool oitMode)
{
	(void)mtlCommandBuffer;
	_lastDrawCalls = 0;
	_lastDroppedPipelineFails = 0;
	if (!_initialized || ctx == nullptr || mtlRenderEncoder == nullptr)
		return false;

	rend_context& rc = ctx->rend;
	_rc = &rc;
	_drawableWidth = drawableWidth;
	_drawableHeight = drawableHeight;

	if (rc.verts.empty() || rc.idx.empty())
		return false;

	// Metal always uses the first vertex as the provoking vertex for flat
	// shading. The Dreamcast PVR uses the last vertex. Copy last→first
	// vertex colors so flat-shaded polys get the correct color.
	// Vulkan handles this via VK_EXT_provoking_vertex (last-vertex mode)
	// or by calling the same function when the extension isn't available.
	setFirstProvokingVertex(rc);

	_vertexPool.beginFrame();
	_indexPool.beginFrame();
	_modVolPool.beginFrame();

	const size_t vbBytes = rc.verts.size() * sizeof(Vertex);
	const size_t ibBytes = rc.idx.size() * sizeof(u32);
	MetalBuffer *vb = _vertexPool.alloc(vbBytes);
	MetalBuffer *ib = _indexPool.alloc(ibBytes);
	if (vb == nullptr || ib == nullptr) {
		signalFrameComplete();
		return false;
	}
	vb->upload(vbBytes, rc.verts.data(), vb->offset());
	ib->upload(ibBytes, rc.idx.data(), ib->offset());

	id<MTLRenderCommandEncoder> enc =
		(__bridge id<MTLRenderCommandEncoder>)mtlRenderEncoder;
	void *encVoid = mtlRenderEncoder;

	resetDrawState();
	[enc setFrontFacingWinding:MTLWindingCounterClockwise];

	id<MTLBuffer> mtlVB = (__bridge id<MTLBuffer>)vb->handle();
	[enc setVertexBuffer:mtlVB offset:vb->offset() atIndex:30];

	// Bind vertex UBO (ndcMat) at vertex slot 0 — SPIRV-Cross places the
	// `vu` block there due to set=0/binding=0 + enable_decoration_binding.
	MetalVertexUniforms vu;
	memcpy(vu.ndcMat, &matrices.GetNormalMatrix()[0][0], sizeof(vu.ndcMat));
	[enc setVertexBytes:&vu length:sizeof(vu) atIndex:0];

	// Fragment uniforms at fragment slot 1. Used by PT alpha test + fog
	// density + color clamp + palette index. Stash a copy so per-poly
	// re-binds (for palette_index) only need to patch the single field.
	MetalFragmentUniforms fu = {};
	fu.cp_AlphaTestValue = (PT_ALPHA_REF & 0xFF) / 255.0f;
	FOG_COL_VERT.getRGBColor(fu.sp_FOG_COL_VERT);
	FOG_COL_RAM.getRGBColor(fu.sp_FOG_COL_RAM);
	fu.sp_FOG_DENSITY = FOG_DENSITY.get() * config::ExtraDepthScale;
	rc.fog_clamp_min.getRGBAColor(fu.colorClampMin);
	rc.fog_clamp_max.getRGBAColor(fu.colorClampMax);
	fu.trilinearAlpha = 1.0f;
	fu.palette_index = 0.0f;
	_frameFragUniforms = fu;
	[enc setFragmentBytes:&fu length:sizeof(fu) atIndex:1];

	// Fog table at fragment slot 2; palette at slot 3. The shader template
	// declares `set=0 binding=2 sampler2D fog_table` and
	// `set=0 binding=3 sampler2D palette`; SPIRV-Cross's
	// enable_decoration_binding maps each onto matching Metal slots.
	if (fogTexture != nullptr) {
		[enc setFragmentTexture:(__bridge id<MTLTexture>)fogTexture atIndex:2];
		if (fogSampler != nullptr)
			[enc setFragmentSamplerState:(__bridge id<MTLSamplerState>)fogSampler atIndex:2];
	}
	if (paletteTexture != nullptr) {
		[enc setFragmentTexture:(__bridge id<MTLTexture>)paletteTexture atIndex:3];
		if (paletteSampler != nullptr)
			[enc setFragmentSamplerState:(__bridge id<MTLSamplerState>)paletteSampler atIndex:3];
		else if (fogSampler != nullptr)
			[enc setFragmentSamplerState:(__bridge id<MTLSamplerState>)fogSampler atIndex:3];
	}

	_baseScissor = makeScissor(matrices.getBaseScissor(), _drawableWidth, _drawableHeight);
	[enc setScissorRect:_baseScissor];

	void *ibHandle = ib->handle();
	size_t ibBaseOffset = ib->offset();

	// Stash for an immediately-following OIT TR pass.
	_lastVBHandle = vb->handle();
	_lastVBOffset = vb->offset();
	_lastIBHandle = ibHandle;
	_lastIBOffset = ibBaseOffset;

	// Upload modtrig if any. Each ModTriangle is 9 floats (3 verts × 3
	// floats). The MV pipeline reads with stride=12 (one position).
	void *mvHandle = nullptr;
	size_t mvBaseOffset = 0;
	if (!rc.modtrig.empty() && config::ModifierVolumes) {
		const size_t mvBytes = rc.modtrig.size() * sizeof(ModTriangle);
		MetalBuffer *mvb = _modVolPool.alloc(mvBytes);
		if (mvb != nullptr) {
			mvb->upload(mvBytes, rc.modtrig.data(), mvb->offset());
			mvHandle = mvb->handle();
			mvBaseOffset = mvb->offset();
		}
	}

	RenderPass previous_pass{};
	for (int rp = 0; rp < (int)rc.render_passes.size(); rp++) {
		const RenderPass& cp = rc.render_passes[rp];
		drawList(encVoid, ListType_Opaque, false, rc.global_param_op,
				previous_pass.op_count, cp.op_count, matrices,
				ibHandle, ibBaseOffset);
		drawList(encVoid, ListType_Punch_Through, false, rc.global_param_pt,
				previous_pass.pt_count, cp.pt_count, matrices,
				ibHandle, ibBaseOffset);
		if (mvHandle != nullptr) {
			drawModVols(encVoid,
					previous_pass.mvo_count,
					cp.mvo_count - previous_pass.mvo_count,
					mvHandle, mvBaseOffset);
			// Modifier-volume pass rebinds vertex buffer to slot 30 with
			// stride=12; restore the per-vertex stream + buffer to slot 30
			// for the subsequent translucent passes.
			[(__bridge id<MTLRenderCommandEncoder>)encVoid setVertexBuffer:mtlVB
				offset:vb->offset() atIndex:30];
		}
		// In OIT mode, TR polys are handled by the separate writer/resolve
		// pass (drawOITTr) — skip them here. Otherwise we'd render TR
		// twice: once into the color buffer with conventional sorting,
		// then again via the per-pixel linked list. Matches Vulkan
		// OITDrawer::Draw (oit_drawer.cpp:431-434) gating on Pass::Color
		// vs Pass::OIT.
		if (!oitMode) {
			if (cp.autosort) {
				if (!config::PerStripSorting)
					drawSorted(encVoid, rc.sortedTriangles,
							previous_pass.sorted_tr_count, cp.sorted_tr_count,
							matrices, ibHandle, ibBaseOffset);
				else
					drawList(encVoid, ListType_Translucent, true, rc.global_param_tr,
							previous_pass.tr_count, cp.tr_count, matrices,
							ibHandle, ibBaseOffset);
			} else {
				drawList(encVoid, ListType_Translucent, false, rc.global_param_tr,
						previous_pass.tr_count, cp.tr_count, matrices,
						ibHandle, ibBaseOffset);
			}
		}
		previous_pass = cp;
	}

	if (_lastDroppedPipelineFails > 0) {
		WARN_LOG(RENDERER, "MetalDrawer: %d pipeline failures this frame",
			_lastDroppedPipelineFails);
	}

	return _lastDrawCalls > 0;
}

void MetalDrawer::drawOITTr(TA_context *ctx,
		void *mtlRenderEncoder,
		TransformMatrix &matrices,
		u32 drawableWidth, u32 drawableHeight)
{
	if (!_initialized || ctx == nullptr || mtlRenderEncoder == nullptr) return;
	(void)matrices;
	rend_context& rc = ctx->rend;
	if (rc.global_param_tr.empty()) return;

	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)mtlRenderEncoder;
	if (_lastVBHandle == nullptr || _lastIBHandle == nullptr) return;

	// Rebind vertex stream (the OIT TR pass runs in its own encoder so we
	// need fresh bindings).
	[enc setVertexBuffer:(__bridge id<MTLBuffer>)_lastVBHandle
		offset:_lastVBOffset atIndex:30];
	// Vertex UBO (ndcMat) — reuse same matrix as the OP/PT pass.
	MetalVertexUniforms vu;
	memcpy(vu.ndcMat, &matrices.GetNormalMatrix()[0][0], sizeof(vu.ndcMat));
	[enc setVertexBytes:&vu length:sizeof(vu) atIndex:0];

	// Bind OIT buffers (pixelBuffer slot 7, counter 8, head 9).
	_oitBuffers.bindFragment(mtlRenderEncoder);

	// Per-frame control uniform: viewport width + pixel buffer size for
	// overflow check.
	struct OITWriteCtl {
		uint32_t viewportWidth;
		uint32_t pixelBufferSize;
		uint32_t pad0, pad1;
	} ctl;
	ctl.viewportWidth = drawableWidth;
	ctl.pixelBufferSize = _oitBuffers.pixelBufferEntries();
	[enc setFragmentBytes:&ctl length:sizeof(ctl) atIndex:2];

	int draws = 0;
	void *curPipe = nullptr;
	void *curDss = nullptr;
	void *curTex = nullptr;
	void *curSmp = nullptr;
	for (const PolyParam& pp : rc.global_param_tr) {
		if (pp.count < 3) continue;
		int gpuPalette = 0;
		void *pipe = _pipelines->getOITWriterPipeline(ListType_Translucent,
				false, pp, gpuPalette, /*dithering*/ false);
		if (pipe == nullptr) continue;
		if (pipe != curPipe) {
			[enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)pipe];
			curPipe = pipe;
		}
		void *dss = _pipelines->getDepthStencilState(
				ListType_Translucent, false, pp);
		if (dss != nullptr && dss != curDss) {
			[enc setDepthStencilState:(__bridge id<MTLDepthStencilState>)dss];
			curDss = dss;
		}

		if (pp.pcw.Texture && pp.texture != nullptr) {
			MetalTexture *mt = static_cast<MetalTexture*>(pp.texture);
			void *texH = mt->getHandle();
			if (texH != nullptr) {
				if (texH != curTex) {
					[enc setFragmentTexture:(__bridge id<MTLTexture>)texH atIndex:0];
					curTex = texH;
				}
				MetalSamplerCache::Key skey = MetalSamplerCache::keyFromTSP(
						pp.tsp, false, pp.tcw.MipMapped != 0, 1);
				void *smp = _samplers.get(skey);
				if (smp != nullptr && smp != curSmp) {
					[enc setFragmentSamplerState:(__bridge id<MTLSamplerState>)smp atIndex:0];
					curSmp = smp;
				}
			}
		}

		[enc drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
			indexCount:pp.count
			indexType:MTLIndexTypeUInt32
			indexBuffer:(__bridge id<MTLBuffer>)_lastIBHandle
			indexBufferOffset:_lastIBOffset + pp.first * sizeof(u32)];
		++draws;
	}
	(void)drawableHeight;
	(void)draws;
}

void MetalDrawer::drawOITResolve(void *mtlRenderEncoder, u32 drawableWidth)
{
	if (!_initialized || mtlRenderEncoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)mtlRenderEncoder;
	void *pipe = _pipelines->getOITResolvePipeline();
	if (pipe == nullptr) return;
	_oitBuffers.bindFragment(mtlRenderEncoder);
	[enc setRenderPipelineState:(__bridge id<MTLRenderPipelineState>)pipe];
	uint32_t vw = drawableWidth;
	[enc setFragmentBytes:&vw length:sizeof(vw) atIndex:0];
	[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

#endif // USE_METAL
