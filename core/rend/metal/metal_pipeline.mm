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
#import <Foundation/Foundation.h>
#undef Rect

#include "metal_pipeline.h"
#include "metal_shader_compiler.h"
#include "stdclass.h"
#include "hw/pvr/ta_ctx.h"
#include "hw/pvr/ta_structs.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

// -----------------------------------------------------------------------------
// GLSL templates. We keep a single vertex/fragment pair and gate features
// with #defines so the same source covers every variant we need.
// Subset of the Vulkan generator in core/rend/vulkan/shaders.cpp.
// -----------------------------------------------------------------------------

// Vertex shader source as a template — pp_Gouraud selects whether
// base/offs colors get the perspective-correction multiply by vpos.z.
//
// For pp_Gouraud == 1 (smooth shading): premultiply by vpos.z in VS,
// the FS divides back by v_uv.z, giving rational-quadratic
// (perspective-correct) interpolation across the rasterizer.
//
// For pp_Gouraud == 0 (flat shading): all three vertices of a triangle
// share the same color (provoking vertex), so linear interpolation =
// barycentric-correct = perspective-correct. No multiply needed.
//
// UV is always perspective-corrected (textures always need it).
static const char kVSTemplate[] = R"GLSL(#version 450

#if pp_Gouraud == 0
#define INTERPOLATION flat
#else
#define INTERPOLATION
#endif

layout(set = 0, binding = 0) uniform VertexUniforms {
	mat4 ndcMat;
} vu;

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec4 in_base;
layout(location = 2) in vec4 in_offs;
layout(location = 3) in vec2 in_uv;

layout(location = 0) INTERPOLATION out vec4 v_base;
layout(location = 1) INTERPOLATION out vec4 v_offs;
// v_uv carries the projected z in .z so the fragment shader can compute
// fog density and per-pixel depth, matching `vtx_uv.z` in the Vulkan
// generator.
layout(location = 2) out vec3 v_uv;

void main()
{
	vec4 vpos = vu.ndcMat * vec4(in_pos, 1.0);
	v_uv   = vec3(in_uv * vpos.z, vpos.z);
#if pp_Gouraud == 1
	v_base = in_base * vpos.z;
	v_offs = in_offs * vpos.z;
#else
	v_base = in_base;
	v_offs = in_offs;
#endif
	vpos.w = 1.0;
	vpos.z = 0.0;
	gl_Position = vpos;
}
)GLSL";

// Fragment template — subset of Flycast's Vulkan generator. The Vulkan
// path covers more variants (palette modes, naomi2 lighting, bump map,
// dithering, two-volume); ours handles the matrix the actual SA1 boot
// + character-select use:
//
//     pp_Texture          — bind tex0 at fragment slot 0
//     pp_IgnoreTexAlpha   — force texture alpha = 1
//     pp_ShadInstr        — 0..3, applies texture+base shading
//     pp_Offset           — add specular offset
//     pp_UseAlpha         — when 0, force base.a = 1 (matches TSP.UseAlpha=0)
//     pp_FogCtrl          — 0 lookup, 1 per-vertex, 2 off, 3 fully replace
//     pp_ColorClamp       — clamp final color to [colorClampMin, colorClampMax]
//     pp_AlphaTest        — discard on alpha < cp_AlphaTestValue (PT pass)
//
// `vtx_uv` ships as vec3 so the same shader handles div_pos_z=1 (already
// projected on the chip) — z passes through unchanged because Flycast's
// PVR vertex.z is 1/w (post-divide).
static const char kFSTemplate[] = R"GLSL(#version 450

layout(set = 0, binding = 1) uniform FragmentUniforms {
	vec4 colorClampMin;
	vec4 colorClampMax;
	vec4 sp_FOG_COL_RAM;
	vec4 sp_FOG_COL_VERT;
	vec4 ditherDivisor;
	vec4 clipTest;        // x0,y0,x1,y1 pixel coords (pp_ClipInside)
	float cp_AlphaTestValue;
	float sp_FOG_DENSITY;
	float palette_index;
	float trilinearAlpha;
} fu;

#if pp_Texture == 1
layout(set = 1, binding = 0) uniform sampler2D tex0;
#endif
#if pp_FogCtrl != 2
layout(set = 0, binding = 2) uniform sampler2D fog_table;
#endif
#if pp_Palette != 0
layout(set = 0, binding = 3) uniform sampler2D palette;
#endif

#if pp_Gouraud == 0
#define INTERPOLATION flat
#else
#define INTERPOLATION
#endif

layout(location = 0) INTERPOLATION in vec4 v_base;
layout(location = 1) INTERPOLATION in vec4 v_offs;
layout(location = 2) in vec3 v_uv;

layout(location = 0) out vec4 frag_color;

#if pp_FogCtrl != 2
float fog_mode2(float w)
{
	float z = clamp(fu.sp_FOG_DENSITY * w, 1.0, 255.9999);
	float exp_ = floor(log2(z));
	float m = z * 16.0 / pow(2.0, exp_) - 16.0;
	float idx = floor(m) + exp_ * 16.0 + 0.5;
	return texture(fog_table, vec2(idx / 128.0, 0.75 - (m - floor(m)) / 2.0)).r;
}
#endif

void main()
{
#if pp_ClipInside == 1
	// PVR tile-clip "Inside" mode — discard fragments INSIDE the clip
	// rect (e.g. a HUD mask cut out of the main scene). Matches Vulkan
	// shaders.cpp:188-191. clipTest is (x0, y0, x1, y1) in pixel coords.
	if (gl_FragCoord.x >= fu.clipTest.x && gl_FragCoord.x <= fu.clipTest.z
			&& gl_FragCoord.y >= fu.clipTest.y && gl_FragCoord.y <= fu.clipTest.w)
		discard;
#endif
#if pp_Gouraud == 1
	// Undo the vertex shader's premultiply by vpos.z — the rational-
	// quadratic interpolation gives perspective-correct vertex-color
	// interpolation. Matches Vulkan's `pp_Gouraud == 1 && DIV_POS_Z != 1`
	// path. For flat-shaded polys the VS skipped the premultiply, so the
	// linear interpolation (= constant for same-color verts) is already
	// correct without dividing.
	vec4 base = v_base / v_uv.z;
	vec4 offs = v_offs / v_uv.z;
#else
	vec4 base = v_base;
	vec4 offs = v_offs;
#endif
	vec2 uv = v_uv.xy / v_uv.z;
#if pp_UseAlpha == 0
	base.a = 1.0;
#endif
#if pp_FogCtrl == 3
	// Matches Vulkan shaders.cpp:204 — alpha is fog density, not 1.0.
	// FogCtrl=3 polys (sky, distance haze) need to fade with depth.
	base = vec4(fu.sp_FOG_COL_RAM.rgb, fog_mode2(v_uv.z));
#endif
#if pp_Texture == 1
#  if pp_Palette == 1
	// Nearest-filtered palette lookup. tex0 is an R8 index texture (sampler
	// is forced nearest in the drawer); palette is RGBA8 at 1024x1.
	float idx = texture(tex0, uv).r;
	vec4 tex_col = texture(palette,
		vec2(idx * 255.0 / 1023.0 + fu.palette_index, 0.5));
#  elif pp_Palette == 2
	// Bilinear palette: sample 4 surrounding texels, look up 4 palette
	// entries, blend by uv fract. Matches Vulkan shaders.cpp:154-179.
	vec2 texSize = vec2(textureSize(tex0, 0));
	vec2 pixCoord = uv * texSize - 0.5;
	vec2 originPixCoord = floor(pixCoord);
	vec2 sampleUV = (originPixCoord + 0.5) / texSize;
	vec4 c00 = texture(palette,
		vec2(texture(tex0, sampleUV).r * 255.0 / 1023.0 + fu.palette_index, 0.5));
	vec4 c01 = texture(palette,
		vec2(textureOffset(tex0, sampleUV, ivec2(0, 1)).r * 255.0 / 1023.0 + fu.palette_index, 0.5));
	vec4 c11 = texture(palette,
		vec2(textureOffset(tex0, sampleUV, ivec2(1, 1)).r * 255.0 / 1023.0 + fu.palette_index, 0.5));
	vec4 c10 = texture(palette,
		vec2(textureOffset(tex0, sampleUV, ivec2(1, 0)).r * 255.0 / 1023.0 + fu.palette_index, 0.5));
	vec2 weight = pixCoord - originPixCoord;
	vec4 tex_col = mix(mix(c00, c10, weight.x),
	                   mix(c01, c11, weight.x), weight.y);
#  else
	vec4 tex_col = texture(tex0, uv);
#  endif
#  if pp_BumpMap == 1
	float s_ = 3.141592 / 2.0 * (tex_col.a * 15.0 * 16.0 + tex_col.r * 15.0) / 255.0;
	float r_ = 6.283184 * (tex_col.g * 15.0 * 16.0 + tex_col.b * 15.0) / 255.0;
	tex_col.a = clamp(offs.a + offs.r * sin(s_) + offs.g * cos(s_) * cos(r_ - 6.283184 * offs.b), 0.0, 1.0);
	tex_col.rgb = vec3(1.0);
#  elif pp_IgnoreTexAlpha == 1
	tex_col.a = 1.0;
#  endif
#  if pp_ShadInstr == 0
	base = tex_col;
#  elif pp_ShadInstr == 1
	base.rgb *= tex_col.rgb;
	base.a = tex_col.a;
#  elif pp_ShadInstr == 2
	base.rgb = mix(base.rgb, tex_col.rgb, tex_col.a);
#  elif pp_ShadInstr == 3
	base *= tex_col;
#  endif
#endif
#if pp_Offset == 1 && pp_BumpMap == 0
	base.rgb += offs.rgb;
#endif
#if pp_ColorClamp == 1
	base = clamp(base, fu.colorClampMin, fu.colorClampMax);
#endif
#if pp_FogCtrl == 0
	base.rgb = mix(base.rgb, fu.sp_FOG_COL_RAM.rgb, fog_mode2(v_uv.z));
#endif
#if pp_FogCtrl == 1 && pp_Offset == 1 && pp_BumpMap == 0
	// Matches Vulkan shaders.cpp:269 — bumpmap polys repurpose offs.a as
	// sin-arg, so per-vertex fog must be off when bumpmap is on.
	base.rgb = mix(base.rgb, fu.sp_FOG_COL_VERT.rgb, clamp(offs.a, 0.0, 1.0));
#endif
#if pp_TriLinear == 1
	// Trilinear LOD blend — matches Vulkan shaders.cpp:275-277. The
	// drawer feeds trilinearAlpha computed from MipMapD.
	base *= fu.trilinearAlpha;
#endif
#if pp_AlphaTest == 1
	// Match Vulkan's 8-bit alpha quantization (shaders.cpp:280-282) so
	// PT silhouettes don't differ by one 8-bit step on borderline
	// fragments (the threshold value comes from the PVR register as a
	// 0..255 integer — comparing to a quantized alpha avoids 1-pixel
	// flicker at the discard boundary).
	float quantizedA = floor(base.a * 255.0 + 0.5) / 255.0;
	if (quantizedA < fu.cp_AlphaTestValue) discard;
	base.a = 1.0;
#endif
	frag_color = base;

	// Log-depth output — matches Vulkan's `gl_FragDepth = log2(1 +
	// max(w, -0.999999)) / 34.0` so depth distribution lines up with
	// the Vulkan reference and TR depth ordering is consistent.
	float w = 100000.0 * v_uv.z;
	gl_FragDepth = log2(1.0 + max(w, -0.999999)) / 34.0;
}
)GLSL";

// Pipeline key. Mirrors core/rend/vulkan/pipeline.h::PipelineManager::hash.
MetalPipelineKey packKey(u32 listType, bool sortTriangles,
		const PolyParam& pp, int gpuPalette, bool dithering)
{
	u64 hash = pp.pcw.Gouraud | (pp.pcw.Offset << 1) | (pp.pcw.Texture << 2)
		| (pp.pcw.Shadow << 3) | (((pp.tileclip >> 28) == 3) << 4);
	// Encode the full listType (2 bits, values 0..3) at bit 5-6. Previously
	// (listType >> 1) collapsed Opaque=0 and Punch_Through=1 into the same
	// cache slot — even though only PT enables pp_AlphaTest. Two polys
	// differing only by listType would share whichever pipeline was
	// compiled first, mis-discarding (or mis-keeping) fragments.
	hash |= ((u64)(listType & 3) << 5);
	bool ignoreTexAlpha = pp.tsp.IgnoreTexA || pp.tcw.PixelFmt == Pixel565;
	hash |= (pp.tsp.ShadInstr << 7) | (ignoreTexAlpha << 9)
		| (pp.tsp.UseAlpha << 10) | (pp.tsp.ColorClamp << 11)
		| (pp.tsp.FogCtrl << 12) | (pp.tsp.SrcInstr << 14)
		| (pp.tsp.DstInstr << 17);
	hash |= (pp.isp.ZWriteDis << 20) | (pp.isp.CullMode << 21)
		| (pp.isp.DepthMode << 23);
	hash |= ((u64)sortTriangles << 26) | ((u64)gpuPalette << 27);
	hash |= (u64)(pp.tcw.PixelFmt == PixelBumpMap) << 31;
	hash |= (u64)dithering << 32;
	// Trilinear: textured + mipmapped + FilterMode == 2 (Vulkan PipelineParams::trilinear).
	bool trilinear = pp.pcw.Texture && pp.tcw.MipMapped != 0 && pp.tsp.FilterMode == 2;
	hash |= (u64)trilinear << 33;
	return hash;
}

uint32_t packDepthKey(u32 listType, bool sortTriangles, const PolyParam& pp)
{
	uint32_t k = pp.isp.DepthMode & 7;
	k |= (pp.isp.ZWriteDis & 1) << 3;
	k |= (pp.pcw.Shadow & 1) << 4;
	k |= ((listType & 7) << 5);
	k |= (sortTriangles ? 1u : 0u) << 8;
	return k;
}

MTLBlendFactor toMTLBlendFactor(u32 instr, bool src)
{
	switch (instr) {
	case 0:  return MTLBlendFactorZero;
	case 1:  return MTLBlendFactorOne;
	case 2:  return src ? MTLBlendFactorDestinationColor : MTLBlendFactorSourceColor;
	case 3:  return src ? MTLBlendFactorOneMinusDestinationColor
	                    : MTLBlendFactorOneMinusSourceColor;
	case 4:  return MTLBlendFactorSourceAlpha;
	case 5:  return MTLBlendFactorOneMinusSourceAlpha;
	case 6:  return MTLBlendFactorDestinationAlpha;
	case 7:  return MTLBlendFactorOneMinusDestinationAlpha;
	default: return MTLBlendFactorZero;
	}
}

MTLCompareFunction toMTLDepthCompare(u32 mode)
{
	switch (mode & 7) {
	case 0: return MTLCompareFunctionNever;
	case 1: return MTLCompareFunctionLess;
	case 2: return MTLCompareFunctionEqual;
	case 3: return MTLCompareFunctionLessEqual;
	case 4: return MTLCompareFunctionGreater;
	case 5: return MTLCompareFunctionNotEqual;
	case 6: return MTLCompareFunctionGreaterEqual;
	case 7: return MTLCompareFunctionAlways;
	default: return MTLCompareFunctionAlways;
	}
}

MTLCullMode toMTLCullMode(u32 cullMode)
{
	// Dreamcast ISP cull modes:
	//   0 / 1 = no culling
	//   2     = cull if SmallE >= 0
	//   3     = cull if SmallE <  0
	// We approximate the orientation choice with front/back.
	switch (cullMode & 3) {
	case 2: return MTLCullModeFront;
	case 3: return MTLCullModeBack;
	default: return MTLCullModeNone;
	}
}

// Build the MTLVertexDescriptor matching struct Vertex (ta_ctx.h).
// Per-vertex stream is pinned to slot 30 so SPIRV-Cross can use low Metal
// buffer slots for UBOs.
constexpr int kVertexBufferSlot = 30;

// Modifier-volume vertex layout: just float3 position, stride=12. Mirrors
// `core/rend/vulkan/pipeline.cpp:39` for ModVolMode non-Final pipelines.
MTLVertexDescriptor *makeModVolVertexDescriptor()
{
	MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
	vd.attributes[0].format = MTLVertexFormatFloat3;
	vd.attributes[0].offset = 0;
	vd.attributes[0].bufferIndex = kVertexBufferSlot;
	vd.layouts[kVertexBufferSlot].stride = sizeof(float) * 3;
	vd.layouts[kVertexBufferSlot].stepFunction = MTLVertexStepFunctionPerVertex;
	vd.layouts[kVertexBufferSlot].stepRate = 1;
	return vd;
}

MTLVertexDescriptor *makeVertexDescriptor()
{
	MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];

	vd.attributes[0].format = MTLVertexFormatFloat3;
	vd.attributes[0].offset = offsetof(Vertex, x);
	vd.attributes[0].bufferIndex = kVertexBufferSlot;

	vd.attributes[1].format = MTLVertexFormatUChar4Normalized;
	vd.attributes[1].offset = offsetof(Vertex, col);
	vd.attributes[1].bufferIndex = kVertexBufferSlot;

	vd.attributes[2].format = MTLVertexFormatUChar4Normalized;
	vd.attributes[2].offset = offsetof(Vertex, spc);
	vd.attributes[2].bufferIndex = kVertexBufferSlot;

	vd.attributes[3].format = MTLVertexFormatFloat2;
	vd.attributes[3].offset = offsetof(Vertex, u);
	vd.attributes[3].bufferIndex = kVertexBufferSlot;

	// Two-volume mode — second material set. (Disabled in this descriptor
	// for now; the per-pipeline pp_TwoVolumes gate handles divergence.)
	vd.layouts[kVertexBufferSlot].stride = sizeof(Vertex);
	vd.layouts[kVertexBufferSlot].stepFunction = MTLVertexStepFunctionPerVertex;
	vd.layouts[kVertexBufferSlot].stepRate = 1;
	return vd;
}

NSString *const kMSLEntryPoint = @"main0";

// Cache compiled vertex MSL per pp_Gouraud variant. Two variants total
// (flat vs gouraud) — the difference is whether base/offs get the
// vpos.z premultiply.
static std::string gVertexMsl[2];
static bool gVertexMslReady[2] = { false, false };

bool ensureVertexMsl(int gouraud)
{
	gouraud = gouraud ? 1 : 0;
	if (gVertexMslReady[gouraud])
		return true;
	// #version must be the first non-comment line in GLSL — skip past it
	// in the template before injecting the gouraud define.
	const char *body = kVSTemplate;
	if (strncmp(body, "#version", 8) == 0) {
		const char *nl = strchr(body, '\n');
		if (nl != nullptr) body = nl + 1;
	}
	char src[2048];
	snprintf(src, sizeof(src),
		"#version 450\n#define pp_Gouraud %d\n%s", gouraud, body);
	if (!metal_shader_compiler::glslToMsl(src,
			metal_shader_compiler::Stage::Vertex,
			gVertexMsl[gouraud])) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: vertex GLSL→MSL failed: %s",
			gVertexMsl[gouraud].c_str());
		return false;
	}
	gVertexMslReady[gouraud] = true;
	return true;
}

std::string buildFragmentGLSL(const PolyParam& pp, u32 listType, int gpuPalette)
{
	int textured = pp.pcw.Texture ? 1 : 0;
	int shadInstr = pp.tsp.ShadInstr & 3;
	int offset = pp.pcw.Offset ? 1 : 0;
	int ignoreTexAlpha = (pp.tsp.IgnoreTexA || pp.tcw.PixelFmt == Pixel565) ? 1 : 0;
	int alphaTest = (listType == ListType_Punch_Through) ? 1 : 0;
	int useAlpha = pp.tsp.UseAlpha ? 1 : 0;
	int fogCtrl = pp.tsp.FogCtrl & 3;
	int colorClamp = pp.tsp.ColorClamp ? 1 : 0;
	// pp_Palette: 0 = not paletted; 1 = paletted nearest; 2 = paletted
	// bilinear (4-tap manual blend in the FS). Matches Vulkan
	// PipelineParams::palette = poly.tsp.FilterMode + 1 (drawer.cpp:135).
	int palette = (textured && gpuPalette != 0) ? gpuPalette : 0;
	int bumpMap = (textured && pp.tcw.PixelFmt == PixelBumpMap) ? 1 : 0;
	int twoVolumes = (pp.tsp1.full != (u32)-1 || pp.tcw1.full != (u32)-1) ? 1 : 0;
	int gouraud = pp.pcw.Gouraud ? 1 : 0;
	int clipInside = ((pp.tileclip >> 28) == 3) ? 1 : 0;
	// Trilinear: textured + mipmapped + FilterMode == 2 (trilinear pass A
	// or B per Vulkan PipelineParams::trilinear). Mirrors Vulkan
	// shaders.cpp param wiring.
	int trilinear = (textured && pp.tcw.MipMapped != 0 && pp.tsp.FilterMode == 2) ? 1 : 0;
	char defines[1024];
	snprintf(defines, sizeof(defines),
		"#version 450\n"
		"#define pp_Texture %d\n"
		"#define pp_ShadInstr %d\n"
		"#define pp_Offset %d\n"
		"#define pp_IgnoreTexAlpha %d\n"
		"#define pp_AlphaTest %d\n"
		"#define pp_UseAlpha %d\n"
		"#define pp_FogCtrl %d\n"
		"#define pp_ColorClamp %d\n"
		"#define pp_Palette %d\n"
		"#define pp_BumpMap %d\n"
		"#define pp_TwoVolumes %d\n"
		"#define pp_Gouraud %d\n"
		"#define pp_ClipInside %d\n"
		"#define pp_TriLinear %d\n",
		textured, shadInstr, offset, ignoreTexAlpha, alphaTest,
		useAlpha, fogCtrl, colorClamp, palette, bumpMap, twoVolumes,
		gouraud, clipInside, trilinear);
	// Skip the "#version" line in kFSTemplate by finding the first newline
	// past it.
	const char *body = kFSTemplate;
	if (strncmp(body, "#version", 8) == 0) {
		const char *nl = strchr(body, '\n');
		if (nl != nullptr)
			body = nl + 1;
	}
	return std::string(defines) + body;
}

id<MTLLibrary> compileMsl(id<MTLDevice> dev, const std::string& msl)
{
	NSError *err = nil;
	MTLCompileOptions *opts = [MTLCompileOptions new];
	id<MTLLibrary> lib = [dev
		newLibraryWithSource:[NSString stringWithUTF8String:msl.c_str()]
		             options:opts
		               error:&err];
	if (lib == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: MSL lib compile failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error message)");
		ERROR_LOG(RENDERER, "MSL source ↓\n%s", msl.c_str());
	}
	return lib;
}

} // namespace


// ---------------------------------------------------------------------------
// Public class
// ---------------------------------------------------------------------------

MetalPipelineManager::MetalPipelineManager() = default;

MetalPipelineManager::~MetalPipelineManager()
{
	term();
}

bool MetalPipelineManager::init(void *mtlDevice, void *colorPixelFormat)
{
	if (_initialized && _device == mtlDevice
			&& _colorPixelFormat == reinterpret_cast<uintptr_t>(colorPixelFormat))
		return true;

	term();

	if (mtlDevice == nullptr) {
		ERROR_LOG(RENDERER, "MetalPipelineManager::init: null MTLDevice");
		return false;
	}

	_device = mtlDevice;
	_colorPixelFormat = reinterpret_cast<uintptr_t>(colorPixelFormat);
	_initialized = true;

	NOTICE_LOG(RENDERER, "MetalPipelineManager: ready (device=%p, color=%llu)",
		_device, (unsigned long long)_colorPixelFormat);
	return true;
}

void MetalPipelineManager::term()
{
	reset();
	if (_fullscreenQuadPipeline != nullptr) {
		CFBridgingRelease(_fullscreenQuadPipeline);
		_fullscreenQuadPipeline = nullptr;
	}
	if (_modVolFinalFullscreenPipeline != nullptr) {
		CFBridgingRelease(_modVolFinalFullscreenPipeline);
		_modVolFinalFullscreenPipeline = nullptr;
	}
	if (_oitResolvePipeline != nullptr) {
		CFBridgingRelease(_oitResolvePipeline);
		_oitResolvePipeline = nullptr;
	}
	_device = nullptr;
	_colorPixelFormat = 0;
	_initialized = false;
}

void MetalPipelineManager::reset()
{
	for (auto& kv : _pipelines)
		if (kv.second != nullptr) CFBridgingRelease(kv.second);
	_pipelines.clear();

	for (auto& kv : _depthStencilStates)
		if (kv.second != nullptr) CFBridgingRelease(kv.second);
	_depthStencilStates.clear();

	for (auto& kv : _modvolPipelines)
		if (kv.second != nullptr) CFBridgingRelease(kv.second);
	_modvolPipelines.clear();

	for (auto& kv : _modvolDepthStencilStates)
		if (kv.second != nullptr) CFBridgingRelease(kv.second);
	_modvolDepthStencilStates.clear();

	if (_oitWriterTextured != nullptr) { CFBridgingRelease(_oitWriterTextured); _oitWriterTextured = nullptr; }
	if (_oitWriterUntextured != nullptr) { CFBridgingRelease(_oitWriterUntextured); _oitWriterUntextured = nullptr; }
}

void *MetalPipelineManager::getPipeline(u32 listType, bool sortTriangles,
		const PolyParam& pp, int gpuPalette, bool dithering)
{
	MetalPipelineKey key = packKey(listType, sortTriangles, pp, gpuPalette, dithering);
	if (key == _lastPipeKey)
		return _lastPipeVal;
	auto it = _pipelines.find(key);
	if (it != _pipelines.end()) {
		_lastPipeKey = key;
		_lastPipeVal = it->second;
		return it->second;
	}
	void *pipe = createPipeline(listType, sortTriangles, pp, gpuPalette, dithering);
	if (pipe != nullptr) {
		_pipelines[key] = pipe;
		_lastPipeKey = key;
		_lastPipeVal = pipe;
	}
	return pipe;
}

void *MetalPipelineManager::getDepthStencilState(u32 listType,
		bool sortTriangles, const PolyParam& pp)
{
	uint32_t key = packDepthKey(listType, sortTriangles, pp);
	if (key == _lastDssKey)
		return _lastDssVal;
	auto it = _depthStencilStates.find(key);
	if (it != _depthStencilStates.end()) {
		_lastDssKey = key;
		_lastDssVal = it->second;
		return it->second;
	}
	void *dss = createDepthStencilState(listType, sortTriangles, pp);
	if (dss != nullptr) {
		_depthStencilStates[key] = dss;
		_lastDssKey = key;
		_lastDssVal = dss;
	}
	return dss;
}

void *MetalPipelineManager::getModVolPipeline(MetalModVolMode mode, u32 cullMode, bool naomi2)
{
	uint32_t key = ((uint32_t)mode & 7)
		| (((uint32_t)cullMode & 3) << 3)
		| ((naomi2 ? 1u : 0u) << 5);
	if (key == _lastMvPipeKey)
		return _lastMvPipeVal;
	auto it = _modvolPipelines.find(key);
	if (it != _modvolPipelines.end()) {
		_lastMvPipeKey = key;
		_lastMvPipeVal = it->second;
		return it->second;
	}
	void *pipe = createModVolPipeline(mode, cullMode, naomi2);
	if (pipe != nullptr) {
		_modvolPipelines[key] = pipe;
		_lastMvPipeKey = key;
		_lastMvPipeVal = pipe;
	}
	return pipe;
}

void *MetalPipelineManager::getModVolDepthStencilState(MetalModVolMode mode)
{
	uint32_t key = (uint32_t)mode;
	if (key == _lastMvDssKey)
		return _lastMvDssVal;
	auto it = _modvolDepthStencilStates.find(key);
	if (it != _modvolDepthStencilStates.end()) {
		_lastMvDssKey = key;
		_lastMvDssVal = it->second;
		return it->second;
	}
	void *dss = createModVolDepthStencilState(mode);
	if (dss != nullptr) {
		_modvolDepthStencilStates[key] = dss;
		_lastMvDssKey = key;
		_lastMvDssVal = dss;
	}
	return dss;
}

void *MetalPipelineManager::getFullscreenQuadPipeline()
{
	if (_fullscreenQuadPipeline != nullptr)
		return _fullscreenQuadPipeline;
	_fullscreenQuadPipeline = createFullscreenQuadPipeline();
	return _fullscreenQuadPipeline;
}

void *MetalPipelineManager::getModVolFinalFullscreenPipeline()
{
	if (_modVolFinalFullscreenPipeline != nullptr)
		return _modVolFinalFullscreenPipeline;
	_modVolFinalFullscreenPipeline = createModVolFinalFullscreenPipeline();
	return _modVolFinalFullscreenPipeline;
}

void *MetalPipelineManager::getOITWriterPipeline(u32 listType, bool sortTriangles,
		const PolyParam& pp, int gpuPalette, bool dithering)
{
	bool useTex = (pp.pcw.Texture != 0);
	void *&slot = useTex ? _oitWriterTextured : _oitWriterUntextured;
	if (slot != nullptr)
		return slot;
	slot = createOITWriterPipeline(listType, sortTriangles, pp, gpuPalette, dithering);
	return slot;
}

void *MetalPipelineManager::getOITResolvePipeline()
{
	if (_oitResolvePipeline != nullptr)
		return _oitResolvePipeline;
	_oitResolvePipeline = createOITResolvePipeline();
	return _oitResolvePipeline;
}

// ---------------------------------------------------------------------------
// Private builders
// ---------------------------------------------------------------------------

void *MetalPipelineManager::createPipeline(u32 listType, bool sortTriangles,
		const PolyParam& pp, int gpuPalette, bool dithering)
{
	(void)gpuPalette;
	(void)dithering;
	if (!_initialized || _device == nullptr) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: createPipeline before init");
		return nullptr;
	}
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;

	int gouraud = pp.pcw.Gouraud ? 1 : 0;
	if (!ensureVertexMsl(gouraud))
		return nullptr;
	std::string fsGlsl = buildFragmentGLSL(pp, listType, gpuPalette);

	// FLYCAST_DUMP_FIRST_MSL=1: print the first vertex+fragment MSL the
	// pipeline manager emits. Lets us spot SPIRV-Cross translation issues
	// without re-running glslang manually.
	static bool dumpedFirst = false;
	if (!dumpedFirst && getenv("FLYCAST_DUMP_FIRST_MSL")) {
		dumpedFirst = true;
		NOTICE_LOG(RENDERER, "=== Vertex MSL (gouraud=%d) ===\n%s",
			gouraud, gVertexMsl[gouraud].c_str());
	}
	std::string fsMsl;
	if (!metal_shader_compiler::glslToMsl(fsGlsl.c_str(),
			metal_shader_compiler::Stage::Fragment, fsMsl)) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: FS GLSL→MSL failed: %s",
			fsMsl.c_str());
		return nullptr;
	}
	if (!dumpedFirst /* never goes back to false */) {} // suppress unused
	static bool dumpedFsOnce = false;
	if (!dumpedFsOnce && getenv("FLYCAST_DUMP_FIRST_MSL")) {
		dumpedFsOnce = true;
		NOTICE_LOG(RENDERER, "=== Fragment GLSL ===\n%s", fsGlsl.c_str());
		NOTICE_LOG(RENDERER, "=== Fragment MSL ===\n%s", fsMsl.c_str());
	}

	id<MTLLibrary> vsLib = compileMsl(dev, gVertexMsl[gouraud]);
	id<MTLLibrary> fsLib = compileMsl(dev, fsMsl);
	if (vsLib == nil || fsLib == nil) return nullptr;

	id<MTLFunction> vsFn = [vsLib newFunctionWithName:kMSLEntryPoint];
	id<MTLFunction> fsFn = [fsLib newFunctionWithName:kMSLEntryPoint];
	if (vsFn == nil || fsFn == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: missing %s in compiled MSL",
			[kMSLEntryPoint UTF8String]);
		return nullptr;
	}

	MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction = vsFn;
	desc.fragmentFunction = fsFn;
	desc.vertexDescriptor = makeVertexDescriptor();

	MTLPixelFormat color = (MTLPixelFormat)_colorPixelFormat;
	if (color == MTLPixelFormatInvalid)
		color = MTLPixelFormatBGRA8Unorm;
	desc.colorAttachments[0].pixelFormat = color;

	MTLRenderPipelineColorAttachmentDescriptor *cad = desc.colorAttachments[0];
	// Always enable blending. Vulkan does the same: when SrcInstr=1/DstInstr=0
	// (One/Zero) the blend is a no-op anyway, but having it on means
	// opaque polys that explicitly set non-(One,Zero) blend factors (smoke,
	// particles, some HUD effects in SA1) composite correctly.
	cad.blendingEnabled = YES;
	cad.rgbBlendOperation   = MTLBlendOperationAdd;
	cad.alphaBlendOperation = MTLBlendOperationAdd;
	cad.sourceRGBBlendFactor        = toMTLBlendFactor(pp.tsp.SrcInstr, true);
	cad.destinationRGBBlendFactor   = toMTLBlendFactor(pp.tsp.DstInstr, false);
	cad.sourceAlphaBlendFactor      = toMTLBlendFactor(pp.tsp.SrcInstr, true);
	cad.destinationAlphaBlendFactor = toMTLBlendFactor(pp.tsp.DstInstr, false);
	// Keep alpha writes on — the Vulkan path writes RGBA so destination-
	// alpha blend factors (SrcInstr/DstInstr 6/7 = DstAlpha) read the
	// correct accumulated alpha back. layer.opaque=YES still hides the
	// final framebuffer alpha from the compositor.
	cad.writeMask = MTLColorWriteMaskAll;

	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	desc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;

	(void)sortTriangles;

	NSError *err = nil;
	id<MTLRenderPipelineState> pso =
		[dev newRenderPipelineStateWithDescriptor:desc error:&err];
	if (pso == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: newRenderPipelineState failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error message)");
		return nullptr;
	}
	return (__bridge_retained void *)pso;
}

void *MetalPipelineManager::createDepthStencilState(u32 listType,
		bool sortTriangles, const PolyParam& pp)
{
	if (!_initialized || _device == nullptr) return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;

	MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];

	if (listType == ListType_Punch_Through || sortTriangles)
		dsd.depthCompareFunction = MTLCompareFunctionGreaterEqual;
	else
		dsd.depthCompareFunction = toMTLDepthCompare(pp.isp.DepthMode);

	bool depthWriteEnable;
	if (sortTriangles)
		depthWriteEnable = false;
	else if (listType == ListType_Punch_Through)
		depthWriteEnable = true;
	else
		depthWriteEnable = !pp.isp.ZWriteDis;
	dsd.depthWriteEnabled = depthWriteEnable ? YES : NO;

	// Stencil setup for OP/PT polys. Matches Vulkan's two-bit shadow scheme
	// (`vulkan/pipeline.cpp:342-358`):
	//   bit 0x80: "the last poly drawn here had pcw.Shadow set". Maintained
	//             actively by every OP/PT poly — shadow-flagged polys write
	//             0x80, non-shadow polys *clear* 0x80 so they don't inherit
	//             stale shadow bits from earlier shadow-flagged polys.
	//   bit 0x01: "this pixel is inside a shadow volume". Set/cleared by the
	//             ModVol Inclusion/Exclusion passes.
	// The ModVol Final pass darkens iff BOTH bits are set. Without the
	// non-shadow path here, shadow flags leak through occluders.
	if (listType == ListType_Opaque || listType == ListType_Punch_Through) {
		MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
		sd.stencilCompareFunction = MTLCompareFunctionAlways;
		sd.stencilFailureOperation = MTLStencilOperationKeep;
		sd.depthFailureOperation   = MTLStencilOperationKeep;
		sd.depthStencilPassOperation = MTLStencilOperationReplace;
		sd.readMask  = 0xff;
		sd.writeMask = 0x80;     // only update the shadow bit
		// Reference is set per-draw to 0x80 (shadow) or 0 (clear) via
		// MetalDrawer::drawPoly, depending on pp.pcw.Shadow.
		dsd.frontFaceStencil = sd;
		dsd.backFaceStencil  = sd;
	}

	id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
	if (dss == nil) return nullptr;
	return (__bridge_retained void *)dss;
}

void *MetalPipelineManager::createModVolPipeline(MetalModVolMode mode, u32 cullMode, bool naomi2)
{
	(void)naomi2;
	if (!_initialized || _device == nullptr) return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;

	// Modifier volumes use a position-only vertex stream (stride=12); they
	// don't read base/offset/uv. The shader is a trivial pass-through whose
	// output goes nowhere — only stencil ops matter — except for ModVolMode
	// Final, which paints a darkened color over the shadowed regions.
	const char *modvolVsSrc =
		"#version 450\n"
		"layout(set=0, binding=0) uniform VertexUniforms { mat4 ndcMat; } vu;\n"
		"layout(location=0) in vec3 in_pos;\n"
		"void main() { gl_Position = vu.ndcMat * vec4(in_pos, 1.0); }\n";
	std::string vsMsl;
	if (!metal_shader_compiler::glslToMsl(modvolVsSrc, metal_shader_compiler::Stage::Vertex, vsMsl))
		return nullptr;

	const char *fsSrc =
		"#version 450\n"
		"layout(location=0) out vec4 frag_color;\n"
		"void main() { frag_color = vec4(0, 0, 0, 0.4); }\n";
	std::string fsMsl;
	if (!metal_shader_compiler::glslToMsl(fsSrc, metal_shader_compiler::Stage::Fragment, fsMsl))
		return nullptr;

	id<MTLLibrary> vsLib = compileMsl(dev, vsMsl);
	id<MTLLibrary> fsLib = compileMsl(dev, fsMsl);
	if (vsLib == nil || fsLib == nil) return nullptr;

	id<MTLFunction> vsFn = [vsLib newFunctionWithName:kMSLEntryPoint];
	id<MTLFunction> fsFn = [fsLib newFunctionWithName:kMSLEntryPoint];

	MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction = vsFn;
	desc.fragmentFunction = fsFn;
	desc.vertexDescriptor = makeModVolVertexDescriptor();

	MTLPixelFormat color = (MTLPixelFormat)_colorPixelFormat;
	if (color == MTLPixelFormatInvalid)
		color = MTLPixelFormatBGRA8Unorm;
	desc.colorAttachments[0].pixelFormat = color;
	desc.colorAttachments[0].writeMask =
		(mode == MetalModVolMode::Final) ? MTLColorWriteMaskAll
		                                 : MTLColorWriteMaskNone;
	if (mode == MetalModVolMode::Final) {
		desc.colorAttachments[0].blendingEnabled = YES;
		desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
		desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
		desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
		desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	}
	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	desc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;

	(void)cullMode;

	NSError *err = nil;
	id<MTLRenderPipelineState> pso =
		[dev newRenderPipelineStateWithDescriptor:desc error:&err];
	if (pso == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: modvol pipeline create failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error message)");
		return nullptr;
	}
	return (__bridge_retained void *)pso;
}

void *MetalPipelineManager::createModVolDepthStencilState(MetalModVolMode mode)
{
	if (!_initialized || _device == nullptr) return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;
	MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];

	// Modifier volumes don't depth-test against the depth buffer in the
	// traditional sense. Vulkan (pipeline.cpp:94-96) uses STRICT Greater
	// for XOR/OR (reverse-Z), and Always for Final — strict avoids
	// coplanar volume-edge polys counting twice on Z-fight ties.
	switch (mode) {
	case MetalModVolMode::Final:
		dsd.depthCompareFunction = MTLCompareFunctionAlways;
		dsd.depthWriteEnabled = NO;
		break;
	default:
		dsd.depthCompareFunction = MTLCompareFunctionGreater;
		dsd.depthWriteEnabled = NO;
		break;
	}

	// Stencil setup mirrors the Vulkan path: invert on pass for XOR,
	// replace for OR / Inclusion / Exclusion, sample-and-clear for Final.
	MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
	sd.stencilCompareFunction = MTLCompareFunctionAlways;
	switch (mode) {
	case MetalModVolMode::Xor:
		sd.stencilFailureOperation = MTLStencilOperationKeep;
		sd.depthFailureOperation   = MTLStencilOperationKeep;
		sd.depthStencilPassOperation = MTLStencilOperationInvert;
		sd.readMask = 0x02;
		sd.writeMask = 0x02;
		break;
	case MetalModVolMode::Or:
		sd.stencilFailureOperation = MTLStencilOperationKeep;
		sd.depthFailureOperation   = MTLStencilOperationKeep;
		sd.depthStencilPassOperation = MTLStencilOperationReplace;
		sd.readMask = 0x02;
		sd.writeMask = 0x02;
		break;
	case MetalModVolMode::Inclusion:
		// Vulkan equivalent (pipeline.cpp:82):
		//   StencilOpState(Zero, Replace, Zero, LessOrEqual, 3, 3, 1)
		// Test: (ref & 3) <= (stencil & 3). Reference is 1 from the drawer,
		// so the test is "1 <= (stencil & 3)". Pixels where XOR/OR-set bit
		// 0x02 was set pass (1 <= 2 = true); the Replace op writes the low
		// two bits to reference=1, which sets bit 0x01 ("inside shadow
		// volume") and clears bit 0x02 (consumed). Pixels without bit 0x02
		// fail; failOp/depthFailOp Zero clears both bits so they don't
		// carry the inside-volume flag.
		sd.stencilCompareFunction = MTLCompareFunctionLessEqual;
		sd.stencilFailureOperation = MTLStencilOperationZero;
		sd.depthFailureOperation   = MTLStencilOperationZero;
		sd.depthStencilPassOperation = MTLStencilOperationReplace;
		sd.readMask = 0x03;
		sd.writeMask = 0x03;
		break;
	case MetalModVolMode::Exclusion:
		// Vulkan (pipeline.cpp:85):
		//   StencilOpState(Zero, Keep, Zero, Equal, 3, 3, 1)
		// Reference 1, test (ref & 3) == (stencil & 3). Pixels where
		// bit 0x01 is set (and bit 0x02 clear — i.e. previously included)
		// pass; passOp Keep leaves them flagged. Everything else clears.
		sd.stencilCompareFunction = MTLCompareFunctionEqual;
		sd.stencilFailureOperation = MTLStencilOperationZero;
		sd.depthFailureOperation   = MTLStencilOperationZero;
		sd.depthStencilPassOperation = MTLStencilOperationKeep;
		sd.readMask = 0x03;
		sd.writeMask = 0x03;
		break;
	case MetalModVolMode::Final:
		// Vulkan (pipeline.cpp:88):
		//   StencilOpState(Zero, Zero, Zero, Equal, 0x81, 3, 0x81)
		// Reference 0x81. Test (0x81 & 0x81) == (stencil & 0x81) →
		// requires BOTH bit 0x01 ("inside shadow volume", from Inclusion)
		// AND bit 0x80 ("last poly here had pcw.Shadow=1", from OP/PT)
		// to be set. Pass darkens the pixel and clears the stencil so
		// subsequent frames start clean.
		sd.stencilCompareFunction = MTLCompareFunctionEqual;
		sd.stencilFailureOperation = MTLStencilOperationZero;
		sd.depthFailureOperation   = MTLStencilOperationZero;
		sd.depthStencilPassOperation = MTLStencilOperationZero;
		sd.readMask = 0x81;
		sd.writeMask = 0x83;
		break;
	}
	dsd.frontFaceStencil = sd;
	dsd.backFaceStencil  = sd;

	id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
	if (dss == nil) return nullptr;
	return (__bridge_retained void *)dss;
}

void *MetalPipelineManager::createFullscreenQuadPipeline()
{
	if (!_initialized || _device == nullptr) return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;

	// Native MSL — no GLSL→MSL pass needed. Used by RenderFramebuffer / FMV.
	NSString *src = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FSQOut {
	float4 position [[position]];
	float2 uv;
};

vertex FSQOut fsq_vs(uint vid [[vertex_id]])
{
	const float2 pos[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
	const float2 uv [3] = { float2(0, 1),   float2(2, 1),  float2(0, -1) };
	FSQOut out;
	out.position = float4(pos[vid], 0.0, 1.0);
	out.uv = uv[vid];
	return out;
}

fragment float4 fsq_fs(FSQOut in [[stage_in]],
		texture2d<float> tex [[texture(0)]],
		sampler smp [[sampler(0)]])
{
	return tex.sample(smp, in.uv);
}
)MSL";
	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
	if (lib == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: fsq lib failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error message)");
		return nullptr;
	}
	id<MTLFunction> vs = [lib newFunctionWithName:@"fsq_vs"];
	id<MTLFunction> fs = [lib newFunctionWithName:@"fsq_fs"];

	MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction = vs;
	desc.fragmentFunction = fs;
	MTLPixelFormat color = (MTLPixelFormat)_colorPixelFormat;
	if (color == MTLPixelFormatInvalid) color = MTLPixelFormatBGRA8Unorm;
	desc.colorAttachments[0].pixelFormat = color;
	desc.colorAttachments[0].blendingEnabled = NO;
	desc.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	desc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;

	id<MTLRenderPipelineState> pso =
		[dev newRenderPipelineStateWithDescriptor:desc error:&err];
	if (pso == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: fsq pipeline failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error message)");
		return nullptr;
	}
	return (__bridge_retained void *)pso;
}

void *MetalPipelineManager::createModVolFinalFullscreenPipeline()
{
	if (!_initialized || _device == nullptr) return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;

	// Vertex-less fullscreen triangle. No vertex stream binding needed —
	// position is derived from `[[vertex_id]]`. The fragment shader emits
	// a translucent dark color and the pipeline's blend mode mixes it
	// with the framebuffer (stencil test gates which pixels we touch).
	NSString *src = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct V { float4 position [[position]]; };

vertex V mv_final_vs(uint vid [[vertex_id]])
{
	const float2 pos[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
	V out;
	out.position = float4(pos[vid], 0.0, 1.0);
	return out;
}

struct MvFinalFu { float shadow_alpha; };

fragment float4 mv_final_fs(constant MvFinalFu& fu [[buffer(0)]])
{
	// Matches Vulkan drawer.cpp:287: alpha = 1 - FPU_SHAD_SCALE.scale_factor/256
	return float4(0.0, 0.0, 0.0, fu.shadow_alpha);
}
)MSL";
	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
	if (lib == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: mv_final lib failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error message)");
		return nullptr;
	}
	id<MTLFunction> vs = [lib newFunctionWithName:@"mv_final_vs"];
	id<MTLFunction> fs = [lib newFunctionWithName:@"mv_final_fs"];

	MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction = vs;
	desc.fragmentFunction = fs;
	// No vertex descriptor — fully procedural.
	MTLPixelFormat color = (MTLPixelFormat)_colorPixelFormat;
	if (color == MTLPixelFormatInvalid) color = MTLPixelFormatBGRA8Unorm;
	desc.colorAttachments[0].pixelFormat = color;
	desc.colorAttachments[0].blendingEnabled = YES;
	desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
	desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
	desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	desc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;

	id<MTLRenderPipelineState> pso =
		[dev newRenderPipelineStateWithDescriptor:desc error:&err];
	if (pso == nil) {
		ERROR_LOG(RENDERER, "MetalPipelineManager: mv_final pipeline failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error message)");
		return nullptr;
	}
	return (__bridge_retained void *)pso;
}

// -----------------------------------------------------------------------------
// OIT pipelines — native MSL.
//
// The OIT writer pipeline runs against TR polygons. Its fragment shader
// computes the final color exactly like the standard textured shader but
// then *appends* the result to a per-pixel linked list instead of writing
// to the framebuffer. Atomic operations claim a slot in the pixel buffer,
// the entry's `next` field is set via atomic_exchange of the head pointer.
//
// SPIRV-Cross's GLSL→MSL translation of `atomicAdd` / `atomicExchange` is
// fiddly across MSL versions, so we ship the OIT shader as native MSL —
// the body is small and concentrated, the variant matrix (texture / shading
// mode / fog) is degraded to a single common case for this first cut.
// -----------------------------------------------------------------------------

static const char *kOITWriterMSL = R"MSL(
#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

constant bool use_tex [[function_constant(0)]];

struct VSIn {
	// The vertex descriptor declares attributes 1 and 2 as
	// MTLVertexFormatUChar4Normalized — Metal auto-normalizes them to
	// float4 in shader. The earlier struct declared them as uchar4
	// which mismatches the descriptor format and risks a pipeline
	// validation failure on strict drivers.
	float3 pos    [[attribute(0)]];
	float4 base   [[attribute(1)]];
	float4 offs   [[attribute(2)]];
	float2 uv     [[attribute(3)]];
};

struct VSOut {
	float4 position [[position]];
	float4 base;
	float4 offs;
	float2 uv;
	float  depth;
};

struct VertexUniforms { float4x4 ndcMat; };

struct OITWriteCtl {
	uint viewportWidth;
	uint pixelBufferSize;
	uint pad0;
	uint pad1;
};

struct Pixel {
	uint  color;
	float depth;
	uint  next;
	uint  polyParamIdx;
};

vertex VSOut oit_vs(VSIn vin [[stage_in]],
		constant VertexUniforms& vu [[buffer(0)]])
{
	float4 p = vu.ndcMat * float4(vin.pos, 1.0);
	VSOut o;
	// vin.base/offs are already pre-normalized to [0,1] by the
	// vertex descriptor's UChar4Normalized format; just copy through.
	o.position = p;
	o.base = vin.base;
	o.offs = vin.offs;
	o.uv = vin.uv;
	o.depth = p.z;
	return o;
}

fragment void oit_writer_fs(VSOut in [[stage_in]],
		constant OITWriteCtl& ctl [[buffer(2)]],
		texture2d<float> tex0 [[texture(0), function_constant(use_tex)]],
		sampler smp0          [[sampler(0), function_constant(use_tex)]],
		device atomic_uint *pixelCounter   [[buffer(8)]],
		device atomic_uint *abufferPointer [[buffer(9)]],
		device Pixel       *pixelBuffer    [[buffer(7)]])
{
	float4 base = in.base;
	if (use_tex) {
		float4 tc = tex0.sample(smp0, in.uv);
		base.rgb *= tc.rgb;
		base.a   *= tc.a;
	}
	base.rgb += in.offs.rgb;
	if (base.a <= 0.0)
		return;

	uint slot = atomic_fetch_add_explicit(pixelCounter, 1u, memory_order_relaxed);
	if (slot >= ctl.pixelBufferSize)
		return;          // overflow — drop this fragment
	uint px = uint(in.position.y) * ctl.viewportWidth + uint(in.position.x);
	uint prev = atomic_exchange_explicit(&abufferPointer[px], slot + 1u,
			memory_order_relaxed);
	uint packed = (uint(base.r * 255.0) <<  0)
		| (uint(base.g * 255.0) <<  8)
		| (uint(base.b * 255.0) << 16)
		| (uint(base.a * 255.0) << 24);
	pixelBuffer[slot].color = packed;
	pixelBuffer[slot].depth = in.depth;
	pixelBuffer[slot].next  = prev;      // 0 means "tail"
	pixelBuffer[slot].polyParamIdx = 0;
}
)MSL";

static const char *kOITResolveMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FSQOut { float4 position [[position]]; };

vertex FSQOut oit_resolve_vs(uint vid [[vertex_id]])
{
	const float2 pos[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
	FSQOut out;
	out.position = float4(pos[vid], 0.0, 1.0);
	return out;
}

struct Pixel {
	uint  color;
	float depth;
	uint  next;
	uint  polyParamIdx;
};

constant uint MAX_ENTRIES = 32;

fragment float4 oit_resolve_fs(FSQOut in [[stage_in]],
		constant uint& viewportWidth [[buffer(0)]],
		device const uint  *abufferPointer [[buffer(9)]],
		device const Pixel *pixelBuffer    [[buffer(7)]])
{
	uint px = uint(in.position.y) * viewportWidth + uint(in.position.x);
	uint head = abufferPointer[px];

	// Walk the linked list, collect up to MAX_ENTRIES entries. The writer
	// uses 1-based indices so 0 marks "no entry".
	uint nodes[MAX_ENTRIES];
	float depths[MAX_ENTRIES];
	uint count = 0;
	uint cur = head;
	while (cur != 0 && count < MAX_ENTRIES) {
		uint idx = cur - 1u;
		nodes[count] = idx;
		depths[count] = pixelBuffer[idx].depth;
		++count;
		cur = pixelBuffer[idx].next;
	}
	if (count == 0)
		discard_fragment();

	// Insertion sort by depth, back-to-front (higher depth first since
	// PVR Z is 1/w — larger value = closer).
	for (uint i = 1; i < count; ++i) {
		uint n = nodes[i];
		float d = depths[i];
		uint j = i;
		while (j > 0 && depths[j-1] > d) {
			nodes[j] = nodes[j-1];
			depths[j] = depths[j-1];
			--j;
		}
		nodes[j] = n;
		depths[j] = d;
	}

	// Blend back-to-front (entries are in increasing depth order; PVR
	// reverse-Z means smallest depth = farthest, so iterate forward).
	float4 acc = float4(0.0);
	for (uint i = 0; i < count; ++i) {
		uint packed = pixelBuffer[nodes[i]].color;
		float4 src;
		src.r = float((packed >>  0) & 0xff) / 255.0;
		src.g = float((packed >>  8) & 0xff) / 255.0;
		src.b = float((packed >> 16) & 0xff) / 255.0;
		src.a = float((packed >> 24) & 0xff) / 255.0;
		acc.rgb = src.rgb * src.a + acc.rgb * (1.0 - src.a);
		acc.a   = src.a       + acc.a   * (1.0 - src.a);
	}
	return acc;
}
)MSL";

void *MetalPipelineManager::createOITWriterPipeline(u32 listType, bool sortTriangles,
		const PolyParam& pp, int gpuPalette, bool dithering)
{
	(void)sortTriangles; (void)gpuPalette; (void)dithering;
	if (!_initialized || _device == nullptr) return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;

	MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
	bool useTex = (pp.pcw.Texture != 0);
	[fc setConstantValue:&useTex type:MTLDataTypeBool withName:@"use_tex"];

	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kOITWriterMSL]
		options:nil error:&err];
	if (lib == nil) {
		ERROR_LOG(RENDERER, "OIT writer compile failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error)");
		return nullptr;
	}
	id<MTLFunction> vsFn = [lib newFunctionWithName:@"oit_vs"];
	id<MTLFunction> fsFn = [lib newFunctionWithName:@"oit_writer_fs"
		constantValues:fc error:&err];
	if (vsFn == nil || fsFn == nil) {
		ERROR_LOG(RENDERER, "OIT writer functions missing: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error)");
		return nullptr;
	}

	MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction = vsFn;
	desc.fragmentFunction = fsFn;
	desc.vertexDescriptor = makeVertexDescriptor();
	MTLPixelFormat color = (MTLPixelFormat)_colorPixelFormat;
	if (color == MTLPixelFormatInvalid) color = MTLPixelFormatBGRA8Unorm;
	desc.colorAttachments[0].pixelFormat = color;
	desc.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	desc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	(void)listType;
	(void)pp;

	id<MTLRenderPipelineState> pso =
		[dev newRenderPipelineStateWithDescriptor:desc error:&err];
	if (pso == nil) {
		ERROR_LOG(RENDERER, "OIT writer PSO failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error)");
		return nullptr;
	}
	return (__bridge_retained void *)pso;
}

void *MetalPipelineManager::createOITResolvePipeline()
{
	if (!_initialized || _device == nullptr) return nullptr;
	id<MTLDevice> dev = (__bridge id<MTLDevice>)_device;

	NSError *err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kOITResolveMSL]
		options:nil error:&err];
	if (lib == nil) {
		ERROR_LOG(RENDERER, "OIT resolve compile failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error)");
		return nullptr;
	}
	id<MTLFunction> vsFn = [lib newFunctionWithName:@"oit_resolve_vs"];
	id<MTLFunction> fsFn = [lib newFunctionWithName:@"oit_resolve_fs"];

	MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction = vsFn;
	desc.fragmentFunction = fsFn;
	MTLPixelFormat color = (MTLPixelFormat)_colorPixelFormat;
	if (color == MTLPixelFormatInvalid) color = MTLPixelFormatBGRA8Unorm;
	desc.colorAttachments[0].pixelFormat = color;
	// Blend the resolved (back-to-front) composited TR over the previously-
	// painted OP/PT framebuffer using straight alpha blending.
	desc.colorAttachments[0].blendingEnabled = YES;
	desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
	desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
	desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
	desc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;

	id<MTLRenderPipelineState> pso =
		[dev newRenderPipelineStateWithDescriptor:desc error:&err];
	if (pso == nil) {
		ERROR_LOG(RENDERER, "OIT resolve PSO failed: %s",
			err ? [[err localizedDescription] UTF8String] : "(no error)");
		return nullptr;
	}
	return (__bridge_retained void *)pso;
}

#endif  // USE_METAL
