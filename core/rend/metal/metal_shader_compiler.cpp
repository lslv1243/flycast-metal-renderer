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

#include "metal_shader_compiler.h"
#include "stdclass.h"

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>

#include <spirv_msl.hpp>

#include <mutex>

namespace metal_shader_compiler {

namespace {

std::once_flag glslangInitOnce;

void ensureGlslangInit()
{
	std::call_once(glslangInitOnce, []() {
		bool rc = glslang::InitializeProcess();
		verify(rc);
		// We intentionally do not call FinalizeProcess: a Flycast process
		// reuses the compiler many times across renderer hot-swaps, and
		// re-init on top of a finalized state is fragile.
	});
}

EShLanguage toGlslangStage(Stage s)
{
	switch (s) {
	case Stage::Vertex:   return EShLangVertex;
	case Stage::Fragment: return EShLangFragment;
	}
	return EShLangVertex;
}

} // namespace

bool glslToMsl(const char *glsl, Stage stage, std::string& out)
{
	ensureGlslangInit();
	EShLanguage st = toGlslangStage(stage);

	glslang::TShader shader(st);
	const char *strings[1] = { glsl };
	shader.setStrings(strings, 1);
	// Same flavor Flycast's existing Vulkan path uses.
	EShMessages messages = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules);
	if (!shader.parse(GetDefaultResources(), 100, false, messages)) {
		out = std::string(shader.getInfoLog()) + "\n" + shader.getInfoDebugLog();
		return false;
	}

	glslang::TProgram program;
	program.addShader(&shader);
	if (!program.link(messages)) {
		out = std::string(program.getInfoLog()) + "\n" + program.getInfoDebugLog();
		return false;
	}

	std::vector<uint32_t> spirv;
	glslang::GlslangToSpv(*program.getIntermediate(st), spirv);
	if (spirv.empty()) {
		out = "GlslangToSpv produced empty SPIR-V";
		return false;
	}
	return spirvToMsl(spirv, stage, out);
}

bool spirvToMsl(const std::vector<uint32_t>& spirv, Stage stage, std::string& out)
{
	try {
		spirv_cross::CompilerMSL msl(spirv);

		spirv_cross::CompilerMSL::Options mslOpts = msl.get_msl_options();
		mslOpts.platform = spirv_cross::CompilerMSL::Options::macOS;
		// Target a baseline that Apple Silicon + recent Intel Macs both
		// support; Phase 3 doesn't need anything newer.
		mslOpts.set_msl_version(2, 3);
		mslOpts.enable_decoration_binding = true;
		mslOpts.argument_buffers = false;
		msl.set_msl_options(mslOpts);

		spirv_cross::CompilerGLSL::Options commonOpts = msl.get_common_options();
		commonOpts.vertex.flip_vert_y = false;
		msl.set_common_options(commonOpts);

		out = msl.compile();
		(void)stage;          // unused in this path; SPIR-V already knows
		return !out.empty();
	}
	catch (const std::exception& e) {
		out = std::string("SPIRV-Cross MSL compile failed: ") + e.what();
		return false;
	}
}

} // namespace metal_shader_compiler

#endif // USE_METAL
