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

#include <string>
#include <vector>
#include <cstdint>

namespace metal_shader_compiler {

enum class Stage {
	Vertex,
	Fragment,
};

// Compile a GLSL shader (Flycast-style runtime-generated source) into MSL.
// Returns true on success and writes the translated Metal Shading Language
// source into `out`. On failure, writes the diagnostic into `out`.
//
// Pipeline: GLSL → glslang → SPIR-V → SPIRV-Cross (MSL backend) → MSL.
bool glslToMsl(const char *glsl, Stage stage, std::string& out);

// Direct SPIR-V → MSL translation, when callers already have SPIR-V (e.g.
// shaders compiled offline).
bool spirvToMsl(const std::vector<uint32_t>& spirv, Stage stage, std::string& out);

} // namespace metal_shader_compiler

#endif
