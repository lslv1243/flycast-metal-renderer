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

#include "ui/imgui_driver.h"

// Pure C++ facade. The implementation (.mm) holds Objective-C state behind
// opaque `void*` so this header is includable from plain C++ translation
// units. Mirrors VulkanDriver / OpenGLDriver but targets imgui_impl_metal.
class MetalDriver final : public ImGuiDriver
{
public:
	MetalDriver();
	~MetalDriver() override;

	void reset() override;
	void newFrame() override;
	void renderDrawData(ImDrawData *drawData, bool gui_open) override;
	void present() override;

	ImTextureID getTexture(const std::string& name) override;
	ImTextureID updateTexture(const std::string& name, const u8 *data,
		int width, int height, bool nearestSampling) override;
	void deleteTexture(const std::string& name) override;

private:
	bool initialized = false;
	void *renderPassDescriptor = nullptr;   // MTLRenderPassDescriptor *
	void *currentDrawable = nullptr;        // id<CAMetalDrawable>
	void *currentCommandBuffer = nullptr;   // id<MTLCommandBuffer>
};

#endif
