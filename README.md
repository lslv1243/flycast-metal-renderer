# Flycast — Native Apple Metal renderer

A native **Apple Metal** rendering backend for [Flycast](https://github.com/flyinghead/flycast),
the Sega Dreamcast / NAOMI emulator. It drives the Dreamcast's PowerVR2
graphics directly on Metal instead of going through MoltenVK's
Vulkan→Metal translation layer.

> **This is a renderer-only fork.** It contains the upstream Flycast
> tree plus a new `core/rend/metal/` backend and the minimal core
> changes needed to wire it in. The goal is to share the Metal renderer
> work — not to maintain a competing Flycast distribution. The original
> project README is preserved as [`README.flycast.md`](README.flycast.md).
> See [Attribution & license](#attribution--license).

## Why

On macOS, Flycast renders through Vulkan via MoltenVK, which translates
Vulkan calls to Metal at runtime. This backend talks to Metal directly:
`MTLDevice`, `MTLCommandQueue`, a `CAMetalLayer` swapchain, and Metal
pipeline/depth-stencil state objects — no translation layer in between.

## Status

Functionally complete for any Dreamcast title that doesn't require
NAOMI2 two-volume mode. Two games are verified end-to-end:

- **Sonic Adventure 1** (US, v1.005) — boots through the BIOS, title
  screen, and into the demo loop. 686–1045 draws/frame.
- **Wacky Races** (USA) — boots into in-race gameplay with active
  modifier-volume (stencil) shadows. Proves the renderer generalizes
  beyond a single title.

**Performance:** Metal and Vulkan/MoltenVK tie at ~640 emulator-fps on
SA1's demo loop (~10.7× real-time Dreamcast) on an Apple M2 Max.

What's implemented: the full TA pass set (opaque / punch-through /
translucent / modifier-volume), textures + render-to-texture, paletted
textures with a 1024-entry LUT, fog tables, per-pixel-linked-list OIT,
the modifier-volume shadow stencil pipeline, and an ImGui Metal backend.

Not yet done (and not needed for Dreamcast home titles): NAOMI2
two-volume materials and NAOMI2 hardware lighting. A few small
Vulkan-divergences are catalogued in [`METAL.md`](METAL.md#whats-not-done).

## Where the code lives

All of the renderer is under **[`core/rend/metal/`](core/rend/metal/)**
(~3,000 lines across 9 source pairs). The wiring into Flycast's renderer
selection lives in `core/types.h` (`RenderType::Metal = 7`,
`Metal_OIT = 8`), `core/hw/pvr/Renderer_if.cpp`, and
`core/wsi/switcher.cpp`.

The shader path is GLSL → glslang → SPIR-V → SPIRV-Cross → MSL, so the
fragment-shader generator stays in lockstep with the Vulkan backend.

For a full architecture walkthrough — file-by-file roles, the shader
pipeline, the stencil scheme, and the verified/known-issue list — read
**[`METAL.md`](METAL.md)**.

## Build (macOS, Apple Silicon)

```sh
git submodule update --init --recursive

cmake -B build-metal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DUSE_METAL=ON -DUSE_VULKAN=OFF \
  -DUSE_BREAKPAD=OFF -DUSE_DISCORD=OFF -DUSE_LUA=OFF \
  -DZLIB_LIBRARY=$(xcrun --show-sdk-path)/usr/lib/libz.tbd
cmake --build build-metal --target flycast -j8
```

## Run

Select the Metal renderer via `pvr.rend` in `emu.cfg`
(`7` = Metal, `8` = Metal-OIT):

```sh
sed -i '' -E 's/^pvr\.rend = .*/pvr.rend = 7/' \
  "$HOME/Library/Application Support/Flycast/emu.cfg"

open build-metal/Flycast.app
```

You'll need a Dreamcast BIOS and game images, same as upstream Flycast —
none of those are included here. See the
[upstream Flycast documentation](https://github.com/flyinghead/flycast)
for emulator setup, controllers, and game configuration.

## Attribution & license

Flycast is licensed under the **GNU General Public License v2.0**
(see [`LICENSE`](LICENSE)), and this fork is too. The Metal backend is a
derivative work of Flycast and inherits the same license.

- Upstream project: **[flyinghead/flycast](https://github.com/flyinghead/flycast)**
- Flycast itself derives from reicast and nullDC.
- The GLSL fragment-shader generator mirrors Flycast's Vulkan backend so
  the two renderers stay visually consistent.

All credit for the emulator core belongs to the Flycast authors and
contributors; this fork only adds the Metal rendering backend.

> **Note:** the cross-renderer comparison / golden-frame test harness
> used during development (referenced in some `METAL.md` examples under
> `tools/`) is not included in this public repo.
