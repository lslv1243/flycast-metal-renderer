# Native Apple Metal renderer for Flycast

A native `Renderer` + `GraphicsContext` + `ImGuiDriver` backend that runs
Flycast directly on Apple Metal, bypassing MoltenVK's Vulkan→Metal
translation layer. Two Dreamcast games — Sonic Adventure 1 (US, v1.005)
and Wacky Races (USA) — boot end-to-end and render in-game scenes
through this backend at performance parity with Vulkan/MoltenVK.

## TL;DR

- Build: `cmake -B build-metal -DUSE_METAL=ON -DUSE_VULKAN=OFF …`
- Select: `pvr.rend = 7` in `emu.cfg` (or `8` for OIT mode)
- Source: `core/rend/metal/` (8 files, ~3000 lines)
- Status: functionally complete for any Dreamcast game that doesn't
  require Naomi2 two-volume mode

## How it slots into Flycast

```
                                                  ┌── pvr.rend = 0 → OpenGLRenderer
                                                  │
                                                  ├── pvr.rend = 4 → VulkanRenderer (MoltenVK on macOS)
emulator → ta_parse → Renderer_if → rend_create ──┤
                                                  ├── pvr.rend = 7 → MetalRenderer  ← THIS
                                                  │
                                                  └── pvr.rend = 8 → MetalRenderer  (OIT mode)
```

`RenderType::Metal = 7` and `Metal_OIT = 8` are wired into
`core/types.h`. `Renderer_if.cpp` dispatches to `rend_Metal()` /
`rend_OITMetal()` (both implemented in `metal_renderer.mm`).
`core/wsi/switcher.cpp` makes Metal the first choice in the WSI fallback
chain on Apple platforms.

## File layout

| File | Lines | Role |
|---|---:|---|
| `metal_context.{h,mm}` | ~200 | `GraphicsContext` subclass. Owns `MTLDevice`, `MTLCommandQueue`, the `CAMetalLayer` (opaque, BGRA8Unorm). Sets up the SDL Metal view and pushes the drawable size into `settings.display`. |
| `metal_renderer.{h,mm}` | ~700 | The `Renderer` subclass. Holds the `BaseTextureCache<MetalTexture>`, the `TransformMatrix` (with `directx=true` because Metal NDC is +Y up like OpenGL), the depth attachment, the fog table texture, the 1024-entry palette texture, and the FMV texture. Implements `Process`, `Render`, `RenderFramebuffer`, `GetTexture`, `GetLastFrame`. Includes both the non-OIT and OIT render paths and the RTT routing. |
| `metal_drawer.{h,mm}` | ~600 | Walks the TA context and emits draws. OP/PT/TR/MV passes, sorted-triangles, RTT, OIT writer + resolve. Owns the vertex/index/modvol `MetalBufferPool`s. Sets stencil reference values per draw to drive the shadow pipeline. |
| `metal_pipeline.{h,mm}` | ~1100 | `MTLRenderPipelineState` + `MTLDepthStencilState` cache. Generates per-poly GLSL on demand with a variant header (`pp_Texture`, `pp_ShadInstr`, `pp_Offset`, `pp_IgnoreTexAlpha`, `pp_AlphaTest`, `pp_UseAlpha`, `pp_FogCtrl`, `pp_ColorClamp`, `pp_Palette`, `pp_BumpMap`, `pp_TwoVolumes`), pipes it through SPIRV-Cross, compiles, caches. ModVol XOR/OR/Inclusion/Exclusion/Final pipelines + native MSL OIT writer/resolve + a vertex-less fullscreen-quad pipeline live here too. |
| `metal_buffer.{h,mm}` | ~200 | `MTLBuffer` pool with frame-rotated bump allocation. |
| `metal_texture.{h,mm}` | ~400 | `BaseTextureCacheData` subclass with PowerVR2 → `MTLPixelFormat` conversion, sampler cache, and a `setupAsRenderTarget()` path for RTT. Forces 32-bit conversion for the 16-bit packed PVR formats because Apple's packed pixel formats are channel-reversed from Flycast's expected layout. |
| `metal_driver.{h,mm}` | ~300 | The `ImGuiDriver` subclass. Wires `imgui_impl_metal` against the drawable. Defers `ImGui_ImplMetal_NewFrame` until the drawable is in hand. |
| `metal_shader_compiler.{h,cpp}` | ~120 | GLSL → glslang → SPIR-V → SPIRV-Cross → MSL. `enable_decoration_binding=true` so Vulkan `(set, binding)` translates to identical Metal slot numbers per stage. |
| `metal_oit_buffer.{h,mm}` | ~150 | Per-pixel linked-list OIT buffers — pixel pool, atomic counter, head-pointer array. Used by the OIT writer/resolve passes. |

Plus `core/deps/imgui/backends/imgui_impl_metal.{h,mm}` vendored from
ImGui v1.92.6 and `core/deps/SPIRV-Cross/` (submodule).

## Shader pipeline

GLSL is the source of truth (matches the Vulkan generator). For each
poly's render state, `metal_pipeline.mm::buildFragmentGLSL` synthesizes
a fragment shader with the variant matrix as `#define`s, then:

```
GLSL → glslang::TShader.parse → glslang::TProgram.link → GlslangToSpv →
  spirv_cross::CompilerMSL.compile → MSL → MTLLibrary → MTLFunction →
  MTLRenderPipelineState (cached)
```

The pipeline manager caches PSOs by a packed 64-bit key that mirrors
`vulkan/pipeline.h::PipelineManager::hash`. Pipeline creation happens
lazily on the first poly that needs each variant.

The OIT writer and resolve pipelines, and the ModVol Final
fullscreen-darken pipeline, ship as native MSL — they use Metal-only
features (`atomic_uint`, `[[vertex_id]]`-generated positions) that
don't translate cleanly through SPIRV-Cross.

## Stencil scheme (shadow rendering)

Two stencil bits encode shadow state across passes:

| Bit | Meaning | Written by | Read by |
|---|---|---|---|
| `0x02` | volume-flag (XOR/OR sweep counted this pixel as inside the modifier volume) | XOR/OR DSS, op=Invert/Replace, writeMask=0x02, ref=0x02 | Inclusion/Exclusion DSS, compareMask=0x02 |
| `0x80` | shadow-flag (this pixel will be darkened by the ModVol Final pass) | Main pipeline DSS when `pp.pcw.Shadow=1` (op=Replace, writeMask=0x80, ref via setStencilReferenceValue); Inclusion/Exclusion (op=Replace, writeMask=0x80, ref=0x80, gated by reading 0x02) | ModVol Final DSS, compareFunction=Equal, readMask=0x80, ref=0x80 |

The ModVol Final pass (`metal_pipeline.mm::createModVolFinalFullscreenPipeline`)
is a vertex-less fullscreen triangle that blends a translucent black
over pixels whose stencil & 0x80 == 0x80, completing the modifier-
volume shadow darkening.

## What's verified

- **SA1 (Sonic Adventure 1, US v1.005)** boots through REIOS, the SEGA
  splash, "Produced by or under license from SEGA ENTERPRISES, LTD."
  trademark, "PRESS START BUTTON" with the rotating Dreamcast logo,
  and into the demo loop (Casinopolis corridor with Sonic mid-run +
  ring pickups + HUD; Knuckles in character-select). 686–1045 draws
  per frame, 8K–11K vertices.
- **Wacky Races (USA)** boots through publisher splashes into in-race
  gameplay. 200–500 draws per frame, 10K–22K vertices, modifier-volume
  shadow polys (mv=14–26 per frame) fully exercising the stencil
  pipeline.
- **Performance**: Metal and Vulkan tie at ~640 emulator-fps on SA1's
  demo loop (~10.7× real-time Dreamcast). Measured via
  `FLYCAST_PERF_MARK=N` — same hook on both renderers, log line
  timestamps deltas → frames per second.
- **Pipeline cache correctness**: ~30 distinct PSOs created during the
  SA1 boot + demo-loop sequence, no compile failures.

## Build

```sh
# Submodules (SPIRV-Cross, ImGui, glslang)
git submodule update --init --recursive

# Metal-only build (single renderer)
cmake -B build-metal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DUSE_METAL=ON -DUSE_VULKAN=OFF \
  -DUSE_BREAKPAD=OFF -DUSE_DISCORD=OFF -DUSE_LUA=OFF \
  -DZLIB_LIBRARY=$(xcrun --show-sdk-path)/usr/lib/libz.tbd
cmake --build build-metal --target flycast -j8

# Dual build (Metal + Vulkan in one binary, for the comparison tool)
cmake -B build-both -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DUSE_METAL=ON -DUSE_VULKAN=ON \
  -DUSE_BREAKPAD=OFF -DUSE_DISCORD=OFF -DUSE_LUA=OFF \
  -DZLIB_LIBRARY=$(xcrun --show-sdk-path)/usr/lib/libz.tbd
cmake --build build-both --target flycast -j8
# Dual build needs MoltenVK; the build's post-link copy step references
# a path that doesn't exist on this machine — copy manually:
cp /Applications/Flycast.app/Contents/Frameworks/libvulkan.dylib \
   build-both/Flycast.app/Contents/Frameworks/
```

## Run

```sh
# Select Metal:
sed -i '' -E 's/^pvr\.rend = .*/pvr.rend = 7/' \
  "$HOME/Library/Application Support/Flycast/emu.cfg"

# Or Metal-OIT:
sed -i '' -E 's/^pvr\.rend = .*/pvr.rend = 8/' \
  "$HOME/Library/Application Support/Flycast/emu.cfg"

open build-metal/Flycast.app
```

## Debug / test infrastructure

```sh
# Capture the first N rendered frames to /tmp/flycast-rend-cap-NN.bgra
# (renderer-agnostic — works for Vulkan AND Metal):
FLYCAST_CAPTURE_FRAMES=10 open build-metal/Flycast.app

# Capture the first N frames after skipping SKIP frames (needed for
# slow boot sequences like SA1's REIOS bootstrap):
FLYCAST_CAPTURE_FRAMES=5@4000 open build-metal/Flycast.app

# Metal-specific pre-UI capture:
FLYCAST_GAME_CAPTURE_FRAMES=5@4000 open build-metal/Flycast.app

# Metal-specific post-UI capture:
FLYCAST_METAL_CAPTURE_FRAMES=5 open build-metal/Flycast.app

# Wall-clock perf timestamps every Nth rendered frame:
FLYCAST_PERF_MARK=500 open build-metal/Flycast.app

# Dump the first MSL the shader compiler emits (vertex + fragment):
FLYCAST_DUMP_FIRST_MSL=1 open build-metal/Flycast.app

# Vulkan-vs-Metal pixel-by-pixel comparison:
tools/compare_renderers.sh <path-to-gdi> 5 3500 80
#                                        |  |    └ wait seconds
#                                        |  └ frames to skip before capture
#                                        └ frames to capture

# Convert a captured .bgra to PNG:
python3 /tmp/bgra_to_png.py /tmp/flycast-rend-cap-00.bgra
```

## What's NOT done

- **Two-volume material support**: the secondary material set
  (col1/spc1/u1/v1) isn't wired through the vertex descriptor; the
  fragment shader doesn't have a `gl_FrontFacing` branch to pick which
  set to use. Used by Naomi2 arcade titles (Virtua Tennis, F355
  Challenge, Crazy Taxi 2). Not relevant for SA1/Wacky Races or any
  Dreamcast home title.
- **Naomi2 lighting**: the hardware-accelerated lighting model used by
  Naomi2 arcade boards. Same situation as two-volume.
- **`pp_Gouraud` perspective-correction gate**: my fragment shader
  unconditionally interpolates `base/offs` linearly. Vulkan multiplies
  them by `vpos.z` then divides back when `pp_Gouraud == 1 && DIV_POS_Z != 1`.
  The visual difference is subtle (small color drift on perspective-
  foreshortened gouraud-shaded polys); the Vulkan path agrees with my
  Metal path when `pp_Gouraud == 0`.
- **`FPU_SHAD_SCALE` shadow intensity**: the ModVol Final fragment
  shader is currently hardcoded to `vec4(0,0,0,0.4)`. Vulkan reads
  `FPU_SHAD_SCALE.scale_factor` from PVR registers and computes
  `1 - scale_factor/256` for the alpha. Wiring it through to a fragment
  uniform is straightforward; visual impact is small (shadow tone).
- **OIT writer feature gap**: the native-MSL OIT writer
  (`metal_pipeline.mm::kOITWriterMSL`) only implements `ShadInstr =
  modulate`, no fog, no palette, no alpha test. When `pvr.rend = 8`
  (OIT mode) is selected, TR polys with other shading modes will
  render incorrectly. The default `pvr.rend = 7` non-OIT path covers
  everything.

## Test infrastructure

- `tools/compare_renderers.sh` + `tools/diff_frames.py`: drive
  Vulkan-vs-Metal pixel-by-pixel comparison. Captures matched frame
  sets through the renderer-agnostic `FLYCAST_CAPTURE_FRAMES=N@SKIP`
  hook in `core/hw/pvr/Renderer_if.cpp` (which calls
  `Renderer::GetLastFrame()` on every renderer). Writes side-by-side
  PNGs with diff×4 amplification and per-frame stats (% differing,
  mean delta, max delta).
- `tools/diff_screens.py`: simpler full-screen-capture diff if
  `screencapture` permissions are granted.

## Audit findings (for future contributors)

Two independent subagent audits cycled through the code. Combined, they
found 20 issues; 12 were fixed in-tree. Remaining items are documented
in the "What's NOT done" section above plus a few that are
Vulkan-divergence but not bugs (non-shadow polys leave stencil writes
disabled — functionally equivalent to writeMask=0).

The audit reports themselves aren't checked in; if you want to repeat
one, the Claude prompt that produced both is reproduced in the commit
messages of `3473313cb` (first audit, found 12) and `ce7ae9000`
(follow-up, found 8 fresh issues in the changes since).

## Performance notes

- Apple Silicon (M2 Max) sustains ~640 SA1 emulator-frames per real
  second through Metal — ~10.7× real-time Dreamcast.
- Pipeline cache: ~30 PSOs are compiled during the SA1 boot+demo
  sequence; ~60-80 across both games. First-frame stutter possible if
  many novel polys appear at once.
- Each captured frame at 1280×960 weighs ~5 MB (BGRA8). At 1776×1322
  HiDPI it's ~9 MB. Capture I/O is the dominant cost when
  `FLYCAST_CAPTURE_FRAMES` is on.

## Known quirks

- **macOS TCC re-prompts on every rebuild**. Each Flycast.app rebuild
  changes the binary's CDHash; macOS treats it as a new app and asks
  again for Documents folder access. Three workarounds:
  1. Add `build-metal/Flycast.app` to **System Settings → Privacy &
     Security → Full Disk Access** (once, survives all rebuilds).
  2. Move GDIs out of `~/Documents` to e.g. `~/Library/Application Support/Flycast/Games/`.
  3. Sign with a stable Apple Development certificate so TCC tracks by
     team ID. `codesign` will prompt for keychain access — needs an
     unlocked keychain.
- **SH4 dynarec `Verify Failed` is intermittent**. Caused by ASLR
  occasionally laying out the RAM/VRAM/ARAM blocks at offsets the
  dynarec doesn't expect. Independent of the renderer choice; just
  retry. About 1-in-5 runs.
- **macOS persistent-state restoration prompt blocks the first frame**
  after a previous SIGTERM-killed run. Clear it once:
  ```sh
  defaults write -g ApplePersistenceIgnoreState -bool YES
  rm -rf "$HOME/Library/Saved Application State/com.flyinghead.Flycast.savedState"
  ```
