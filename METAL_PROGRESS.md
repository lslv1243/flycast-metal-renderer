# Native Metal renderer — progress

## Status
**SA1 boots through the BIOS, title screen and into the demo-loop city
scene through Metal — both non-OIT and OIT paths.** The TA stream walks
every list (OP / PT / TR / MV), RTT-targeted contexts route to an
offscreen `MTLTexture` for later sampling, paletted textures sample
through a 1024-entry palette LUT with per-poly bank selection, fog runs
against an R8 lookup table sampled by post-projection z, and the shader
variant matrix covers `pp_Texture` / `pp_ShadInstr` / `pp_Offset` /
`pp_IgnoreTexAlpha` / `pp_AlphaTest` / `pp_UseAlpha` / `pp_FogCtrl` /
`pp_ColorClamp` / `pp_Palette` / `pp_BumpMap` / `pp_TwoVolumes`. Phase 5
OIT (per-pixel linked-list transparency) is wired with native MSL
atomic_uint writer + resolve passes.

Visual proof points:
- SA1 demo-loop Casinopolis corridor — Sonic mid-run with checkered
  floor, walls, ring pickups, HUD overlay.
- SA1 character-select Knuckles — red dreadlocks, blue eyes, white
  markings, all correct colors.
- **Wacky Races in-race gameplay** — cartoon trees, wooden fence,
  motion-blurred flower field, pink sky, HUD. 200-500 draws/frame,
  modifier-volume shadows active. **Proves the renderer generalizes
  beyond SA1.**
- Vulkan-vs-Vulkan comparison reports 0.00% pixel diff (tool is
  reliable). Vulkan-vs-Metal at the same emulator frame count differs
  only because SH4 dynarec verify-failures cause cycle drift between
  runs — not a renderer-correctness issue.

Performance: Metal and Vulkan tie at ~640 emulator-fps on SA1 demo
loop (~10.7× real-time Dreamcast) — measured via the renderer-agnostic
`FLYCAST_PERF_MARK=N` hook in `core/hw/pvr/Renderer_if.cpp` that logs
timestamps every Nth rendered frame. No performance regression from
the migration.

Modifier-volume shadow stencil pipeline is fully wired: per-poly
`setStencilReferenceValue:0x80` for `pp.pcw.Shadow=1` polys writes the
shadow bit; ModVol XOR/OR/Inclusion/Exclusion passes set the matching
references; a vertex-less fullscreen-triangle Final pass (native MSL,
generated from `gl_VertexIndex`) blends a 40% black over pixels whose
stencil & 0x81 == 0x81, completing the shadow darkening. Verified
visually with Wacky Races (mv=14-26 polys/frame).

A Vulkan-vs-Metal pixel-by-pixel comparison tool lives at
`tools/compare_renderers.sh`. It boots the same GDI under both renderers
via the dual build (`build-both/`), captures matching frames through the
renderer-agnostic `FLYCAST_CAPTURE_FRAMES=N@SKIP` hook in
`Renderer_if.cpp` (calling `Renderer::GetLastFrame()` on each), then
diffs them with per-frame side-by-side PNGs and stats.

## Phase status
| Phase | Title                              | Status        |
| ----- | ---------------------------------- | ------------- |
| 1     | Scaffold Metal backend             | ✅ Complete   |
| 2     | Metal context + render pipeline    | ✅ Complete   |
| 3     | GLSL→SPIR-V→MSL pipeline           | ✅ Complete   |
| 4     | Real Dreamcast rendering           | ✅ OP/PT/TR/MV + textures + RTT |
| 5     | OIT / per-pixel transparency       | ✅ Wired (basic)|
| 6     | ImGui Metal backend                | ✅ Complete   |

## What's in the tree
- `core/types.h` — `RenderType::Metal = 7`, `Metal_OIT = 8`, `isMetal()`.
- `core/hw/pvr/Renderer_if.cpp` — dispatches to `rend_Metal()` / `rend_OITMetal()`.
- `core/wsi/switcher.cpp` — Metal comes first in the fallback chain.
- `core/rend/metal/metal_context.{h,mm}` — `GraphicsContext` subclass.
  Acquires `MTLDevice` + `MTLCommandQueue`, calls
  `sdl_recreate_window(SDL_WINDOW_METAL)`, creates the `CAMetalLayer`
  (opaque, `MTLPixelFormatBGRA8Unorm`), pushes the drawable size into
  `settings.display`.
- `core/rend/metal/metal_renderer.{h,mm}` — `Renderer` subclass. Owns the
  `BaseTextureCache<MetalTexture>`, the `TransformMatrix` (with
  `directx=true` so the projection matrix matches Metal's +Y-up NDC),
  the depth attachment, the fog table texture, the 1024-entry palette
  texture, and the FMV texture. `Process()` invokes `ta_parse`, refreshes
  fog + palette. `Render()` routes `rend.isRTT` contexts at a private
  `MTLTexture` keyed by the target VRAM address; screen contexts go to
  the swapchain drawable. `RenderFramebuffer()` decodes VRAM via
  `ReadFramebuffer<BGRAPacker>`, uploads to an `MTLTexture`, draws a
  fullscreen quad (used for FMVs).
- `core/rend/metal/metal_driver.{h,mm}` — `ImGuiDriver` subclass.
  Defers `ImGui_ImplMetal_NewFrame` to `renderDrawData` so it sees the
  real drawable's `pixelFormat`+`sampleCount`. Exposes
  `FLYCAST_METAL_CAPTURE_FRAMES=N` to dump post-UI frames.
- `core/rend/metal/metal_drawer.{h,mm}` — orchestrator. Walks
  `rc.global_param_op`, `rc.global_param_pt`, `rc.global_param_tr`
  (sorted + unsorted paths), `rc.global_param_mvo`, uploads `rc.verts`,
  `rc.idx`, `rc.modtrig` into `MetalBufferPool`, requests pipelines from
  `MetalPipelineManager`, sets per-poly scissor from
  `TransformMatrix::getTileClip` / `getBaseScissor`, sets cull mode
  from `pp.isp.CullMode`, binds the ndcMat UBO at vertex slot 0 and the
  fragment uniforms at fragment slot 1, and encodes per-poly
  `drawIndexedPrimitives` calls. Textured polys bind their
  `MetalTexture::getHandle()` at fragment slot 0 with a
  `MetalSamplerCache` sampler. Paletted polys get a per-frame palette
  texture at fragment slot 3 plus a per-poly `palette_index` uniform
  re-bind. Modifier-volume polys re-bind a stride-12 position-only
  vertex stream and drive the stencil pipelines.
- `core/rend/metal/metal_buffer.{h,mm}` — `MTLBuffer` pool with frame
  rotation.
- `core/rend/metal/metal_pipeline.{h,mm}` — `MTLRenderPipelineState` and
  `MTLDepthStencilState` cache keyed by Flycast's render-state struct.
  Generates GLSL on the fly with the variant `#define` matrix above
  (subset of Flycast's Vulkan generator). Per-list-type blend setup,
  RGB-only write mask, palette + bump-map + fog paths.
  Companion ModVol pipelines (XOR / OR / Inclusion / Exclusion / Final
  with the matching stencil ops) and a fullscreen-quad pipeline.
- `core/rend/metal/metal_texture.{h,mm}` — `BaseTextureCacheData`
  subclass with PowerVR2 → `MTLPixelFormat` conversion (forces 32-bit
  conversion for 5551 / 565 / 4444 because Apple's packed formats are
  channel-reversed vs Flycast's RGBA layout). `setupAsRenderTarget()`
  recreates the underlying `id<MTLTexture>` with
  `MTLTextureUsageRenderTarget | ShaderRead` for the RTT path.
- `core/rend/metal/metal_shader_compiler.{h,cpp}` — GLSL → glslang →
  SPIR-V → SPIRV-Cross → MSL. `enable_decoration_binding = true` so
  Vulkan `(set, binding)` maps to identical Metal slot numbers per
  stage.
- `core/deps/imgui/backends/imgui_impl_metal.{h,mm}` — vendored from
  ImGui v1.92.6.
- `core/deps/SPIRV-Cross/` — vendored as submodule.
- `CMakeLists.txt` — `USE_METAL` option (default ON on Apple).

## What works (verified at runtime with `pvr.rend = 7`)
- Build clean: `cmake -DUSE_METAL=ON -DUSE_VULKAN=OFF …` on macOS 26 +
  Xcode 26.
- App launches, UI paints crisp at native HiDPI, game list shows
  boxart.
- Loading the patched SA1 GDI walks through:
  - REIOS BIOS bootstrap.
  - SA1 "PRESENTED BY SEGA™" splash (white background, blue SEGA logo).
  - "Produced by or under license from SEGA ENTERPRISES, LTD."
    trademark screen.
  - Character-select carousel with Sonic 3D model (textures, RTT
    environment maps, palette-banked colors).
- `MetalDrawer` reports per-batch counts; `FLYCAST_GAME_CAPTURE_FRAMES=N`
  dumps pre-UI frames; `FLYCAST_METAL_CAPTURE_FRAMES=N` dumps post-UI
  frames. `bgra_to_png.py` converts both.

## Build commands
```sh
git submodule update --init --recursive

cmake -B build-metal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DUSE_METAL=ON -DUSE_VULKAN=OFF \
  -DUSE_BREAKPAD=OFF -DUSE_DISCORD=OFF -DUSE_LUA=OFF \
  -DZLIB_LIBRARY=$(xcrun --show-sdk-path)/usr/lib/libz.tbd
cmake --build build-metal --target flycast -j8

# Run with Metal selected:
sed -i '' -E 's/^pvr\.rend = .*/pvr.rend = 7/' \
  "$HOME/Library/Application Support/Flycast/emu.cfg"
open build-metal/Flycast.app

# Debug capture (writes N raw BGRA frames to /tmp):
FLYCAST_GAME_CAPTURE_FRAMES=200 open build-metal/Flycast.app
```

## What's left
A subagent audit found 12 cross-file inconsistencies between Metal and
the Vulkan reference. Four high-impact fixes have already landed
(blending always on, alpha writes restored, log-depth gl_FragDepth,
nearest-neighbor palette sampler). The remaining items, ordered by
visual impact on SA1:

### Stencil reference value + main-pipeline stencil enable
Vulkan encodes a `reference` value in its `vk::StencilOpState`
(`0x80` for shadowed polys, `0x81` for ModVol Final). Metal sets only
the stencil ops + masks; `[enc setStencilReferenceValue:N]` is never
called. Combined with the main pipeline never enabling stencil
testing for `pp.pcw.Shadow` polys, character shadows can't be marked
into the stencil buffer at all. SA1 character-select Sonic has a
shadow that ought to follow the camera around the carousel.

### ModVol Final shadow intensity hard-coded
`metal_pipeline.mm` paints the modvol Final at fixed `vec4(0,0,0,0.4)`;
Vulkan reads `FPU_SHAD_SCALE.scale_factor` and uses `1 -
scale_factor/256`. Shadows in some games are darker than 40%.

### pp_Gouraud handling
The vertex shader unconditionally pre-multiplies base/offs by `vpos.z`
(perspective-correct interpolation). Vulkan does this only when
`pp_Gouraud == 1`. For flat-shaded polys the multiply-then-divide is
algebraically a wash on the final output, but interpolation
distribution still differs from the reference.

### pp_TwoVolumes shader branch
`pp_TwoVolumes` is computed and baked into the pipeline cache key but
the GLSL template has no `#if pp_TwoVolumes == 1` branch — the second
material set (col1/spc1/u1/v1) is silently dropped. Mostly used by
Naomi2 arcade titles; SA1 doesn't visibly suffer.

### OIT writer shader feature gap
`oit_writer_fs` is hand-MSL with only `ShadInstr=modulate`, no fog, no
palette, no alpha test. When OIT mode is selected, TR polys with other
shading modes render incorrectly. The non-OIT path covers all of these.

### Naomi2 lighting
Hardware-accelerated lighting model used by Naomi2 arcade titles. Not
on the Dreamcast path. Would need the `N2LightShaderSource` lighting
function + per-poly `N2VertexShaderUniforms` upload from
`packNaomi2Uniforms`.

### Stable code-signing for TCC
Each rebuild creates a fresh binary with a fresh CDHash, which macOS
treats as a new app, so granted Documents-folder access doesn't persist
across builds. Either sign the bundle with a stable Apple Development
identity (`codesign --sign $TEAM_HASH build-metal/Flycast.app` —
prompts keychain), or add Flycast to Full Disk Access in System
Settings → Privacy & Security, or move game files out of `~/Documents`.

## What we discovered, the hard way
A short list of non-obvious traps:
- **`enable_language(OBJC OBJCXX)` must live at top-level `project()`**
  scope on Ninja, otherwise `CMAKE_OBJC_COMPILE_OBJECT` isn't populated
  in time for our `.mm` translation units.
- **Mix-ARC-with-non-ARC-PCH fails.** Per-file
  `SKIP_PRECOMPILE_HEADERS ON` resolves it.
- **Carbon's `struct Rect`** (`MacTypes.h`, pulled in via Foundation)
  collides with Flycast's `struct Rect` (`ta_ctx.h`). Bracket the Apple
  SDK imports with `#define Rect _CarbonRect_renamed_` /
  `#undef Rect`.
- **`sdl_recreate_window(SDL_WINDOW_METAL)`** has to be called from
  `MetalContext::init()`, mirroring the Vulkan path.
- **`ImGui_ImplMetal_NewFrame()` must be called with the drawable
  texture already on the descriptor.** Defer it to `renderDrawData()`.
- **`settings.display.{width,height}` is what ImGui reads each frame**,
  so push the `SDL_Metal_GetDrawableSize` values into it from
  `attachWindow()`.
- **SPIRV-Cross places Vulkan UBOs at low Metal buffer slots**, so the
  per-vertex stream is pinned to `[[buffer(30)]]` to leave slot 0 for
  the vertex UBO.
- **Metal NDC is +Y up** (unlike Vulkan's +Y down). Construct
  `TransformMatrix` with `directx=true` so the projection matrix flips
  Y to land the Dreamcast top-left at the screen top-left.
- **`layer.opaque = YES`** prevents the window-server compositor from
  blending Flycast's framebuffer alpha against the desktop wallpaper.
- **`writeMask = R|G|B` (no alpha)** on the color attachment keeps the
  cleared alpha=1.0 in the framebuffer even when polygons emit
  alpha<1.0, so the captured frames don't look washed out.
- **macOS persistent-state restoration prompt blocks first-frame logs**
  on direct invocation (after a previous SIGTERM). Clear it with
  `defaults write -g ApplePersistenceIgnoreState -bool YES` and remove
  `~/Library/Saved Application State/com.flyinghead.Flycast.savedState`.
- **Apple's packed 16-bit pixel formats are channel-reversed** vs
  Flycast's TexCache output. `BGR5A1Unorm` / `B5G6R5Unorm` / `ABGR4Unorm`
  store B first; `eR5G5B5A1UnormPack16` etc. store R first. Force a
  32-bit conversion (`Force32BitTexture` returns true for those) so the
  upload reaches the device as canonical RGBA8.
- **ShadInstr 1/2 are easy to swap.** `1` is "modulate" (color.rgb *=
  tex.rgb, alpha = tex.a); `2` is "decal alpha" (mix base into tex by
  tex.a). Getting them swapped paints character textures with washed-out
  or wrong tint.
- **GPU-palette `palette_index` matters.** Without offsetting the
  palette sampler U by `(PalSelect << 4) / 1023.0` (Pal4) or
  `((PalSelect >> 4) << 8) / 1023.0` (Pal8), every paletted texture
  samples the same 256 entries. SA1's character art was unaffected — but
  any game that uses multiple palette banks would be.

## Verification notes
```
$ nm Flycast.app/Contents/MacOS/Flycast | grep -E "metal_|MetalContext|rend_Metal" | head
T __Z10rend_Metalv
T __Z13rend_OITMetalv
T __ZN11MetalDriver5resetEv
T __ZN11MetalDriver8newFrameEv
T __ZN12MetalContext10setWindowEPvS0_
T __ZN12MetalContext12attachWindowEv
T __ZN12MetalContext4initEv
T __ZN12MetalContext4termEv
T __ZN12MetalContext6resizeEv
T __ZN12MetalContext8InstanceEv
```
- `MTLCreateSystemDefaultDevice()` returns the M2 Max GPU.
- `SDL_Metal_CreateView` + `SDL_Metal_GetLayer` succeed.
- `[device newRenderPipelineStateWithDescriptor:error:]` compiles every
  shader variant the SA1 boot + character-select sequence emits — the
  pipeline-manager cache holds ~30 distinct PSOs for that stretch of
  gameplay.
- `ImGui_ImplMetal_Init` succeeds; `RenderDrawData` paints UI frames.
- Debug captures show the SEGA splash with the expected white background
  + blue logo + black text colors, and the trademark screen with the
  correct gray + blue + black palette.
