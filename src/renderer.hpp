#pragma once

#include "game.hpp"
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>

namespace apex {

class MetalRenderer {
public:
    MetalRenderer(id<MTLDevice> device, MTKView* view);
    ~MetalRenderer() = default;

    void uploadTrack(const TrackData& track);
    void render(id<MTLCommandBuffer> cmdBuf,
                MTLRenderPassDescriptor* mainPassDesc,
                const GameEngine& game,
                float width,
                float height);

private:
    struct GpuMesh {
        id<MTLBuffer> vertexBuffer = nil;
        id<MTLBuffer> indexBuffer = nil;
        uint32_t indexCount = 0;
        TextureKind texture = TextureKind::Solid;
        MaterialKind material = MaterialKind::Matte;
        bool receivesShadow = true;
        bool castsShadow = true;
        float uScale = 1.0f;
        float vScale = 1.0f;
        float roughness = 0.8f;
        float metallic = 0.0f;
        float clearcoat = 0.0f;
        float emissive = 0.0f;
        Vec3 boundsMin = {0.0f, 0.0f, 0.0f};
        Vec3 boundsMax = {0.0f, 0.0f, 0.0f};
        bool hasBounds = false;
    };

    struct Frustum {
        Vec4 planes[6];
        bool intersectsAABB(const Vec3& bmin, const Vec3& bmax) const;
    };
    static Frustum extractFrustum(const Mat4& vp);

    void createPipelines(MTKView* view);
    void createTexturesFallback();
    void ensureReflectionTargets(uint32_t width, uint32_t height);
    void resetOcclusionState();
    GpuMesh uploadMesh(const MeshData& mesh);
    id<MTLTexture> uploadCpuTexture(const CpuTexture& tex);
    void drawMesh(id<MTLRenderCommandEncoder> enc, const GpuMesh& mesh, const ObjectUniforms& obj);
    void drawMeshShadow(id<MTLRenderCommandEncoder> enc, const GpuMesh& mesh, const ObjectUniforms& obj);
    void drawTrackOccluders(id<MTLRenderCommandEncoder> enc, const Frustum* frustum);
    void drawDynamicActors(id<MTLRenderCommandEncoder> enc,
                           const GameEngine& game,
                           const TrackData& track,
                           const TrackThemeInfo& th,
                           const bool* carVisible,
                           const bool* podVisible);
    void drawSceneOpaque(id<MTLRenderCommandEncoder> enc,
                         const GameEngine& game,
                         const TrackData& track,
                         const TrackThemeInfo& th,
                         const Frustum* frustum);

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> cmdQueue_ = nil;

    // Pipelines
    id<MTLRenderPipelineState> skyPipeline_ = nil;
    id<MTLRenderPipelineState> shadowPipeline_ = nil;
    id<MTLRenderPipelineState> reflSkyPipeline_ = nil;
    id<MTLRenderPipelineState> reflScenePipeline_ = nil;
    id<MTLRenderPipelineState> scenePipeline_ = nil;
    id<MTLRenderPipelineState> sceneAlphaPipeline_ = nil;
    id<MTLRenderPipelineState> particleAlphaPipeline_ = nil;
    id<MTLRenderPipelineState> particleAddPipeline_ = nil;
    id<MTLRenderPipelineState> skidPipeline_ = nil;
    id<MTLRenderPipelineState> vignettePipeline_ = nil;
    id<MTLRenderPipelineState> occlusionPipeline_ = nil;

    // Depth stencil states
    id<MTLDepthStencilState> depthOff_ = nil;
    id<MTLDepthStencilState> depthWrite_ = nil;
    id<MTLDepthStencilState> depthReadOnly_ = nil;

    // Samplers
    id<MTLSamplerState> texSampler_ = nil;
    id<MTLSamplerState> shadowSampler_ = nil;
    id<MTLSamplerState> reflSampler_ = nil;
    id<MTLSamplerState> shadowDepthSampler_ = nil;

    // 2-cascade shadow map (MTLTextureType2DArray, 2048x2048 x 2 slices)
    static constexpr uint32_t kShadowMapSize = 2048;
    static constexpr uint32_t kShadowCascades = 2;
    id<MTLTexture> shadowMap_ = nil;

    // Half-resolution linear HDR planar reflection targets
    id<MTLTexture> reflectionTex_ = nil;
    id<MTLTexture> reflectionDepthTex_ = nil;
    id<MTLTexture> fallbackReflTex_ = nil;
    uint32_t reflWidth_ = 0;
    uint32_t reflHeight_ = 0;

    // Track & car GPU assets
    std::vector<GpuMesh> trackMeshes_;
    std::array<id<MTLTexture>, static_cast<size_t>(TextureKind::Count)> trackTextures_;
    GpuMesh lightPodMesh_;

    struct CarGpuMeshes {
        GpuMesh body, accent, darkTrim, glass, headlights, brakeLights, wheelTire, wheelRim, flame;
    } carMeshes_;

    // Dynamic particle & skid mark buffers (triple-buffered for zero CPU/GPU contention)
    static constexpr int kFramesInFlight = 3;
    id<MTLBuffer> particleAlphaBuf_[kFramesInFlight] = {nil, nil, nil};
    id<MTLBuffer> particleAddBuf_[kFramesInFlight] = {nil, nil, nil};
    id<MTLBuffer> skidBuf_[kFramesInFlight] = {nil, nil, nil};
    int frameSlot_ = 0;

    // Triple-buffered GPU hardware occlusion visibility buffers (zero CPU stall!)
    static constexpr uint32_t kCarQueryBase = 0;
    static constexpr uint32_t kPodQueryBase = kNumCars;
    static constexpr uint32_t kNumPodQueries = 5;
    static constexpr uint32_t kMaxOcclusionQueries = kNumCars + kNumPodQueries;
    id<MTLBuffer> visibilityBuf_[kFramesInFlight] = {nil, nil, nil};
    bool queryValid_[kFramesInFlight] = {false, false, false};
    bool lastCarVisible_[kNumCars] = {true, true, true, true};
    bool lastPodVisible_[kNumPodQueries] = {true, true, true, true, true};
    Vec3 prevCamPos_ = {0.0f, 0.0f, 0.0f};
    bool hasPrevCamPos_ = false;
    int occlusionWarmupFrames_ = 2;

    float boostVignetteSmooth_ = 0.0f;
};

} // namespace apex
