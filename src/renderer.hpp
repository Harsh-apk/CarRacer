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
    };

    void createPipelines(MTKView* view);
    void createTexturesFallback();
    void ensureReflectionTargets(uint32_t width, uint32_t height);
    GpuMesh uploadMesh(const MeshData& mesh);
    id<MTLTexture> uploadCpuTexture(const CpuTexture& tex);
    void drawMesh(id<MTLRenderCommandEncoder> enc, const GpuMesh& mesh, const ObjectUniforms& obj);
    void drawMeshShadow(id<MTLRenderCommandEncoder> enc, const GpuMesh& mesh, const ObjectUniforms& obj);
    void drawSceneOpaque(id<MTLRenderCommandEncoder> enc,
                         const GameEngine& game,
                         const TrackData& track,
                         const TrackThemeInfo& th);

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

    float boostVignetteSmooth_ = 0.0f;
};

} // namespace apex
