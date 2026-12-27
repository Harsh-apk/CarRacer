#include "renderer.hpp"
#include "car_mesh.hpp"
#include <cmath>
#include <cstring>
#include <vector>

namespace apex {

namespace {

MeshData makeLightPodMesh() {
    MeshData m;
    m.texture = TextureKind::Solid;
    m.material = MaterialKind::Emissive;
    m.castsShadow = false;
    m.receivesShadow = false;
    m.emissive = 2.6f;

    float r = 0.36f;
    // Simple glowing octahedron/sphere-like lamp facing camera
    Vec3 pts[6] = {{r, 0, 0}, {-r, 0, 0}, {0, r, 0}, {0, -r, 0}, {0, 0, r}, {0, 0, -r}};
    int tris[8][3] = {
        {0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4},
        {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}
    };
    for (int t = 0; t < 8; ++t) {
        Vec3 a = pts[tris[t][0]], b = pts[tris[t][1]], d = pts[tris[t][2]];
        Vec3 n = normalize(cross(b - a, d - a));
        uint32_t base = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back({a.x, a.y, a.z, n.x, n.y, n.z, 0.5f, 0.5f, 1, 1, 1, 1});
        m.vertices.push_back({b.x, b.y, b.z, n.x, n.y, n.z, 0.5f, 0.5f, 1, 1, 1, 1});
        m.vertices.push_back({d.x, d.y, d.z, n.x, n.y, n.z, 0.5f, 0.5f, 1, 1, 1, 1});
        m.indices.push_back(base);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 2);
    }
    return m;
}

inline void appendBillboardQuad(std::vector<ParticleVertex>& out,
                                const Particle& p,
                                const Vec3& camRight,
                                const Vec3& camUp,
                                float alpha) {
    float hs = p.size * 0.5f;
    Vec3 r = camRight * hs;
    Vec3 u = camUp * hs;
    Vec3 p0 = p.pos - r - u;
    Vec3 p1 = p.pos + r - u;
    Vec3 p2 = p.pos + r + u;
    Vec3 p3 = p.pos - r + u;

    auto v = [&](const Vec3& pos, float uvx, float uvy) -> ParticleVertex {
        return {pos.x, pos.y, pos.z, uvx, uvy, p.color.x, p.color.y, p.color.z, alpha, 0, 0, 0};
    };
    out.push_back(v(p0, 0, 0));
    out.push_back(v(p1, 1, 0));
    out.push_back(v(p2, 1, 1));
    out.push_back(v(p0, 0, 0));
    out.push_back(v(p2, 1, 1));
    out.push_back(v(p3, 0, 1));
}

} // namespace

MetalRenderer::MetalRenderer(id<MTLDevice> device, MTKView* view)
    : device_(device) {
    cmdQueue_ = [device_ newCommandQueue];
    createPipelines(view);
    createTexturesFallback();

    // Upload GT car mesh set
    CarMeshSet cms = buildCarMeshSet();
    carMeshes_.body = uploadMesh(cms.body);
    carMeshes_.accent = uploadMesh(cms.accent);
    carMeshes_.darkTrim = uploadMesh(cms.darkTrim);
    carMeshes_.glass = uploadMesh(cms.glass);
    carMeshes_.headlights = uploadMesh(cms.headlights);
    carMeshes_.brakeLights = uploadMesh(cms.brakeLights);
    carMeshes_.wheelTire = uploadMesh(cms.wheelTire);
    carMeshes_.wheelRim = uploadMesh(cms.wheelRim);
    carMeshes_.flame = uploadMesh(cms.flame);

    lightPodMesh_ = uploadMesh(makeLightPodMesh());

    // Pre-allocate triple-buffered dynamic particle, skid & GPU occlusion visibility buffers
    const size_t maxVerts = 700 * 6;
    for (int i = 0; i < kFramesInFlight; ++i) {
        particleAlphaBuf_[i] = [device_ newBufferWithLength:maxVerts * sizeof(ParticleVertex)
                                                    options:MTLResourceStorageModeShared];
        particleAddBuf_[i]   = [device_ newBufferWithLength:maxVerts * sizeof(ParticleVertex)
                                                    options:MTLResourceStorageModeShared];
        skidBuf_[i]          = [device_ newBufferWithLength:650 * 6 * sizeof(ParticleVertex)
                                                    options:MTLResourceStorageModeShared];
        visibilityBuf_[i]    = [device_ newBufferWithLength:kMaxOcclusionQueries * sizeof(uint64_t)
                                                    options:MTLResourceStorageModeShared];
        uint64_t* vis = static_cast<uint64_t*>(visibilityBuf_[i].contents);
        for (uint32_t q = 0; q < kMaxOcclusionQueries; ++q) vis[q] = 1;
    }
    resetOcclusionState();
}

void MetalRenderer::createPipelines(MTKView* view) {
    // Load shaders.metal from app bundle Resources (or cwd fallback)
    NSString* shaderPath = [[NSBundle mainBundle] pathForResource:@"shaders" ofType:@"metal"];
    if (!shaderPath) {
        shaderPath = @"shaders/shaders.metal";
    }
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:shaderPath encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        NSLog(@"Failed to load shaders.metal from %@: %@", shaderPath, err);
        abort();
    }

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        NSLog(@"Failed to compile Metal shaders: %@", err);
        abort();
    }

    MTLPixelFormat colorFmt = view.colorPixelFormat;
    MTLPixelFormat depthFmt = view.depthStencilPixelFormat;
    NSUInteger msaa = view.sampleCount;

    // Vertex descriptor for main 3D meshes (48 bytes)
    MTLVertexDescriptor* vDesc = [[MTLVertexDescriptor alloc] init];
    vDesc.attributes[0].format = MTLVertexFormatFloat3;
    vDesc.attributes[0].offset = 0;
    vDesc.attributes[0].bufferIndex = 0;
    vDesc.attributes[1].format = MTLVertexFormatFloat3;
    vDesc.attributes[1].offset = 12;
    vDesc.attributes[1].bufferIndex = 0;
    vDesc.attributes[2].format = MTLVertexFormatFloat2;
    vDesc.attributes[2].offset = 24;
    vDesc.attributes[2].bufferIndex = 0;
    vDesc.attributes[3].format = MTLVertexFormatFloat4;
    vDesc.attributes[3].offset = 32;
    vDesc.attributes[3].bufferIndex = 0;
    vDesc.layouts[0].stride = sizeof(Vertex);

    // Vertex descriptor for particles & skid marks (48 bytes)
    MTLVertexDescriptor* pDesc = [[MTLVertexDescriptor alloc] init];
    pDesc.attributes[0].format = MTLVertexFormatFloat3;
    pDesc.attributes[0].offset = 0;
    pDesc.attributes[0].bufferIndex = 0;
    pDesc.attributes[1].format = MTLVertexFormatFloat2;
    pDesc.attributes[1].offset = 12;
    pDesc.attributes[1].bufferIndex = 0;
    pDesc.attributes[2].format = MTLVertexFormatFloat4;
    pDesc.attributes[2].offset = 20;
    pDesc.attributes[2].bufferIndex = 0;
    pDesc.layouts[0].stride = sizeof(ParticleVertex);

    // 1. Sky pipeline
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"sky_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"sky_fragment"];
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        skyPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
        if (!skyPipeline_) NSLog(@"skyPipeline error: %@", err);
    }

    // 2. Shadow map pipeline (depth-only)
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"shadow_vertex"];
        d.vertexDescriptor = vDesc;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        shadowPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
        if (!shadowPipeline_) NSLog(@"shadowPipeline error: %@", err);
    }

    // 2b. Planar reflection pipelines (single-sampled linear HDR RGBA16Float)
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"sky_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"sky_fragment"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        d.rasterSampleCount = 1;
        reflSkyPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
        if (!reflSkyPipeline_) NSLog(@"reflSkyPipeline error: %@", err);
    }
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"scene_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"scene_fragment"];
        d.vertexDescriptor = vDesc;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        d.rasterSampleCount = 1;
        reflScenePipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
        if (!reflScenePipeline_) NSLog(@"reflScenePipeline error: %@", err);
    }

    // 3. Main opaque scene pipeline
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"scene_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"scene_fragment"];
        d.vertexDescriptor = vDesc;
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        scenePipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
        if (!scenePipeline_) NSLog(@"scenePipeline error: %@", err);
    }

    // 4. Scene alpha-blended (water, flames)
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"scene_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"scene_fragment"];
        d.vertexDescriptor = vDesc;
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        sceneAlphaPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
        if (!sceneAlphaPipeline_) NSLog(@"sceneAlphaPipeline error: %@", err);
    }

    // 5. Particle alpha pipeline (smoke/dust)
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"particle_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"particle_fragment"];
        d.vertexDescriptor = pDesc;
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        particleAlphaPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
    }

    // 6. Particle additive pipeline (sparks/nitro embers)
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"particle_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"particle_fragment"];
        d.vertexDescriptor = pDesc;
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        particleAddPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
    }

    // 7. Skid mark pipeline
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"particle_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"skid_fragment"];
        d.vertexDescriptor = pDesc;
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        skidPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
    }

    // 8. Nitro speed vignette pipeline
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"sky_vertex"];
        d.fragmentFunction = [lib newFunctionWithName:@"vignette_fragment"];
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        vignettePipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
    }

    // 9. GPU hardware occlusion proxy pipeline (vertex-only, color write disabled, depth read-only)
    {
        MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        d.vertexFunction = [lib newFunctionWithName:@"occlusion_vertex"];
        d.colorAttachments[0].pixelFormat = colorFmt;
        d.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        d.depthAttachmentPixelFormat = depthFmt;
        d.rasterSampleCount = msaa;
        occlusionPipeline_ = [device_ newRenderPipelineStateWithDescriptor:d error:&err];
        if (!occlusionPipeline_) NSLog(@"occlusionPipeline error: %@", err);
    }

    // Depth stencil states
    {
        MTLDepthStencilDescriptor* ds = [[MTLDepthStencilDescriptor alloc] init];
        ds.depthCompareFunction = MTLCompareFunctionAlways;
        ds.depthWriteEnabled = NO;
        depthOff_ = [device_ newDepthStencilStateWithDescriptor:ds];

        ds.depthCompareFunction = MTLCompareFunctionLessEqual;
        ds.depthWriteEnabled = YES;
        depthWrite_ = [device_ newDepthStencilStateWithDescriptor:ds];

        ds.depthCompareFunction = MTLCompareFunctionLessEqual;
        ds.depthWriteEnabled = NO;
        depthReadOnly_ = [device_ newDepthStencilStateWithDescriptor:ds];
    }

    // Samplers (anisotropic repeat for crisp distant asphalt!)
    {
        MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
        sd.minFilter = MTLSamplerMinMagFilterLinear;
        sd.magFilter = MTLSamplerMinMagFilterLinear;
        sd.mipFilter = MTLSamplerMipFilterLinear;
        sd.sAddressMode = MTLSamplerAddressModeRepeat;
        sd.tAddressMode = MTLSamplerAddressModeRepeat;
        sd.maxAnisotropy = 8;
        texSampler_ = [device_ newSamplerStateWithDescriptor:sd];

        MTLSamplerDescriptor* sh = [[MTLSamplerDescriptor alloc] init];
        sh.minFilter = MTLSamplerMinMagFilterLinear;
        sh.magFilter = MTLSamplerMinMagFilterLinear;
        sh.sAddressMode = MTLSamplerAddressModeClampToEdge;
        sh.tAddressMode = MTLSamplerAddressModeClampToEdge;
        sh.compareFunction = MTLCompareFunctionLessEqual;
        shadowSampler_ = [device_ newSamplerStateWithDescriptor:sh];

        MTLSamplerDescriptor* shDepth = [[MTLSamplerDescriptor alloc] init];
        shDepth.minFilter = MTLSamplerMinMagFilterNearest;
        shDepth.magFilter = MTLSamplerMinMagFilterNearest;
        shDepth.sAddressMode = MTLSamplerAddressModeClampToEdge;
        shDepth.tAddressMode = MTLSamplerAddressModeClampToEdge;
        shadowDepthSampler_ = [device_ newSamplerStateWithDescriptor:shDepth];

        MTLSamplerDescriptor* rs = [[MTLSamplerDescriptor alloc] init];
        rs.minFilter = MTLSamplerMinMagFilterLinear;
        rs.magFilter = MTLSamplerMinMagFilterLinear;
        rs.sAddressMode = MTLSamplerAddressModeClampToEdge;
        rs.tAddressMode = MTLSamplerAddressModeClampToEdge;
        reflSampler_ = [device_ newSamplerStateWithDescriptor:rs];
    }

    // 2-Cascade 2048x2048 Shadow Map texture array (slice 0 = near, slice 1 = far)
    {
        MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
        td.textureType = MTLTextureType2DArray;
        td.pixelFormat = MTLPixelFormatDepth32Float;
        td.width = kShadowMapSize;
        td.height = kShadowMapSize;
        td.arrayLength = kShadowCascades;
        td.mipmapLevelCount = 1;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        shadowMap_ = [device_ newTextureWithDescriptor:td];
    }
}

void MetalRenderer::createTexturesFallback() {
    CpuTexture solid{4, 4, std::vector<uint8_t>(4 * 4 * 4, 255)};
    id<MTLTexture> fallback = uploadCpuTexture(solid);
    trackTextures_.fill(fallback);

    MTLTextureDescriptor* rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                  width:1
                                                                                 height:1
                                                                              mipmapped:NO];
    rd.usage = MTLTextureUsageShaderRead;
    rd.storageMode = MTLStorageModeShared;
    fallbackReflTex_ = [device_ newTextureWithDescriptor:rd];
    uint16_t zeroPixel[4] = {0, 0, 0, 0};
    [fallbackReflTex_ replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                        mipmapLevel:0
                          withBytes:zeroPixel
                        bytesPerRow:sizeof(zeroPixel)];
}

void MetalRenderer::ensureReflectionTargets(uint32_t width, uint32_t height) {
    uint32_t rw = std::max(64u, width / 2u);
    uint32_t rh = std::max(64u, height / 2u);
    if (reflectionTex_ && reflectionDepthTex_ && reflWidth_ == rw && reflHeight_ == rh) {
        return;
    }
    reflWidth_ = rw;
    reflHeight_ = rh;

    MTLTextureDescriptor* cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                  width:rw
                                                                                 height:rh
                                                                              mipmapped:NO];
    cd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    cd.storageMode = MTLStorageModePrivate;
    reflectionTex_ = [device_ newTextureWithDescriptor:cd];

    MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                  width:rw
                                                                                 height:rh
                                                                              mipmapped:NO];
    dd.usage = MTLTextureUsageRenderTarget;
    dd.storageMode = MTLStorageModePrivate;
    reflectionDepthTex_ = [device_ newTextureWithDescriptor:dd];
}

id<MTLTexture> MetalRenderer::uploadCpuTexture(const CpuTexture& tex) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                  width:tex.width
                                                                                 height:tex.height
                                                                              mipmapped:YES];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> gpuTex = [device_ newTextureWithDescriptor:td];
    MTLRegion region = MTLRegionMake2D(0, 0, tex.width, tex.height);
    [gpuTex replaceRegion:region mipmapLevel:0 withBytes:tex.rgba.data() bytesPerRow:tex.width * 4];
    if (cmdQueue_) {
        id<MTLCommandBuffer> cb = [cmdQueue_ commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit generateMipmapsForTexture:gpuTex];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return gpuTex;
}

MetalRenderer::GpuMesh MetalRenderer::uploadMesh(const MeshData& mesh) {
    GpuMesh gm;
    if (mesh.vertices.empty() || mesh.indices.empty()) return gm;
    gm.vertexBuffer = [device_ newBufferWithBytes:mesh.vertices.data()
                                           length:mesh.vertices.size() * sizeof(Vertex)
                                          options:MTLResourceStorageModeShared];
    gm.indexBuffer = [device_ newBufferWithBytes:mesh.indices.data()
                                          length:mesh.indices.size() * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
    gm.indexCount = static_cast<uint32_t>(mesh.indices.size());
    gm.texture = mesh.texture;
    gm.material = mesh.material;
    gm.receivesShadow = mesh.receivesShadow;
    gm.castsShadow = mesh.castsShadow;
    gm.uScale = mesh.uScale;
    gm.vScale = mesh.vScale;
    gm.roughness = mesh.roughness;
    gm.metallic = mesh.metallic;
    gm.clearcoat = mesh.clearcoat;
    gm.emissive = mesh.emissive;
    if (!mesh.vertices.empty()) {
        Vec3 bmin(mesh.vertices[0].px, mesh.vertices[0].py, mesh.vertices[0].pz);
        Vec3 bmax = bmin;
        for (const auto& v : mesh.vertices) {
            bmin.x = std::min(bmin.x, v.px);
            bmin.y = std::min(bmin.y, v.py);
            bmin.z = std::min(bmin.z, v.pz);
            bmax.x = std::max(bmax.x, v.px);
            bmax.y = std::max(bmax.y, v.py);
            bmax.z = std::max(bmax.z, v.pz);
        }
        gm.boundsMin = bmin;
        gm.boundsMax = bmax;
        gm.hasBounds = true;
    }
    return gm;
}

void MetalRenderer::resetOcclusionState() {
    for (int i = 0; i < kFramesInFlight; ++i) {
        queryValid_[i] = false;
        if (visibilityBuf_[i]) {
            uint64_t* vis = static_cast<uint64_t*>(visibilityBuf_[i].contents);
            for (uint32_t q = 0; q < kMaxOcclusionQueries; ++q) vis[q] = 1;
        }
    }
    for (int c = 0; c < kNumCars; ++c) lastCarVisible_[c] = true;
    for (uint32_t k = 0; k < kNumPodQueries; ++k) lastPodVisible_[k] = true;
    occlusionWarmupFrames_ = kFramesInFlight;
}

void MetalRenderer::uploadTrack(const TrackData& track) {
    trackMeshes_.clear();
    trackMeshes_.reserve(track.staticMeshes.size());
    for (const auto& m : track.staticMeshes) {
        trackMeshes_.push_back(uploadMesh(m));
    }
    for (size_t i = 0; i < static_cast<size_t>(TextureKind::Count); ++i) {
        if (track.textures[i].width > 0) {
            trackTextures_[i] = uploadCpuTexture(track.textures[i]);
        }
    }
    resetOcclusionState();
}

void MetalRenderer::drawMesh(id<MTLRenderCommandEncoder> enc, const GpuMesh& mesh, const ObjectUniforms& obj) {
    if (!mesh.vertexBuffer || mesh.indexCount == 0) return;
    [enc setVertexBuffer:mesh.vertexBuffer offset:0 atIndex:0];
    [enc setVertexBytes:&obj length:sizeof(ObjectUniforms) atIndex:2];
    [enc setFragmentBytes:&obj length:sizeof(ObjectUniforms) atIndex:2];
    [enc setFragmentTexture:trackTextures_[static_cast<size_t>(mesh.texture)] atIndex:0];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:mesh.indexCount
                     indexType:MTLIndexTypeUInt32
                   indexBuffer:mesh.indexBuffer
             indexBufferOffset:0];
}

void MetalRenderer::drawMeshShadow(id<MTLRenderCommandEncoder> enc, const GpuMesh& mesh, const ObjectUniforms& obj) {
    if (!mesh.castsShadow || !mesh.vertexBuffer || mesh.indexCount == 0) return;
    [enc setVertexBuffer:mesh.vertexBuffer offset:0 atIndex:0];
    [enc setVertexBytes:&obj length:sizeof(ObjectUniforms) atIndex:2];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:mesh.indexCount
                     indexType:MTLIndexTypeUInt32
                   indexBuffer:mesh.indexBuffer
             indexBufferOffset:0];
}

static Mat4 invertMatrix(const Mat4& m) {
    float inv[16], det;
    const float* a = m.m;
    inv[0] = a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15] + a[9]*a[7]*a[14] + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
    inv[4] = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15] - a[8]*a[7]*a[14] - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
    inv[8] = a[4]*a[9]*a[15] - a[4]*a[11]*a[13] - a[8]*a[5]*a[15] + a[8]*a[7]*a[13] + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
    inv[12] = -a[4]*a[9]*a[14] + a[4]*a[10]*a[13] + a[8]*a[5]*a[14] - a[8]*a[6]*a[13] - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];
    inv[1] = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15] - a[9]*a[3]*a[14] - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
    inv[5] = a[0]*a[10]*a[15] - a[0]*a[11]*a[14] - a[8]*a[2]*a[15] + a[8]*a[3]*a[14] + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
    inv[9] = -a[0]*a[9]*a[15] + a[0]*a[11]*a[13] + a[8]*a[1]*a[15] - a[8]*a[3]*a[13] - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
    inv[13] = a[0]*a[9]*a[14] - a[0]*a[10]*a[13] - a[8]*a[1]*a[14] + a[8]*a[2]*a[13] + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];
    inv[2] = a[1]*a[6]*a[15] - a[1]*a[7]*a[14] - a[5]*a[2]*a[15] + a[5]*a[3]*a[14] + a[13]*a[2]*a[7] - a[13]*a[3]*a[6];
    inv[6] = -a[0]*a[6]*a[15] + a[0]*a[7]*a[14] + a[4]*a[2]*a[15] - a[4]*a[3]*a[14] - a[12]*a[2]*a[7] + a[12]*a[3]*a[6];
    inv[10] = a[0]*a[5]*a[15] - a[0]*a[7]*a[13] - a[4]*a[1]*a[15] + a[4]*a[3]*a[13] + a[12]*a[1]*a[7] - a[12]*a[3]*a[5];
    inv[14] = -a[0]*a[5]*a[14] + a[0]*a[6]*a[13] + a[4]*a[1]*a[14] - a[4]*a[2]*a[13] - a[12]*a[1]*a[6] + a[12]*a[2]*a[5];
    inv[3] = -a[1]*a[6]*a[11] + a[1]*a[7]*a[10] + a[5]*a[2]*a[11] - a[5]*a[3]*a[10] - a[9]*a[2]*a[7] + a[9]*a[3]*a[6];
    inv[7] = a[0]*a[6]*a[11] - a[0]*a[7]*a[10] - a[4]*a[2]*a[11] + a[4]*a[3]*a[10] + a[8]*a[2]*a[7] - a[8]*a[3]*a[6];
    inv[11] = -a[0]*a[5]*a[11] + a[0]*a[7]*a[9] + a[4]*a[1]*a[11] - a[4]*a[3]*a[9] - a[8]*a[1]*a[7] + a[8]*a[3]*a[5];
    inv[15] = a[0]*a[5]*a[10] - a[0]*a[6]*a[9] - a[4]*a[1]*a[10] + a[4]*a[2]*a[9] + a[8]*a[1]*a[6] - a[8]*a[2]*a[5];
    det = a[0]*inv[0] + a[1]*inv[4] + a[2]*inv[8] + a[3]*inv[12];
    if (std::fabs(det) < 1e-8f) return Mat4::identity();
    Mat4 out;
    float id = 1.0f / det;
    for (int i = 0; i < 16; ++i) out.m[i] = inv[i] * id;
    return out;
}

// Builds a texel-snapped orthographic light view-projection matrix in light-view space
// so directional shadow edges never shimmer or swim as the camera moves.
static Mat4 buildCascadeLightVP(const Vec3& sunDir,
                                const Vec3& focusPoint,
                                float halfExtent,
                                float depthSpan,
                                uint32_t shadowSize,
                                float& outWorldPerTexel) {
    Vec3 upHint = (std::fabs(sunDir.y) > 0.99f) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(0.0f, 1.0f, 0.0f);
    Vec3 f = -sunDir; // view direction (from light toward scene)
    Vec3 s = normalize(cross(f, upHint));
    Vec3 u = cross(s, f);

    outWorldPerTexel = (2.0f * halfExtent) / static_cast<float>(shadowSize);
    float lsX = dot(s, focusPoint);
    float lsY = dot(u, focusPoint);
    float lsZ = dot(sunDir, focusPoint);
    float snappedX = std::floor(lsX / outWorldPerTexel + 0.5f) * outWorldPerTexel;
    float snappedY = std::floor(lsY / outWorldPerTexel + 0.5f) * outWorldPerTexel;

    Vec3 snappedCenter = s * snappedX + u * snappedY + sunDir * lsZ;
    Vec3 lightEye = snappedCenter + sunDir * (depthSpan * 0.5f);
    Mat4 lightView = Mat4::lookAt(lightEye, snappedCenter, upHint);
    Mat4 lightProj = Mat4::ortho(-halfExtent, halfExtent, -halfExtent, halfExtent, 1.0f, depthSpan);
    return lightProj * lightView;
}

static Mat4 makeReflectY(float planeY) {
    Mat4 r = Mat4::identity();
    r.m[5] = -1.0f;
    r.m[13] = 2.0f * planeY;
    return r;
}

// Extracts 6 inward-pointing clip-space frustum planes (Gribb-Hartmann, Metal NDC depth [0, 1]).
MetalRenderer::Frustum MetalRenderer::extractFrustum(const Mat4& vp) {
    const float* m = vp.m;
    Vec4 row0(m[0], m[4], m[8],  m[12]);
    Vec4 row1(m[1], m[5], m[9],  m[13]);
    Vec4 row2(m[2], m[6], m[10], m[14]);
    Vec4 row3(m[3], m[7], m[11], m[15]);
    auto addP = [](const Vec4& a, const Vec4& b) -> Vec4 {
        return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
    };
    auto subP = [](const Vec4& a, const Vec4& b) -> Vec4 {
        return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
    };
    MetalRenderer::Frustum f;
    f.planes[0] = addP(row3, row0); // left
    f.planes[1] = subP(row3, row0); // right
    f.planes[2] = addP(row3, row1); // bottom
    f.planes[3] = subP(row3, row1); // top
    f.planes[4] = row2;             // near (z >= 0)
    f.planes[5] = subP(row3, row2); // far  (z <= w)
    return f;
}

bool MetalRenderer::Frustum::intersectsAABB(const Vec3& bmin, const Vec3& bmax) const {
    for (int i = 0; i < 6; ++i) {
        const Vec4& p = planes[i];
        float px = (p.x >= 0.0f) ? bmax.x : bmin.x;
        float py = (p.y >= 0.0f) ? bmax.y : bmin.y;
        float pz = (p.z >= 0.0f) ? bmax.z : bmin.z;
        if (p.x * px + p.y * py + p.z * pz + p.w < 0.0f) {
            return false;
        }
    }
    return true;
}

static inline bool pointInAABB(const Vec3& pt, const Vec3& bmin, const Vec3& bmax) {
    return pt.x >= bmin.x && pt.x <= bmax.x &&
           pt.y >= bmin.y && pt.y <= bmax.y &&
           pt.z >= bmin.z && pt.z <= bmax.z;
}

static inline void getCarWorldAABB(const CarState& car, Vec3& outMin, Vec3& outMax) {
    // Generous yaw-invariant box covering full GT body, wing, wheels & exhaust flames
    constexpr float kHorizR = 3.05f;
    outMin = {car.pos.x - kHorizR, car.pos.y - 0.30f, car.pos.z - kHorizR};
    outMax = {car.pos.x + kHorizR, car.pos.y + 2.35f, car.pos.z + kHorizR};
}

static inline void getPodWorldAABB(const Vec3& pos, Vec3& outMin, Vec3& outMax) {
    constexpr float kPodR = 0.65f;
    outMin = {pos.x - kPodR, pos.y - kPodR, pos.z - kPodR};
    outMax = {pos.x + kPodR, pos.y + kPodR, pos.z + kPodR};
}

struct alignas(16) OcclusionBoxUniform {
    Vec4 boundsMin;
    Vec4 boundsMax;
};

void MetalRenderer::drawTrackOccluders(id<MTLRenderCommandEncoder> enc, const Frustum* frustum) {
    auto makeObj = [&](const Mat4& model, const GpuMesh& gm) {
        ObjectUniforms ou;
        ou.model = model;
        ou.tint = {1.0f, 1.0f, 1.0f, (gm.material == MaterialKind::Emissive) ? gm.emissive : 1.0f};
        ou.matParams = {gm.roughness, gm.metallic, gm.clearcoat, static_cast<float>(gm.material)};
        ou.uvScale = {gm.uScale, gm.vScale, gm.receivesShadow ? 1.0f : 0.0f, static_cast<float>(gm.texture)};
        return ou;
    };

    Mat4 idMat = Mat4::identity();
    for (const auto& gm : trackMeshes_) {
        if (gm.texture == TextureKind::Water) continue;
        if (frustum && gm.hasBounds && !frustum->intersectsAABB(gm.boundsMin, gm.boundsMax)) continue;
        drawMesh(enc, gm, makeObj(idMat, gm));
    }
}

void MetalRenderer::drawDynamicActors(id<MTLRenderCommandEncoder> enc,
                                      const GameEngine& game,
                                      const TrackData& track,
                                      const TrackThemeInfo& th,
                                      const bool* carVisible,
                                      const bool* podVisible) {
    auto makeObj = [&](const Mat4& model, const GpuMesh& gm, const Vec3& tint = {1, 1, 1}, float emissive = -1.0f) {
        ObjectUniforms ou;
        ou.model = model;
        float w = (gm.material == MaterialKind::Emissive)
            ? ((emissive >= 0.0f) ? emissive : gm.emissive)
            : 1.0f;
        ou.tint = {tint.x, tint.y, tint.z, w};
        ou.matParams = {gm.roughness, gm.metallic, gm.clearcoat, static_cast<float>(gm.material)};
        ou.uvScale = {gm.uScale, gm.vScale, gm.receivesShadow ? 1.0f : 0.0f, static_cast<float>(gm.texture)};
        return ou;
    };

    const Vec3 wheelOffsets[4] = {
        { 0.96f, 0.37f,  1.34f}, // front left (+X is screen-left in car right-handed basis)
        {-0.96f, 0.37f,  1.34f}, // front right
        { 0.99f, 0.37f, -1.32f}, // rear left
        {-0.99f, 0.37f, -1.32f}, // rear right
    };

    // Gantry Countdown Lights (5 red -> green pods!)
    {
        float cd = game.countdownTimer();
        bool isCounting = (game.phase() == GamePhase::Countdown || (game.phase() == GamePhase::Paused && cd > 0.0f));
        bool isGo = (game.phase() == GamePhase::Racing && game.buildHudSnapshot(60).goBannerTimer > 0.0f);
        for (uint32_t k = 0; k < kNumPodQueries; ++k) {
            if (podVisible && !podVisible[k]) continue;
            Vec3 col(0.14f, 0.08f, 0.08f);
            float em = 0.6f;
            if (isCounting) {
                float threshold = 3.0f - k * 0.55f;
                if (cd <= threshold) {
                    col = {1.0f, 0.08f, 0.06f};
                    em = 3.2f;
                }
            } else if (isGo) {
                col = {0.10f, 1.0f, 0.34f};
                em = 3.2f;
            }
            Mat4 lm = Mat4::translation(track.gantryLightPositions[k]);
            drawMesh(enc, lightPodMesh_, makeObj(lm, lightPodMesh_, col, em));
        }
    }

    // GT Cars (body, accent, trim, glass, headlights, brake lights, 4 rotating wheels!)
    const auto& cars = game.cars();
    for (size_t i = 0; i < cars.size(); ++i) {
        if (carVisible && i < kNumCars && !carVisible[i]) continue;
        const auto& car = cars[i];
        const CarSpec& spec = kCarSpecs[car.specIndex];
        Mat4 carM = car.buildModelMatrix();

        drawMesh(enc, carMeshes_.body, makeObj(carM, carMeshes_.body, spec.bodyColor));
        drawMesh(enc, carMeshes_.accent, makeObj(carM, carMeshes_.accent, spec.accentColor));
        drawMesh(enc, carMeshes_.darkTrim, makeObj(carM, carMeshes_.darkTrim));
        drawMesh(enc, carMeshes_.glass, makeObj(carM, carMeshes_.glass));

        float headGlow = (th.nightFactor > 0.4f) ? 3.2f : 1.8f;
        drawMesh(enc, carMeshes_.headlights, makeObj(carM, carMeshes_.headlights, {1, 1, 1}, headGlow));

        float brakeGlow = (car.brake > 0.1f || car.drifting) ? 3.6f : (th.nightFactor > 0.4f ? 1.8f : 0.95f);
        drawMesh(enc, carMeshes_.brakeLights, makeObj(carM, carMeshes_.brakeLights, {1, 1, 1}, brakeGlow));

        // 4 spinning/steering wheels
        for (int w = 0; w < 4; ++w) {
            float steer = (w < 2) ? car.steerAngle : 0.0f;
            Mat4 wm = carM * Mat4::translation(wheelOffsets[w]) * Mat4::rotationY(steer) * Mat4::rotationX(car.wheelSpin);
            drawMesh(enc, carMeshes_.wheelTire, makeObj(wm, carMeshes_.wheelTire));
            drawMesh(enc, carMeshes_.wheelRim, makeObj(wm, carMeshes_.wheelRim, {0.95f, 0.96f, 1.0f}));
        }

        // Nitro exhaust flames!
        if (car.boosting) {
            float flicker = 0.85f + 0.35f * std::sin(game.worldTime() * 58.0f + car.id * 2.1f);
            for (float sx : {-0.36f, 0.36f}) {
                Mat4 fm = carM * Mat4::translation({sx, 0.28f, -2.42f}) * Mat4::scale({0.95f, 0.95f, flicker * 1.45f});
                drawMesh(enc, carMeshes_.flame, makeObj(fm, carMeshes_.flame, {1, 1, 1}, 3.6f));
            }
        }
    }
}

void MetalRenderer::drawSceneOpaque(id<MTLRenderCommandEncoder> enc,
                                    const GameEngine& game,
                                    const TrackData& track,
                                    const TrackThemeInfo& th,
                                    const Frustum* frustum) {
    drawTrackOccluders(enc, frustum);

    bool carVis[kNumCars];
    bool podVis[kNumPodQueries];
    for (size_t i = 0; i < kNumCars; ++i) {
        if (!frustum || i >= game.cars().size()) {
            carVis[i] = true;
        } else {
            Vec3 bmin, bmax;
            getCarWorldAABB(game.cars()[i], bmin, bmax);
            carVis[i] = frustum->intersectsAABB(bmin, bmax);
        }
    }
    for (uint32_t k = 0; k < kNumPodQueries; ++k) {
        if (!frustum) {
            podVis[k] = true;
        } else {
            Vec3 bmin, bmax;
            getPodWorldAABB(track.gantryLightPositions[k], bmin, bmax);
            podVis[k] = frustum->intersectsAABB(bmin, bmax);
        }
    }
    drawDynamicActors(enc, game, track, th, carVis, podVis);
}

void MetalRenderer::render(id<MTLCommandBuffer> cmdBuf,
                           MTLRenderPassDescriptor* mainPassDesc,
                           const GameEngine& game,
                           float width,
                           float height) {
    const TrackData& track = game.track();
    const TrackThemeInfo& th = track.theme;
    const CameraState& cam = game.camera();
    const CarState& player = game.cars()[0];

    ensureReflectionTargets(static_cast<uint32_t>(std::max(width, 64.0f)),
                            static_cast<uint32_t>(std::max(height, 64.0f)));

    // Generate mipmaps lazily? Using mipFilter Linear with single level is fine, or generate once in upload.
    // Let's compute matrices
    float aspect = width / std::max(height, 1.0f);
    Mat4 view = Mat4::lookAt(cam.pos, cam.target, cam.up);
    Mat4 proj = Mat4::perspective(cam.fovDeg * kDegToRad, aspect, 0.35f, 2200.0f);
    Mat4 viewProj = proj * view;
    Mat4 invViewProj = invertMatrix(viewProj);

    // Planar reflection camera mirrored across y = waterLevel
    const float waterY = th.waterLevel;
    const bool doReflection = (cam.pos.y > waterY + 0.05f) && reflectionTex_ && reflectionDepthTex_ &&
                              reflSkyPipeline_ && reflScenePipeline_;
    Mat4 reflView = view * makeReflectY(waterY);
    Mat4 reflViewProj = proj * reflView;
    Mat4 reflInvViewProj = invertMatrix(reflViewProj);
    Vec3 reflCamPos = {cam.pos.x, 2.0f * waterY - cam.pos.y, cam.pos.z};

    // 2-cascade directional shadow frustums snapped strictly to light-space texel grids
    Vec3 sunDir = normalize(th.sunDir);
    Vec3 fwd = player.forwardDir();
    constexpr float kNearHalf = 34.0f;
    constexpr float kFarHalf = 128.0f;
    constexpr float kNearDepthSpan = 360.0f;
    constexpr float kFarDepthSpan = 520.0f;
    float nearTexelWorld = 0.0f;
    float farTexelWorld = 0.0f;
    Mat4 lightViewProjNear = buildCascadeLightVP(sunDir, player.pos + fwd * 14.0f,
                                                 kNearHalf, kNearDepthSpan, kShadowMapSize, nearTexelWorld);
    Mat4 lightViewProjFar  = buildCascadeLightVP(sunDir, player.pos + fwd * 52.0f,
                                                 kFarHalf, kFarDepthSpan, kShadowMapSize, farTexelWorld);

    // Theme-tuned penumbra softness & shadow contrast
    // Solaris Bay (golden hour): warm, slightly wider soft shadows
    // Alpine Pass (clear daylight): crisper close shadows, gentle distance softening
    // Neon Harbor (twilight/night): very soft, diffused moonlight shadows
    float shadowSoftness = 1.0f;
    float shadowStrength = 1.0f;
    if (th.id == 0) {
        shadowSoftness = 1.35f;
        shadowStrength = 1.0f;
    } else if (th.id == 1) {
        shadowSoftness = 1.00f;
        shadowStrength = 1.0f;
    } else {
        shadowSoftness = 1.85f;
        shadowStrength = 0.72f;
    }

    float targetVig = (player.boosting && game.phase() == GamePhase::Racing) ? 1.0f : 0.0f;
    boostVignetteSmooth_ = lerpf(boostVignetteSmooth_, targetVig, 0.12f);

    FrameUniforms fu;
    fu.viewProj = viewProj;
    fu.invViewProj = invViewProj;
    fu.lightViewProj = lightViewProjNear;
    fu.lightViewProjFar = lightViewProjFar;
    fu.reflViewProj = reflViewProj;
    fu.cameraPos = Vec4(cam.pos, game.worldTime());
    fu.sunDir = Vec4(sunDir, 1.25f);
    fu.sunColor = Vec4(th.sunColor, th.fogDensity);
    fu.skyZenith = Vec4(th.skyZenith, static_cast<float>(th.id));
    fu.skyHorizon = Vec4(th.skyHorizon, boostVignetteSmooth_);
    fu.groundAmbient = Vec4(th.groundAmbient, th.nightFactor);
    fu.fogColor = Vec4(th.fogColor, th.waterLevel);
    fu.screenParams = {width, height, clampf(std::fabs(player.speed) / 85.0f, 0.0f, 1.0f), th.exposure};
    fu.shadowParams = {kNearHalf, kFarHalf, shadowSoftness, shadowStrength};
    fu.shadowTexelInfo = {nearTexelWorld, farTexelWorld, kNearDepthSpan, kFarDepthSpan};
    fu.clipPlane = {0.0f, 0.0f, 0.0f, 0.0f};
    fu.reflParams = {doReflection ? 1.0f : 0.0f, 0.0f, waterY, 0.035f};

    auto makeObj = [&](const Mat4& model, const GpuMesh& gm, const Vec3& tint = {1, 1, 1}, float emissive = -1.0f) {
        ObjectUniforms ou;
        ou.model = model;
        float w = (gm.material == MaterialKind::Emissive)
            ? ((emissive >= 0.0f) ? emissive : gm.emissive)
            : 1.0f;
        ou.tint = {tint.x, tint.y, tint.z, w};
        ou.matParams = {gm.roughness, gm.metallic, gm.clearcoat, static_cast<float>(gm.material)};
        ou.uvScale = {gm.uScale, gm.vScale, gm.receivesShadow ? 1.0f : 0.0f, static_cast<float>(gm.texture)};
        return ou;
    };

    const Vec3 wheelOffsets[4] = {
        { 0.96f, 0.37f,  1.34f}, // front left (+X is screen-left in car right-handed basis)
        {-0.96f, 0.37f,  1.34f}, // front right
        { 0.99f, 0.37f, -1.32f}, // rear left
        {-0.99f, 0.37f, -1.32f}, // rear right
    };

    // Detect camera teleport/cuts so stale occlusion results never cause pop-in
    if (!hasPrevCamPos_ || lengthSq(cam.pos - prevCamPos_) > 625.0f) {
        resetOcclusionState();
    }
    prevCamPos_ = cam.pos;
    hasPrevCamPos_ = true;

    const Frustum mainFrustum = extractFrustum(viewProj);
    const Frustum reflFrustum = extractFrustum(reflViewProj);

    // --- PASS 1: 2-Cascade Shadow Map (with light-frustum AABB culling) ---
    const Mat4 cascadeMatrices[kShadowCascades] = {lightViewProjNear, lightViewProjFar};
    for (uint32_t c = 0; c < kShadowCascades; ++c) {
        const Frustum cascadeFrustum = extractFrustum(cascadeMatrices[c]);
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = shadowMap_;
        sp.depthAttachment.slice = c;
        sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.clearDepth = 1.0;
        sp.depthAttachment.storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:sp];
        [enc setRenderPipelineState:shadowPipeline_];
        [enc setDepthStencilState:depthWrite_];
        [enc setCullMode:MTLCullModeNone];
        [enc setDepthBias:1.4f slopeScale:2.2f clamp:0.02f];
        [enc setVertexBytes:&cascadeMatrices[c] length:sizeof(Mat4) atIndex:1];

        Mat4 idMat = Mat4::identity();
        for (const auto& gm : trackMeshes_) {
            if (gm.texture == TextureKind::Water) continue;
            if (gm.hasBounds && !cascadeFrustum.intersectsAABB(gm.boundsMin, gm.boundsMax)) continue;
            drawMeshShadow(enc, gm, makeObj(idMat, gm));
        }

        for (const auto& car : game.cars()) {
            Vec3 bmin, bmax;
            getCarWorldAABB(car, bmin, bmax);
            if (!cascadeFrustum.intersectsAABB(bmin, bmax)) continue;
            Mat4 carM = car.buildModelMatrix();
            drawMeshShadow(enc, carMeshes_.body, makeObj(carM, carMeshes_.body));
            drawMeshShadow(enc, carMeshes_.accent, makeObj(carM, carMeshes_.accent));
            drawMeshShadow(enc, carMeshes_.darkTrim, makeObj(carM, carMeshes_.darkTrim));
            drawMeshShadow(enc, carMeshes_.glass, makeObj(carM, carMeshes_.glass));
            for (int w = 0; w < 4; ++w) {
                float steer = (w < 2) ? car.steerAngle : 0.0f;
                Mat4 wm = carM * Mat4::translation(wheelOffsets[w]) * Mat4::rotationY(steer) * Mat4::rotationX(car.wheelSpin);
                drawMeshShadow(enc, carMeshes_.wheelTire, makeObj(wm, carMeshes_.wheelTire));
            }
        }
        [enc endEncoding];
    }

    // --- Build dynamic particle & skid vertex arrays ---
    std::vector<ParticleVertex> alphaVerts, addVerts, skidVerts;
    Vec3 camFwd = normalize(cam.target - cam.pos);
    Vec3 camRight = normalize(cross(camFwd, cam.up));
    Vec3 camUp = normalize(cross(camRight, camFwd));

    for (const auto& p : game.particles()) {
        float lifeT = p.age / std::max(p.life, 0.01f);
        float a = p.alpha * (1.0f - lifeT);
        if (a <= 0.005f) continue;
        if (p.additive) appendBillboardQuad(addVerts, p, camRight, camUp, a);
        else appendBillboardQuad(alphaVerts, p, camRight, camUp, a);
    }

    skidVerts.reserve(game.skidMarks().size() * 6);
    for (const auto& sq : game.skidMarks()) {
        auto sv = [&](const Vec3& pos) -> ParticleVertex {
            return {pos.x, pos.y, pos.z, 0, 0, 0.03f, 0.03f, 0.04f, sq.alpha, 0, 0, 0};
        };
        skidVerts.push_back(sv(sq.a));
        skidVerts.push_back(sv(sq.b));
        skidVerts.push_back(sv(sq.c));
        skidVerts.push_back(sv(sq.a));
        skidVerts.push_back(sv(sq.c));
        skidVerts.push_back(sv(sq.d));
    }

    const int slot = frameSlot_;
    frameSlot_ = (frameSlot_ + 1) % kFramesInFlight;
    if (!alphaVerts.empty()) std::memcpy(particleAlphaBuf_[slot].contents, alphaVerts.data(), alphaVerts.size() * sizeof(ParticleVertex));
    if (!addVerts.empty())   std::memcpy(particleAddBuf_[slot].contents,   addVerts.data(),   addVerts.size() * sizeof(ParticleVertex));
    if (!skidVerts.empty())  std::memcpy(skidBuf_[slot].contents,          skidVerts.data(),  skidVerts.size() * sizeof(ParticleVertex));

    // Read completed GPU occlusion visibility results from 3 frames ago (zero CPU stall!)
    if (queryValid_[slot] && occlusionWarmupFrames_ == 0 && visibilityBuf_[slot]) {
        const uint64_t* vis = static_cast<const uint64_t*>(visibilityBuf_[slot].contents);
        for (size_t i = 0; i < kNumCars; ++i) {
            lastCarVisible_[i] = (vis[kCarQueryBase + i] != 0);
        }
        for (uint32_t k = 0; k < kNumPodQueries; ++k) {
            lastPodVisible_[k] = (vis[kPodQueryBase + k] != 0);
        }
    }
    if (occlusionWarmupFrames_ > 0) --occlusionWarmupFrames_;

    // Pre-cull dynamic actors with CPU frustum check + previous frame's GPU occlusion result
    bool carDrawVisible[kNumCars];
    bool carNeedsQuery[kNumCars];
    Vec3 carBoxMin[kNumCars], carBoxMax[kNumCars];
    const auto& cars = game.cars();
    for (size_t i = 0; i < kNumCars; ++i) {
        if (i >= cars.size()) {
            carDrawVisible[i] = false;
            carNeedsQuery[i] = false;
            continue;
        }
        getCarWorldAABB(cars[i], carBoxMin[i], carBoxMax[i]);
        bool inFrustum = mainFrustum.intersectsAABB(carBoxMin[i], carBoxMax[i]);
        bool camInside = pointInAABB(cam.pos, carBoxMin[i], carBoxMax[i]);
        // Never occlusion-cull player car (slot 0) to guarantee zero single-frame pop-in on camera cuts
        bool allowOccCull = (i != 0) && !camInside && (occlusionWarmupFrames_ == 0);
        carNeedsQuery[i] = (i != 0) && inFrustum && !camInside;
        carDrawVisible[i] = inFrustum && (!allowOccCull || lastCarVisible_[i]);
    }

    bool podDrawVisible[kNumPodQueries];
    bool podNeedsQuery[kNumPodQueries];
    Vec3 podBoxMin[kNumPodQueries], podBoxMax[kNumPodQueries];
    for (uint32_t k = 0; k < kNumPodQueries; ++k) {
        getPodWorldAABB(track.gantryLightPositions[k], podBoxMin[k], podBoxMax[k]);
        bool inFrustum = mainFrustum.intersectsAABB(podBoxMin[k], podBoxMax[k]);
        bool camInside = pointInAABB(cam.pos, podBoxMin[k], podBoxMax[k]);
        podNeedsQuery[k] = inFrustum && !camInside;
        podDrawVisible[k] = inFrustum && (camInside || occlusionWarmupFrames_ > 0 || lastPodVisible_[k]);
    }

    // Seed visibility slots conservatively visible before issuing queries (for any skipped/frustum-culled slot)
    if (visibilityBuf_[slot]) {
        uint64_t* vis = static_cast<uint64_t*>(visibilityBuf_[slot].contents);
        for (uint32_t q = 0; q < kMaxOcclusionQueries; ++q) vis[q] = 1;
    }

    // --- PASS 2: Half-res Linear HDR Planar Reflection ---
    if (doReflection) {
        FrameUniforms rfu = fu;
        rfu.viewProj = reflViewProj;
        rfu.invViewProj = reflInvViewProj;
        rfu.cameraPos = Vec4(reflCamPos, game.worldTime());
        rfu.screenParams = {static_cast<float>(reflWidth_), static_cast<float>(reflHeight_),
                            fu.screenParams.z, fu.screenParams.w};
        // Slight margin below waterY prevents hairline shoreline gaps
        rfu.clipPlane = {0.0f, 1.0f, 0.0f, -waterY + 0.15f};
        rfu.reflParams = {0.0f, 1.0f, waterY, 0.0f};

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = reflectionTex_;
        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = reflectionDepthTex_;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = 1.0;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;

        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rp];
        [enc setFragmentSamplerState:texSampler_ atIndex:0];
        [enc setFragmentSamplerState:shadowSampler_ atIndex:1];
        [enc setFragmentSamplerState:reflSampler_ atIndex:2];
        [enc setFragmentSamplerState:shadowDepthSampler_ atIndex:3];
        [enc setFragmentTexture:shadowMap_ atIndex:1];
        [enc setFragmentTexture:fallbackReflTex_ atIndex:2];

        // Reflected sky dome (linear HDR)
        [enc setRenderPipelineState:reflSkyPipeline_];
        [enc setDepthStencilState:depthOff_];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBytes:&rfu length:sizeof(FrameUniforms) atIndex:0];
        [enc setFragmentBytes:&rfu length:sizeof(FrameUniforms) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        // Reflected opaque geometry above water plane (linear HDR)
        [enc setRenderPipelineState:reflScenePipeline_];
        [enc setDepthStencilState:depthWrite_];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBytes:&rfu length:sizeof(FrameUniforms) atIndex:1];
        [enc setFragmentBytes:&rfu length:sizeof(FrameUniforms) atIndex:1];
        drawSceneOpaque(enc, game, track, th, &reflFrustum);

        [enc endEncoding];
    }

    // --- PASS 3: Main 3D Scene (with GPU hardware occlusion queries) ---
    if (occlusionPipeline_ && visibilityBuf_[slot]) {
        mainPassDesc.visibilityResultBuffer = visibilityBuf_[slot];
    }
    id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:mainPassDesc];
    [enc setFragmentSamplerState:texSampler_ atIndex:0];
    [enc setFragmentSamplerState:shadowSampler_ atIndex:1];
    [enc setFragmentSamplerState:reflSampler_ atIndex:2];
    [enc setFragmentSamplerState:shadowDepthSampler_ atIndex:3];
    [enc setFragmentTexture:shadowMap_ atIndex:1];
    [enc setFragmentTexture:(doReflection ? reflectionTex_ : fallbackReflTex_) atIndex:2];

    // 3a. Sky Dome
    [enc setRenderPipelineState:skyPipeline_];
    [enc setDepthStencilState:depthOff_];
    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBytes:&fu length:sizeof(FrameUniforms) atIndex:0];
    [enc setFragmentBytes:&fu length:sizeof(FrameUniforms) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    // 3b. Opaque Static Track Occluders (populates hardware Z-buffer before proxy tests)
    [enc setRenderPipelineState:scenePipeline_];
    [enc setDepthStencilState:depthWrite_];
    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBytes:&fu length:sizeof(FrameUniforms) atIndex:1];
    [enc setFragmentBytes:&fu length:sizeof(FrameUniforms) atIndex:1];
    drawTrackOccluders(enc, &mainFrustum);

    // 3b-ii. GPU Hardware Occlusion Proxy Queries (depth read-only, color write disabled)
    if (occlusionPipeline_ && visibilityBuf_[slot]) {
        [enc setRenderPipelineState:occlusionPipeline_];
        [enc setDepthStencilState:depthReadOnly_];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBytes:&fu length:sizeof(FrameUniforms) atIndex:1];

        for (size_t i = 0; i < kNumCars; ++i) {
            if (!carNeedsQuery[i]) continue;
            OcclusionBoxUniform box = {Vec4(carBoxMin[i], 1.0f), Vec4(carBoxMax[i], 1.0f)};
            [enc setVisibilityResultMode:MTLVisibilityResultModeBoolean
                                  offset:(kCarQueryBase + i) * sizeof(uint64_t)];
            [enc setVertexBytes:&box length:sizeof(OcclusionBoxUniform) atIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:36];
        }
        for (uint32_t k = 0; k < kNumPodQueries; ++k) {
            if (!podNeedsQuery[k]) continue;
            OcclusionBoxUniform box = {Vec4(podBoxMin[k], 1.0f), Vec4(podBoxMax[k], 1.0f)};
            [enc setVisibilityResultMode:MTLVisibilityResultModeBoolean
                                  offset:(kPodQueryBase + k) * sizeof(uint64_t)];
            [enc setVertexBytes:&box length:sizeof(OcclusionBoxUniform) atIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:36];
        }
        [enc setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
        queryValid_[slot] = true;
    }

    // 3b-iii. Visible Dynamic Actors (GT cars & countdown pods passing frustum + GPU occlusion)
    [enc setRenderPipelineState:scenePipeline_];
    [enc setDepthStencilState:depthWrite_];
    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBytes:&fu length:sizeof(FrameUniforms) atIndex:1];
    [enc setFragmentBytes:&fu length:sizeof(FrameUniforms) atIndex:1];
    drawDynamicActors(enc, game, track, th, carDrawVisible, podDrawVisible);

    // 3c. Animated Water Plane (alpha blended, sampling planar reflection)
    Mat4 idMat = Mat4::identity();
    [enc setRenderPipelineState:sceneAlphaPipeline_];
    [enc setDepthStencilState:depthReadOnly_];
    for (const auto& gm : trackMeshes_) {
        if (gm.texture == TextureKind::Water) {
            if (gm.hasBounds && !mainFrustum.intersectsAABB(gm.boundsMin, gm.boundsMax)) continue;
            drawMesh(enc, gm, makeObj(idMat, gm));
        }
    }

    // 2f. Persistent Skid Marks
    if (!skidVerts.empty()) {
        [enc setRenderPipelineState:skidPipeline_];
        [enc setDepthStencilState:depthReadOnly_];
        [enc setVertexBuffer:skidBuf_[slot] offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:skidVerts.size()];
    }

    // 2g. Tire Smoke & Dust Particles
    if (!alphaVerts.empty()) {
        [enc setRenderPipelineState:particleAlphaPipeline_];
        [enc setDepthStencilState:depthReadOnly_];
        [enc setVertexBuffer:particleAlphaBuf_[slot] offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:alphaVerts.size()];
    }

    // 2h. Additive Sparks & Nitro Embers
    if (!addVerts.empty()) {
        [enc setRenderPipelineState:particleAddPipeline_];
        [enc setDepthStencilState:depthReadOnly_];
        [enc setVertexBuffer:particleAddBuf_[slot] offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:addVerts.size()];
    }

    // 2i. Screen-space Speed & Nitro Vignette
    [enc setRenderPipelineState:vignettePipeline_];
    [enc setDepthStencilState:depthOff_];
    [enc setVertexBytes:&fu length:sizeof(FrameUniforms) atIndex:0];
    [enc setFragmentBytes:&fu length:sizeof(FrameUniforms) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    [enc endEncoding];
}

} // namespace apex
