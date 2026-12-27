#pragma once

#include "types.hpp"
#include <vector>

namespace apex {

struct TrackSample {
    Vec3 pos;
    Vec3 tangent;
    Vec3 right;
    Vec3 up;
    float s = 0.0f;         // cumulative arc length [0..totalLength]
    float curvature = 0.0f; // signed yaw curvature
    float bank = 0.0f;
    float halfWidth = 10.5f;
};

struct TrackQuery {
    int segmentIndex = 0;
    float s = 0.0f;
    float lateral = 0.0f; // signed distance along right vector
    float distSq = 0.0f;
    Vec3 pos;
    Vec3 tangent;
    Vec3 right;
    Vec3 up;
    float halfWidth = 10.5f;
    float curvature = 0.0f;
};

struct CpuTexture {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba;
};

struct MeshData {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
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

struct StreetLightPos {
    Vec3 pos;
    Vec3 color;
};

struct TrackData {
    int index = 0;
    uint32_t seed = 1001;
    TrackThemeInfo theme;
    float totalLength = 0.0f;
    float roadHalfWidth = 10.5f;
    float barrierHalfWidth = 13.0f;

    std::vector<TrackSample> samples;
    std::vector<MeshData> staticMeshes;
    std::vector<Vec2> minimapOutline;

    float minX = 0.0f, maxX = 0.0f;
    float minZ = 0.0f, maxZ = 0.0f;

    Vec3 gantryLightPositions[5];
    Vec3 gantryForward;
    std::vector<StreetLightPos> streetLights;

    std::array<CpuTexture, static_cast<size_t>(TextureKind::Count)> textures;

    TrackQuery queryClosest(const Vec3& p, int hintIndex = -1) const;
    TrackSample sampleAtDistance(float s) const;
    Vec2 worldToMinimap(float x, float z) const;
};

TrackThemeInfo getTrackTheme(int trackIndex);
TrackData buildTrack(int trackIndex, uint32_t seed = 0);

} // namespace apex
