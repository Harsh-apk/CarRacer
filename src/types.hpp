#pragma once

#include "math.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace apex {

// Vertex format shared between C++ mesh builders and Metal shaders.
// 48 bytes tightly packed.
struct Vertex {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
    float cr, cg, cb, ca;
};
static_assert(sizeof(Vertex) == 48, "Vertex must be 48 bytes");

struct ParticleVertex {
    float px, py, pz;
    float u, v;
    float r, g, b, a;
    float pad0, pad1, pad2;
};
static_assert(sizeof(ParticleVertex) == 48, "ParticleVertex must be 48 bytes");

enum class TextureKind : uint32_t {
    Asphalt = 0,
    Curb = 1,
    Sidewalk = 2,
    StartLine = 3,
    Guardrail = 4,
    Solid = 5,
    Water = 6,
    GlassFacade = 7,
    ConcreteFacade = 8,
    BrickFacade = 9,
    Crosswalk = 10,
    Count = 11
};

enum class MaterialKind : uint32_t {
    Matte = 0,
    Asphalt = 1,
    CarPaint = 2,
    Glass = 3,
    Metal = 4,
    Emissive = 5,
    Foliage = 6,
    Building = 7,
};

// Strictly 16-byte aligned uniform structs for Metal.
struct alignas(16) FrameUniforms {
    Mat4 viewProj;
    Mat4 invViewProj;
    Mat4 lightViewProj;     // Cascade 0 (near, crisp)
    Mat4 lightViewProjFar;  // Cascade 1 (far, wide)
    Mat4 reflViewProj;
    Vec4 cameraPos;         // xyz = pos, w = time
    Vec4 sunDir;            // xyz = normalized toward sun, w = sunIntensity
    Vec4 sunColor;          // rgb, w = fogDensity
    Vec4 skyZenith;         // rgb, w = trackThemeId (0=downtown, 1=coastal, 2=midnight rain)
    Vec4 skyHorizon;        // rgb, w = boostVignette
    Vec4 groundAmbient;     // rgb, w = nightFactor (0=day/afternoon, 1=night)
    Vec4 fogColor;          // rgb, w = waterLevel
    Vec4 screenParams;      // x = width, y = height, z = speedNorm, w = exposure
    Vec4 shadowParams;      // x = nearHalfExtent, y = farHalfExtent, z = penumbraSoftness, w = shadowStrength
    Vec4 shadowTexelInfo;   // x = nearWorldPerTexel, y = farWorldPerTexel, z = nearDepthSpan, w = farDepthSpan
    Vec4 clipPlane;         // xyz = clip normal, w = offset (discard when dot(pos, xyz) + w < 0)
    Vec4 reflParams;        // x = planarReflEnabled, y = isReflectionPass, z = waterLevel, w = distortScale
};

struct alignas(16) ObjectUniforms {
    Mat4 model;
    Vec4 tint;           // rgb multiplier, w = emissiveBoost (for Emissive) or alpha (for others)
    Vec4 matParams;      // x = roughness, y = metallic, z = clearcoat, w = materialKind
    Vec4 uvScale;        // x = uScale, y = vScale, z = receivesShadow, w = texKind
};

enum class GamePhase : uint8_t {
    Menu = 0,
    Countdown = 1,
    Racing = 2,
    Paused = 3,
    Finished = 4
};

enum class CameraMode : uint8_t {
    CloseChase = 0,
    FarChase = 1,
    Hood = 2
};

struct InputState {
    bool throttle = false;
    bool brake = false;
    bool left = false;
    bool right = false;
    bool handbrake = false;
    bool boost = false;
};

struct CarSpec {
    const char* name;
    const char* badge;
    Vec3 bodyColor;
    Vec3 accentColor;
    float maxSpeed;     // m/s
    float accel;        // m/s^2
    float handling;     // steering multiplier
    float driftGrip;    // lateral grip during drift
    float boostPower;   // multiplier/bonus
};

inline constexpr int kNumCarSpecs = 4;
inline constexpr std::array<CarSpec, kNumCarSpecs> kCarSpecs = {{
    {"VORTEX GT",   "BALANCED", {0.78f, 0.10f, 0.12f}, {0.95f, 0.82f, 0.22f}, 76.0f, 31.0f, 1.00f, 1.00f, 1.00f},
    {"SOLAR RS",    "DRIFT",    {0.92f, 0.44f, 0.06f}, {0.10f, 0.11f, 0.13f}, 74.5f, 30.5f, 1.08f, 0.86f, 1.12f},
    {"SPECTRE X",   "TOP SPD",  {0.10f, 0.56f, 0.86f}, {0.90f, 0.94f, 0.98f}, 80.0f, 29.0f, 0.96f, 1.02f, 1.08f},
    {"APEX GREEN",  "GRIP",     {0.08f, 0.58f, 0.34f}, {0.92f, 0.88f, 0.16f}, 75.0f, 32.5f, 1.12f, 1.12f, 0.98f},
}};

inline constexpr int kNumTracks = 3;
inline constexpr int kNumCars = 4;

struct TrackThemeInfo {
    const char* name;
    const char* subtitle;
    const char* difficulty;
    Vec3 skyZenith;
    Vec3 skyHorizon;
    Vec3 sunColor;
    Vec3 sunDir; // toward sun
    Vec3 fogColor;
    Vec3 groundAmbient;
    Vec3 terrainBase;
    Vec3 terrainAlt;
    Vec3 curbA;
    Vec3 curbB;
    Vec3 waterColor;
    float fogDensity;
    float waterLevel;
    float nightFactor;
    float wetness;
    float exposure;
    int id;
};

struct MinimapDot {
    float x = 0.0f; // normalized [0..1]
    float z = 0.0f;
    float r = 1.0f, g = 1.0f, b = 1.0f;
    float heading = 0.0f;
    bool isPlayer = false;
};

struct StandingRow {
    char name[32] = {};
    int position = 1;
    int carSpecIndex = 0;
    float totalTime = 0.0f;
    float bestLap = 0.0f;
    bool isPlayer = false;
    bool finished = false;
};

struct HudSnapshot {
    GamePhase phase = GamePhase::Menu;
    CameraMode cameraMode = CameraMode::CloseChase;
    int trackIndex = 0;
    uint32_t citySeed = 1001;
    int carIndex = 0;
    int lapCountTarget = 3;

    int position = 1;
    int lap = 1;
    int totalCars = kNumCars;
    float speedKmh = 0.0f;
    float maxSpeedKmh = 280.0f;
    float rpmNorm = 0.0f;
    int gear = 1;
    float boostNorm = 1.0f; // [0..1]
    bool boosting = false;
    bool drifting = false;
    float driftCharge = 0.0f;
    bool wrongWay = false;
    bool offTrack = false;
    bool muted = false;

    float raceTime = 0.0f;
    float currentLapTime = 0.0f;
    float bestLapTime = 0.0f;
    float recordBestLap = 0.0f;
    float topSpeedKmh = 0.0f;
    int driftScore = 0;

    float countdownTimer = 0.0f; // >0 during 3..2..1
    float goBannerTimer = 0.0f;
    float lapBannerTimer = 0.0f;
    char lapBannerText[48] = {};
    float fps = 60.0f;

    std::vector<Vec2> minimapTrack;
    std::array<MinimapDot, kNumCars> minimapCars;
    std::array<StandingRow, kNumCars> standings;
};

struct AudioState {
    float rpmNorm = 0.0f;
    float throttle = 0.0f;
    float speedNorm = 0.0f;
    float driftIntensity = 0.0f;
    float curbIntensity = 0.0f;
    float offTrackIntensity = 0.0f;
    float boostIntensity = 0.0f;
    float rainIntensity = 0.0f;
    float engineActive = 0.0f; // 0 when in menu/paused
    int gear = 1;
    bool muted = false;
};

enum class SfxEvent : uint8_t {
    CountdownTick = 0,
    CountdownGo = 1,
    LapChime = 2,
    FinalLap = 3,
    FinishFanfare = 4,
    Impact = 5,
    BoostIgnite = 6,
    GearShift = 7
};

} // namespace apex
