#include "track.hpp"
#include <cmath>
#include <limits>

namespace apex {

namespace {

// --- Mesh building helpers ---

inline void pushTri(MeshData& m, const Vertex& a, const Vertex& b, const Vertex& c) {
    uint32_t base = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back(a);
    m.vertices.push_back(b);
    m.vertices.push_back(c);
    m.indices.push_back(base);
    m.indices.push_back(base + 1);
    m.indices.push_back(base + 2);
}

inline void pushQuad(MeshData& m, const Vertex& a, const Vertex& b, const Vertex& c, const Vertex& d) {
    uint32_t base = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back(a);
    m.vertices.push_back(b);
    m.vertices.push_back(c);
    m.vertices.push_back(d);
    m.indices.push_back(base);
    m.indices.push_back(base + 1);
    m.indices.push_back(base + 2);
    m.indices.push_back(base);
    m.indices.push_back(base + 2);
    m.indices.push_back(base + 3);
}

inline Vertex makeV(const Vec3& p, const Vec3& n, float u, float v, const Vec3& col, float a = 1.0f) {
    return {p.x, p.y, p.z, n.x, n.y, n.z, u, v, col.x, col.y, col.z, a};
}

void addOrientedBox(MeshData& m, const Vec3& center,
                    const Vec3& right, const Vec3& up, const Vec3& forward,
                    const Vec3& halfSize, const Vec3& color) {
    Vec3 rx = right * halfSize.x;
    Vec3 uy = up * halfSize.y;
    Vec3 fz = forward * halfSize.z;

    Vec3 p000 = center - rx - uy - fz;
    Vec3 p100 = center + rx - uy - fz;
    Vec3 p110 = center + rx + uy - fz;
    Vec3 p010 = center - rx + uy - fz;
    Vec3 p001 = center - rx - uy + fz;
    Vec3 p101 = center + rx - uy + fz;
    Vec3 p111 = center + rx + uy + fz;
    Vec3 p011 = center - rx + uy + fz;

    // Front (+Z)
    pushQuad(m, makeV(p001, forward, 0, 0, color), makeV(p101, forward, 1, 0, color),
                makeV(p111, forward, 1, 1, color), makeV(p011, forward, 0, 1, color));
    // Back (-Z)
    Vec3 nf = -forward;
    pushQuad(m, makeV(p100, nf, 0, 0, color), makeV(p000, nf, 1, 0, color),
                makeV(p010, nf, 1, 1, color), makeV(p110, nf, 0, 1, color));
    // Right (+X)
    pushQuad(m, makeV(p101, right, 0, 0, color), makeV(p100, right, 1, 0, color),
                makeV(p110, right, 1, 1, color), makeV(p111, right, 0, 1, color));
    // Left (-X)
    Vec3 nr = -right;
    pushQuad(m, makeV(p000, nr, 0, 0, color), makeV(p001, nr, 1, 0, color),
                makeV(p011, nr, 1, 1, color), makeV(p010, nr, 0, 1, color));
    // Top (+Y)
    pushQuad(m, makeV(p011, up, 0, 0, color), makeV(p111, up, 1, 0, color),
                makeV(p110, up, 1, 1, color), makeV(p010, up, 0, 1, color));
    // Bottom (-Y)
    Vec3 nu = -up;
    pushQuad(m, makeV(p000, nu, 0, 0, color), makeV(p100, nu, 1, 0, color),
                makeV(p101, nu, 1, 1, color), makeV(p001, nu, 0, 1, color));
}

void addCone(MeshData& m, const Vec3& baseCenter, float radius, float height,
             int sides, const Vec3& colorBottom, const Vec3& colorTop) {
    Vec3 apexPt = baseCenter + Vec3(0.0f, height, 0.0f);
    for (int i = 0; i < sides; ++i) {
        float a0 = (static_cast<float>(i) / sides) * kTwoPi;
        float a1 = (static_cast<float>(i + 1) / sides) * kTwoPi;
        Vec3 p0 = baseCenter + Vec3(std::cos(a0) * radius, 0.0f, std::sin(a0) * radius);
        Vec3 p1 = baseCenter + Vec3(std::cos(a1) * radius, 0.0f, std::sin(a1) * radius);
        Vec3 n0 = normalize(Vec3(std::cos(a0), radius / std::max(height, 0.1f) * 0.85f, std::sin(a0)));
        Vec3 n1 = normalize(Vec3(std::cos(a1), radius / std::max(height, 0.1f) * 0.85f, std::sin(a1)));
        Vec3 na = normalize(n0 + n1);
        pushTri(m, makeV(p1, n1, 1, 0, colorBottom),
                   makeV(p0, n0, 0, 0, colorBottom),
                   makeV(apexPt, na, 0.5f, 1, colorTop));
    }
}

void addCylinder(MeshData& m, const Vec3& baseCenter, float rBot, float rTop,
                 float height, int sides, const Vec3& color) {
    for (int i = 0; i < sides; ++i) {
        float a0 = (static_cast<float>(i) / sides) * kTwoPi;
        float a1 = (static_cast<float>(i + 1) / sides) * kTwoPi;
        Vec3 d0(std::cos(a0), 0.0f, std::sin(a0));
        Vec3 d1(std::cos(a1), 0.0f, std::sin(a1));
        Vec3 p0 = baseCenter + d0 * rBot;
        Vec3 p1 = baseCenter + d1 * rBot;
        Vec3 p2 = baseCenter + d1 * rTop + Vec3(0, height, 0);
        Vec3 p3 = baseCenter + d0 * rTop + Vec3(0, height, 0);
        pushQuad(m, makeV(p1, d1, 1, 0, color), makeV(p0, d0, 0, 0, color),
                    makeV(p3, d0, 0, 1, color), makeV(p2, d1, 1, 1, color));
    }
}

// --- Value noise for organic terrain & textures ---
inline float hash2(int x, int y) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return static_cast<float>((h ^ (h >> 16)) & 0xFFFFu) / 65535.0f;
}

float valueNoise(float x, float y) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    float fx = x - ix;
    float fy = y - iy;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash2(ix, iy);
    float b = hash2(ix + 1, iy);
    float c = hash2(ix, iy + 1);
    float d = hash2(ix + 1, iy + 1);
    return lerpf(lerpf(a, b, fx), lerpf(c, d, fx), fy);
}

float fbm(float x, float y, int octaves = 4) {
    float val = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int i = 0; i < octaves; ++i) {
        val += amp * valueNoise(x * freq, y * freq);
        freq *= 2.03f;
        amp *= 0.5f;
    }
    return val;
}

inline uint8_t toByte(float v) {
    return static_cast<uint8_t>(clampf(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

// --- Catmull-Rom spline ---
Vec3 catmullRom(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * (
        (2.0f * p1) +
        (-p0 + p2) * t +
        (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
        (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3
    );
}

// --- Procedural textures ---
CpuTexture makeAsphaltTex(const TrackThemeInfo& theme) {
    const int W = 512, H = 512;
    CpuTexture tex{W, H, std::vector<uint8_t>(W * H * 4)};
    for (int y = 0; y < H; ++y) {
        float v = static_cast<float>(y) / H;
        for (int x = 0; x < W; ++x) {
            float u = static_cast<float>(x) / W;
            float n1 = valueNoise(u * 64.0f, v * 64.0f);
            float n2 = valueNoise(u * 180.0f, v * 180.0f);
            float grain = (n1 * 0.6f + n2 * 0.4f - 0.5f) * 0.08f;

            // Darker weathered tarmac in Neon Harbor
            float base = (theme.id == 2) ? 0.145f : 0.195f;
            float r = base + grain;
            float g = base + grain + (theme.id == 2 ? 0.01f : 0.0f);
            float b = base + grain + (theme.id == 2 ? 0.028f : 0.01f);

            // Subtle rubberized racing groove bands
            float groove1 = std::exp(-std::pow((u - 0.36f) / 0.10f, 2.0f));
            float groove2 = std::exp(-std::pow((u - 0.64f) / 0.10f, 2.0f));
            float groove = (groove1 + groove2) * 0.035f;
            r -= groove; g -= groove; b -= groove;

            // Crisp white outer shoulder lines
            if ((u > 0.028f && u < 0.050f) || (u > 0.950f && u < 0.972f)) {
                r = 0.90f; g = 0.91f; b = 0.92f;
            }
            // Subtle dashed center line
            if (u > 0.491f && u < 0.509f && v < 0.42f) {
                if (theme.id == 2) {
                    r = 0.28f; g = 0.92f; b = 0.98f;
                } else {
                    r = 0.88f; g = 0.84f; b = 0.72f;
                }
            }
            // Slight darkened edge strip
            if (u < 0.028f || u > 0.972f) {
                r *= 0.82f; g *= 0.82f; b *= 0.82f;
            }

            size_t idx = (y * W + x) * 4;
            tex.rgba[idx + 0] = toByte(r);
            tex.rgba[idx + 1] = toByte(g);
            tex.rgba[idx + 2] = toByte(b);
            tex.rgba[idx + 3] = 255;
        }
    }
    return tex;
}

CpuTexture makeCurbTex(const TrackThemeInfo& theme) {
    const int W = 128, H = 256;
    CpuTexture tex{W, H, std::vector<uint8_t>(W * H * 4)};
    for (int y = 0; y < H; ++y) {
        float v = static_cast<float>(y) / H;
        bool stripeA = (v < 0.5f);
        Vec3 c = stripeA ? theme.curbA : theme.curbB;
        for (int x = 0; x < W; ++x) {
            float u = static_cast<float>(x) / W;
            float wear = (valueNoise(u * 24.0f, v * 24.0f) - 0.5f) * 0.09f;
            float ridge = std::sin(v * kTwoPi * 4.0f) * 0.04f;
            float edge = (u < 0.08f || u > 0.92f) ? -0.10f : 0.0f;
            size_t idx = (y * W + x) * 4;
            tex.rgba[idx + 0] = toByte(c.x + wear + ridge + edge);
            tex.rgba[idx + 1] = toByte(c.y + wear + ridge + edge);
            tex.rgba[idx + 2] = toByte(c.z + wear + ridge + edge);
            tex.rgba[idx + 3] = 255;
        }
    }
    return tex;
}

CpuTexture makeTerrainTex(const TrackThemeInfo& theme) {
    const int W = 512, H = 512;
    CpuTexture tex{W, H, std::vector<uint8_t>(W * H * 4)};
    for (int y = 0; y < H; ++y) {
        float v = static_cast<float>(y) / H;
        for (int x = 0; x < W; ++x) {
            float u = static_cast<float>(x) / W;
            float n = fbm(u * 12.0f, v * 12.0f, 4);
            float detail = (valueNoise(u * 80.0f, v * 80.0f) - 0.5f) * 0.10f;
            Vec3 c = lerp(theme.terrainBase, theme.terrainAlt, smoothstepf(0.25f, 0.78f, n));
            size_t idx = (y * W + x) * 4;
            tex.rgba[idx + 0] = toByte(c.x + detail);
            tex.rgba[idx + 1] = toByte(c.y + detail);
            tex.rgba[idx + 2] = toByte(c.z + detail);
            tex.rgba[idx + 3] = 255;
        }
    }
    return tex;
}

CpuTexture makeStartLineTex() {
    const int W = 256, H = 64;
    CpuTexture tex{W, H, std::vector<uint8_t>(W * H * 4)};
    for (int y = 0; y < H; ++y) {
        int cy = y / 16;
        for (int x = 0; x < W; ++x) {
            int cx = x / 16;
            bool white = ((cx + cy) % 2) == 0;
            float b = white ? 0.94f : 0.08f;
            if (y < 4 || y >= H - 4) {
                size_t idx = (y * W + x) * 4;
                tex.rgba[idx + 0] = 230;
                tex.rgba[idx + 1] = 48;
                tex.rgba[idx + 2] = 40;
                tex.rgba[idx + 3] = 255;
                continue;
            }
            size_t idx = (y * W + x) * 4;
            tex.rgba[idx + 0] = toByte(b);
            tex.rgba[idx + 1] = toByte(b);
            tex.rgba[idx + 2] = toByte(b);
            tex.rgba[idx + 3] = 255;
        }
    }
    return tex;
}

CpuTexture makeGuardrailTex(const TrackThemeInfo& theme) {
    const int W = 256, H = 64;
    CpuTexture tex{W, H, std::vector<uint8_t>(W * H * 4)};
    for (int y = 0; y < H; ++y) {
        float v = static_cast<float>(y) / H;
        float corrug = std::sin(v * kTwoPi * 2.0f) * 0.14f;
        for (int x = 0; x < W; ++x) {
            float u = static_cast<float>(x) / W;
            float base = 0.72f + corrug;
            Vec3 c(base, base + 0.01f, base + 0.03f);
            if (v > 0.36f && v < 0.64f) {
                bool band = (std::fmod(u * 4.0f, 1.0f) < 0.5f);
                if (band) {
                    c = (theme.id == 2) ? Vec3(0.08f, 0.85f, 0.96f) : theme.curbA;
                } else {
                    c = Vec3(0.93f, 0.93f, 0.93f);
                }
            }
            size_t idx = (y * W + x) * 4;
            tex.rgba[idx + 0] = toByte(c.x);
            tex.rgba[idx + 1] = toByte(c.y);
            tex.rgba[idx + 2] = toByte(c.z);
            tex.rgba[idx + 3] = 255;
        }
    }
    return tex;
}

CpuTexture makeSolidTex() {
    CpuTexture tex{4, 4, std::vector<uint8_t>(4 * 4 * 4, 255)};
    return tex;
}

CpuTexture makeWaterTex(const TrackThemeInfo& theme) {
    const int W = 256, H = 256;
    CpuTexture tex{W, H, std::vector<uint8_t>(W * H * 4)};
    for (int y = 0; y < H; ++y) {
        float v = static_cast<float>(y) / H;
        for (int x = 0; x < W; ++x) {
            float u = static_cast<float>(x) / W;
            float n = fbm(u * 10.0f, v * 10.0f, 3);
            Vec3 c = theme.waterColor * (0.85f + n * 0.32f);
            size_t idx = (y * W + x) * 4;
            tex.rgba[idx + 0] = toByte(c.x);
            tex.rgba[idx + 1] = toByte(c.y);
            tex.rgba[idx + 2] = toByte(c.z);
            tex.rgba[idx + 3] = 235;
        }
    }
    return tex;
}

// --- Track control points (carefully laid out, zero self-intersections, fun flow!) ---
std::vector<Vec3> getControlPoints(int trackIndex) {
    if (trackIndex == 0) {
        // SOLARIS BAY — Coastal GP Circuit (flowing sweepers + fast back straight + chicane)
        return {
            {   0.0f,  0.0f,    0.0f},
            {   0.0f,  0.0f,  150.0f},
            {  18.0f,  1.2f,  265.0f},
            { 110.0f,  4.0f,  325.0f},
            { 225.0f,  7.5f,  290.0f},
            { 305.0f,  6.0f,  190.0f},
            { 290.0f,  2.0f,   75.0f},
            { 210.0f,  1.0f,   10.0f},
            { 215.0f,  3.5f,  -95.0f},
            { 305.0f,  8.5f, -180.0f},
            { 270.0f,  9.5f, -300.0f},
            { 140.0f,  5.0f, -345.0f},
            {  20.0f,  2.0f, -295.0f},
            { -65.0f,  0.5f, -200.0f},
            { -45.0f,  0.0f,  -95.0f},
        };
    } else if (trackIndex == 1) {
        // ALPINE PASS — Mountain Switchback (dramatic hills, hairpins, rhythm)
        return {
            {   0.0f,  0.0f,    0.0f},
            {   0.0f,  2.0f,  140.0f},
            {  35.0f,  8.0f,  255.0f},
            { 135.0f, 16.0f,  290.0f},
            { 245.0f, 22.0f,  230.0f},
            { 255.0f, 19.0f,  115.0f},
            { 150.0f, 14.0f,   65.0f},
            { 135.0f, 18.0f,  -35.0f},
            { 255.0f, 25.0f, -105.0f},
            { 275.0f, 22.0f, -235.0f},
            { 165.0f, 15.0f, -310.0f},
            {  45.0f,  9.0f, -280.0f},
            { -80.0f,  4.0f, -225.0f},
            {-115.0f,  1.5f, -110.0f},
            { -45.0f,  0.0f,  -55.0f},
        };
    } else {
        // NEON HARBOR — Twilight Waterfront Sprint (long fast straights + wide drifting bowls)
        return {
            {   0.0f,  0.0f,    0.0f},
            {   0.0f,  0.0f,  180.0f},
            {  25.0f,  0.5f,  310.0f},
            { 140.0f,  2.0f,  350.0f},
            { 275.0f,  3.5f,  310.0f},
            { 350.0f,  3.0f,  200.0f},
            { 345.0f,  1.0f,   40.0f},
            { 295.0f,  0.5f, -115.0f},
            { 260.0f,  1.5f, -255.0f},
            { 145.0f,  3.0f, -320.0f},
            {   5.0f,  2.0f, -290.0f},
            { -95.0f,  0.8f, -205.0f},
            {-110.0f,  0.2f,  -85.0f},
            { -40.0f,  0.0f,  -20.0f},
        };
    }
}

} // namespace

TrackThemeInfo getTrackTheme(int trackIndex) {
    int idx = std::max(0, std::min(kNumTracks - 1, trackIndex));
    if (idx == 0) {
        TrackThemeInfo t;
        t.name = "SOLARIS BAY";
        t.subtitle = "Golden Hour Coastal Circuit";
        t.difficulty = "FLOWING";
        t.skyZenith = {0.16f, 0.40f, 0.78f};
        t.skyHorizon = {0.98f, 0.67f, 0.42f};
        t.sunColor = {1.0f, 0.86f, 0.62f};
        t.sunDir = normalize(Vec3(0.55f, 0.30f, 0.78f));
        t.fogColor = {0.92f, 0.68f, 0.50f};
        t.groundAmbient = {0.28f, 0.27f, 0.24f};
        t.terrainBase = {0.22f, 0.41f, 0.20f};
        t.terrainAlt = {0.42f, 0.50f, 0.26f};
        t.curbA = {0.88f, 0.17f, 0.16f};
        t.curbB = {0.95f, 0.94f, 0.90f};
        t.waterColor = {0.06f, 0.38f, 0.55f};
        t.fogDensity = 0.00088f;
        t.waterLevel = -3.8f;
        t.nightFactor = 0.0f;
        t.exposure = 1.12f;
        t.id = 0;
        return t;
    } else if (idx == 1) {
        TrackThemeInfo t;
        t.name = "ALPINE PASS";
        t.subtitle = "High-Altitude Mountain Switchback";
        t.difficulty = "TECHNICAL";
        t.skyZenith = {0.12f, 0.28f, 0.58f};
        t.skyHorizon = {0.72f, 0.81f, 0.92f};
        t.sunColor = {1.0f, 0.95f, 0.86f};
        t.sunDir = normalize(Vec3(-0.48f, 0.52f, 0.70f));
        t.fogColor = {0.68f, 0.77f, 0.87f};
        t.groundAmbient = {0.24f, 0.28f, 0.32f};
        t.terrainBase = {0.20f, 0.36f, 0.22f};
        t.terrainAlt = {0.48f, 0.49f, 0.46f};
        t.curbA = {0.12f, 0.46f, 0.88f};
        t.curbB = {0.95f, 0.96f, 0.98f};
        t.waterColor = {0.10f, 0.32f, 0.48f};
        t.fogDensity = 0.00095f;
        t.waterLevel = -10.5f;
        t.nightFactor = 0.08f;
        t.exposure = 1.08f;
        t.id = 1;
        return t;
    } else {
        TrackThemeInfo t;
        t.name = "NEON HARBOR";
        t.subtitle = "Twilight Waterfront Sprint";
        t.difficulty = "HIGH SPEED";
        t.skyZenith = {0.03f, 0.05f, 0.16f};
        t.skyHorizon = {0.26f, 0.14f, 0.34f};
        t.sunColor = {0.96f, 0.50f, 0.62f};
        t.sunDir = normalize(Vec3(0.75f, 0.14f, -0.64f));
        t.fogColor = {0.12f, 0.10f, 0.24f};
        t.groundAmbient = {0.12f, 0.16f, 0.28f};
        t.terrainBase = {0.10f, 0.12f, 0.17f};
        t.terrainAlt = {0.16f, 0.18f, 0.26f};
        t.curbA = {0.08f, 0.92f, 0.98f};
        t.curbB = {0.95f, 0.18f, 0.62f};
        t.waterColor = {0.04f, 0.12f, 0.24f};
        t.fogDensity = 0.00105f;
        t.waterLevel = -3.2f;
        t.nightFactor = 0.92f;
        t.exposure = 1.30f;
        t.id = 2;
        return t;
    }
}

TrackQuery TrackData::queryClosest(const Vec3& p, int hintIndex) const {
    const int n = static_cast<int>(samples.size());
    int best = 0;
    float bestDistSq = std::numeric_limits<float>::max();

    if (hintIndex >= 0 && hintIndex < n) {
        // Local search window first (fast path)
        for (int off = -22; off <= 22; ++off) {
            int i = (hintIndex + off + n) % n;
            Vec3 d = p - samples[i].pos;
            float dsq = d.x * d.x + d.z * d.z;
            if (dsq < bestDistSq) {
                bestDistSq = dsq;
                best = i;
            }
        }
    }
    // Fall back to full scan if far away or no hint
    if (hintIndex < 0 || bestDistSq > 900.0f) {
        for (int i = 0; i < n; ++i) {
            Vec3 d = p - samples[i].pos;
            float dsq = d.x * d.x + d.z * d.z;
            if (dsq < bestDistSq) {
                bestDistSq = dsq;
                best = i;
            }
        }
    }

    int next = (best + 1) % n;
    int prev = (best - 1 + n) % n;

    // Project onto better adjacent segment
    auto evalSeg = [&](int aIdx, int bIdx) -> TrackQuery {
        const auto& a = samples[aIdx];
        const auto& b = samples[bIdx];
        Vec3 ab = b.pos - a.pos;
        ab.y = 0.0f;
        Vec3 ap = p - a.pos;
        ap.y = 0.0f;
        float abLenSq = std::max(ab.x * ab.x + ab.z * ab.z, 1e-4f);
        float t = clampf((ap.x * ab.x + ap.z * ab.z) / abLenSq, 0.0f, 1.0f);

        TrackQuery q;
        q.segmentIndex = aIdx;
        q.pos = lerp(a.pos, b.pos, t);
        q.tangent = normalize(lerp(a.tangent, b.tangent, t));
        q.up = normalize(lerp(a.up, b.up, t));
        q.right = normalize(cross(Vec3(0, 1, 0), q.tangent));
        // Keep right oriented consistently with sample right
        if (dot(q.right, a.right) < 0.0f) q.right = -q.right;
        q.up = normalize(cross(q.tangent, q.right));
        if (q.up.y < 0.0f) q.up = -q.up;

        float segLen = (b.s >= a.s) ? (b.s - a.s) : (totalLength - a.s + b.s);
        q.s = std::fmod(a.s + t * segLen, totalLength);
        q.halfWidth = lerpf(a.halfWidth, b.halfWidth, t);
        q.curvature = lerpf(a.curvature, b.curvature, t);
        Vec3 delta = p - q.pos;
        q.lateral = dot(Vec3(delta.x, 0.0f, delta.z), q.right);
        q.distSq = delta.x * delta.x + delta.z * delta.z;
        return q;
    };

    TrackQuery qNext = evalSeg(best, next);
    TrackQuery qPrev = evalSeg(prev, best);
    return (qNext.distSq <= qPrev.distSq) ? qNext : qPrev;
}

TrackSample TrackData::sampleAtDistance(float s) const {
    const int n = static_cast<int>(samples.size());
    float d = std::fmod(s, totalLength);
    if (d < 0.0f) d += totalLength;

    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (samples[mid].s <= d) lo = mid;
        else hi = mid - 1;
    }
    int next = (lo + 1) % n;
    const auto& a = samples[lo];
    const auto& b = samples[next];
    float segLen = (b.s >= a.s) ? (b.s - a.s) : (totalLength - a.s + b.s);
    float t = (segLen > 1e-4f) ? clampf((d - a.s) / segLen, 0.0f, 1.0f) : 0.0f;

    TrackSample out;
    out.pos = lerp(a.pos, b.pos, t);
    out.tangent = normalize(lerp(a.tangent, b.tangent, t));
    out.right = normalize(lerp(a.right, b.right, t));
    out.up = normalize(lerp(a.up, b.up, t));
    out.s = d;
    out.curvature = lerpf(a.curvature, b.curvature, t);
    out.bank = lerpf(a.bank, b.bank, t);
    out.halfWidth = lerpf(a.halfWidth, b.halfWidth, t);
    return out;
}

Vec2 TrackData::worldToMinimap(float x, float z) const {
    float spanX = std::max(maxX - minX, 1.0f);
    float spanZ = std::max(maxZ - minZ, 1.0f);
    float span = std::max(spanX, spanZ) * 1.18f;
    float cx = (minX + maxX) * 0.5f;
    float cz = (minZ + maxZ) * 0.5f;
    return {
        0.5f + (x - cx) / span,
        0.5f - (z - cz) / span
    };
}

TrackData buildTrack(int trackIndex) {
    TrackData td;
    td.index = std::max(0, std::min(kNumTracks - 1, trackIndex));
    td.theme = getTrackTheme(td.index);
    td.roadHalfWidth = (td.index == 1) ? 8.8f : 9.6f;
    td.barrierHalfWidth = td.roadHalfWidth + 3.2f;

    // 1. Sample dense closed Catmull-Rom spline
    std::vector<Vec3> ctrl = getControlPoints(td.index);
    const int nCtrl = static_cast<int>(ctrl.size());
    const int subPerSeg = 28;
    std::vector<Vec3> densePts;
    densePts.reserve(nCtrl * subPerSeg);
    for (int i = 0; i < nCtrl; ++i) {
        const Vec3& p0 = ctrl[(i - 1 + nCtrl) % nCtrl];
        const Vec3& p1 = ctrl[i];
        const Vec3& p2 = ctrl[(i + 1) % nCtrl];
        const Vec3& p3 = ctrl[(i + 2) % nCtrl];
        for (int j = 0; j < subPerSeg; ++j) {
            densePts.push_back(catmullRom(p0, p1, p2, p3, static_cast<float>(j) / subPerSeg));
        }
    }

    // Arc length along dense points
    std::vector<float> denseLen(densePts.size() + 1, 0.0f);
    for (size_t i = 0; i < densePts.size(); ++i) {
        size_t j = (i + 1) % densePts.size();
        denseLen[i + 1] = denseLen[i] + length(densePts[j] - densePts[i]);
    }
    td.totalLength = denseLen.back();

    // Resample evenly at ~4.5 m spacing
    const int numSamples = 420;
    td.samples.resize(numSamples);
    td.minX = td.minZ = std::numeric_limits<float>::max();
    td.maxX = td.maxZ = -std::numeric_limits<float>::max();

    size_t cursor = 0;
    for (int i = 0; i < numSamples; ++i) {
        float targetS = (static_cast<float>(i) / numSamples) * td.totalLength;
        while (cursor + 1 < densePts.size() && denseLen[cursor + 1] < targetS) {
            ++cursor;
        }
        float segLen = std::max(denseLen[cursor + 1] - denseLen[cursor], 1e-4f);
        float t = clampf((targetS - denseLen[cursor]) / segLen, 0.0f, 1.0f);
        Vec3 pos = lerp(densePts[cursor], densePts[(cursor + 1) % densePts.size()], t);

        td.samples[i].pos = pos;
        td.samples[i].s = targetS;
        td.samples[i].halfWidth = td.roadHalfWidth;
        td.minX = std::min(td.minX, pos.x);
        td.maxX = std::max(td.maxX, pos.x);
        td.minZ = std::min(td.minZ, pos.z);
        td.maxZ = std::max(td.maxZ, pos.z);
    }

    // Compute tangents, curvature, gentle banking, and orthonormal frame
    for (int i = 0; i < numSamples; ++i) {
        const Vec3& prev = td.samples[(i - 1 + numSamples) % numSamples].pos;
        const Vec3& next = td.samples[(i + 1) % numSamples].pos;
        td.samples[i].tangent = normalize(next - prev);
    }

    for (int i = 0; i < numSamples; ++i) {
        const Vec3& tp = td.samples[(i - 3 + numSamples) % numSamples].tangent;
        const Vec3& tn = td.samples[(i + 3) % numSamples].tangent;
        float ds = (6.0f / numSamples) * td.totalLength;
        float a0 = std::atan2(tp.x, tp.z);
        float a1 = std::atan2(tn.x, tn.z);
        float da = wrapAngle(a1 - a0);
        td.samples[i].curvature = da / std::max(ds, 1.0f);
        // Gentle banking inward on corners (kept subtle so camera feels crisp)
        td.samples[i].bank = clampf(td.samples[i].curvature * 5.0f, -0.09f, 0.09f);
    }

    for (int i = 0; i < numSamples; ++i) {
        Vec3 fwd = td.samples[i].tangent;
        // In right-handed coords looking down +Z, screen-right is (-1, 0, 0) = cross(fwd, up).
        Vec3 r = normalize(cross(fwd, Vec3(0.0f, 1.0f, 0.0f)));
        Vec3 u = normalize(cross(r, fwd));
        // Apply subtle bank rotation around fwd
        float cb = std::cos(td.samples[i].bank);
        float sb = std::sin(td.samples[i].bank);
        td.samples[i].right = r * cb + u * sb;
        td.samples[i].up = -r * sb + u * cb;
        if (td.samples[i].up.y < 0.0f) {
            td.samples[i].right = -td.samples[i].right;
            td.samples[i].up = -td.samples[i].up;
        }
    }

    // Minimap outline
    td.minimapOutline.reserve(numSamples / 2 + 1);
    for (int i = 0; i < numSamples; i += 2) {
        td.minimapOutline.push_back(td.worldToMinimap(td.samples[i].pos.x, td.samples[i].pos.z));
    }

    // 2. Generate procedural textures
    td.textures[static_cast<size_t>(TextureKind::Asphalt)]   = makeAsphaltTex(td.theme);
    td.textures[static_cast<size_t>(TextureKind::Curb)]      = makeCurbTex(td.theme);
    td.textures[static_cast<size_t>(TextureKind::Terrain)]   = makeTerrainTex(td.theme);
    td.textures[static_cast<size_t>(TextureKind::StartLine)] = makeStartLineTex();
    td.textures[static_cast<size_t>(TextureKind::Guardrail)] = makeGuardrailTex(td.theme);
    td.textures[static_cast<size_t>(TextureKind::Solid)]     = makeSolidTex();
    td.textures[static_cast<size_t>(TextureKind::Water)]     = makeWaterTex(td.theme);

    // 3. Build batched static meshes
    MeshData roadMesh;
    roadMesh.texture = TextureKind::Asphalt;
    roadMesh.material = MaterialKind::Asphalt;
    roadMesh.roughness = 0.72f;
    roadMesh.metallic = 0.06f;

    MeshData curbMesh;
    curbMesh.texture = TextureKind::Curb;
    curbMesh.material = MaterialKind::Matte;
    curbMesh.roughness = 0.65f;

    MeshData railMesh;
    railMesh.texture = TextureKind::Guardrail;
    railMesh.material = MaterialKind::Metal;
    railMesh.roughness = 0.38f;
    railMesh.metallic = 0.65f;

    MeshData startMesh;
    startMesh.texture = TextureKind::StartLine;
    startMesh.material = MaterialKind::Asphalt;
    startMesh.roughness = 0.62f;

    MeshData propSolidMesh;
    propSolidMesh.texture = TextureKind::Solid;
    propSolidMesh.material = MaterialKind::Matte;
    propSolidMesh.roughness = 0.76f;

    MeshData foliageMesh;
    foliageMesh.texture = TextureKind::Solid;
    foliageMesh.material = MaterialKind::Foliage;
    foliageMesh.roughness = 0.85f;

    MeshData emissiveMesh;
    emissiveMesh.texture = TextureKind::Solid;
    emissiveMesh.material = MaterialKind::Emissive;
    emissiveMesh.receivesShadow = false;
    emissiveMesh.castsShadow = false;
    emissiveMesh.emissive = 1.6f;

    const float roadHW = td.roadHalfWidth;
    const float curbW = 1.55f;
    const float curbH = 0.14f;
    const float railDist = td.barrierHalfWidth;
    const Vec3 white(1.0f, 1.0f, 1.0f);

    for (int i = 0; i < numSamples; ++i) {
        int j = (i + 1) % numSamples;
        const auto& s0 = td.samples[i];
        const auto& s1 = td.samples[j];
        float v0 = s0.s / 18.0f;
        float v1 = (j == 0 ? td.totalLength : s1.s) / 18.0f;

        // Road surface ribbon
        Vec3 rL0 = s0.pos - s0.right * roadHW;
        Vec3 rR0 = s0.pos + s0.right * roadHW;
        Vec3 rL1 = s1.pos - s1.right * roadHW;
        Vec3 rR1 = s1.pos + s1.right * roadHW;
        pushQuad(roadMesh, makeV(rL0, s0.up, 0.0f, v0, white),
                           makeV(rR0, s0.up, 1.0f, v0, white),
                           makeV(rR1, s1.up, 1.0f, v1, white),
                           makeV(rL1, s1.up, 0.0f, v1, white));

        // Subtle dark apron shoulder under curbs to hide any terrain gap
        float shoulderW = railDist + 0.8f;
        Vec3 shColor = (td.theme.id == 2) ? Vec3(0.14f, 0.15f, 0.22f) : Vec3(0.32f, 0.30f, 0.27f);
        Vec3 sL0 = s0.pos - s0.right * shoulderW - s0.up * 0.06f;
        Vec3 sL1 = s1.pos - s1.right * shoulderW - s1.up * 0.06f;
        Vec3 sR0 = s0.pos + s0.right * shoulderW - s0.up * 0.06f;
        Vec3 sR1 = s1.pos + s1.right * shoulderW - s1.up * 0.06f;
        pushQuad(propSolidMesh, makeV(sL0, s0.up, 0, 0, shColor),
                                makeV(rL0 - s0.up * 0.03f, s0.up, 1, 0, shColor),
                                makeV(rL1 - s1.up * 0.03f, s1.up, 1, 1, shColor),
                                makeV(sL1, s1.up, 0, 1, shColor));
        pushQuad(propSolidMesh, makeV(rR0 - s0.up * 0.03f, s0.up, 0, 0, shColor),
                                makeV(sR0, s0.up, 1, 0, shColor),
                                makeV(sR1, s1.up, 1, 1, shColor),
                                makeV(rR1 - s1.up * 0.03f, s1.up, 0, 1, shColor));

        // Rumble curbs (slightly raised along both edges, emphasized visually)
        float cv0 = s0.s / 6.5f;
        float cv1 = (j == 0 ? td.totalLength : s1.s) / 6.5f;
        for (int side = -1; side <= 1; side += 2) {
            Vec3 in0 = s0.pos + s0.right * (side * roadHW);
            Vec3 out0 = s0.pos + s0.right * (side * (roadHW + curbW)) + s0.up * curbH;
            Vec3 in1 = s1.pos + s1.right * (side * roadHW);
            Vec3 out1 = s1.pos + s1.right * (side * (roadHW + curbW)) + s1.up * curbH;
            if (side < 0) {
                pushQuad(curbMesh, makeV(out0, s0.up, 0, cv0, white),
                                   makeV(in0, s0.up, 1, cv0, white),
                                   makeV(in1, s1.up, 1, cv1, white),
                                   makeV(out1, s1.up, 0, cv1, white));
            } else {
                pushQuad(curbMesh, makeV(in0, s0.up, 0, cv0, white),
                                   makeV(out0, s0.up, 1, cv0, white),
                                   makeV(out1, s1.up, 1, cv1, white),
                                   makeV(in1, s1.up, 0, cv1, white));
            }
        }

        // Guardrails on both sides
        float rv0 = s0.s / 14.0f;
        float rv1 = (j == 0 ? td.totalLength : s1.s) / 14.0f;
        for (int side = -1; side <= 1; side += 2) {
            Vec3 b0 = s0.pos + s0.right * (side * railDist);
            Vec3 b1 = s1.pos + s1.right * (side * railDist);
            Vec3 top0 = b0 + s0.up * 1.05f;
            Vec3 top1 = b1 + s1.up * 1.05f;
            Vec3 bot0 = b0 + s0.up * 0.25f;
            Vec3 bot1 = b1 + s1.up * 0.25f;
            Vec3 nIn = -s0.right * static_cast<float>(side);
            if (side < 0) {
                pushQuad(railMesh, makeV(bot1, nIn, rv1, 0, white),
                                   makeV(bot0, nIn, rv0, 0, white),
                                   makeV(top0, nIn, rv0, 1, white),
                                   makeV(top1, nIn, rv1, 1, white));
            } else {
                pushQuad(railMesh, makeV(bot0, nIn, rv0, 0, white),
                                   makeV(bot1, nIn, rv1, 0, white),
                                   makeV(top1, nIn, rv1, 1, white),
                                   makeV(top0, nIn, rv0, 1, white));
            }
            // Support posts every 3 segments
            if (i % 3 == 0) {
                Vec3 postCol(0.32f, 0.34f, 0.38f);
                Vec3 postPos = b0 + s0.right * (side * 0.14f) + s0.up * 0.52f;
                addOrientedBox(propSolidMesh, postPos, s0.right, s0.up, s0.tangent,
                               {0.10f, 0.58f, 0.10f}, postCol);
            }
        }
    }

    // Checkered Start / Finish Line slightly above road
    {
        const auto& s0 = td.samples[0];
        const auto& s1 = td.samples[1];
        Vec3 lift = Vec3(0, 0.03f, 0);
        pushQuad(startMesh,
                 makeV(s0.pos - s0.right * roadHW + lift, s0.up, 0, 0, white),
                 makeV(s0.pos + s0.right * roadHW + lift, s0.up, 1, 0, white),
                 makeV(s1.pos + s1.right * roadHW + lift, s1.up, 1, 1, white),
                 makeV(s1.pos - s1.right * roadHW + lift, s1.up, 0, 1, white));
    }

    // Start / Finish Overhead Gantry
    {
        const auto& sf = td.samples[0];
        td.gantryForward = sf.tangent;
        Vec3 gantryBaseCol(0.18f, 0.20f, 0.24f);
        Vec3 bannerCol = (td.theme.id == 2) ? Vec3(0.06f, 0.85f, 0.96f) : td.theme.curbA;

        // Twin support towers
        for (int side = -1; side <= 1; side += 2) {
            Vec3 p = sf.pos + sf.right * (side * (railDist + 0.9f)) + sf.up * 4.5f;
            addOrientedBox(propSolidMesh, p, sf.right, sf.up, sf.tangent,
                           {0.75f, 4.6f, 0.95f}, gantryBaseCol);
            // Accent stripe
            addOrientedBox(propSolidMesh, p + sf.up * 2.2f, sf.right, sf.up, sf.tangent,
                           {0.79f, 0.45f, 0.99f}, bannerCol);
        }
        // Main bridge span
        Vec3 topPos = sf.pos + sf.up * 8.4f;
        addOrientedBox(propSolidMesh, topPos, sf.right, sf.up, sf.tangent,
                       {railDist + 1.8f, 1.05f, 1.25f}, gantryBaseCol);
        // Header stripe
        addOrientedBox(propSolidMesh, topPos + sf.up * 0.45f - sf.tangent * 1.28f, sf.right, sf.up, sf.tangent,
                       {railDist + 0.4f, 0.42f, 0.08f}, bannerCol);
        addOrientedBox(propSolidMesh, topPos + sf.up * 0.45f + sf.tangent * 1.28f, sf.right, sf.up, sf.tangent,
                       {railDist + 0.4f, 0.42f, 0.08f}, bannerCol);

        // 5 Countdown light housing pods
        for (int k = 0; k < 5; ++k) {
            float xOff = (static_cast<float>(k) - 2.0f) * 2.2f;
            Vec3 podPos = sf.pos + sf.right * xOff + sf.up * 6.85f - sf.tangent * 0.6f;
            addOrientedBox(propSolidMesh, podPos, sf.right, sf.up, sf.tangent,
                           {0.62f, 0.65f, 0.32f}, {0.06f, 0.07f, 0.09f});
            td.gantryLightPositions[k] = sf.pos + sf.right * xOff + sf.up * 6.85f - sf.tangent * 0.95f;
        }
    }

    // Grandstands along the main straight
    {
        for (int g = 0; g < 2; ++g) {
            int sampleIdx = (g == 0) ? 4 : numSamples - 10;
            const auto& sp = td.samples[sampleIdx];
            float side = (g == 0) ? 1.0f : -1.0f;
            Vec3 base = sp.pos + sp.right * (side * (railDist + 9.5f));
            // Stepped concrete tiers
            for (int tier = 0; tier < 4; ++tier) {
                Vec3 tierPos = base + sp.right * (side * tier * 2.1f) + Vec3(0, 0.9f + tier * 1.35f, 0);
                Vec3 seatCol = (tier % 2 == 0) ? Vec3(0.82f, 0.22f, 0.22f) : Vec3(0.92f, 0.92f, 0.94f);
                if (td.theme.id == 2) seatCol = (tier % 2 == 0) ? Vec3(0.14f, 0.72f, 0.92f) : Vec3(0.24f, 0.22f, 0.34f);
                addOrientedBox(propSolidMesh, tierPos, sp.right, Vec3(0, 1, 0), sp.tangent,
                               {1.2f, 0.75f + tier * 0.5f, 19.0f}, seatCol);
            }
            // Roof canopy
            Vec3 roofPos = base + sp.right * (side * 3.0f) + Vec3(0, 8.8f, 0);
            addOrientedBox(propSolidMesh, roofPos, sp.right, Vec3(0, 1, 0), sp.tangent,
                           {5.6f, 0.35f, 20.5f}, {0.90f, 0.92f, 0.95f});
            // Roof pillars
            for (int p = -1; p <= 1; ++p) {
                Vec3 pil = base + sp.right * (side * 6.5f) + sp.tangent * (p * 18.0f) + Vec3(0, 4.4f, 0);
                addOrientedBox(propSolidMesh, pil, sp.right, Vec3(0, 1, 0), sp.tangent,
                               {0.35f, 4.4f, 0.35f}, {0.26f, 0.28f, 0.32f});
            }
        }
    }

    // Distance/lighting arches around the circuit
    for (int i = 55; i < numSamples - 25; i += 88) {
        const auto& sp = td.samples[i];
        Vec3 pillarCol = (td.theme.id == 2) ? Vec3(0.16f, 0.18f, 0.26f) : Vec3(0.92f, 0.93f, 0.95f);
        Vec3 glowCol = (td.theme.id == 2)
            ? ((i % 2 == 0) ? Vec3(0.08f, 0.96f, 1.0f) : Vec3(1.0f, 0.18f, 0.68f))
            : td.theme.curbA;

        for (int side = -1; side <= 1; side += 2) {
            Vec3 p = sp.pos + sp.right * (side * (railDist + 0.8f)) + sp.up * 3.8f;
            addOrientedBox(propSolidMesh, p, sp.right, sp.up, sp.tangent,
                           {0.42f, 3.8f, 0.42f}, pillarCol);
        }
        Vec3 beam = sp.pos + sp.up * 7.5f;
        addOrientedBox(propSolidMesh, beam, sp.right, sp.up, sp.tangent,
                       {railDist + 1.2f, 0.55f, 0.48f}, pillarCol);
        addOrientedBox(emissiveMesh, beam - sp.up * 0.42f, sp.right, sp.up, sp.tangent,
                       {railDist + 0.2f, 0.16f, 0.52f}, glowCol);
    }

    // Corner chevron signs (visual turn cues on outside of sharp bends!)
    for (int i = 0; i < numSamples; i += 3) {
        const auto& sp = td.samples[i];
        if (std::fabs(sp.curvature) > 0.0115f) {
            // Outside of curve is opposite the curvature sign
            float side = (sp.curvature > 0.0f) ? -1.0f : 1.0f;
            Vec3 p = sp.pos + sp.right * (side * (railDist + 0.9f)) + sp.up * 1.45f;
            Vec3 boardCol = (td.theme.id == 2) ? Vec3(0.95f, 0.18f, 0.68f) : Vec3(0.96f, 0.72f, 0.08f);
            addOrientedBox(propSolidMesh, p, sp.right, sp.up, sp.tangent,
                           {0.10f, 0.55f, 0.95f}, {0.10f, 0.10f, 0.12f});
            addOrientedBox(emissiveMesh, p - sp.right * (side * 0.08f), sp.right, sp.up, sp.tangent,
                           {0.06f, 0.36f, 0.70f}, boardCol);
        }
    }

    // Lamp posts flanking the circuit
    for (int i = 10; i < numSamples; i += 14) {
        const auto& sp = td.samples[i];
        for (int side = -1; side <= 1; side += 2) {
            if (td.theme.id != 2 && (i / 14 + side) % 2 != 0) continue; // alternate in daylight
            Vec3 base = sp.pos + sp.right * (side * (railDist + 1.2f));
            addOrientedBox(propSolidMesh, base + Vec3(0, 3.4f, 0), sp.right, Vec3(0, 1, 0), sp.tangent,
                           {0.14f, 3.4f, 0.14f}, {0.26f, 0.28f, 0.32f});
            Vec3 arm = base + Vec3(0, 6.7f, 0) - sp.right * (side * 1.1f);
            addOrientedBox(propSolidMesh, arm, sp.right, Vec3(0, 1, 0), sp.tangent,
                           {1.2f, 0.10f, 0.12f}, {0.26f, 0.28f, 0.32f});
            Vec3 lampCol = (td.theme.id == 2)
                ? Vec3(0.75f, 0.92f, 1.0f)
                : Vec3(1.0f, 0.90f, 0.68f);
            addOrientedBox(emissiveMesh, arm - sp.right * (side * 0.85f) - Vec3(0, 0.15f, 0),
                           sp.right, Vec3(0, 1, 0), sp.tangent, {0.36f, 0.12f, 0.26f}, lampCol);
        }
    }

    // 4. Sculpted Terrain Mesh (sinks gently underneath the track corridor so zero z-fighting!)
    MeshData terrainMesh;
    terrainMesh.texture = TextureKind::Terrain;
    terrainMesh.material = MaterialKind::Matte;
    terrainMesh.roughness = 0.94f;
    terrainMesh.castsShadow = false;

    const float pad = 260.0f;
    const float tMinX = td.minX - pad, tMaxX = td.maxX + pad;
    const float tMinZ = td.minZ - pad, tMaxZ = td.maxZ + pad;
    const int gridN = 128;

    std::vector<float> heightGrid((gridN + 1) * (gridN + 1), 0.0f);
    std::vector<Vec3> posGrid((gridN + 1) * (gridN + 1));

    for (int gz = 0; gz <= gridN; ++gz) {
        float vz = static_cast<float>(gz) / gridN;
        float wz = lerpf(tMinZ, tMaxZ, vz);
        for (int gx = 0; gx <= gridN; ++gx) {
            float vx = static_cast<float>(gx) / gridN;
            float wx = lerpf(tMinX, tMaxX, vx);
            Vec3 p(wx, 0.0f, wz);
            TrackQuery q = td.queryClosest(p, -1);
            float dist = std::sqrt(q.distSq);

            float roadY = q.pos.y;
            float hillNoise = fbm(wx * 0.008f + 13.7f, wz * 0.008f + 4.2f, 4);
            float detailNoise = fbm(wx * 0.032f, wz * 0.032f, 2) - 0.5f;

            float h = roadY - 0.45f;
            if (dist > td.barrierHalfWidth + 1.5f) {
                float blend = smoothstepf(td.barrierHalfWidth + 1.5f, td.barrierHalfWidth + 55.0f, dist);
                if (td.theme.id == 0) {
                    // Coastal: gentle hills inland, dropping to turquoise sea on far western edge
                    float hill = roadY - 0.8f + (hillNoise - 0.30f) * 38.0f + detailNoise * 3.0f;
                    float coastDrop = smoothstepf(td.minX - 18.0f, td.minX - 130.0f, wx) * -14.0f;
                    h = lerpf(roadY - 0.45f, hill + coastDrop, blend);
                } else if (td.theme.id == 1) {
                    // Alpine: dramatic mountain peaks surrounding the pass
                    float ridge = roadY + 2.0f + std::pow(hillNoise, 1.35f) * 82.0f + detailNoise * 5.0f;
                    h = lerpf(roadY - 0.45f, ridge, blend);
                } else {
                    // Neon Harbor: flat waterfront piers dropping to dark bay water
                    float drop = smoothstepf(td.barrierHalfWidth + 12.0f, td.barrierHalfWidth + 55.0f, dist);
                    h = lerpf(roadY - 0.45f, -5.0f + hillNoise * 3.0f, drop * 0.72f);
                }
            } else {
                // Keep tightly hugged just beneath road and shoulder
                h = roadY - 0.45f;
            }

            size_t idx = gz * (gridN + 1) + gx;
            heightGrid[idx] = h;
            posGrid[idx] = {wx, h, wz};
        }
    }

    // Build terrain triangles with smooth finite-difference normals
    terrainMesh.vertices.reserve((gridN + 1) * (gridN + 1));
    for (int gz = 0; gz <= gridN; ++gz) {
        for (int gx = 0; gx <= gridN; ++gx) {
            int xl = std::max(0, gx - 1), xr = std::min(gridN, gx + 1);
            int zd = std::max(0, gz - 1), zu = std::min(gridN, gz + 1);
            Vec3 dx = posGrid[gz * (gridN + 1) + xr] - posGrid[gz * (gridN + 1) + xl];
            Vec3 dz = posGrid[zu * (gridN + 1) + gx] - posGrid[zd * (gridN + 1) + gx];
            Vec3 n = normalize(cross(dz, dx));
            if (n.y < 0.0f) n = -n;

            Vec3 p = posGrid[gz * (gridN + 1) + gx];
            Vec3 col(1.0f, 1.0f, 1.0f);
            // Sandy beach transition near water level on coast track
            if (td.theme.id == 0 && p.y < -1.0f) {
                float sand = smoothstepf(-0.4f, -3.5f, p.y);
                col = lerp(white, Vec3(1.18f, 1.05f, 0.72f), sand);
            }
            // Snow-dusted alpine peaks
            if (td.theme.id == 1 && p.y > 40.0f) {
                float snow = smoothstepf(40.0f, 62.0f, p.y);
                col = lerp(white, Vec3(2.2f, 2.25f, 2.35f), snow);
            }
            terrainMesh.vertices.push_back(makeV(p, n, p.x * 0.018f, p.z * 0.018f, col));
        }
    }
    terrainMesh.indices.reserve(gridN * gridN * 6);
    for (int gz = 0; gz < gridN; ++gz) {
        for (int gx = 0; gx < gridN; ++gx) {
            uint32_t a = gz * (gridN + 1) + gx;
            uint32_t b = a + 1;
            uint32_t c = a + (gridN + 1) + 1;
            uint32_t d = a + (gridN + 1);
            terrainMesh.indices.push_back(a);
            terrainMesh.indices.push_back(d);
            terrainMesh.indices.push_back(b);
            terrainMesh.indices.push_back(b);
            terrainMesh.indices.push_back(d);
            terrainMesh.indices.push_back(c);
        }
    }

    // 5. Environment props (trees, boulders, city towers) placed cleanly off-track!
    Rng rng(0xA1E70001u + static_cast<uint32_t>(td.index) * 997u);

    auto terrainHeightAt = [&](float wx, float wz) -> float {
        float u = clampf((wx - tMinX) / (tMaxX - tMinX), 0.0f, 0.9999f) * gridN;
        float v = clampf((wz - tMinZ) / (tMaxZ - tMinZ), 0.0f, 0.9999f) * gridN;
        int ix = static_cast<int>(u), iz = static_cast<int>(v);
        float fx = u - ix, fz = v - iz;
        float h00 = heightGrid[iz * (gridN + 1) + ix];
        float h10 = heightGrid[iz * (gridN + 1) + ix + 1];
        float h01 = heightGrid[(iz + 1) * (gridN + 1) + ix];
        float h11 = heightGrid[(iz + 1) * (gridN + 1) + ix + 1];
        return lerpf(lerpf(h00, h10, fx), lerpf(h01, h11, fx), fz);
    };

    const int treeCount = (td.theme.id == 2) ? 95 : 220;
    for (int t = 0; t < treeCount; ++t) {
        float wx = rng.range(tMinX + 40.0f, tMaxX - 40.0f);
        float wz = rng.range(tMinZ + 40.0f, tMaxZ - 40.0f);
        TrackQuery q = td.queryClosest({wx, 0.0f, wz}, -1);
        float dist = std::sqrt(q.distSq);
        if (dist < td.barrierHalfWidth + 11.0f || dist > 210.0f) continue;

        float wy = terrainHeightAt(wx, wz);
        if (wy < td.theme.waterLevel + 1.2f) continue;

        if (td.theme.id == 2) {
            // Neon Harbor skyline towers & illuminated windows
            float w = rng.range(7.0f, 18.0f);
            float d = rng.range(7.0f, 18.0f);
            float h = rng.range(24.0f, 92.0f);
            Vec3 bCol(rng.range(0.08f, 0.14f), rng.range(0.09f, 0.16f), rng.range(0.14f, 0.24f));
            Vec3 base(wx, wy + h * 0.5f - 1.5f, wz);
            addOrientedBox(propSolidMesh, base, Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1),
                           {w * 0.5f, h * 0.5f, d * 0.5f}, bCol);
            Vec3 neon = (t % 3 == 0) ? Vec3(0.08f, 0.94f, 1.0f)
                      : (t % 3 == 1) ? Vec3(1.0f, 0.20f, 0.66f)
                                     : Vec3(0.98f, 0.72f, 0.24f);
            // Glowing rooftop crown
            addOrientedBox(emissiveMesh, {wx, wy + h - 2.0f, wz},
                           Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1),
                           {w * 0.52f, 0.45f, d * 0.52f}, neon);
            // Vertical neon accent stripe
            addOrientedBox(emissiveMesh, {wx + w * 0.51f, wy + h * 0.5f, wz},
                           Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1),
                           {0.12f, h * 0.42f, 0.35f}, neon);
        } else {
            // Trees (layered pine conifers & broadleaf silhouettes)
            float sc = rng.range(0.85f, 1.65f);
            Vec3 trunkCol(0.32f, 0.22f, 0.14f);
            addCylinder(propSolidMesh, {wx, wy - 0.3f, wz}, 0.45f * sc, 0.28f * sc, 3.8f * sc, 6, trunkCol);

            float hueShift = rng.range(-0.04f, 0.05f);
            Vec3 leafDark = (td.theme.id == 1)
                ? Vec3(0.08f + hueShift, 0.24f + hueShift, 0.14f)
                : Vec3(0.14f + hueShift, 0.36f + hueShift, 0.13f);
            Vec3 leafLight = (td.theme.id == 1)
                ? Vec3(0.15f + hueShift, 0.36f + hueShift, 0.22f)
                : Vec3(0.28f + hueShift, 0.52f + hueShift, 0.18f);

            addCone(foliageMesh, {wx, wy + 2.8f * sc, wz}, 3.1f * sc, 5.4f * sc, 7, leafDark, leafLight);
            addCone(foliageMesh, {wx, wy + 5.6f * sc, wz}, 2.4f * sc, 4.8f * sc, 7, leafDark, leafLight);
            addCone(foliageMesh, {wx, wy + 8.0f * sc, wz}, 1.55f * sc, 3.8f * sc, 7, leafDark, leafLight);
        }
    }

    // Coastal / alpine boulders
    if (td.theme.id != 2) {
        for (int b = 0; b < 55; ++b) {
            float wx = rng.range(tMinX + 60.0f, tMaxX - 60.0f);
            float wz = rng.range(tMinZ + 60.0f, tMaxZ - 60.0f);
            TrackQuery q = td.queryClosest({wx, 0.0f, wz}, -1);
            if (std::sqrt(q.distSq) < td.barrierHalfWidth + 8.0f) continue;
            float wy = terrainHeightAt(wx, wz);
            float r = rng.range(1.6f, 4.6f);
            float ang = rng.range(0.0f, kTwoPi);
            Vec3 rAxis(std::cos(ang), 0.0f, std::sin(ang));
            Vec3 fAxis(-std::sin(ang), 0.0f, std::cos(ang));
            Vec3 col = (td.theme.id == 0) ? Vec3(0.58f, 0.52f, 0.44f) : Vec3(0.46f, 0.48f, 0.52f);
            addOrientedBox(propSolidMesh, {wx, wy + r * 0.35f, wz}, rAxis, Vec3(0, 1, 0), fAxis,
                           {r * 1.1f, r * 0.65f, r * 0.85f}, col);
        }
    }

    // Water plane mesh (rendered last with animated wave shader in renderer)
    MeshData waterMesh;
    waterMesh.texture = TextureKind::Water;
    waterMesh.material = MaterialKind::Glass;
    waterMesh.castsShadow = false;
    waterMesh.receivesShadow = false;
    waterMesh.roughness = 0.08f;
    waterMesh.metallic = 0.2f;
    {
        float wl = td.theme.waterLevel;
        float wPad = 1400.0f;
        Vec3 n(0, 1, 0);
        pushQuad(waterMesh,
                 makeV({tMinX - wPad, wl, tMinZ - wPad}, n, 0, 0, white),
                 makeV({tMinX - wPad, wl, tMaxZ + wPad}, n, 0, 40, white),
                 makeV({tMaxX + wPad, wl, tMaxZ + wPad}, n, 40, 40, white),
                 makeV({tMaxX + wPad, wl, tMinZ - wPad}, n, 40, 0, white));
    }

    td.staticMeshes.push_back(std::move(terrainMesh));
    td.staticMeshes.push_back(std::move(roadMesh));
    td.staticMeshes.push_back(std::move(startMesh));
    td.staticMeshes.push_back(std::move(curbMesh));
    td.staticMeshes.push_back(std::move(railMesh));
    td.staticMeshes.push_back(std::move(propSolidMesh));
    td.staticMeshes.push_back(std::move(foliageMesh));
    td.staticMeshes.push_back(std::move(emissiveMesh));
    td.staticMeshes.push_back(std::move(waterMesh));

    return td;
}

} // namespace apex
