#include "car_mesh.hpp"
#include <cmath>

namespace apex {

namespace {

inline Vertex cv(const Vec3& p, const Vec3& n, const Vec3& c = {1, 1, 1}) {
    return {p.x, p.y, p.z, n.x, n.y, n.z, 0.5f, 0.5f, c.x, c.y, c.z, 1.0f};
}

void pushBox(MeshData& m, const Vec3& center, const Vec3& half, const Vec3& c = {1, 1, 1}) {
    Vec3 x(half.x, 0, 0), y(0, half.y, 0), z(0, 0, half.z);
    Vec3 p000 = center - x - y - z, p100 = center + x - y - z;
    Vec3 p110 = center + x + y - z, p010 = center - x + y - z;
    Vec3 p001 = center - x - y + z, p101 = center + x - y + z;
    Vec3 p111 = center + x + y + z, p011 = center - x + y + z;

    auto quad = [&](const Vec3& a, const Vec3& b, const Vec3& c_, const Vec3& d, const Vec3& n) {
        uint32_t base = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back(cv(a, n, c));
        m.vertices.push_back(cv(b, n, c));
        m.vertices.push_back(cv(c_, n, c));
        m.vertices.push_back(cv(d, n, c));
        m.indices.push_back(base);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 2);
        m.indices.push_back(base);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 3);
    };

    quad(p001, p101, p111, p011, {0, 0, 1});
    quad(p100, p000, p010, p110, {0, 0, -1});
    quad(p101, p100, p110, p111, {1, 0, 0});
    quad(p000, p001, p011, p010, {-1, 0, 0});
    quad(p011, p111, p110, p010, {0, 1, 0});
    quad(p000, p100, p101, p001, {0, -1, 0});
}

// Tapered 8-vertex loft section (for sleek hood, cockpit, fenders)
void pushPrism(MeshData& m, float zBack, float zFront,
               float wBotBack, float wTopBack, float yBotBack, float yTopBack,
               float wBotFront, float wTopFront, float yBotFront, float yTopFront,
               const Vec3& col = {1, 1, 1}) {
    Vec3 blb{-wBotBack,  yBotBack,  zBack};
    Vec3 brb{ wBotBack,  yBotBack,  zBack};
    Vec3 trb{ wTopBack,  yTopBack,  zBack};
    Vec3 tlb{-wTopBack,  yTopBack,  zBack};

    Vec3 blf{-wBotFront, yBotFront, zFront};
    Vec3 brf{ wBotFront, yBotFront, zFront};
    Vec3 trf{ wTopFront, yTopFront, zFront};
    Vec3 tlf{-wTopFront, yTopFront, zFront};

    auto face = [&](const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) {
        Vec3 n = normalize(cross(b - a, c - a));
        uint32_t base = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back(cv(a, n, col));
        m.vertices.push_back(cv(b, n, col));
        m.vertices.push_back(cv(c, n, col));
        m.vertices.push_back(cv(d, n, col));
        m.indices.push_back(base);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 2);
        m.indices.push_back(base);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 3);
    };

    face(tlf, trf, trb, tlb); // Top
    face(blb, brb, brf, blf); // Bottom
    face(blf, brf, trf, tlf); // Front (+Z)
    face(brb, blb, tlb, trb); // Back (-Z)
    face(brf, brb, trb, trf); // Right (+X)
    face(blb, blf, tlf, tlb); // Left (-X)
}

void pushWheelCylinderX(MeshData& m, float radius, float halfWidth, int segs,
                        bool withCaps, const Vec3& col) {
    for (int i = 0; i < segs; ++i) {
        float a0 = (static_cast<float>(i) / segs) * kTwoPi;
        float a1 = (static_cast<float>(i + 1) / segs) * kTwoPi;
        Vec3 n0(0, std::cos(a0), std::sin(a0));
        Vec3 n1(0, std::cos(a1), std::sin(a1));
        Vec3 p0(-halfWidth, n0.y * radius, n0.z * radius);
        Vec3 p1( halfWidth, n0.y * radius, n0.z * radius);
        Vec3 p2( halfWidth, n1.y * radius, n1.z * radius);
        Vec3 p3(-halfWidth, n1.y * radius, n1.z * radius);

        uint32_t base = static_cast<uint32_t>(m.vertices.size());
        m.vertices.push_back(cv(p0, n0, col));
        m.vertices.push_back(cv(p1, n0, col));
        m.vertices.push_back(cv(p2, n1, col));
        m.vertices.push_back(cv(p3, n1, col));
        m.indices.push_back(base);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 2);
        m.indices.push_back(base);
        m.indices.push_back(base + 2);
        m.indices.push_back(base + 3);

        if (withCaps) {
            // Left cap (-X)
            uint32_t bc = static_cast<uint32_t>(m.vertices.size());
            Vec3 cL(-halfWidth, 0, 0);
            m.vertices.push_back(cv(cL, {-1, 0, 0}, col));
            m.vertices.push_back(cv(p3, {-1, 0, 0}, col));
            m.vertices.push_back(cv(p0, {-1, 0, 0}, col));
            m.indices.push_back(bc);
            m.indices.push_back(bc + 1);
            m.indices.push_back(bc + 2);
            // Right cap (+X)
            uint32_t br = static_cast<uint32_t>(m.vertices.size());
            Vec3 cR(halfWidth, 0, 0);
            m.vertices.push_back(cv(cR, {1, 0, 0}, col));
            m.vertices.push_back(cv(p1, {1, 0, 0}, col));
            m.vertices.push_back(cv(p2, {1, 0, 0}, col));
            m.indices.push_back(br);
            m.indices.push_back(br + 1);
            m.indices.push_back(br + 2);
        }
    }
}

} // namespace

CarMeshSet buildCarMeshSet() {
    CarMeshSet cms;

    // Materials
    cms.body.material = MaterialKind::CarPaint;
    cms.body.roughness = 0.22f;
    cms.body.metallic = 0.45f;
    cms.body.clearcoat = 1.0f;

    cms.accent.material = MaterialKind::CarPaint;
    cms.accent.roughness = 0.24f;
    cms.accent.metallic = 0.38f;
    cms.accent.clearcoat = 1.0f;

    cms.darkTrim.material = MaterialKind::Matte;
    cms.darkTrim.roughness = 0.62f;
    cms.darkTrim.metallic = 0.18f;

    cms.glass.material = MaterialKind::Glass;
    cms.glass.roughness = 0.08f;
    cms.glass.metallic = 0.60f;
    cms.glass.clearcoat = 1.0f;

    cms.headlights.material = MaterialKind::Emissive;
    cms.headlights.castsShadow = false;
    cms.headlights.receivesShadow = false;
    cms.headlights.emissive = 1.8f;

    cms.brakeLights.material = MaterialKind::Emissive;
    cms.brakeLights.castsShadow = false;
    cms.brakeLights.receivesShadow = false;
    cms.brakeLights.emissive = 1.2f;

    cms.wheelTire.material = MaterialKind::Matte;
    cms.wheelTire.roughness = 0.85f;
    cms.wheelTire.metallic = 0.05f;

    cms.wheelRim.material = MaterialKind::Metal;
    cms.wheelRim.roughness = 0.22f;
    cms.wheelRim.metallic = 0.92f;

    cms.flame.material = MaterialKind::Emissive;
    cms.flame.castsShadow = false;
    cms.flame.receivesShadow = false;
    cms.flame.emissive = 2.4f;

    // --- GT Supercar sculpted chassis (forward = +Z, length ~4.6m, width ~2.05m) ---

    // 1. Main lower body tub
    pushPrism(cms.body, -2.28f, -1.25f, 1.02f, 0.98f, 0.24f, 0.86f, 1.04f, 0.98f, 0.24f, 0.84f);
    pushPrism(cms.body, -1.25f,  0.90f, 1.02f, 0.96f, 0.24f, 0.80f, 1.03f, 0.96f, 0.22f, 0.78f);
    // Low aggressive nose wedge
    pushPrism(cms.body,  0.90f,  2.26f, 1.03f, 0.94f, 0.22f, 0.78f, 0.90f, 0.82f, 0.20f, 0.46f);
    // Sculpted rear deck fastback behind cabin
    pushPrism(cms.body, -2.18f, -0.58f, 0.86f, 0.70f, 0.80f, 0.92f, 0.82f, 0.66f, 0.78f, 1.18f);
    // Muscular front & rear wheel arch haunches
    for (float side : {-1.0f, 1.0f}) {
        pushBox(cms.body, {side * 0.98f, 0.56f,  1.34f}, {0.13f, 0.24f, 0.58f});
        pushBox(cms.body, {side * 1.01f, 0.62f, -1.32f}, {0.15f, 0.27f, 0.62f});
    }
    // Roof crown cap
    pushPrism(cms.body, -0.60f, 0.35f, 0.66f, 0.58f, 1.16f, 1.24f, 0.64f, 0.56f, 1.15f, 1.23f);

    // 2. Accent livery (twin racing stripes + wing endplates + mirror caps)
    for (float sx : {-0.17f, 0.17f}) {
        pushPrism(cms.accent,  0.92f,  2.20f, 0.11f, 0.11f, 0.76f, 0.80f, 0.10f, 0.10f, 0.46f, 0.49f);
        pushBox(cms.accent, {sx, 1.25f, -0.12f}, {0.09f, 0.015f, 0.46f});
    }
    // Hood stripe offset fix: place stripes side-by-side cleanly
    // Remove centered prism & re-add pair cleanly
    cms.accent.vertices.clear();
    cms.accent.indices.clear();
    for (float sx : {-0.18f, 0.18f}) {
        pushBox(cms.accent, {sx, 0.64f, 1.54f}, {0.09f, 0.02f, 0.68f});
        pushBox(cms.accent, {sx, 1.245f, -0.12f}, {0.09f, 0.018f, 0.46f});
        pushBox(cms.accent, {sx, 0.90f, -1.85f}, {0.09f, 0.02f, 0.32f});
    }
    // Side mirror caps
    for (float side : {-1.0f, 1.0f}) {
        pushBox(cms.accent, {side * 0.96f, 0.90f, 0.48f}, {0.13f, 0.055f, 0.10f});
        // GT wing endplates
        pushBox(cms.accent, {side * 1.06f, 1.22f, -2.05f}, {0.03f, 0.22f, 0.28f});
    }

    // 3. Dark trim: underbody, front splitter, side skirts, rear diffuser, GT wing blade, struts
    Vec3 carbon(0.08f, 0.09f, 0.11f);
    pushBox(cms.darkTrim, {0, 0.19f, 0.0f}, {0.98f, 0.06f, 2.26f}, carbon); // undertray
    pushBox(cms.darkTrim, {0, 0.18f, 2.28f}, {1.06f, 0.035f, 0.20f}, carbon); // front splitter
    pushBox(cms.darkTrim, {0, 0.22f, -2.26f}, {0.96f, 0.10f, 0.18f}, carbon); // rear diffuser
    // Rear diffuser vertical fins
    for (float fx : {-0.55f, -0.22f, 0.22f, 0.55f}) {
        pushBox(cms.darkTrim, {fx, 0.22f, -2.36f}, {0.03f, 0.09f, 0.12f}, carbon);
    }
    // Front intake grille
    pushBox(cms.darkTrim, {0, 0.32f, 2.26f}, {0.68f, 0.11f, 0.05f}, {0.04f, 0.04f, 0.05f});
    // Side skirts + side intake vents
    for (float side : {-1.0f, 1.0f}) {
        pushBox(cms.darkTrim, {side * 1.06f, 0.20f, 0.0f}, {0.07f, 0.04f, 1.38f}, carbon);
        pushBox(cms.darkTrim, {side * 0.99f, 0.56f, -0.35f}, {0.05f, 0.16f, 0.34f}, {0.04f, 0.04f, 0.05f});
        // Exhaust twin tips
        pushBox(cms.darkTrim, {side * 0.36f, 0.28f, -2.36f}, {0.08f, 0.08f, 0.12f}, {0.42f, 0.44f, 0.48f});
    }
    // Tall GT Rear Wing blade & twin uprights
    pushBox(cms.darkTrim, {0, 1.24f, -2.06f}, {1.06f, 0.035f, 0.24f}, carbon);
    for (float side : {-0.46f, 0.46f}) {
        pushBox(cms.darkTrim, {side, 1.02f, -2.00f}, {0.04f, 0.22f, 0.12f}, carbon);
    }

    // 4. Tinted reflective cockpit canopy glass
    Vec3 glassCol(0.08f, 0.14f, 0.22f);
    pushPrism(cms.glass, -0.64f, 0.96f, 0.80f, 0.62f, 0.79f, 1.17f, 0.82f, 0.62f, 0.74f, 0.79f, glassCol);
    pushPrism(cms.glass, -1.25f, -0.58f, 0.76f, 0.62f, 0.82f, 0.90f, 0.76f, 0.60f, 0.80f, 1.16f, glassCol);

    // 5. Headlights (crisp aggressive LED blades)
    for (float side : {-1.0f, 1.0f}) {
        pushBox(cms.headlights, {side * 0.68f, 0.46f, 2.24f}, {0.22f, 0.055f, 0.06f}, {1.0f, 0.96f, 0.84f});
    }

    // 6. Brake / Tail light bar
    pushBox(cms.brakeLights, {0.0f, 0.64f, -2.29f}, {0.84f, 0.05f, 0.05f}, {1.0f, 0.08f, 0.06f});

    // 7. Wheel tire & metallic alloy rim (centered at origin; spun/steered in renderer)
    pushWheelCylinderX(cms.wheelTire, 0.37f, 0.17f, 18, true, {0.09f, 0.09f, 0.10f});
    pushWheelCylinderX(cms.wheelRim, 0.24f, 0.18f, 12, true, {0.72f, 0.75f, 0.80f});
    // 5-spoke rim relief bars
    for (int sp = 0; sp < 5; ++sp) {
        float a = (static_cast<float>(sp) / 5.0f) * kTwoPi;
        Vec3 dir(0.0f, std::cos(a), std::sin(a));
        Vec3 pCenter = dir * 0.12f;
        pushBox(cms.wheelRim, {0.18f, pCenter.y, pCenter.z}, {0.025f, 0.032f, 0.032f}, {0.92f, 0.94f, 0.98f});
        pushBox(cms.wheelRim, {-0.18f, pCenter.y, pCenter.z}, {0.025f, 0.032f, 0.032f}, {0.92f, 0.94f, 0.98f});
    }

    // 8. Nitro exhaust flame cone (pointing backward along -Z)
    {
        int segs = 10;
        float r = 0.14f, len = 1.15f;
        Vec3 tip(0, 0, -len);
        Vec3 baseCol(0.28f, 0.88f, 1.0f);
        Vec3 tipCol(1.0f, 0.56f, 0.12f);
        for (int i = 0; i < segs; ++i) {
            float a0 = (static_cast<float>(i) / segs) * kTwoPi;
            float a1 = (static_cast<float>(i + 1) / segs) * kTwoPi;
            Vec3 p0(std::cos(a0) * r, std::sin(a0) * r, 0.0f);
            Vec3 p1(std::cos(a1) * r, std::sin(a1) * r, 0.0f);
            Vec3 n = normalize(Vec3((std::cos(a0) + std::cos(a1)) * 0.5f, (std::sin(a0) + std::sin(a1)) * 0.5f, -0.25f));
            uint32_t base = static_cast<uint32_t>(cms.flame.vertices.size());
            cms.flame.vertices.push_back(cv(p0, n, baseCol));
            cms.flame.vertices.push_back(cv(p1, n, baseCol));
            cms.flame.vertices.push_back(cv(tip, n, tipCol));
            cms.flame.indices.push_back(base);
            cms.flame.indices.push_back(base + 1);
            cms.flame.indices.push_back(base + 2);
        }
    }

    return cms;
}

} // namespace apex
