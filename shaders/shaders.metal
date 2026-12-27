#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 pos [[attribute(0)]];
    float3 nrm [[attribute(1)]];
    float2 uv  [[attribute(2)]];
    float4 col [[attribute(3)]];
};

struct ParticleVertexIn {
    float3 pos [[attribute(0)]];
    float2 uv  [[attribute(1)]];
    float4 col [[attribute(2)]];
};

struct FrameUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4x4 lightViewProj;
    float4 cameraPos;      // xyz = pos, w = time
    float4 sunDir;         // xyz = toward sun, w = sunIntensity
    float4 sunColor;       // rgb, w = fogDensity
    float4 skyZenith;      // rgb, w = trackThemeId
    float4 skyHorizon;     // rgb, w = boostVignette
    float4 groundAmbient;  // rgb, w = nightFactor
    float4 fogColor;       // rgb, w = waterLevel
    float4 screenParams;   // x = width, y = height, z = speedNorm, w = exposure
};

struct ObjectUniforms {
    float4x4 model;
    float4 tint;       // rgb multiplier, w = emissiveBoost
    float4 matParams;  // x = roughness, y = metallic, z = clearcoat, w = materialKind
    float4 uvScale;    // x = uScale, y = vScale, z = receivesShadow, w = texKind
};

// --- Tone mapping ---
inline float3 acesToneMap(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

inline float noise2(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0f, 0.0f));
    float c = hash21(i + float2(0.0f, 1.0f));
    float d = hash21(i + float2(1.0f, 1.0f));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Directional Fresnel rim lighting: blends sun-backlit scattering, sky-hemisphere silhouette
// separation, night neon readability, and per-material edge sharpness.
inline float3 evaluateFresnelRim(float3 N,
                                 float3 V,
                                 float3 L,
                                 float3 albedo,
                                 float metallic,
                                 float roughness,
                                 float shadow,
                                 float dist,
                                 int matKind,
                                 constant FrameUniforms& frame) {
    float NdotV = clamp(dot(N, V), 0.0f, 1.0f);
    float night = frame.groundAmbient.w;
    float boost = frame.skyHorizon.w;
    float distFade = exp(-dist * 0.0022f);

    // Per-material Fresnel exponent & intensity
    float rimPow = 4.0f;
    float rimAmp = 0.0f;
    float edgeLo = 0.14f;
    float edgeHi = 0.88f;
    if (matKind == 2) {        // Car paint clearcoat: crisp sculpted automotive silhouette
        rimPow = mix(3.0f, 3.6f, roughness);
        rimAmp = 0.62f;
        edgeLo = 0.10f;
        edgeHi = 0.82f;
    } else if (matKind == 3) { // Glass: sleek wide grazing reflection rim
        rimPow = 2.6f;
        rimAmp = 0.48f;
        edgeLo = 0.08f;
        edgeHi = 0.85f;
    } else if (matKind == 4) { // Alloy metal / guardrails: sharp metallic edge glint
        rimPow = 3.8f;
        rimAmp = 0.44f;
        edgeLo = 0.14f;
        edgeHi = 0.86f;
    } else if (matKind == 6) { // Foliage: soft backlit translucent sun rim
        rimPow = 2.8f;
        rimAmp = 0.34f;
        edgeLo = 0.12f;
        edgeHi = 0.90f;
    } else if (matKind == 0) { // Matte rocks / curbs / props: subtle atmospheric edge lift
        rimPow = 4.6f;
        rimAmp = 0.14f;
        edgeLo = 0.22f;
        edgeHi = 0.92f;
    } else if (matKind == 1) { // Asphalt: restrained grazing horizon sheen
        rimPow = 5.0f;
        rimAmp = 0.08f;
        edgeLo = 0.28f;
        edgeHi = 0.94f;
    } else {
        return float3(0.0f);
    }

    float fres = pow(1.0f - NdotV, rimPow);
    float rimMask = smoothstep(edgeLo, edgeHi, fres);

    // Sun-backlit directional wrap (peaks when rim edge catches sun from behind/side)
    float viewOppSun = clamp(dot(-V, L) * 0.5f + 0.5f, 0.0f, 1.0f);
    float sideSun = clamp(dot(N, L) * 0.35f + 0.65f, 0.0f, 1.0f);
    float sunRimWeight = pow(viewOppSun, 2.0f) * sideSun * mix(0.32f, 1.0f, shadow);
    float3 sunRimCol = frame.sunColor.rgb * (1.0f - night * 0.45f) * (1.15f * sunRimWeight);

    // Cool sky-hemisphere silhouette fill (keeps upper curves separated from background)
    float skyUp = smoothstep(-0.18f, 0.78f, N.y);
    float3 skyRimCol = mix(frame.skyHorizon.rgb, frame.skyZenith.rgb, 0.42f)
                     * mix(0.28f, 0.72f, skyUp)
                     * mix(0.62f, 0.48f, night);

    float3 rimColor = sunRimCol + skyRimCol;

    // Tint metallic & foliage rims naturally
    if (matKind == 4) {
        rimColor *= mix(float3(1.0f), albedo * 1.18f + float3(0.08f), metallic * 0.55f);
    } else if (matKind == 6) {
        rimColor = mix(rimColor, albedo * frame.sunColor.rgb * 1.25f, 0.65f);
    }

    // Night readability neon-cyan rim on cars & alloy metal (Neon Harbor)
    if (night > 0.2f && (matKind == 2 || matKind == 4)) {
        float3 neonRim = mix(float3(0.16f, 0.76f, 1.0f), frame.skyHorizon.rgb, 0.20f);
        float nightWeight = smoothstep(0.2f, 0.85f, night) * mix(0.45f, 1.0f, skyUp);
        rimColor += neonRim * (0.72f * nightWeight);
    }

    // Subtle energized rim pulse on cars/trim while nitro boosting
    if (boost > 0.02f && (matKind == 2 || matKind == 4)) {
        float3 boostTint = mix(float3(0.16f, 0.82f, 1.0f), float3(1.0f, 0.55f, 0.18f), 0.35f);
        rimColor += boostTint * (boost * 0.22f);
    }

    return rimColor * (rimMask * rimAmp * distFade);
}

inline float3 evaluateSky(float3 dir, constant FrameUniforms& frame) {
    float3 d = normalize(dir);
    float h = clamp(d.y, 0.0f, 1.0f);
    float horizonPow = pow(1.0f - h, 2.2f);
    float3 sky = mix(frame.skyZenith.rgb, frame.skyHorizon.rgb, horizonPow);

    // Subtle below-horizon bounce
    if (d.y < 0.0f) {
        sky = mix(frame.skyHorizon.rgb, frame.groundAmbient.rgb, clamp(-d.y * 5.0f, 0.0f, 1.0f));
    }

    // Sun disc + Mie atmospheric halo
    float3 sDir = normalize(frame.sunDir.xyz);
    float sunDot = max(dot(d, sDir), 0.0f);
    float halo = pow(sunDot, 10.0f) * 0.45f + pow(sunDot, 64.0f) * 0.55f;
    float disc = smoothstep(0.9982f, 0.9993f, sunDot);
    sky += frame.sunColor.rgb * (halo * 0.85f + disc * 3.8f);

    // Soft animated clouds
    if (d.y > 0.04f) {
        float2 cloudUV = d.xz / (d.y + 0.16f) * 1.45f + float2(frame.cameraPos.w * 0.012f, 0.0f);
        float c1 = noise2(cloudUV);
        float c2 = noise2(cloudUV * 2.3f + float2(3.1f, 7.4f));
        float cloud = smoothstep(0.48f, 0.80f, c1 * 0.65f + c2 * 0.35f);
        float fade = smoothstep(0.04f, 0.25f, d.y) * smoothstep(0.95f, 0.55f, d.y);
        float3 cloudCol = mix(frame.skyHorizon.rgb * 1.1f, frame.sunColor.rgb * 1.15f, pow(sunDot, 2.0f) * 0.6f + 0.2f);
        float cloudAlpha = cloud * fade * (0.42f * (1.0f - frame.groundAmbient.w * 0.55f));
        sky = mix(sky, cloudCol, cloudAlpha);
    }

    // Twinkling stars in Neon Harbor twilight
    if (frame.groundAmbient.w > 0.4f && d.y > 0.08f) {
        float2 starCell = floor(d.xz / (d.y + 0.2f) * 90.0f);
        float rnd = hash21(starCell);
        if (rnd > 0.992f) {
            float twinkle = 0.6f + 0.4f * sin(frame.cameraPos.w * 3.5f + rnd * 120.0f);
            float starMask = smoothstep(0.08f, 0.45f, d.y);
            sky += float3(0.85f, 0.90f, 1.0f) * (starMask * twinkle * 1.4f * frame.groundAmbient.w);
        }
    }

    return sky;
}

// ============================================================
// 1. Sky Dome Pass (Fullscreen Triangle)
// ============================================================
struct SkyOut {
    float4 pos [[position]];
    float2 ndc;
};

vertex SkyOut sky_vertex(uint vid [[vertex_id]]) {
    const float2 verts[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f)
    };
    SkyOut out;
    out.pos = float4(verts[vid], 0.9999f, 1.0f);
    out.ndc = verts[vid];
    return out;
}

fragment float4 sky_fragment(SkyOut in [[stage_in]],
                             constant FrameUniforms& frame [[buffer(0)]]) {
    float4 farPt = frame.invViewProj * float4(in.ndc, 1.0f, 1.0f);
    float3 worldDir = normalize(farPt.xyz / farPt.w - frame.cameraPos.xyz);
    float3 col = evaluateSky(worldDir, frame);
    col = acesToneMap(col * frame.screenParams.w);
    return float4(col, 1.0f);
}

// ============================================================
// 2. Shadow Map Pass
// ============================================================
struct ShadowOut {
    float4 pos [[position]];
};

vertex ShadowOut shadow_vertex(VertexIn in [[stage_in]],
                               constant FrameUniforms& frame [[buffer(1)]],
                               constant ObjectUniforms& obj [[buffer(2)]]) {
    float4 wp = obj.model * float4(in.pos, 1.0f);
    ShadowOut out;
    out.pos = frame.lightViewProj * wp;
    return out;
}

// ============================================================
// 3. Main 3D Scene Pass
// ============================================================
struct SceneOut {
    float4 pos [[position]];
    float3 worldPos;
    float3 worldNormal;
    float2 uv;
    float4 color;
    float4 lightSpacePos;
};

vertex SceneOut scene_vertex(VertexIn in [[stage_in]],
                             constant FrameUniforms& frame [[buffer(1)]],
                             constant ObjectUniforms& obj [[buffer(2)]]) {
    float4 wp = obj.model * float4(in.pos, 1.0f);
    float3 wn = normalize((obj.model * float4(in.nrm, 0.0f)).xyz);

    SceneOut out;
    out.pos = frame.viewProj * wp;
    out.worldPos = wp.xyz;
    out.worldNormal = wn;
    out.uv = in.uv * obj.uvScale.xy;
    out.color = in.col;
    out.lightSpacePos = frame.lightViewProj * wp;
    return out;
}

inline float sampleShadowPCF(float4 lightSpacePos,
                             depth2d<float> shadowMap,
                             sampler shadowSampler,
                             float bias) {
    float3 ndc = lightSpacePos.xyz / max(lightSpacePos.w, 1e-5f);
    float2 uv = float2(ndc.x * 0.5f + 0.5f, -ndc.y * 0.5f + 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || ndc.z < 0.0f || ndc.z > 1.0f) {
        return 1.0f;
    }
    float depth = ndc.z - bias;
    float2 texel = float2(1.0f / float(shadowMap.get_width()), 1.0f / float(shadowMap.get_height()));
    float sum = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            sum += shadowMap.sample_compare(shadowSampler, uv + float2(x, y) * texel, depth);
        }
    }
    return sum / 9.0f;
}

fragment float4 scene_fragment(SceneOut in [[stage_in]],
                               constant FrameUniforms& frame [[buffer(1)]],
                               constant ObjectUniforms& obj [[buffer(2)]],
                               texture2d<float> albedoTex [[texture(0)]],
                               depth2d<float> shadowMap [[texture(1)]],
                               sampler texSampler [[sampler(0)]],
                               sampler shadowSampler [[sampler(1)]]) {
    float3 V = normalize(frame.cameraPos.xyz - in.worldPos);
    float3 N = normalize(in.worldNormal);
    float3 L = normalize(frame.sunDir.xyz);
    float dist = length(frame.cameraPos.xyz - in.worldPos);

    int matKind = int(obj.matParams.w + 0.5f);
    int texKind = int(obj.uvScale.w + 0.5f);
    float roughness = clamp(obj.matParams.x, 0.04f, 1.0f);
    float metallic = clamp(obj.matParams.y, 0.0f, 1.0f);
    float clearcoat = obj.matParams.z;

    float4 texSample = albedoTex.sample(texSampler, in.uv);
    float3 albedo = texSample.rgb * in.color.rgb * obj.tint.rgb;

    // Animated glistening water surface!
    if (texKind == 6) {
        float t = frame.cameraPos.w;
        float2 p = in.worldPos.xz * 0.055f;
        float w1 = sin(p.x * 2.1f + t * 1.4f + cos(p.y * 1.7f - t * 0.9f));
        float w2 = cos(p.y * 2.6f - t * 1.2f + sin(p.x * 1.9f + t * 1.1f));
        float3 wN = normalize(float3(w1 * 0.08f, 1.0f, w2 * 0.08f));
        float fresnel = pow(1.0f - max(dot(wN, V), 0.0f), 4.0f);
        float3 refl = evaluateSky(reflect(-V, wN), frame);
        float3 H = normalize(L + V);
        float spec = pow(max(dot(wN, H), 0.0f), 140.0f) * 2.2f;
        float3 baseWater = albedo * (0.55f + 0.45f * max(dot(wN, L), 0.0f));
        float3 col = mix(baseWater, refl, clamp(0.18f + fresnel * 0.78f, 0.0f, 0.92f));
        col += frame.sunColor.rgb * spec;

        float fogAmt = 1.0f - exp(-pow(dist * frame.sunColor.w * 0.78f, 2.0f));
        col = mix(col, frame.fogColor.rgb, clamp(fogAmt, 0.0f, 1.0f));
        col = acesToneMap(col * frame.screenParams.w);
        return float4(col, 0.94f);
    }

    // Pure emissive (headlights, brake lights, neon trims, countdown pods, flames)
    if (matKind == 5) {
        float3 em = albedo * obj.tint.w;
        float fogAmt = 1.0f - exp(-pow(dist * frame.sunColor.w * 0.55f, 2.0f));
        em = mix(em, frame.fogColor.rgb * 0.8f, clamp(fogAmt * 0.6f, 0.0f, 1.0f));
        float3 mapped = acesToneMap(em * frame.screenParams.w);
        return float4(mapped, obj.tint.a);
    }

    // Shadow term (soft 3x3 PCF)
    float shadow = 1.0f;
    if (obj.uvScale.z > 0.5f) {
        float NdotLRaw = dot(N, L);
        float bias = clamp(0.0022f * (1.0f - max(NdotLRaw, 0.0f)) + 0.0007f, 0.0006f, 0.0045f);
        shadow = sampleShadowPCF(in.lightSpacePos, shadowMap, shadowSampler, bias);
    }

    float NdotL = max(dot(N, L), 0.0f);
    float NdotV = max(dot(N, V), 0.0f);
    float3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0f);

    // Hemisphere ambient lighting (warm horizon/ground bounce + sky top)
    float hemi = N.y * 0.5f + 0.5f;
    float night = frame.groundAmbient.w;
    float3 skyAmb = mix(frame.skyHorizon.rgb, frame.skyZenith.rgb, 0.55f) * mix(0.62f, 0.42f, night);
    float3 ambient = mix(frame.groundAmbient.rgb * 1.1f, skyAmb, hemi) * albedo;

    // Diffuse sunlight
    float sunScale = frame.sunDir.w * (1.0f - night * 0.45f);
    float3 diffuse = albedo * (1.0f - metallic * 0.65f) * frame.sunColor.rgb * NdotL * shadow * sunScale;

    // Glossy specular highlight (car paint, asphalt sheen, glass, metal)
    float shininess = mix(180.0f, 12.0f, roughness * roughness);
    float specStrength = mix(0.06f, 0.85f, metallic) + (matKind == 1 ? 0.22f : 0.0f) + clearcoat * 0.72f;
    float specPow = pow(NdotH, shininess) * specStrength;
    float3 specTint = mix(float3(1.0f), albedo, metallic);
    float3 specular = specTint * frame.sunColor.rgb * specPow * shadow * max(NdotL, 0.08f) * 1.5f;

    // Environment sky reflection & directional Fresnel rim lighting
    float3 reflDir = reflect(-V, N);
    float3 envRefl = evaluateSky(reflDir, frame);
    float fresnel = pow(1.0f - NdotV, (matKind == 3 ? 2.5f : 4.2f));
    float reflAmt = 0.0f;
    if (matKind == 2) reflAmt = 0.14f + fresnel * 0.58f;       // Car paint clearcoat
    else if (matKind == 3) reflAmt = 0.35f + fresnel * 0.60f;  // Tinted glass
    else if (matKind == 4) reflAmt = 0.25f + fresnel * 0.48f;  // Alloy metal/rails
    else if (matKind == 1) reflAmt = fresnel * (night > 0.4f ? 0.22f : 0.09f); // Road grazing sheen

    float3 rimLight = evaluateFresnelRim(N, V, L, albedo, metallic, roughness, shadow, dist, matKind, frame);
    float3 col = ambient + diffuse + specular + envRefl * reflAmt + rimLight;

    // Foliage gentle backlit wrap
    if (matKind == 6) {
        float wrap = clamp(dot(N, L) * 0.5f + 0.5f, 0.0f, 1.0f);
        col += albedo * frame.sunColor.rgb * wrap * 0.16f * shadow;
    }

    // Exponential squared atmospheric fog + subtle sun inscatter
    float fogAmt = 1.0f - exp(-pow(dist * frame.sunColor.w, 1.75f));
    float sunInscatter = pow(max(dot(-V, L), 0.0f), 6.0f) * 0.25f * (1.0f - night * 0.7f);
    float3 fogCol = frame.fogColor.rgb + frame.sunColor.rgb * sunInscatter;
    col = mix(col, fogCol, clamp(fogAmt, 0.0f, 0.92f));

    col = acesToneMap(col * frame.screenParams.w);
    return float4(col, in.color.a * obj.tint.a);
}

// ============================================================
// 4. Particles & Skid Marks Pass
// ============================================================
struct ParticleOut {
    float4 pos [[position]];
    float2 uv;
    float4 col;
};

vertex ParticleOut particle_vertex(ParticleVertexIn in [[stage_in]],
                                   constant FrameUniforms& frame [[buffer(1)]]) {
    ParticleOut out;
    out.pos = frame.viewProj * float4(in.pos, 1.0f);
    out.uv = in.uv;
    out.col = in.col;
    return out;
}

fragment float4 particle_fragment(ParticleOut in [[stage_in]]) {
    float2 d = in.uv * 2.0f - 1.0f;
    float r2 = dot(d, d);
    if (r2 > 1.0f) discard_fragment();
    float soft = pow(1.0f - r2, 1.8f);
    return float4(in.col.rgb, in.col.a * soft);
}

fragment float4 skid_fragment(ParticleOut in [[stage_in]]) {
    return in.col;
}

// ============================================================
// 5. Screen-Space Nitro Speed Vignette
// ============================================================
fragment float4 vignette_fragment(SkyOut in [[stage_in]],
                                  constant FrameUniforms& frame [[buffer(0)]]) {
    float boost = frame.skyHorizon.w;
    float speed = frame.screenParams.z;
    if (boost < 0.01f && speed < 0.55f) discard_fragment();

    float2 p = in.ndc;
    float r = length(p);
    float ang = atan2(p.y, p.x);

    // Radial speed lines near screen edges
    float streak = pow(max(0.0f, sin(ang * 38.0f + frame.cameraPos.w * 26.0f)), 10.0f);
    float edgeMask = smoothstep(0.55f, 1.25f, r);
    float lineAlpha = streak * edgeMask * (boost * 0.24f + max(0.0f, speed - 0.65f) * 0.14f);

    // Subtle cyan/orange nitro edge tint
    float vig = smoothstep(0.62f, 1.38f, r) * boost * 0.26f;
    float3 col = mix(float3(0.12f, 0.78f, 1.0f), float3(1.0f, 0.52f, 0.15f), 0.35f + 0.35f * sin(ang * 2.0f));
    return float4(col, clamp(lineAlpha + vig, 0.0f, 0.42f));
}
