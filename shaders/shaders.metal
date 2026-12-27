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

inline float2 hash22(float2 p) {
    float3 p3 = fract(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Smooth cellular F2-F1 ridge web mimicking intersecting refracted light sheets
inline float causticWeb(float2 p, float t) {
    float2 n = floor(p);
    float2 f = fract(p);
    float f1 = 8.0f;
    float f2 = 8.0f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float2 g = float2(float(i), float(j));
            float2 h = hash22(n + g);
            float2 o = 0.5f + 0.42f * sin(t * 0.95f + 6.2831853f * h);
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    float edge = sqrt(f2) - sqrt(f1);
    return pow(clamp(1.0f - edge * 1.48f, 0.0f, 1.0f), 3.3f);
}

// Dual-layer domain-warped chromatic water caustics projected along refracted sun rays
inline float3 evaluateWaterCaustics(float2 worldXZ,
                                    float3 sunDir,
                                    float depth,
                                    float time) {
    float3 sunRefr = refract(-normalize(sunDir), float3(0.0f, 1.0f, 0.0f), 0.75f);
    float2 sunProj = sunRefr.xz / max(-sunRefr.y, 0.28f);
    float2 baseP = worldXZ + sunProj * depth;

    // Gentle orbital wave warp so filaments drift organically without tiling
    float2 warp = float2(
        sin(baseP.y * 0.24f + time * 0.72f) + 0.5f * cos(baseP.x * 0.19f - time * 0.58f),
        cos(baseP.x * 0.22f - time * 0.65f) + 0.5f * sin(baseP.y * 0.27f + time * 0.52f)
    ) * 0.55f;

    float2 pA = (baseP + warp) * 0.145f;
    // Rotate secondary layer ~37 deg for non-repeating interference nodes
    float2 pB = float2(
        baseP.x * 0.7986f - baseP.y * 0.6018f,
        baseP.x * 0.6018f + baseP.y * 0.7986f
    );
    pB = (pB - warp * 0.65f) * 0.225f + float2(11.7f, 4.3f);

    // Subtle chromatic dispersion along refracted sun direction
    float2 disp = normalize(sunProj + float2(1e-4f, 0.0f)) * 0.032f;
    float cR = causticWeb(pA + disp, time);
    float cG = causticWeb(pA, time);
    float cB = causticWeb(pA - disp, time);
    float c2 = causticWeb(pB, -time * 0.78f);

    float3 primary = float3(cR, cG, cB);
    float3 nodes = primary * c2 * 1.15f;
    return clamp(primary * 0.62f + float3(c2) * 0.34f + nodes, 0.0f, 1.85f);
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

    // Animated glistening water surface with refracted chromatic caustics!
    if (texKind == 6) {
        float t = frame.cameraPos.w;
        float night = frame.groundAmbient.w;
        float2 p = in.worldPos.xz * 0.055f;
        float w1 = sin(p.x * 2.1f + t * 1.4f + cos(p.y * 1.7f - t * 0.9f));
        float w2 = cos(p.y * 2.6f - t * 1.2f + sin(p.x * 1.9f + t * 1.1f));
        float w3 = sin((p.x * 1.5f - p.y * 1.8f) * 2.4f + t * 2.1f) * 0.45f;
        float3 wN = normalize(float3((w1 + w3) * 0.085f, 1.0f, (w2 - w3) * 0.085f));
        float NdotV_w = max(dot(wN, V), 0.0f);
        float fresnel = pow(1.0f - NdotV_w, 4.0f);
        float3 refl = evaluateSky(reflect(-V, wN), frame);
        float3 H = normalize(L + V);
        float spec = pow(max(dot(wN, H), 0.0f), 140.0f) * 2.2f;

        // Project chromatic caustics onto a virtual shallow subsurface layer under the waves
        float3 viewRefr = refract(-V, wN, 0.75f);
        float virtualDepth = 2.8f;
        float2 refrXZ = in.worldPos.xz + viewRefr.xz * (virtualDepth / max(-viewRefr.y, 0.25f));
        float3 caustics = evaluateWaterCaustics(refrXZ, L, virtualDepth, t);
        float causticFade = exp(-dist * 0.0042f) * (1.0f - clamp(fresnel * 1.15f, 0.0f, 1.0f));
        float3 causticTint = mix(
            frame.sunColor.rgb * float3(0.72f, 1.05f, 1.18f),
            float3(0.32f, 0.72f, 1.0f),
            night
        );
        float causticStrength = mix(0.68f, 0.30f, night) * causticFade;

        // Deeper optical water tint + crisp sun-glint boost where caustic filaments converge
        float3 baseWater = albedo * (0.50f + 0.50f * max(dot(wN, L), 0.0f));
        float3 subsurface = baseWater + causticTint * caustics * causticStrength;
        float3 col = mix(subsurface, refl, clamp(0.18f + fresnel * 0.78f, 0.0f, 0.92f));
        float crestGlint = dot(caustics, float3(0.333f)) * 0.45f;
        col += frame.sunColor.rgb * (spec * (1.0f + crestGlint));

        float fogAmt = 1.0f - exp(-pow(dist * frame.sunColor.w * 0.78f, 2.0f));
        col = mix(col, frame.fogColor.rgb, clamp(fogAmt, 0.0f, 1.0f));
        col = acesToneMap(col * frame.screenParams.w);
        return float4(col, 0.92f);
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

    // Environment sky reflection & Fresnel rim (makes GT cars & windshields look gorgeous!)
    float3 reflDir = reflect(-V, N);
    float3 envRefl = evaluateSky(reflDir, frame);
    float fresnel = pow(1.0f - NdotV, (matKind == 3 ? 2.5f : 4.2f));
    float reflAmt = 0.0f;
    if (matKind == 2) reflAmt = 0.14f + fresnel * 0.58f;       // Car paint clearcoat
    else if (matKind == 3) reflAmt = 0.35f + fresnel * 0.60f;  // Tinted glass
    else if (matKind == 4) reflAmt = 0.25f + fresnel * 0.48f;  // Alloy metal/rails
    else if (matKind == 1) reflAmt = fresnel * (night > 0.4f ? 0.22f : 0.09f); // Road grazing sheen

    float3 col = ambient + diffuse + specular + envRefl * reflAmt;

    // Subtle cool rim light at night for car readability in Neon Harbor
    if (night > 0.4f && (matKind == 2 || matKind == 4)) {
        col += float3(0.18f, 0.72f, 0.98f) * fresnel * 0.45f * night;
    }

    // Foliage gentle backlit wrap
    if (matKind == 6) {
        float wrap = clamp(dot(N, L) * 0.5f + 0.5f, 0.0f, 1.0f);
        col += albedo * frame.sunColor.rgb * wrap * 0.16f * shadow;
    }

    // Submerged seabed & wet shoreline water caustics projected from world waterLevel
    float waterLevel = frame.fogColor.w;
    float subDepth = waterLevel - in.worldPos.y;
    if (subDepth > -0.55f && matKind != 2 && matKind != 3) {
        float cDistFade = exp(-dist * 0.0045f);
        float upMask = clamp(N.y, 0.0f, 1.0f);
        float lightMask = max(NdotL, 0.18f) * shadow;
        float3 cTint = mix(
            frame.sunColor.rgb * float3(0.70f, 1.06f, 1.20f),
            float3(0.28f, 0.68f, 1.0f),
            night
        );
        if (subDepth > 0.0f) {
            // Beer-Lambert optical absorption (red fades fastest underwater)
            float3 absorb = exp(-subDepth * float3(0.42f, 0.15f, 0.07f));
            col *= mix(float3(1.0f), absorb, smoothstep(0.0f, 1.2f, subDepth));
            float depthFade = smoothstep(0.0f, 0.35f, subDepth) * exp(-subDepth * 0.14f);
            float3 caustics = evaluateWaterCaustics(in.worldPos.xz, L, subDepth, frame.cameraPos.w);
            col += cTint * caustics * (mix(0.88f, 0.36f, night) * depthFade * upMask * lightMask * cDistFade);
        } else {
            // Subtle wet darkening & gentle lapping caustic sheen along banks right above waterline
            float wetMask = smoothstep(-0.55f, 0.0f, subDepth);
            col *= mix(1.0f, 0.72f, wetMask);
            float3 caustics = evaluateWaterCaustics(in.worldPos.xz, L, 0.15f, frame.cameraPos.w);
            col += cTint * caustics * (mix(0.18f, 0.08f, night) * wetMask * upMask * lightMask * cDistFade);
        }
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
