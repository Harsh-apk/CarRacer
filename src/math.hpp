#pragma once

#include <cmath>
#include <algorithm>
#include <cstdint>

namespace apex {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float dampf(float current, float target, float lambda, float dt) {
    return lerpf(current, target, 1.0f - std::exp(-lambda * dt));
}

inline float wrapAngle(float a) {
    while (a > kPi) a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;
    return a;
}

struct Vec2 {
    float x = 0.0f, y = 0.0f;
    Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline Vec3 operator*(float s, const Vec3& v) { return {v.x * s, v.y * s, v.z * s}; }

inline float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float lengthSq(const Vec3& v) { return dot(v, v); }
inline float length(const Vec3& v) { return std::sqrt(lengthSq(v)); }

inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return (l > 1e-6f) ? (v / l) : Vec3(0.0f, 1.0f, 0.0f);
}

inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) {
    return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t)};
}

inline Vec3 damp(const Vec3& current, const Vec3& target, float lambda, float dt) {
    float f = 1.0f - std::exp(-lambda * dt);
    return lerp(current, target, f);
}

struct alignas(16) Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    Vec4() = default;
    constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(const Vec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
};

// Column-major 4x4 matrix matching Metal float4x4 layout exactly.
struct alignas(16) Mat4 {
    float m[16] = {};

    static Mat4 identity() {
        Mat4 r;
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
        return r;
    }

    static Mat4 translation(const Vec3& t) {
        Mat4 r = identity();
        r.m[12] = t.x;
        r.m[13] = t.y;
        r.m[14] = t.z;
        return r;
    }

    static Mat4 scale(const Vec3& s) {
        Mat4 r;
        r.m[0] = s.x;
        r.m[5] = s.y;
        r.m[10] = s.z;
        r.m[15] = 1.0f;
        return r;
    }

    static Mat4 rotationX(float a) {
        Mat4 r = identity();
        float c = std::cos(a), s = std::sin(a);
        r.m[5] = c;  r.m[6] = s;
        r.m[9] = -s; r.m[10] = c;
        return r;
    }

    static Mat4 rotationY(float a) {
        Mat4 r = identity();
        float c = std::cos(a), s = std::sin(a);
        r.m[0] = c; r.m[2] = -s;
        r.m[8] = s; r.m[10] = c;
        return r;
    }

    static Mat4 rotationZ(float a) {
        Mat4 r = identity();
        float c = std::cos(a), s = std::sin(a);
        r.m[0] = c;  r.m[1] = s;
        r.m[4] = -s; r.m[5] = c;
        return r;
    }

    // Orthonormal basis matrix: +X = right, +Y = up, +Z = forward (so car facing +Z matches directly).
    static Mat4 fromBasis(const Vec3& right, const Vec3& up, const Vec3& forward, const Vec3& pos) {
        Mat4 r = identity();
        r.m[0] = right.x;   r.m[1] = right.y;   r.m[2] = right.z;
        r.m[4] = up.x;      r.m[5] = up.y;      r.m[6] = up.z;
        r.m[8] = forward.x; r.m[9] = forward.y; r.m[10] = forward.z;
        r.m[12] = pos.x;    r.m[13] = pos.y;    r.m[14] = pos.z;
        return r;
    }

    // Right-handed perspective projection for Metal NDC depth [0, 1].
    static Mat4 perspective(float fovYRad, float aspect, float zNear, float zFar) {
        float ys = 1.0f / std::tan(fovYRad * 0.5f);
        float xs = ys / std::max(aspect, 0.001f);
        float zs = zFar / (zNear - zFar);
        Mat4 r;
        r.m[0] = xs;
        r.m[5] = ys;
        r.m[10] = zs;
        r.m[11] = -1.0f;
        r.m[14] = zNear * zs;
        return r;
    }

    // Right-handed orthographic projection for Metal NDC depth [0, 1].
    static Mat4 ortho(float left, float right, float bottom, float top, float zNear, float zFar) {
        Mat4 r = identity();
        r.m[0] = 2.0f / (right - left);
        r.m[5] = 2.0f / (top - bottom);
        r.m[10] = 1.0f / (zNear - zFar);
        r.m[12] = (left + right) / (left - right);
        r.m[13] = (bottom + top) / (bottom - top);
        r.m[14] = zNear / (zNear - zFar);
        return r;
    }

    // Right-handed lookAt (camera looks down -Z in view space).
    static Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& upHint) {
        Vec3 f = normalize(target - eye);
        Vec3 s = normalize(cross(f, upHint));
        Vec3 u = cross(s, f);

        Mat4 r = identity();
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;
        r.m[12] = -dot(s, eye);
        r.m[13] = -dot(u, eye);
        r.m[14] = dot(f, eye);
        return r;
    }

    Mat4 operator*(const Mat4& b) const {
        Mat4 r;
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += m[k * 4 + row] * b.m[col * 4 + k];
                }
                r.m[col * 4 + row] = sum;
            }
        }
        return r;
    }

    Vec3 transformPoint(const Vec3& p) const {
        return {
            m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]
        };
    }

    Vec3 transformDir(const Vec3& d) const {
        return {
            m[0] * d.x + m[4] * d.y + m[8]  * d.z,
            m[1] * d.x + m[5] * d.y + m[9]  * d.z,
            m[2] * d.x + m[6] * d.y + m[10] * d.z
        };
    }
};

// Simple deterministic fast PRNG (xorshift32).
struct Rng {
    uint32_t state;
    explicit Rng(uint32_t seed = 0x9E3779B9u) : state(seed ? seed : 1u) {}
    uint32_t nextU32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }
    float next01() {
        return static_cast<float>(nextU32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    }
    float range(float lo, float hi) {
        return lo + (hi - lo) * next01();
    }
};

} // namespace apex
