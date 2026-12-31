#version 300 es

precision highp int;
precision highp float;
precision highp sampler2D;

// 0: Julia set, 1: Mandelbrot set, 2: Mandelbulb, 3: Weierbulb
#ifndef FRACTAL_TYPE
#define FRACTAL_TYPE 0
#endif

// 0: the derivative is a trinion, and its length is taken at the end
// 1: the derivative is a real number, and the length is taken at every step
// Reference: Vinicius da Silva et al., "Real-Time Rendering of Complex Fractals", 2021
#ifndef MANDELBULB_SDF_TYPE
#define MANDELBULB_SDF_TYPE 1
#endif

// ================ classes ================ //

// ---------------- camera ---------------- //

struct Camera {
    mat4 intrinsicMatrix;
    mat4 extrinsicMatrix;
};

// ---------------- application ---------------- //

struct App {
    uint frame;
    Camera camera;
};

// ---------------- primitives ---------------- //

struct Line {
    vec3 position;
    vec3 direction;
};

struct Sphere {
    vec3 position;
    float radius;
};

struct Plane {
    vec3 position;
    vec3 normal;
};

struct Intersection {
    vec3 position;
    bool intersected;
};

// ---------------- material ---------------- //

struct Material {
    uint type; // 0: diffuse, 1: rough plastic
    vec3 diffuseReflectance;
    float specularRoughness;
    float refractiveIndex;
};

// ---------------- lights ---------------- //

struct EnvironmentLight {
    vec3 radiance;
};

struct DirectionalLight {
    vec3 direction;
    vec3 irradiance;
    float angularRadius;
};

// ---------------- scene ---------------- //

struct Fractal {
    uint power;
    ivec2 lattice;
    vec4 constant;
    uint maxNumIterations;
    float escapeCriterion;
};

struct FractalObject {
    Fractal fractal;
    Material material;
};

struct PlaneObject {
    Plane plane;
    Material material;
};

struct Scene {
    Sphere boundingSphere;
    PlaneObject groundObject;
    FractalObject fractalObject;
    EnvironmentLight environmentLight;
    DirectionalLight directionalLight;
};

struct SceneIntersection {
    vec3 position;
    vec3 normal;
    int objectIndex; // -1: nothing, 0: ground object, 1: fractal object
};

// ---------------- path tracer ---------------- //

struct PathTracer {
    int maxDepth;
    int rrDepth;
};

struct DirectionSample {
    vec3 direction;
    vec3 weight;
};

// ---------------- cone tracer ---------------- //

struct ConeTracer {
    uint numSteps;
    float maxDistance;
    uint numDiffuseCones;
    uint numSpecularCones;
    float solidAngleScale;
    uint shadowTracingType;    // 0: sphere tracing, 1: fixed steps
    uint occlusionTracingType; // 0: sphere tracing, 1: fixed steps
};

// ---------------- sphere tracer ---------------- //

struct SphereTracer {
    uint maxNumIterations;
    float secondaryRayOffset;
    float convergenceSpreadRatio;
};

// ---------------- filter ---------------- //

struct GaussianFilter {
    float stddev;
};

// ---------------- config ---------------- //

struct Config {
    uint pathTracingType; // 0: exact path tracing, 1: approximate path tracing
    PathTracer pathTracer;
    ConeTracer coneTracer;
    SphereTracer sphereTracer;
    GaussianFilter reconstFilter;
};

// ---------------- samplers ---------------- //

struct SobolSampler {
    uint seed;
    uint index;
    uint dimension;
};

struct HammersleySampler {
    uint seed;
    uint index;
    uint dimension;
    uint numPoints;
};

// ================ variables ================ //

// ---------------- uniform ---------------- //

uniform App uApp;
uniform Scene uScene;
uniform Config uConfig;
uniform sampler2D uAccumulation;
uniform sampler2D uReflectance;

// ---------------- varying ---------------- //

layout(location = 0) out vec4 oFragColor;
layout(location = 1) out vec4 oAccColor;

// ================ functions ================ //

// ---------------- real ---------------- //

const float pi = radians(180.0f);
const float epsilon = exp2(-63.0f);

// 0⁰ = 1
// NOTE: Use the uint version only if r can be negative.
float rPow(float r, float n) { return n == 0.0f ? 1.0f : pow(r, n); }
float rPow(float r, uint n) {
    float p = 1.0f;
    for (uint i = 0u; i < n; ++i) {
        p *= r;
    }
    return p;
}

// 0 / 0 = 0
// NOTE: Use / unless 0 / 0 is possible.
float rDiv(float r1, float r2) { return r1 == 0.0f ? r1 : r1 / r2; }
vec2 rDiv(vec2 r1, float r2) { return mix(r1 / r2, r1, equal(r1, vec2(0.0f))); }
vec3 rDiv(vec3 r1, float r2) { return mix(r1 / r2, r1, equal(r1, vec3(0.0f))); }
vec4 rDiv(vec4 r1, float r2) { return mix(r1 / r2, r1, equal(r1, vec4(0.0f))); }

float rSqrt(float r) { return sqrt(max(r, 0.0f)); }

// atan(0, 0) = 0
float rACos(float r) { return acos(clamp(r, -1.0f, 1.0f)); }
float rASin(float r) { return asin(clamp(r, -1.0f, 1.0f)); }
float rATan(float r1, float r2) { return r2 == 0.0f && r1 == 0.0f ? 0.0f : atan(r1, r2); }

// 0 / 0 = 0
vec2 rNormalize(vec2 r) { return rDiv(r, length(r)); }
vec3 rNormalize(vec3 r) { return rDiv(r, length(r)); }
vec4 rNormalize(vec4 r) { return rDiv(r, length(r)); }

// ---------------- complex ---------------- //

vec2 cMul(vec2 c1, vec2 c2) { return vec2(c1.x * c2.x - c1.y * c2.y, c1.x * c2.y + c1.y * c2.x); }

vec2 cPow(vec2 c, uint n) {
    vec2 p = vec2(1.0f, 0.0f);
    for (uint i = 0u; i < n; ++i) {
        p = cMul(p, c);
    }
    return p;
}

vec2 cConj(vec2 c) { return vec2(c.x, -c.y); }
vec2 cInv(vec2 c) { return rDiv(cConj(c), dot(c, c)); }

vec2 cDiv(vec2 c1, vec2 c2) { return cMul(c1, cInv(c2)); }

vec2 cSqrt(vec2 c) {
    float a = rSqrt((length(c) + abs(c.x)) / 2.0f);
    float b = rDiv(c.y, a * 2.0f);
    return c.x >= 0.0f ? vec2(a, b) : c.y >= 0.0f ? vec2(b, a) : vec2(-b, -a);
}

// ---------------- trinion ---------------- //

vec3 tMul(vec3 t1, vec3 t2) {
    float r1 = length(t1);
    float r2 = length(t2);

    float a1 = rATan(t1.z, length(t1.xy));
    float a2 = rATan(t2.z, length(t2.xy));

    float b1 = rATan(t1.y, t1.x);
    float b2 = rATan(t2.y, t2.x);

    float r = r1 * r2;
    float a = a1 + a2;
    float b = b1 + b2;

    float x = r * cos(a) * cos(b);
    float y = r * cos(a) * sin(b);
    float z = r * sin(a);

    return vec3(x, y, z);
}

vec3 tPow(vec3 t, uint n) {
    float r = length(t);
    float a = rATan(t.z, length(t.xy));
    float b = rATan(t.y, t.x);

    r = rPow(r, float(n));
    a = a * float(n);
    b = b * float(n);

    float x = r * cos(a) * cos(b);
    float y = r * cos(a) * sin(b);
    float z = r * sin(a);

    return vec3(x, y, z);
}

// ---------------- quaternion ---------------- //

vec4 qMul(vec4 q1, vec4 q2) {
    return vec4(q1.x * q2.x - dot(q1.yzw, q2.yzw), q1.yzw * q2.x + q2.yzw * q1.x + cross(q1.yzw, q2.yzw));
}

vec4 qPow(vec4 q, uint n) {
    vec4 p = vec4(1.0f, vec3(0.0f));
    for (uint i = 0u; i < n; ++i) {
        p = qMul(p, q);
    }
    return p;
}

vec4 qConj(vec4 q) { return vec4(q.x, -q.yzw); }
vec4 qInv(vec4 q) { return rDiv(qConj(q), dot(q, q)); }

vec4 qDiv(vec4 q1, vec4 q2) { return qMul(q1, qInv(q2)); }

vec4 qSqrt(vec4 q) {
    float r = length(q.yzw);
    vec2 s = cSqrt(vec2(q.x, r));
    vec3 v = r == 0.0f ? vec3(1.0f, 0.0f, 0.0f) : q.yzw / r;
    return vec4(s.x, v * s.y);
}

// ---------------- riemann ---------------- //

// ζ = X / Y
struct Riemann {
    vec2 X;
    vec2 Y;
};

// ||ζ|| := √(|X|² + |Y|²)
float rLength(Riemann r) { return rSqrt(dot(r.X, r.X) + dot(r.Y, r.Y)); }

// ζ(v) = (x + i y) / (1 - z)
Riemann projectV1(vec3 v) { return Riemann(v.xy, vec2(1.0f - v.z, 0.0f)); }

// ζ(v) = (1 + z) / (x - i y)
Riemann projectV2(vec3 v) { return Riemann(vec2(1.0f + v.z, 0.0f), cConj(v.xy)); }

Riemann project(vec3 v) {
    Riemann r1 = projectV1(v);
    Riemann r2 = projectV2(v);
    if (rLength(r1) > rLength(r2))
        return r1;
    else
        return r2;
}

// v(ζ) = (2ζ, |ζ|² - 1) / (|ζ|² + 1)
vec3 unproject(Riemann r) {
    float A = dot(r.X, r.X);
    float B = dot(r.Y, r.Y);
    vec2 C = cMul(r.X, cConj(r.Y)) * 2.0f;
    float D = A - B;
    float E = A + B;
    return rDiv(vec3(C, D), E);
}

// ---------------- elliptic ---------------- //

// P(z) = (℘(z), ℘'(z)) = (X, Y) / Z
struct Elliptic {
    vec2 X;
    vec2 Y;
    vec2 Z;
};

// ||P|| := √(|X|² + |Y|² + |Z|²)
float eLength(Elliptic e) { return rSqrt(dot(e.X, e.X) + dot(e.Y, e.Y) + dot(e.Z, e.Z)); }

// P(-z) = (℘(z), -℘'(z))
Elliptic eNeg(Elliptic e) { return Elliptic(e.X, -e.Y, e.Z); }

// P / ||P||
Elliptic eNormalize(Elliptic e) {
    float N = eLength(e);
    return Elliptic(rDiv(e.X, N), rDiv(e.Y, N), rDiv(e.Z, N));
}

// Reference: Joost Renes et al., "Complete Addition Formulas for Prime Order Elliptic Curves", 2016
// P(z₁ + z₂) = (℘(z₁ + z₂), ℘'(z₁ + z₂))
// (1) 12x₁x₂x₃ + (y₁ + y₂)y₃ = y₁y₂ - 3√2
// (2) (y₁y₂ + 3√2)x₃ - (x₁y₂ + y₁x₂)y₃ = -3√2(x₁ + x₂)
// where z₃ = z₁ + z₂, (xₖ, yₖ) = P(zₖ)
Elliptic eAddV1(Elliptic e1, Elliptic e2) {
    vec2 XX = cMul(e1.X, e2.X);
    vec2 YY = cMul(e1.Y, e2.Y);
    vec2 ZZ = cMul(e1.Z, e2.Z) * rSqrt(2.0f) * 3.0f;

    vec2 XY = cMul(e1.X, e2.Y) + cMul(e1.Y, e2.X);
    vec2 YZ = cMul(e1.Y, e2.Z) + cMul(e1.Z, e2.Y);
    vec2 ZX = cMul(e1.Z, e2.X) + cMul(e1.X, e2.Z);

    vec2 A = YY - ZZ;
    vec2 B = YY + ZZ;

    vec2 X = cMul(A, XY) - cMul(YZ, ZX) * rSqrt(2.0f) * 3.0f;
    vec2 Y = cMul(A, B) + cMul(XX, ZX) * rSqrt(2.0f) * 36.0f;
    vec2 Z = cMul(B, YZ) + cMul(XX, XY) * 12.0f;

    return Elliptic(X, Y, Z);
}

// Reference: Joost Renes et al., "Complete Addition Formulas for Prime Order Elliptic Curves", 2016
// P(z₁ + z₂) = (℘(z₁ + z₂), ℘'(z₁ + z₂))
// (1) 12x₁x₂x₃ + (y₁ + y₂)y₃ = y₁y₂ - 3√2
// (3) (y₁ - y₂)x₃ + (x₁ - x₂)y₃ = y₁x₂ - x₁y₂
// where z₃ = z₁ + z₂, (xₖ, yₖ) = P(zₖ)
Elliptic eAddV2(Elliptic e1, Elliptic e2) {
    vec2 XX = cMul(e1.X, e2.X);
    vec2 YY = cMul(e1.Y, e2.Y);
    vec2 ZZ = cMul(e1.Z, e2.Z) * rSqrt(2.0f) * 3.0f;

    vec2 XY = cMul(e1.X, e2.Y) - cMul(e1.Y, e2.X);
    vec2 YZ = cMul(e1.Y, e2.Z) - cMul(e1.Z, e2.Y);
    vec2 ZX = cMul(e1.Z, e2.X) - cMul(e1.X, e2.Z);

    vec2 A = YY - ZZ;
    vec2 B = cMul(e1.Y, e2.Z) + cMul(e1.Z, e2.Y);

    vec2 X = cMul(A, ZX) - cMul(B, XY);
    vec2 Y = cMul(XX, XY) * 12.0f + cMul(A, YZ);
    vec2 Z = cMul(XX, ZX) * 12.0f + cMul(B, YZ);

    return Elliptic(X, Y, Z);
}

Elliptic eAdd(Elliptic e1, Elliptic e2) {
    Elliptic e3 = eAddV1(e1, e2);
    Elliptic e4 = eAddV2(e1, e2);
    if (eLength(e3) > eLength(e4))
        return eNormalize(e3);
    else
        return eNormalize(e4);
}

// P(nz) = P(z + z + ... + z)
// P(0) = (0, 1, 0)
Elliptic eMul(Elliptic e, int n) {
    vec2 X = vec2(0.0f, 0.0f);
    vec2 Y = vec2(1.0f, 0.0f);
    vec2 Z = vec2(0.0f, 0.0f);
    Elliptic en = Elliptic(X, Y, Z);
    bool isZero = true;
    if (n < 0)
        e = eNeg(e);
    for (uint i = uint(abs(n)); i > 0u; i /= 2u) {
        if (i % 2u == 1u) {
            if (isZero)
                en = e;
            else
                en = eAdd(en, e);
            isZero = false;
        }
        if (i > 1u)
            e = eAdd(e, e);
    }
    return en;
}

// P(λz) = P(mz + n(ωz))
// P(ωz) = (ω℘(z), ℘'(z))
Elliptic eMul(Elliptic e, int m, int n) {
    if (n == 0)
        return eMul(e, m);
    vec2 w = vec2(-0.5f, rSqrt(3.0f) * 0.5f);
    Elliptic ew = Elliptic(cMul(w, e.X), e.Y, e.Z);
    if (m == 0)
        return eMul(ew, n);
    return eAdd(eMul(e, m), eMul(ew, n));
}

// P(z) = (℘(z), ℘'(z)) = (ζ, √(4ζ³ + √2))
Elliptic lift(Riemann r) {
    vec2 S = cSqrt(r.Y);
    vec2 X = cMul(r.X, S);
    vec2 Z = cMul(r.Y, S);
    vec2 A = cPow(r.X, 3u) * 4.0f;
    vec2 B = cPow(r.Y, 3u) * rSqrt(2.0f);
    vec2 Y = cSqrt(A + B);
    return eNormalize(Elliptic(X, Y, Z));
}

// ζ = ℘(z)
Riemann unliftV1(Elliptic e) { return Riemann(e.X, e.Z); }

// ζ = (℘'(z)² - √2) / 4℘(z)²
Riemann unliftV2(Elliptic e) {
    vec2 X = cPow(e.Y, 2u) - cPow(e.Z, 2u) * rSqrt(2.0f);
    vec2 Y = cPow(e.X, 2u) * 4.0f;
    return Riemann(X, Y);
}

Riemann unlift(Elliptic e) {
    Riemann r1 = unliftV1(e);
    Riemann r2 = unliftV2(e);
    if (rLength(r1) > rLength(r2))
        return r1;
    else
        return r2;
}

// |m + nω| = √(m² - mn + n²)
float getPower(int m, int n) { return rSqrt(float(m * m - m * n + n * n)); }

// `tPow` for Weierbulb
// (1) [project] unit sphere -> Riemann sphere
// (2) [lift] Riemann sphere -> elliptic curve
// (3) [eMul] multiplication on the elliptic curve
// (4) [unlift] elliptic curve -> Riemann sphere
// (5) [unproject] Riemann sphere -> unit sphere
vec3 tPow(vec3 t, int m, int n) {
    vec3 v1 = rNormalize(t);
    Elliptic e1 = lift(project(v1));
    Elliptic e2 = eMul(e1, m, n);
    vec3 v2 = unproject(unlift(e2));
    float r1 = length(t);
    float r2 = rPow(r1, getPower(m, n));
    return v2 * r2;
}

// ---------------- dual real ---------------- //

struct DualReal {
    float r;
    float d;
};

DualReal rAdd(DualReal dr1, DualReal dr2) { return DualReal(dr1.r + dr2.r, dr1.d + dr2.d); }

DualReal rSub(DualReal dr1, DualReal dr2) { return DualReal(dr1.r - dr2.r, dr1.d - dr2.d); }

DualReal rMul(DualReal dr1, DualReal dr2) { return DualReal(dr1.r * dr2.r, dr1.d * dr2.r + dr1.r * dr2.d); }

DualReal rPow(DualReal dr, float n) {
    float p = n < 1.0f ? 1.0f / max(rPow(dr.r, 1.0f - n), epsilon) : rPow(dr.r, n - 1.0f);
    return DualReal(rPow(dr.r, n), dr.d * n * p);
}
DualReal rPow(DualReal dr, uint n) {
    DualReal dp = DualReal(1.0f, 0.0f);
    for (uint i = 0u; i < n; ++i) {
        dp = rMul(dp, dr);
    }
    return dp;
}

DualReal rDiv(DualReal dr1, DualReal dr2) {
    return DualReal(rDiv(dr1.r, dr2.r), rDiv(dr1.d * dr2.r - dr1.r * dr2.d, dr2.r * dr2.r));
}

DualReal rNeg(DualReal dr) { return DualReal(-dr.r, -dr.d); }

DualReal rSqrt(DualReal dr) { return DualReal(rSqrt(dr.r), dr.d / max(rSqrt(dr.r), epsilon) / 2.0f); }

DualReal rCos(DualReal dr) { return DualReal(cos(dr.r), dr.d * -sin(dr.r)); }
DualReal rSin(DualReal dr) { return DualReal(sin(dr.r), dr.d * cos(dr.r)); }
DualReal rTan(DualReal dr) { return DualReal(tan(dr.r), rDiv(dr.d, rPow(cos(dr.r), 2u))); }

DualReal rACos(DualReal dr) { return DualReal(rACos(dr.r), dr.d / -max(rSqrt(1.0f - rPow(dr.r, 2u)), epsilon)); }
DualReal rASin(DualReal dr) { return DualReal(rASin(dr.r), dr.d / max(rSqrt(1.0f - rPow(dr.r, 2u)), epsilon)); }
DualReal rATan(DualReal dr1, DualReal dr2) {
    return DualReal(rATan(dr1.r, dr2.r), rDiv(dr1.d * dr2.r - dr1.r * dr2.d, dr1.r * dr1.r + dr2.r * dr2.r));
}

// ---------------- dual complex ---------------- //

struct DualComplex {
    vec2 r;
    vec2 d;
};

DualComplex cAdd(DualComplex dc1, DualComplex dc2) { return DualComplex(dc1.r + dc2.r, dc1.d + dc2.d); }

DualComplex cSub(DualComplex dc1, DualComplex dc2) { return DualComplex(dc1.r - dc2.r, dc1.d - dc2.d); }

DualReal cDot(DualComplex dc1, DualComplex dc2) {
    return DualReal(dot(dc1.r, dc2.r), dot(dc1.d, dc2.r) + dot(dc1.r, dc2.d));
}
DualReal cLength(DualComplex dc) { return rSqrt(cDot(dc, dc)); }

DualComplex cMul(DualComplex dc1, DualComplex dc2) {
    return DualComplex(cMul(dc1.r, dc2.r), cMul(dc1.d, dc2.r) + cMul(dc1.r, dc2.d));
}
DualComplex cMul(DualComplex dc, DualReal dr) { return DualComplex(dc.r * dr.r, dc.d * dr.r + dc.r * dr.d); }

DualComplex cPow(DualComplex dc, uint n) {
    DualComplex dp = DualComplex(vec2(1.0f, 0.0f), vec2(0.0f, 0.0f));
    for (uint i = 0u; i < n; ++i) {
        dp = cMul(dp, dc);
    }
    return dp;
}

DualComplex cDiv(DualComplex dc, DualReal dr) {
    return DualComplex(rDiv(dc.r, dr.r), rDiv(dc.d * dr.r - dc.r * dr.d, dr.r * dr.r));
}

DualComplex cConj(DualComplex dc) { return DualComplex(cConj(dc.r), cConj(dc.d)); }
DualComplex cInv(DualComplex dc) { return DualComplex(cInv(dc.r), -cMul(cMul(cInv(dc.r), dc.d), cInv(dc.r))); }

DualComplex cDiv(DualComplex dc1, DualComplex dc2) { return cMul(dc1, cInv(dc2)); }

DualComplex cNeg(DualComplex dc) { return DualComplex(-dc.r, -dc.d); }

DualComplex cSqrt(DualComplex dc) {
    vec2 s = cSqrt(dc.r);
    return DualComplex(s, cDiv(dc.d, s * 2.0f));
}

DualComplex cNormalize(DualComplex dc) { return cDiv(dc, cLength(dc)); }

// ---------------- dual trinion ---------------- //

struct DualTrinion {
    vec3 r;
    vec3 d;
};

DualTrinion tAdd(DualTrinion dt1, DualTrinion dt2) { return DualTrinion(dt1.r + dt2.r, dt1.d + dt2.d); }

DualTrinion tSub(DualTrinion dt1, DualTrinion dt2) { return DualTrinion(dt1.r - dt2.r, dt1.d - dt2.d); }

DualReal tDot(DualTrinion dt1, DualTrinion dt2) {
    return DualReal(dot(dt1.r, dt2.r), dot(dt1.d, dt2.r) + dot(dt1.r, dt2.d));
}
DualReal tLength(DualTrinion dt) { return rSqrt(tDot(dt, dt)); }

DualTrinion tMul(DualTrinion dt1, DualTrinion dt2) {
    DualReal dx1 = DualReal(dt1.r.x, dt1.d.x);
    DualReal dy1 = DualReal(dt1.r.y, dt1.d.y);
    DualReal dz1 = DualReal(dt1.r.z, dt1.d.z);

    DualReal dx2 = DualReal(dt2.r.x, dt2.d.x);
    DualReal dy2 = DualReal(dt2.r.y, dt2.d.y);
    DualReal dz2 = DualReal(dt2.r.z, dt2.d.z);

    DualReal dr1 = tLength(dt1);
    DualReal dr2 = tLength(dt2);

    DualReal da1 = rATan(dz1, cLength(DualComplex(dt1.r.xy, dt1.d.xy)));
    DualReal da2 = rATan(dz2, cLength(DualComplex(dt2.r.xy, dt2.d.xy)));

    DualReal db1 = rATan(dy1, dx1);
    DualReal db2 = rATan(dy2, dx2);

    DualReal dr = rMul(dr1, dr2);
    DualReal da = rAdd(da1, da2);
    DualReal db = rAdd(db1, db2);

    DualReal dx = rMul(rMul(dr, rCos(da)), rCos(db));
    DualReal dy = rMul(rMul(dr, rCos(da)), rSin(db));
    DualReal dz = rMul(dr, rSin(da));

    return DualTrinion(vec3(dx.r, dy.r, dz.r), vec3(dx.d, dy.d, dz.d));
}

DualTrinion tMul(DualTrinion dt, DualReal dr) { return DualTrinion(dt.r * dr.r, dt.d * dr.r + dt.r * dr.d); }

DualTrinion tPow(DualTrinion dt, uint n) {
    DualReal dx = DualReal(dt.r.x, dt.d.x);
    DualReal dy = DualReal(dt.r.y, dt.d.y);
    DualReal dz = DualReal(dt.r.z, dt.d.z);

    DualReal dr = tLength(dt);
    DualReal da = rATan(dz, cLength(DualComplex(dt.r.xy, dt.d.xy)));
    DualReal db = rATan(dy, dx);

    dr = rPow(dr, float(n));
    da = rMul(da, DualReal(float(n), 0.0f));
    db = rMul(db, DualReal(float(n), 0.0f));

    dx = rMul(rMul(dr, rCos(da)), rCos(db));
    dy = rMul(rMul(dr, rCos(da)), rSin(db));
    dz = rMul(dr, rSin(da));

    return DualTrinion(vec3(dx.r, dy.r, dz.r), vec3(dx.d, dy.d, dz.d));
}

DualTrinion tDiv(DualTrinion dt, DualReal dr) {
    return DualTrinion(rDiv(dt.r, dr.r), rDiv(dt.d * dr.r - dt.r * dr.d, dr.r * dr.r));
}

DualTrinion tNeg(DualTrinion dt) { return DualTrinion(-dt.r, -dt.d); }

DualTrinion tNormalize(DualTrinion dt) { return tDiv(dt, tLength(dt)); }

// ---------------- dual quaternion ---------------- //

struct DualQuaternion {
    vec4 r;
    vec4 d;
};

DualQuaternion qAdd(DualQuaternion dq1, DualQuaternion dq2) { return DualQuaternion(dq1.r + dq2.r, dq1.d + dq2.d); }

DualQuaternion qSub(DualQuaternion dq1, DualQuaternion dq2) { return DualQuaternion(dq1.r - dq2.r, dq1.d - dq2.d); }

DualReal qDot(DualQuaternion dq1, DualQuaternion dq2) {
    return DualReal(dot(dq1.r, dq2.r), dot(dq1.d, dq2.r) + dot(dq1.r, dq2.d));
}
DualReal qLength(DualQuaternion dq) { return rSqrt(qDot(dq, dq)); }

DualQuaternion qMul(DualQuaternion dq1, DualQuaternion dq2) {
    return DualQuaternion(qMul(dq1.r, dq2.r), qMul(dq1.d, dq2.r) + qMul(dq1.r, dq2.d));
}
DualQuaternion qMul(DualQuaternion dq, DualReal dr) { return DualQuaternion(dq.r * dr.r, dq.d * dr.r + dq.r * dr.d); }

DualQuaternion qPow(DualQuaternion dq, uint n) {
    DualQuaternion dp = DualQuaternion(vec4(1.0f, vec3(0.0f)), vec4(0.0f, vec3(0.0f)));
    for (uint i = 0u; i < n; ++i) {
        dp = qMul(dp, dq);
    }
    return dp;
}

DualQuaternion qDiv(DualQuaternion dq, DualReal dr) {
    return DualQuaternion(rDiv(dq.r, dr.r), rDiv(dq.d * dr.r - dq.r * dr.d, dr.r * dr.r));
}

DualQuaternion qConj(DualQuaternion dq) { return DualQuaternion(qConj(dq.r), qConj(dq.d)); }
DualQuaternion qInv(DualQuaternion dq) { return DualQuaternion(qInv(dq.r), -qMul(qMul(qInv(dq.r), dq.d), qInv(dq.r))); }

DualQuaternion qDiv(DualQuaternion dq1, DualQuaternion dq2) { return qMul(dq1, qInv(dq2)); }

DualQuaternion qNeg(DualQuaternion dq) { return DualQuaternion(-dq.r, -dq.d); }

DualQuaternion qSqrt(DualQuaternion dq) {
    vec4 s = qSqrt(dq.r);
    return DualQuaternion(s, qDiv(dq.d + qMul(qMul(qInv(s), dq.d), qConj(s)), (s + qConj(s)) * 2.0f));
}

DualQuaternion qNormalize(DualQuaternion dq) { return qDiv(dq, qLength(dq)); }

// ---------------- dual riemann ---------------- //

// ζ = X / Y
struct DualRiemann {
    DualComplex dX; // (X, X')
    DualComplex dY; // (Y, Y')
};

// ||ζ|| := √(|X|² + |Y|²)
DualReal rLength(DualRiemann dr) { return rSqrt(rAdd(cDot(dr.dX, dr.dX), cDot(dr.dY, dr.dY))); }

// ζ(v) = (x + i y) / (1 - z)
DualRiemann projectV1(DualTrinion dt) {
    Riemann r = projectV1(dt.r);
    DualComplex dX = DualComplex(r.X, dt.d.xy);
    DualComplex dY = DualComplex(r.Y, vec2(-dt.d.z, 0.0f));
    return DualRiemann(dX, dY);
}

// ζ(v) = (1 + z) / (x - i y)
DualRiemann projectV2(DualTrinion dt) {
    Riemann r = projectV2(dt.r);
    DualComplex dX = DualComplex(r.X, vec2(dt.d.z, 0.0f));
    DualComplex dY = DualComplex(r.Y, cConj(dt.d.xy));
    return DualRiemann(dX, dY);
}

DualRiemann project(DualTrinion dt) {
    DualRiemann dr1 = projectV1(dt);
    DualRiemann dr2 = projectV2(dt);
    if (rLength(dr1).r > rLength(dr2).r)
        return dr1;
    else
        return dr2;
}

// v(ζ) = (2ζ, |ζ|² - 1) / (|ζ|² + 1)
DualTrinion unproject(DualRiemann dr) {
    DualReal dA = cDot(dr.dX, dr.dX);
    DualReal dB = cDot(dr.dY, dr.dY);
    DualComplex dC = cMul(cMul(dr.dX, cConj(dr.dY)), DualReal(2.0f, 0.0f));
    DualReal dD = rSub(dA, dB);
    DualReal dE = rAdd(dA, dB);
    return tDiv(DualTrinion(vec3(dC.r, dD.r), vec3(dC.d, dD.d)), dE);
}

// ---------------- dual elliptic ---------------- //

// P(z) = (℘(z), ℘'(z)) = (X, Y) / Z
struct DualElliptic {
    DualComplex dX; // (X, X')
    DualComplex dY; // (Y, Y')
    DualComplex dZ; // (Z, Z')
};

// ||P|| := √(|X|² + |Y|² + |Z|²)
DualReal eLength(DualElliptic de) {
    return rSqrt(rAdd(rAdd(cDot(de.dX, de.dX), cDot(de.dY, de.dY)), cDot(de.dZ, de.dZ)));
}

// P(-z) = (℘(z), -℘'(z))
DualElliptic eNeg(DualElliptic de) { return DualElliptic(de.dX, cNeg(de.dY), de.dZ); }

// P / ||P||
DualElliptic eNormalize(DualElliptic de) {
    DualReal dN = eLength(de);
    return DualElliptic(cDiv(de.dX, dN), cDiv(de.dY, dN), cDiv(de.dZ, dN));
}

// Reference: Joost Renes et al., "Complete Addition Formulas for Prime Order Elliptic Curves", 2016
// P(z₁ + z₂) = (℘(z₁ + z₂), ℘'(z₁ + z₂))
// (1) 12x₁x₂x₃ + (y₁ + y₂)y₃ = y₁y₂ - 3√2
// (2) (y₁y₂ + 3√2)x₃ - (x₁y₂ + y₁x₂)y₃ = -3√2(x₁ + x₂)
// where z₃ = z₁ + z₂, (xₖ, yₖ) = P(zₖ)
DualElliptic eAddV1(DualElliptic de1, DualElliptic de2) {
    DualComplex dXX = cMul(de1.dX, de2.dX);
    DualComplex dYY = cMul(de1.dY, de2.dY);
    DualComplex dZZ = cMul(cMul(de1.dZ, de2.dZ), DualReal(rSqrt(2.0f) * 3.0f, 0.0f));

    DualComplex dXY = cAdd(cMul(de1.dX, de2.dY), cMul(de1.dY, de2.dX));
    DualComplex dYZ = cAdd(cMul(de1.dY, de2.dZ), cMul(de1.dZ, de2.dY));
    DualComplex dZX = cAdd(cMul(de1.dZ, de2.dX), cMul(de1.dX, de2.dZ));

    DualComplex dA = cSub(dYY, dZZ);
    DualComplex dB = cAdd(dYY, dZZ);

    DualComplex dX = cSub(cMul(dA, dXY), cMul(cMul(dYZ, dZX), DualReal(rSqrt(2.0f) * 3.0f, 0.0f)));
    DualComplex dY = cAdd(cMul(dA, dB), cMul(cMul(dXX, dZX), DualReal(rSqrt(2.0f) * 36.0f, 0.0f)));
    DualComplex dZ = cAdd(cMul(dB, dYZ), cMul(cMul(dXX, dXY), DualReal(12.0f, 0.0f)));

    return DualElliptic(dX, dY, dZ);
}

// Reference: Joost Renes et al., "Complete Addition Formulas for Prime Order Elliptic Curves", 2016
// P(z₁ + z₂) = (℘(z₁ + z₂), ℘'(z₁ + z₂))
// (1) 12x₁x₂x₃ + (y₁ + y₂)y₃ = y₁y₂ - 3√2
// (3) (y₁ - y₂)x₃ + (x₁ - x₂)y₃ = y₁x₂ - x₁y₂
// where z₃ = z₁ + z₂, (xₖ, yₖ) = P(zₖ)
DualElliptic eAddV2(DualElliptic de1, DualElliptic de2) {
    DualComplex dXX = cMul(de1.dX, de2.dX);
    DualComplex dYY = cMul(de1.dY, de2.dY);
    DualComplex dZZ = cMul(cMul(de1.dZ, de2.dZ), DualReal(rSqrt(2.0f) * 3.0f, 0.0f));

    DualComplex dXY = cSub(cMul(de1.dX, de2.dY), cMul(de1.dY, de2.dX));
    DualComplex dYZ = cSub(cMul(de1.dY, de2.dZ), cMul(de1.dZ, de2.dY));
    DualComplex dZX = cSub(cMul(de1.dZ, de2.dX), cMul(de1.dX, de2.dZ));

    DualComplex dA = cSub(dYY, dZZ);
    DualComplex dB = cAdd(cMul(de1.dY, de2.dZ), cMul(de1.dZ, de2.dY));

    DualComplex dX = cSub(cMul(dA, dZX), cMul(dB, dXY));
    DualComplex dY = cAdd(cMul(cMul(dXX, dXY), DualReal(12.0f, 0.0f)), cMul(dA, dYZ));
    DualComplex dZ = cAdd(cMul(cMul(dXX, dZX), DualReal(12.0f, 0.0f)), cMul(dB, dYZ));

    return DualElliptic(dX, dY, dZ);
}

DualElliptic eAdd(DualElliptic de1, DualElliptic de2) {
    DualElliptic de3 = eAddV1(de1, de2);
    DualElliptic de4 = eAddV2(de1, de2);
    if (eLength(de3).r > eLength(de4).r)
        return eNormalize(de3);
    else
        return eNormalize(de4);
}

// P(nz) = P(z + z + ... + z)
// P(0) = (0, 1, 0)
DualElliptic eMul(DualElliptic de, int n) {
    DualComplex dX = DualComplex(vec2(0.0f, 0.0f), vec2(0.0f, 0.0f));
    DualComplex dY = DualComplex(vec2(1.0f, 0.0f), vec2(0.0f, 0.0f));
    DualComplex dZ = DualComplex(vec2(0.0f, 0.0f), vec2(0.0f, 0.0f));
    DualElliptic den = DualElliptic(dX, dY, dZ);
    bool isZero = true;
    if (n < 0)
        de = eNeg(de);
    for (uint i = uint(abs(n)); i > 0u; i /= 2u) {
        if (i % 2u == 1u) {
            if (isZero)
                den = de;
            else
                den = eAdd(den, de);
            isZero = false;
        }
        if (i > 1u)
            de = eAdd(de, de);
    }
    return den;
}

// P(λz) = P(mz + n(ωz))
// P(ωz) = (ω℘(z), ℘'(z))
DualElliptic eMul(DualElliptic de, int m, int n) {
    if (n == 0)
        return eMul(de, m);
    DualComplex dw = DualComplex(vec2(-0.5f, rSqrt(3.0f) * 0.5f), vec2(0.0f, 0.0f));
    DualElliptic dew = DualElliptic(cMul(dw, de.dX), de.dY, de.dZ);
    if (m == 0)
        return eMul(dew, n);
    return eAdd(eMul(de, m), eMul(dew, n));
}

// P(z) = (℘(z), ℘'(z)) = (ζ, √(4ζ³ + √2))
DualElliptic lift(DualRiemann dr) {
    DualComplex dS = cSqrt(dr.dY);
    DualComplex dX = cMul(dr.dX, dS);
    DualComplex dZ = cMul(dr.dY, dS);
    DualComplex dA = cMul(cPow(dr.dX, 3u), DualReal(4.0f, 0.0f));
    DualComplex dB = cMul(cPow(dr.dY, 3u), DualReal(rSqrt(2.0f), 0.0f));
    DualComplex dY = cSqrt(cAdd(dA, dB));
    return eNormalize(DualElliptic(dX, dY, dZ));
}

// ζ = ℘(z)
DualRiemann unliftV1(DualElliptic de) { return DualRiemann(de.dX, de.dZ); }

// ζ = (℘'(z)² - √2) / 4℘(z)²
DualRiemann unliftV2(DualElliptic de) {
    DualComplex dX = cSub(cPow(de.dY, 2u), cMul(cPow(de.dZ, 2u), DualReal(rSqrt(2.0f), 0.0f)));
    DualComplex dY = cMul(cPow(de.dX, 2u), DualReal(4.0f, 0.0f));
    return DualRiemann(dX, dY);
}

DualRiemann unlift(DualElliptic de) {
    DualRiemann dr1 = unliftV1(de);
    DualRiemann dr2 = unliftV2(de);
    if (rLength(dr1).r > rLength(dr2).r)
        return dr1;
    else
        return dr2;
}

// `tPow` for Weierbulb
// (1) [project] unit sphere -> Riemann sphere
// (2) [lift] Riemann sphere -> elliptic curve
// (3) [eMul] multiplication on the elliptic curve
// (4) [unlift] elliptic curve -> Riemann sphere
// (5) [unproject] Riemann sphere -> unit sphere
DualTrinion tPow(DualTrinion dt, int m, int n) {
    DualTrinion dv1 = tNormalize(dt);
    DualElliptic de1 = lift(project(dv1));
    DualElliptic de2 = eMul(de1, m, n);
    DualTrinion dv2 = unproject(unlift(de2));
    DualReal dr1 = tLength(dt);
    DualReal dr2 = rPow(dr1, getPower(m, n));
    return tMul(dv2, dr2);
}

// ---------------- fractals ---------------- //

// Reference: Yumei Dang et al., "Hypercomplex Iterations: Distance Estimation and Higher Dimensional Fractals", 2002
float sdfJulia(Fractal fractal, vec4 w, vec4 c) {
    vec4 dw = vec4(1.0f, 0.0f, 0.0f, 0.0f);
    vec4 dc = vec4(0.0f, 0.0f, 0.0f, 0.0f);

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec4 wp = qPow(w, p - 1u);

        w = qMul(wp, w) + c;
        dw = qMul(wp, dw) * float(p) + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), length(dw) * 2.0f);
}

// Reference: Yumei Dang et al., "Hypercomplex Iterations: Distance Estimation and Higher Dimensional Fractals", 2002
float sdfMandelbrot(Fractal fractal, vec4 w, vec4 c) {
    vec4 dw = vec4(0.0f, 0.0f, 0.0f, 0.0f);
    vec4 dc = vec4(1.0f, 0.0f, 0.0f, 0.0f);

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec4 wp = qPow(w, p - 1u);

        w = qMul(wp, w) + c;
        dw = qMul(wp, dw) * float(p) + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), length(dw) * 2.0f);
}

#if MANDELBULB_SDF_TYPE == 0
// Reference: Inigo Quilez, https://www.shadertoy.com/view/ltfSWn, 2013
// Reference: Vinicius da Silva et al., "Real-Time Rendering of Complex Fractals", 2021
float sdfMandelbulb(Fractal fractal, vec3 w, vec3 c) {
    vec3 dw = vec3(0.0f, 0.0f, 0.0f);
    vec3 dc = vec3(1.0f, 0.0f, 0.0f);

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec3 wp = tPow(w, p - 1u);

        // NOTE: The product of trinions does not make the power.
        w = tPow(w, p) + c;
        dw = tMul(wp, dw) * float(p) + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), length(dw) * 2.0f);
}
#elif MANDELBULB_SDF_TYPE == 1
// Reference: Inigo Quilez, https://www.shadertoy.com/view/ltfSWn, 2013
// Reference: Vinicius da Silva et al., "Real-Time Rendering of Complex Fractals", 2021
float sdfMandelbulb(Fractal fractal, vec3 w, vec3 c) {
    float dw = 0.0f;
    float dc = 1.0f;

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        float wp = rPow(length(w), float(p - 1u));

        w = tPow(w, p) + c;
        dw = wp * dw * float(p) + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), dw * 2.0f);
}
#endif

float sdfWeierbulb(Fractal fractal, vec3 w, vec3 c) {
    float dw = 0.0f;
    float dc = 1.0f;

    int m = fractal.lattice.x;
    int n = fractal.lattice.y;
    float p = getPower(m, n);

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        float wp = rPow(length(w), p - 1.0f);

        w = tPow(w, m, n) + c;
        dw = wp * dw * p + dc;

        if (length(w) > fractal.escapeCriterion)
            break;
    }

    float r = length(w);

    return rDiv(r == 0.0f ? r : r * log(r), dw * 2.0f);
}

float sdfFractal(Fractal fractal, vec3 position) {
    vec4 criticalPoint = vec4(0.0f);
#if FRACTAL_TYPE == 0
    return sdfJulia(fractal, vec4(position, 0.0f), fractal.constant);
#elif FRACTAL_TYPE == 1
    return sdfMandelbrot(fractal, criticalPoint, vec4(position, 0.0f));
#elif FRACTAL_TYPE == 2
    return sdfMandelbulb(fractal, criticalPoint.xyz, position);
#else
    return sdfWeierbulb(fractal, criticalPoint.xyz, position);
#endif
}

vec3 computeNormalJulia(Fractal fractal, vec4 w, vec4 c) {
    DualQuaternion dwx = DualQuaternion(w, vec4(1.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dwy = DualQuaternion(w, vec4(0.0f, 1.0f, 0.0f, 0.0f));
    DualQuaternion dwz = DualQuaternion(w, vec4(0.0f, 0.0f, 1.0f, 0.0f));
    DualQuaternion dww = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 1.0f));

    DualQuaternion dcx = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcy = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcz = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcw = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 0.0f));

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        dwx = qAdd(qPow(dwx, p), dcx);
        dwy = qAdd(qPow(dwy, p), dcy);
        dwz = qAdd(qPow(dwz, p), dcz);
        dww = qAdd(qPow(dww, p), dcw);

        if (length(dwx.r) > fractal.escapeCriterion)
            break;
    }

    mat4 J = mat4(dwx.d, dwy.d, dwz.d, dww.d);

    return rNormalize((dwx.r * J).xyz);
}

vec3 computeNormalMandelbrot(Fractal fractal, vec4 w, vec4 c) {
    DualQuaternion dwx = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dwy = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dwz = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dww = DualQuaternion(w, vec4(0.0f, 0.0f, 0.0f, 0.0f));

    DualQuaternion dcx = DualQuaternion(c, vec4(1.0f, 0.0f, 0.0f, 0.0f));
    DualQuaternion dcy = DualQuaternion(c, vec4(0.0f, 1.0f, 0.0f, 0.0f));
    DualQuaternion dcz = DualQuaternion(c, vec4(0.0f, 0.0f, 1.0f, 0.0f));
    DualQuaternion dcw = DualQuaternion(c, vec4(0.0f, 0.0f, 0.0f, 1.0f));

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        dwx = qAdd(qPow(dwx, p), dcx);
        dwy = qAdd(qPow(dwy, p), dcy);
        dwz = qAdd(qPow(dwz, p), dcz);
        dww = qAdd(qPow(dww, p), dcw);

        if (length(dwx.r) > fractal.escapeCriterion)
            break;
    }

    mat4 J = mat4(dwx.d, dwy.d, dwz.d, dww.d);

    return rNormalize((dwx.r * J).xyz);
}

vec3 computeNormalMandelbulb(Fractal fractal, vec3 w, vec3 c) {
    DualTrinion dwx = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));
    DualTrinion dwy = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));
    DualTrinion dwz = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));

    DualTrinion dcx = DualTrinion(c, vec3(1.0f, 0.0f, 0.0f));
    DualTrinion dcy = DualTrinion(c, vec3(0.0f, 1.0f, 0.0f));
    DualTrinion dcz = DualTrinion(c, vec3(0.0f, 0.0f, 1.0f));

    uint p = fractal.power;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        dwx = tAdd(tPow(dwx, p), dcx);
        dwy = tAdd(tPow(dwy, p), dcy);
        dwz = tAdd(tPow(dwz, p), dcz);

        if (length(dwx.r) > fractal.escapeCriterion)
            break;
    }

    mat3 J = mat3(dwx.d, dwy.d, dwz.d);

    return rNormalize(dwx.r * J);
}

vec3 computeNormalWeierbulb(Fractal fractal, vec3 w, vec3 c) {
    DualTrinion dwx = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));
    DualTrinion dwy = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));
    DualTrinion dwz = DualTrinion(w, vec3(0.0f, 0.0f, 0.0f));

    DualTrinion dcx = DualTrinion(c, vec3(1.0f, 0.0f, 0.0f));
    DualTrinion dcy = DualTrinion(c, vec3(0.0f, 1.0f, 0.0f));
    DualTrinion dcz = DualTrinion(c, vec3(0.0f, 0.0f, 1.0f));

    int m = fractal.lattice.x;
    int n = fractal.lattice.y;

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        dwx = tAdd(tPow(dwx, m, n), dcx);
        dwy = tAdd(tPow(dwy, m, n), dcy);
        dwz = tAdd(tPow(dwz, m, n), dcz);

        if (length(dwx.r) > fractal.escapeCriterion)
            break;
    }

    mat3 J = mat3(dwx.d, dwy.d, dwz.d);

    return rNormalize(dwx.r * J);
}

vec3 computeNormalFractal(Fractal fractal, vec3 position) {
    vec4 criticalPoint = vec4(0.0f);
#if FRACTAL_TYPE == 0
    return computeNormalJulia(fractal, vec4(position, 0.0f), fractal.constant);
#elif FRACTAL_TYPE == 1
    return computeNormalMandelbrot(fractal, criticalPoint, vec4(position, 0.0f));
#elif FRACTAL_TYPE == 2
    return computeNormalMandelbulb(fractal, criticalPoint.xyz, position);
#else
    return computeNormalWeierbulb(fractal, criticalPoint.xyz, position);
#endif
}

// ---------------- sphere tracing ---------------- //

float sdfSphere(Sphere sphere, vec3 position) { return length(position - sphere.position) - sphere.radius; }

Intersection intersectSphere(Sphere sphere, Line line) {
    vec3 difference = line.position - sphere.position;
    float a = dot(line.direction, line.direction);
    float b = dot(difference, line.direction) * 2.0f;
    float c = dot(difference, difference) - rPow(sphere.radius, 2.0f);
    float d = rPow(b, 2u) - a * c * 4.0f;
    float t = (-b - rSqrt(d)) / (a * 2.0f);
    vec3 position = line.position + line.direction * t;
    bool intersected = d >= 0.0f;
    return Intersection(position, intersected);
}

Intersection intersectPlane(Plane plane, Line line) {
    float a = dot(plane.normal, line.direction);
    float t = dot(plane.normal, plane.position - line.position) / a;
    vec3 position = line.position + line.direction * t;
    bool intersected = a < 0.0f && t > 0.0f;
    return Intersection(position, intersected);
}

Intersection intersectBoundingSphere(Sphere boundingSphere, Line line) {
    float sdfValue = sdfSphere(boundingSphere, line.position);
    if (sdfValue < 0.0f)
        return Intersection(line.position, true);
    Intersection intersection = intersectSphere(boundingSphere, line);
    bool ahead = dot(boundingSphere.position - line.position, line.direction) > 0.0f;
    bool intersected = intersection.intersected && ahead;
    return Intersection(intersection.position, intersected);
}

Intersection intersectFractal(Fractal fractal, Sphere boundingSphere, Line ray, float convergenceTolerance,
                              float convergenceSpread, inout uint maxNumIterations) {
    Intersection intersection = intersectBoundingSphere(boundingSphere, ray);

    if (!intersection.intersected)
        return Intersection(ray.position, false);

    float rayDistance = length(intersection.position - ray.position);
    ray.position = intersection.position;

    for (; maxNumIterations > 0u; --maxNumIterations) {
        float sdfValue = sdfFractal(fractal, ray.position);

        ray.position += ray.direction * sdfValue;
        rayDistance += sdfValue;

        if (abs(sdfValue) <= convergenceTolerance + convergenceSpread * rayDistance)
            return Intersection(ray.position, true);

        if (sdfSphere(boundingSphere, ray.position) > 0.0f)
            break;
    }

    return Intersection(ray.position, false);
}

// NOTE: The ground is never in front of the fractal, which lies above it.
SceneIntersection intersectScene(Scene scene, Line ray, float convergenceTolerance, float convergenceSpread,
                                 inout uint maxNumIterations) {
    Intersection fractalIntersection = intersectFractal(scene.fractalObject.fractal, scene.boundingSphere, ray,
                                                        convergenceTolerance, convergenceSpread, maxNumIterations);
    if (fractalIntersection.intersected) {
        vec3 fractalNormal = computeNormalFractal(scene.fractalObject.fractal, fractalIntersection.position);
        return SceneIntersection(fractalIntersection.position, fractalNormal, 1);
    }
    Intersection groundIntersection = intersectPlane(scene.groundObject.plane, ray);
    int objectIndex = groundIntersection.intersected ? 0 : -1;
    return SceneIntersection(groundIntersection.position, scene.groundObject.plane.normal, objectIndex);
}

// ---------------- cone tracing ---------------- //

Line spawnRay(SceneIntersection sceneIntersection, vec3 rayDirection, float distanceOffset) {
    vec3 rayPosition = sceneIntersection.position + sceneIntersection.normal * distanceOffset;
    return Line(rayPosition, rayDirection);
}

float computeOcclusionExact(Scene scene, SceneIntersection sceneIntersection, vec3 coneDirection, float distanceOffset,
                            float coneAngularRadius, float convergenceTolerance, inout uint maxNumIterations) {
    Line ray = spawnRay(sceneIntersection, coneDirection, distanceOffset);
    Intersection intersection = intersectBoundingSphere(scene.boundingSphere, ray);

    if (!intersection.intersected)
        return 1.0f;

    float rayDistance = length(intersection.position - ray.position);
    ray.position = intersection.position;

    float visibility = 1.0f;

    for (; maxNumIterations > 0u; --maxNumIterations) {
        float sdfValue = sdfFractal(scene.fractalObject.fractal, ray.position);

        if (sdfValue <= convergenceTolerance)
            return 0.0f;

        float coneRadius = rayDistance * sin(coneAngularRadius);
        visibility = min(visibility, sdfValue / coneRadius);

        ray.position += ray.direction * sdfValue;
        rayDistance += sdfValue;

        if (sdfSphere(scene.boundingSphere, ray.position) > 0.0f)
            break;
    }

    return visibility;
}

float computeOcclusionApprox(Scene scene, Config config, SceneIntersection sceneIntersection, vec3 coneDirection,
                             float distanceOffset, float coneAngularRadius, float convergenceTolerance) {
    Line ray = spawnRay(sceneIntersection, coneDirection, distanceOffset);

    float rayDistance = config.coneTracer.maxDistance;

    float visibility = 1.0f;

    for (uint i = 0u; i < config.coneTracer.numSteps; ++i, rayDistance /= 2.0f) {
        vec3 rayPosition = ray.position + ray.direction * rayDistance;

        if (sdfSphere(scene.boundingSphere, rayPosition) > 0.0f)
            continue;

        float sdfValue = sdfFractal(scene.fractalObject.fractal, rayPosition);

        if (sdfValue <= convergenceTolerance)
            return 0.0f;

        float coneRadius = rayDistance * sin(coneAngularRadius);
        visibility = min(visibility, sdfValue / coneRadius);
    }

    return visibility;
}

// Reference: Daniel Wright, "Dynamic Occlusion with Signed Distance Fields", 2015
// Reference: Inigo Quilez, https://iquilezles.org/articles/rmshadows, 2010
float computeOcclusion(uint tracingType, Scene scene, Config config, SceneIntersection sceneIntersection,
                       vec3 coneDirection, float distanceOffset, float coneAngularRadius, float convergenceTolerance,
                       inout uint maxNumIterations) {
    switch (tracingType) {
    case 0u:
        return computeOcclusionExact(scene, sceneIntersection, coneDirection, distanceOffset, coneAngularRadius,
                                     convergenceTolerance, maxNumIterations);
    case 1u:
        return computeOcclusionApprox(scene, config, sceneIntersection, coneDirection, distanceOffset,
                                      coneAngularRadius, convergenceTolerance);
    }
}

// Reference: Daniel Wright, "Dynamic Occlusion with Signed Distance Fields", 2015
// Reference: Inigo Quilez, https://iquilezles.org/articles/rmshadows, 2010
float computeShadow(Scene scene, Config config, SceneIntersection sceneIntersection, float convergenceTolerance,
                    inout uint maxNumIterations) {
    vec3 lightDirection = rNormalize(-scene.directionalLight.direction);
    float distanceOffset = convergenceTolerance * config.sphereTracer.secondaryRayOffset;
    Line ray = spawnRay(sceneIntersection, lightDirection, distanceOffset);
    Intersection intersection = intersectPlane(scene.groundObject.plane, ray);
    if (intersection.intersected)
        return 0.0f;
    float coneAngularRadius = scene.directionalLight.angularRadius;
    return computeOcclusion(config.coneTracer.shadowTracingType, scene, config, sceneIntersection, lightDirection,
                            distanceOffset, coneAngularRadius, convergenceTolerance, maxNumIterations);
}

// ---------------- coordinate system ---------------- //

mat3 getOrthonormalBasis(vec3 normal) {
    float s = normal.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + normal.z);
    float b = normal.x * normal.y * a;
    vec3 tangent = vec3(1.0f + s * normal.x * normal.x * a, s * b, -s * normal.x);
    vec3 bitangent = vec3(b, s + normal.y * normal.y * a, -normal.y);
    return mat3(tangent, bitangent, normal);
}

vec3 convertToLocal(mat3 basis, vec3 direction) { return transpose(basis) * direction; }

vec3 convertToWorld(mat3 basis, vec3 direction) { return basis * direction; }

// ---------------- samplers ---------------- //

// Reference: Chris Wellons, https://github.com/skeeto/hash-prospector
uint hash(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Reference: Sean Eron Anderson, https://graphics.stanford.edu/~seander/bithacks.html
uint reverseBits(uint x) {
    x = ((x >> 1u) & 0x55555555u) | ((x & 0x55555555u) << 1u);
    x = ((x >> 2u) & 0x33333333u) | ((x & 0x33333333u) << 2u);
    x = ((x >> 4u) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4u);
    x = ((x >> 8u) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8u);
    return (x >> 16u) | (x << 16u);
}

float convertToUnitInterval(uint bits) { return float(bits >> 8u) / 16777216.0f; }

// Reference: Brent Burley, "Practical Hash-Based Owen Scrambling", 2020
uint permuteLaineKarras(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

// Reference: Brent Burley, "Practical Hash-Based Owen Scrambling", 2020
uint scrambleOwen(uint x, uint seed) { return reverseBits(permuteLaineKarras(reverseBits(x), seed)); }

// Reference: Brent Burley, "Practical Hash-Based Owen Scrambling", 2020
uint getSobolPoint1D(uint index) { return reverseBits(index); }

// Reference: Brent Burley, "Practical Hash-Based Owen Scrambling", 2020
uvec2 getSobolPoint2D(uint index) {
    uvec2 point = uvec2(getSobolPoint1D(index), 0u);
    for (uint directionNumber = 0x80000000u; index != 0u; index >>= 1u, directionNumber ^= directionNumber >> 1u) {
        if ((index & 1u) != 0u)
            point.y ^= directionNumber;
    }
    return point;
}

SobolSampler seedSobolSampler(vec2 fragCoord, uint frame) {
    uint seed = hash(uint(fragCoord.x) + (uint(fragCoord.y) << 16u));
    return SobolSampler(seed, frame, 0u);
}

// Reference: Brent Burley, "Practical Hash-Based Owen Scrambling", 2020
float sample1D(inout SobolSampler sampler) {
    uint seed = hash(sampler.seed + sampler.dimension);
    uint seedX = hash(seed + 1u);
    uint index = scrambleOwen(sampler.index, seed);
    uint point = getSobolPoint1D(index);
    uint x = scrambleOwen(point, seedX);
    float random1D = convertToUnitInterval(x);
    sampler.dimension += 1u;
    return random1D;
}

// Reference: Brent Burley, "Practical Hash-Based Owen Scrambling", 2020
vec2 sample2D(inout SobolSampler sampler) {
    uint seed = hash(sampler.seed + sampler.dimension);
    uint seedX = hash(seed + 1u);
    uint seedY = hash(seed + 2u);
    uint index = scrambleOwen(sampler.index, seed);
    uvec2 point = getSobolPoint2D(index);
    uint x = scrambleOwen(point.x, seedX);
    uint y = scrambleOwen(point.y, seedY);
    vec2 random2D = vec2(convertToUnitInterval(x), convertToUnitInterval(y));
    sampler.dimension += 2u;
    return random2D;
}

// Reference: Andrew Kensler, "Correlated Multi-Jittered Sampling", 2013
uint permuteIndex(uint index, uint numIndices, uint seed) {
    uint mask = numIndices - 1u;
    mask |= mask >> 1u;
    mask |= mask >> 2u;
    mask |= mask >> 4u;
    mask |= mask >> 8u;
    mask |= mask >> 16u;
    do {
        index ^= seed;
        index *= 0xe170893du;
        index ^= seed >> 16u;
        index ^= (index & mask) >> 4u;
        index ^= seed >> 8u;
        index *= 0x0929eb3fu;
        index ^= seed >> 23u;
        index ^= (index & mask) >> 1u;
        index *= 1u | (seed >> 27u);
        index *= 0x6935fa69u;
        index ^= (index & mask) >> 11u;
        index *= 0x74dcb303u;
        index ^= (index & mask) >> 2u;
        index *= 0x9e501cc3u;
        index ^= (index & mask) >> 2u;
        index *= 0xc860a3dfu;
        index &= mask;
        index ^= index >> 5u;
    } while (index >= numIndices);
    return (index + seed) % numIndices;
}

// Reference: Matt Pharr et al., "Physically Based Rendering: From Theory to Implementation", 2018
float getHammersleyPoint1D(uint index, uint numPoints) { return (float(index) + 0.5f) / float(numPoints); }

// Reference: Matt Pharr et al., "Physically Based Rendering: From Theory to Implementation", 2018
vec2 getHammersleyPoint2D(uint index, uint numPoints) {
    uint numCells = 1u;
    while (numCells < numPoints)
        numCells *= 2u;
    float x = getHammersleyPoint1D(index, numPoints);
    float y = convertToUnitInterval(reverseBits(index)) + 0.5f / float(numCells);
    return vec2(x, y);
}

HammersleySampler seedHammersleySampler(uint numPoints, uint index) {
    return HammersleySampler(0u, index, 0u, numPoints);
}

float sample1D(inout HammersleySampler sampler) {
    uint seed = hash(sampler.seed + sampler.dimension);
    uint index = permuteIndex(sampler.index, sampler.numPoints, seed);
    float random1D = getHammersleyPoint1D(index, sampler.numPoints);
    sampler.dimension += 1u;
    return random1D;
}

vec2 sample2D(inout HammersleySampler sampler) {
    uint seed = hash(sampler.seed + sampler.dimension);
    uint index = permuteIndex(sampler.index, sampler.numPoints, seed);
    vec2 random2D = getHammersleyPoint2D(index, sampler.numPoints);
    sampler.dimension += 2u;
    return random2D;
}

// Reference: G. E. P. Box and Mervin E. Muller, "A Note on the Generation of Random Normal Deviates", 1958
vec2 samplePointStandardNormal(vec2 random2D) {
    float radius = rSqrt(log(1.0f - random2D.x) * -2.0f);
    float angle = random2D.y * pi * 2.0f;
    vec2 point = vec2(cos(angle), sin(angle)) * radius;
    return point;
}

// Reference: Matt Pharr et al., "Physically Based Rendering: From Theory to Implementation", 2018
vec2 samplePointUniformDisk(vec2 random2D) {
    float x = random2D.x * 2.0f - 1.0f;
    float y = random2D.y * 2.0f - 1.0f;
    bool steep = abs(x) < abs(y);
    float radius = steep ? y : x;
    float ratio = steep ? rDiv(x, y) : rDiv(y, x);
    float angle = ratio * pi / 4.0f;
    angle = steep ? pi / 2.0f - angle : angle;
    vec2 point = vec2(cos(angle), sin(angle)) * radius;
    return point;
}

// Reference: Matt Pharr et al., "Physically Based Rendering: From Theory to Implementation", 2018
vec3 sampleDirectionCosineHemisphere(vec2 random2D) {
    vec2 point = samplePointUniformDisk(random2D);
    float z = rSqrt(1.0f - dot(point, point));
    return vec3(point, z);
}

// Reference: Eric Heitz, "Sampling the GGX Distribution of Visible Normals", 2018
vec3 sampleMicrofacetNormalGGX(vec3 outgoingDirection, float alpha, vec2 random2D) {
    vec3 hemisphereDirection = rNormalize(vec3(outgoingDirection.xy * alpha, outgoingDirection.z));
    float sinTheta = length(hemisphereDirection.xy);
    vec3 tangent =
        sinTheta > 0.0f ? vec3(-hemisphereDirection.y, hemisphereDirection.x, 0.0f) / sinTheta : vec3(1.0f, 0.0f, 0.0f);
    vec3 bitangent = cross(hemisphereDirection, tangent);
    mat3 hemisphereBasis = mat3(tangent, bitangent, hemisphereDirection);
    vec2 point = samplePointUniformDisk(random2D);
    float halfChord = rSqrt(1.0f - rPow(point.x, 2u));
    float scale = (1.0f + hemisphereDirection.z) / 2.0f;
    float x = point.x;
    float y = mix(halfChord, point.y, scale);
    float z = rSqrt(1.0f - rPow(x, 2u) - rPow(y, 2u));
    vec3 hemisphereNormal = convertToWorld(hemisphereBasis, vec3(x, y, z));
    vec3 microfacetNormal = rNormalize(vec3(hemisphereNormal.xy * alpha, max(hemisphereNormal.z, 0.0f)));
    return microfacetNormal;
}

// ---------------- diffuse BRDF ---------------- //

vec3 brdfDiffuse(Material material, vec3 incidentDirection, vec3 outgoingDirection) {
    if (incidentDirection.z <= 0.0f || outgoingDirection.z <= 0.0f)
        return vec3(0.0f);
    vec3 brdfValue = material.diffuseReflectance / pi;
    return brdfValue;
}

float pdfDirectionDiffuse(vec3 incidentDirection, vec3 outgoingDirection) {
    if (incidentDirection.z <= 0.0f || outgoingDirection.z <= 0.0f)
        return 0.0f;
    return incidentDirection.z / pi;
}

DirectionSample sampleDirectionDiffuse(Material material, vec3 outgoingDirection, vec2 random2D) {
    if (outgoingDirection.z <= 0.0f)
        return DirectionSample(vec3(0.0f), vec3(0.0f));
    vec3 incidentDirection = sampleDirectionCosineHemisphere(random2D);
    float pdfValue = pdfDirectionDiffuse(incidentDirection, outgoingDirection);
    vec3 brdfValue = brdfDiffuse(material, incidentDirection, outgoingDirection);
    vec3 weight = rDiv(brdfValue * incidentDirection.z, pdfValue);
    return DirectionSample(incidentDirection, weight);
}

// ---------------- specular BRDF ---------------- //

// Reference: Bruce Walter et al., "Microfacet Models for Refraction through Rough Surfaces", 2007
float ndfGGX(vec3 microfacetNormal, float alpha) {
    float cosTheta = microfacetNormal.z;
    float sinTheta = length(microfacetNormal.xy);
    return 1.0f / (rPow(rPow(sinTheta, 2u) / alpha + rPow(cosTheta, 2u) * alpha, 2.0f) * pi);
}

// Reference: Eric Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", 2014
float computeLambdaGGX(vec3 direction, float alpha) {
    float tanTheta = length(direction.xy) / direction.z;
    return (-1.0f + rSqrt(1.0f + rPow(tanTheta * alpha, 2u))) / 2.0f;
}

// Reference: Eric Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", 2014
float computeMaskingGGX(vec3 outgoingDirection, float alpha) {
    return 1.0f / (1.0f + computeLambdaGGX(outgoingDirection, alpha));
}

// Reference: Eric Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", 2014
float computeMaskingShadowingGGX(vec3 incidentDirection, vec3 outgoingDirection, float alpha) {
    return 1.0f / (1.0f + computeLambdaGGX(incidentDirection, alpha) + computeLambdaGGX(outgoingDirection, alpha));
}

vec3 brdfSpecular(Material material, vec3 incidentDirection, vec3 outgoingDirection) {
    if (incidentDirection.z <= 0.0f || outgoingDirection.z <= 0.0f)
        return vec3(0.0f);
    float alpha = rPow(material.specularRoughness, 2.0f);
    vec3 microfacetNormal = rNormalize(incidentDirection + outgoingDirection);
    float D = ndfGGX(microfacetNormal, alpha);
    float G = computeMaskingShadowingGGX(incidentDirection, outgoingDirection, alpha);
    vec3 brdfValue = vec3(D * G / (incidentDirection.z * outgoingDirection.z * 4.0f));
    return brdfValue;
}

float pdfDirectionSpecular(Material material, vec3 incidentDirection, vec3 outgoingDirection) {
    if (incidentDirection.z <= 0.0f || outgoingDirection.z <= 0.0f)
        return 0.0f;
    float alpha = rPow(material.specularRoughness, 2.0f);
    vec3 microfacetNormal = rNormalize(incidentDirection + outgoingDirection);
    float D = ndfGGX(microfacetNormal, alpha);
    float G = computeMaskingGGX(outgoingDirection, alpha);
    float pdfValue = D * G / (outgoingDirection.z * 4.0f);
    return pdfValue;
}

DirectionSample sampleDirectionSpecular(Material material, vec3 outgoingDirection, vec2 random2D) {
    if (outgoingDirection.z <= 0.0f)
        return DirectionSample(vec3(0.0f), vec3(0.0f));
    float alpha = rPow(material.specularRoughness, 2.0f);
    vec3 microfacetNormal = sampleMicrofacetNormalGGX(outgoingDirection, alpha, random2D);
    vec3 incidentDirection = reflect(-outgoingDirection, microfacetNormal);
    float pdfValue = pdfDirectionSpecular(material, incidentDirection, outgoingDirection);
    vec3 brdfValue = brdfSpecular(material, incidentDirection, outgoingDirection);
    vec3 weight = rDiv(brdfValue * incidentDirection.z, pdfValue);
    return DirectionSample(incidentDirection, weight);
}

// ---------------- rough plastic BRDF ---------------- //

float computeFresnelReflectanceSchlick(float refractiveIndex, float cosTheta) {
    float reflectance = rPow((1.0f - refractiveIndex) / (1.0f + refractiveIndex), 2u);
    return mix(rPow(1.0f - cosTheta, 5u), 1.0f, reflectance);
}

vec3 brdfRoughPlastic(Material material, vec3 incidentDirection, vec3 outgoingDirection) {
    if (incidentDirection.z <= 0.0f || outgoingDirection.z <= 0.0f)
        return vec3(0.0f);
    vec3 microfacetNormal = rNormalize(incidentDirection + outgoingDirection);
    float cosTheta = dot(outgoingDirection, microfacetNormal);
    float specularReflectance = computeFresnelReflectanceSchlick(material.refractiveIndex, cosTheta);
    vec3 brdfValueSpecular = brdfSpecular(material, incidentDirection, outgoingDirection);
    vec3 brdfValueDiffuse = brdfDiffuse(material, incidentDirection, outgoingDirection);
    vec3 brdfValue = mix(brdfValueDiffuse, brdfValueSpecular, specularReflectance);
    return brdfValue;
}

float computeSpecularProbabilityRoughPlastic(Material material, vec3 outgoingDirection) {
    float specularReflectance = computeFresnelReflectanceSchlick(material.refractiveIndex, outgoingDirection.z);
    float diffuseReflectance = dot(material.diffuseReflectance, vec3(1.0f / 3.0f)) * (1.0f - specularReflectance);
    float specularProbability = rDiv(specularReflectance, specularReflectance + diffuseReflectance);
    return specularProbability;
}

float pdfDirectionRoughPlastic(Material material, vec3 incidentDirection, vec3 outgoingDirection) {
    if (incidentDirection.z <= 0.0f || outgoingDirection.z <= 0.0f)
        return 0.0f;
    float specularProbability = computeSpecularProbabilityRoughPlastic(material, outgoingDirection);
    float pdfValueSpecular = pdfDirectionSpecular(material, incidentDirection, outgoingDirection);
    float pdfValueDiffuse = pdfDirectionDiffuse(incidentDirection, outgoingDirection);
    float pdfValue = mix(pdfValueDiffuse, pdfValueSpecular, specularProbability);
    return pdfValue;
}

DirectionSample sampleDirectionRoughPlastic(Material material, vec3 outgoingDirection, float random1D, vec2 random2D) {
    if (outgoingDirection.z <= 0.0f)
        return DirectionSample(vec3(0.0f), vec3(0.0f));
    float specularProbability = computeSpecularProbabilityRoughPlastic(material, outgoingDirection);
    vec3 incidentDirection = random1D < specularProbability
                                 ? sampleDirectionSpecular(material, outgoingDirection, random2D).direction
                                 : sampleDirectionDiffuse(material, outgoingDirection, random2D).direction;
    float pdfValue = pdfDirectionRoughPlastic(material, incidentDirection, outgoingDirection);
    vec3 brdfValue = brdfRoughPlastic(material, incidentDirection, outgoingDirection);
    vec3 weight = rDiv(brdfValue * incidentDirection.z, pdfValue);
    return DirectionSample(incidentDirection, weight);
}

vec3 brdf(Material material, vec3 incidentDirection, vec3 outgoingDirection) {
    switch (material.type) {
    case 0u:
        return brdfDiffuse(material, incidentDirection, outgoingDirection);
    case 1u:
        return brdfRoughPlastic(material, incidentDirection, outgoingDirection);
    }
}

DirectionSample sampleDirection(Material material, vec3 outgoingDirection, float random1D, vec2 random2D) {
    switch (material.type) {
    case 0u:
        return sampleDirectionDiffuse(material, outgoingDirection, random2D);
    case 1u:
        return sampleDirectionRoughPlastic(material, outgoingDirection, random1D, random2D);
    }
}

// ---------------- emitter ---------------- //

Material getMaterial(Scene scene, SceneIntersection sceneIntersection) {
    switch (sceneIntersection.objectIndex) {
    case 0:
        return scene.groundObject.material;
    case 1:
        return scene.fractalObject.material;
    }
}

vec3 computeDirectRadiance(Scene scene, Config config, SceneIntersection sceneIntersection, mat3 surfaceBasis,
                           vec3 outgoingDirection, float convergenceTolerance, inout uint maxNumIterations) {
    Material material = getMaterial(scene, sceneIntersection);
    vec3 lightDirection = rNormalize(-scene.directionalLight.direction);
    vec3 incidentDirection = convertToLocal(surfaceBasis, lightDirection);
    vec3 brdfValue = brdf(material, incidentDirection, outgoingDirection);
    if (length(brdfValue) == 0.0f)
        return vec3(0.0f);
    float visibility = computeShadow(scene, config, sceneIntersection, convergenceTolerance, maxNumIterations);
    vec3 radiance = scene.directionalLight.irradiance * brdfValue * incidentDirection.z * visibility;
    return radiance;
}

// ---------------- exact path tracing ---------------- //

vec3 pathTracingExact(Scene scene, Config config, Line ray, float pixelAngle, inout SobolSampler sampler) {
    vec3 radiance = vec3(0.0f);
    vec3 throughput = vec3(1.0f);

    float convergenceTolerance = 0.0f;
    float convergenceSpread = config.sphereTracer.convergenceSpreadRatio * pixelAngle;

    for (int depth = 0;; ++depth) {
        if (config.pathTracer.maxDepth >= 0 && depth == config.pathTracer.maxDepth)
            return radiance;

        uint numIterations = config.sphereTracer.maxNumIterations;
        SceneIntersection sceneIntersection =
            intersectScene(scene, ray, convergenceTolerance, convergenceSpread, numIterations);

        if (sceneIntersection.objectIndex < 0) {
            radiance += throughput * scene.environmentLight.radiance;
            return radiance;
        }

        if (depth == 0) {
            float rayDistance = length(sceneIntersection.position - ray.position);
            convergenceTolerance = convergenceSpread * rayDistance;
            convergenceSpread = 0.0f;
        }

        Material material = getMaterial(scene, sceneIntersection);
        mat3 surfaceBasis = getOrthonormalBasis(sceneIntersection.normal);
        vec3 outgoingDirection = convertToLocal(surfaceBasis, -ray.direction);

        numIterations = config.sphereTracer.maxNumIterations;
        vec3 directRadiance = computeDirectRadiance(scene, config, sceneIntersection, surfaceBasis, outgoingDirection,
                                                    convergenceTolerance, numIterations);
        radiance += throughput * directRadiance;

        float random1D = sample1D(sampler);
        vec2 random2D = sample2D(sampler);
        DirectionSample directionSample = sampleDirection(material, outgoingDirection, random1D, random2D);

        throughput *= directionSample.weight;
        if (length(throughput) == 0.0f)
            return radiance;

        vec3 rayDirection = convertToWorld(surfaceBasis, directionSample.direction);
        float distanceOffset = convergenceTolerance * config.sphereTracer.secondaryRayOffset;
        ray = spawnRay(sceneIntersection, rayDirection, distanceOffset);

        if (config.pathTracer.rrDepth >= 0 && depth >= config.pathTracer.rrDepth) {
            float throughputMax = max(throughput.x, max(throughput.y, throughput.z));
            float rrProbability = min(throughputMax, 1.0f);
            float random1D = sample1D(sampler);
            if (random1D > rrProbability)
                return radiance;
            throughput /= rrProbability;
        }
    }

    return radiance;
}

// ---------------- approximate path tracing ---------------- //

float computeAngularRadius(float solidAngle) { return rACos(1.0f - solidAngle / (pi * 2.0f)); }

vec3 computeRadianceGround(Scene scene) {
    vec3 lightDirection = rNormalize(-scene.directionalLight.direction);
    float cosTheta = max(dot(lightDirection, scene.groundObject.plane.normal), 0.0f);
    vec3 irradiance = scene.directionalLight.irradiance * cosTheta + scene.environmentLight.radiance * pi;
    vec3 brdfValue = scene.groundObject.material.diffuseReflectance / pi;
    vec3 radiance = irradiance * brdfValue;
    return radiance;
}

vec3 computeRadianceSurroundings(Scene scene, vec3 direction) {
    bool upward = dot(direction, scene.groundObject.plane.normal) > 0.0f;
    return upward ? scene.environmentLight.radiance : computeRadianceGround(scene);
}

vec3 computeAlbedoDiffuse(Material material, vec3 outgoingDirection, sampler2D reflectanceTable) {
    if (outgoingDirection.z <= 0.0f)
        return vec3(0.0f);
    if (material.type == 0u)
        return material.diffuseReflectance;
    float specularReflectance = computeFresnelReflectanceSchlick(material.refractiveIndex, 1.0f);
    float integral = texture(reflectanceTable, vec2(outgoingDirection.z, material.specularRoughness)).z;
    vec3 albedo = material.diffuseReflectance * (1.0f - specularReflectance) * integral;
    return albedo;
}

vec3 computeAlbedoSpecular(Material material, vec3 outgoingDirection, sampler2D reflectanceTable) {
    if (outgoingDirection.z <= 0.0f || material.type == 0u)
        return vec3(0.0f);
    float specularReflectance = computeFresnelReflectanceSchlick(material.refractiveIndex, 1.0f);
    vec2 integral = texture(reflectanceTable, vec2(outgoingDirection.z, material.specularRoughness)).xy;
    vec3 albedo = vec3(specularReflectance * integral.x + integral.y);
    return albedo;
}

// Reference: Daniel Wright, "Dynamic Occlusion with Signed Distance Fields", 2015
// Reference: Mark Colbert and Jaroslav Krivanek, "GPU-Based Importance Sampling", 2007
vec3 computeOcclusionDiffuse(Scene scene, Config config, SceneIntersection sceneIntersection, mat3 surfaceBasis,
                             vec3 outgoingDirection, float convergenceTolerance, inout uint maxNumIterations) {
    Material material = getMaterial(scene, sceneIntersection);
    if (outgoingDirection.z <= 0.0f)
        return vec3(1.0f);

    float distanceOffset = convergenceTolerance * config.sphereTracer.secondaryRayOffset;

    vec3 radiance = vec3(0.0f);
    vec3 unoccludedRadiance = vec3(0.0f);

    for (uint i = 0u; i < config.coneTracer.numDiffuseCones; ++i) {
        HammersleySampler sampler = seedHammersleySampler(config.coneTracer.numDiffuseCones, i);

        vec2 random2D = sample2D(sampler);
        DirectionSample directionSample = sampleDirectionDiffuse(material, outgoingDirection, random2D);

        vec3 incidentDirection = directionSample.direction;
        float pdfValue = pdfDirectionDiffuse(incidentDirection, outgoingDirection);
        if (pdfValue <= 0.0f)
            continue;

        vec3 microfacetNormal = rNormalize(incidentDirection + outgoingDirection);
        float cosTheta = dot(outgoingDirection, microfacetNormal);
        float specularReflectance =
            material.type == 0u ? 0.0f : computeFresnelReflectanceSchlick(material.refractiveIndex, cosTheta);

        float horizonAngle = rASin(incidentDirection.z);
        float coneSolidAngle =
            config.coneTracer.solidAngleScale / (float(config.coneTracer.numDiffuseCones) * pdfValue);
        float coneAngularRadius = min(computeAngularRadius(coneSolidAngle), horizonAngle);

        vec3 coneDirection = convertToWorld(surfaceBasis, incidentDirection);
        vec3 coneRadiance =
            computeRadianceSurroundings(scene, coneDirection) * directionSample.weight * (1.0f - specularReflectance);
        float coneVisibility =
            computeOcclusion(config.coneTracer.occlusionTracingType, scene, config, sceneIntersection, coneDirection,
                             distanceOffset, coneAngularRadius, convergenceTolerance, maxNumIterations);

        radiance += coneRadiance;
        unoccludedRadiance += coneRadiance * coneVisibility;
    }

    vec3 visibility = mix(vec3(1.0f), unoccludedRadiance / radiance, greaterThan(radiance, vec3(0.0f)));

    return visibility;
}

// Reference: Daniel Wright, "Dynamic Occlusion with Signed Distance Fields", 2015
// Reference: Mark Colbert and Jaroslav Krivanek, "GPU-Based Importance Sampling", 2007
vec3 computeOcclusionSpecular(Scene scene, Config config, SceneIntersection sceneIntersection, mat3 surfaceBasis,
                              vec3 outgoingDirection, float convergenceTolerance, inout uint maxNumIterations) {
    Material material = getMaterial(scene, sceneIntersection);
    if (outgoingDirection.z <= 0.0f || material.type == 0u)
        return vec3(1.0f);

    float distanceOffset = convergenceTolerance * config.sphereTracer.secondaryRayOffset;

    vec3 radiance = vec3(0.0f);
    vec3 unoccludedRadiance = vec3(0.0f);

    for (uint i = 0u; i < config.coneTracer.numSpecularCones; ++i) {
        HammersleySampler sampler = seedHammersleySampler(config.coneTracer.numSpecularCones, i);

        vec2 random2D = sample2D(sampler);
        DirectionSample directionSample = sampleDirectionSpecular(material, outgoingDirection, random2D);

        vec3 incidentDirection = directionSample.direction;
        float pdfValue = pdfDirectionSpecular(material, incidentDirection, outgoingDirection);
        if (pdfValue <= 0.0f)
            continue;

        vec3 microfacetNormal = rNormalize(incidentDirection + outgoingDirection);
        float cosTheta = dot(outgoingDirection, microfacetNormal);
        float specularReflectance = computeFresnelReflectanceSchlick(material.refractiveIndex, cosTheta);

        float horizonAngle = rASin(incidentDirection.z);
        float coneSolidAngle =
            config.coneTracer.solidAngleScale / (float(config.coneTracer.numSpecularCones) * pdfValue);
        float coneAngularRadius = min(computeAngularRadius(coneSolidAngle), horizonAngle);

        vec3 coneDirection = convertToWorld(surfaceBasis, incidentDirection);
        vec3 coneRadiance =
            computeRadianceSurroundings(scene, coneDirection) * directionSample.weight * specularReflectance;
        float coneVisibility =
            computeOcclusion(config.coneTracer.occlusionTracingType, scene, config, sceneIntersection, coneDirection,
                             distanceOffset, coneAngularRadius, convergenceTolerance, maxNumIterations);

        radiance += coneRadiance;
        unoccludedRadiance += coneRadiance * coneVisibility;
    }

    vec3 visibility = mix(vec3(1.0f), unoccludedRadiance / radiance, greaterThan(radiance, vec3(0.0f)));

    return visibility;
}

// Reference: Brian Karis, "Real Shading in Unreal Engine 4", 2013
vec3 pathTracingApprox(Scene scene, Config config, Line ray, sampler2D reflectanceTable, float pixelAngle) {
    float convergenceTolerance = 0.0f;
    float convergenceSpread = config.sphereTracer.convergenceSpreadRatio * pixelAngle;

    uint numIterations = config.sphereTracer.maxNumIterations;
    SceneIntersection sceneIntersection =
        intersectScene(scene, ray, convergenceTolerance, convergenceSpread, numIterations);

    if (sceneIntersection.objectIndex < 0)
        return scene.environmentLight.radiance;

    float rayDistance = length(sceneIntersection.position - ray.position);
    convergenceTolerance = convergenceSpread * rayDistance;

    Material material = getMaterial(scene, sceneIntersection);
    mat3 surfaceBasis = getOrthonormalBasis(sceneIntersection.normal);
    vec3 outgoingDirection = convertToLocal(surfaceBasis, -ray.direction);

    vec3 radiance = computeDirectRadiance(scene, config, sceneIntersection, surfaceBasis, outgoingDirection,
                                          convergenceTolerance, numIterations);

    float cosTheta = dot(sceneIntersection.normal, scene.groundObject.plane.normal);
    vec3 environmentRadiance = scene.environmentLight.radiance;
    vec3 groundRadiance = computeRadianceGround(scene);
    vec3 diffuseRadiance = mix(groundRadiance, environmentRadiance, (1.0f + cosTheta) / 2.0f);
    vec3 diffuseAlbedo = computeAlbedoDiffuse(material, outgoingDirection, reflectanceTable);
    vec3 diffuseVisibility = computeOcclusionDiffuse(scene, config, sceneIntersection, surfaceBasis, outgoingDirection,
                                                     convergenceTolerance, numIterations);
    radiance += diffuseVisibility * diffuseAlbedo * diffuseRadiance;

    vec3 reflectedDirection = reflect(ray.direction, sceneIntersection.normal);
    vec3 specularRadiance = computeRadianceSurroundings(scene, reflectedDirection);
    vec3 specularAlbedo = computeAlbedoSpecular(material, outgoingDirection, reflectanceTable);
    vec3 specularVisibility = computeOcclusionSpecular(scene, config, sceneIntersection, surfaceBasis,
                                                       outgoingDirection, convergenceTolerance, numIterations);
    radiance += specularVisibility * specularAlbedo * specularRadiance;

    return radiance;
}

// ---------------- ray ---------------- //

Line getRay(Camera camera, vec2 fragCoord) {
    mat4 cameraToWorld = inverse(camera.extrinsicMatrix);
    mat4 pixelToCamera = inverse(camera.intrinsicMatrix);
    mat4 pixelToWorld = cameraToWorld * pixelToCamera;
    vec4 rayPosition = cameraToWorld * vec4(0.0f, 0.0f, 0.0f, 1.0f);
    vec4 rayDirection = pixelToWorld * vec4(fragCoord, 1.0f, 0.0f);
    return Line(rayPosition.xyz, rNormalize(rayDirection.xyz));
}

float getPixelAngle(Camera camera, vec2 fragCoord) {
    mat4 pixelToCamera = inverse(camera.intrinsicMatrix);
    vec4 pixelPosition = pixelToCamera * vec4(fragCoord, 1.0f, 0.0f);
    float pixelArea = abs(determinant(pixelToCamera));
    float pixelDistance = length(pixelPosition.xyz);
    float cosTheta = pixelPosition.z / pixelDistance;
    float solidAngle = pixelArea * cosTheta / rPow(pixelDistance, 2.0f);
    return rSqrt(solidAngle);
}

// ---------------- color ---------------- //

// Reference: IEC 61966-2-1
vec3 encodeSRGB(vec3 color) {
    return mix(color * 12.92f, pow(color, vec3(1.0f / 2.4f)) * 1.055f - 0.055f,
               greaterThanEqual(color, vec3(0.0031308f)));
}

// ---------------- main ---------------- //

void main() {
    float pixelAngle = getPixelAngle(uApp.camera, gl_FragCoord.xy);

    Line ray;
    vec3 fragColor;

    switch (uConfig.pathTracingType) {
    case 0u:
        SobolSampler sampler = seedSobolSampler(gl_FragCoord.xy, uApp.frame);
        vec2 random2D = sample2D(sampler);
        vec2 pixelOffset = samplePointStandardNormal(random2D) * uConfig.reconstFilter.stddev;
        vec2 fragCoord = gl_FragCoord.xy + pixelOffset;
        ray = getRay(uApp.camera, fragCoord);
        fragColor = pathTracingExact(uScene, uConfig, ray, pixelAngle, sampler);
        break;
    case 1u:
        ray = getRay(uApp.camera, gl_FragCoord.xy);
        fragColor = pathTracingApprox(uScene, uConfig, ray, uReflectance, pixelAngle);
        break;
    }

    ivec2 fragCoord = ivec2(gl_FragCoord.xy);
    oAccColor = texelFetch(uAccumulation, fragCoord, 0) + vec4(fragColor, 1.0f);
    oFragColor = vec4(clamp(encodeSRGB(oAccColor.rgb / oAccColor.a), 0.0f, 1.0f), 1.0f);
}
