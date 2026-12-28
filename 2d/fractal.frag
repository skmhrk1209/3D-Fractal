#version 300 es

precision highp int;
precision highp float;

// 0: Julia set, 1: Mandelbrot set
#ifndef FRACTAL_TYPE
#define FRACTAL_TYPE 0
#endif

// ================ classes ================ //

// ---------------- camera ---------------- //

struct Camera {
    vec2 center;
    vec2 extent;
    vec2 resolution;
};

// ---------------- application ---------------- //

struct App {
    Camera camera;
};

// ---------------- scene ---------------- //

struct Fractal {
    uint power;
    vec2 constant;
    uint maxNumIterations;
    float escapeCriterion;
};

struct Palette {
    vec3 colors[3];
    float positions[3];
};

struct Scene {
    Fractal fractal;
    Palette palette;
};

// ================ variables ================ //

// ---------------- uniform ---------------- //

uniform App uApp;
uniform Scene uScene;

// ---------------- varying ---------------- //

out vec4 oFragColor;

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

vec2 cAdd(vec2 c1, vec2 c2) { return c1 + c2; }

vec2 cSub(vec2 c1, vec2 c2) { return c1 - c2; }

float cDot(vec2 c1, vec2 c2) { return dot(c1, c2); }
float cLength(vec2 c) { return length(c); }

vec2 cMul(vec2 c1, vec2 c2) { return vec2(c1.x * c2.x - c1.y * c2.y, c1.y * c2.x + c1.x * c2.y); }
vec2 cMul(vec2 c, float r) { return c * r; }

vec2 cPow(vec2 c, uint n) {
    vec2 p = vec2(1.0f, 0.0f);
    for (uint i = 0u; i < n; ++i) {
        p = cMul(p, c);
    }
    return p;
}

vec2 cDiv(vec2 c, float r) { return rDiv(c, r); }

vec2 cConj(vec2 c) { return vec2(c.x, -c.y); }
vec2 cInv(vec2 c) { return cDiv(cConj(c), cDot(c, c)); }

vec2 cDiv(vec2 c1, vec2 c2) { return cMul(c1, cInv(c2)); }

vec2 cSqrt(vec2 c) {
    float a = rSqrt((cLength(c) + abs(c.x)) / 2.0f);
    float b = rDiv(c.y, a * 2.0f);
    return c.x >= 0.0f ? vec2(a, b) : c.y >= 0.0f ? vec2(b, a) : vec2(-b, -a);
}

vec2 cNormalize(vec2 c) { return rNormalize(c); }

// ---------------- fractals ---------------- //

// Reference: Yumei Dang et al., "Hypercomplex Iterations, Distance Estimation and Higher Dimensional Fractals", 2002
float sdfJulia(Fractal fractal, vec2 w, vec2 c) {
    vec2 dw = vec2(1.0f, 0.0f);
    vec2 dc = vec2(0.0f, 0.0f);

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec2 wp = cPow(w, fractal.power - 1u);

        w = cAdd(cMul(wp, w), c);
        dw = cAdd(cMul(cMul(wp, dw), float(fractal.power)), dc);

        if (cLength(w) > fractal.escapeCriterion)
            break;
    }

    float r = cLength(w);

    if (r <= fractal.escapeCriterion)
        return 0.0f;

    return rDiv(r == 0.0f ? r : r * log(r), cLength(dw) * 2.0f);
}

// Reference: Yumei Dang et al., "Hypercomplex Iterations, Distance Estimation and Higher Dimensional Fractals", 2002
float sdfMandelbrot(Fractal fractal, vec2 w, vec2 c) {
    vec2 dw = vec2(0.0f, 0.0f);
    vec2 dc = vec2(1.0f, 0.0f);

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec2 wp = cPow(w, fractal.power - 1u);

        w = cAdd(cMul(wp, w), c);
        dw = cAdd(cMul(cMul(wp, dw), float(fractal.power)), dc);

        if (cLength(w) > fractal.escapeCriterion)
            break;
    }

    float r = cLength(w);

    if (r <= fractal.escapeCriterion)
        return 0.0f;

    return rDiv(r == 0.0f ? r : r * log(r), cLength(dw) * 2.0f);
}

float sdfFractal(Fractal fractal, vec2 position) {
    vec2 criticalPoint = vec2(0.0f);
#if FRACTAL_TYPE == 0
    return sdfJulia(fractal, position, fractal.constant);
#else
    return sdfMandelbrot(fractal, criticalPoint, position);
#endif
}

// ---------------- palette ---------------- //

vec3 getColor(Palette palette, float position) {
    uint index = 1u;
    for (; index < uint(palette.positions.length()) - 1u; ++index) {
        if (position < palette.positions[index])
            break;
    }
    float prevPosition = palette.positions[index - 1u];
    float nextPosition = palette.positions[index];
    float ratio = rDiv(position - prevPosition, nextPosition - prevPosition);
    vec3 prevColor = palette.colors[index - 1u];
    vec3 nextColor = palette.colors[index];
    return mix(prevColor, nextColor, clamp(ratio, 0.0f, 1.0f));
}

// ---------------- rendering ---------------- //

vec3 renderScene(Scene scene, Camera camera, vec2 position) {
    float sdfValue = sdfFractal(scene.fractal, position);
    float pixelSize = camera.extent.y / camera.resolution.y * 2.0f;
    float weight = sdfValue > 0.0f ? log(sdfValue / pixelSize) / log(camera.extent.y / pixelSize) : 0.0f;
    return getColor(scene.palette, weight);
}

// ---------------- ray ---------------- //

vec2 linearMap(vec2 inVal, vec2 inMin, vec2 inMax, vec2 outMin, vec2 outMax) {
    return (inVal - inMin) / (inMax - inMin) * (outMax - outMin) + outMin;
}

vec2 getPosition(Camera camera, vec2 fragCoord) {
    fragCoord = linearMap(fragCoord, vec2(0.0f), camera.resolution, vec2(-1.0f), vec2(1.0f));
    return camera.center + camera.extent * fragCoord;
}

// ---------------- main ---------------- //

void main() {
    vec2 position = getPosition(uApp.camera, gl_FragCoord.xy);
    vec3 fragColor = renderScene(uScene, uApp.camera, position);
    oFragColor = vec4(fragColor, 1.0f);
}
