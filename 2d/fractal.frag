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

// ---------------- utilities ---------------- //

float safeDiv(float y, float x) { return y == 0.0f ? y : y / x; }

vec2 linearMap(vec2 inVal, vec2 inMin, vec2 inMax, vec2 outMin, vec2 outMax) {
    return (inVal - inMin) / (inMax - inMin) * (outMax - outMin) + outMin;
}

// ---------------- complex ---------------- //

vec2 cAdd(vec2 c1, vec2 c2) { return c1 + c2; }

vec2 cSub(vec2 c1, vec2 c2) { return c1 - c2; }

vec2 cMul(vec2 c1, vec2 c2) { return vec2(c1.x * c2.x - c1.y * c2.y, c1.y * c2.x + c1.x * c2.y); }

vec2 cPower(vec2 c, uint n) {
    vec2 cp = vec2(1.0f, 0.0f);
    for (uint i = 0u; i < n; ++i) {
        cp = cMul(cp, c);
    }
    return cp;
}

// ---------------- fractals ---------------- //

// Reference: Yumei Dang et al., "Hypercomplex Iterations, Distance Estimation and Higher Dimensional Fractals", 2002
float sdfJulia(Fractal fractal, vec2 z, vec2 c) {
    vec2 dz = vec2(1.0f, 0.0f);
    vec2 dc = vec2(0.0f, 0.0f);

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec2 zp = cPower(z, fractal.power - 1u);

        z = cAdd(cMul(zp, z), c);
        dz = cAdd(float(fractal.power) * cMul(zp, dz), dc);

        if (length(z) > fractal.escapeCriterion)
            break;
    }

    float r = length(z);

    if (r <= fractal.escapeCriterion)
        return 0.0f;

    return (r * log(r)) / (2.0f * length(dz));
}

// Reference: Yumei Dang et al., "Hypercomplex Iterations, Distance Estimation and Higher Dimensional Fractals", 2002
float sdfMandelbrot(Fractal fractal, vec2 z, vec2 c) {
    vec2 dz = vec2(0.0f, 0.0f);
    vec2 dc = vec2(1.0f, 0.0f);

    for (uint i = 0u; i < fractal.maxNumIterations; ++i) {
        vec2 zp = cPower(z, fractal.power - 1u);

        z = cAdd(cMul(zp, z), c);
        dz = cAdd(float(fractal.power) * cMul(zp, dz), dc);

        if (length(z) > fractal.escapeCriterion)
            break;
    }

    float r = length(z);

    if (r <= fractal.escapeCriterion)
        return 0.0f;

    return (r * log(r)) / (2.0f * length(dz));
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
    float ratio = safeDiv(position - prevPosition, nextPosition - prevPosition);
    vec3 prevColor = palette.colors[index - 1u];
    vec3 nextColor = palette.colors[index];
    return mix(prevColor, nextColor, clamp(ratio, 0.0f, 1.0f));
}

// ---------------- rendering ---------------- //

vec3 renderScene(Scene scene, Camera camera, vec2 position) {
    float sdfValue = sdfFractal(scene.fractal, position);
    float pixelSize = 2.0f * camera.extent.y / camera.resolution.y;
    float weight = sdfValue > 0.0f ? log(sdfValue / pixelSize) / log(camera.extent.y / pixelSize) : 0.0f;
    return getColor(scene.palette, weight);
}

// ---------------- ray ---------------- //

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
