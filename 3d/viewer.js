import {
    FRACTAL_TYPES,
    Program,
    Viewer,
    add,
    createElement,
    cross,
    defineMacros,
    dot,
    download,
    getJuliaConstant,
    normalize,
    scale,
    subtract,
} from "../viewer.js";

// ================ constants ================ //

// ---------------- scene ---------------- //

const BOUNDING_SPHERE = { position: [0, 0, 0], radius: 2 };

// NOTE: In the order of the type of a material of the shader.
const MATERIAL_TYPES = ["diffuse", "roughPlastic"];

const GROUND_OBJECT = {
    plane: { position: [0, -BOUNDING_SPHERE.radius, 0], normal: [0, 1, 0] },
    material: {
        type: MATERIAL_TYPES.indexOf("diffuse"),
        diffuseReflectance: [1, 1, 1],
        specularRoughness: 1,
        refractiveIndex: 1,
    },
};

const FRACTAL_OBJECTS = {
    julia: {
        fractal: { power: 2, lattice: [1, 0], maxNumIterations: 16, escapeCriterion: 3 },
        material: {
            type: MATERIAL_TYPES.indexOf("roughPlastic"),
            diffuseReflectance: [0.5, 0.5, 0.5],
            specularRoughness: 0.1,
            refractiveIndex: 1.5,
        },
    },
    mandelbrot: {
        fractal: { power: 2, lattice: [1, 0], maxNumIterations: 16, escapeCriterion: 3 },
        material: {
            type: MATERIAL_TYPES.indexOf("roughPlastic"),
            diffuseReflectance: [0.6, 0.6, 0.6],
            specularRoughness: 0.1,
            refractiveIndex: 1.5,
        },
    },
    mandelbulb: {
        fractal: { power: 8, lattice: [1, 0], maxNumIterations: 16, escapeCriterion: 3 },
        material: {
            type: MATERIAL_TYPES.indexOf("diffuse"),
            diffuseReflectance: [0.7, 0.7, 0.7],
            specularRoughness: 0.5,
            refractiveIndex: 1.5,
        },
    },
    weierbulb: {
        fractal: { power: 1, lattice: [8, 0], maxNumIterations: 16, escapeCriterion: 3 },
        material: {
            type: MATERIAL_TYPES.indexOf("diffuse"),
            diffuseReflectance: [0.7, 0.7, 0.7],
            specularRoughness: 0.5,
            refractiveIndex: 1.5,
        },
    },
};

const ENVIRONMENT_LIGHT = { radiance: [0.1, 0.1, 0.1] };

const DIRECTIONAL_LIGHT = {
    direction: getLightDirection(Math.PI / 4, -Math.PI / 4),
    irradiance: [4, 4, 4],
    angularRadius: 0.1,
};

// ---------------- config ---------------- //

// NOTE: In the order of the path tracing type of the shader.
const PATH_TRACING_TYPES = ["pathTracingExact", "pathTracingApprox"];

// NOTE: A negative depth turns its limit off.
const PATH_TRACER = { maxDepth: -1, rrDepth: 5 };

// NOTE: In the order of the tracing types of the shader.
const CONE_TRACING_TYPES = ["sphereTracing", "fixedSteps"];

const CONE_TRACER = {
    numSteps: 10,
    maxDistance: 1,
    numDiffuseCones: 10,
    numSpecularCones: 10,
    solidAngleScale: 1,
    shadowTracingType: CONE_TRACING_TYPES.indexOf("sphereTracing"),
    occlusionTracingType: CONE_TRACING_TYPES.indexOf("fixedSteps"),
};

// NOTE: The estimated distance is a lower bound, and the distance is less than 4 times it (the
// inequality of the article), so that from 4 tolerances off a surface, the estimate is over the
// tolerance.
const SPHERE_TRACER = {
    maxNumIterations: 200,
    secondaryRayOffset: 4,
    convergenceSpreadRatio: 0.5,
};

const RECONST_FILTER = { stddev: 0.5 };

// ---------------- viewer ---------------- //

const CAMERAS = {
    julia: {
        center: [0, 0, 0],
        distance: 4,
        elevation: Math.PI / 8,
        azimuth: (-Math.PI / 4) * 3,
        fieldOfView: Math.PI / 4,
    },
    mandelbrot: {
        center: [-0.5, 0, 0],
        distance: 4,
        elevation: Math.PI / 8,
        azimuth: (-Math.PI / 4) * 3,
        fieldOfView: Math.PI / 4,
    },
    mandelbulb: {
        center: [0, 0, 0],
        distance: 4,
        elevation: Math.PI / 8,
        azimuth: 0,
        fieldOfView: Math.PI / 4,
    },
    weierbulb: {
        center: [0, 0, 0],
        distance: 4,
        elevation: Math.PI / 8,
        azimuth: 0,
        fieldOfView: Math.PI / 4,
    },
};

const ANIMATION = { fractalTypes: ["julia"], timeScale: 0.15 };

const PATH_TRACING_TYPE = "pathTracingApprox";

const MAX_NUM_SAMPLES = 1024;

const CONTROLS = { turnAngle: 2 * Math.PI, zoomScale: 256 };

// ---------------- panel ---------------- //

const PANEL = { enabled: true, width: 1 / 3, updateInterval: 200 };

const RANGE_SCALE = 2;
const LIMITS = {
    specularRoughness: { min: 0.01, max: 1 },
    refractiveIndex: { min: 1 },
    power: { min: 2 },
    constant: { min: -2, max: 2 },
    escapeCriterion: { min: 2 },
    radiance: { min: 0, max: 1 },
    irradiance: { min: 0 },
    angularRadius: { min: 0 },
    depth: { min: -1 },
    numCones: { min: 0 },
    secondaryRayOffset: { min: 0 },
    stddev: { min: 0 },
};

const TWEAKPANE_URL = "https://cdn.jsdelivr.net/npm/tweakpane@4.0.5/dist/tweakpane.min.js";

// ---------------- reflectance table ---------------- //

const REFLECTANCE_TABLE = { size: 32, numSamples: 1024 };

// ---------------- shaders ---------------- //

const TEXTURE_UNITS = { accumulation: 0, reflectance: 1 };

// ================ functions ================ //

// ---------------- camera ---------------- //

// NOTE: A matrix is column-major, as in WebGL. The camera looks along its z axis, and its y axis
// points down, as in OpenCV.
// NOTE: WebGL counts the rows of the pixels upward, against the y axis of the camera.
function getIntrinsicMatrix(fieldOfView, width, height) {
    const focalLength = height / 2 / Math.tan(fieldOfView / 2);
    return [focalLength, 0, 0, 0, 0, -focalLength, 0, 0, width / 2, height / 2, 1, 0, 0, 0, 0, 1];
}

function getExtrinsicMatrix(position, x, z) {
    const y = cross(z, x);
    return [
        x[0],
        y[0],
        z[0],
        0,
        x[1],
        y[1],
        z[1],
        0,
        x[2],
        y[2],
        z[2],
        0,
        -dot(x, position),
        -dot(y, position),
        -dot(z, position),
        1,
    ];
}

// ---------------- lights ---------------- //

// NOTE: The upward direction of the world is +y, and the azimuth turns about it from +z.
function getLightDirection(elevation, azimuth) {
    return [-Math.cos(elevation) * Math.sin(azimuth), -Math.sin(elevation), -Math.cos(elevation) * Math.cos(azimuth)];
}

// ---------------- reflectance table ---------------- //

// Reference: Matt Pharr et al., "Physically Based Rendering: From Theory to Implementation", 2018
function computeRadicalInverse(index, base) {
    let inverse = 0;
    for (let digit = 1 / base; index > 0; digit /= base) {
        inverse += (index % base) * digit;
        index = Math.floor(index / base);
    }
    return inverse;
}

// Reference: Matt Pharr et al., "Physically Based Rendering: From Theory to Implementation", 2018
function getHammersleyPoint1D(index, numPoints) {
    return (index + 0.5) / numPoints;
}

// Reference: Matt Pharr et al., "Physically Based Rendering: From Theory to Implementation", 2018
function getHammersleyPoint2D(index, numPoints) {
    let numCells = 1;
    while (numCells < numPoints) numCells *= 2;
    const x = getHammersleyPoint1D(index, numPoints);
    const y = computeRadicalInverse(index, 2) + 0.5 / numCells;
    return [x, y];
}

// Reference: Eric Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", 2014
function computeLambdaGGX(direction, alpha) {
    const tanTheta = Math.hypot(direction[0], direction[1]) / direction[2];
    return (-1 + Math.sqrt(1 + (tanTheta * alpha) ** 2)) / 2;
}

// Reference: Eric Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", 2014
function computeMaskingShadowingGGX(incidentDirection, outgoingDirection, alpha) {
    return 1 / (1 + computeLambdaGGX(incidentDirection, alpha) + computeLambdaGGX(outgoingDirection, alpha));
}

// Reference: Brian Karis, "Real Shading in Unreal Engine 4", 2013
function computeReflectanceIntegrals(outgoingDirection, specularRoughness) {
    const alpha = specularRoughness ** 2;
    let [specularScale, specularBias, diffuseScale] = [0, 0, 0];
    for (let i = 0; i < REFLECTANCE_TABLE.numSamples; ++i) {
        const random2D = getHammersleyPoint2D(i, REFLECTANCE_TABLE.numSamples);
        const angle = 2 * Math.PI * random2D[0];
        {
            const cosThetaNormal = Math.sqrt((1 - random2D[1]) / (1 + (alpha ** 2 - 1) * random2D[1]));
            const sinThetaNormal = Math.sqrt(1 - cosThetaNormal ** 2);
            const microfacetNormal = [
                sinThetaNormal * Math.cos(angle),
                sinThetaNormal * Math.sin(angle),
                cosThetaNormal,
            ];
            const cosTheta = dot(outgoingDirection, microfacetNormal);
            const incidentDirection = subtract(scale(microfacetNormal, 2 * cosTheta), outgoingDirection);
            if (incidentDirection[2] > 0) {
                const G = computeMaskingShadowingGGX(incidentDirection, outgoingDirection, alpha);
                const weight = (G * cosTheta) / (microfacetNormal[2] * outgoingDirection[2]);
                const fresnelWeight = (1 - cosTheta) ** 5;
                specularScale += (1 - fresnelWeight) * weight;
                specularBias += fresnelWeight * weight;
            }
        }
        {
            const sinThetaIncident = Math.sqrt(random2D[1]);
            const incidentDirection = [
                sinThetaIncident * Math.cos(angle),
                sinThetaIncident * Math.sin(angle),
                Math.sqrt(1 - random2D[1]),
            ];
            const halfVector = add(incidentDirection, outgoingDirection);
            const cosTheta = dot(outgoingDirection, halfVector) / Math.hypot(...halfVector);
            const fresnelWeight = (1 - cosTheta) ** 5;
            diffuseScale += 1 - fresnelWeight;
        }
    }
    return scale([specularScale, specularBias, diffuseScale], 1 / REFLECTANCE_TABLE.numSamples);
}

// NOTE: A texel lies at the cosine of the outgoing direction across, and at the roughness upward.
let reflectanceTable = null;

function getReflectanceTable() {
    if (!reflectanceTable) {
        reflectanceTable = new Float32Array(REFLECTANCE_TABLE.size ** 2 * 3);
        for (let j = 0; j < REFLECTANCE_TABLE.size; ++j) {
            for (let i = 0; i < REFLECTANCE_TABLE.size; ++i) {
                const specularRoughness = (j + 0.5) / REFLECTANCE_TABLE.size;
                const cosTheta = (i + 0.5) / REFLECTANCE_TABLE.size;
                const outgoingDirection = [Math.sqrt(1 - cosTheta ** 2), 0, cosTheta];
                const integrals = computeReflectanceIntegrals(outgoingDirection, specularRoughness);
                reflectanceTable.set(integrals, (j * REFLECTANCE_TABLE.size + i) * 3);
            }
        }
    }
    return reflectanceTable;
}

// ---------------- panel ---------------- //

async function createPanel(viewer) {
    const { Pane } = await import(TWEAKPANE_URL);
    const container = createElement("div", { className: "panel" });
    container.style.width = `${100 * PANEL.width}%`;
    viewer.element.append(container);
    const pane = new Pane({ container, title: "Parameters", expanded: false });

    const { scene, config } = viewer;

    const getRangeOptions = (values, { min, max } = {}) => ({
        min: min ?? Math.min(...values) / RANGE_SCALE,
        max: max ?? Math.max(...values) * RANGE_SCALE,
    });
    const getIntegerOptions = (values, limits) => ({ ...getRangeOptions(values, limits), step: 1 });
    const getChoiceOptions = (names) => ({
        options: Object.fromEntries(names.map((name, index) => [name, index])),
    });
    const pointKeys = ["x", "y", "z", "w"];
    const convertToPoint = (vector) => Object.fromEntries(vector.map((value, index) => [pointKeys[index], value]));
    const convertFromPoint = (point) => pointKeys.filter((key) => key in point).map((key) => point[key]);

    const restart = () => (viewer.changed = true);
    const addFolder = (parent, title) => parent.addFolder({ title, expanded: false });
    const bind = (folder, object, key, options) => folder.addBinding(object, key, options).on("change", restart);
    const derive = (folder, label, get, set, options) => {
        const shown = { [label]: get() };
        let updating = false;
        const binding = folder.addBinding(shown, label, options).on("change", () => {
            if (updating) return;
            set(shown[label]);
            restart();
        });
        binding.update = () => {
            if (JSON.stringify(get()) === JSON.stringify(shown[label])) return;
            shown[label] = get();
            updating = true;
            binding.refresh();
            updating = false;
        };
        return binding;
    };
    const updatedBindings = [];
    const getVectorAccessors = (object, key) => [
        () => convertToPoint(object[key]),
        (point) => (object[key] = convertFromPoint(point)),
    ];
    const getDirectionAccessors = (object, key) => [
        () => convertToPoint(object[key]),
        (point) => {
            const length = Math.hypot(...convertFromPoint(point));
            if (length > 0) object[key] = scale(convertFromPoint(point), 1 / length);
        },
    ];
    const getColorAccessors = (object, key) => [
        () => ({ r: object[key][0], g: object[key][1], b: object[key][2] }),
        ({ r, g, b }) => (object[key] = [r, g, b]),
    ];

    const materials = [GROUND_OBJECT, ...Object.values(FRACTAL_OBJECTS)].map((object) => object.material);
    const specularRoughnesses = materials.map((material) => material.specularRoughness);
    const refractiveIndices = materials.map((material) => material.refractiveIndex);
    const bindMaterial = (folder, material) => {
        bind(folder, material, "type", getChoiceOptions(MATERIAL_TYPES));
        derive(folder, "diffuseReflectance", ...getColorAccessors(material, "diffuseReflectance"), {
            color: { type: "float" },
        });
        const specularRoughnessOptions = getRangeOptions(specularRoughnesses, LIMITS.specularRoughness);
        bind(folder, material, "specularRoughness", specularRoughnessOptions);
        const refractiveIndexOptions = getRangeOptions(refractiveIndices, LIMITS.refractiveIndex);
        bind(folder, material, "refractiveIndex", refractiveIndexOptions);
    };

    const sceneFolder = addFolder(pane, "scene");

    const { boundingSphere } = scene;
    const boundingSphereFolder = addFolder(sceneFolder, "boundingSphere");
    derive(boundingSphereFolder, "position", ...getVectorAccessors(boundingSphere, "position"), {});
    bind(boundingSphereFolder, boundingSphere, "radius", getRangeOptions([BOUNDING_SPHERE.radius]));

    const { groundObject } = scene;
    const groundObjectFolder = addFolder(sceneFolder, "groundObject");
    const planeFolder = addFolder(groundObjectFolder, "plane");
    derive(planeFolder, "position", ...getVectorAccessors(groundObject.plane, "position"), {});
    derive(planeFolder, "normal", ...getDirectionAccessors(groundObject.plane, "normal"), {});
    bindMaterial(addFolder(groundObjectFolder, "material"), groundObject.material);

    const { fractalObject } = scene;
    const fractalObjectFolder = addFolder(sceneFolder, "fractalObject");
    const fractalFolder = addFolder(fractalObjectFolder, "fractal");
    const fractals = Object.values(FRACTAL_OBJECTS).map((object) => object.fractal);
    const powers = fractals.map((fractal) => fractal.power);
    const lattices = fractals.flatMap((fractal) => fractal.lattice);
    const maxNumIterations = fractals.map((fractal) => fractal.maxNumIterations);
    const escapeCriteria = fractals.map((fractal) => fractal.escapeCriterion);
    if (viewer.fractalType === "weierbulb") {
        const latticeOptions = getIntegerOptions(lattices);
        const latticeAccessors = getVectorAccessors(fractalObject.fractal, "lattice");
        derive(fractalFolder, "lattice", ...latticeAccessors, { ...latticeOptions, min: -latticeOptions.max });
    } else {
        bind(fractalFolder, fractalObject.fractal, "power", getIntegerOptions(powers, LIMITS.power));
    }
    if (ANIMATION.fractalTypes.includes(viewer.fractalType)) {
        const constantAccessors = getVectorAccessors(fractalObject.fractal, "constant");
        updatedBindings.push(derive(fractalFolder, "constant", ...constantAccessors, LIMITS.constant));
    }
    bind(fractalFolder, fractalObject.fractal, "maxNumIterations", getIntegerOptions(maxNumIterations));
    const escapeCriterionOptions = getRangeOptions(escapeCriteria, LIMITS.escapeCriterion);
    bind(fractalFolder, fractalObject.fractal, "escapeCriterion", escapeCriterionOptions);
    bindMaterial(addFolder(fractalObjectFolder, "material"), fractalObject.material);

    const { environmentLight } = scene;
    const environmentLightFolder = addFolder(sceneFolder, "environmentLight");
    const radianceOptions = getRangeOptions(ENVIRONMENT_LIGHT.radiance, LIMITS.radiance);
    const radianceAccessors = getVectorAccessors(environmentLight, "radiance");
    derive(environmentLightFolder, "radiance", ...radianceAccessors, radianceOptions);

    const { directionalLight } = scene;
    const directionalLightFolder = addFolder(sceneFolder, "directionalLight");
    derive(directionalLightFolder, "direction", ...getDirectionAccessors(directionalLight, "direction"), {});
    const irradianceOptions = getRangeOptions(DIRECTIONAL_LIGHT.irradiance, LIMITS.irradiance);
    const irradianceAccessors = getVectorAccessors(directionalLight, "irradiance");
    derive(directionalLightFolder, "irradiance", ...irradianceAccessors, irradianceOptions);
    const angularRadiusOptions = getRangeOptions([DIRECTIONAL_LIGHT.angularRadius], LIMITS.angularRadius);
    bind(directionalLightFolder, directionalLight, "angularRadius", angularRadiusOptions);

    const configFolder = addFolder(pane, "config");

    const { pathTracer } = config;
    const pathTracerFolder = addFolder(configFolder, "pathTracer");
    const depthOptions = getIntegerOptions([PATH_TRACER.rrDepth], LIMITS.depth);
    bind(pathTracerFolder, pathTracer, "maxDepth", depthOptions);
    bind(pathTracerFolder, pathTracer, "rrDepth", depthOptions);

    const { coneTracer } = config;
    const coneTracerFolder = addFolder(configFolder, "coneTracer");
    const numConesOptions = getIntegerOptions(
        [CONE_TRACER.numDiffuseCones, CONE_TRACER.numSpecularCones],
        LIMITS.numCones,
    );
    bind(coneTracerFolder, coneTracer, "numSteps", getIntegerOptions([CONE_TRACER.numSteps]));
    bind(coneTracerFolder, coneTracer, "maxDistance", getRangeOptions([CONE_TRACER.maxDistance]));
    bind(coneTracerFolder, coneTracer, "numDiffuseCones", numConesOptions);
    bind(coneTracerFolder, coneTracer, "numSpecularCones", numConesOptions);
    const solidAngleScaleOptions = getRangeOptions([CONE_TRACER.solidAngleScale]);
    bind(coneTracerFolder, coneTracer, "solidAngleScale", solidAngleScaleOptions);
    bind(coneTracerFolder, coneTracer, "shadowTracingType", getChoiceOptions(CONE_TRACING_TYPES));
    bind(coneTracerFolder, coneTracer, "occlusionTracingType", getChoiceOptions(CONE_TRACING_TYPES));

    const { sphereTracer } = config;
    const sphereTracerFolder = addFolder(configFolder, "sphereTracer");
    const maxNumIterationsOptions = getIntegerOptions([SPHERE_TRACER.maxNumIterations]);
    const secondaryRayOffsetOptions = getRangeOptions([SPHERE_TRACER.secondaryRayOffset], LIMITS.secondaryRayOffset);
    const convergenceSpreadRatioOptions = getRangeOptions([SPHERE_TRACER.convergenceSpreadRatio]);
    bind(sphereTracerFolder, sphereTracer, "maxNumIterations", maxNumIterationsOptions);
    bind(sphereTracerFolder, sphereTracer, "secondaryRayOffset", secondaryRayOffsetOptions);
    bind(sphereTracerFolder, sphereTracer, "convergenceSpreadRatio", convergenceSpreadRatioOptions);

    const { reconstFilter } = config;
    const reconstFilterFolder = addFolder(configFolder, "reconstFilter");
    const stddevOptions = getRangeOptions([RECONST_FILTER.stddev], LIMITS.stddev);
    bind(reconstFilterFolder, reconstFilter, "stddev", stddevOptions);

    const viewerFolder = addFolder(pane, "viewer");
    updatedBindings.push(
        derive(
            viewerFolder,
            "position",
            () => convertToPoint(viewer.getPosition()),
            (point) => viewer.setPosition(convertFromPoint(point)),
            {},
        ),
        derive(
            viewerFolder,
            "distance",
            () => viewer.distance,
            (value) => {
                if (value > 0) viewer.distance = value;
            },
            {},
        ),
        derive(
            viewerFolder,
            "elevation",
            () => viewer.elevation,
            (value) => (viewer.elevation = value),
            {},
        ),
        derive(
            viewerFolder,
            "azimuth",
            () => viewer.azimuth,
            (value) => (viewer.azimuth = value),
            {},
        ),
    );
    setInterval(() => updatedBindings.forEach((binding) => binding.update()), PANEL.updateInterval);
    const fieldsOfView = Object.values(CAMERAS).map((camera) => camera.fieldOfView);
    bind(viewerFolder, viewer, "fieldOfView", getRangeOptions(fieldsOfView));
    bind(viewerFolder, viewer, "maxNumSamples", getIntegerOptions([MAX_NUM_SAMPLES]));
    viewerFolder.addBinding(viewer, "numSamples", {
        readonly: true,
        format: (value) => value.toFixed(0),
    });
    viewerFolder.addBinding(viewer, "interval", {
        readonly: true,
        format: (value) => `${value.toFixed(0)} ms`,
    });

    pane.addButton({ title: "Copy Parameters" }).on("click", () => {
        const { distance, elevation, azimuth, fieldOfView, maxNumSamples } = viewer;
        const position = viewer.getPosition();
        const parameters = {
            scene,
            config,
            viewer: { position, distance, elevation, azimuth, fieldOfView, maxNumSamples },
        };
        navigator.clipboard.writeText(JSON.stringify(parameters, null, 2));
    });
}

// ================ classes ================ //

// ---------------- target ---------------- //

// NOTE: The attachments are in the order of the outputs of the shader: the sum of the frames, in
// a texture of floats, and the picture for the display.
class Target {
    constructor(gl, width, height) {
        this.gl = gl;
        this.size = [width, height];
        this.texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.texture);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, width, height);
        // NOTE: A texture of floats cannot be interpolated.
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        this.picture = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, this.picture);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, width, height);
        this.framebuffer = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.framebuffer);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.texture, 0);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.RENDERBUFFER, this.picture);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    }

    clear() {
        const { gl } = this;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.framebuffer);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
    }

    show() {
        const { gl } = this;
        const [width, height] = this.size;
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.framebuffer);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
        gl.readBuffer(gl.COLOR_ATTACHMENT1);
        gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
        gl.readBuffer(gl.COLOR_ATTACHMENT0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    delete() {
        this.gl.deleteFramebuffer(this.framebuffer);
        this.gl.deleteRenderbuffer(this.picture);
        this.gl.deleteTexture(this.texture);
    }
}

// ---------------- viewers ---------------- //

class Viewer3D extends Viewer {
    constructor(element) {
        super(element);
        const camera = CAMERAS[this.fractalType];
        this.center = camera.center;
        this.distance = camera.distance;
        this.elevation = camera.elevation;
        this.azimuth = camera.azimuth;
        this.fieldOfView = camera.fieldOfView;
        this.playing = ANIMATION.fractalTypes.includes(this.fractalType);
        this.pathTracingType = PATH_TRACING_TYPE;
        this.program = null;
        this.targets = null;
        this.changed = true;
        this.numSamples = 0;
        this.maxNumSamples = MAX_NUM_SAMPLES;
        this.scene = structuredClone({
            boundingSphere: BOUNDING_SPHERE,
            groundObject: GROUND_OBJECT,
            fractalObject: FRACTAL_OBJECTS[this.fractalType],
            environmentLight: ENVIRONMENT_LIGHT,
            directionalLight: DIRECTIONAL_LIGHT,
        });
        this.scene.fractalObject.fractal.constant = getJuliaConstant(ANIMATION.timeScale * this.time);
        this.config = structuredClone({
            pathTracer: PATH_TRACER,
            coneTracer: CONE_TRACER,
            sphereTracer: SPHERE_TRACER,
            reconstFilter: RECONST_FILTER,
        });

        element.classList.add("turnable");
        element.addEventListener("pointerdown", (event) => {
            if (!event.target.closest("button, .panel")) element.setPointerCapture(event.pointerId);
        });
        element.addEventListener("pointermove", (event) => {
            if (element.hasPointerCapture(event.pointerId)) this.turnCamera(event);
        });
        element.addEventListener("wheel", (event) => this.zoomCamera(event), { passive: false });

        this.pathTracingButton = createElement("button", {
            textContent: "Path Tracing",
            onclick: () => this.togglePathTracing(),
        });
        this.animationButton = this.playing
            ? createElement("button", { textContent: "Animation", onclick: () => this.togglePlaying() })
            : null;
        const buttons = [this.pathTracingButton, this.animationButton].filter(Boolean);
        element.append(createElement("div", { className: "buttons controls" }, buttons));
        this.updateButtons();
        if (PANEL.enabled) createPanel(this).catch(console.warn);
    }

    togglePathTracing() {
        this.pathTracingType = this.pathTracingType === "pathTracingExact" ? "pathTracingApprox" : "pathTracingExact";
        this.changed = true;
        this.updateButtons();
    }

    togglePlaying() {
        this.playing = !this.playing;
        this.updateButtons();
    }

    updateButtons() {
        this.pathTracingButton.ariaPressed = this.pathTracingType === "pathTracingExact";
        if (this.animationButton) this.animationButton.ariaPressed = this.playing;
    }

    turnCamera(event) {
        const angle = CONTROLS.turnAngle / this.element.clientHeight;
        this.azimuth -= event.movementX * angle;
        this.elevation += event.movementY * angle;
        this.changed = true;
    }

    zoomCamera(event) {
        if (!event.ctrlKey && !event.metaKey) return;
        event.preventDefault();
        this.distance *= 2 ** (event.deltaY / CONTROLS.zoomScale);
        this.changed = true;
    }

    async setup(gl) {
        if (!gl.getExtension("EXT_color_buffer_float")) return false;
        const source = await download(new URL("fractal.frag", import.meta.url).href);
        const macros = { FRACTAL_TYPE: FRACTAL_TYPES.indexOf(this.fractalType) };
        this.program = new Program(gl, defineMacros(source, macros));

        gl.activeTexture(gl.TEXTURE0 + TEXTURE_UNITS.reflectance);
        gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
        const size = REFLECTANCE_TABLE.size;
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB16F, size, size, 0, gl.RGB, gl.FLOAT, getReflectanceTable());
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.activeTexture(gl.TEXTURE0 + TEXTURE_UNITS.accumulation);
        return true;
    }

    resize(width, height) {
        this.targets?.forEach((target) => target.delete());
        this.targets = [new Target(this.gl, width, height), new Target(this.gl, width, height)];
        this.changed = true;
    }

    draw(width, height) {
        const { gl } = this;
        const moving = this.changed || this.playing;
        this.changed = false;
        if (moving) this.numSamples = 0;
        else if (this.pathTracingType === "pathTracingApprox" || this.numSamples >= this.maxNumSamples) return;

        const [previous, current] = this.targets;
        if (this.numSamples === 0) previous.clear();
        gl.bindFramebuffer(gl.FRAMEBUFFER, current.framebuffer);
        gl.bindTexture(gl.TEXTURE_2D, previous.texture);
        if (this.playing) this.scene.fractalObject.fractal.constant = getJuliaConstant(ANIMATION.timeScale * this.time);
        this.program.draw({
            uApp: { frame: this.numSamples, camera: this.getCamera(width, height) },
            uScene: this.scene,
            uConfig: {
                pathTracingType: PATH_TRACING_TYPES.indexOf(this.pathTracingType),
                ...this.config,
            },
            uAccumulation: TEXTURE_UNITS.accumulation,
            uReflectance: TEXTURE_UNITS.reflectance,
        });
        if (this.pathTracingType === "pathTracingExact") this.numSamples += 1;
        this.targets.reverse();
        current.show();
    }

    getPosition() {
        const offset = [
            this.distance * Math.cos(this.elevation) * Math.sin(this.azimuth),
            this.distance * Math.sin(this.elevation),
            this.distance * Math.cos(this.elevation) * Math.cos(this.azimuth),
        ];
        return add(this.center, offset);
    }

    setPosition(position) {
        const offset = subtract(position, this.center);
        const distance = Math.hypot(...offset);
        if (distance === 0) return;
        this.distance = distance;
        this.elevation = Math.asin(offset[1] / distance);
        this.azimuth = Math.atan2(offset[0], offset[2]);
    }

    getCamera(width, height) {
        const position = this.getPosition();
        const x = [Math.cos(this.azimuth), 0, -Math.sin(this.azimuth)];
        const z = normalize(subtract(this.center, position));
        return {
            intrinsicMatrix: getIntrinsicMatrix(this.fieldOfView, width, height),
            extrinsicMatrix: getExtrinsicMatrix(position, x, z),
        };
    }
}

// ================ main ================ //

document.querySelectorAll('.viewer[data-dimension="3"]').forEach((element) => new Viewer3D(element));
