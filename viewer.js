// ================ constants ================ //

// ---------------- fractals ---------------- //

// NOTE: In the order of FRACTAL_TYPE of the shaders.
export const FRACTAL_TYPES = ["julia", "mandelbrot", "mandelbulb", "weierbulb"];

// Reference: Inigo Quilez, https://www.shadertoy.com/view/MsfGRr
const JULIA_CONSTANT = {
    amplitude: 0.45,
    phases: [0.5, 3.9, 1.4, 1.1],
    speeds: [1.2, 1.7, 1.3, 2.5],
    offsets: [0.3, 0, 0, 0],
};

// ---------------- shaders ---------------- //

const VERTEX_SOURCE = `#version 300 es

void main() {
    gl_Position = vec4(vec2(gl_VertexID % 2, gl_VertexID / 2) * 4.0f - 1.0f, 0.0f, 1.0f);
}
`;

// ---------------- viewers ---------------- //

const UNSUPPORTED_NOTICE = "WebGL 2 is not available in this browser.";

// ================ functions ================ //

// ---------------- utilities ---------------- //

export function createElement(tag, properties = {}, children = []) {
    const element = Object.assign(document.createElement(tag), properties);
    element.append(...children);
    return element;
}

const downloads = new Map();

export function download(url) {
    if (!downloads.has(url)) {
        const receive = async () => {
            const response = await fetch(url);
            if (!response.ok) throw new Error(`${response.status} ${response.statusText}: ${url}`);
            return response.text();
        };
        downloads.set(url, receive());
    }
    return downloads.get(url);
}

export function defineMacros(source, macros) {
    const definitions = Object.entries(macros).map(([name, value]) => `#define ${name} ${value}\n`);
    return source.replace(/^#version .*\n/, (version) => version + definitions.join(""));
}

// ---------------- vectors ---------------- //

export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export const scale = (a, s) => a.map((x) => x * s);

export const add = (a, b) => a.map((x, i) => x + b[i]);

export const subtract = (a, b) => a.map((x, i) => x - b[i]);

export const normalize = (a) => scale(a, 1 / Math.hypot(...a));

export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// ---------------- fractals ---------------- //

export function getJuliaConstant(time) {
    const { amplitude, phases, speeds, offsets } = JULIA_CONSTANT;
    return phases.map((phase, index) => amplitude * Math.cos(phase + time * speeds[index]) - offsets[index]);
}

// ================ classes ================ //

// ---------------- program ---------------- //

export class Program {
    constructor(gl, fragmentSource) {
        this.gl = gl;
        this.program = gl.createProgram();
        const sources = [
            [gl.VERTEX_SHADER, VERTEX_SOURCE],
            [gl.FRAGMENT_SHADER, fragmentSource],
        ];
        for (const [type, source] of sources) {
            const shader = gl.createShader(type);
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
            gl.attachShader(this.program, shader);
        }
        gl.linkProgram(this.program);
        if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));

        const setters = {
            [gl.FLOAT]: (location, value) => gl.uniform1fv(location, [value].flat()),
            [gl.INT]: (location, value) => gl.uniform1iv(location, [value].flat()),
            [gl.UNSIGNED_INT]: (location, value) => gl.uniform1uiv(location, [value].flat()),
            [gl.SAMPLER_2D]: (location, value) => gl.uniform1iv(location, [value].flat()),
            [gl.FLOAT_VEC2]: (location, value) => gl.uniform2fv(location, value.flat()),
            [gl.FLOAT_VEC3]: (location, value) => gl.uniform3fv(location, value.flat()),
            [gl.FLOAT_VEC4]: (location, value) => gl.uniform4fv(location, value.flat()),
            [gl.INT_VEC2]: (location, value) => gl.uniform2iv(location, value.flat()),
            [gl.FLOAT_MAT4]: (location, value) => gl.uniformMatrix4fv(location, false, value.flat()),
        };
        const numUniforms = gl.getProgramParameter(this.program, gl.ACTIVE_UNIFORMS);
        this.uniforms = Array.from({ length: numUniforms }, (_, index) => {
            const { name, type } = gl.getActiveUniform(this.program, index);
            return {
                // NOTE: An array is one uniform, named after its first element, and its value is the whole array.
                path: name.replace(/\[0\]$/, "").split("."),
                location: gl.getUniformLocation(this.program, name),
                set: setters[type],
            };
        });
    }

    draw(values) {
        const { gl } = this;
        gl.useProgram(this.program);
        for (const { path, location, set } of this.uniforms) {
            const value = path.reduce((object, key) => object[key], values);
            set(location, value);
        }
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
}

// ---------------- viewers ---------------- //

export class Viewer {
    constructor(element) {
        this.element = element;
        this.fractalType = element.dataset.fractal;
        this.time = 0;
        this.lastTime = null;
        this.playing = true;
        this.interval = 0;
        this.visible = false;
        this.loaded = false;
        this.gl = null;
        this.animationFrame = null;

        this.canvas = createElement("canvas");
        element.append(this.canvas);

        new IntersectionObserver(([entry]) => {
            this.visible = entry.isIntersecting;
            this.run();
        }).observe(element);
        document.addEventListener("visibilitychange", () => this.run());
    }

    get running() {
        return this.visible && !document.hidden;
    }

    async load() {
        this.loaded = true;
        // NOTE: A picture can be copied onto the canvas only when the canvas is not antialiased.
        const gl = this.canvas.getContext("webgl2", { antialias: false });
        if (!gl || !(await this.setup(gl))) {
            this.element.replaceWith(createElement("p", { textContent: UNSUPPORTED_NOTICE }));
            return;
        }
        this.gl = gl;
        this.run();
    }

    run() {
        if (!this.running) return;
        if (!this.loaded) this.load();
        else if (this.gl && !this.animationFrame) this.animationFrame = requestAnimationFrame(this.render);
    }

    render = (now) => {
        this.animationFrame = null;
        if (!this.running) {
            this.lastTime = null;
            return;
        }
        if (this.lastTime != null && this.playing) this.time += (now - this.lastTime) / 1000;
        this.interval = this.lastTime == null ? 0 : now - this.lastTime;
        this.lastTime = now;
        const width = Math.round(this.canvas.clientWidth * window.devicePixelRatio);
        const height = Math.round(this.canvas.clientHeight * window.devicePixelRatio);
        if (this.canvas.width !== width || this.canvas.height !== height) {
            this.canvas.width = width;
            this.canvas.height = height;
            this.gl.viewport(0, 0, width, height);
            this.resize(width, height);
        }
        this.draw(width, height);
        this.animationFrame = requestAnimationFrame(this.render);
    };

    async setup(gl) {}

    resize(width, height) {}

    draw(width, height) {}
}
