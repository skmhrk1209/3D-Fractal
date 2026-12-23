import {
    FRACTAL_TYPES,
    Program,
    Viewer,
    add,
    defineMacros,
    download,
    getJuliaConstant,
    scale,
    subtract,
} from "../viewer.js";

// ================ constants ================ //

// ---------------- scene ---------------- //

const FRACTALS = {
    julia: { power: 2, maxNumIterations: 512, escapeCriterion: 256 },
    mandelbrot: { power: 2, maxNumIterations: 512, escapeCriterion: 256 },
};

const PALETTE = {
    colors: [
        [0, 0, 0],
        [30 / 255, 144 / 255, 255 / 255],
        [1, 1, 1],
    ],
    positions: [0, 0.1, 1],
};

// ---------------- viewer ---------------- //

// NOTE: The extent is half the height of the view, and the width follows the shape of the canvas.
// Reference: Wikipedia, https://en.wikipedia.org/wiki/Misiurewicz_point
const CAMERAS = {
    julia: { center: [0, 0], extent: 2, zoom: null },
    mandelbrot: {
        center: [-1, 0],
        extent: 3,
        zoom: { target: [-0.77568377, 0.13646737], rate: 0.5, period: 25 },
    },
};

const ANIMATION = { timeScale: 0.3 };

// ================ classes ================ //

// ---------------- viewers ---------------- //

class Viewer2D extends Viewer {
    constructor(element) {
        super(element);
        this.program = null;
        this.scene = structuredClone({
            fractal: FRACTALS[this.fractalType],
            palette: PALETTE,
        });
        this.scene.fractal.constant = getJuliaConstant(ANIMATION.timeScale * this.time).slice(0, 2);
    }

    async setup(gl) {
        const source = await download(new URL("fractal.frag", import.meta.url).href);
        const macros = { FRACTAL_TYPE: FRACTAL_TYPES.indexOf(this.fractalType) };
        this.program = new Program(gl, defineMacros(source, macros));
        return true;
    }

    draw(width, height) {
        this.scene.fractal.constant = getJuliaConstant(ANIMATION.timeScale * this.time).slice(0, 2);
        this.program.draw({ uApp: { camera: this.getCamera(width, height) }, uScene: this.scene });
    }

    getCamera(width, height) {
        const { center, extent, zoom } = CAMERAS[this.fractalType];
        const zoomScale = zoom ? Math.exp(-zoom.rate * (this.time % zoom.period)) : 1;
        const zoomTarget = zoom ? zoom.target : center;
        return {
            center: add(zoomTarget, scale(subtract(center, zoomTarget), zoomScale)),
            extent: scale([(extent * width) / height, extent], zoomScale),
            resolution: [width, height],
        };
    }
}

// ================ main ================ //

document.querySelectorAll('.viewer[data-dimension="2"]').forEach((element) => new Viewer2D(element));
