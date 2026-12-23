# Rendering 3D Fractals by Sphere Tracing

This is the source code for the blog post ["Rendering 3D Fractals by Sphere Tracing"](https://hirokisakuma.com/blog/rendering-3d-fractals-by-sphere-tracing).

<p align="center">
    <img src="https://github.com/user-attachments/assets/771189fa-1481-4e69-b5d3-5860d0ff283a"><br />
    Path-Traced Mandelbulb
</p>

This repository implements a WebGL 2 renderer for three famous fractals: the Julia set, the Mandelbrot set, and the Mandelbulb.
The intersection of a ray with the surface is found by sphere tracing with a distance estimate, and the surface is shaded by path tracing or its real-time approximation.

| Fragment Shader   | Julia Set | Mandelbrot Set | Mandelbulb |
| ----------------- | --------- | -------------- | ---------- |
| `2d/fractal.frag` | ✅        | ✅             |            |
| `3d/fractal.frag` | ✅        | ✅             | ✅         |

To render the fractals with WebGL in a browser, serve this directory and open `http://localhost:8000`:

```bash
python3 -m http.server
```
