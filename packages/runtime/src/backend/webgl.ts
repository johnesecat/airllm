/**
 * WebGL2 backend — fallback for devices without WebGPU.
 * Uses floating-point textures for tensor storage and GLSL compute shaders.
 * Significantly slower than WebGPU but broadly compatible (iOS Safari 15+).
 *
 * Limitations vs WebGPU:
 * - No compute shaders → uses fragment shaders with FBO ping-pong
 * - Max texture size limits tensor dimensions (~16384 on most GPUs)
 * - No storage buffers → textures only
 * - Higher CPU overhead per operation
 */

import type { Backend } from "./types.js";

export class WebGLBackend implements Backend {
  readonly name = "webgl" as const;
  private gl!: WebGL2RenderingContext;
  private canvas!: HTMLCanvasElement | OffscreenCanvas;

  static isAvailable(): boolean {
    try {
      const canvas = document.createElement("canvas");
      return canvas.getContext("webgl2") !== null;
    } catch {
      return false;
    }
  }

  async initialize(): Promise<void> {
    // Use OffscreenCanvas if available (Web Worker context)
    if (typeof OffscreenCanvas !== "undefined") {
      this.canvas = new OffscreenCanvas(1, 1);
    } else {
      this.canvas = document.createElement("canvas");
      this.canvas.style.display = "none";
      document.body.appendChild(this.canvas as HTMLCanvasElement);
    }

    const gl = this.canvas.getContext("webgl2", {
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
    });
    if (!gl) throw new Error("WebGL2 context creation failed");
    this.gl = gl;

    // Check for required extensions
    const requiredExts = ["EXT_color_buffer_float", "OES_texture_float_linear"];
    for (const ext of requiredExts) {
      if (!gl.getExtension(ext)) {
        throw new Error(`WebGL2 missing required extension: ${ext}`);
      }
    }

    console.log(`[WebGL] Initialized — max texture: ${gl.getParameter(gl.MAX_TEXTURE_SIZE)}`);
  }

  /**
   * Matrix multiply via fragment shader + FBO.
   * A: [M, K] stored as RGBA32F texture (4 values per texel)
   * B: [K, N] stored as RGBA32F texture
   * Output: [M, N] texture
   */
  matmul(
    A: WebGLTexture,
    B: WebGLTexture,
    M: number,
    K: number,
    N: number,
  ): WebGLTexture {
    const gl = this.gl;

    const vs = `#version 300 es
      in vec2 position;
      out vec2 vTexCoord;
      void main() {
        vTexCoord = position * 0.5 + 0.5;
        gl_Position = vec4(position, 0.0, 1.0);
      }`;

    const fs = `#version 300 es
      precision highp float;
      uniform sampler2D uA;
      uniform sampler2D uB;
      uniform int uK;
      uniform int uN;
      out vec4 fragColor;
      void main() {
        ivec2 coord = ivec2(gl_FragCoord.xy);
        int row = coord.y;
        int col = coord.x;
        float acc = 0.0;
        for (int k = 0; k < uK; k++) {
          float a = texelFetch(uA, ivec2(k, row), 0).r;
          float b = texelFetch(uB, ivec2(col, k), 0).r;
          acc += a * b;
        }
        fragColor = vec4(acc, 0.0, 0.0, 1.0);
      }`;

    const program = this.compileProgram(vs, fs);
    const outputTex = this.createTexture(N, M);
    const fbo = gl.createFramebuffer()!;

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outputTex, 0);
    gl.viewport(0, 0, N, M);
    gl.useProgram(program);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, A);
    gl.uniform1i(gl.getUniformLocation(program, "uA"), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, B);
    gl.uniform1i(gl.getUniformLocation(program, "uB"), 1);

    gl.uniform1i(gl.getUniformLocation(program, "uK"), K);
    gl.uniform1i(gl.getUniformLocation(program, "uN"), N);

    this.drawFullscreenQuad();

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fbo);
    gl.deleteProgram(program);

    return outputTex;
  }

  createTexture(width: number, height: number, data?: Float32Array): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.R32F, width, height, 0,
      gl.RED, gl.FLOAT, data ?? null,
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private compileProgram(vs: string, fs: string): WebGLProgram {
    const gl = this.gl;
    const compile = (type: number, src: string) => {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, src);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error(`Shader compile error: ${gl.getShaderInfoLog(shader)}`);
      }
      return shader;
    };
    const prog = gl.createProgram()!;
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
    }
    return prog;
  }

  private drawFullscreenQuad(): void {
    const gl = this.gl;
    const buf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.deleteBuffer(buf);
  }

  memoryInfo() {
    return { allocated: 0, peak: 0, unit: "bytes" };
  }
}
