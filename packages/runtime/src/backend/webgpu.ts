/**
 * WebGPU backend — manages device, pipeline cache, and buffer lifecycle.
 * All GPU operations go through this class.
 */

import type { Backend, TensorDescriptor, ComputePass } from "./types.js";

export interface GPUTensor {
  buffer: GPUBuffer;
  shape: number[];
  dtype: "f32" | "f16" | "i32" | "u32";
  byteSize: number;
}

interface PipelineEntry {
  pipeline: GPUComputePipeline;
  bindGroupLayout: GPUBindGroupLayout;
}

export class WebGPUBackend implements Backend {
  readonly name = "webgpu" as const;
  private device!: GPUDevice;
  private adapter!: GPUAdapter;
  private pipelineCache = new Map<string, PipelineEntry>();
  private initialized = false;

  // Memory tracking
  private allocatedBytes = 0;
  private peakBytes = 0;

  static async isAvailable(): Promise<boolean> {
    if (!navigator.gpu) return false;
    try {
      const adapter = await navigator.gpu.requestAdapter();
      return adapter !== null;
    } catch {
      return false;
    }
  }

  async initialize(): Promise<void> {
    if (this.initialized) return;

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) throw new Error("No WebGPU adapter found");
    this.adapter = adapter;

    // Request device with max limits for ML workloads
    const limits: GPUSupportedLimits = adapter.limits;
    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
        maxBufferSize: limits.maxBufferSize,
        maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
        maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup,
      },
    });

    // Handle device loss (GPU reset, tab backgrounded, etc.)
    this.device.lost.then((info) => {
      console.warn(`[WebGPU] Device lost: ${info.message}`);
      this.initialized = false;
    });

    this.initialized = true;
    console.log(`[WebGPU] Initialized — ${adapter.info?.description ?? "unknown GPU"}`);
  }

  getDevice(): GPUDevice {
    if (!this.initialized) throw new Error("WebGPU not initialized");
    return this.device;
  }

  /** Allocate a GPU buffer and optionally upload data */
  createTensor(
    shape: number[],
    dtype: GPUTensor["dtype"] = "f32",
    data?: ArrayBuffer | Float32Array | Uint32Array,
  ): GPUTensor {
    const elementSize = dtype === "f16" ? 2 : 4;
    const numElements = shape.reduce((a, b) => a * b, 1);
    const byteSize = numElements * elementSize;

    const usage =
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST;

    const buffer = this.device.createBuffer({ size: byteSize, usage });

    if (data) {
      const src = data instanceof ArrayBuffer ? data : data.buffer;
      this.device.queue.writeBuffer(buffer, 0, src);
    }

    this.allocatedBytes += byteSize;
    this.peakBytes = Math.max(this.peakBytes, this.allocatedBytes);

    return { buffer, shape, dtype, byteSize };
  }

  /** Create a uniform buffer for shader params */
  createUniformBuffer(data: ArrayBuffer): GPUBuffer {
    const buffer = this.device.createBuffer({
      size: Math.max(data.byteLength, 16), // min 16 bytes
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  /** Free a GPU tensor and update memory tracking */
  destroyTensor(tensor: GPUTensor): void {
    tensor.buffer.destroy();
    this.allocatedBytes -= tensor.byteSize;
  }

  /** Read tensor data back to CPU (slow — only for debugging/output) */
  async readTensor(tensor: GPUTensor): Promise<Float32Array> {
    const stagingBuffer = this.device.createBuffer({
      size: tensor.byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(tensor.buffer, 0, stagingBuffer, 0, tensor.byteSize);
    this.device.queue.submit([encoder.finish()]);

    await stagingBuffer.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(stagingBuffer.getMappedRange().slice(0));
    stagingBuffer.unmap();
    stagingBuffer.destroy();
    return result;
  }

  /** Compile and cache a compute pipeline from WGSL source */
  async getPipeline(key: string, wgsl: string, entryPoint: string): Promise<PipelineEntry> {
    const cacheKey = `${key}:${entryPoint}`;
    if (this.pipelineCache.has(cacheKey)) {
      return this.pipelineCache.get(cacheKey)!;
    }

    const module = this.device.createShaderModule({ code: wgsl });

    // Check for compilation errors
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length > 0) {
      throw new Error(`Shader compile error in ${key}: ${errors[0]?.message}`);
    }

    const pipeline = await this.device.createComputePipelineAsync({
      layout: "auto",
      compute: { module, entryPoint },
    });

    const bindGroupLayout = pipeline.getBindGroupLayout(0);
    const entry: PipelineEntry = { pipeline, bindGroupLayout };
    this.pipelineCache.set(cacheKey, entry);
    return entry;
  }

  /** Submit a compute pass with given pipeline and bindings */
  dispatch(
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    workgroups: [number, number, number],
  ): void {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(...workgroups);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /** Batch multiple compute passes in one command buffer (reduces CPU overhead) */
  beginCommandBatch(): GPUCommandEncoder {
    return this.device.createCommandEncoder();
  }

  submitCommandBatch(encoder: GPUCommandEncoder): void {
    this.device.queue.submit([encoder.finish()]);
  }

  async waitForIdle(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  memoryInfo(): { allocated: number; peak: number; unit: string } {
    return {
      allocated: this.allocatedBytes,
      peak: this.peakBytes,
      unit: "bytes",
    };
  }

  getAdapterInfo(): GPUAdapterInfo | null {
    return this.adapter.info ?? null;
  }
}
