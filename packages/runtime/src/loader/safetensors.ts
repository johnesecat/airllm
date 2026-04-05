/**
 * Safetensors format parser.
 * Spec: https://huggingface.co/docs/safetensors/index
 *
 * Format:
 *   [8 bytes: header_size (u64 LE)]
 *   [header_size bytes: JSON header]
 *   [tensor data: raw bytes]
 *
 * Header JSON:
 *   { "__metadata__": {...}, "tensor_name": { "dtype": "F16", "shape": [...], "data_offsets": [start, end] } }
 */

export type SafetensorsDtype = "F32" | "F16" | "BF16" | "I32" | "I16" | "I8" | "U8" | "BOOL";

export interface TensorInfo {
  dtype: SafetensorsDtype;
  shape: number[];
  dataOffsets: [number, number]; // [start, end] relative to data section
}

export interface SafetensorsHeader {
  metadata: Record<string, string> | undefined;
  tensors: Record<string, TensorInfo>;
}

export interface ParsedTensor {
  name: string;
  dtype: SafetensorsDtype;
  shape: number[];
  data: ArrayBuffer; // raw bytes in the tensor's native dtype
}

export class SafetensorsParser {
  /**
   * Parse the header from a safetensors buffer.
   * Only reads the header — does not load tensor data.
   */
  static parseHeader(buffer: ArrayBuffer): { header: SafetensorsHeader; dataOffset: number } {
    const view = new DataView(buffer);

    // Read 8-byte header size (little-endian u64)
    // JS doesn't have native u64, but header sizes are always < 2^32
    const headerSize = view.getUint32(0, true); // low 32 bits
    // const headerSizeHigh = view.getUint32(4, true); // high 32 bits (always 0 for sane headers)

    const headerBytes = new Uint8Array(buffer, 8, headerSize);
    const headerJson = new TextDecoder().decode(headerBytes);
    const raw = JSON.parse(headerJson) as Record<string, unknown>;

    const tensors: Record<string, TensorInfo> = {};
    let metadata: Record<string, string> | undefined;

    for (const [key, value] of Object.entries(raw)) {
      if (key === "__metadata__") {
        metadata = value as Record<string, string>;
        continue;
      }
      const v = value as {
        dtype: SafetensorsDtype;
        shape: number[];
        data_offsets: [number, number];
      };
      tensors[key] = {
        dtype: v.dtype,
        shape: v.shape,
        dataOffsets: v.data_offsets,
      };
    }

    return {
      header: { metadata, tensors },
      dataOffset: 8 + headerSize,
    };
  }

  /**
   * Extract a single tensor from a safetensors buffer.
   * Returns the raw bytes — caller handles dtype conversion.
   */
  static extractTensor(
    buffer: ArrayBuffer,
    tensorInfo: TensorInfo,
    dataOffset: number,
  ): ArrayBuffer {
    const [start, end] = tensorInfo.dataOffsets;
    return buffer.slice(dataOffset + start, dataOffset + end);
  }

  /**
   * Extract all tensors from a safetensors buffer.
   * For large shards, prefer extractTensor() per-tensor to avoid memory spikes.
   */
  static extractAll(buffer: ArrayBuffer): Map<string, ParsedTensor> {
    const { header, dataOffset } = this.parseHeader(buffer);
    const result = new Map<string, ParsedTensor>();

    for (const [name, info] of Object.entries(header.tensors)) {
      result.set(name, {
        name,
        dtype: info.dtype,
        shape: info.shape,
        data: this.extractTensor(buffer, info, dataOffset),
      });
    }

    return result;
  }

  /**
   * Convert tensor data to Float32Array.
   * Handles F32, F16, BF16 conversions.
   */
  static toFloat32(data: ArrayBuffer, dtype: SafetensorsDtype): Float32Array {
    switch (dtype) {
      case "F32":
        return new Float32Array(data);

      case "F16":
        return float16ToFloat32(new Uint16Array(data));

      case "BF16":
        return bfloat16ToFloat32(new Uint16Array(data));

      case "I8": {
        const src = new Int8Array(data);
        const out = new Float32Array(src.length);
        for (let i = 0; i < src.length; i++) out[i] = src[i]! / 127.0;
        return out;
      }

      default:
        throw new Error(`Unsupported dtype for float conversion: ${dtype}`);
    }
  }

  /**
   * Get the byte size of a single element for a dtype.
   */
  static dtypeByteSize(dtype: SafetensorsDtype): number {
    switch (dtype) {
      case "F32": case "I32": return 4;
      case "F16": case "BF16": case "I16": return 2;
      case "I8": case "U8": case "BOOL": return 1;
    }
  }
}

/** Convert IEEE 754 float16 array to float32 */
function float16ToFloat32(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const h = src[i]!;
    const sign = (h >> 15) & 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;

    let f32: number;
    if (exp === 0) {
      // Subnormal
      f32 = (sign ? -1 : 1) * Math.pow(2, -14) * (frac / 1024);
    } else if (exp === 31) {
      // Inf or NaN
      f32 = frac === 0 ? (sign ? -Infinity : Infinity) : NaN;
    } else {
      f32 = (sign ? -1 : 1) * Math.pow(2, exp - 15) * (1 + frac / 1024);
    }
    out[i] = f32;
  }
  return out;
}

/** Convert bfloat16 array to float32 */
function bfloat16ToFloat32(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length);
  const buf = new ArrayBuffer(4);
  const view = new DataView(buf);

  for (let i = 0; i < src.length; i++) {
    // BF16 is just the top 16 bits of float32
    view.setUint16(2, src[i]!, false);
    view.setUint16(0, 0, false);
    out[i] = view.getFloat32(0, false);
  }
  return out;
}
