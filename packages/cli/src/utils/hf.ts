/**
 * Hugging Face Hub utilities for the CLI.
 * Fetches model metadata without loading weights.
 */

const HF_API = "https://huggingface.co/api";

export interface CLIModelInfo {
  hfId: string;
  name: string;
  architecture: string;
  paramCount: string;
  numLayers: number;
  hiddenSize: number;
  numHeads: number;
  numKVHeads: number;
  vocabSize: number;
  torchDtype: string;
  totalSizeBytes: number;
}

export async function fetchModelInfo(modelId: string): Promise<CLIModelInfo> {
  const [apiResp, configResp] = await Promise.all([
    fetch(`${HF_API}/models/${modelId}`),
    fetch(`https://huggingface.co/${modelId}/resolve/main/config.json`),
  ]);

  if (!apiResp.ok) throw new Error(`Model not found: ${modelId} (${apiResp.status})`);

  const api = await apiResp.json() as {
    id: string;
    modelId?: string;
    siblings?: Array<{ rfilename: string; size?: number; lfs?: { size: number } }>;
    safetensors?: { total: number };
  };

  const config = configResp.ok
    ? await configResp.json() as Record<string, unknown>
    : {};

  const totalSizeBytes = (api.siblings ?? []).reduce(
    (sum, f) => sum + (f.lfs?.size ?? f.size ?? 0),
    0,
  );

  const numLayers = (config["num_hidden_layers"] as number) ?? 0;
  const hiddenSize = (config["hidden_size"] as number) ?? 0;
  const numHeads = (config["num_attention_heads"] as number) ?? 0;
  const numKVHeads = (config["num_key_value_heads"] as number) ?? numHeads;
  const vocabSize = (config["vocab_size"] as number) ?? 0;

  // Estimate parameter count from config
  const paramCount = estimateParamCount(numLayers, hiddenSize, numHeads, numKVHeads, vocabSize);

  const archs = (config["architectures"] as string[] | undefined) ?? [];
  const modelType = (config["model_type"] as string | undefined) ?? "unknown";
  const architecture = archs[0] ?? modelType;

  return {
    hfId: modelId,
    name: api.id ?? modelId,
    architecture,
    paramCount: formatParamCount(paramCount),
    numLayers,
    hiddenSize,
    numHeads,
    numKVHeads,
    vocabSize,
    torchDtype: (config["torch_dtype"] as string) ?? "float16",
    totalSizeBytes,
  };
}

export async function validateModelId(modelId: string): Promise<void> {
  const resp = await fetch(`${HF_API}/models/${modelId}`);
  if (!resp.ok) throw new Error(`Model not found: ${modelId}`);
}

function estimateParamCount(
  L: number, H: number, numHeads: number, numKVHeads: number, V: number,
): number {
  if (L === 0 || H === 0) return 0;
  const headDim = H / numHeads;
  const I = H * 4; // rough intermediate size estimate
  const attn = L * (H * H + H * numKVHeads * headDim * 2 + H * H);
  const ffn = L * (H * I * 3);
  const emb = V * H * 2;
  return attn + ffn + emb;
}

function formatParamCount(n: number): string {
  if (n >= 1e12) return `${(n / 1e12).toFixed(1)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(0)}M`;
  return `${n}`;
}
