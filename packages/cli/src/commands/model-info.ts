import chalk from "chalk";
import ora from "ora";
import { fetchModelInfo } from "../utils/hf.js";
import { estimateMemory, formatBytes } from "../utils/memory.js";

export async function modelInfoCommand(hfId: string): Promise<void> {
  const spinner = ora(`Fetching ${chalk.cyan(hfId)}...`).start();

  let info: Awaited<ReturnType<typeof fetchModelInfo>>;
  try {
    info = await fetchModelInfo(hfId);
    spinner.succeed();
  } catch (e) {
    spinner.fail(`Could not fetch model: ${hfId}`);
    console.error(chalk.red(String(e)));
    process.exit(1);
  }

  const mem = estimateMemory(info);

  const bar = (bytes: number, max: number, width = 30) => {
    const filled = Math.round((bytes / max) * width);
    const empty = width - filled;
    const color = bytes > 4e9 ? chalk.red : bytes > 2e9 ? chalk.yellow : chalk.green;
    return color("█".repeat(filled)) + chalk.dim("░".repeat(empty));
  };

  const maxBytes = mem.fp32;

  console.log(`
${chalk.bold.cyan("━━━ Model Info ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")}

  ${chalk.bold("ID:")}            ${info.hfId}
  ${chalk.bold("Name:")}          ${info.name}
  ${chalk.bold("Architecture:")} ${chalk.cyan(info.architecture)}
  ${chalk.bold("Parameters:")}   ${chalk.cyan(info.paramCount)}
  ${chalk.bold("Layers:")}       ${info.numLayers}
  ${chalk.bold("Hidden size:")}  ${info.hiddenSize}
  ${chalk.bold("Heads:")}        ${info.numHeads} (${info.numKVHeads} KV heads)
  ${chalk.bold("Vocab size:")}   ${info.vocabSize.toLocaleString()}

${chalk.bold.cyan("━━━ Memory Requirements ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")}

  FP32  ${bar(mem.fp32, maxBytes)}  ${chalk.yellow(formatBytes(mem.fp32))}
  FP16  ${bar(mem.fp16, maxBytes)}  ${chalk.yellow(formatBytes(mem.fp16))}
  INT8  ${bar(mem.int8, maxBytes)}  ${chalk.yellow(formatBytes(mem.int8))}
  INT4  ${bar(mem.int4, maxBytes)}  ${chalk.green(formatBytes(mem.int4))}  ← recommended

${chalk.bold.cyan("━━━ Browser Compatibility ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")}

  ${compat("WebGPU (Chrome/Edge 113+)", mem.int4 < 4e9)}
  ${compat("WebGPU (4GB VRAM)", mem.int4 < 3.5e9)}
  ${compat("WebGPU (8GB VRAM)", mem.int4 < 7e9)}
  ${compat("WebGL2 fallback", mem.int4 < 2e9)}
  ${compat("Mobile (iOS Safari)", mem.int4 < 1.5e9)}

${chalk.bold.cyan("━━━ Recommendation ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")}

  ${chalk.bold("Use:")}  ${chalk.green(`ai-webgpu add-model ${hfId} --quantize ${mem.recommended}`)}
`);

  if (mem.int4 > 8e9) {
    console.log(chalk.red(
      `  ⚠️  This model (${formatBytes(mem.int4)} INT4) is too large for most browsers.\n` +
      `     Consider a smaller quantized variant from the same family.\n`,
    ));
  }
}

function compat(label: string, ok: boolean): string {
  const icon = ok ? chalk.green("✓") : chalk.red("✗");
  const text = ok ? chalk.white(label) : chalk.dim(label);
  return `${icon}  ${text}`;
}
