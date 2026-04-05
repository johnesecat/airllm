import path from "node:path";
import fs from "fs-extra";
import chalk from "chalk";
import ora from "ora";
import { fetchModelInfo } from "../utils/hf.js";
import { estimateMemory, formatBytes } from "../utils/memory.js";

interface AddModelOptions {
  quantize?: string;
  alias?: string;
}

export async function addModelCommand(
  hfId: string,
  options: AddModelOptions,
): Promise<void> {
  const configPath = path.resolve(process.cwd(), "airllm.config.json");

  if (!(await fs.pathExists(configPath))) {
    console.error(chalk.red("No airllm.config.json found. Run `ai-webgpu init` first."));
    process.exit(1);
  }

  const spinner = ora(`Fetching info for ${chalk.cyan(hfId)}...`).start();

  let modelInfo: Awaited<ReturnType<typeof fetchModelInfo>>;
  try {
    modelInfo = await fetchModelInfo(hfId);
    spinner.succeed(`Found: ${chalk.green(modelInfo.name)}`);
  } catch (e) {
    spinner.fail(`Model not found: ${hfId}`);
    console.error(chalk.red(String(e)));
    process.exit(1);
  }

  const mem = estimateMemory(modelInfo);
  const quant = options.quantize ?? mem.recommended;

  // Print compatibility report
  console.log(`
${chalk.bold("Model:")}         ${modelInfo.name}
${chalk.bold("Architecture:")} ${modelInfo.architecture}
${chalk.bold("Parameters:")}   ${modelInfo.paramCount}
${chalk.bold("Layers:")}       ${modelInfo.numLayers}

${chalk.bold("Memory requirements:")}
  FP16:  ${chalk.yellow(formatBytes(mem.fp16))}
  INT8:  ${chalk.yellow(formatBytes(mem.int8))}
  INT4:  ${chalk.green(formatBytes(mem.int4))}  ← recommended for 4GB VRAM

${chalk.bold("Selected quantization:")} ${chalk.cyan(quant)}
`);

  if (mem.int4 > 4 * 1024 ** 3) {
    console.log(chalk.yellow(
      `⚠️  Warning: Even INT4 requires ~${formatBytes(mem.int4)}. ` +
      `This model may not run on devices with <8GB VRAM.\n` +
      `Consider a smaller variant (e.g., 3B or 7B instead of 13B+).`,
    ));
  }

  // Update project config
  const config = await fs.readJson(configPath) as {
    models?: Record<string, unknown>;
  };
  config.models = config.models ?? {};

  const alias = options.alias ?? hfId.split("/").pop()!.toLowerCase().replace(/[^a-z0-9-]/g, "-");
  config.models[alias] = {
    hfId,
    quantization: quant,
    architecture: modelInfo.architecture,
    addedAt: new Date().toISOString(),
  };

  await fs.writeJson(configPath, config, { spaces: 2 });
  console.log(chalk.green(`✓ Added model "${alias}" to airllm.config.json`));
  console.log(chalk.dim(`  Use it in your app: AutoModel.from_pretrained("${hfId}")`));
}
