import path from "node:path";
import fs from "fs-extra";
import chalk from "chalk";
import ora from "ora";
import { generateProject } from "../templates/generator.js";
import { validateModelId } from "../utils/hf.js";

interface CreateAppOptions {
  template: string;
  int4?: boolean;
  int8?: boolean;
  fp16?: boolean;
  lowMem?: boolean;
  mobile?: boolean;
  model?: string;
}

export async function createAppCommand(
  name: string,
  options: CreateAppOptions,
): Promise<void> {
  const targetDir = path.resolve(process.cwd(), name);

  // Determine quantization
  let quantization: "fp16" | "int8" | "int4" = "int4";
  if (options.fp16) quantization = "fp16";
  else if (options.int8) quantization = "int8";
  else if (options.int4) quantization = "int4";

  const template = options.template as "chat" | "playground" | "streaming-demo";
  const validTemplates = ["chat", "playground", "streaming-demo"];
  if (!validTemplates.includes(template)) {
    console.error(chalk.red(`Unknown template: ${template}. Choose from: ${validTemplates.join(", ")}`));
    process.exit(1);
  }

  // Check if directory already exists
  if (await fs.pathExists(targetDir)) {
    console.error(chalk.red(`Directory already exists: ${targetDir}`));
    process.exit(1);
  }

  // Validate model ID if provided
  if (options.model) {
    const spinner = ora(`Checking model ${options.model}...`).start();
    try {
      await validateModelId(options.model);
      spinner.succeed(`Model ${chalk.cyan(options.model)} found`);
    } catch (e) {
      spinner.fail(`Model not found: ${options.model}`);
      console.error(chalk.yellow("Continuing without model pre-configuration."));
      options.model = undefined;
    }
  }

  const spinner = ora(`Creating ${chalk.cyan(name)} from template ${chalk.cyan(template)}...`).start();

  try {
    await generateProject({
      name,
      targetDir,
      template,
      quantization,
      lowMemory: options.lowMem ?? false,
      mobile: options.mobile ?? false,
      modelId: options.model,
    });

    spinner.succeed(`Created ${chalk.green(name)}`);
  } catch (e) {
    spinner.fail("Failed to create project");
    throw e;
  }

  // Print next steps
  console.log(`
${chalk.bold("Next steps:")}

  ${chalk.cyan(`cd ${name}`)}
  ${chalk.cyan("npm install")}
  ${chalk.cyan("npm run dev")}

${chalk.bold("Add a model:")}

  ${chalk.cyan(`ai-webgpu add-model huihui-ai/Mistral-7B-v0.1-hf --quantize int4`)}

${chalk.bold("Deploy to GitHub Pages:")}

  ${chalk.cyan("ai-webgpu build && ai-webgpu deploy")}

${chalk.dim("Docs: https://github.com/airllm/airllm")}
`);
}
