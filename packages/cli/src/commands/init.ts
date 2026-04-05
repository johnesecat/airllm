import path from "node:path";
import fs from "fs-extra";
import chalk from "chalk";
import ora from "ora";
import { generateProject } from "../templates/generator.js";

interface InitOptions {
  name?: string;
}

export async function initCommand(
  dir: string | undefined,
  options: InitOptions,
): Promise<void> {
  const targetDir = dir ? path.resolve(process.cwd(), dir) : process.cwd();
  const name = options.name ?? path.basename(targetDir);

  const spinner = ora(`Initializing AirLLM project in ${chalk.cyan(targetDir)}...`).start();

  try {
    await generateProject({
      name,
      targetDir,
      template: "chat",
      quantization: "int4",
      lowMemory: false,
      mobile: false,
    });
    spinner.succeed("Project initialized");
  } catch (e) {
    spinner.fail("Initialization failed");
    throw e;
  }

  console.log(`
${chalk.bold("Project ready!")} Run:

  ${chalk.cyan("npm install && npm run dev")}
`);
}
