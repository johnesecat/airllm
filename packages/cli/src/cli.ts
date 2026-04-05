#!/usr/bin/env node
/**
 * ai-webgpu CLI — create, build, and deploy browser-native AI apps
 */

import { program } from "commander";
import chalk from "chalk";
import { initCommand } from "./commands/init.js";
import { createAppCommand } from "./commands/create-app.js";
import { addModelCommand } from "./commands/add-model.js";
import { buildCommand } from "./commands/build.js";
import { deployCommand } from "./commands/deploy.js";
import { devCommand } from "./commands/dev.js";
import { modelInfoCommand } from "./commands/model-info.js";
import { cacheCommand } from "./commands/cache.js";

const VERSION = "0.1.0";

program
  .name("ai-webgpu")
  .description("Create and deploy browser-native AI apps powered by WebGPU")
  .version(VERSION);

// ─── init ────────────────────────────────────────────────────────────────────
program
  .command("init [dir]")
  .description("Initialize a new AirLLM project in the current or specified directory")
  .option("--name <name>", "Project name")
  .action(initCommand);

// ─── create-app ──────────────────────────────────────────────────────────────
program
  .command("create-app <name>")
  .description("Create a new AI web app from a template")
  .option("-t, --template <template>", "Template: chat | playground | streaming-demo", "chat")
  .option("--int4", "Use INT4 quantization (recommended for 7B+ models)")
  .option("--int8", "Use INT8 quantization")
  .option("--fp16", "Use FP16 (default for small models)")
  .option("--low-mem", "Enable aggressive memory optimization")
  .option("--mobile", "Optimize for mobile devices")
  .option("--model <hf-id>", "Pre-configure with a Hugging Face model ID")
  .action(createAppCommand);

// ─── add-model ───────────────────────────────────────────────────────────────
program
  .command("add-model <hf-id>")
  .description("Add a Hugging Face model to the current project")
  .option("--quantize <level>", "Force quantization: fp16 | int8 | int4")
  .option("--alias <name>", "Local alias for the model")
  .action(addModelCommand);

// ─── build ───────────────────────────────────────────────────────────────────
program
  .command("build")
  .description("Build the project for production")
  .option("--base-url <url>", "Base URL for GitHub Pages deployment")
  .option("--analyze", "Show bundle size analysis")
  .option("--out-dir <dir>", "Output directory", "dist")
  .action(buildCommand);

// ─── deploy ──────────────────────────────────────────────────────────────────
program
  .command("deploy")
  .description("Deploy to GitHub Pages")
  .option("--branch <branch>", "GitHub Pages branch", "gh-pages")
  .option("--repo <url>", "GitHub repository URL (auto-detected from git remote)")
  .option("--token <token>", "GitHub personal access token")
  .action(deployCommand);

// ─── dev ─────────────────────────────────────────────────────────────────────
program
  .command("dev")
  .description("Start development server with hot reload")
  .option("-p, --port <port>", "Port number", "3000")
  .option("--host", "Expose to network (0.0.0.0)")
  .action(devCommand);

// ─── model-info ──────────────────────────────────────────────────────────────
program
  .command("model-info <hf-id>")
  .description("Show model info, memory requirements, and browser compatibility")
  .action(modelInfoCommand);

// ─── cache ───────────────────────────────────────────────────────────────────
program
  .command("cache")
  .description("Manage local model cache")
  .addCommand(
    program.createCommand("clear")
      .description("Clear all cached model shards")
      .option("--model <id>", "Clear only a specific model")
      .action(cacheCommand),
  );

// ─── Error handling ───────────────────────────────────────────────────────────
program.configureOutput({
  outputError: (str) => {
    process.stderr.write(chalk.red(str));
  },
});

program.parseAsync(process.argv).catch((err: Error) => {
  console.error(chalk.red(`\nError: ${err.message}`));
  process.exit(1);
});
