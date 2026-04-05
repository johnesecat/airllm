import path from "node:path";
import { execSync } from "node:child_process";
import fs from "fs-extra";
import chalk from "chalk";
import ora from "ora";

interface BuildOptions {
  baseUrl?: string;
  analyze?: boolean;
  outDir: string;
}

export async function buildCommand(options: BuildOptions): Promise<void> {
  const configPath = path.resolve(process.cwd(), "airllm.config.json");
  const pkgPath = path.resolve(process.cwd(), "package.json");

  if (!(await fs.pathExists(pkgPath))) {
    console.error(chalk.red("No package.json found. Are you in a project directory?"));
    process.exit(1);
  }

  const pkg = await fs.readJson(pkgPath) as { scripts?: Record<string, string> };
  const config = (await fs.pathExists(configPath))
    ? await fs.readJson(configPath) as { baseUrl?: string }
    : {};

  const baseUrl = options.baseUrl ?? config.baseUrl ?? "/";

  const spinner = ora("Building for production...").start();

  try {
    // Inject base URL into vite config if needed
    process.env["VITE_BASE_URL"] = baseUrl;

    const buildCmd = pkg.scripts?.["build"] ?? "npx vite build";
    execSync(buildCmd, {
      cwd: process.cwd(),
      stdio: "pipe",
      env: { ...process.env, VITE_BASE_URL: baseUrl },
    });

    spinner.succeed(`Built to ${chalk.cyan(options.outDir)}`);
  } catch (e) {
    spinner.fail("Build failed");
    console.error(chalk.red(String(e)));
    process.exit(1);
  }

  // Show output size
  const outDir = path.resolve(process.cwd(), options.outDir);
  if (await fs.pathExists(outDir)) {
    const size = await getDirSize(outDir);
    console.log(`\n${chalk.bold("Output:")} ${chalk.cyan(outDir)}`);
    console.log(`${chalk.bold("Size:")}   ${chalk.green(formatBytes(size))}`);
  }

  if (options.analyze) {
    console.log(chalk.dim("\nRun `npx vite-bundle-visualizer` for detailed analysis."));
  }

  console.log(`\n${chalk.bold("Deploy:")} ${chalk.cyan("ai-webgpu deploy")}`);
}

async function getDirSize(dir: string): Promise<number> {
  let total = 0;
  const entries = await fs.readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      total += await getDirSize(full);
    } else {
      const stat = await fs.stat(full);
      total += stat.size;
    }
  }
  return total;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}
