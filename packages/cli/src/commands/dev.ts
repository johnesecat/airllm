import { execSync, spawn } from "node:child_process";
import path from "node:path";
import fs from "fs-extra";
import chalk from "chalk";

interface DevOptions {
  port: string;
  host?: boolean;
}

export async function devCommand(options: DevOptions): Promise<void> {
  const pkgPath = path.resolve(process.cwd(), "package.json");

  if (!(await fs.pathExists(pkgPath))) {
    console.error(chalk.red("No package.json found. Are you in a project directory?"));
    process.exit(1);
  }

  const pkg = await fs.readJson(pkgPath) as { scripts?: Record<string, string> };
  const devScript = pkg.scripts?.["dev"] ?? `npx vite --port ${options.port}`;

  console.log(chalk.bold(`\nStarting dev server on port ${chalk.cyan(options.port)}...\n`));

  const args = devScript.split(" ");
  const cmd = args[0]!;
  const cmdArgs = args.slice(1);

  if (options.host) cmdArgs.push("--host");

  const proc = spawn(cmd, cmdArgs, {
    cwd: process.cwd(),
    stdio: "inherit",
    env: { ...process.env, PORT: options.port },
    shell: true,
  });

  proc.on("error", (e) => {
    console.error(chalk.red(`Dev server error: ${e.message}`));
    process.exit(1);
  });

  process.on("SIGINT", () => {
    proc.kill("SIGINT");
    process.exit(0);
  });
}
