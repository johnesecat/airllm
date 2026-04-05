import path from "node:path";
import { execSync } from "node:child_process";
import fs from "fs-extra";
import chalk from "chalk";
import ora from "ora";

interface DeployOptions {
  branch: string;
  repo?: string;
  token?: string;
}

export async function deployCommand(options: DeployOptions): Promise<void> {
  const distDir = path.resolve(process.cwd(), "dist");

  if (!(await fs.pathExists(distDir))) {
    console.error(chalk.red("No dist/ directory found. Run `ai-webgpu build` first."));
    process.exit(1);
  }

  // Detect repo URL from git remote
  let repoUrl = options.repo;
  if (!repoUrl) {
    try {
      repoUrl = execSync("git remote get-url origin", { encoding: "utf8" }).trim();
    } catch {
      console.error(chalk.red("Could not detect git remote. Pass --repo <url>."));
      process.exit(1);
    }
  }

  // Convert SSH to HTTPS if needed
  if (repoUrl.startsWith("git@github.com:")) {
    repoUrl = repoUrl.replace("git@github.com:", "https://github.com/").replace(/\.git$/, "");
  }

  const repoName = repoUrl.split("/").slice(-2).join("/").replace(/\.git$/, "");
  const pagesUrl = `https://${repoName.split("/")[0]}.github.io/${repoName.split("/")[1]}`;

  const spinner = ora(`Deploying to GitHub Pages (${chalk.cyan(options.branch)})...`).start();

  try {
    // Use gh-pages approach: create orphan branch with dist contents
    const tmpDir = path.join(process.cwd(), ".deploy-tmp");
    await fs.remove(tmpDir);
    await fs.copy(distDir, tmpDir);

    // Add .nojekyll to prevent GitHub Pages from processing with Jekyll
    await fs.writeFile(path.join(tmpDir, ".nojekyll"), "");

    // Initialize git in tmp dir and push to gh-pages
    const token = options.token ?? process.env["GITHUB_TOKEN"];
    const authUrl = token
      ? repoUrl.replace("https://", `https://x-access-token:${token}@`)
      : repoUrl;

    execSync(`git init && git checkout -b ${options.branch}`, { cwd: tmpDir, stdio: "pipe" });
    execSync("git add -A", { cwd: tmpDir, stdio: "pipe" });
    execSync(`git commit -m "Deploy to GitHub Pages [skip ci]"`, { cwd: tmpDir, stdio: "pipe" });
    execSync(`git push -f "${authUrl}" ${options.branch}`, { cwd: tmpDir, stdio: "pipe" });

    await fs.remove(tmpDir);
    spinner.succeed("Deployed!");
  } catch (e) {
    spinner.fail("Deployment failed");
    console.error(chalk.red(String(e)));
    console.log(chalk.yellow("\nTip: Set GITHUB_TOKEN env var or pass --token for authentication."));
    process.exit(1);
  }

  console.log(`
${chalk.bold("Live at:")} ${chalk.cyan.underline(pagesUrl)}

${chalk.dim("Note: GitHub Pages may take 1-2 minutes to update.")}
${chalk.dim("Enable Pages in repo Settings → Pages → Source: gh-pages branch.")}
`);
}
