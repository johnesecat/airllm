import chalk from "chalk";

interface CacheOptions {
  model?: string;
}

export async function cacheCommand(options: CacheOptions): Promise<void> {
  // Cache clearing runs in the browser context via IndexedDB.
  // This CLI command generates a one-time script the user can run in DevTools,
  // or opens a management page if the dev server is running.
  console.log(chalk.bold("\nTo clear the model cache:"));
  console.log(chalk.dim("Open your app in the browser, then run in DevTools console:\n"));

  if (options.model) {
    console.log(chalk.cyan(
      `  const { ModelCache } = await import('/node_modules/@airllm/runtime/dist/index.js');\n` +
      `  const cache = new ModelCache();\n` +
      `  await cache.open();\n` +
      `  await cache.clearModel("${options.model}");\n` +
      `  console.log("Cache cleared for ${options.model}");`,
    ));
  } else {
    console.log(chalk.cyan(
      `  const { ModelCache } = await import('/node_modules/@airllm/runtime/dist/index.js');\n` +
      `  const cache = new ModelCache();\n` +
      `  await cache.open();\n` +
      `  await cache.clearAll();\n` +
      `  console.log("All model caches cleared");`,
    ));
  }

  console.log(chalk.dim("\nOr use the Storage tab in DevTools → IndexedDB → airllm-model-cache\n"));
}
