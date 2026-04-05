/**
 * IndexedDB-based model shard cache.
 * Stores downloaded model shards so they don't need to be re-downloaded.
 * Supports resumable downloads via partial shard storage.
 */

const DB_NAME = "airllm-model-cache";
const DB_VERSION = 1;
const STORE_SHARDS = "shards";
const STORE_META = "metadata";

interface ShardMeta {
  key: string;          // "{modelId}/{filename}"
  size: number;
  downloadedAt: number;
  etag?: string;
  partial: boolean;
  downloadedBytes: number;
}

export class ModelCache {
  private db: IDBDatabase | null = null;

  async open(): Promise<void> {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);

      req.onupgradeneeded = (event) => {
        const db = (event.target as IDBOpenDBRequest).result;

        if (!db.objectStoreNames.contains(STORE_SHARDS)) {
          db.createObjectStore(STORE_SHARDS, { keyPath: "key" });
        }
        if (!db.objectStoreNames.contains(STORE_META)) {
          const meta = db.createObjectStore(STORE_META, { keyPath: "key" });
          meta.createIndex("modelId", "modelId", { unique: false });
        }
      };

      req.onsuccess = () => {
        this.db = req.result;
        resolve();
      };
      req.onerror = () => reject(req.error);
    });
  }

  private getDb(): IDBDatabase {
    if (!this.db) throw new Error("Cache not opened — call open() first");
    return this.db;
  }

  /** Store a complete shard */
  async putShard(modelId: string, filename: string, data: ArrayBuffer): Promise<void> {
    const key = `${modelId}/${filename}`;
    const db = this.getDb();

    return new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_SHARDS, STORE_META], "readwrite");

      tx.objectStore(STORE_SHARDS).put({ key, data });
      tx.objectStore(STORE_META).put({
        key,
        modelId,
        filename,
        size: data.byteLength,
        downloadedAt: Date.now(),
        partial: false,
        downloadedBytes: data.byteLength,
      } satisfies ShardMeta & { modelId: string; filename: string });

      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /** Store a partial shard (for resumable downloads) */
  async putPartialShard(
    modelId: string,
    filename: string,
    data: ArrayBuffer,
    totalSize: number,
  ): Promise<void> {
    const key = `${modelId}/${filename}`;
    const db = this.getDb();

    return new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_SHARDS, STORE_META], "readwrite");

      tx.objectStore(STORE_SHARDS).put({ key, data });
      tx.objectStore(STORE_META).put({
        key,
        modelId,
        filename,
        size: totalSize,
        downloadedAt: Date.now(),
        partial: true,
        downloadedBytes: data.byteLength,
      });

      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /** Retrieve a cached shard, returns null if not found */
  async getShard(modelId: string, filename: string): Promise<ArrayBuffer | null> {
    const key = `${modelId}/${filename}`;
    const db = this.getDb();

    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_SHARDS, "readonly");
      const req = tx.objectStore(STORE_SHARDS).get(key);
      req.onsuccess = () => resolve(req.result?.data ?? null);
      req.onerror = () => reject(req.error);
    });
  }

  /** Check if a shard is fully cached */
  async isShardCached(modelId: string, filename: string): Promise<boolean> {
    const key = `${modelId}/${filename}`;
    const db = this.getDb();

    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_META, "readonly");
      const req = tx.objectStore(STORE_META).get(key);
      req.onsuccess = () => {
        const meta = req.result as (ShardMeta & { modelId: string }) | undefined;
        resolve(meta !== undefined && !meta.partial);
      };
      req.onerror = () => reject(req.error);
    });
  }

  /** Get partial download info for resuming */
  async getPartialInfo(
    modelId: string,
    filename: string,
  ): Promise<{ downloadedBytes: number; data: ArrayBuffer } | null> {
    const key = `${modelId}/${filename}`;
    const db = this.getDb();

    return new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_SHARDS, STORE_META], "readonly");
      const metaReq = tx.objectStore(STORE_META).get(key);

      metaReq.onsuccess = () => {
        const meta = metaReq.result as (ShardMeta & { modelId: string }) | undefined;
        if (!meta?.partial) {
          resolve(null);
          return;
        }
        const dataReq = tx.objectStore(STORE_SHARDS).get(key);
        dataReq.onsuccess = () => {
          if (!dataReq.result) { resolve(null); return; }
          resolve({
            downloadedBytes: meta.downloadedBytes,
            data: dataReq.result.data,
          });
        };
        dataReq.onerror = () => reject(dataReq.error);
      };
      metaReq.onerror = () => reject(metaReq.error);
    });
  }

  /** List all cached shards for a model */
  async listCachedShards(modelId: string): Promise<ShardMeta[]> {
    const db = this.getDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_META, "readonly");
      const index = tx.objectStore(STORE_META).index("modelId");
      const req = index.getAll(modelId);
      req.onsuccess = () => resolve(req.result as ShardMeta[]);
      req.onerror = () => reject(req.error);
    });
  }

  /** Total cached bytes for a model */
  async getCachedSize(modelId: string): Promise<number> {
    const shards = await this.listCachedShards(modelId);
    return shards.reduce((sum, s) => sum + s.downloadedBytes, 0);
  }

  /** Delete all cached data for a model */
  async clearModel(modelId: string): Promise<void> {
    const shards = await this.listCachedShards(modelId);
    const db = this.getDb();

    return new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_SHARDS, STORE_META], "readwrite");
      for (const shard of shards) {
        tx.objectStore(STORE_SHARDS).delete(shard.key);
        tx.objectStore(STORE_META).delete(shard.key);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /** Clear all cached models */
  async clearAll(): Promise<void> {
    const db = this.getDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_SHARDS, STORE_META], "readwrite");
      tx.objectStore(STORE_SHARDS).clear();
      tx.objectStore(STORE_META).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /** Estimate available storage quota */
  static async getStorageQuota(): Promise<{ quota: number; usage: number } | null> {
    if (!navigator.storage?.estimate) return null;
    const est = await navigator.storage.estimate();
    return {
      quota: est.quota ?? 0,
      usage: est.usage ?? 0,
    };
  }
}
