/**
 * BPE (Byte-Pair Encoding) tokenizer compatible with Hugging Face tokenizers.
 * Loads tokenizer.json from HF Hub and handles:
 *   - BPE encoding/decoding
 *   - Byte-level BPE (GPT-2 style)
 *   - SentencePiece-style (LLaMA/Mistral)
 *   - Special tokens (BOS, EOS, PAD, etc.)
 */

export interface TokenizerConfig {
  model: {
    type: "BPE" | "Unigram" | "WordPiece";
    vocab: Record<string, number>;
    merges: string[];
  };
  added_tokens: Array<{
    id: number;
    content: string;
    special: boolean;
  }>;
  decoder?: { type: string };
  pre_tokenizer?: { type: string };
}

export class BPETokenizer {
  private vocab: Map<string, number>;
  private reverseVocab: Map<number, string>;
  private merges: Map<string, number>; // "a b" -> merge priority
  private specialTokens: Map<string, number>;
  private bosTokenId: number;
  private eosTokenId: number | number[];

  // Byte-level BPE mapping (GPT-2 style)
  private static readonly BYTE_ENCODER = BPETokenizer.buildByteEncoder();
  private static readonly BYTE_DECODER = new Map(
    [...BPETokenizer.BYTE_ENCODER.entries()].map(([k, v]) => [v, k]),
  );

  constructor(
    config: TokenizerConfig,
    bosTokenId: number,
    eosTokenId: number | number[],
  ) {
    this.vocab = new Map(Object.entries(config.model.vocab));
    this.reverseVocab = new Map(
      Object.entries(config.model.vocab).map(([k, v]) => [v, k]),
    );
    this.merges = new Map(
      config.model.merges.map((merge, i) => [merge, i]),
    );
    this.specialTokens = new Map(
      config.added_tokens
        .filter((t) => t.special)
        .map((t) => [t.content, t.id]),
    );
    this.bosTokenId = bosTokenId;
    this.eosTokenId = eosTokenId;
  }

  /** Load tokenizer from a parsed tokenizer.json */
  static fromJSON(
    json: TokenizerConfig,
    bosTokenId: number,
    eosTokenId: number | number[],
  ): BPETokenizer {
    return new BPETokenizer(json, bosTokenId, eosTokenId);
  }

  /** Encode text to token IDs */
  encode(text: string, addBos = true): number[] {
    const tokens: number[] = [];
    if (addBos) tokens.push(this.bosTokenId);

    // Check for special tokens first
    const parts = this.splitOnSpecialTokens(text);
    for (const part of parts) {
      if (this.specialTokens.has(part)) {
        tokens.push(this.specialTokens.get(part)!);
      } else {
        tokens.push(...this.encodePart(part));
      }
    }

    return tokens;
  }

  /** Decode token IDs back to text */
  decode(tokenIds: number[], skipSpecial = true): string {
    const tokens: string[] = [];
    for (const id of tokenIds) {
      if (skipSpecial && this.isSpecialToken(id)) continue;
      const token = this.reverseVocab.get(id);
      if (token !== undefined) tokens.push(token);
    }

    // Byte-level BPE decoding
    const text = tokens.join("");
    return this.decodeByteLevelBPE(text);
  }

  /** Decode a single token ID (for streaming) */
  decodeToken(tokenId: number): string {
    if (this.isSpecialToken(tokenId)) return "";
    const token = this.reverseVocab.get(tokenId) ?? "";
    return this.decodeByteLevelBPE(token);
  }

  isEOS(tokenId: number): boolean {
    if (Array.isArray(this.eosTokenId)) {
      return this.eosTokenId.includes(tokenId);
    }
    return tokenId === this.eosTokenId;
  }

  get vocabSize(): number {
    return this.vocab.size;
  }

  private encodePart(text: string): number[] {
    if (!text) return [];

    // Byte-level encoding
    const byteEncoded = [...text].map((char) => {
      const bytes = new TextEncoder().encode(char);
      return [...bytes].map((b) => BPETokenizer.BYTE_ENCODER.get(b) ?? String.fromCharCode(b)).join("");
    }).join("");

    // Split into characters (pre-tokenization)
    const chars = [...byteEncoded];
    if (chars.length === 0) return [];

    // BPE merge loop
    let symbols = chars.map((c) => ({ s: c }));

    while (symbols.length > 1) {
      let bestPriority = Infinity;
      let bestIdx = -1;

      for (let i = 0; i < symbols.length - 1; i++) {
        const pair = `${symbols[i]!.s} ${symbols[i + 1]!.s}`;
        const priority = this.merges.get(pair);
        if (priority !== undefined && priority < bestPriority) {
          bestPriority = priority;
          bestIdx = i;
        }
      }

      if (bestIdx === -1) break;

      // Merge the best pair
      const merged = symbols[bestIdx]!.s + symbols[bestIdx + 1]!.s;
      symbols = [
        ...symbols.slice(0, bestIdx),
        { s: merged },
        ...symbols.slice(bestIdx + 2),
      ];
    }

    return symbols.map(({ s }) => this.vocab.get(s) ?? this.vocab.get("<unk>") ?? 0);
  }

  private splitOnSpecialTokens(text: string): string[] {
    if (this.specialTokens.size === 0) return [text];

    const specialList = [...this.specialTokens.keys()].sort((a, b) => b.length - a.length);
    const pattern = new RegExp(`(${specialList.map(escapeRegex).join("|")})`, "g");
    return text.split(pattern).filter((s) => s.length > 0);
  }

  private isSpecialToken(id: number): boolean {
    return [...this.specialTokens.values()].includes(id);
  }

  private decodeByteLevelBPE(text: string): string {
    try {
      const bytes = [...text].map((c) => {
        const b = BPETokenizer.BYTE_DECODER.get(c);
        return b !== undefined ? b : c.charCodeAt(0);
      });
      return new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes));
    } catch {
      return text;
    }
  }

  private static buildByteEncoder(): Map<number, string> {
    const bs: number[] = [];
    // Printable ASCII
    for (let i = "!".charCodeAt(0); i <= "~".charCodeAt(0); i++) bs.push(i);
    for (let i = "¡".charCodeAt(0); i <= "¬".charCodeAt(0); i++) bs.push(i);
    for (let i = "®".charCodeAt(0); i <= "ÿ".charCodeAt(0); i++) bs.push(i);

    const cs = [...bs];
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }

    return new Map(bs.map((b, i) => [b, String.fromCharCode(cs[i]!)]));
  }
}

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
