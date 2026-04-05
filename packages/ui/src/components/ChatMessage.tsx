/**
 * ChatMessage — renders a single chat turn with streaming cursor.
 * Handles markdown-lite formatting (code blocks, bold, inline code).
 */

import React, { useEffect, useRef } from "react";

interface Message {
  role: "user" | "assistant";
  content: string;
}

interface ChatMessageProps {
  message: Message;
  isStreaming?: boolean;
}

export function ChatMessage({ message, isStreaming = false }: ChatMessageProps) {
  const isUser = message.role === "user";

  return (
    <div style={{ ...styles.wrapper, justifyContent: isUser ? "flex-end" : "flex-start" }}>
      {!isUser && <Avatar role="assistant" />}
      <div
        style={{
          ...styles.bubble,
          background: isUser ? "#6366f1" : "#1e1e1e",
          color: isUser ? "#fff" : "#e0e0e0",
          borderBottomRightRadius: isUser ? 4 : 16,
          borderBottomLeftRadius: isUser ? 16 : 4,
          maxWidth: isUser ? "70%" : "85%",
        }}
      >
        <MessageContent content={message.content} isStreaming={isStreaming} />
      </div>
      {isUser && <Avatar role="user" />}
    </div>
  );
}

function Avatar({ role }: { role: "user" | "assistant" }) {
  return (
    <div
      style={{
        ...styles.avatar,
        background: role === "user" ? "#4f46e5" : "#1a1a2e",
        flexShrink: 0,
      }}
    >
      {role === "user" ? "U" : "AI"}
    </div>
  );
}

function MessageContent({ content, isStreaming }: { content: string; isStreaming: boolean }) {
  // Simple markdown-lite: code blocks and inline code
  const parts = content.split(/(```[\s\S]*?```|`[^`]+`)/g);

  return (
    <div style={styles.content}>
      {parts.map((part, i) => {
        if (part.startsWith("```") && part.endsWith("```")) {
          const code = part.slice(3, -3).replace(/^\w+\n/, ""); // strip language tag
          return (
            <pre key={i} style={styles.codeBlock}>
              <code>{code}</code>
            </pre>
          );
        }
        if (part.startsWith("`") && part.endsWith("`")) {
          return <code key={i} style={styles.inlineCode}>{part.slice(1, -1)}</code>;
        }
        return <span key={i}>{part}</span>;
      })}
      {isStreaming && <span style={styles.cursor}>▋</span>}
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  wrapper: {
    display: "flex",
    alignItems: "flex-end",
    gap: 8,
    marginBottom: 12,
  },
  avatar: {
    width: 28,
    height: 28,
    borderRadius: "50%",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: 11,
    fontWeight: 700,
    color: "#fff",
    flexShrink: 0,
  },
  bubble: {
    padding: "10px 14px",
    borderRadius: 16,
    fontSize: 14,
    lineHeight: 1.6,
    wordBreak: "break-word",
  },
  content: { whiteSpace: "pre-wrap" },
  codeBlock: {
    background: "#0d0d0d",
    border: "1px solid #2a2a2a",
    borderRadius: 6,
    padding: "8px 12px",
    fontSize: 12,
    overflowX: "auto",
    margin: "6px 0",
    fontFamily: "monospace",
  },
  inlineCode: {
    background: "#0d0d0d",
    border: "1px solid #2a2a2a",
    borderRadius: 3,
    padding: "1px 5px",
    fontSize: 12,
    fontFamily: "monospace",
  },
  cursor: {
    display: "inline-block",
    animation: "blink 1s step-end infinite",
    color: "#6366f1",
    marginLeft: 1,
  },
};
