import 'katex/dist/katex.min.css';
import ReactMarkdown from 'react-markdown';
import rehypeKatex from 'rehype-katex';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';

import { normalizeMathDelimiters } from '@/domain/formatting';

interface ModelCardViewProps {
  markdown: string | null;
}

export default function ModelCardView({ markdown }: ModelCardViewProps) {
  if (!markdown || !markdown.trim()) {
    return (
      <div className="markdown-body">
        <p className="muted">MODEL_CARD.md не найден для этой модели.</p>
      </div>
    );
  }

  return (
    <div className="markdown-body">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
        {normalizeMathDelimiters(markdown)}
      </ReactMarkdown>
    </div>
  );
}
