---
id: chunk_preference_judge
title: '**标签源（与打分解耦）**：让 LLM 成对比较同一文档的多种切分方案，判断哪'
kind: chunk
impl: kpforge.chunk.labels:_chunk_preference_judge
params:
  type: object
  properties:
    partitions:
      type: array
      items:
        type: object
      description: '>=2 个 partition（同一文档的不同切分）'
    excerpt_chars:
      type: integer
      default: 200
      description: 每块投喂给判官的字数上限（头尾各一半）
    max_pairs:
      type: integer
      default: 10
      description: 最多判多少对（C(n,2) 可能很贵，超出则截断并标注）
    document:
      type: object
      description: 四件套（可选）；给得出才做结构完整性旁证
  required:
  - partitions
returns: pairwise[{a,b,vote_ab,vote_ba,consistent,winner,reason}] + ranking + position_bias
  + degraded
cost: expensive_llm
max_tokens_per_call: 0
side_effect: pure
deterministic: false
idempotent: false
parallel_safe: true
timeout_s: 600.0
retries: 0
tags:
- chunk
- label
- judge
- preference
note: ''
---

**标签源（与打分解耦）**：让 LLM 成对比较同一文档的多种切分方案，判断哪个在知识原子性/完整性上更好，输出胜/负/平的成对标签与导出排序。不读 ChunkScore、不看 BQ/SS/SD；每对调用两次（正反各一次）以测量位置偏置。