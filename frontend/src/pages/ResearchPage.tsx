import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { ExternalLink } from 'lucide-react';
import { apiFetch } from '../api/client';
import { PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

export function ResearchPage() {
  const { data } = useQuery<{
    title: string;
    algorithm_name: string;
    problem_statement: string;
    papers: Array<{ name: string; venue: string; idea: string; link: string }>;
    limitations: string[];
  }>({
    queryKey: ['research'],
    queryFn: () => apiFetch('/api/v1/research'),
  });

  return (
    <div>
      <PageHeader
        title="Research & Architecture"
        subtitle={data?.title ?? 'Adaptive LLM Batching and Request Scheduling'}
        badge={<StatusPill tone="indigo">{data?.algorithm_name ?? 'HARP-Batch'}</StatusPill>}
      />

      <div className="mb-6">
        <a className="font-semibold underline" href="/atlas-v3.html" target="_blank" rel="noreferrer">
          Explore RTX 4500 Ada results · 126 scheduler runs, DistilBERT and Qwen
        </a>
      </div>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Problem Statement & Motivation" description="Why v1 adaptive batching needed hardware-aware residual & uncertainty extensions.">
          <p className="text-sm leading-relaxed text-slate-700 dark:text-slate-300">{data?.problem_statement}</p>
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
            <div className="glass-subtle p-3">
              <div className="font-semibold text-amber-600 dark:text-amber-400">Version 1 Baseline</div>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-slate-600 dark:text-slate-400">
                <li>Task-specific EMA predictor (alpha=0.05)</li>
                <li>Analytical roofline + scalar online EMA</li>
                <li>Static 10% KV growth reserve</li>
                <li>Single-point compute &lt;= memory binary search</li>
              </ul>
            </div>
            <div className="glass-subtle p-3">
              <div className="font-semibold text-teal-600 dark:text-teal-400">HARP-Batch (v2)</div>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-slate-600 dark:text-slate-400">
                <li>Prompt-aware semantic + conformal quantiles (q10/q50/q90)</li>
                <li>Roofline × exp(learned residual) with OOD clamp</li>
                <li>Adaptive quantile KV reserve vs preemption rate</li>
                <li>Side-effect-free multi-objective candidate search</li>
              </ul>
            </div>
          </div>
        </SectionCard>

        <SectionCard title="Honest Scope & Known Limitations" description="Verified architectural boundaries.">
          <ul className="list-disc space-y-2 pl-5 text-sm text-slate-700 dark:text-slate-300">
            {(data?.limitations ?? []).map((lim, i) => (
              <li key={i}>{lim}</li>
            ))}
          </ul>
        </SectionCard>
      </div>

      <div className="mt-6">
        <SectionCard title="Literature Survey & Comparison Matrix" description="Full bibliography and comparisons in docs/LITERATURE_SURVEY.md.">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200/80 text-xs uppercase text-slate-500 dark:border-slate-800">
                  <th className="py-2 pr-4">System / Paper</th>
                  <th className="py-2 pr-4">Venue</th>
                  <th className="py-2 pr-4">Core Contribution</th>
                  <th className="py-2">Reference</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50 dark:divide-slate-800/50">
                {(data?.papers ?? []).map((p) => (
                  <tr key={p.name}>
                    <td className="py-2.5 pr-4 font-semibold">{p.name}</td>
                    <td className="py-2.5 pr-4 font-mono text-xs">{p.venue}</td>
                    <td className="py-2.5 pr-4 text-xs text-slate-600 dark:text-slate-400">{p.idea}</td>
                    <td className="py-2.5">
                      <a
                        href={p.link}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-xs text-teal-600 hover:underline dark:text-teal-400"
                      >
                        Paper <ExternalLink className="h-3 w-3" />
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
