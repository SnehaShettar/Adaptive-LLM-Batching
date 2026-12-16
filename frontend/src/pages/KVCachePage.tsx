import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { apiFetch } from '../api/client';
import { MetricCard, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface KVSnapshot {
  note: string;
  num_blocks: number;
  block_size: number;
  num_used: number;
  num_free: number;
  reserved_blocks: number;
  utilization: number;
  total_preemptions: number;
  tables: Record<string, number[]>;
  block_owners: Array<number | null>;
}

const PALETTE = [
  'bg-teal-500 text-white',
  'bg-sky-500 text-white',
  'bg-indigo-500 text-white',
  'bg-amber-500 text-slate-950',
  'bg-emerald-500 text-white',
  'bg-violet-500 text-white',
];

export function KVCachePage() {
  const { data } = useQuery<KVSnapshot>({
    queryKey: ['kv-cache'],
    queryFn: () => apiFetch<KVSnapshot>('/api/v1/kv-cache'),
    refetchInterval: 800,
  });

  const blocks = data?.block_owners ?? [];
  const visibleBlocks = blocks.slice(0, 256);

  return (
    <div>
      <PageHeader
        title="KV-Cache Explorer"
        subtitle="Logical paged KV-cache block allocations, block tables, quantile reservations, and preemptions."
        badge={<StatusPill tone="amber">Logical BlockManager Accounting</StatusPill>}
      />

      <div className="mb-4 rounded-lg border border-sky-500/30 bg-sky-500/10 px-4 py-2.5 text-xs text-sky-800 dark:text-sky-200">
        {data?.note ?? 'Logical KV block allocation managed by BlockManager (distinct from raw GPU/process RSS memory).'}
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <MetricCard label="Total Blocks" value={data?.num_blocks ?? 0} subtext={`${data?.block_size ?? 16} tokens / block`} />
        <MetricCard label="Allocated Blocks" value={data?.num_used ?? 0} accent="teal" />
        <MetricCard label="Free Blocks" value={data?.num_free ?? 0} accent="sky" />
        <MetricCard label="Adaptive Reserved" value={data?.reserved_blocks ?? 0} accent="amber" />
        <MetricCard label="Preemptions" value={data?.total_preemptions ?? 0} subtext={`Util ${((data?.utilization ?? 0) * 100).toFixed(1)}%`} accent="rose" />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
        <SectionCard
          title="Physical-to-Logical Block Grid"
          description={`Showing ${visibleBlocks.length} of ${blocks.length} logical KV blocks colored by owning request ID.`}
          className="lg:col-span-7"
        >
          <div className="grid grid-cols-16 gap-1 sm:grid-cols-16" style={{ gridTemplateColumns: 'repeat(16, minmax(0, 1fr))' }}>
            {visibleBlocks.map((owner, idx) => {
              const cls = owner === null
                ? 'bg-slate-200/70 text-slate-400 dark:bg-slate-800/70 dark:text-slate-600'
                : PALETTE[owner % PALETTE.length];
              return (
                <div
                  key={idx}
                  title={`Block #${idx}: ${owner === null ? 'free' : `req #${owner}`}`}
                  className={`flex h-5 items-center justify-center rounded text-[10px] font-mono ${cls}`}
                >
                  {owner !== null ? owner : '·'}
                </div>
              );
            })}
          </div>
        </SectionCard>

        <SectionCard title="Active Request Block Tables" description="Ordered physical block IDs per active sequence." className="lg:col-span-5">
          {!data || Object.keys(data.tables).length === 0 ? (
            <p className="py-8 text-center text-sm text-slate-500">All KV blocks are currently free.</p>
          ) : (
            <div className="space-y-2.5">
              {Object.entries(data.tables).map(([reqId, tbl]) => (
                <div key={reqId} className="glass-subtle p-3 text-xs">
                  <div className="flex items-center justify-between font-mono font-semibold">
                    <span>req #{reqId}</span>
                    <span>{tbl.length} blocks ({tbl.length * data.block_size} tok cap)</span>
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-500">
                    [{tbl.join(', ')}]
                  </div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      </div>
    </div>
  );
}
