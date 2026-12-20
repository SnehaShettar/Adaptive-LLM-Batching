import { useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Boxes, CircleCheck, Database, Grid3X3, Info, Layers3, ScanSearch, ShieldCheck, Undo2 } from 'lucide-react';
import { apiFetch } from '../api/client';
import { useRuntime } from '../api/runtime';
import { WorkspaceHeader } from '../components/Workspace';
import './cache.css';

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
  block_owners?: Array<number | null>;
}

const colors = ['#c5a477', '#9674c5', '#89b7ad', '#cf9982', '#a5b8d9', '#b0bc81'];
function ownerColor(id: number) {
  return colors[id - 1] ?? `hsl(${(id * 137.508) % 360} 34% 69%)`;
}

function CacheMetrics({ data }: { data?: KVSnapshot }) {
  const metrics = [
    { title: 'Total Blocks', icon: Grid3X3, value: data?.num_blocks,
      detail: data?.block_size != null ? `${data.block_size} tokens / block` : 'Capacity unavailable' },
    { title: 'Allocated Blocks', icon: Layers3, value: data?.num_used, detail: 'Held by requests' },
    { title: 'Free Blocks', icon: Boxes, value: data?.num_free, detail: 'Unallocated blocks' },
    { title: 'Adaptive Reserved', icon: ShieldCheck, value: data?.reserved_blocks, tone: 'reserved', detail: 'Last scheduler decision' },
    { title: 'Preemptions', icon: Undo2, value: data?.total_preemptions, tone: 'warning',
      detail: data?.utilization != null ? `${(data.utilization * 100).toFixed(1)}% utilization` : 'Utilization unavailable' },
  ];

  return <div className="workspace-kpis five">
    {metrics.map(({ title, icon: Icon, value, detail, tone }) =>
      <section className="atlas-card workspace-metric" key={title} data-tone={tone}>
        <h2>{title}<Icon size={18} /></h2>
        <div className="workspace-value">{value ?? '—'}</div>
        <p>{detail}</p>
      </section>
    )}
  </div>;
}

function blockState(owner: number | null | undefined) {
  return owner === undefined ? 'Unavailable' : owner === null ? 'Free' : 'Allocated';
}

function BlockDetails({ data, id }: { data: KVSnapshot; id: number }) {
  const owner = data.block_owners?.[id];
  const position = owner != null ? data.tables?.[owner]?.indexOf(id) : undefined;
  return <>
    <strong>Block {id}</strong>
    <dl>
      <div><dt>Status</dt><dd>{blockState(owner)}</dd></div>
      <div><dt>Request owner</dt><dd>{owner === null ? 'None' : owner == null ? '—' : `REQ-${owner}`}</dd></div>
      <div><dt>Logical position</dt><dd>{position != null && position >= 0 ? position : owner === null ? 'Not assigned' : '—'}</dd></div>
      <div><dt>Capacity</dt><dd>{data.block_size != null ? `${data.block_size} tokens` : '—'}</dd></div>
    </dl>
  </>;
}

function BlockTip({ data, tile }: { data: KVSnapshot; tile: HTMLButtonElement }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const tip = ref.current!;
    function place() {
      const rect = tile.getBoundingClientRect();
      const grid = tile.parentElement!.getBoundingClientRect();
      // Arrow, Home and End can scroll both the page and the grid as focus moves.
      tip.hidden = rect.bottom < Math.max(0, grid.top) || rect.top > Math.min(window.innerHeight, grid.bottom);
      if (tip.hidden) return;
      const left = rect.left + (rect.width - tip.offsetWidth) / 2;
      const above = rect.top - tip.offsetHeight - 8;
      const top = above >= 8 ? above : rect.bottom + 8;
      tip.style.left = `${Math.max(8, Math.min(left, window.innerWidth - tip.offsetWidth - 8))}px`;
      tip.style.top = `${Math.max(8, Math.min(top, window.innerHeight - tip.offsetHeight - 8))}px`;
    }
    tile.setAttribute('aria-describedby', tip.id);
    place();
    window.addEventListener('resize', place);
    window.addEventListener('scroll', place, true);
    return () => {
      tile.removeAttribute('aria-describedby');
      window.removeEventListener('resize', place);
      window.removeEventListener('scroll', place, true);
    };
  }, [tile, data]);

  return <div className="kv-tip" id="kv-block-tip" role="tooltip" ref={ref}>
    <BlockDetails data={data} id={Number(tile.value)} />
  </div>;
}

interface Selection {
  data: KVSnapshot;
  selected: number | null;
  select: (id: number) => void;
}

const missingOwners: Array<number | null> = [];

function BlockGrid({ data, selected, select }: Selection) {
  const owners = data.block_owners ?? missingOwners;
  const count = data.num_blocks;
  const grid = useRef<HTMLDivElement>(null);
  const previous = useRef<KVSnapshot['block_owners']>();
  const [hovered, hover] = useState<HTMLButtonElement | null>(null);
  const legend = useMemo(() => [...new Set(owners.filter(id => id != null))], [owners]);

  useLayoutEffect(() => {
    const before = previous.current;
    previous.current = owners;
    if (!before || before.length !== owners.length || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
    owners.forEach((owner, id) => {
      if (before[id] === null && owner != null) {
        grid.current?.children[id]?.animate?.([
          { boxShadow: '0 0 9px #f0d9af, inset 0 0 0 2px #fff6df' },
          { boxShadow: 'none' },
        ], { duration: 550, easing: 'ease-out' });
      }
    });
  }, [owners]);

  // A single tab stop keeps large grids navigable. Read the rendered column
  // count so arrow keys still move by one row on narrow screens.
  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === 'Escape') return hover(null);
    const columns = getComputedStyle(event.currentTarget).gridTemplateColumns.split(' ').length;
    const id = Number((event.target as HTMLButtonElement).value);
    const target: Record<string, number> = {
      ArrowRight: id + 1, ArrowLeft: id - 1, ArrowUp: id - columns, ArrowDown: id + columns,
      Home: 0, End: count - 1,
    };
    if (target[event.key] == null) return;
    event.preventDefault();
    const next = event.currentTarget.children[target[event.key]] as HTMLButtonElement | undefined;
    next?.focus();
  }

  // Hovering and unrelated runtime updates should not rebuild the tile array.
  const tiles = useMemo(() => Array.from({ length: count }, (_, id) => {
    const owner = owners[id];
    return <button type="button" key={id} value={id} tabIndex={id === (selected ?? 0) ? 0 : -1}
      aria-pressed={id === selected}
      aria-label={`Block ${id}, ${blockState(owner)}${owner != null ? `, REQ-${owner}` : ''}`}
      className={owner === undefined ? 'kv-unknown' : owner !== null ? 'kv-owned' : undefined}
      style={owner != null ? { backgroundColor: ownerColor(owner) } : undefined}>
      {id}
    </button>;
  }), [owners, count, selected]);

  return <section className="atlas-card kv-map">
    <h2 className="atlas-section-title">Physical-to-Logical Block Grid</h2>
    <p className="atlas-subtitle">{owners.length < count
      ? 'Block ownership information unavailable for dashed tiles.'
      : 'Select a physical block to inspect its owner and logical position.'}</p>
    <div ref={grid} className="kv-grid" role="group" aria-label="Physical blocks"
      onKeyDown={navigate} onPointerLeave={() => hover(null)} onBlur={() => hover(null)}
      onFocus={e => { if (e.target instanceof HTMLButtonElement) hover(e.target); }}
      onPointerOver={e => { if (e.target instanceof HTMLButtonElement) hover(e.target); }}
      onClick={e => {
        if (e.target instanceof HTMLButtonElement) {
          select(Number(e.target.value));
          hover(e.target);
        }
      }}>
      {tiles}
    </div>
    <div className="kv-legend" aria-label="Request ownership">
      {owners.length > 0 && <span><i />Free</span>}
      {legend.map(id => <span key={id}><i style={{ backgroundColor: ownerColor(id) }} />REQ-{id}</span>)}
    </div>
    {hovered && Number(hovered.value) < count && <BlockTip data={data} tile={hovered} />}
  </section>;
}

function BlockTables({ data, selected, select }: Selection) {
  const tables = Object.entries(data.tables ?? {});
  const allFree = data.num_used === 0 && data.num_free === data.num_blocks &&
    data.block_owners?.length === data.num_blocks && data.block_owners.every(owner => owner === null);
  return <section className="atlas-card kv-tables">
    <h2 className="atlas-section-title">Active Request Block Tables</h2>
    <p className="atlas-subtitle">Ordered physical block IDs per active sequence.</p>
    {tables.length ? <div className="kv-requests">
      {tables.map(([key, blocks]) => {
        const color = ownerColor(Number(key));
        return <article key={key}>
          <div className="kv-owner">
            <h3><i style={{ backgroundColor: color }}/>REQ-{key}</h3>
            <span>{blocks.length} {blocks.length === 1 ? 'block' : 'blocks'}
              {data.block_size != null && ` · ${blocks.length * data.block_size} tokens max`}</span>
          </div>
          <div className="kv-chips">
            {blocks.map(id => <button key={id} type="button" style={{ borderColor: color }}
              aria-pressed={selected === id} aria-label={`Inspect block ${id} for REQ-${key}`}
              onClick={() => select(id)}>{id}</button>)}
          </div>
        </article>;
      })}
    </div> : <div className="kv-empty">
      {allFree ? <><CircleCheck size={22}/><strong>All KV blocks are currently free.</strong>
        <span>No active request block tables.</span></> : 'Request block tables unavailable.'}
    </div>}
    <div className="kv-inspector" aria-live="polite">
      <h3><ScanSearch size={17} />Block Inspector</h3>
      {selected == null ? <p>Select a block in the grid or a request table.</p>
        : <BlockDetails data={data} id={selected} />}
    </div>
  </section>;
}

export function KVCachePage() {
  const { error } = useRuntime();
  const [selected, select] = useState<number | null>(null);
  const area = useRef<HTMLDivElement>(null);
  const snapshot = useQuery({
    queryKey: ['kv-cache'],
    queryFn: () => apiFetch<KVSnapshot>('/api/v1/kv-cache'),
    refetchInterval: 800,
    retry: false,
    networkMode: 'always',
  });
  const awaiting = !snapshot.isFetchedAfterMount && snapshot.isStale;
  const data = error || snapshot.error || awaiting ? undefined : snapshot.data;
  const message = error ? 'Disconnected. KV-cache information unavailable.'
    : snapshot.error ? `KV-cache unavailable — ${snapshot.error.message}`
    : awaiting ? 'Awaiting KV-cache information…' : 'Block ownership information unavailable.';
  const current = selected != null && data && selected < data.num_blocks ? selected : null;

  return <div className="atlas-stack kv-page">
    <WorkspaceHeader title="KV-Cache Explorer"
      subtitle="Logical paged KV-cache block allocations, block tables, quantile reservations, and preemptions."
      actions={<span className="kv-badge"><Database size={15} />Logical BlockManager Accounting</span>} />
    <div className="kv-note"><Info size={16} />Logical KV block allocation managed by BlockManager is distinct from raw GPU or process RSS memory.</div>
    <CacheMetrics data={data} />
    {data && data.num_blocks > 0 ?
      <div className="kv-content" ref={area}>
        <BlockGrid data={data} selected={current} select={select} />
        <BlockTables data={data} selected={current} select={id => {
          select(id);
          area.current?.querySelector(`.kv-grid button[value="${id}"]`)?.scrollIntoView?.({ block: 'nearest' });
        }} />
      </div>
      : <div className="atlas-card kv-message" role={snapshot.error ? 'alert' : 'status'}>{message}</div>}
  </div>;
}
