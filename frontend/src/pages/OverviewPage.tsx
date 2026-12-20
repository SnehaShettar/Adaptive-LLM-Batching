import { Activity, Clock3, Database, Gauge, Layers3, Timer, Zap } from 'lucide-react';
import { useRuntime } from '../api/runtime';
import { Topology } from '../components/Topology';
import { Performance } from '../components/Performance';
import './overview.css';

export function OverviewPage() {
  const { status: s } = useRuntime();
  const cards = [
    {
      label: 'Active Requests', icon: Layers3, value: s?.active_requests,
      detail: s && `${s.waiting_requests} waiting · ${s.completed_requests} completed`,
    },
    {
      label: 'Output Throughput', icon: Zap, value: s?.output_tokens_per_s, unit: 'tok/s',
      detail: s && `${s.requests_per_s} req/s · ${s.total_generated_tokens} tokens`,
    },
    {
      label: 'SLO Attainment', icon: Gauge,
      value: s?.completed_requests ? (s.slo_attainment * 100).toFixed(1) : null, unit: '%',
      detail: s && (s.completed_requests ? `Goodput ${s.slo_goodput_req_s} req/s` : 'No completed requests'),
    },
    {
      label: 'KV-Cache Utilization', icon: Database, value: s && (s.kv_utilization * 100).toFixed(1), unit: '%',
      detail: s && `${s.kv_used_blocks} / ${s.kv_total_blocks} blocks · ${s.total_preemptions} preemptions`,
    },
  ];

  const latencies = [
    { label: 'P99 TTFT', detail: 'Time to First Token', value: s?.ttft_p99_ms, icon: Timer },
    { label: 'P99 TPOT', detail: 'Time per Output Token', value: s?.tpot_p99_ms, icon: Clock3 },
    { label: 'P99 ITL', detail: 'Inter-Token Latency', value: s?.itl_p99_ms, icon: Activity },
  ];

  return (
    <div className="atlas-stack overview">
      <div className="kpi-row">
        {cards.map(({ label, icon: Icon, value, unit, detail }) =>
          <section key={label} className="atlas-card kpi">
            <h2>{label}<Icon size={19} /></h2>
            <div className="metric">{value ?? '—'}{value != null && unit && <span>{unit}</span>}</div>
            <p>{detail ?? 'Unavailable'}</p>
          </section>
        )}
      </div>
      <Topology />
      <div className="latency-row">
        {latencies.map(({ label, detail, value, icon: Icon }) => (
          <section className="atlas-card latency" key={label}>
            <div>
              <h2><Icon size={16} />{label}</h2>
              <p>{detail}</p>
            </div>
            <div className="metric">{value ? <>{value}<span>ms</span></> : '—'}</div>
          </section>
        ))}
      </div>
      <Performance />
    </div>
  );
}
