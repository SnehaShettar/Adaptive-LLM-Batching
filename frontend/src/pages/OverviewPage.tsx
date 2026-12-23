import { Link } from 'react-router-dom';
import v3 from '../api/collegeV3.json';
import { Activity, Clock3, Database, Gauge, Layers3, Timer, Zap } from 'lucide-react';
import { useRuntime } from '../api/runtime';
import { Topology } from '../components/Topology';
import { Performance } from '../components/Performance';
import './overview.css';

export function OverviewPage() {
  const { status: s } = useRuntime();
  const recorded = !s;
  const h = v3.harp;
  const cards = recorded ? [
    {label:'Recorded requests',icon:Layers3,value:60,unit:'per seed',detail:'RTX 4500 Ada · HARP · 3 seeds'},
    {label:'Output Throughput',icon:Zap,value:Number(h.throughput_tok_s).toFixed(2),unit:'tok/s',detail:'V3 replay · 30 req/s offered'},
    {label:'SLO Attainment',icon:Gauge,value:(100*Number(h.slo_attainment)).toFixed(1),unit:'%',detail:'Recorded · TTFT ≤ 1 s · TPOT ≤ 50 ms'},
    {label:'KV-Cache Utilization',icon:Database,value:(100*Number(h.mean_kv_util)).toFixed(2),unit:'%',detail:'Replay mean · 2,048 blocks'},
  ] : [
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

  const latencies = recorded ? [
    {label:'P99 TTFT',detail:'Recorded · First token',value:(1000*Number(h.ttft_p99)).toFixed(2),icon:Timer},
    {label:'P99 TPOT',detail:'Recorded · Per output token',value:(1000*Number(h.tpot_p99)).toFixed(2),icon:Clock3},
    {label:'P99 ITL',detail:'Recorded · Inter-token',value:(1000*Number(h.itl_p99)).toFixed(2),icon:Activity},
  ] : [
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
      <section className="atlas-card dataset-brief" aria-label="Recorded CUDA experiments">
        <h2>GPU experiments · RTX 4500 Ada</h2>
        <p>Recorded GPT-2 results · Batch 32 · <strong>7.90× GPU speedup at FP32</strong>
          {' '}<a href="/atlas-pgc.html" target="_blank" rel="noreferrer">Compare hardware and scheduling</a></p>
      </section>
      <section className="atlas-card dataset-brief" aria-label="Recorded V3 dataset">
        <h2>DistilBERT · V3 dataset</h2>
        <p><strong>{Object.values(v3.training.counts).reduce((sum, n) => sum + n, 0).toLocaleString('en-US')} prompt–response pairs</strong>
          {' '}from <strong>{Object.keys(v3.training.sources).length} sources</strong> for output length prediction.
          {' '}<Link to="/datasets">View sources and splits</Link></p>
      </section>
    </div>
  );
}
