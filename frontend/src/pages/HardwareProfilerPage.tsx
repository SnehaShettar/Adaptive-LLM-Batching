import v3 from '../api/collegeV3.json';
import { useId, useState } from 'react';
import { useIsMutating, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Activity, Archive, Clock3, Cpu, Gauge, MemoryStick, Network } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, type TooltipProps } from 'recharts';
import { apiFetch } from '../api/client';
import { useRuntime } from '../api/runtime';
import { MotionButton } from '../components/Circuit';
import { Orb } from '../components/Orb';
import { Gold, Star, starPath } from '../components/Star';
import { WorkspaceHeader } from '../components/Workspace';
import './hardware.css';

interface Sample {
  label: string;
  measured_ms: number | null;
  analytical_ms: number | null;
  residual_ms?: number | null;
}

interface ProfileResult {
  model: string;
  device: string;
  dtype: string;
  gpu_name: string;
  effective_tflops: number;
  effective_bw_gbs: number;
  step_overhead_ms: number;
  points: Array<Sample & { kind: string; tokens: number; n_seqs: number; ctx: number }>;
}

interface Hardware {
  machine: string;
  cpu_count: number | null;
  system_memory_gb: number | null;
  device_name: string;
  gpu_memory_gb: number | null;
  precision: string;
  latest_live_profile: ProfileResult | null;
  archived_t4_calibration: { gpu: { peak_flops: number; mem_bw: number; step_overhead: number } } | null;
  archived_t4_raw: { prefill: [number, number][]; pred_prefill: number[] } | null;
}

function archiveMs(seconds?: number) {
  return seconds == null ? null : Number((seconds * 1000).toFixed(2));
}

function value(amount: number | string | null | undefined, unit: string) {
  if (amount == null) return '—';
  const compact = String(amount).length > 8;
  return <span className={compact ? 'hw-measure hw-compact' : 'hw-measure'}>{amount} <small>{unit}</small></span>;
}

// The profiler exposes one synchronous operation. The two branches illustrate
// its outputs, without manufacturing stage events on the inference stream.
const widePaths = [
  'M120 140 H335',
  'M335 140 C490 140 440 73 590 73 S730 140 870 140',
  'M335 140 C490 140 440 207 590 207 S730 140 870 140',
];
const narrowPaths = [
  'M160 50 V160',
  'M160 160 C160 243 85 212 85 295 S160 345 160 412',
  'M160 160 C160 243 235 212 235 295 S160 345 160 412',
];

function ProfilePaths({ running, narrow = false }: { running: boolean; narrow?: boolean }) {
  const id = useId();
  return <svg aria-hidden="true" className={narrow ? 'circuit hw-narrow' : 'circuit hw-wide'}
    viewBox={narrow ? '0 0 320 460' : '0 0 1000 280'} preserveAspectRatio="none">
    <defs><Gold id={id} /></defs>
    {(narrow ? narrowPaths : widePaths).map(d => (
      <g key={d} className={running ? 'energized' : ''}>
        <path d={d} className="circuit-line" vectorEffect="non-scaling-stroke" />
        <path d={d} className="circuit-trace" transform="translate(0,4)" vectorEffect="non-scaling-stroke" />
        {running && <g className="spark" style={{ offsetPath: `path("${d}")` }}>
          <path transform="translate(-8 -8) scale(.5)" d={starPath} fill={`url(#${id})`} stroke="#fff6df" />
        </g>}
      </g>
    ))}
  </svg>;
}

const liveSeries = [
  { key: 'measured_ms', name: 'Measured', color: '#e6cda0', dash: '' },
  { key: 'analytical_ms', name: 'Analytical Roofline', color: '#a7d1bb', dash: '6 4' },
  { key: 'residual_ms', name: 'Residual Learned', color: '#c4a7eb', dash: '2 3' },
];
const archiveSeries = [
  { ...liveSeries[0], name: 'T4 Measured' },
  { ...liveSeries[1], name: 'Roofline Fit', color: '#c4a7eb' },
];

function SampleTooltip({ active, payload, label, archived }: TooltipProps<number, string> & { archived: boolean }) {
  if (!active || !payload?.length) return null;
  return <div className="hw-tooltip" role="tooltip">
    <strong>{String(label).replace(',ctx=', ', ctx=')}</strong>
    <dl>{payload.map(item => (
      <div key={item.dataKey}>
        <dt><i style={{ background: item.color }} />{item.name}</dt>
        <dd>{item.value == null ? '—' : `${item.value.toFixed(archived ? 2 : 3)} ms`}</dd>
      </div>
    ))}</dl>
  </div>;
}

function ProfileGraph({ samples, title, description, empty, archived = false }: {
  samples: Sample[]; title: string; description: string; empty: string; archived?: boolean;
}) {
  const series = archived ? (title.includes('RTX') ? [{...liveSeries[0],name:'RTX median'}] : archiveSeries) : liveSeries;
  const [hidden, setHidden] = useState<string[]>([]);
  const axis = { tick: { fontSize: 11, fill: 'var(--hw-secondary)' }, axisLine: false, tickLine: false, tickMargin: 9 };
  return (
    <section className="atlas-card hw-chart">
      <h2 className="atlas-section-title">{title}</h2>
      <p>{description}</p>
      <div className="hw-legend" role="group" aria-label={`${title} series`}>
        {series.map(({ key, color, name, dash }) => {
          const visible = !hidden.includes(key);
          return <button key={key} type="button" aria-pressed={visible}
            disabled={!samples.length || (visible && hidden.length === series.length - 1)}
            onClick={() => setHidden(visible ? [...hidden, key] : hidden.filter(k => k !== key))}>
            <svg width="19" height="8" aria-hidden="true">
              <path d="M0 4H19" stroke={color} strokeDasharray={dash} strokeWidth="2.5" />
            </svg>{name}
          </button>;
        })}
      </div>
      {samples.length ? (
        <ResponsiveContainer width="100%" height={248}>
          <LineChart data={samples} accessibilityLayer title={title} margin={{ left: 0, top: 10, right: archived ? 18 : 30, bottom: 8 }}>
            <CartesianGrid stroke="var(--hw-grid)" strokeDasharray="3 5" vertical={false} />
            <XAxis {...axis} dataKey="label" height={53} minTickGap={12}
              tickFormatter={(label: string) => label.replace(' tokens', archived ? '' : ' tok').replace('n=', '').replace(',ctx=', '×')}
              label={{ value: archived ? 'Prefill tokens' : 'Prefill tokens · Decode batch × context',
                position: 'insideBottom', fontSize: 11, fill: 'var(--hw-secondary)', offset: -4 }} />
            <YAxis {...axis} width={55} unit=" ms" />
            <Tooltip shared isAnimationActive={false} cursor={{ stroke: '#e6cda0', strokeDasharray: '3 3' }}
              content={<SampleTooltip archived={archived} />} />
            {series.map(({ key, color, name, dash }) => (
              <Line key={key} type="linear" dataKey={key} hide={hidden.includes(key)} name={name}
                stroke={color} strokeWidth={2} strokeDasharray={dash} isAnimationActive={false}
                dot={{ r: 2, fill: color }} activeDot={{ r: 4, fill: color, stroke: '#fff6df', strokeWidth: 1.5 }} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      ) : <div className="hw-empty"><Activity size={24} />{empty}</div>}
    </section>
  );
}

export function HardwareProfilerPage() {
  const qc = useQueryClient();
  const { status, error } = useRuntime();
  const [paused, setPaused] = useState(false);
  const { data, error: hardwareError, isPending, refetch } = useQuery<Hardware>({
    queryKey: ['hardware'],
    queryFn: () => apiFetch('/api/v1/hardware'),
  });

  const profiling = useIsMutating({ mutationKey: ['hardware-profile'] }) > 0;
  const profileMut = useMutation({
    mutationKey: ['hardware-profile'],
    mutationFn: () =>
      apiFetch<ProfileResult>('/api/v1/hardware/profile', {
        method: 'POST',
        body: JSON.stringify({ model_name: 'tiny-random', reps: 3 }),
      }),
    onSuccess: result => {
      qc.setQueryData<Hardware>(['hardware'], old => old && { ...old, latest_live_profile: result });
      void qc.invalidateQueries({ queryKey: ['hardware'] });
    },
  });

  // Hardware detection may report an available accelerator even though the
  // inference worker actually runs on the CPU.
  const [showT4,setT4]=useState(false);
  const audit=v3.offline;
  const device = status?.device;
  const cpuOnly = device === 'cpu' && data?.device_name === 'CPU only';
  const active = cpuOnly ? 'CPU only' : device?.toUpperCase() ?? '—';
  const orbLabel = !device ? 'Device unavailable' : cpuOnly ? active : `Inference · ${active}`;
  const live = data?.latest_live_profile;
  const gpu = data?.archived_t4_calibration?.gpu;
  const compute = gpu?.peak_flops == null ? null : (gpu.peak_flops / 1e12).toFixed(1);
  const bandwidth = gpu?.mem_bw == null ? null : (gpu.mem_bw / 1e9).toFixed(0);
  const overhead = gpu?.step_overhead == null ? null : (gpu.step_overhead * 1000).toFixed(2);
  const raw = data?.archived_t4_raw;
  const archivedChart = (raw?.prefill ?? []).map(([tok, meas], i) => ({
    label: `${tok} tokens`,
    measured_ms: archiveMs(meas),
    analytical_ms: archiveMs(raw?.pred_prefill?.[i]),
  }));
  const profileInfo = [live?.gpu_name, live?.gpu_name !== live?.device && live?.device, live?.dtype, live?.model]
    .filter(Boolean).join(' · ');
  const liveChart = (live?.points ?? []).map(point => ({
    ...point, label: point.kind === 'prefill' ? `${point.tokens} tokens` : point.label,
  }));
  const running = profiling && !error && !profileMut.isPaused;
  const state = error ? 'Disconnected' : isPending ? 'Loading…' : profileMut.isPaused ? 'Paused'
    : running ? 'Running' : profileMut.error ? 'Failed' : hardwareError ? 'Unavailable' : live ? 'Completed' : 'Idle';
  const missing = isPending ? 'Loading…' : hardwareError ? 'Unavailable' : '';
  const activeInfo = [data?.machine, data?.cpu_count != null && `${data.cpu_count} cores`].filter(Boolean).join(' · ');
  return (
    <div className="atlas-stack hardware-page">
      <WorkspaceHeader title="Hardware & GPU"
        subtitle="Live hardware and recorded GPU calibration checks."
        actions={
          <button type="button" className="hw-launch" onClick={() => profileMut.mutate()}
            disabled={!!error || profiling} aria-busy={profiling}>
            <Activity size={17} stroke="url(#hw-gold)"><defs><Gold id="hw-gold" /></defs></Activity>
            {profiling ? 'Profiling…' : 'Run Live Micro-Benchmark'}
          </button>
        }
      />

      {hardwareError && <div className="hw-error" role="alert">
        Hardware information unavailable — {hardwareError.message}
        <button onClick={() => void refetch()}>Retry</button>
      </div>}
      {profileMut.error && <div className="hw-error" role="alert">Benchmark failed — {profileMut.error.message}</div>}

      <div className="workspace-kpis">
        <section className="atlas-card workspace-metric">
          <h2>Active Device<Cpu size={18} /></h2>
          <div className="workspace-value">{active}</div>
          <p>{activeInfo || missing || 'Architecture unavailable'}</p>
        </section>
        <section className="atlas-card workspace-metric">
          <h2>System RAM<MemoryStick size={18} /></h2>
          <div className="workspace-value">{value(data?.system_memory_gb, 'GB')}</div>
          <p>Precision · {status?.dtype ?? data?.precision ?? '—'}</p>
        </section>
        <section className="atlas-card workspace-metric">
          <h2>Live Effective Compute<Gauge size={18} /></h2>
          <div className="workspace-value">{value(live?.effective_tflops, 'TF/s')}</div>
          <p>{live ? <>{value(live.effective_bw_gbs, 'GB/s')} · {value(live.step_overhead_ms, 'ms')} overhead</>
            : missing || (running ? 'Running benchmark…' : 'Not profiled yet')}</p>
        </section>
        <section className="atlas-card workspace-metric">
          {!showT4 ? <>
            <h2>RTX 4500 Ada recheck<Archive size={18} /></h2>
            <div className="workspace-value">{audit.negative}/{audit.rounds}</div>
            <p>Negative prefill slopes · Fit excluded</p>
          </> : <>
          <h2>Archived T4 Calibration<Archive size={18} /></h2>
          <div className="workspace-value">{value(compute, 'TF/s')}</div>
          <p>{gpu ? <>{value(bandwidth, 'GB/s')} · {value(overhead, 'ms')} overhead</> : missing || 'Calibration unavailable'}</p></>}
        </section>
      </div>

      <section className="atlas-card hw-architecture" data-paused={paused}>
        <header>
          <div>
            <h2 className="atlas-section-title"><Network size={19} />Compute Architecture</h2>
            <p className="atlas-subtitle">Conceptual view of the inference device and latest benchmark. Paths light up while profiling.</p>
          </div>
          <MotionButton paused={paused} toggle={() => setPaused(!paused)} />
        </header>
        <div className="hw-architecture-body">
          <div className="hw-diagram" data-running={running}>
            <ProfilePaths running={running} />
            <ProfilePaths running={running} narrow />
            <div className="hw-node hw-profiler" role="status"><Activity />Profiling<strong>{state}</strong></div>
            <div className="hw-orb"><Orb /><span>{orbLabel}</span></div>
            <div className="hw-node hw-compute"><Gauge />Compute<strong>{value(live?.effective_tflops, 'TF/s')}</strong></div>
            <div className="hw-node hw-bandwidth"><MemoryStick />Bandwidth<strong>{value(live?.effective_bw_gbs, 'GB/s')}</strong></div>
            <div className="hw-node hw-latency"><Clock3 />Latency profile<strong>{value(live?.points?.length, 'samples')}</strong></div>
          </div>
          <aside className="hw-archive">
            <span><Star size={17} />Archived — Not Active GPU</span>
            <button type="button" className="ops-button" onClick={()=>setT4(x=>!x)}>{showT4?'Show V3 recheck':'Show historical T4'}</button>
            {!showT4 ? <>
              <h3>RTX 4500 Ada</h3><p>V3 · Offline latency errors</p>
              <dl><div><dt>Test steps</dt><dd>{audit.errors.all.n}</dd></div>
                <div><dt>Median MAPE</dt><dd>{audit.errors.all.constant_mape_pct.toFixed(2)}%</dd></div>
                <div><dt>Lookup MAPE</dt><dd>{audit.errors.all.lookup_mape_pct.toFixed(2)}%</dd></div></dl>
            </> : <>
            <h3>Tesla T4</h3>
            <p>Historical GPT-2 calibration</p>
            <dl>
              <div><dt>Compute</dt><dd>{value(compute, 'TF/s')}</dd></div>
              <div><dt>Bandwidth</dt><dd>{value(bandwidth, 'GB/s')}</dd></div>
              <div><dt>Overhead</dt><dd>{value(overhead, 'ms')}</dd></div>
            </dl>
            </>}
          </aside>
        </div>
        <footer>
          <span>Detected hardware · {data?.device_name ?? '—'}
            {data?.gpu_memory_gb != null && ` · ${data.gpu_memory_gb} GB VRAM`}</span>
          <span>Last benchmark · {live ? `${live.device?.toUpperCase() ?? '—'} · ${live.dtype ?? '—'}` : '—'}</span>
          {live?.model && <span>Benchmark model · {live.model}</span>}
        </footer>
      </section>

      <div className="hw-graphs">
        <ProfileGraph title="Live Hardware Profile: Measured vs Analytical vs Residual"
          description={profileInfo || 'Latency by prefill and decode workload'}
          samples={liveChart} empty={missing || (running ? 'Running micro-benchmark…'
            : live ? 'No profiling samples available.' : 'Run the live micro-benchmark to measure this device.')} />
        {!showT4 ? <ProfileGraph title="RTX 4500 Ada · GPT-2 prefill" description="Median of 31 randomized rounds per length · Timing fit excluded"
          samples={Object.entries(audit.timings_ms).map(([n,v])=>({label:n+' tokens',measured_ms:v,analytical_ms:null}))}
          archived empty="No measurements"/> : <ProfileGraph title="Archived Tesla T4 Prefill Calibration (GPT-2)"
          description="Historical Colab T4 calibration · results/calibration_raw.json"
          samples={archivedChart} empty={missing || 'Archived prefill samples unavailable.'} archived />}
      </div>
    </div>
  );
}
