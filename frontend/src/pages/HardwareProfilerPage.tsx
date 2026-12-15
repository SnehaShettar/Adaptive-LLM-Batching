import React from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Activity } from 'lucide-react';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { apiFetch } from '../api/client';
import { MetricCard, PageHeader, SectionCard, StatusPill } from '../components/GlassUI';

interface ProfileResult {
  model: string;
  device: string;
  dtype: string;
  gpu_name: string;
  effective_tflops: number;
  effective_bw_gbs: number;
  step_overhead_ms: number;
  points: Array<{
    kind: string;
    label: string;
    tokens: number;
    measured_ms: number;
    analytical_ms: number;
    residual_ms: number;
  }>;
}

export function HardwareProfilerPage() {
  const qc = useQueryClient();
  const { data } = useQuery<{
    platform: string;
    machine: string;
    cpu_count: number;
    system_memory_gb: number | null;
    cuda_available: boolean;
    mps_available: boolean;
    device_name: string;
    precision: string;
    latest_live_profile: ProfileResult | null;
    archived_t4_calibration: { gpu: Record<string, number | string>; model: Record<string, number | string> } | null;
    archived_t4_raw: { prefill: [number, number][]; pred_prefill: number[] } | null;
  }>({
    queryKey: ['hardware'],
    queryFn: () => apiFetch('/api/v1/hardware'),
  });

  const profileMut = useMutation({
    mutationFn: () =>
      apiFetch('/api/v1/hardware/profile', {
        method: 'POST',
        body: JSON.stringify({ model_name: 'tiny-random', reps: 3 }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['hardware'] }),
  });

  const live = data?.latest_live_profile;
  const archivedChart = (data?.archived_t4_raw?.prefill ?? []).map(([tok, meas], i) => ({
    label: `${tok} tok`,
    measured_ms: Number((meas * 1000).toFixed(2)),
    analytical_ms: Number(((data?.archived_t4_raw?.pred_prefill[i] ?? 0) * 1000).toFixed(2)),
  }));

  return (
    <div>
      <PageHeader
        title="Hardware Profiler"
        subtitle="Inspect current compute environment, archived Tesla T4 calibration, and live roofline residual profiling."
        actions={
          <button
            onClick={() => profileMut.mutate()}
            disabled={profileMut.isPending}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500 disabled:opacity-50"
          >
            <Activity className="h-4 w-4" />
            {profileMut.isPending ? 'Profiling...' : 'Run Live Micro-Benchmark'}
          </button>
        }
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Active Device" value={data?.device_name ?? '—'} subtext={`${data?.machine ?? ''} · ${data?.cpu_count ?? 0} cores`} accent="sky" />
        <MetricCard label="System RAM" value={data?.system_memory_gb ? `${data.system_memory_gb} GB` : '—'} subtext={`Precision: ${data?.precision ?? '—'}`} />
        <MetricCard
          label="Live Effective Compute"
          value={live ? `${live.effective_tflops} TF/s` : 'Not profiled'}
          subtext={live ? `${live.effective_bw_gbs} GB/s · ovh ${live.step_overhead_ms} ms` : 'Click Run Live Micro-Benchmark'}
          accent="teal"
        />
        <MetricCard
          label="Archived T4 Calibration"
          value={data?.archived_t4_calibration ? `${(Number(data.archived_t4_calibration.gpu.peak_flops) / 1e12).toFixed(1)} TF/s` : '—'}
          subtext={data?.archived_t4_calibration ? `${(Number(data.archived_t4_calibration.gpu.mem_bw) / 1e9).toFixed(0)} GB/s · ovh ${(Number(data.archived_t4_calibration.gpu.step_overhead) * 1000).toFixed(2)} ms` : ''}
          accent="amber"
        />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard title="Live Hardware Profile: Measured vs Analytical vs Residual" description={live ? `${live.gpu_name} (${live.device}, ${live.dtype})` : 'Run the live micro-benchmark to capture step latency vs batch shape.'}>
          <div className="h-72 w-full">
            {!live ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">Click "Run Live Micro-Benchmark" above to measure this machine.</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={live.points}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} unit="ms" />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="measured_ms" name="Measured (ms)" stroke="#0d9488" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="analytical_ms" name="Analytical Roofline (ms)" stroke="#f59e0b" strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="residual_ms" name="Residual Learned (ms)" stroke="#0284c7" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        <SectionCard title="Archived Tesla T4 Prefill Calibration (GPT-2)" description="Historical Colab T4 calibration (results/calibration_raw.json)." right={<StatusPill tone="amber">Archived T4</StatusPill>}>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={archivedChart}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} unit="ms" />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="measured_ms" name="T4 Measured (ms)" stroke="#0d9488" strokeWidth={2} />
                <Line type="monotone" dataKey="analytical_ms" name="Roofline Fit (ms)" stroke="#6366f1" strokeDasharray="4 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
