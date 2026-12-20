import v3 from '../api/collegeV3.json';
import { useQuery } from '@tanstack/react-query';
import { ExternalLink } from 'lucide-react';
import { apiFetch } from '../api/client';
import { Star } from '../components/Star';
import { OperationError } from '../components/Operations';
import './research.css';

export function ResearchPage() {
  const { data, error, isPending } = useQuery<{
    title: string;
    algorithm_name: string;
    problem_statement: string;
    papers: Array<{ name: string; venue: string; idea: string; link: string }>;
    limitations: string[];
  }>({
    queryKey: ['research'],
    queryFn: () => apiFetch('/api/v1/research'),
  });

  return <article className="research-page atlas-stack">
    <header className="research-hero atlas-card">
      <div className="research-kicker"><Star size={23} /><h1>Research & Architecture</h1></div>
      {isPending && <p role="status">Loading documentation…</p>}
      {data && <>
        <p className="research-title">{data.title}</p>
        <p className="research-algorithm">{data.algorithm_name}</p>
      </>}
    </header>
    <OperationError error={error} />
    {data && <>
      <section className="atlas-card ops-card research-motivation">
        <h2><span>01</span>Problem Statement & Motivation</h2>
        <p>{data.problem_statement}</p>
        <div className="research-versions">
          <section>
            <h3>Version 1 Baseline</h3>
            <ul>
              <li>Task-specific EMA predictor (alpha=0.05)</li>
              <li>Analytical roofline + scalar online EMA</li>
              <li>Static 10% KV growth reserve</li>
              <li>Single-point compute &lt;= memory binary search</li>
            </ul>
          </section>
          <section>
            <h3>HARP-Batch (v2)</h3>
            <ul>
              <li>Prompt-aware semantic + conformal quantiles (q10/q50/q90)</li>
              <li>Roofline × exp(learned residual) with OOD clamp</li>
              <li>Adaptive quantile KV reserve vs preemption rate</li>
              <li>Side-effect-free multi-objective candidate search</li>
            </ul>
          </section>
        </div>
      </section>
      <section className="atlas-card ops-card research-limitations">
        <h2><span>02</span>Honest Scope & Known Limitations</h2>
        <ul><li>V3 recheck · {v3.offline.negative} of {v3.offline.rounds} prefill slopes were negative. The RTX calibration remains experimental.</li>{data.limitations.map((lim, i) => <li key={i}>{lim}</li>)}</ul>
      </section>
      <section className="atlas-card ops-card research-papers">
        <h2><span>03</span>Literature Survey & Comparison Matrix</h2>
        <p>Full bibliography and comparisons in <code>docs/LITERATURE_SURVEY.md</code>.</p>
        <div className="ops-scroll">
          <table className="ops-table">
            <thead><tr><th>System / Paper</th><th>Venue</th><th>Core Contribution</th><th>Reference</th></tr></thead>
            <tbody>{data.papers.map((p, i) => <tr key={i}>
              <td>{p.name}</td><td>{p.venue}</td><td>{p.idea}</td>
              <td><a href={p.link} target="_blank" rel="noreferrer">Paper <ExternalLink size={14} /></a></td>
            </tr>)}</tbody>
          </table>
        </div>
      </section>
    </>}
  </article>;
}
