import { Fragment, useId, useRef, type ReactNode } from 'react';
import { ArrowLeftRight, Braces, RefreshCw, X } from 'lucide-react';

// Prefer wrapping identifiers and notebook paths at their own separators.
// A <wbr> adds a line-break opportunity without changing the copied text.
export function TechnicalName({ value }: { value: string }) {
  return <code>{value.split(/(?<=[/_-])/).map((part, i) => (
    <Fragment key={i}>{i > 0 && <wbr />}{part}</Fragment>
  ))}</code>;
}

export function ModelQueryError({ subject, error, retry }: {
  subject: string; error: Error; retry: () => void;
}) {
  return (
    <div className="model-notice" role="alert">
      <span>{subject} unavailable — {error.message}</span>
      <button type="button" onClick={retry}><RefreshCw size={14} />Retry</button>
    </div>
  );
}

export function ModelTable({ title, subtitle, count, columns, children, empty, className }: {
  title: string; subtitle: string; count: number; columns: string[];
  children: ReactNode; empty?: string; className: string;
}) {
  const id = useId();
  return (
    <section className={`atlas-card model-table ${className}`}>
      <header>
        <div>
          <h2 className="atlas-section-title" id={id}>{title}</h2>
          <p className="atlas-subtitle">{subtitle}</p>
        </div>
        {count > 0 && <span>{count} {count === 1 ? 'entry' : 'entries'}
          <span className="model-scroll-hint"><ArrowLeftRight size={13} /> Scroll for all columns</span>
        </span>}
      </header>
      {count ? (
        <div className="model-scroll" role="region" aria-labelledby={id} tabIndex={0}>
          <table aria-labelledby={id}>
            <thead><tr>{columns.map(name => <th key={name} scope="col">{name}</th>)}</tr></thead>
            <tbody>{children}</tbody>
          </table>
        </div>
      ) : <p className="model-empty" role="status">{empty}</p>}
    </section>
  );
}

const labels = new Map(Object.entries({
  mae: 'MAE', interval_coverage: 'Interval coverage', cov_80: '80% coverage',
  analytical_mape: 'Analytical MAPE', residual_mape: 'Residual MAPE',
  models_evaluated: 'Models', best_mae: 'Best MAE', rmse: 'RMSE', medae: 'MedAE',
}));

// Registry families report different measurements. Keep the raw object
// accessible even when a field is nested or has no known display label.
export function ModelMetrics({ name, metrics, metadata }: {
  name: string;
  metrics?: Record<string, unknown> | null;
  metadata?: Record<string, string | undefined>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const label = useId();
  const entries = Object.entries(metrics ?? {});
  const values = entries.filter(([key, v]) => key !== 'note' && key !== 'model' &&
    (typeof v === 'number' || typeof v === 'string'));
  const known = values.filter(([key]) => labels.has(key));
  const summary = (known.length ? known : values).slice(0, 2);
  const note = typeof metrics?.note === 'string' ? metrics.note : null;
  const fields = Object.entries(metadata ?? {}).filter(([, value]) => !!value);
  if (!entries.length && !fields.length) return <>—</>;

  return (
    <div className="model-metrics">
      {note && <span>{note}</span>}
      {summary.map(([key, value]) => <div key={key}>
        {labels.get(key) ?? key} <strong>{String(value)}</strong>
      </div>)}
      {!entries.length && <span>Metrics unavailable</span>}
      <button type="button" aria-haspopup="dialog" aria-label={`View details for ${name}`}
        onClick={() => dialog.current?.showModal()}>
        <Braces size={13} />{entries.length ? 'All metrics' : 'Details'}
      </button>
      <dialog ref={dialog} className="model-dialog" aria-labelledby={label}>
        <header>
          <h3 id={label}>{name}</h3>
          <button type="button" aria-label="Close details" onClick={() => dialog.current?.close()}><X size={18} /></button>
        </header>
        {!!fields.length && <dl>{fields.map(([key, value]) =>
          <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>}
        <h4>Evaluation metrics</h4>
        {entries.length ? <pre>{JSON.stringify(metrics, null, 2)}</pre> : <p>Metrics unavailable.</p>}
      </dialog>
    </div>
  );
}
