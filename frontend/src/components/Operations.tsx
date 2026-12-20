import { useEffect, useId, useRef, type ReactNode } from 'react';
import { X } from 'lucide-react';
import { ErrorBanner } from './GlassUI';
import './operations.css';

export function SectionHeading({ title, description, actions }: {
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
}) {
  return <div className="ops-row">
    <div>
      <h2 className="atlas-section-title">{title}</h2>
      {description && <p className="atlas-subtitle">{description}</p>}
    </div>
    {actions}
  </div>;
}

export function OperationError({ error }: { error: Error | string | null }) {
  if (!error) return null;
  return <div role="alert" className="ops-error">
    <ErrorBanner message={typeof error === 'string' ? error : error.message} />
  </div>;
}

export function Inspector({ title, children, onClose }: {
  title: string;
  children: ReactNode;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  return <dialog ref={dialog} aria-labelledby={id} className="ops-inspector atlas-card"
    onClose={event => { if (!event.currentTarget.open) onClose(); }}>
    <header className="ops-row">
      <h2 id={id} className="atlas-section-title">{title}</h2>
      <button className="ops-button" aria-label="Close inspector" onClick={() => dialog.current?.close()}><X size={16} /></button>
    </header>
    {children}
  </dialog>;
}
