import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';

interface Bar {
  label: string;
  value: number | null;
  context: string;
}

interface ChartProps {
  title: string;
  description: string;
  unit: '%' | 'tok/s' | 'records' | 'MiB';
  bars: Bar[];
}

export function BenchmarkChart({ title, description, unit, bars }: ChartProps) {
  const [point, setPoint] = useState<{ index: number; x: number; y: number; target: HTMLElement } | null>(null);
  const tip = useRef<HTMLDivElement>(null);
  const id = useId();
  const histogram = unit === 'records';
  const percent = unit === '%';
  const inspected = point && bars[point.index];
  const peak = Math.max(0, ...bars.map(bar => bar.value ?? 0));
  const ceiling = percent ? 100 : Math.max(4, Math.ceil(peak / 4) * 4);
  const scale = [0, 1, 2, 3, 4].map(i => (ceiling * i / 4) + (percent ? '%' : ''));
  const fullValue = (bar: Bar) => bar.value == null ? 'Unavailable' : `${bar.value}${percent ? '' : ' '}${unit}`;

  useLayoutEffect(() => {
    if (!point || !tip.current) return;
    const el = tip.current;
    const { width, height } = el.getBoundingClientRect();
    el.style.left = Math.max(8, Math.min(point.x + 14, window.innerWidth - width - 12)) + 'px';
    const y = point.y + height + 24 <= window.innerHeight ? point.y + 14 : point.y - height - 14;
    el.style.top = Math.max(8, y) + 'px';
  }, [point]);

  useEffect(() => {
    // A scroll caused by focusing a category can arrive just after the focus event.
    const onScroll = () => setPoint(current => {
      if (!current) return null;
      const { left, top, right, bottom } = current.target.getBoundingClientRect();
      return current.x >= left && current.x <= right && current.y >= top && current.y <= bottom ? current : null;
    });
    const dismiss = () => setPoint(null);
    window.addEventListener('scroll', onScroll, true);
    window.addEventListener('resize', dismiss);
    return () => {
      window.removeEventListener('scroll', onScroll, true);
      window.removeEventListener('resize', dismiss);
    };
  }, []);

  return <figure className="benchmark-chart ops-card atlas-card" data-unit={unit}>
    <figcaption>
      <h3>{title}</h3><p>{description}</p>
    </figcaption>
    {bars.length === 0 ? <p>No chart data available.</p> : <>
      <div className="chart-legend"><i />{histogram ? 'Record count' : title}</div>
      <div className="chart-scroll">
        <div className={histogram ? 'bin-chart' : 'metric-chart'}>
          <div className="chart-scale" aria-hidden="true">{scale.map(value => <span key={value}>{value}</span>)}</div>
          <div className="chart-bars">
            {bars.map((bar, index) => {
              const size = ((bar.value ?? 0) / ceiling) * 100 + '%';
              const show = (e: React.PointerEvent<HTMLButtonElement>) => setPoint({ index, target: e.currentTarget, x: e.clientX, y: e.clientY });
              return <button key={index} type="button" className="chart-category"
                aria-label={`${bar.label}, ${fullValue(bar)}, ${bar.context}`}
                aria-describedby={point?.index === index ? id : undefined}
                onPointerEnter={show} onPointerMove={show} onPointerDown={show}
                onPointerLeave={e => { if (e.pointerType !== 'touch') setPoint(null); }}
                onFocus={e => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  setPoint({ index, target: e.currentTarget, x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 });
                }}
                onBlur={() => setPoint(null)}
                onKeyDown={e => { if (e.key === 'Escape') setPoint(null); }}>
                <span>{bar.label}</span>
                <span className="chart-track"><i style={histogram ? { height: size } : { width: size }} /></span>
                <b>{bar.value == null ? '—' : histogram ? bar.value : bar.value.toFixed(percent ? 1 : 2) + (percent ? '%' : '')}</b>
              </button>;
            })}
          </div>
        </div>
      </div>
    </>}
    {inspected && <div className="benchmark-tooltip" ref={tip} role="tooltip" id={id}>
      <strong>{title}</strong><span>{inspected.label}</span><b>{fullValue(inspected)}</b><small>{inspected.context}</small>
    </div>}
  </figure>;
}
