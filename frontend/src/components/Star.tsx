import { useId } from 'react';

export const starPath = 'M16 0 C18.5 12 20 13.5 32 16 C20 18.5 18.5 20 16 32 C13.5 20 12 18.5 0 16 C12 13.5 13.5 12 16 0Z';

export function Gold({ id }: { id: string }) {
  return <linearGradient id={id} x2="1" y2="1">
    <stop stopColor="#fff6df" />
    <stop offset=".24" stopColor="#e6cda0" />
    <stop offset=".48" stopColor="#b18b53" />
    <stop offset=".68" stopColor="#f0d9af" />
    <stop offset="1" stopColor="#80613b" />
  </linearGradient>;
}

export function Star({ size = 16 }: { size?: number }) {
  const id = useId();
  return <svg aria-hidden="true" viewBox="0 0 32 32" width={size} height={size}>
    <defs><Gold id={id} /></defs>
    <path fill={`url(#${id})`} d={starPath} />
    <path fill="#fff6df" opacity=".76" d="M16 0 16 16 0 16Q14 14 16 0M16 16 32 16Q18 18 16 32Z"/>
  </svg>;
}
