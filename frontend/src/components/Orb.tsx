import { memo, useId } from 'react';
import { Gold, starPath } from './Star';

// Static geometry stays mounted while the engine sends token updates.
export const Orb = memo(function Orb() {
  const id = useId();
  const paint = (name: string) => `url(#${id}-${name})`;
  return (
    <svg viewBox="-145 -120 290 240" aria-hidden="true" className="harp-orb">
      <defs>
        <Gold id={id + '-gold'} />
        <radialGradient id={id + '-aura'}>
          <stop stopColor="#e7cdff"/><stop offset=".5" stopColor="#a168ef" stopOpacity=".48"/>
          <stop offset="1" stopColor="#7745af" stopOpacity="0"/>
        </radialGradient>
        <radialGradient id={id + '-sphere'} cx=".35" cy=".23" r=".82">
          <stop stopColor="#f9edff"/><stop offset=".17" stopColor="#d9bbf7"/>
          <stop offset=".43" stopColor="#9674c5"/><stop offset=".8" stopColor="#4b326f"/>
          <stop offset=".94" stopColor="#7048ae"/><stop offset="1" stopColor="#bd9eea"/>
        </radialGradient>
        <radialGradient id={id + '-edge'}>
          <stop offset=".64" stopColor="#7543ba" stopOpacity="0"/>
          <stop offset=".91" stopColor="#dab0ff" stopOpacity=".18"/>
          <stop offset="1" stopColor="#f9edff" stopOpacity=".85"/>
        </radialGradient>
        <linearGradient id={id + '-silver'} x2="1" y2=".4">
          <stop stopColor="#869291"/><stop offset=".2" stopColor="#fff"/>
          <stop offset=".44" stopColor="#999da9"/><stop offset=".58" stopColor="#fff"/>
          <stop offset=".8" stopColor="#c0c0c0"/><stop offset="1" stopColor="#7b7882"/>
        </linearGradient>
        <clipPath id={id + '-clip'}><circle r="66" /></clipPath>
      </defs>
      <circle r="119" fill={paint('aura')} className="orb-aura"/>
      <g fill="none" stroke={paint('silver')}>
        <circle r="101" strokeDasharray="1 5" className="orb-track"/>
        <circle r="90" strokeOpacity=".55"/>
        <circle r="86" strokeDasharray="30 18 1 6 10 7" className="orb-track"/>
        <ellipse rx="118" ry="48" transform="rotate(-29)" strokeWidth="1.5"/>
        <ellipse rx="118" ry="51" transform="rotate(33)" strokeWidth="1.2"/>
        <ellipse rx="126" ry="53" transform="rotate(-29)" strokeDasharray="1 4" className="orb-dashes"/>
      </g>
      <circle r="66" fill={paint('sphere')}/>
      <g clipPath={paint('clip')} fill="none" stroke="#fbf2ff">
        {Array.from({ length: 22 }, (_, i) =>
          <path key={i} d={`M-72 ${32-i*1.9} Q-14 ${64-i*3} 16 ${12+i} T76 ${-30+i*3.3}`}
            strokeWidth=".6" strokeOpacity={0.4 - i * .014} />
        )}
        <ellipse cx="-10" cy="-33" rx="48" ry="26" transform="rotate(-24)" fill="#fff" opacity=".13"/>
        <circle r="66" fill={paint('edge')}/>
      </g>
      <g fill="none" stroke={paint('silver')}>
        <path d="M-118 0 A118 48 0 0 0 118 0" transform="rotate(-29)" strokeWidth="1.7"/>
        <path d="M-118 0 A118 51 0 0 0 118 0" transform="rotate(33)" strokeWidth="1.3"/>
        <ellipse rx="132" ry="32" transform="rotate(-8)" strokeDasharray="1.5 4" className="orb-dashes"/>
      </g>
      <g className="orb-track" fill={paint('silver')}>
        <circle cx="90" r="3"/><circle cx="-90" r="3"/><circle cy="-90" r="2"/><circle cy="90" r="2"/>
      </g>
      <g fill={paint('gold')} stroke="#fff6df" strokeWidth=".6">
        <path transform="translate(-111 -55) scale(.51)" d={starPath}/>
        <path transform="translate(94 46) scale(.42)" d={starPath}/>
        <path transform="translate(59 -75) scale(.32)" d={starPath}/>
      </g>
    </svg>
  );
});
