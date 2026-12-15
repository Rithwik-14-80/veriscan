import { Activity } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CHART_COLORS } from "../theme/colors.js";

function SpectrumTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const point = payload[0].payload;
  return (
    <div className="rounded-xl border border-[var(--border-active)] bg-[var(--bg-surface)]/95 px-3 py-2 text-xs shadow-xl backdrop-blur-sm">
      <p className="font-mono text-[var(--text-secondary)]">
        Norm. Freq:{" "}
        <span className="text-[var(--text-primary)]">{point.normalized_frequency}</span>
      </p>
      <p className="mt-0.5 font-mono text-[var(--accent-secondary)]">
        Magnitude: <span className="font-semibold">{point.magnitude}</span>
      </p>
    </div>
  );
}

export default function FrequencyChart({ frequencySpectrum }) {
  const profile = frequencySpectrum?.radial_profile ?? [];
  const summary = frequencySpectrum?.summary ?? null;

  return (
    <section className="cyber-card rounded-2xl p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
            4
          </span>
          <div>
            <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
              2D FFT Frequency Analysis
            </h2>
          </div>
        </div>
        <span className="text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
          Azimuthal Log-Magnitude Profile
        </span>
      </div>

      {profile.length === 0 ? (
        <div className="cyber-inset flex h-[260px] flex-col items-center justify-center rounded-xl px-4 text-center">
          <Activity className="mb-2 h-6 w-6 text-[var(--text-muted)]" />
          <p className="text-sm font-medium text-[var(--text-primary)]">
            No frequency spectrum data
          </p>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            Upload an image to plot low-to-high spatial frequency energy
          </p>
        </div>
      ) : (
        <>
          <div className="cyber-inset h-[230px] w-full rounded-xl p-3">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={profile}
                margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
              >
                <defs>
                  <linearGradient id="fftGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={CHART_COLORS.areaStart} stopOpacity={0.38} />
                    <stop offset="55%" stopColor={CHART_COLORS.areaEnd} stopOpacity={0.14} />
                    <stop offset="95%" stopColor={CHART_COLORS.areaEnd} stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke={CHART_COLORS.gridStroke} strokeDasharray="3 3" />
                <XAxis
                  dataKey="normalized_frequency"
                  tick={{ fill: CHART_COLORS.tickText, fontSize: 11 }}
                  axisLine={{ stroke: CHART_COLORS.axisStroke }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: CHART_COLORS.tickText, fontSize: 11 }}
                  axisLine={{ stroke: CHART_COLORS.axisStroke }}
                  tickLine={false}
                />
                <Tooltip content={<SpectrumTooltip />} />
                <Area
                  type="monotone"
                  dataKey="magnitude"
                  stroke={CHART_COLORS.lineStroke}
                  strokeWidth={2}
                  fill="url(#fftGradient)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {summary && (
            <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <div className="cyber-inset rounded-xl px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Mean Mag
                </p>
                <p className="mt-0.5 font-mono text-xs font-semibold text-[var(--text-primary)]">
                  {summary.mean_magnitude}
                </p>
              </div>
              <div className="cyber-inset rounded-xl px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Low-Freq
                </p>
                <p className="mt-0.5 font-mono text-xs font-semibold text-[var(--text-primary)]">
                  {summary.low_freq_energy}
                </p>
              </div>
              <div className="cyber-inset rounded-xl px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  High-Freq
                </p>
                <p className="mt-0.5 font-mono text-xs font-semibold text-[var(--text-primary)]">
                  {summary.high_freq_energy}
                </p>
              </div>
              <div className="cyber-inset rounded-xl px-3 py-2">
                <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  High / Low
                </p>
                <p className="mt-0.5 font-mono text-xs font-semibold text-[var(--accent-secondary)]">
                  {summary.high_to_low_ratio}
                </p>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
