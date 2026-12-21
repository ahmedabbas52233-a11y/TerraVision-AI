/**
 * ConfidenceBar.jsx
 * Confidence and 95 % interval. The interval comes from MC Dropout, widened by
 * conformal calibration on held-out years so it reflects the model's real errors.
 */
export default function ConfidenceBar({ confidencePct, stdYield, ciLower, ciUpper }) {
  const pct = Math.min(100, Math.max(0, confidencePct))

  return (
    <div className="conf-bar-wrap">
      <div className="conf-bar-label">
        <span>Confidence (calibrated)</span>
        <span style={{ color: 'var(--accent)', fontFamily: "'Orbitron', monospace" }}>
          {pct.toFixed(1)} %
        </span>
      </div>

      <div className="conf-bar-track">
        <div className="conf-bar-fill" style={{ width: `${pct}%` }} />
      </div>

      <div className="conf-ci">
        ±{stdYield?.toFixed(3)} t/ha &nbsp;·&nbsp;
        95 % CI [{ciLower?.toFixed(2)}, {ciUpper?.toFixed(2)}] t/ha
      </div>
    </div>
  )
}
