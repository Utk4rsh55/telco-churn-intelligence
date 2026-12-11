import { useEffect, useState } from 'react'
import { AlertCircle, CheckCircle2, ClipboardList } from 'lucide-react'
import { fetchFeedbackLog, submitFeedbackEntry } from '../api'
import type { FeedbackEntry } from '../types'

interface Props {
  onFeedbackRecorded?: () => void
}

export function FeedbackMonitoringView({ onFeedbackRecorded }: Props) {
  const [entries, setEntries] = useState<FeedbackEntry[]>([])
  const [customerLabel, setCustomerLabel] = useState('')
  const [predictedProbability, setPredictedProbability] = useState(0.65)
  const [observedChurned, setObservedChurned] = useState(true)
  const [notes, setNotes] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [successMsg, setSuccessMsg] = useState<string | null>(null)

  const loadEntries = async () => {
    try {
      const res = await fetchFeedbackLog()
      setEntries(res.entries)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load feedback log')
    }
  }

  useEffect(() => {
    void loadEntries()
  }, [])

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!customerLabel.trim()) {
      setError('Customer label is required.')
      return
    }
    setLoading(true)
    setError(null)
    setSuccessMsg(null)
    try {
      await submitFeedbackEntry({
        customer_label: customerLabel.trim(),
        predicted_probability: predictedProbability,
        observed_churned: observedChurned,
        notes: notes.trim(),
      })
      setCustomerLabel('')
      setNotes('')
      setSuccessMsg('Outcome recorded to data/feedback_log.csv without altering the production model.')
      await loadEntries()
      onFeedbackRecorded?.()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save feedback')
    } finally {
      setLoading(false)
    }
  }

  const observedRate =
    entries.length > 0
      ? entries.filter((item) => item.observed_churned).length / entries.length
      : null
  const avgPredProb =
    entries.length > 0
      ? entries.reduce((acc, item) => acc + item.predicted_probability, 0) / entries.length
      : null

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-espresso">Outcome Feedback &amp; Monitoring Log</h2>
        <p className="text-sm text-slateWarm">
          Record real-world retention outcomes into <code>data/feedback_log.csv</code> (isolated from raw training data; no automatic retraining).
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <form
          onSubmit={(e) => void handleSubmit(e)}
          className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm xl:col-span-5"
        >
          <h3 className="flex items-center gap-2 border-b border-borderWarm pb-2.5 text-lg font-semibold text-espresso">
            <ClipboardList className="h-4 w-4 text-mocha" />
            Record Observed Outcome
          </h3>

          <div className="mt-4 space-y-3 text-xs">
            <label className="block space-y-1">
              <span className="font-medium text-slateWarm">Customer Label / ID</span>
              <input
                type="text"
                required
                value={customerLabel}
                onChange={(e) => setCustomerLabel(e.target.value)}
                placeholder="e.g., 7590-VHVEG or Cohort-Q4-012"
                className="w-full rounded-lg border border-borderWarm bg-ivory px-3 py-2 text-espresso focus:border-mocha focus:outline-none"
              />
            </label>

            <label className="block space-y-1">
              <span className="font-medium text-slateWarm">
                Predicted Churn Probability ({(predictedProbability * 100).toFixed(0)}%)
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={predictedProbability}
                onChange={(e) => setPredictedProbability(Number(e.target.value))}
                className="w-full accent-mocha"
              />
            </label>

            <label className="block space-y-1">
              <span className="font-medium text-slateWarm">Observed Outcome</span>
              <select
                value={observedChurned ? 'true' : 'false'}
                onChange={(e) => setObservedChurned(e.target.value === 'true')}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-3 py-2 text-espresso"
              >
                <option value="true">Churned (True)</option>
                <option value="false">Retained (False)</option>
              </select>
            </label>

            <label className="block space-y-1">
              <span className="font-medium text-slateWarm">Retention Notes</span>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Offer applied, customer response, or billing context..."
                className="w-full rounded-lg border border-borderWarm bg-ivory px-3 py-2 text-espresso focus:border-mocha focus:outline-none"
              />
            </label>

            {error && (
              <div className="flex items-center gap-2 rounded-lg bg-crimsonSoft/10 px-3 py-2 text-crimsonSoft">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            {successMsg && (
              <div className="flex items-center gap-2 rounded-lg bg-sage/15 px-3 py-2 text-sage">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                <span>{successMsg}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-mocha px-4 py-2.5 text-xs font-semibold text-white transition hover:opacity-90 disabled:opacity-50"
            >
              {loading ? 'Saving...' : 'Log Observed Outcome'}
            </button>
          </div>
        </form>

        <div className="space-y-4 xl:col-span-7">
          <div className="grid grid-cols-3 gap-4">
            <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
              <div className="text-xs text-slateWarm">Logged Outcomes</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
                {entries.length}
              </div>
            </div>
            <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
              <div className="text-xs text-slateWarm">Observed Churn Rate</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
                {observedRate !== null ? `${(observedRate * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
            <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
              <div className="text-xs text-slateWarm">Avg Predicted Prob</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
                {avgPredProb !== null ? `${(avgPredProb * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
          </div>

          <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm">
            <h3 className="mb-3 text-lg font-semibold text-espresso">Recorded Feedback History</h3>
            {entries.length === 0 ? (
              <p className="text-xs text-slateWarm">
                No feedback entries recorded yet. Submit an observed outcome on the left to start monitoring calibration drift.
              </p>
            ) : (
              <div className="max-h-[380px] overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-sand text-slateWarm">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Customer Label</th>
                      <th className="px-3 py-2 font-semibold">Predicted</th>
                      <th className="px-3 py-2 font-semibold">Observed</th>
                      <th className="px-3 py-2 font-semibold">Notes</th>
                      <th className="px-3 py-2 font-semibold">Recorded At</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderWarm">
                    {entries.map((item, idx) => (
                      <tr key={`${item.customer_label}-${item.recorded_at}-${idx}`}>
                        <td className="px-3 py-2 font-medium text-espresso">{item.customer_label}</td>
                        <td className="px-3 py-2">{(item.predicted_probability * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                              item.observed_churned
                                ? 'bg-crimsonSoft/15 text-crimsonSoft'
                                : 'bg-sage/15 text-sage'
                            }`}
                          >
                            {item.observed_churned ? 'Churned' : 'Retained'}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-slateWarm">{item.notes || '—'}</td>
                        <td className="px-3 py-2 text-slateWarm">
                          {item.recorded_at ? new Date(item.recorded_at).toLocaleString() : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
