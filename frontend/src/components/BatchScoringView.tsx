import { useMemo, useState } from 'react'
import { AlertCircle, Download, Search, UploadCloud } from 'lucide-react'
import { predictBatchCsv } from '../api'
import type { BatchPredictResponse, RiskTier } from '../types'

const TIER_STYLES: Record<RiskTier, string> = {
  Low: 'bg-sage/15 text-sage border-sage/30',
  Medium: 'bg-amberWarm/20 text-mocha border-amberWarm/40',
  High: 'bg-crimsonSoft/15 text-crimsonSoft border-crimsonSoft/30',
}

export function BatchScoringView() {
  const [result, setResult] = useState<BatchPredictResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [tierFilter, setTierFilter] = useState<'All' | RiskTier>('All')
  const [query, setQuery] = useState('')

  const handleFileChange = async (file: File | undefined) => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const scored = await predictBatchCsv(file)
      setResult(scored)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Batch CSV scoring failed')
    } finally {
      setLoading(false)
    }
  }

  const filteredRows = useMemo(() => {
    if (!result) return []
    return result.rows.filter((row) => {
      const matchesTier = tierFilter === 'All' || row.risk_tier === tierFilter
      const matchesQuery =
        query.trim() === '' ||
        row.customerID.toLowerCase().includes(query.trim().toLowerCase()) ||
        row.Contract.toLowerCase().includes(query.trim().toLowerCase())
      return matchesTier && matchesQuery
    })
  }, [result, tierFilter, query])

  const downloadCsv = () => {
    if (!result) return
    const headers = [
      'customerID',
      'tenure',
      'MonthlyCharges',
      'Contract',
      'InternetService',
      'PaymentMethod',
      'churn_probability',
      'churn_predicted',
      'risk_tier',
      'recommended_action',
    ]
    const csvLines = [
      headers.join(','),
      ...result.rows.map((r) =>
        [
          r.customerID,
          r.tenure,
          r.MonthlyCharges,
          `"${r.Contract}"`,
          `"${r.InternetService}"`,
          `"${r.PaymentMethod}"`,
          r.churn_probability,
          r.churn_predicted,
          r.risk_tier,
          `"${r.recommended_action.replace(/"/g, '""')}"`,
        ].join(','),
      ),
    ]
    const blob = new Blob([csvLines.join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'telco_churn_batch_predictions.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-espresso">Batch CSV Scoring &amp; Export</h2>
        <p className="text-sm text-slateWarm">
          Upload a Telco customer CSV to run bulk predictions, segment risk tiers, and export retention actions.
        </p>
      </div>

      <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-borderWarm bg-white p-8 text-center shadow-warm transition hover:border-mocha hover:bg-sand/30">
        <UploadCloud className="h-9 w-9 text-mocha" />
        <span className="mt-2 text-sm font-semibold text-espresso">
          {loading ? 'Scoring uploaded CSV...' : 'Choose a .csv file to score via /api/predict-batch'}
        </span>
        <span className="mt-1 text-xs text-slateWarm">
          Requires standard Telco columns (`gender`, `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, etc.)
        </span>
        <input
          type="file"
          accept=".csv"
          className="hidden"
          onChange={(e) => void handleFileChange(e.target.files?.[0])}
        />
      </label>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-crimsonSoft/40 bg-crimsonSoft/10 px-4 py-3 text-sm text-crimsonSoft">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
              <div className="text-xs text-slateWarm">Total Rows Scored</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
                {result.total_rows.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
              <div className="text-xs text-slateWarm">High Risk</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-crimsonSoft">
                {result.high_risk_count.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
              <div className="text-xs text-slateWarm">Medium Risk</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-amberWarm">
                {result.medium_risk_count.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
              <div className="text-xs text-slateWarm">Low Risk</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-sage">
                {result.low_risk_count.toLocaleString()}
              </div>
            </div>
            <div className="col-span-2 rounded-xl border border-borderWarm bg-white p-4 shadow-warm lg:col-span-1">
              <div className="text-xs text-slateWarm">Monthly Revenue at Risk</div>
              <div className="mt-1 font-serif text-2xl font-semibold text-mocha">
                ${result.estimated_revenue_at_risk.toLocaleString()}
              </div>
            </div>
          </div>

          <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {(['All', 'High', 'Medium', 'Low'] as const).map((tier) => (
                  <button
                    key={tier}
                    type="button"
                    onClick={() => setTierFilter(tier)}
                    className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                      tierFilter === tier
                        ? 'border-mocha bg-mocha text-white'
                        : 'border-borderWarm bg-ivory text-espresso hover:bg-sand'
                    }`}
                  >
                    {tier}
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-slateWarm" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Filter customerID or contract..."
                    className="rounded-lg border border-borderWarm bg-ivory py-1.5 pl-8 pr-3 text-xs text-espresso focus:border-mocha focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  onClick={downloadCsv}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-mocha px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download CSV
                </button>
              </div>
            </div>

            <div className="max-h-[440px] overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-sand text-slateWarm">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Customer ID</th>
                    <th className="px-3 py-2 font-semibold">Tenure</th>
                    <th className="px-3 py-2 font-semibold">Monthly ($)</th>
                    <th className="px-3 py-2 font-semibold">Contract</th>
                    <th className="px-3 py-2 font-semibold">Churn Prob</th>
                    <th className="px-3 py-2 font-semibold">Risk Tier</th>
                    <th className="px-3 py-2 font-semibold">Recommended Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderWarm">
                  {filteredRows.slice(0, 200).map((row) => (
                    <tr key={row.customerID} className="hover:bg-ivory">
                      <td className="px-3 py-2 font-medium text-espresso">{row.customerID}</td>
                      <td className="px-3 py-2 text-slateWarm">{row.tenure} mo</td>
                      <td className="px-3 py-2 text-slateWarm">${row.MonthlyCharges.toFixed(2)}</td>
                      <td className="px-3 py-2 text-slateWarm">{row.Contract}</td>
                      <td className="px-3 py-2 font-semibold text-espresso">
                        {(row.churn_probability * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2">
                        <span
                          className={`inline-block rounded-full border px-2 py-0.5 text-[11px] font-semibold ${TIER_STYLES[row.risk_tier]}`}
                        >
                          {row.risk_tier}
                        </span>
                      </td>
                      <td className="max-w-xs px-3 py-2 text-slateWarm">{row.recommended_action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
