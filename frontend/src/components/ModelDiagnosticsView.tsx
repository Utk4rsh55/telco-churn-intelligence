import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { MetricsResponse } from '../types'

interface Props {
  metrics: MetricsResponse | null
}

export function ModelDiagnosticsView({ metrics }: Props) {
  if (!metrics) {
    return (
      <div className="rounded-2xl border border-borderWarm bg-white p-8 text-sm text-slateWarm shadow-warm">
        Loading model performance and fairness diagnostics...
      </div>
    )
  }

  const modelEntries = Object.entries(metrics.test_results).map(([name, testSummary]) => {
    const cvSummary = metrics.cv_results[name]
    return {
      model: name,
      cvRocAuc: cvSummary?.mean_roc_auc ?? 0,
      testRocAuc: testSummary.at_optimal_threshold.roc_auc,
      testPrAuc: testSummary.at_optimal_threshold.pr_auc,
      testF1: testSummary.at_optimal_threshold.f1,
      optThreshold: testSummary.at_optimal_threshold.threshold,
      precision: testSummary.at_optimal_threshold.precision,
      recall: testSummary.at_optimal_threshold.recall,
      testCost: testSummary.at_optimal_threshold.total_cost,
    }
  })

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-espresso">
          Model Performance, Cost &amp; Fairness Diagnostics
        </h2>
        <p className="text-sm text-slateWarm">
          Stratified 5-fold CV comparison, held-out test set cost breakdown ($65 missed churn vs. $15 offer), and segment parity across Contract and SeniorCitizen.
        </p>
      </div>

      {/* Cost Breakdown Summary */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs text-slateWarm">Selected Estimator</div>
          <div className="mt-1 font-serif text-lg font-semibold text-espresso">
            {metrics.selected_model}
          </div>
          <div className="text-xs text-slateWarm">Threshold: {metrics.optimal_threshold.toFixed(2)}</div>
        </div>
        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs text-slateWarm">No-Intervention Cost</div>
          <div className="mt-1 font-serif text-xl font-semibold text-crimsonSoft">
            ${metrics.cost_summary.no_intervention_cost.toLocaleString()}
          </div>
        </div>
        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs text-slateWarm">Offer Spend (TP + FP)</div>
          <div className="mt-1 font-serif text-xl font-semibold text-mocha">
            ${metrics.cost_summary.offer_spend.toLocaleString()}
          </div>
        </div>
        <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
          <div className="text-xs text-slateWarm">Missed Churn Loss (FN)</div>
          <div className="mt-1 font-serif text-xl font-semibold text-amberWarm">
            ${metrics.cost_summary.missed_churn_loss.toLocaleString()}
          </div>
        </div>
        <div className="col-span-2 rounded-xl border border-borderWarm bg-white p-4 shadow-warm lg:col-span-1">
          <div className="text-xs text-slateWarm">Net Benefit (Test Split)</div>
          <div className="mt-1 font-serif text-xl font-semibold text-sage">
            ${metrics.cost_summary.net_benefit.toLocaleString()}
          </div>
        </div>
      </div>

      {/* Model Comparison Chart & Table */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm xl:col-span-5">
          <h3 className="text-lg font-semibold text-espresso">Model Comparison (Held-Out Test)</h3>
          <div className="mt-4 h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelEntries} margin={{ top: 10, right: 10, left: -10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5DEC9" />
                <XAxis dataKey="model" stroke="#6E6259" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#6E6259" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#E5DEC9',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="testRocAuc" name="ROC-AUC" fill="#9C6644" radius={[4, 4, 0, 0]} />
                <Bar dataKey="testPrAuc" name="PR-AUC" fill="#588157" radius={[4, 4, 0, 0]} />
                <Bar dataKey="testF1" name="F1@Opt" fill="#D4A373" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm xl:col-span-7">
          <h3 className="text-lg font-semibold text-espresso">CV &amp; Held-Out Test Benchmarks</h3>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-sand text-slateWarm">
                <tr>
                  <th className="px-3 py-2 font-semibold">Model</th>
                  <th className="px-3 py-2 font-semibold">CV ROC-AUC</th>
                  <th className="px-3 py-2 font-semibold">Test ROC-AUC</th>
                  <th className="px-3 py-2 font-semibold">Test PR-AUC</th>
                  <th className="px-3 py-2 font-semibold">Opt Thresh</th>
                  <th className="px-3 py-2 font-semibold">Precision</th>
                  <th className="px-3 py-2 font-semibold">Recall</th>
                  <th className="px-3 py-2 font-semibold">Test Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-borderWarm">
                {modelEntries.map((row) => (
                  <tr
                    key={row.model}
                    className={row.model === metrics.selected_model ? 'bg-sand/40 font-medium' : ''}
                  >
                    <td className="px-3 py-2.5 text-espresso">
                      {row.model}
                      {row.model === metrics.selected_model && (
                        <span className="ml-2 rounded-full bg-mocha px-2 py-0.5 text-[10px] text-white">
                          Selected
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2.5">{row.cvRocAuc.toFixed(4)}</td>
                    <td className="px-3 py-2.5">{row.testRocAuc.toFixed(4)}</td>
                    <td className="px-3 py-2.5">{row.testPrAuc.toFixed(4)}</td>
                    <td className="px-3 py-2.5">{row.optThreshold.toFixed(2)}</td>
                    <td className="px-3 py-2.5">{(row.precision * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5">{(row.recall * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5">${row.testCost.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Segment Parity / Fairness Diagnostics */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {(
          [
            ['Contract', 'Contract Type Segment Diagnostics'],
            ['SeniorCitizen', 'SeniorCitizen Parity Diagnostics'],
          ] as const
        ).map(([key, heading]) => (
          <div key={key} className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm">
            <h3 className="text-lg font-semibold text-espresso">{heading}</h3>
            <p className="mt-0.5 text-xs text-slateWarm">
              Held-out test split parity across actual churn rate, recall, FPR, and FNR.
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-sand text-slateWarm">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Segment</th>
                    <th className="px-3 py-2 font-semibold">N</th>
                    <th className="px-3 py-2 font-semibold">Actual</th>
                    <th className="px-3 py-2 font-semibold">Flagged</th>
                    <th className="px-3 py-2 font-semibold">Recall</th>
                    <th className="px-3 py-2 font-semibold">FPR</th>
                    <th className="px-3 py-2 font-semibold">FNR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderWarm">
                  {metrics.segment_evaluation[key].map((seg) => (
                    <tr key={seg.segment}>
                      <td className="px-3 py-2 font-medium text-espresso">{seg.segment}</td>
                      <td className="px-3 py-2 text-slateWarm">{seg.count}</td>
                      <td className="px-3 py-2">{(seg.actual_churn_rate * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2">{(seg.predicted_churn_rate * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2 text-sage font-medium">
                        {(seg.recall * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2 text-amberWarm">
                        {(seg.false_positive_rate * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2 text-crimsonSoft">
                        {(seg.false_negative_rate * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
