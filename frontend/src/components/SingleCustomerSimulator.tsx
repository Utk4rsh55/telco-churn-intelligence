import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertCircle, ArrowRight, CheckCircle2, RefreshCw } from 'lucide-react'
import { predictSingleCustomer, simulateCustomerWhatIf } from '../api'
import type { CustomerProfile, PredictResponse, RiskTier, SimulateResponse, UniverseCustomer } from '../types'

const DEFAULT_PROFILE: CustomerProfile = {
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'No',
  Dependents: 'No',
  tenure: 3,
  PhoneService: 'Yes',
  MultipleLines: 'Yes',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'Yes',
  StreamingMovies: 'Yes',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 95.0,
  TotalCharges: 285.0,
}

const RISK_BADGE: Record<RiskTier, string> = {
  Low: 'bg-sage text-white',
  Medium: 'bg-amberWarm text-white',
  High: 'bg-crimsonSoft text-white',
}

interface Props {
  seedCustomer?: UniverseCustomer | null
}

export function SingleCustomerSimulator({ seedCustomer }: Props) {
  const [profile, setProfile] = useState<CustomerProfile>(DEFAULT_PROFILE)
  const [whatIfOverrides, setWhatIfOverrides] = useState<Partial<CustomerProfile>>({
    Contract: 'One year',
    PaymentMethod: 'Bank transfer (automatic)',
    TechSupport: 'Yes',
    OnlineSecurity: 'Yes',
  })

  const [prediction, setPrediction] = useState<PredictResponse | null>(null)
  const [simulation, setSimulation] = useState<SimulateResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (seedCustomer) {
      setProfile((prev) => ({
        ...prev,
        tenure: seedCustomer.tenure,
        MonthlyCharges: seedCustomer.MonthlyCharges,
        TotalCharges: seedCustomer.TotalCharges,
        Contract: seedCustomer.Contract as CustomerProfile['Contract'],
        InternetService: seedCustomer.InternetService as CustomerProfile['InternetService'],
        PaymentMethod: seedCustomer.PaymentMethod as CustomerProfile['PaymentMethod'],
        SeniorCitizen: (seedCustomer.SeniorCitizen === 1 ? 1 : 0) as 0 | 1,
      }))
    }
  }, [seedCustomer])

  const runAnalysis = async (currentProfile: CustomerProfile, overrides: Partial<CustomerProfile>) => {
    setLoading(true)
    setError(null)
    try {
      const [predRes, simRes] = await Promise.all([
        predictSingleCustomer(currentProfile),
        simulateCustomerWhatIf(currentProfile, overrides),
      ])
      setPrediction(predRes)
      setSimulation(simRes)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction request failed')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void runAnalysis(profile, whatIfOverrides)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [profile, whatIfOverrides])

  const updateField = <K extends keyof CustomerProfile>(key: K, value: CustomerProfile[K]) => {
    setProfile((prev) => ({ ...prev, [key]: value }))
  }

  const updateOverride = <K extends keyof CustomerProfile>(key: K, value: CustomerProfile[K]) => {
    setWhatIfOverrides((prev) => ({ ...prev, [key]: value }))
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold text-espresso">
            Single Customer Prediction &amp; What-If Simulator
          </h2>
          <p className="text-sm text-slateWarm">
            Live scoring, SHAP feature attribution, auditable retention rules, and intervention simulation.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void runAnalysis(profile, whatIfOverrides)}
          className="inline-flex items-center gap-2 rounded-xl border border-borderWarm bg-white px-4 py-2 text-xs font-semibold text-espresso shadow-warm hover:bg-sand"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Re-Score Profile
        </button>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-crimsonSoft/40 bg-crimsonSoft/10 px-4 py-3 text-sm text-crimsonSoft">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Input Form */}
        <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm xl:col-span-5">
          <h3 className="border-b border-borderWarm pb-2.5 text-lg font-semibold text-espresso">
            Baseline Customer Attributes
          </h3>

          <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Tenure (months)</span>
              <input
                type="number"
                min={0}
                max={120}
                value={profile.tenure}
                onChange={(e) => updateField('tenure', Math.max(0, Number(e.target.value)))}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              />
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Contract</span>
              <select
                value={profile.Contract}
                onChange={(e) => updateField('Contract', e.target.value as CustomerProfile['Contract'])}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="Month-to-month">Month-to-month</option>
                <option value="One year">One year</option>
                <option value="Two year">Two year</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Monthly Charges ($)</span>
              <input
                type="number"
                min={0}
                max={500}
                step={0.5}
                value={profile.MonthlyCharges}
                onChange={(e) => updateField('MonthlyCharges', Math.max(0, Number(e.target.value)))}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              />
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Total Charges ($)</span>
              <input
                type="number"
                min={0}
                max={50000}
                step={10}
                value={profile.TotalCharges}
                onChange={(e) => updateField('TotalCharges', Math.max(0, Number(e.target.value)))}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              />
            </label>

            <label className="space-y-1 col-span-2">
              <span className="font-medium text-slateWarm">Payment Method</span>
              <select
                value={profile.PaymentMethod}
                onChange={(e) =>
                  updateField('PaymentMethod', e.target.value as CustomerProfile['PaymentMethod'])
                }
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="Electronic check">Electronic check</option>
                <option value="Mailed check">Mailed check</option>
                <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                <option value="Credit card (automatic)">Credit card (automatic)</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Internet Service</span>
              <select
                value={profile.InternetService}
                onChange={(e) =>
                  updateField('InternetService', e.target.value as CustomerProfile['InternetService'])
                }
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="Fiber optic">Fiber optic</option>
                <option value="DSL">DSL</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Paperless Billing</span>
              <select
                value={profile.PaperlessBilling}
                onChange={(e) =>
                  updateField('PaperlessBilling', e.target.value as CustomerProfile['PaperlessBilling'])
                }
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            {(
              [
                ['OnlineSecurity', 'Online Security'],
                ['OnlineBackup', 'Online Backup'],
                ['DeviceProtection', 'Device Protection'],
                ['TechSupport', 'Tech Support'],
                ['StreamingTV', 'Streaming TV'],
                ['StreamingMovies', 'Streaming Movies'],
              ] as const
            ).map(([key, label]) => (
              <label key={key} className="space-y-1">
                <span className="font-medium text-slateWarm">{label}</span>
                <select
                  value={profile[key]}
                  onChange={(e) =>
                    updateField(key, e.target.value as 'Yes' | 'No' | 'No internet service')
                  }
                  className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </label>
            ))}

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Phone Service</span>
              <select
                value={profile.PhoneService}
                onChange={(e) => updateField('PhoneService', e.target.value as 'Yes' | 'No')}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Multiple Lines</span>
              <select
                value={profile.MultipleLines}
                onChange={(e) =>
                  updateField('MultipleLines', e.target.value as 'Yes' | 'No' | 'No phone service')
                }
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No phone service">No phone service</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Partner</span>
              <select
                value={profile.Partner}
                onChange={(e) => updateField('Partner', e.target.value as 'Yes' | 'No')}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="No">No</option>
                <option value="Yes">Yes</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Dependents</span>
              <select
                value={profile.Dependents}
                onChange={(e) => updateField('Dependents', e.target.value as 'Yes' | 'No')}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="No">No</option>
                <option value="Yes">Yes</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Gender</span>
              <select
                value={profile.gender}
                onChange={(e) => updateField('gender', e.target.value as 'Female' | 'Male')}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value="Female">Female</option>
                <option value="Male">Male</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="font-medium text-slateWarm">Senior Citizen</span>
              <select
                value={profile.SeniorCitizen}
                onChange={(e) => updateField('SeniorCitizen', Number(e.target.value) as 0 | 1)}
                className="w-full rounded-lg border border-borderWarm bg-ivory px-2.5 py-1.5 text-espresso"
              >
                <option value={0}>No (0)</option>
                <option value={1}>Yes (1)</option>
              </select>
            </label>
          </div>
        </div>

        {/* Prediction + SHAP + What-If Results */}
        <div className="space-y-6 xl:col-span-7">
          {prediction && (
            <>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
                  <div className="text-xs text-slateWarm">Churn Probability</div>
                  <div className="mt-1 font-serif text-2xl font-semibold text-espresso">
                    {(prediction.churn_probability * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
                  <div className="text-xs text-slateWarm">Risk Tier</div>
                  <div className="mt-2">
                    <span
                      className={`inline-block rounded-full px-3 py-1 text-xs font-semibold ${RISK_BADGE[prediction.risk_tier]}`}
                    >
                      {prediction.risk_tier} Risk
                    </span>
                  </div>
                </div>
                <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
                  <div className="text-xs text-slateWarm">Avg Monthly Spend</div>
                  <div className="mt-1 font-serif text-xl font-semibold text-espresso">
                    ${prediction.engineered_features.avg_monthly_spend.toFixed(2)}
                  </div>
                  <div className="text-[11px] text-slateWarm">
                    Delta: {prediction.engineered_features.charge_delta >= 0 ? '+' : ''}
                    ${prediction.engineered_features.charge_delta.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-xl border border-borderWarm bg-white p-4 shadow-warm">
                  <div className="text-xs text-slateWarm">Add-ons &amp; Auto-Pay</div>
                  <div className="mt-1 font-serif text-xl font-semibold text-espresso">
                    {prediction.engineered_features.addon_service_count} / 6
                  </div>
                  <div className="text-[11px] text-slateWarm">
                    Auto-pay: {prediction.engineered_features.is_auto_pay === 1 ? 'Yes' : 'No'}
                  </div>
                </div>
              </div>

              {/* SHAP Chart & Plain-English Drivers */}
              <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-lg font-semibold text-espresso">
                    SHAP Feature Contributions ({prediction.explainer_type})
                  </h3>
                  <span className="text-xs text-slateWarm">Threshold: {prediction.optimal_threshold}</span>
                </div>

                <div className="mt-3 h-[260px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={prediction.drivers.slice(0, 8)}
                      layout="vertical"
                      margin={{ top: 5, right: 20, left: 40, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5DEC9" />
                      <XAxis type="number" stroke="#6E6259" fontSize={11} />
                      <YAxis
                        type="category"
                        dataKey="label"
                        width={165}
                        stroke="#6E6259"
                        fontSize={11}
                      />
                      <Tooltip
                        formatter={(val: number) => [val.toFixed(4), 'SHAP Value']}
                        contentStyle={{
                          backgroundColor: '#FFFFFF',
                          borderColor: '#E5DEC9',
                          borderRadius: '10px',
                          fontSize: '12px',
                        }}
                      />
                      <ReferenceLine x={0} stroke="#2E241D" />
                      <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
                        {prediction.drivers.slice(0, 8).map((d) => (
                          <Cell
                            key={d.feature}
                            fill={d.shap_value >= 0 ? '#BC4749' : '#588157'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
                  <div className="rounded-xl bg-ivory p-3 text-xs">
                    <div className="mb-1.5 font-semibold text-crimsonSoft">Top Risk-Increasing Factors</div>
                    <ul className="space-y-1 text-slateWarm">
                      {prediction.plain_english_summary.risk_increasing.length > 0 ? (
                        prediction.plain_english_summary.risk_increasing.map((s) => <li key={s}>• {s}</li>)
                      ) : (
                        <li>• No significant positive risk drivers.</li>
                      )}
                    </ul>
                  </div>
                  <div className="rounded-xl bg-ivory p-3 text-xs">
                    <div className="mb-1.5 font-semibold text-sage">Top Risk-Reducing Factors</div>
                    <ul className="space-y-1 text-slateWarm">
                      {prediction.plain_english_summary.risk_reducing.length > 0 ? (
                        prediction.plain_english_summary.risk_reducing.map((s) => <li key={s}>• {s}</li>)
                      ) : (
                        <li>• No significant protective drivers.</li>
                      )}
                    </ul>
                  </div>
                </div>

                <p className="mt-3 text-[11px] italic text-slateWarm">{prediction.shap_disclaimer}</p>
              </div>

              {/* Auditable Retention Rules */}
              <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm">
                <h3 className="text-lg font-semibold text-espresso">
                  Auditable Retention Recommendations
                </h3>
                <div className="mt-3 space-y-2.5">
                  {prediction.recommendation_rules.map((rule) => (
                    <div
                      key={rule.rule}
                      className="flex items-start gap-2.5 rounded-xl border border-borderWarm bg-ivory p-3 text-xs"
                    >
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-mocha" />
                      <div>
                        <div className="font-semibold text-espresso">{rule.action}</div>
                        <div className="mt-0.5 text-slateWarm">Reason: {rule.reason}</div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}

          {/* What-If Intervention Simulator */}
          <div className="rounded-2xl border border-borderWarm bg-white p-5 shadow-warm">
            <h3 className="text-lg font-semibold text-espresso">What-If Retention Simulator</h3>
            <p className="text-xs text-slateWarm">
              Adjust proposed retention changes and evaluate live delta via <code>/api/simulate</code>.
            </p>

            <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
              <label className="space-y-1">
                <span className="font-medium text-slateWarm">Target Contract</span>
                <select
                  value={whatIfOverrides.Contract ?? profile.Contract}
                  onChange={(e) =>
                    updateOverride('Contract', e.target.value as CustomerProfile['Contract'])
                  }
                  className="w-full rounded-lg border border-borderWarm bg-ivory px-2 py-1.5 text-espresso"
                >
                  <option value="Month-to-month">Month-to-month</option>
                  <option value="One year">One year</option>
                  <option value="Two year">Two year</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slateWarm">Target Payment</span>
                <select
                  value={whatIfOverrides.PaymentMethod ?? profile.PaymentMethod}
                  onChange={(e) =>
                    updateOverride(
                      'PaymentMethod',
                      e.target.value as CustomerProfile['PaymentMethod'],
                    )
                  }
                  className="w-full rounded-lg border border-borderWarm bg-ivory px-2 py-1.5 text-espresso"
                >
                  <option value="Electronic check">Electronic check</option>
                  <option value="Mailed check">Mailed check</option>
                  <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                  <option value="Credit card (automatic)">Credit card (automatic)</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slateWarm">Tech Support</span>
                <select
                  value={whatIfOverrides.TechSupport ?? profile.TechSupport}
                  onChange={(e) =>
                    updateOverride(
                      'TechSupport',
                      e.target.value as 'Yes' | 'No' | 'No internet service',
                    )
                  }
                  className="w-full rounded-lg border border-borderWarm bg-ivory px-2 py-1.5 text-espresso"
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-slateWarm">Online Security</span>
                <select
                  value={whatIfOverrides.OnlineSecurity ?? profile.OnlineSecurity}
                  onChange={(e) =>
                    updateOverride(
                      'OnlineSecurity',
                      e.target.value as 'Yes' | 'No' | 'No internet service',
                    )
                  }
                  className="w-full rounded-lg border border-borderWarm bg-ivory px-2 py-1.5 text-espresso"
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </label>
            </div>

            {simulation && (
              <div className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-xl border border-borderWarm bg-ivory p-4">
                <div className="flex items-center gap-3">
                  <div>
                    <div className="text-[11px] text-slateWarm">Baseline</div>
                    <div className="font-serif text-xl font-semibold text-espresso">
                      {(simulation.baseline_probability * 100).toFixed(1)}%
                    </div>
                    <div className="text-[11px] text-slateWarm">{simulation.baseline_risk_tier}</div>
                  </div>
                  <ArrowRight className="h-5 w-5 text-mocha" />
                  <div>
                    <div className="text-[11px] text-slateWarm">Simulated</div>
                    <div className="font-serif text-xl font-semibold text-espresso">
                      {(simulation.simulated_probability * 100).toFixed(1)}%
                    </div>
                    <div className="text-[11px] text-slateWarm">{simulation.simulated_risk_tier}</div>
                  </div>
                </div>

                <div className="text-right">
                  <div className="text-[11px] text-slateWarm">Probability Delta</div>
                  <div
                    className={`font-serif text-2xl font-semibold ${
                      simulation.probability_delta <= 0 ? 'text-sage' : 'text-crimsonSoft'
                    }`}
                  >
                    {simulation.probability_delta >= 0 ? '+' : ''}
                    {(simulation.probability_delta * 100).toFixed(1)} pp
                  </div>
                  <div className="text-[11px] text-slateWarm">
                    {simulation.modified_fields.length} modified field(s)
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
